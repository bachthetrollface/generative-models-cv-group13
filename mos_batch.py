"""Upload vision inputs once, submit Responses JSONL and collect unordered Batch API results."""
import fcntl
import hashlib
import io
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from openai import RateLimitError
from PIL import Image


ENDPOINT = "/v1/responses"
MAX_BYTES = 190_000_000
MAX_REQUESTS = 50_000
MAX_ACTIVE = 1
RETRY_SECONDS = 120
DAY = 86400
TERMINAL = {"completed", "failed", "expired", "cancelled"}
RETRYABLE_ERRORS = {"token_limit_exceeded", "rate_limit_exceeded", "server_error"}


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def upload_photo(client, photo, size):
    data = photo.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != photo.sha256:
        raise ValueError(f"Image changed during evaluation: {photo.path}")
    with Image.open(io.BytesIO(data)) as image:
        # Loading also exposes PNG metadata stored after the pixel data.
        image.load()
        if image.format != "PNG" or image.mode != "RGB" or image.size != size or image.info:
            # Match the top-left x4 grid used in div2k.read_pair.
            if image.size != size:
                image = image.crop((0, 0, *size))
            rgb = image.convert("RGB")
            rgb.info.clear()
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", compress_level=1)
            data = buf.getvalue()
    uploaded = client.files.create(
        file=("image.png", data, "image/png"), purpose="vision",
        expires_after={"anchor": "created_at", "seconds": 7 * DAY},
    )
    return {"id": uploaded.id, "expires_at": uploaded.expires_at or uploaded.created_at + 7 * DAY}


def image_key(photo, size):
    return f"{photo.sha256}-{size[0]}x{size[1]}"


def upload_images(client, directory, pairs, workers):
    path = directory / "images.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    needed = {}
    for photo, hr in pairs:
        for source in (photo, hr):
            if source:
                key = image_key(source, photo.size)
                if cache.get(key, {}).get("expires_at", 0) < time.time() + 2 * DAY:
                    needed[key] = (source, photo.size)
    if not needed:
        return cache

    # Refill individual slots as uploads finish. Only the main thread writes the cache.
    pending = iter(needed.items())
    active = {}
    completed = 0
    started = time.monotonic()
    print(f"Uploading {len(needed)} images with {workers} workers", flush=True)
    try:
        with ThreadPoolExecutor(workers) as pool:
            while completed < len(needed):
                while len(active) < workers:
                    task = next(pending, None)
                    if task is None:
                        break
                    key, pair = task
                    active[pool.submit(upload_photo, client, *pair)] = key
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    key = active.pop(future)
                    cache[key] = future.result()
                    completed += 1
                    if completed % 8 == 0:
                        save_json(path, cache)
                    if completed % 50 == 0 or completed == len(needed):
                        rate = 60 * completed / (time.monotonic() - started)
                        print(f"Uploaded {completed}/{len(needed)} images ({rate:.0f}/min avg)", flush=True)
    finally:
        # The executor drains in-flight uploads on Ctrl+C or failure. Reuse their IDs on restart.
        for future, key in active.items():
            if future.done() and not future.cancelled() and future.exception() is None:
                cache[key] = future.result()
        save_json(path, cache)
    return cache


def input_files(requests, batch_size):
    """Bound both the number of lines and the actual UTF-8 upload size."""
    data = io.BytesIO()
    ids = []
    for custom_id, body in requests:
        request = {"custom_id": custom_id, "method": "POST", "url": ENDPOINT, "body": body}
        line = (json.dumps(request, separators=(",", ":")) + "\n").encode()
        if len(line) > MAX_BYTES:
            raise ValueError(f"Request {custom_id} exceeds the upload limit")
        if len(ids) >= batch_size or data.tell() + len(line) > MAX_BYTES:
            yield ids, data.getvalue()
            data = io.BytesIO()
            ids = []
        ids.append(custom_id)
        data.write(line)
    if ids:
        yield ids, data.getvalue()


def queue_available(client, directory, active_count):
    """Check the other evaluator under the shared submission lock, even if it exited."""
    if active_count >= MAX_ACTIVE:
        return False
    output = directory.parent
    peer = "reference" if output.name == "independent" else "independent"
    for path in (output.parent / peer / "batches").glob("batch-*.json"):
        entry = json.loads(path.read_text())
        if entry.get("collected") or entry["status"] in TERMINAL:
            continue
        if not entry.get("batch_id"):
            raise ValueError(f"Resume the {peer} evaluator to resolve an interrupted submission in {path}.")
        status = client.batches.retrieve(entry["batch_id"]).status
        if status == "validating":
            return False
        if status not in TERMINAL:
            active_count += 1
            if active_count >= MAX_ACTIVE:
                return False
    return True


def submit(client, directory, requests, batch_size, active_count):
    """Reserve one shared slot and persist its ID before releasing the lock."""
    with (directory.parent.parent / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not queue_available(client, directory, active_count):
            return None
        ids, data = next(input_files(requests, batch_size))
        uploaded = client.files.create(file=("ratings.jsonl", data, "application/jsonl"), purpose="batch")
        path = directory / f"batch-{uploaded.id}.json"
        entry = {"input_file_id": uploaded.id, "ids": ids, "status": "submitting"}
        save_json(path, entry)
        # A lost reply can still mean a paid batch exists. Recover it on restart.
        try:
            batch = client.with_options(max_retries=0).batches.create(
                input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window="24h",
            )
        except RateLimitError as exc:
            entry.update(status="failed", collected=True, error=str(exc))
            save_json(path, entry)
            raise
        entry.update(batch_id=batch.id, status=batch.status)
        save_json(path, entry)
        print(f"Submitted {batch.id} ({len(ids)} ratings)", flush=True)
        return path, entry


def outstanding(client, directory, collect_only):
    """Recover a submission interrupted between creating the remote batch and saving its ID."""
    for path in sorted(directory.glob("batch-*.json")):
        entry = json.loads(path.read_text())
        if entry.get("collected"):
            continue
        if not entry.get("batch_id"):
            batch = next((b for b in client.batches.list(limit=100)
                          if b.input_file_id == entry["input_file_id"]), None)
            if batch:
                entry.update(batch_id=batch.id, status=batch.status)
                save_json(path, entry)
            elif collect_only:
                raise ValueError(f"No remote batch found for {path}. Resume with the original command.")
            else:
                # Let the regular queue apply the shared limit before resubmitting.
                entry.update(status="not_submitted", collected=True)
                save_json(path, entry)
                continue
        yield path, entry


def read_results(client, batch, ids):
    """Correlate both result files with the exact IDs submitted in this batch."""
    expected = set(ids)
    results = {}
    for file_id in (batch.output_file_id, batch.error_file_id):
        if not file_id:
            continue
        for line in client.files.content(file_id).content.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            key = item["custom_id"]
            if key not in expected or key in results:
                raise ValueError(f"Unexpected or duplicate custom_id {key} in {batch.id}")
            results[key] = item
    return results


def collect(client, active, submit_only):
    """Poll once. Mark results collected only after the caller checkpoints the CSVs."""
    for path, entry in list(active.items()):
        batch = client.batches.retrieve(entry["batch_id"])
        if batch.input_file_id != entry["input_file_id"]:
            raise ValueError(f"Input file mismatch for batch {batch.id}")
        if batch.status != entry["status"]:
            entry["status"] = batch.status
            save_json(path, entry)
            print(f"{batch.id} {batch.status}", flush=True)
        if batch.status not in TERMINAL:
            continue
        if submit_only and batch.status != "failed":
            del active[path]  # Leave the saved entry available for --collect-only.
            continue
        results = read_results(client, batch, entry["ids"])
        entry.update(output_file_id=batch.output_file_id, error_file_id=batch.error_file_id)
        if batch.errors:
            entry["batch_errors"] = batch.errors.model_dump(exclude_none=True)
        yield entry, results
        entry["collected"] = True
        save_json(path, entry)
        del active[path]
