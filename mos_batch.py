"""Upload vision inputs once, submit Responses JSONL and collect unordered Batch API results."""
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image


ENDPOINT = "/v1/responses"
MAX_BYTES = 190_000_000
MAX_REQUESTS = 50_000
DAY = 86400
TERMINAL = {"completed", "failed", "expired", "cancelled"}


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def upload_photo(client, photo, size):
    data = photo.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != photo.sha256:
        raise ValueError(f"Image changed during evaluation: {photo.path}")
    with Image.open(io.BytesIO(data)) as image:
        # Match the top-left x4 grid used in div2k.read_pair.
        if image.size != size:
            image = image.crop((0, 0, *size))
        rgb = image.convert("RGB")
        rgb.info.clear()
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", compress_level=1)
    uploaded = client.files.create(
        file=("image.png", buf.getvalue(), "image/png"), purpose="vision",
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
    # Limit concurrent uploads and checkpoint completed files on the main thread.
    keys = list(needed)
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(keys), workers):
            group = keys[start:start + workers]
            uploads = {key: pool.submit(upload_photo, client, *needed[key]) for key in group}
            for key, future in uploads.items():
                cache[key] = future.result()
            save_json(path, cache)
            if start % 100 == 0 or start + workers >= len(keys):
                print(f"Uploaded {start + len(group)}/{len(keys)} images", flush=True)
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


def create_batch(client, path, entry):
    # A lost HTTP reply may still mean a paid batch exists. Disable SDK retries for creation.
    batch = client.with_options(max_retries=0).batches.create(
        input_file_id=entry["input_file_id"], endpoint=ENDPOINT, completion_window="24h",
    )
    entry.update(batch_id=batch.id, status=batch.status)
    save_json(path, entry)
    print(f"Submitted {batch.id} ({len(entry['ids'])} ratings)", flush=True)


def submit(client, directory, requests, batch_size):
    for ids, data in input_files(requests, batch_size):
        uploaded = client.files.create(file=("ratings.jsonl", data, "application/jsonl"), purpose="batch")
        path = directory / f"batch-{uploaded.id}.json"
        entry = {"input_file_id": uploaded.id, "ids": ids, "status": "submitting"}
        save_json(path, entry)
        create_batch(client, path, entry)
        yield path, entry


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
                create_batch(client, path, entry)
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


def collect(client, active, poll_seconds, collect_only):
    """Persist terminal status only after the caller checkpoints the corresponding CSVs."""
    while active:
        for path, entry in list(active.items()):
            batch = client.batches.retrieve(entry["batch_id"])
            if batch.input_file_id != entry["input_file_id"]:
                raise ValueError(f"Input file mismatch for batch {batch.id}")
            if batch.status != entry["status"]:
                entry["status"] = batch.status
                save_json(path, entry)
            if batch.status not in TERMINAL:
                continue
            results = read_results(client, batch, entry["ids"])
            entry.update(output_file_id=batch.output_file_id, error_file_id=batch.error_file_id)
            if batch.errors:
                entry["batch_errors"] = batch.errors.model_dump(exclude_none=True)
            yield entry, results
            entry["collected"] = True
            save_json(path, entry)
            del active[path]
        if active:
            print(f"{len(active)} batches pending", flush=True)
            if collect_only:
                break
            time.sleep(poll_seconds)
