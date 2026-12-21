"""Shared image discovery, OpenAI scoring, and resumable MOS reports."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from statistics import mean

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError, RateLimitError
from PIL import Image

import mos_batch


ROOT = Path(__file__).resolve().parent
RUNS = range(1, 6)
HR_DATASETS = {
    "div2k_valid": "kaggle-div2k",
    "outdoorscenetest300": "ost300",
    "high x4 urban100": "urban100",
}
FORMAT = {
    "type": "json_schema", "name": "opinion_score", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False, "required": ["rating"],
        "properties": {"rating": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
    },
}


@dataclass(frozen=True)
class Photo:
    path: Path
    sha256: str
    size: tuple[int, int]


def discover(root, reference):
    """Accept method[/variant]/[test/]dataset/[sr/]id.png and shared hr/dataset/id.png."""
    groups = defaultdict(dict)
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        parts = list(path.relative_to(root).parent.parts)
        if any(p.lower() in {"preview", "lr"} or p.startswith(".") for p in parts):
            continue
        if path.name == "preview.png" or path.name.startswith("."):
            continue
        if parts and parts[-1] in {"sr", "hr"} and len(parts) >= 3:
            parts.pop()
        if len(parts) < 2:
            raise ValueError(f"Expected <method>/<test-set>/<image> under {root}, got {path}")
        dataset = parts.pop()
        if len(parts) > 1 and parts[-1] == "test":
            parts.pop()
        method = "/".join(parts)
        if method in {"bicubic_outputs", "bicubic/bicubic_outputs"}:
            method = "bicubic"
        key = path.stem
        if method.lower() == "hr":
            method = "hr"
            dataset = HR_DATASETS.get(dataset.lower(), dataset)
            key = key.removesuffix("_SRF_4_HR")
        photos = groups[method, dataset]
        if key in photos:
            raise ValueError(f"Duplicate ID: {photos[key].path} and {path}")
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
            photos[key] = Photo(path, hashlib.sha256(data).hexdigest(), image.size)

    jobs = {}
    for (method, dataset), photos in groups.items():
        if reference and method == "hr":
            continue
        for key, photo in photos.items():
            hr = None
            if reference:
                hr = groups.get(("hr", dataset), {}).get(key)
                if hr is None:
                    raise ValueError(f"Missing HR for {photo.path}. Expected {root}/hr/{dataset}/{key}.png")
                aligned = tuple(n - n % 4 for n in hr.size)
                if photo.size not in (hr.size, aligned):
                    raise ValueError(f"Misaligned images: {photo.path} {photo.size}, {hr.path} {hr.size}")
            jobs[method, dataset, key] = (photo, hr)
    if not jobs:
        raise ValueError(f"No candidates in {root}. Add <method>/<test-set>/<id>.png files.")
    return jobs


def request_index(jobs, root, protocol):
    """Include every planned ID so even failed requests can be traced to an image."""
    # Older manifests have one original shuffle. Append later groups without
    # moving any request already recorded in a batch, CSV, or previous index.
    additions = protocol.get("image_additions", [])
    group_for = {path: i for i, paths in enumerate(additions, 1) for path in paths}
    groups = [[] for _ in range(len(additions) + 1)]
    for job in sorted(jobs):
        path = str(jobs[job][0].path.relative_to(root))
        groups[group_for.get(path, 0)].append(job)
    rows = {}
    for run, seed in zip(RUNS, protocol["order_seeds"]):
        rng = random.Random(seed)
        order = []
        for group in groups:
            shuffled = group.copy()
            rng.shuffle(shuffled)
            order.extend(shuffled)
        for position, job in enumerate(order, 1):
            method, dataset, key = job
            photo, hr = jobs[job]
            digest = hashlib.sha256(json.dumps(job).encode()).hexdigest()[:32]
            custom_id = f"run-{run}-{digest}"
            rows[custom_id] = {
                "custom_id": custom_id, "method": method, "test_set": dataset, "id": key,
                "run": run, "order_seed": seed, "position": position,
                "image": str(photo.path.relative_to(root)),
                "reference": str(hr.path.relative_to(root)) if hr else "",
            }
    return rows


def batch_bodies(pending, images, protocol):
    for custom_id, (photo, hr) in pending.items():
        content = []
        for source in (hr, photo):
            if source:
                image = images[mos_batch.image_key(source, photo.size)]
                content.append({"type": "input_image", "detail": protocol["detail"], "file_id": image["id"]})
        yield custom_id, {
            "model": protocol["model"], "instructions": protocol["prompt"],
            "input": [{"role": "user", "content": content}], "store": False,
            "reasoning": {"effort": protocol["reasoning"]}, "text": {"format": protocol["format"]},
        }


def parse_rating(item):
    response = item.get("response") or {}
    body = response.get("body") or {}
    if response.get("status_code") != 200 or body.get("status") != "completed":
        error = item.get("error") or body.get("error") or body.get("status") or "Missing response"
        raise ValueError(str(error))
    text = "".join(part["text"] for message in body["output"] if message["type"] == "message"
                   for part in message["content"] if part["type"] == "output_text")
    answer = json.loads(text)
    rating = answer.get("rating") if isinstance(answer, dict) else None
    if type(rating) is not int or rating not in range(1, 6):
        raise ValueError(f"Invalid rating from response {body['id']}")
    usage = body.get("usage") or {}
    return {
        "rating": rating, "model": body["model"], "response_id": body["id"],
        "request_id": response.get("request_id", ""),
        "utc": datetime.fromtimestamp(body["created_at"], timezone.utc).isoformat(),
        "input_tokens": usage.get("input_tokens", ""), "output_tokens": usage.get("output_tokens", ""),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run_path(output, method, dataset, run):
    return output / method / dataset / f"run-{run}.csv"


def load_ratings(output, jobs, protocol):
    ratings = defaultdict(dict)
    for method, dataset in sorted({(m, d) for m, d, _ in jobs}):
        for run, seed in zip(RUNS, protocol["order_seeds"]):
            path = run_path(output, method, dataset, run)
            if not path.exists():
                continue
            rows = ratings[method, dataset, run]
            with path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    key = row["id"]
                    row["rating"] = int(row["rating"])
                    if (row["run"] != str(run) or row["order_seed"] != str(seed)
                            or (method, dataset, key) not in jobs or key in rows
                            or row["rating"] not in range(1, 6)):
                        raise ValueError(f"Invalid saved rating for {key} in {path}")
                    rows[key] = row
    return ratings


def report(output, jobs, ratings, protocol):
    sets = defaultdict(list)
    methods = defaultdict(list)
    for method, dataset, key in jobs:
        row = {"id": key}
        scores = []
        for run in RUNS:
            result = ratings[method, dataset, run].get(key)
            row[f"run_{run}"] = result["rating"] if result else ""
            if result:
                scores.append(result["rating"])
        row["mos"] = mean(scores) if len(scores) == len(RUNS) else ""
        sets[method, dataset].append(row)
        methods[method].append(row)

    summary = []
    by_run = defaultdict(list)
    for (method, dataset), rows in sets.items():
        write_csv(output / method / dataset / "per-image.csv", rows)
    for method, rows in methods.items():
        sets[method, "ALL"] = rows
    for (method, dataset), rows in sets.items():
        result = {"method": method, "test_set": dataset, "photos": len(rows),
                  "complete_photos": sum(row["mos"] != "" for row in rows)}
        means = []
        for run, seed in zip(RUNS, protocol["order_seeds"]):
            col = f"run_{run}"
            values = [row[col] for row in rows if row[col] != ""]
            result[col] = mean(values) if len(values) == len(rows) else ""
            if result[col] != "":
                means.append(result[col])
            by_run[run].append({
                "mode": protocol["mode"], "judge": protocol["model"], "run": run,
                "order_seed": seed, "method": method, "test_set": dataset,
                "photos": len(rows), "scored_photos": len(values), "mos": result[col],
                "ratings_csv": str(run_path(output, method, dataset, run).relative_to(output))
                if dataset != "ALL" else "",
            })
        result["mos"] = mean(means) if len(means) == len(RUNS) else ""
        summary.append(result)
    write_csv(output / "summary.csv", summary)
    for run, rows in by_run.items():
        if any(row["scored_photos"] for row in rows):
            write_csv(output / f"summary-run-{run}.csv", rows)


def save_batch(entry, results, index, ratings, output):
    failures = {}
    changed = set()
    errors = entry.get("batch_errors", {}).get("data") or []
    reason = " | ".join(f"{e.get('code')}: {e.get('message')}" for e in errors)
    for custom_id in entry["ids"]:
        row = index[custom_id]
        method, dataset, run, key = row["method"], row["test_set"], row["run"], row["id"]
        rows = ratings[method, dataset, run]
        if key in rows:
            continue  # Restarted after writing some of this batch's CSVs.
        if custom_id not in results:
            failures[custom_id] = reason or f"No result ({entry['status']})"
            continue
        try:
            score = parse_rating(results[custom_id])
        except (KeyError, TypeError, ValueError) as exc:
            failures[custom_id] = str(exc)
            continue
        rows[key] = {**row, "batch_id": entry["batch_id"], **score}
        changed.add((method, dataset, run))
    for group in changed:
        rows = sorted(ratings[group].values(), key=lambda row: int(row["position"]))
        write_csv(run_path(output, *group), rows)
    entry["failures"] = failures
    detail = reason or f"{len(failures)} missing or invalid"
    print(f"{entry['batch_id']} {entry['status']}: {detail}", flush=True)


def run_batches(client, args, jobs, output, ratings, protocol):
    directory = output / "batches"
    directory.mkdir(exist_ok=True)
    index = request_index(jobs, args.results, protocol)
    write_csv(output / "requests.csv", list(index.values()))
    active = dict(mos_batch.outstanding(client, directory, args.collect_only))
    reserved = {key for entry in active.values() for key in entry["ids"]}
    if not reserved.issubset(index):
        raise ValueError(f"Batch IDs do not match the evaluation in {output}")
    pending = {}
    for custom_id, row in index.items():
        method, dataset, key = row["method"], row["test_set"], row["id"]
        if custom_id not in reserved and key not in ratings[method, dataset, row["run"]]:
            pending[custom_id] = jobs[method, dataset, key]
    failed = 0
    stop_submission = False
    while active or pending:
        retry = {}
        for entry, results in mos_batch.collect(client, active, args.submit_only):
            save_batch(entry, results, index, ratings, output)
            errors = entry.get("batch_errors", {}).get("data") or []
            if (not args.collect_only and entry["status"] == "failed" and not results
                    and all(error.get("code") in mos_batch.RETRYABLE_ERRORS for error in errors)):
                for key in entry["failures"]:
                    row = index[key]
                    retry[key] = jobs[row["method"], row["test_set"], row["id"]]
            else:
                failed += len(entry["failures"])
                if entry["status"] == "failed" and entry["failures"] and not args.collect_only:
                    # Checkpoint the failure before stopping further submissions.
                    stop_submission = True
            report(output, jobs, ratings, protocol)
        if stop_submission:
            break
        if args.collect_only:
            if active:
                print(f"{len(active)} batches pending", flush=True)
            break
        if retry:
            pending = {**retry, **pending}
            print(f"Retrying {len(retry)} rejected ratings in {mos_batch.RETRY_SECONDS}s.", flush=True)
            time.sleep(mos_batch.RETRY_SECONDS)
            continue
        # A batch ID alone does not mean the API has accepted the input file.
        if any(b["status"] == "validating" for b in active.values()):
            time.sleep(min(5, args.poll_seconds))
            continue
        if pending and len(active) < mos_batch.MAX_ACTIVE:
            group = dict(islice(pending.items(), args.batch_size))
            images = mos_batch.upload_images(client, directory, group.values(), args.workers)
            bodies = batch_bodies(group, images, protocol)
            try:
                submitted = mos_batch.submit(client, directory, bodies, args.batch_size, len(active))
            except RateLimitError as exc:
                if exc.code == "insufficient_quota":
                    raise
                print(f"{exc}. Retrying in {mos_batch.RETRY_SECONDS}s.", flush=True)
                time.sleep(mos_batch.RETRY_SECONDS)
                continue
            if submitted:
                path, entry = submitted
                active[path] = entry
                for key in entry["ids"]:
                    del pending[key]
                continue  # Check this submission before attempting the next one.
        if args.submit_only:
            print(f"{len(active)} batches pending, {len(pending)} ratings still local.", flush=True)
            break
        if active or pending:
            print(f"{len(active)} batches pending, {len(pending)} ratings waiting for a slot.", flush=True)
            time.sleep(args.poll_seconds)
    if failed:
        raise ValueError(f"{failed} ratings missing. See {directory} for errors. "
                         "Rerun the original command to submit only missing ratings.")
    if args.collect_only and pending:
        print(f"{len(pending)} ratings need submission. Rerun without --collect-only.")


def evaluate(args, prompt, jobs, output):
    protocol = {
        "mode": args.mode, "model": args.model, "prompt": prompt, "format": FORMAT,
        "api": "batch", "detail": "original", "reasoning": "high",
        "order_seeds": [args.seed + i - 1 for i in RUNS],
        "images": {str(photo.path.relative_to(args.results)): photo.sha256
                   for pair in jobs.values() for photo in pair if photo},
    }
    manifest = output / "protocol.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    if saved is not None:
        if "image_additions" in saved:
            protocol["image_additions"] = saved["image_additions"]
        old_images = saved["images"]
        if {**protocol, "images": old_images} != saved:
            raise ValueError(f"Settings differ from {manifest}. Choose a new --output directory.")
        for path, digest in old_images.items():
            if protocol["images"].get(path) != digest:
                raise ValueError(f"Missing or changed image: {path}. Restore it or choose a new --output directory.")
        added = sorted(protocol["images"].keys() - old_images.keys())
        if added:
            protocol["image_additions"] = [*saved.get("image_additions", []), added]
            candidates = sum(str(photo.path.relative_to(args.results)) not in old_images
                             for photo, _ in jobs.values())
            print(f"Found {candidates} new candidates ({candidates * len(RUNS)} new ratings).")
    ratings = load_ratings(output, jobs, protocol)
    done = sum(len(rows) for rows in ratings.values())
    if done and not manifest.exists():
        raise ValueError(f"Cannot verify saved ratings without {manifest}. Choose a new --output.")
    total = len(jobs) * len(RUNS)
    print(f"{args.mode}: {len(jobs)} images × {len(RUNS)} runs = {total} ratings. "
          f"{done} saved, {total - done} pending. Output: {output}", flush=True)
    if args.dry_run:
        print(f"Unsaved ratings: {math.ceil((total - done) / args.batch_size)} batches of up to "
              f"{args.batch_size} before accounting for active jobs and file-size splitting. Judge: {args.model}.")
        return
    if done == total:
        report(output, jobs, ratings, protocol)
        return
    if args.collect_only and not manifest.exists():
        raise ValueError(f"No batch submission found in {output}.")
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY in the environment or the repo's .env file.")
    if saved != protocol:
        mos_batch.save_json(manifest, protocol)
        if saved is not None:
            report(output, jobs, ratings, protocol)
    with OpenAI(api_key=key, timeout=120) as client:
        run_batches(client, args, jobs, output, ratings, protocol)


def main(mode, prompt, argv=None):
    default_root = ROOT / "results"
    if not default_root.is_dir():
        default_root = ROOT.parent / "results"
    parser = argparse.ArgumentParser(description=f"Five-pass {mode} opinion scoring via the OpenAI Batch API.")
    parser.add_argument("--results", type=Path, default=default_root, help="Root of the method folders")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/mos", help="Parent of mode reports")
    parser.add_argument("--model", default="gpt-6.1-terra")
    parser.add_argument("--workers", type=int, default=12, help="Maximum concurrent image uploads (default 12)")
    parser.add_argument("--batch-size", type=int, default=500, help="Maximum ratings per JSONL batch")
    parser.add_argument("--poll-seconds", type=int, default=60, help="Delay between batch status checks")
    parser.add_argument("--seed", type=int, default=42, help="First shuffle seed (image order only)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit-only", action="store_true", help="Fill available slots and exit after validation")
    action.add_argument("--collect-only", action="store_true", help="Fetch finished batches once without submitting")
    action.add_argument("--dry-run", action="store_true", help="Check images and count calls offline")
    args = parser.parse_args(argv)
    args.mode = mode
    if not 1 <= args.batch_size <= mos_batch.MAX_REQUESTS:
        parser.error(f"--batch-size must be between 1 and {mos_batch.MAX_REQUESTS}")
    if args.poll_seconds < 1:
        parser.error("--poll-seconds must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        jobs = discover(args.results, mode == "reference")
        output = args.output / mode
        if args.dry_run:
            evaluate(args, prompt, jobs, output)
            return
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"Another evaluator is writing to {output}")
            evaluate(args, prompt, jobs, output)
    except (OSError, ValueError, OpenAIError) as exc:
        parser.error(str(exc))
