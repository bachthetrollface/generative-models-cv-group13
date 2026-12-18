"""Shared image discovery, OpenAI scoring, and resumable MOS reports."""
import argparse
import base64
import csv
import fcntl
import hashlib
import io
import json
import os
import random
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError
from PIL import Image


ROOT = Path(__file__).resolve().parent
RUNS = range(1, 6)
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


def image_part(photo, size):
    data = photo.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != photo.sha256:
        raise ValueError(f"Image changed during evaluation: {photo.path}")
    with Image.open(io.BytesIO(data)) as image:
        # Match div2k.read_pair's top-left x4 grid when the raw HR has extra edge pixels.
        if image.size != size:
            image = image.crop((0, 0, *size))
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG", compress_level=1)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "input_image", "detail": "original", "image_url": f"data:image/png;base64,{encoded}"}


def rate(client, model, prompt, photo, hr):
    content = []
    if hr:
        content.append(image_part(hr, photo.size))
    content.append(image_part(photo, photo.size))
    response = client.responses.create(
        model=model, instructions=prompt, input=[{"role": "user", "content": content}],
        reasoning={"effort": "low"}, text={"format": FORMAT}, store=False,
    )
    if response.status != "completed" or not response.output_text:
        raise ValueError(f"Response {response.id} produced no usable rating ({response.status})")
    answer = json.loads(response.output_text)
    rating = answer.get("rating") if isinstance(answer, dict) else None
    if type(rating) is not int or rating not in range(1, 6):
        raise ValueError(f"Invalid rating from response {response.id}")
    return {
        "rating": rating, "model": response.model, "response_id": response.id,
        "utc": datetime.now(timezone.utc).isoformat(),
        "input_tokens": response.usage.input_tokens if response.usage else "",
        "output_tokens": response.usage.output_tokens if response.usage else "",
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


def score_pass(client, args, prompt, jobs, ratings, run, seed):
    """Stop submitting on error, then drain and checkpoint the other in-flight requests."""
    order = sorted(jobs)
    random.Random(seed).shuffle(order)
    pending = ((i, (method, dataset, key))
               for i, (method, dataset, key) in enumerate(order, 1)
               if key not in ratings[method, dataset, run])
    active = {}
    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            while not errors and len(active) < args.workers:
                task = next(pending, None)
                if task is None:
                    break
                position, job = task
                future = pool.submit(rate, client, args.model, prompt, *jobs[job])
                active[future] = (position, job)
            if not active:
                break
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                position, job = active.pop(future)
                photo, hr = jobs[job]
                try:
                    result = future.result()
                except (OpenAIError, OSError, ValueError) as exc:
                    errors.append(f"Run {run}, {photo.path}: {exc}")
                    continue
                yield job, {
                    "id": job[2], "run": run, "order_seed": seed, "position": position,
                    "image": str(photo.path.relative_to(args.results)),
                    "reference": str(hr.path.relative_to(args.results)) if hr else "",
                    **result,
                }
    if errors:
        raise ValueError("\n".join(errors))


def evaluate(args, prompt, jobs, output):
    protocol = {
        "mode": args.mode, "model": args.model, "prompt": prompt, "format": FORMAT,
        "detail": "original", "reasoning": "low", "order_seeds": [args.seed + i - 1 for i in RUNS],
        "images": {str(photo.path.relative_to(args.results)): photo.sha256
                   for pair in jobs.values() for photo in pair if photo},
    }
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError(f"Images or settings differ from {manifest}. Choose a new --output directory.")
    ratings = load_ratings(output, jobs, protocol)
    done = sum(len(rows) for rows in ratings.values())
    if done and not manifest.exists():
        raise ValueError(f"Cannot verify saved ratings without {manifest}. Choose a new --output.")
    total = len(jobs) * len(RUNS)
    print(f"{args.mode}: {len(jobs)} images × {len(RUNS)} runs = {total} ratings. "
          f"{done} saved, {total - done} pending. Output: {output}", flush=True)
    if args.dry_run:
        return
    if done == total:
        report(output, jobs, ratings, protocol)
        return
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY in the environment or the repo's .env file.")
    if not manifest.exists():
        tmp = manifest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
        tmp.replace(manifest)
    with OpenAI(api_key=key, timeout=120) as client:
        for run, seed in zip(RUNS, protocol["order_seeds"]):
            try:
                for job, row in score_pass(client, args, prompt, jobs, ratings, run, seed):
                    method, dataset, image_id = job
                    rows = ratings[method, dataset, run]
                    rows[image_id] = row
                    write_csv(run_path(output, method, dataset, run), list(rows.values()))
                    done += 1
                    if done % 25 == 0 or done == total:
                        print(f"Saved {done}/{total} ratings", flush=True)
            finally:
                report(output, jobs, ratings, protocol)


def main(mode, prompt, argv=None):
    default_root = ROOT / "results"
    if not default_root.is_dir():
        default_root = ROOT.parent / "results"
    parser = argparse.ArgumentParser(description=f"Five-pass {mode} opinion scoring with OpenAI vision.")
    parser.add_argument("--results", type=Path, default=default_root, help="Root of the method folders")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/mos", help="Parent of mode reports")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--workers", type=int, default=4, help="Maximum concurrent requests")
    parser.add_argument("--seed", type=int, default=42, help="First shuffle seed (image order only)")
    parser.add_argument("--dry-run", action="store_true", help="Check images and count calls offline")
    args = parser.parse_args(argv)
    args.mode = mode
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
