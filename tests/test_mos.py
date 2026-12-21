"""Offline checks for the two MOS entry points, including the OpenAI wire format."""
import csv
import io
import json
import os
import runpy
import sys
import tempfile
import time
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from email.parser import BytesParser
from pathlib import Path
from threading import Event
from unittest.mock import call, patch

import httpx
from openai import OpenAI
from PIL import Image

import mos
import mos_batch


class OpinionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "results"
        self.output = Path(temp.name) / "reports"
        self.scores = Counter()
        self.calls = []
        self.fail_at = None
        self.files = {}
        self.batches = {}
        self.batch_status = "completed"
        self.events = []
        self.reject = []
        self.statuses = {}
        self.expire_at = None
        self.lose_reply = False
        self.photo("hr/urban100/img_001_SRF_4_HR.png", 100, (19, 17))
        self.photo("msrgan/pixel-only/test/urban100/sr/img_001.png", 10)
        self.photo("msrgan/pixel-only/test/urban100/preview/model.png", 77)
        self.photo("msrgan/pixel-only/test/urban100/preview.png", 77)
        for i in (1, 2):
            self.photo(f"hr/ost300/00{i}.png", 120)
            self.photo(f"msrgan/pixel-only/ost300/sr/00{i}.png", 20 + i)

    def photo(self, path, value, size=(16, 16)):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (value, 0, 0)).save(path)

    def respond(self, request):
        self.assertEqual(request.headers["Authorization"], "Bearer mock-key")
        path = request.url.path
        if path == "/v1/files":
            mime = b"Content-Type: " + request.headers["content-type"].encode()
            parts = BytesParser().parsebytes(mime + b"\r\n\r\n" + request.content).get_payload()
            data = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                    for part in parts}
            file_id = f"file-{len(self.files)}"
            self.files[file_id] = data["file"]
            if data["purpose"] == b"vision":
                self.assertEqual(data["expires_after[seconds]"], b"604800")
            else:
                self.assertEqual(data["purpose"], b"batch")
            return httpx.Response(200, json={"id": file_id, "created_at": int(time.time())})
        if path.startswith("/v1/files/") and path.endswith("/content"):
            return httpx.Response(200, content=self.files[path.split("/")[3]])
        if path == "/v1/batches" and request.method == "GET":
            return httpx.Response(200, json={"object": "list", "data": list(self.batches.values()),
                                            "has_more": False})
        if path.startswith("/v1/batches/"):
            batch = self.batches[path.split("/")[-1]]
            states = self.statuses.get(batch["id"])
            status = states.pop(0) if states else ("failed" if "errors" in batch else self.batch_status)
            self.events.append((batch["id"], status))
            return httpx.Response(200, json={**batch, "status": status})
        self.assertEqual((request.method, path), ("POST", "/v1/batches"))
        spec = json.loads(request.content)
        self.assertEqual(spec["endpoint"], "/v1/responses")
        self.assertEqual(spec["completion_window"], "24h")
        batch_id = f"batch_{len(self.batches)}"
        self.events.append((batch_id, "submit"))
        if self.reject:
            code = self.reject.pop(0)
            error = {"code": code, "message": "Unable to reserve batch capacity."}
            if code == "rate_limit_exceeded":
                return httpx.Response(429, json={"error": error})
            batch = {"id": batch_id, "input_file_id": spec["input_file_id"],
                     "status": "validating", "errors": {"data": [error]}}
            self.batches[batch_id] = batch
            return httpx.Response(200, json=batch)
        lines = self.files[spec["input_file_id"]].splitlines()
        outputs, errors = [], []
        for line in lines:
            item = json.loads(line)
            self.assertEqual((item["method"], item["url"]), ("POST", "/v1/responses"))
            body = self.judge(item["body"])
            if self.expire_at == len(self.calls):
                errors.append({"custom_id": item["custom_id"], "error": {"code": "batch_expired"}})
            else:
                outputs.append({"custom_id": item["custom_id"], "response": {
                    "status_code": 200, "request_id": f"req_{len(self.calls)}", "body": body}})
        batch = {"id": batch_id, "input_file_id": spec["input_file_id"], "status": "validating"}
        for kind, records in [("output", outputs), ("error", errors)]:
            if records:
                file_id = f"file-{len(self.files)}"
                self.files[file_id] = b"\n".join(json.dumps(row).encode() for row in reversed(records))
                batch[kind + "_file_id"] = file_id
        self.batches[batch_id] = batch
        if self.lose_reply:
            raise httpx.ReadTimeout("lost reply", request=request)
        return httpx.Response(200, json=batch)

    def judge(self, body):
        self.assertEqual(body["model"], "gpt-6.1-terra")
        self.assertEqual(body["reasoning"]["effort"], "high")
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertNotIn("seed", body)
        views = []
        for part in body["input"][0]["content"]:
            self.assertEqual(part["detail"], "original")
            binary = self.files[part["file_id"]]
            with Image.open(io.BytesIO(binary)) as image:
                views.append((image.getpixel((0, 0))[0], image.size))
        self.calls.append(views)
        value = views[-1][0]
        if len(self.calls) in (self.fail_at, self.expire_at):
            rating = 7
        else:
            self.scores[value] += 1
            rating = self.scores[value] if value == 10 else 5
        return {
            "created_at": int(time.time()), "id": f"resp_{len(self.calls)}", "status": "completed", "model": body["model"],
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": json.dumps({"rating": rating})}]}],
            "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        }

    def run_cli(self, reference=False, *extra):
        script = mos.ROOT / ("evaluate_mos_reference.py" if reference else "evaluate_mos.py")
        argv = [str(script), "--results", str(self.root), "--output", str(self.output),
                "--workers", "1", *extra]
        with (patch.object(sys, "argv", argv), patch.dict(os.environ, OPENAI_API_KEY="mock-key"),
              patch("mos.OpenAI", side_effect=lambda **kw: OpenAI(
                  **kw, http_client=httpx.Client(transport=httpx.MockTransport(self.respond)))),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            runpy.run_path(str(script), run_name="__main__")

    def rows(self, name):
        with (self.output / name).open(newline="") as file:
            return list(csv.DictReader(file))

    def test_blind_runs_means_and_resume(self):
        self.run_cli(False, "--dry-run")
        self.assertFalse(self.output.exists())
        self.run_cli()
        self.run_cli()
        self.assertEqual(len(self.calls), 30)
        self.assertTrue(all(len(views) == 1 for views in self.calls))
        self.assertEqual(self.scores[100], 5)
        self.assertEqual(self.scores[77], 0)
        base = "independent/msrgan/pixel-only/urban100"
        self.assertEqual(self.rows(f"{base}/per-image.csv")[0]["mos"], "3")
        for run in range(1, 6):
            row = self.rows(f"{base}/run-{run}.csv")[0]
            self.assertEqual(int(row["rating"]), run)
            self.assertEqual(int(row["order_seed"]), 41 + run)
            self.assertEqual(row["reference"], "")
            summary = {r["test_set"]: r for r in self.rows(f"independent/summary-run-{run}.csv")
                       if r["method"] == "msrgan/pixel-only"}
            urban = summary["urban100"]
            self.assertEqual(urban["run"], str(run))
            self.assertEqual(urban["order_seed"], row["order_seed"])
            self.assertEqual(urban["mos"], row["rating"])
            self.assertEqual(self.rows("independent/" + urban["ratings_csv"]), [row])
            self.assertEqual(summary["ALL"]["scored_photos"], "3")
            self.assertAlmostEqual(float(summary["ALL"]["mos"]), (run + 5 + 5) / 3)
        summary = {r["test_set"]: r for r in self.rows("independent/summary.csv")
                   if r["method"] == "msrgan/pixel-only"}
        self.assertEqual(summary["urban100"]["run_2"], "2")
        self.assertAlmostEqual(float(summary["ALL"]["mos"]), (3 + 5 + 5) / 3)
        self.photo("msrgan/pixel-only/ost300/sr/001.png", 40)
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertEqual(len(self.calls), 30)

    def test_reference_order_modcrop_and_partial_resume(self):
        self.fail_at = 3
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        for row in self.rows("reference/summary.csv"):
            self.assertEqual(row["mos"] == "", row["complete_photos"] != row["photos"])
        first = self.rows("reference/summary-run-1.csv")
        pooled = next(row for row in first if row["test_set"] == "ALL")
        self.assertEqual(pooled["scored_photos"], "2")
        self.assertEqual(pooled["mos"], "")
        self.assertTrue((self.output / "reference/summary-run-2.csv").exists())
        self.run_cli(True)
        self.assertEqual(len(self.calls), 16)  # 15 successful ratings plus one invalid answer
        for (hr, hr_size), (sr, sr_size) in self.calls:
            self.assertEqual(hr, 100 if sr == 10 else 120)
            self.assertEqual(hr_size, sr_size)
        self.assertTrue(all(row["mos"] for row in self.rows("reference/summary.csv")))
        for run in range(1, 6):
            for row in self.rows(f"reference/summary-run-{run}.csv"):
                self.assertEqual(row["mode"], "reference")
                self.assertEqual(row["photos"], row["scored_photos"])
                self.assertTrue(row["mos"])

    def test_export_layout_and_bicubic_notebook(self):
        self.photo("bicubic_outputs/ost300/001.png", 60)
        self.photo("msrgan/vgg-0.9/ost300/sr/001.png", 70)
        self.photo("msrgan/vgg-0.9/ost300/preview/hr.png", 77)
        self.photo("msrgan/vgg-0.9/ost300/preview.png", 77)
        self.run_cli(True)
        self.assertEqual(len(self.calls), 25)
        self.assertEqual(self.scores[77], 0)
        paths = {row["method"]: row["ratings_csv"] for row in self.rows("reference/summary-run-1.csv")
                 if row["test_set"] == "ost300"}
        self.assertEqual(paths["msrgan/vgg-0.9"], "msrgan/vgg-0.9/ost300/run-1.csv")
        self.assertEqual(self.rows("reference/" + paths["bicubic"])[0]["image"],
                         "bicubic_outputs/ost300/001.png")

    def test_original_hr_folders_match_export_ids_and_keep_source_paths(self):
        self.photo("hr/DIV2K_valid/0801.png", 100)
        self.photo("msrgan/pixel-only/kaggle-div2k/sr/0801.png", 60)
        (self.root / "hr/ost300").rename(self.root / "hr/OutdoorSceneTest300")
        (self.root / "hr/urban100").rename(self.root / "hr/HIGH x4 URban100")
        blind = mos.discover(self.root, reference=False)
        paired = mos.discover(self.root, reference=True)
        self.assertEqual(len(blind), 8)
        self.assertEqual(len(paired), 4)
        for (_, dataset, key), (_, hr) in paired.items():
            self.assertEqual(hr, blind["hr", dataset, key][0])
        self.run_cli(True)
        row = self.rows("reference/msrgan/pixel-only/urban100/run-1.csv")[0]
        self.assertEqual(row["reference"], "hr/HIGH x4 URban100/img_001_SRF_4_HR.png")

    @patch.object(mos_batch, "MAX_ACTIVE", 3)
    def test_submit_poll_collect_and_expired_request(self):
        self.batch_status = "in_progress"
        self.expire_at = 2
        self.run_cli(True, "--submit-only", "--batch-size", "5")
        self.assertEqual(len(self.batches), 3)
        self.assertEqual(len(self.calls), 15)
        # Three candidates and two distinct HR files shared across all runs.
        self.assertEqual(sum(data.startswith(b"\x89PNG") for data in self.files.values()), 5)
        self.run_cli(True, "--submit-only")
        self.run_cli(True, "--collect-only")
        self.assertEqual(len(self.batches), 3)
        self.batch_status = "expired"
        with self.assertRaises(SystemExit):
            self.run_cli(True, "--collect-only")
        self.assertEqual(len(self.calls), 15)
        self.batch_status = "completed"
        self.run_cli(True)
        self.assertEqual(len(self.calls), 16)
        self.assertEqual(len(self.batches), 4)
        row = self.rows("reference/msrgan/pixel-only/urban100/run-1.csv")[0]
        self.assertIn(row["batch_id"], self.batches)
        self.assertTrue(row["custom_id"].startswith("run-1-"))
        self.assertTrue(row["request_id"].startswith("req_"))

    def test_wait_for_validation_and_retry_same_requests_first(self):
        self.reject = ["token_limit_exceeded", "token_limit_exceeded"]
        self.statuses["batch_0"] = ["validating", "failed"]
        with patch("mos.time.sleep") as wait:
            self.run_cli(True, "--batch-size", "5")
        self.assertEqual(wait.call_args_list, [call(5), call(120), call(120)])
        self.assertEqual(self.events[:7], [
            ("batch_0", "submit"), ("batch_0", "validating"), ("batch_0", "failed"),
            ("batch_1", "submit"), ("batch_1", "failed"),
            ("batch_2", "submit"), ("batch_2", "completed")])
        inputs = [self.files[b["input_file_id"]] for b in self.batches.values()]
        self.assertEqual(len(set(inputs[:3])), 1)
        self.assertEqual(len(self.calls), 15)
        records = [json.loads(p.read_text()) for p in (self.output / "reference/batches").glob("batch-*.json")]
        self.assertTrue(all(r["collected"] for r in records))
        self.assertEqual(sum(r["status"] == "failed" for r in records), 2)
        self.assertTrue(all(row["mos"] for row in self.rows("reference/summary.csv")))

    def test_rate_limit_during_creation(self):
        self.reject = ["rate_limit_exceeded"]
        with patch("mos.time.sleep") as wait:
            self.run_cli()
        wait.assert_called_once_with(120)
        self.assertEqual(len(self.calls), 30)

    def test_invalid_batch_stops_before_next_submission(self):
        self.reject = ["invalid_request_error"]
        with patch("mos.time.sleep") as wait, self.assertRaises(SystemExit):
            self.run_cli(True, "--batch-size", "5")
        wait.assert_not_called()
        self.assertEqual(len(self.batches), 1)
        record = next((self.output / "reference/batches").glob("batch-*.json"))
        self.assertTrue(json.loads(record.read_text())["collected"])

    def test_collect_only_never_retries(self):
        self.batch_status = "in_progress"
        self.run_cli(True, "--submit-only")
        batch = self.batches["batch_0"]
        del batch["output_file_id"]
        batch["errors"] = {"data": [{"code": "token_limit_exceeded"}]}
        with patch("mos.time.sleep") as wait, self.assertRaises(SystemExit):
            self.run_cli(True, "--collect-only")
        wait.assert_not_called()
        self.assertEqual(len(self.batches), 1)

    @patch.object(mos_batch, "MAX_ACTIVE", 3)
    def test_slots_shared_across_evaluators_and_restarts(self):
        self.batch_status = "in_progress"
        self.run_cli(False, "--submit-only", "--batch-size", "15")
        self.scores.clear()  # Restart the mock's 1–5 sequence for the other evaluator.
        self.run_cli(True, "--submit-only", "--batch-size", "5")
        self.run_cli(True, "--submit-only", "--batch-size", "5")
        self.assertEqual(len(self.batches), 3)
        self.assertEqual(len(self.calls), 35)
        self.statuses["batch_0"] = ["completed", "completed"]
        self.run_cli(True, "--submit-only", "--batch-size", "5")
        self.assertEqual(len(self.batches), 4)
        self.assertEqual(len(self.calls), 40)
        self.batch_status = "completed"
        self.run_cli(True)
        self.run_cli()
        self.assertEqual(len(self.calls), 45)

    @patch.object(mos_batch, "MAX_ACTIVE", 3)
    def test_refill_only_after_a_batch_finishes(self):
        self.batch_status = "in_progress"

        def finish(delay):
            self.assertEqual(delay, 60)
            self.assertEqual(len(self.batches), 3)
            self.batch_status = "completed"

        with patch("mos.time.sleep", side_effect=finish) as wait:
            self.run_cli(False, "--batch-size", "8")
        wait.assert_called_once_with(60)
        self.assertLess(self.events.index(("batch_0", "in_progress")), self.events.index(("batch_1", "submit")))
        self.assertLess(self.events.index(("batch_0", "completed")), self.events.index(("batch_3", "submit")))
        self.assertEqual(len(self.calls), 30)

    def test_submission_recovery_and_polling(self):
        self.lose_reply = True
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.lose_reply = False
        self.batch_status = "in_progress"
        with patch("mos_batch.time.sleep", side_effect=lambda delay: setattr(self, "batch_status", "completed")):
            self.run_cli()
        self.assertEqual(len(self.batches), 1)
        self.assertEqual(len(self.calls), 30)
        self.assertTrue(all(row["mos"] for row in self.rows("independent/summary.csv")))

    def test_add_bicubic_after_upload_before_first_submission(self):
        with patch("mos_batch.submit", side_effect=OSError("interrupted before submission")):
            with self.assertRaises(SystemExit):
                self.run_cli()
        before = len(self.files)
        manifest = self.output / "independent/protocol.json"
        original = manifest.read_bytes()
        self.photo("bicubic/ost300/001.png", 60)
        self.run_cli(False, "--dry-run")
        self.assertEqual(manifest.read_bytes(), original)
        self.run_cli(False, "--submit-only")
        uploads = sum(data.startswith(b"\x89PNG") for data in self.files.values())
        self.assertEqual(uploads, before + 1)
        self.assertIn("bicubic/ost300/001.png", json.loads(manifest.read_text())["images"])
        self.assertEqual(self.scores[60], 5)
        self.photo("bicubic/ost300/002.png", 61)
        self.run_cli()
        self.assertEqual(len(self.batches), 2)
        self.assertEqual(self.scores[60], 5)
        self.assertEqual(self.scores[61], 5)

    def test_incremental_baseline_preserves_completed_runs_and_batches(self):
        for reference, mode in [(False, "independent"), (True, "reference")]:
            with self.subTest(mode=mode):
                self.scores.clear()
                self.run_cli(reference)
                root = self.output / mode
                before = len(self.calls)
                uploads = sum(data.startswith(b"\x89PNG") for data in self.files.values())
                originals = {p: p.read_bytes() for p in [*root.rglob("run-*.csv"),
                             *(root / "batches").glob("batch-*.json")]}
                index = self.rows(f"{mode}/requests.csv")
                baseline = f"extra-{mode}"
                value = 75 if reference else 65
                self.photo(f"{baseline}/ost300/sr/001.png", value)
                self.photo(f"{baseline}/urban100/sr/img_001.png", value + 1)
                self.run_cli(reference)
                self.assertEqual(len(self.calls), before + 10)
                self.assertEqual(sum(data.startswith(b"\x89PNG") for data in self.files.values()), uploads + 2)
                self.assertEqual([self.scores[value], self.scores[value + 1]], [5, 5])
                self.assertTrue(all(p.read_bytes() == data for p, data in originals.items()))
                expanded = self.rows(f"{mode}/requests.csv")
                self.assertEqual([row for row in expanded if row["method"] != baseline], index)
                self.assertEqual(len(expanded), len(index) + 10)
                self.photo(f"{baseline}/ost300/sr/002.png", value + 2)
                self.run_cli(reference)
                self.run_cli(reference)
                self.assertEqual(len(self.calls), before + 15)
                final = self.rows(f"{mode}/requests.csv")
                self.assertEqual([row for row in final if not (row["method"] == baseline
                                  and row["id"] == "002")], expanded)
                for run in range(1, 6):
                    rows = self.rows(f"{mode}/{baseline}/ost300/run-{run}.csv")
                    self.assertEqual([row["id"] for row in rows], ["001", "002"])
                summary = next(row for row in self.rows(f"{mode}/summary.csv")
                               if row["method"] == baseline and row["test_set"] == "ALL")
                self.assertEqual((summary["complete_photos"], summary["mos"]), ("3", "5"))

    @patch.object(mos_batch, "MAX_ACTIVE", 1)
    def test_incremental_while_batch_active_and_collect_only(self):
        self.batch_status = "in_progress"
        self.run_cli(True, "--submit-only")
        old = self.rows("reference/requests.csv")
        self.photo("baseline/ost300/001.png", 64)
        self.run_cli(True, "--collect-only")
        self.assertEqual(len(self.batches), 1)
        self.run_cli(True, "--submit-only")
        self.assertEqual(len(self.batches), 1)
        self.assertEqual(len(self.calls), 15)
        self.batch_status = "completed"
        self.run_cli(True)
        self.assertEqual(len(self.batches), 2)
        self.assertEqual(len(self.calls), 20)
        self.assertEqual([r for r in self.rows("reference/requests.csv") if r["method"] != "baseline"], old)
        row = self.rows("reference/msrgan/pixel-only/urban100/run-1.csv")[0]
        self.assertEqual(row["batch_id"], "batch_0")
        self.assertTrue(all(row["mos"] for row in self.rows("reference/summary.csv")))

    def test_additions_cannot_hide_removed_changed_images_or_settings(self):
        self.run_cli(True)
        manifest = self.output / "reference/protocol.json"
        original = manifest.read_bytes()
        self.photo("baseline/ost300/001.png", 64)
        with self.assertRaises(SystemExit):
            self.run_cli(True, "--seed", "99")
        path = self.root / "msrgan/pixel-only/ost300/sr/002.png"
        path.unlink()
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        self.photo(path, 45)
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        self.assertEqual(manifest.read_bytes(), original)
        self.assertEqual(len(self.calls), 15)

    def test_upload_refills_free_worker_and_saves_successes_on_error(self):
        pairs = [(photo, None) for photo, _ in mos.discover(self.root, reference=True).values()]
        first, second, third = [photo for photo, _ in pairs]
        third_started = Event()

        def upload(client, photo, size):
            if photo == first:
                self.assertTrue(third_started.wait(5), "A slow upload blocked the free worker")
                raise OSError("failed upload")
            if photo == third:
                third_started.set()
            return {"id": photo.sha256, "expires_at": time.time() + 604800}

        self.output.mkdir()
        with patch("mos_batch.upload_photo", side_effect=upload), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(OSError, "failed upload"):
                mos_batch.upload_images(None, self.output, pairs, 2)
        cache = json.loads((self.output / "images.json").read_text())
        self.assertEqual({value["id"] for value in cache.values()}, {second.sha256, third.sha256})

    def test_bad_pairs_stop_before_calls(self):
        self.photo("bicubic/ost300/003.png", 10)
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        self.photo("hr/ost300/003.png", 10, (32, 32))
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        self.assertFalse(self.calls)
