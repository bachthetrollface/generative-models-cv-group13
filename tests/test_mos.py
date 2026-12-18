"""Offline checks for the two MOS entry points, including the OpenAI wire format."""
import base64
import csv
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import OpenAI
from PIL import Image

import mos


class OpinionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "results"
        self.output = Path(temp.name) / "reports"
        self.scores = Counter()
        self.calls = []
        self.fail_at = None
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
        body = json.loads(request.content)
        self.assertEqual(body["model"], "gpt-6.2-sol")
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertNotIn("seed", body)
        views = []
        for part in body["input"][0]["content"]:
            self.assertEqual(part["detail"], "original")
            binary = base64.b64decode(part["image_url"].split(",")[1])
            with Image.open(io.BytesIO(binary)) as image:
                views.append((image.getpixel((0, 0))[0], image.size))
        self.calls.append(views)
        value = views[-1][0]
        if self.fail_at == len(self.calls):
            rating = 7
        else:
            self.scores[value] += 1
            rating = self.scores[value] if value == 10 else 5
        return httpx.Response(200, json={
            "id": f"resp_{len(self.calls)}", "status": "completed", "model": body["model"],
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": json.dumps({"rating": rating})}]}],
            "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        })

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
        self.assertTrue(all(row["mos"] == "" for row in self.rows("reference/summary.csv")))
        first = self.rows("reference/summary-run-1.csv")
        pooled = next(row for row in first if row["test_set"] == "ALL")
        self.assertEqual(pooled["scored_photos"], "2")
        self.assertEqual(pooled["mos"], "")
        self.assertFalse((self.output / "reference/summary-run-2.csv").exists())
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

    def test_bad_pairs_stop_before_calls(self):
        self.photo("bicubic/ost300/003.png", 10)
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        self.photo("hr/ost300/003.png", 10, (32, 32))
        with self.assertRaises(SystemExit):
            self.run_cli(True)
        self.assertFalse(self.calls)
