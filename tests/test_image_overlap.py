"""Offline CLI tests for calibration and evaluation image overlap."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_image_overlap.py"


class ImageOverlap(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "report"
        for color in ("red", "blue", "green"):
            Image.new("RGB", (3, 2), color).save(self.root / f"{color}.png")

    def manifest(self, name, *rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({"images": row}) + "\n" for row in rows), encoding="utf-8")
        return path

    def audit(self, pools, tests, image_root=None, fail=False):
        cmd = [sys.executable, str(SCRIPT), "--calibration", *map(str, pools),
               "--image-root", str(image_root or self.root), "--out", str(self.out)]
        for split, path in tests:
            cmd.extend(["--test", f"{split}={path}"])
        result = subprocess.run(cmd, capture_output=True, text=True)
        if fail:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.out / "summary.json").exists())
            self.assertFalse((self.out / "matches.csv").exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "matches.csv").open(encoding="utf-8", newline="") as f:
            matches = list(csv.DictReader(f))
        return json.loads((self.out / "summary.json").read_text(encoding="utf-8")), matches

    def test_repeated_images_across_pools_and_splits(self):
        small = self.manifest("1k/vqa.jsonl", ["red.png", "blue.png"])
        large = self.manifest("3k/vqa.jsonl", ["red.png"], ["blue.png"])
        test_a = self.manifest("a.jsonl", ["blue.png", "green.png"], ["green.png", "blue.png"])
        test_b = self.manifest("b.jsonl", ["blue.png"])
        summary, matches = self.audit([small, large], [("A", test_a), ("B", test_b)])
        self.assertEqual(summary["distinct_images"], 1)
        self.assertEqual(summary["byte_identical_images"], 1)
        self.assertEqual(summary["calibration_rows"], 2)
        self.assertEqual(summary["by_split"]["A"]["calibration_rows"], 2)
        self.assertEqual(summary["by_split"]["B"]["distinct_images"], 1)
        self.assertEqual(summary["scanned"]["calibration_rows"], 3)
        self.assertEqual(len({m["calibration_file"] for m in matches}), 2)
        self.assertCountEqual(
            [(m["calibration_row"], m["image_index"], m["split"], m["test_row"],
              m["test_image_index"], m["same_bytes"]) for m in matches],
            [(row, idx, split, test_row, test_idx, "true")
             for row, idx in [("0", "1"), ("1", "0")]
             for split, test_row, test_idx in [("A", "0", "0"), ("A", "1", "1"), ("B", "0", "0")]],
        )

    def test_zip_and_exif_normalized_pixels(self):
        image = Image.new("RGB", (2, 3), "red")
        image.putpixel((0, 1), (0, 0, 255))
        exif = Image.Exif()
        exif[274] = 6
        image.save(self.root / "tagged.png", exif=exif)
        image.transpose(Image.Transpose.ROTATE_270).save(self.root / "upright.png")
        archive = self.root / "image.zip"
        with ZipFile(archive, "w") as z:
            z.write(self.root / "tagged.png", "image/tagged.png")
        pool = self.manifest("chart.jsonl", ["image/tagged.png"])
        test = self.manifest("test.jsonl", ["upright.png"])
        summary, matches = self.audit([pool], [("chart", test)], archive)
        self.assertEqual(summary["distinct_images"], 1)
        self.assertEqual(summary["byte_identical_images"], 0)
        self.assertEqual([m["same_bytes"] for m in matches], ["false"])

    def test_no_overlap(self):
        # An identical sequence of RGB values with a different shape is a different image.
        Image.new("RGB", (2, 3), "blue").save(self.root / "portrait.png")
        pool = self.manifest("pool.jsonl", ["blue.png"])
        test = self.manifest("test.jsonl", ["portrait.png"])
        summary, matches = self.audit([pool], [("test", test)])
        self.assertEqual(summary["distinct_images"], 0)
        self.assertEqual(matches, [])

    def test_missing_image_after_match(self):
        pool = self.manifest("pool.jsonl", ["blue.png"])
        test = self.manifest("test.jsonl", ["blue.png"], ["missing.png"])
        self.audit([pool], [("test", test)], fail=True)

    def test_empty_shard_and_duplicate_inputs(self):
        pool = self.manifest("pool.jsonl", ["blue.png"])
        empty = self.manifest("empty.jsonl")
        test = self.manifest("test.jsonl", ["blue.png"])
        self.audit([pool, empty], [("test", test)], fail=True)
        self.audit([pool], [("test", test), ("other", test)], fail=True)
        self.audit([pool, pool], [("test", test)], fail=True)

    def test_input_outside_image_root(self):
        (self.root / "images").mkdir()
        pool = self.manifest("pool.jsonl", ["../red.png"])
        test = self.manifest("test.jsonl", ["red.png"])
        self.audit([pool], [("test", test)], image_root=self.root / "images", fail=True)

    def test_parquet_with_embedded_images(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("Parquet support requires pyarrow")
        images = [{"path": "unused.png", "bytes": (self.root / name).read_bytes()}
                  for name in ("green.png", "red.png")]
        tests = [("chart", self.root / f"test-{i}.parquet") for i in range(2)]
        for _, path in tests:
            pq.write_table(pa.table({"image": images}), path)
        pool = self.manifest("chart.jsonl", ["red.png"])
        summary, matches = self.audit([pool], tests)
        self.assertEqual(summary["distinct_images"], 1)
        self.assertEqual(summary["by_split"]["chart"]["test_rows"], 2)
        self.assertEqual(summary["scanned"]["test_rows_by_split"], {"chart": 4})
        self.assertEqual([m["test_row"] for m in matches], ["1", "1"])


if __name__ == "__main__":
    unittest.main()
