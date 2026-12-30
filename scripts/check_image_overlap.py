#!/usr/bin/env python3
"""Find exact image overlap between calibration JSONLs and named test splits, offline."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageOps


FIELDS = ("split", "calibration_file", "calibration_row", "image_index", "calibration_image",
          "test_file", "test_row", "test_image_index", "same_bytes",
          "rgb_sha256", "calibration_sha256", "test_sha256")


def fingerprint(data):
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    # Include dimensions so reshaping the same RGB stream cannot produce a match.
    pixels = hashlib.sha256(str(image.size).encode("ascii"))
    pixels.update(image.tobytes())
    return pixels.hexdigest(), hashlib.sha256(data).hexdigest()


def json_images(path):
    with path.open(encoding="utf-8") as stream:
        for row, line in enumerate(stream):
            try:
                names = json.loads(line)["images"]
                if not isinstance(names, list) or not names:
                    raise ValueError("expected a nonempty images list")
                for index, name in enumerate(names):
                    if not isinstance(name, str) or not name.strip():
                        raise ValueError("expected an image path")
                    yield row, index, name
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} line {row + 1}: {exc}") from exc


def local_image(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"image outside image root: {name}")
    return path.read_bytes()


def parquet_images(path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Parquet test files require pyarrow") from exc
    row = 0
    with pq.ParquetFile(path) as table:
        if "image" not in table.schema_arrow.names:
            raise ValueError(f"{path}: missing image column")
        for batch in table.iter_batches(columns=["image"], batch_size=32):
            for value in batch.column(0).to_pylist():
                data = value.get("bytes") if isinstance(value, dict) else value
                if not isinstance(data, bytes) or not data:
                    raise ValueError(f"{path} row {row}: expected embedded image bytes")
                yield row, 0, data
                row += 1


def test_images(path):
    if path.suffix.lower() == ".parquet":
        yield from parquet_images(path)
    elif path.suffix.lower() == ".jsonl":
        root = path.parent.resolve()
        for row, index, name in json_images(path):
            yield row, index, local_image(root, name)
    else:
        raise ValueError(f"{path}: expected .jsonl or .parquet")


def file_labels(paths):
    # Keep pool subdirectories, without exposing the host's absolute paths.
    stats = [p.stat() for p in paths]
    if len({(s.st_dev, s.st_ino) for s in stats}) != len(paths):
        raise ValueError("duplicate input file on the same side of the comparison")
    parent = Path(os.path.commonpath([p.parent for p in paths]))
    return {p: p.relative_to(parent).as_posix() for p in paths}


def calibration_index(files, root, workers):
    refs = defaultdict(list)
    rows = 0
    for path, label in file_labels(files).items():
        before = rows
        for row, index, name in json_images(path):
            refs[name].append((label, row, index))
            rows += index == 0
        if rows == before:
            raise ValueError(f"{path}: no calibration images")

    result = defaultdict(list)
    with (ZipFile(root) if root.is_file() else nullcontext()) as archive:
        def load(name):
            try:
                data = archive.read(name) if archive else local_image(root, name)
                return fingerprint(data)
            except (KeyError, OSError, ValueError, BadZipFile) as exc:
                raise ValueError(f"cannot read calibration image {name}: {exc}") from exc

        with ThreadPoolExecutor(workers) as pool:
            for name, (rgb, raw) in zip(refs, pool.map(load, refs)):
                display = name if archive else (root / name).resolve().relative_to(root).as_posix()
                for label, row, index in refs[name]:
                    result[rgb].append((label, row, index, display, raw))
    return result, rows


def counts(matches):
    return dict(
        distinct_images=len({m["rgb_sha256"] for m in matches}),
        byte_identical_images=len({m["rgb_sha256"] for m in matches if m["same_bytes"] == "true"}),
        calibration_rows=len({(m["calibration_file"], m["calibration_row"]) for m in matches}),
        test_rows=len({(m["test_file"], m["test_row"]) for m in matches}),
        image_pairs=len(matches),
    )


def scan(files, root, tests, workers):
    labels = file_labels([path for _, path in tests])
    index, n_rows = calibration_index(files, root, workers)
    matches = []
    split_rows = defaultdict(int)
    for split, path in tests:
        seen = 0
        for row, slot, data in test_images(path):
            seen += slot == 0
            try:
                rgb, digest = fingerprint(data)
            except (ValueError, OSError) as exc:
                raise ValueError(f"{path} row {row}: {exc}") from exc
            for src, offset, pos, name, raw in index.get(rgb, ()):
                matches.append(dict(
                    split=split, calibration_file=src, calibration_row=offset, image_index=pos,
                    calibration_image=name, test_file=labels[path], test_row=row, test_image_index=slot,
                    same_bytes=str(raw == digest).lower(), rgb_sha256=rgb,
                    calibration_sha256=raw, test_sha256=digest,
                ))
        if not seen:
            raise ValueError(f"{path}: no test images")
        split_rows[split] += seen
    summary = counts(matches)
    summary["scanned"] = dict(calibration_rows=n_rows, distinct_calibration_images=len(index),
                              test_rows_by_split=dict(split_rows))
    summary["by_split"] = {s: counts([m for m in matches if m["split"] == s]) for s in split_rows}
    return summary, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", nargs="+", required=True, type=Path, metavar="JSONL")
    parser.add_argument("--image-root", required=True, type=Path, help="Calibration image directory or ZIP")
    parser.add_argument("--test", action="append", required=True, metavar="SPLIT=PATH",
                        help="Test JSONL or Parquet. Repeat the split name for multiple shards.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for summary.json and matches.csv")
    parser.add_argument("--workers", type=int, default=4, help="Calibration image decoding threads")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a new output directory.")
    tests = []
    for value in args.test:
        split, _, filename = value.partition("=")
        if not split.strip() or not filename:
            parser.error("--test expects SPLIT=PATH")
        tests.append((split, Path(filename).absolute()))
    files = [p.absolute() for p in args.calibration]
    summary, matches = scan(files, args.image_root.resolve(), tests, args.workers)
    args.out.mkdir(parents=True)
    with (args.out / "matches.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(matches)
    report = json.dumps(summary, indent=2, sort_keys=True)
    (args.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, BadZipFile) as exc:
        sys.exit(f"Image overlap check failed: {exc}")
