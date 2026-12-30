# Image overlap in the Qwen3.5-9B calibration pools

**48 distinct images** in the public [MergeBench-VL calibration release](https://huggingface.co/inclusionAI/MergeBench-VL/tree/29410ca8eb4ec4bf3c3ae2928085133a52b1659a/validation_dataset/Qwen3.5-9B) also appear in the four public test splits below. This scan covered all six Qwen domains in both pools (24,144 calibration rows) and 9,046 test rows. We compared each calibration domain against every test split.

[Summary](summary.json) · [All matching pairs](matches.csv) · [Input revisions and checksums](inputs.json) · [Offline checker](../../scripts/check_image_overlap.py)

| Public test split | Distinct shared images | 1k rows | 3k rows | Calibration domains |
|---|---:|---:|---:|---|
| [RefCOCO UNC testA](https://huggingface.co/datasets/jxu124/refcoco-benchmark/tree/2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359) | 7 | 3 | 7 | VQA |
| RefCOCO UNC testB | 36 | 13 | 29 | Grounding, VQA |
| [ChartQA test](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5) | 2 | 0 | 2 | Chart |
| [OK-VQA test](https://huggingface.co/datasets/lmms-lab-encoder/OK-VQA/tree/c9f858961f4095a9aeef615057b0822cce967096) (COCO val2014) | 3 | 0 | 3 | VQA |
| **Total** | **48** | **16** | **41** | |

For example, [Qwen 1k VQA](https://huggingface.co/inclusionAI/MergeBench-VL/blob/29410ca8eb4ec4bf3c3ae2928085133a52b1659a/validation_dataset/Qwen3.5-9B/1k/vqa.jsonl) row 1 references `image/vqa/000002.jpg`. It matches COCO image 577725 in RefCOCO UNC testA row 2 byte for byte. This match crosses domains even though RefCOCO is a grounding benchmark.

### Reading the counts

- All row and image offsets start at zero within each file or list. Each CSV row pairs one calibration image position with one test image position. A shared image can occur in both pools or in multiple test questions. The 59 pairs involve 57 calibration rows and 50 test rows.
- The checker applies EXIF orientation, converts the first frame to RGB and compares SHA-256 fingerprints of dimensions and pixel bytes. This ignores alpha and other metadata. It also compares the original encoded bytes. Of the 48 distinct RGB matches, 46 have at least one byte-identical pair. The two ChartQA matches have identical pixels but different encodings.
- This is an image-only comparison. It cannot establish which images were used in a reported merge, whether the authors used the same evaluation splits, or whether questions or answers were reused. Crops, resized images and other near duplicates can go undetected.

## Run the checker on local files

From the repository root, install Pillow and, for Parquet inputs, PyArrow. No model weights or GPU are needed.

```bash
python scripts/check_image_overlap.py \
  --calibration validation_dataset/Qwen3.5-9B/1k/*.jsonl validation_dataset/Qwen3.5-9B/3k/*.jsonl \
  --image-root validation_dataset/image.zip \
  --test example=local/test.jsonl \
  --out runs/overlap-example
```

Both JSONL inputs use an `images` list. Calibration paths resolve inside the ZIP or under a directory supplied as `--image-root`. Test paths resolve under the test JSONL's directory. Parquet test files can store encoded bytes directly in `image` or in `image.bytes`. Repeat `--test` with the same split name for multiple shards. Choose a new output directory for each run.

## Reproduce the published table

The following example downloads approximately 8.4 GB of public inputs and verifies each SHA-256 digest. Run from the repository root in a fresh Python 3.11 environment. The scan itself uses local files only.

```bash
python -m pip install pillow==12.3.0 pyarrow==25.0.0 huggingface_hub
python - <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

report = Path("reports/mergebench-vl-qwen")
inputs = json.loads((report / "inputs.json").read_text())

def fetch(spec, name, checksum, kind):
    path = Path(hf_hub_download(spec["repo"], name, revision=spec["revision"],
                                repo_type=kind, local_dir="runs/overlap-inputs"))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {path}")
    return path

cal = inputs["calibration"]
files = [fetch(cal, name, digest, "model") for name, digest in cal["sha256"].items()]
archive, = [p for p in files if p.suffix == ".zip"]
cmd = [sys.executable, "scripts/check_image_overlap.py", "--calibration"]
cmd.extend(sorted(str(p) for p in files if p.suffix == ".jsonl"))
cmd.extend(["--image-root", str(archive), "--out", "runs/overlap-qwen"])
for test in inputs["tests"]:
    path = fetch(test, test["path"], test["sha256"], "dataset")
    cmd.extend(["--test", test["split"] + "=" + str(path)])
subprocess.run(cmd, check=True)
for name in ("summary.json", "matches.csv"):
    if (report / name).read_bytes() != (Path("runs/overlap-qwen") / name).read_bytes():
        raise ValueError(f"Output differs from {name}")
PY
```

Run the small offline tests with `python -m unittest discover -s tests -p test_image_overlap.py`.
