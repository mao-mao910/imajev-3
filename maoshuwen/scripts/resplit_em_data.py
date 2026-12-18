
#!/usr/bin/env python3
import argparse
import json
import random
import glob
from pathlib import Path
from collections import Counter

import tifffile

BASE = Path(__file__).resolve().parent.parent
MANIFESTS = BASE / "data" / "manifests"

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="em_domain_v1")
parser.add_argument("--version", required=True)
parser.add_argument("--json", nargs="+", required=True)
parser.add_argument("--train-ratio", type=float, default=0.7)
parser.add_argument("--dev-ratio", type=float, default=0.15)
parser.add_argument("--margin", type=float, default=0.25)
parser.add_argument("--gap", type=int, default=0)
parser.add_argument("--axis", choices=["x", "y"], default="x")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

assert 0 < args.train_ratio < 1
assert 0 < args.dev_ratio < 1
assert args.train_ratio + args.dev_ratio < 1
assert args.gap >= 0

source = MANIFESTS / f"{args.source}.jsonl"
output = MANIFESTS / f"{args.version}.jsonl"
index_output = MANIFESTS / f"{args.version}-images.json"

if output.exists() or index_output.exists():
    raise FileExistsError("Output already exists. Use a new version.")

records = [
    json.loads(line)
    for line in source.read_text().splitlines()
    if line.strip()
]

ids = [r["id"] for r in records]
if len(ids) != len(set(ids)):
    raise ValueError("Duplicate record IDs in source manifest")

files = sorted({
    p for pattern in args.json
    for p in glob.glob(pattern)
})

if not files:
    raise FileNotFoundError("No annotation JSON found")

rng = random.Random(args.seed)
box_partitions = {}
image_regions = {}

# 按原图空间区域划分
for filename in files:
    data = json.loads(Path(filename).read_text())

    for img in data["images"]:
        name = img["name"]

        if name not in image_regions:
            with tifffile.TiffFile(img["path"]) as tif:
                shape = tif.series[0].shape

            if len(shape) != 2:
                raise ValueError(f"Expected 2D TIFF: {name}, {shape}")

            H, W = shape
            length = W if args.axis == "x" else H

            regions = [
                ("train", args.train_ratio),
                ("dev", args.dev_ratio),
                ("test", 1 - args.train_ratio - args.dev_ratio)
            ]

            rng.shuffle(regions)

            boundaries = []
            start = 0

            for i, (part, ratio) in enumerate(regions):
                end = length if i == 2 else start + int(length * ratio)

                lo = start + (args.gap if i > 0 else 0)
                hi = end - (args.gap if i < 2 else 0)

                boundaries.append((part, lo, hi))
                start = end

            image_regions[name] = {
                "path": str(Path(img["path"]).resolve()),
                "shape": (H, W),
                "regions": boundaries
            }

        info = image_regions[name]

        if str(Path(img["path"]).resolve()) != info["path"]:
            raise ValueError(f"Image name collision: {name}")

        H, W = info["shape"]

        for box in img["boxes"]:
            x, y, w, h = box["bbox"]
            pad = int(max(w, h) * args.margin)

            # 与原 prepare_em_data.py 的 ROI 范围一致
            x0 = max(0, int(x - pad))
            y0 = max(0, int(y - pad))
            x1 = min(W, int(x + w + pad))
            y1 = min(H, int(y + h + pad))

            a, b = (x0, x1) if args.axis == "x" else (y0, y1)

            part = None

            for split, lo, hi in info["regions"]:
                if lo <= a and b <= hi:
                    part = split
                    break

            key = f"{name}_{box['id']}"

            if key in box_partitions:
                raise ValueError(f"Duplicate box ID: {key}")

            box_partitions[key] = part

# 同一个框的 present / quality 必须属于同一分区
new_records = []
dropped = Counter()

for rec in records:
    task = rec["request"]["fields"][0]["id"]
    suffix = "_" + task

    if not rec["id"].endswith(suffix):
        raise ValueError(rec["id"])

    key = rec["id"][:-len(suffix)]

    if key not in box_partitions:
        raise KeyError(f"Missing original bbox: {key}")

    part = box_partitions[key]

    if part is None:
        dropped[task] += 1
        continue

    rec["partition"] = part
    new_records.append(rec)

# 检查完全相同的 ROI 是否跨分区
hash_partitions = {}

for rec in new_records:
    sha = rec["sha256"]
    hash_partitions.setdefault(sha, set()).add(rec["partition"])

conflicts = {
    sha for sha, parts in hash_partitions.items()
    if len(parts) > 1
}

if conflicts:
    print("Removing cross-partition duplicate ROI hashes:", len(conflicts))
    new_records = [
        r for r in new_records
        if r["sha256"] not in conflicts
    ]

counts = Counter(
    (r["partition"], r["request"]["fields"][0]["id"], r["target"])
    for r in new_records
)

# 防止某个分区没有正样本或负样本
for part in ("train", "dev", "test"):
    for task in ("present", "quality"):
        for label in ("A", "B"):
            if counts[part, task, label] == 0:
                raise ValueError(
                    f"Missing class: {part}/{task}/{label}. "
                    "Try another axis or spatial split."
                )

with output.open("x") as f:
    for rec in new_records:
        f.write(json.dumps(rec) + "\n")

with index_output.open("x") as f:
    json.dump({
        "images": {
            r["id"]: {"sha256": r["sha256"]}
            for r in new_records
        }
    }, f)

print("\n=== Spatial regions ===")
for name, info in image_regions.items():
    print(name, info)

print("\n=== Class distribution ===")
for part in ("train", "dev", "test"):
    pa = counts[part, "present", "A"]
    pb = counts[part, "present", "B"]
    qa = counts[part, "quality", "A"]
    qb = counts[part, "quality", "B"]

    print(f"\n{part}:")
    print("  Good:", qa)
    print("  Bad :", qb)
    print("  No  :", pb)
    print("  Total boxes:", pa + pb)
    print("  Present A:B =", round(pa / pb, 3))

print("\nDropped boundary records:", dict(dropped))
print("Saved:", output)
print("Saved:", index_output)
