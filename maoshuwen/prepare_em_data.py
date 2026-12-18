#!/usr/bin/env python3
"""把人工标注 JSON 转成 imajev 训练脚本期望的 data/manifests/{version}.jsonl

用法：
  python prepare_em_data.py                         # 用默认 data/*.json
  python prepare_em_data.py --json data/*.json       # 显式指定
  python prepare_em_data.py --json a.json b.json c.json
  python prepare_em_data.py --version em_v2 --margin 0.3 --train-ratio 0.9
"""
import json, os, sys, hashlib, random, io, argparse, glob
from pathlib import Path
from PIL import Image
import tifffile

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

parser = argparse.ArgumentParser()
parser.add_argument("--json", nargs="+", default=None, help="标注 JSON 文件 (支持 glob)")
parser.add_argument("--version", default="em_domain_v1")
parser.add_argument("--margin", type=float, default=0.25)
parser.add_argument("--train-ratio", type=float, default=0.8)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--exclude-quality", nargs="+", default=["ambiguous"])
parser.add_argument("--skip-existing-rois", action="store_true", default=True,
                    help="ROI PNG 已存在则跳过（增量重跑更快）")
args = parser.parse_args()

MANIFESTS = DATA / "manifests"
MANIFESTS.mkdir(exist_ok=True)
ROIS = DATA / "rois"
ROIS.mkdir(exist_ok=True)

# ===== 收集 JSON 文件 =====
if args.json is None:
    json_files = sorted(DATA.glob("*.json"))
else:
    json_files = []
    for p in args.json:
        matched = sorted(glob.glob(p))
        json_files.extend(matched)
    json_files = [Path(p) for p in json_files]

if not json_files:
    sys.exit(f"找不到任何 JSON。\n试试：把 JSON 放到 {DATA}/ 下，或 --json data/*.json")

print(f"=== 找到 {len(json_files)} 个 JSON ===")
for f in json_files:
    print(f"  {f}")

# ===== prompt 设计 =====
PRESENT_STATE = "Grayscale electron microscopy image. The box region is the centre; surrounding tissue is context."
PRESENT_QUESTION = "Is there a distinct closed organelle structure inside the box?"
PRESENT_OPTIONS = [
    {"value": "A", "description": "A closed membrane-bound organelle structure is clearly present."},
    {"value": "B", "description": "No closed structure; only background, noise, or empty space."},
]
QUALITY_STATE = "Same image, same box. Focus on whether the box boundary frames the structure well."
QUALITY_QUESTION = "Given that a structure exists, is the box appropriate?"
QUALITY_OPTIONS = [
    {"value": "A", "description": "The box frames the structure well — not truncated, not too much surrounding tissue."},
    {"value": "B", "description": "The box is inappropriate — truncated by the edge, too much context, or mixes multiple structures."},
]

def crop_with_context(tiff, x, y, w, h, margin=args.margin):
    hpad = int(max(w, h) * margin)
    wpad = int(max(w, h) * margin)
    x0 = max(0, int(x - wpad)); y0 = max(0, int(y - hpad))
    x1 = min(tiff.shape[1], int(x + w + wpad)); y1 = min(tiff.shape[0], int(y + h + hpad))
    return tiff[y0:y1, x0:x1]

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()[:16]

# ===== 遍历所有 JSON =====
all_records = []
all_images = {}
processed_rois = 0
skipped_rois = 0

for json_path in json_files:
    print(f"\n--- 处理 {json_path.name} ---")
    d = json.load(open(json_path))
    json_total = 0
    json_skipped_quality = 0
    json_skipped_present = 0
    
    for img_meta in d["images"]:
        # 验证 TIFF 路径
        if not os.path.exists(img_meta["path"]):
            print(f"  ⚠️ TIFF 不存在: {img_meta['path']}")
            continue
        
        tiff = tifffile.memmap(img_meta["path"])
        print(f"  📷 {img_meta['name']}: {img_meta['size']}, {len(img_meta['boxes'])} boxes")
        
        for box in img_meta["boxes"]:
            json_total += 1
            quality_val = box.get("quality")
            present_val = box.get("present")
            
            if quality_val in args.exclude_quality:
                json_skipped_quality += 1
                continue
            if present_val not in ("yes", "no"):
                json_skipped_present += 1
                continue
            
            x, y, w, h = box["bbox"]
            roi_path = ROIS / f"{img_meta['name']}_{box['id']}.png"
            
            if args.skip_existing_rois and roi_path.exists():
                shasum = sha256_bytes(roi_path.read_bytes())
                skipped_rois += 1
            else:
                roi = crop_with_context(tiff, x, y, w, h)
                pil = Image.fromarray(roi.astype("uint8"))
                buf = io.BytesIO()
                pil.save(buf, format="PNG")
                png_bytes = buf.getvalue()
                shasum = sha256_bytes(png_bytes)
                roi_path.write_bytes(png_bytes)
                processed_rois += 1
            
            # present 记录
            present_target = "A" if present_val == "yes" else "B"
            rec_id_p = f"{img_meta['name']}_{box['id']}_present"
            rec_p = {
                "id": rec_id_p, "partition": None, "sha256": shasum, "image": str(roi_path),
                "abstention_cause": None, "target_probs": None,
                "request": {
                    "schema_version": "1.0", "request_id": rec_id_p, "state": PRESENT_STATE,
                    "fields": [{"id": "present", "type": "choice", "question": PRESENT_QUESTION, "options": PRESENT_OPTIONS}],
                    "execution": {"mode": "inspect", "allow_external_fallback": False},
                },
                "target": present_target,
            }
            all_records.append((img_meta["name"], rec_p))
            all_images[rec_id_p] = {"sha256": shasum}
            
            # quality 记录（仅 present=yes）
            if present_val == "yes":
                quality_target = "A" if quality_val not in ("truncated", "too_much_context") else "B"
                rec_id_q = f"{img_meta['name']}_{box['id']}_quality"
                rec_q = {
                    "id": rec_id_q, "partition": None, "sha256": shasum, "image": str(roi_path),
                    "abstention_cause": None, "target_probs": None,
                    "request": {
                        "schema_version": "1.0", "request_id": rec_id_q, "state": QUALITY_STATE,
                        "fields": [{"id": "quality", "type": "choice", "question": QUALITY_QUESTION, "options": QUALITY_OPTIONS}],
                        "execution": {"mode": "inspect", "allow_external_fallback": False},
                    },
                    "target": quality_target,
                }
                all_records.append((img_meta["name"], rec_q))
                all_images[rec_id_q] = {"sha256": shasum}
    
    print(f"  ✅ {json_total} total → {json_total - json_skipped_quality - json_skipped_present} kept "
          f"(skipped quality={json_skipped_quality}, present={json_skipped_present})")

# ===== 按图像划分 train/dev =====
images = sorted(set(name for name, _ in all_records))
random.seed(args.seed)
random.shuffle(images)
n_train = int(len(images) * args.train_ratio)
train_imgs = set(images[:n_train])

for name, rec in all_records:
    rec["partition"] = "train" if name in train_imgs else "dev"

train_records = [r for _, r in all_records if r["partition"] == "train"]
dev_records = [r for _, r in all_records if r["partition"] == "dev"]

# ===== 写 manifests =====
out_path = MANIFESTS / f"{args.version}.jsonl"
with open(out_path, "w") as f:
    for r in train_records:
        f.write(json.dumps(r) + "\n")
    for r in dev_records:
        f.write(json.dumps(r) + "\n")

images_index_path = MANIFESTS / f"{args.version}-images.json"
with open(images_index_path, "w") as f:
    json.dump({"images": all_images}, f)

# ===== 统计输出 =====
print(f"\n=== 预处理完成 ===")
print(f"  JSON 文件: {len(json_files)}")
print(f"  图像数: {len(images)}")
print(f"  ROI 处理: {processed_rois} 新生成, {skipped_rois} 已存在跳过")
print(f"  Train 记录: {len(train_records)}  ({sorted(train_imgs)})")
print(f"  Dev 记录:   {len(dev_records)}  ({sorted(set(images) - train_imgs)})")
print(f"  输出: {out_path}")
print(f"  输出: {images_index_path}")
print(f"  ROIs: {ROIS}/")

# present / quality 分别统计
present_train = sum(1 for r in train_records if r["request"]["fields"][0]["id"] == "present")
present_dev   = sum(1 for r in dev_records   if r["request"]["fields"][0]["id"] == "present")
quality_train = sum(1 for r in train_records if r["request"]["fields"][0]["id"] == "quality")
quality_dev   = sum(1 for r in dev_records   if r["request"]["fields"][0]["id"] == "quality")
print(f"\n  present: train={present_train} dev={present_dev}")
print(f"  quality: train={quality_train} dev={quality_dev}")