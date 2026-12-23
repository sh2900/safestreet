"""Train the road damage detector on the RDD2022 India data.

    python model/train.py path/to/RDD2022_India.zip

Unpacks the data, converts the labels to YOLO format, splits the photos into
train / val / test, trains, scores the model on the test photos (never used in
training) and saves it as model/best.pt, which app.py loads.
"""
import argparse
import random
import shutil
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# RDD2022 label code -> name. The order gives the YOLO class id.
# The names must match app.py and backend/server.js.
CLASSES = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
}
CODES = list(CLASSES)
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}


def unpack(source):
    """Accepts the downloaded zip, or a folder it was already unpacked into."""
    if source.is_dir():
        return source
    if not source.is_file():
        sys.exit(f"Not found: {source}")
    target = DATA / "raw" / source.stem
    done = target / ".unpacked"
    if not done.exists():
        print(f"Unpacking {source.name} ...")
        with zipfile.ZipFile(source) as z:
            z.extractall(target)
        done.touch()
    return target


def yolo_lines(xml_path, width, height, used, ignored):
    """Turns one XML label file into YOLO lines: class cx cy w h (all 0-1)."""
    lines = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        code = obj.findtext("name", "").strip()
        if code not in CLASSES:
            ignored[code] += 1
            continue
        box = obj.find("bndbox")
        x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        used[code] += 1
        lines.append(
            f"{CODES.index(code)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def prepare(raw):
    """Builds data/yolo from the labelled photos and returns the data.yaml path."""
    images = {p.stem: p for p in raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    # A photo with an empty label file is kept: it teaches "no damage here".
    pairs = [(x, images[x.stem]) for x in sorted(raw.rglob("*.xml")) if x.stem in images]
    if len(pairs) < 10:
        sys.exit(f"Only {len(pairs)} labelled photos found under {raw}. Is this the RDD2022 data?")

    random.Random(42).shuffle(pairs)  # same split every run
    n_train = int(len(pairs) * SPLITS["train"])
    n_val = int(len(pairs) * SPLITS["val"])
    parts = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    out = DATA / "yolo"
    if out.exists():
        shutil.rmtree(out)
    ignored = Counter()
    for split, items in parts.items():
        image_dir, label_dir = out / "images" / split, out / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        used = Counter()
        for xml_path, image_path in items:
            with Image.open(image_path) as im:
                width, height = im.size
            lines = yolo_lines(xml_path, width, height, used, ignored)
            shutil.copyfile(image_path, image_dir / image_path.name)
            (label_dir / f"{image_path.stem}.txt").write_text("\n".join(lines))
        counts = ", ".join(f"{CLASSES[c]} {used[c]}" for c in CODES)
        print(f"{split}: {len(items)} photos ({counts})")
        missing = [CLASSES[c] for c in CODES if not used[c]]
        if missing:
            print(f"  WARNING: no examples of {', '.join(missing)} in {split}")
    if ignored:
        print(f"Ignored other labels: {dict(ignored)}")

    yaml_path = out / "data.yaml"
    root = out.as_posix().replace("'", "''")
    names = "".join(f"  {i}: {CLASSES[c]}\n" for i, c in enumerate(CODES))
    yaml_path.write_text(
        f"path: '{root}'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}",
        encoding="utf-8",
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Train the road damage detector.")
    parser.add_argument("data", type=Path, help="RDD2022_India.zip, or the unpacked folder")
    parser.add_argument("--prepare-only", action="store_true", help="convert the data, do not train")
    parser.add_argument("--weights", default="yolov8s.pt", help="starting model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8, help="lower this if the GPU runs out of memory")
    parser.add_argument("--allow-cpu", action="store_true", help="train even without a GPU (very slow)")
    args = parser.parse_args()

    yaml_path = prepare(unpack(args.data.resolve()))
    if args.prepare_only:
        print(f"Data ready: {yaml_path}")
        return

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("No GPU available to PyTorch. Fix that or use Google Colab (--allow-cpu to train anyway).")

    model = YOLO(args.weights)
    model.train(
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=20, seed=42, project=str(HERE / "runs"), name="train",
    )
    best = Path(model.trainer.best)

    print("\n=== Score on the test photos ===")
    box = YOLO(best).val(
        data=str(yaml_path), split="test", imgsz=args.imgsz, batch=args.batch,
        project=str(HERE / "runs"), name="test",
    ).box
    print(f"{'class':<20}{'precision':>10}{'recall':>8}{'mAP50':>8}")
    for i, class_id in enumerate(box.ap_class_index):
        precision, recall, ap50, _ = box.class_result(i)
        print(f"{CLASSES[CODES[class_id]]:<20}{precision:>10.2f}{recall:>8.2f}{ap50:>8.2f}")
    print(f"{'all':<20}{box.mp:>10.2f}{box.mr:>8.2f}{box.map50:>8.2f}")

    final = HERE / "best.pt"
    if final.exists():  # never overwrite an earlier model
        final.rename(HERE / f"best-{time.strftime('%Y%m%d-%H%M%S')}.pt")
    shutil.copyfile(best, final)
    print(f"\nSaved {final}. Commit it or back it up so it does not get lost again.")


if __name__ == "__main__":
    main()
