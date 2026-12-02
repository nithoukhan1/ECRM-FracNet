"""Audit the original HBFMID release. Read only train/valid content."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import shutil
import statistics
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml
from PIL import Image

NAMES = ["Comminuted", "Greenstick", "Healthy", "Linear", "Oblique Displaced",
         "Oblique", "Segmental", "Spiral", "Transverse Displaced", "Transverse"]
SPLITS = {"train": 1347, "valid": 128, "test": 64}
FIELDS = ["split", "relative_image_path", "relative_label_path", "image_sha256",
          "label_sha256", "image_bytes", "label_bytes", "width", "height",
          "box_count", "class_ids", "verification_status"]
TOLERANCE = 1e-6
REPO = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def indexed(folder, extensions):
    paths = {}
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in extensions or path.stem in paths:
            raise ValueError(f"Unexpected entry or duplicate stem in {folder}: {path.name}")
        paths[path.stem] = path
    return paths


def parse_labels(data, path):
    classes, areas = [], []
    for index, row in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        fields = row.split()
        if len(fields) != 5 or not re.fullmatch(r"[0-9]", fields[0]):
            raise ValueError(f"{path}:{index}: invalid YOLO detection row")
        x, y, w, h = map(float, fields[1:])
        if (not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h))
                or min(w, h) <= 0 or min(x - w/2, y - h/2) < -TOLERANCE
                or max(x + w/2, y + h/2) > 1 + TOLERANCE):
            raise ValueError(f"{path}:{index}: invalid normalized box")
        cls = int(fields[0])
        classes.append(cls)
        if cls != 2:
            areas.append(w*h)
    return classes, areas


def audit(root, out):
    raw_yaml = (root / "data.yaml").read_bytes()
    cfg = yaml.safe_load(raw_yaml)
    if cfg.get("nc") != len(NAMES) or cfg.get("names") != NAMES:
        raise ValueError("Publisher class count/order differs from the design")
    support, counts = {}, {}
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for split, expected in SPLITS.items():
            folder = root / split
            images = indexed(folder / "images", {".jpg", ".jpeg", ".png"})
            labels = indexed(folder / "labels", {".txt"})
            if len(images) != expected or images.keys() != labels.keys():
                raise ValueError(f"{split}: expected {expected} matched pairs, got "
                                 f"{len(images)} images and {len(labels)} labels")
            counts[split] = len(images)
            if split == "test":
                continue
            boxes, image_support, sizes = Counter(), Counter(), Counter()
            areas, empty = [], 0
            for stem in sorted(images):
                image, label = images[stem], labels[stem]
                pixels, annotation = image.read_bytes(), label.read_bytes()
                with Image.open(io.BytesIO(pixels)) as im:
                    im.load()
                    width, height = im.size
                classes, box_areas = parse_labels(annotation, label)
                areas.extend(box_areas)
                boxes.update(classes)
                image_support.update(set(classes))
                sizes[f"{width}x{height}"] += 1
                empty += int(not classes)
                writer.writerow([split, image.relative_to(root).as_posix(),
                                 label.relative_to(root).as_posix(), digest(pixels),
                                 digest(annotation), len(pixels), len(annotation), width,
                                 height, len(classes), " ".join(map(str, classes)), "OK"])
            support[split] = {
                "images": expected, "boxes": sum(boxes.values()), "empty_labels": empty,
                "boxes_by_class": {n: boxes[i] for i, n in enumerate(NAMES)},
                "images_by_class": {n: image_support[i] for i, n in enumerate(NAMES)},
                "dimensions": sizes, "fracture_area_fraction_quartiles":
                    statistics.quantiles(areas, n=4, method="inclusive")}
    save(out / "support.json", support)
    (out / "dataset_train_valid.yaml").write_text(yaml.safe_dump(
        {"path": root.as_posix(), "train": "train/images", "val": "valid/images",
         "nc": len(NAMES), "names": NAMES}, sort_keys=False), encoding="utf-8")
    return {"train_valid_manifest_sha256": digest((out / "manifest.csv").read_bytes()),
            "publisher_yaml_sha256": digest(raw_yaml), "images": counts}


def runtime():
    packages = {}
    for name in ("Pillow", "PyYAML", "torch", "torchvision", "ultralytics", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    gpu = None
    if shutil.which("nvidia-smi"):
        probe = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                "--format=csv,noheader"], capture_output=True, text=True)
        gpu = probe.stdout.strip() if probe.returncode == 0 else "probe failed"
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "gpu_driver_memory": gpu}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kaggle-version", type=int)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        parser.error("Output must be outside the dataset")
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"stage": "P01", "started_utc": now(), "source_root": str(root),
               "test_access": "folder counts and matching stems only",
               "kaggle_dataset": "nithoukhan2/hbfmid" if args.kaggle_version else None,
               "kaggle_dataset_version_operator_recorded": args.kaggle_version,
               "script_sha256": digest(Path(__file__).read_bytes())}
    try:
        git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=REPO,
                             capture_output=True, text=True)
        receipt["source_commit"] = git.stdout.strip() if git.returncode == 0 else None
        receipt["runtime"] = runtime()
        identity = audit(root, out)
        save(out / "identity.json", identity)
        reference = REPO / "02_dataset" / "p01_reference.json"
        if reference.exists():
            if identity != json.loads(reference.read_text(encoding="utf-8")):
                raise ValueError("Dataset fingerprint differs from the local reference")
            receipt["reference_match"] = True
        elif args.kaggle_version is not None:
            raise ValueError("Missing committed local reference")
        receipt.update(identity)
        receipt["status"] = "PASS"
    except Exception as exc:
        receipt.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["finished_utc"] = now()
        save(out / "receipt.json", receipt)
        members = sorted(p for p in out.iterdir() if p.is_file())
        checksums = out / "checksums.json"
        save(checksums, {p.name: digest(p.read_bytes()) for p in members})
        archive = out / "P01_results.zip"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
            for path in members + [checksums]:
                bundle.write(path, path.name)
        with zipfile.ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise IOError("Archive CRC verification failed")
        print(receipt["status"], archive)


if __name__ == "__main__":
    main()
