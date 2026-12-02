"""D01: diagnose localization, family and variant errors from post-NMS validation detections."""
import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PAIRED = {4, 5, 8, 9}
FAMILY = {4: 4, 5: 4, 8: 8, 9: 8}


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = x * y
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def diagnose(truth, predictions, confidence, overlap):
    by_class = defaultdict(Counter)
    pairs = Counter()
    unmatched_pred = 0
    matches = []
    for name, objects in sorted(truth.items()):
        remaining = set(range(len(objects)))
        candidates = sorted((p for p in predictions.get(name, []) if p[1] >= confidence),
                            key=lambda p: (-p[1], p[0]))
        for idx, score, predicted, box in candidates:
            best = max(((iou(box, objects[g][1]), -g) for g in remaining), default=(0, 0))
            if best[0] < overlap:
                unmatched_pred += 1
                continue
            g = -best[1]
            remaining.remove(g)
            target = objects[g][0]
            if predicted == target:
                outcome = "correct_leaf"
            elif FAMILY.get(predicted, predicted) == FAMILY.get(target, target):
                outcome = "wrong_variant"
            else:
                outcome = "wrong_family"
            by_class[target][outcome] += 1
            pairs[target, predicted] += 1
            matches.append([name, g, target, idx, predicted, score, best[0], outcome])
        for g in sorted(remaining):
            target = objects[g][0]
            by_class[target]["missed"] += 1
            matches.append([name, g, target, None, None, None, None, "missed"])
    counts = sum(by_class.values(), Counter())
    paired = sum((by_class[c] for c in sorted(PAIRED)), Counter())
    return {"confidence": confidence, "iou": overlap, "all_fractures": dict(counts),
            "paired_classes": dict(paired), "per_class": by_class, "unmatched_predictions": unmatched_pred,
            "direction_counts": {f"{a}->{b}": n for (a,b),n in sorted(pairs.items())}}, matches


def run(archive, root, out):
    with zipfile.ZipFile(archive) as z:
        classes = {int(v): int(k) for k,v in json.loads(z.read("best_validation/category_map.json")).items()}
        identity = json.loads(z.read("environment/identity.json"))
        preds = json.loads(z.read("best_validation/predictions.json"))
        best_hash = json.loads(z.read("checksums.json"))["train/weights/best.pt"]
    p01 = Path(__file__).resolve().parents[1] / "07_runs/P01/local-verified-002/manifest.csv"
    if hashlib.sha256(p01.read_bytes()).hexdigest() != identity["train_valid_manifest_sha256"]:
        raise ValueError("Local P01 manifest differs from the baseline dataset")
    truth = {}
    with p01.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "valid":
                continue
            image = root / row["relative_image_path"]
            label = (root / row["relative_label_path"]).read_bytes()
            if hashlib.sha256(label).hexdigest() != row["label_sha256"]:
                raise ValueError(f"Label changed for {image.name}")
            w, h = int(row["width"]), int(row["height"])
            objects = []
            for line in label.decode().splitlines():
                cls, x, y, bw, bh = map(float, line.split())
                if int(cls) != 2:
                    objects.append((int(cls), ((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h)))
            truth[image.name] = objects
    predictions = defaultdict(list)
    for idx, p in enumerate(preds):
        name = p["file_name"]
        if name not in truth:
            raise ValueError(f"Unknown validation image {name}")
        cls = classes[p["category_id"]]
        if cls != 2:
            x,y,w,h = p["bbox"]
            predictions[name].append((idx, p["score"], cls, (x,y,x+w,y+h)))
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for confidence in (0.25, 0.05):
        for overlap in (0.5, 0.75):
            summary, matches = diagnose(truth, predictions, confidence, overlap)
            summaries.append(summary)
            with (out / f"matches_conf{confidence}_iou{overlap}.csv").open("w",newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image","fracture_gt_index","gt_class","prediction_index","pred_class","score","iou","outcome"])
                writer.writerows(matches)
    report = {"best_sha256": best_hash, "validation_images": len(truth), "settings": summaries}
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    for row in run(args.archive, args.root, args.out)["settings"]:
        print(row["confidence"], row["iou"], row["all_fractures"], row["paired_classes"])
