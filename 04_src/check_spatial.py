"""D03: paired spatial diagnostics with fixed moderate D02 severities."""
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from check_baseline import REPO, ROOT
from check_robustness import BEST_SHA, SERIES, evaluate, transform
from train_baseline import save_json

SIZE = 640
REGIONS = ("whole", "roi", "context", "matched_context", "matched_random")


def roi_mask(boxes):
    core = np.zeros((SIZE, SIZE), np.uint8)
    for _, (x1, y1, x2, y2) in boxes:
        dx, dy = max(2, 0.1*(x2-x1)), max(2, 0.1*(y2-y1))
        core[max(0, math.floor(y1-dy)):min(SIZE, math.ceil(y2+dy)),
             max(0, math.floor(x1-dx)):min(SIZE, math.ceil(x2+dx))] = 1
    distance = cv2.distanceTransform(1-core, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.maximum(0, 1-distance/3).astype(np.float32)


def make_plan(name, boxes):
    if not boxes:
        return {"excluded": "no fracture box"}
    roi = roi_mask(boxes)
    support = (roi > 0).astype(np.uint8)
    x,y,w,h = cv2.boundingRect(support)
    crop = support[y:y+h, x:x+w]
    # Each integer correlation counts overlapping nonzero pixels for a translation.
    # Confirm the selected zero-overlap match directly to guard against FFT rounding.
    overlaps = cv2.matchTemplate(support, crop, cv2.TM_CCORR)
    feasible = np.flatnonzero(overlaps < 0.5)
    if not len(feasible):
        return {"excluded": "no disjoint in-frame translation of the ROI union"}
    seed = int.from_bytes(hashlib.sha256(("D03/0/" + name).encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    cy,cx = np.unravel_index(rng.choice(feasible), overlaps.shape)
    if (support[cy:cy+h, cx:cx+w] * crop).any():
        raise RuntimeError("Matched context overlaps protected ROI")
    rx, ry = rng.integers(0, SIZE-w+1), rng.integers(0, SIZE-h+1)
    return {"bbox_xywh": [x,y,w,h], "matched_context": [int(cx),int(cy)],
            "matched_random": [int(rx),int(ry)], "roi_weight_sum": float(roi.sum(dtype=np.float64)),
            "random_overlap_pixels": int((support[ry:ry+h, rx:rx+w]*crop).sum()),
            "support_pixels": int(crop.sum())}


def region_mask(roi, region, plan):
    if region == "roi":
        return roi
    if region == "whole":
        return np.ones_like(roi)
    if region == "context":
        return 1-roi
    x,y,w,h = plan["bbox_xywh"]
    dx,dy = plan[region]
    mask = np.zeros_like(roi)
    mask[dy:dy+h, dx:dx+w] = roi[y:y+h, x:x+w]
    return mask


def run(archive, out):
    torch.set_num_threads(2)
    cfg = json.loads((REPO/"03_environment/BL00.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        checkpoint = work/"best.pt"
        with zipfile.ZipFile(archive) as bundle:
            checkpoint.write_bytes(bundle.read("train/weights/best.pt"))
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != BEST_SHA:
            raise RuntimeError("Wrong baseline checkpoint")
        audit = work/"audit"
        subprocess.run([sys.executable, str(REPO/"04_src/preflight.py"), "--root", str(ROOT),
                        "--out", str(audit)], check=True)
        if json.loads((audit/"receipt.json").read_bytes()).get("reference_match") is not True:
            raise ValueError("Dataset fingerprint differs")
        data = yaml.safe_load((audit/"dataset_train_valid.yaml").read_text())
        data["train"] = str(ROOT/"train/images")
        files = sorted((ROOT/"valid/images").glob("*"))
        plans, truth, names = {}, {}, {}
        for image in files:
            boxes = []
            for line in (ROOT/"valid/labels"/(image.stem+".txt")).read_text().splitlines():
                cls,x,y,w,h = map(float, line.split())
                if cls != 2:
                    boxes.append((int(cls), ((x-w/2)*SIZE,(y-h/2)*SIZE,(x+w/2)*SIZE,(y+h/2)*SIZE)))
            plans[image.name] = make_plan(image.name, boxes)
            if "excluded" not in plans[image.name]:
                truth[image.name] = boxes
                names[image.stem] = image.name
        save_json(out/"mask_manifest.json", plans)
        if not truth:
            raise ValueError("No feasible paired images")
        conditions = [("clean",0,"clean")] + [(op, levels[1], region)
                      for op,levels in SERIES.items() for region in REGIONS]
        scores = {}
        for op,level,region in conditions:
            key = "clean" if op == "clean" else f"{op}_{level}_{region}"
            intensity = {}
            with tempfile.TemporaryDirectory(dir=work) as stage:
                folder = Path(stage)
                for part in ("images","labels"):
                    (folder/part).mkdir()
                for image in files:
                    if image.name not in truth:
                        continue
                    label = ROOT/"valid/labels"/(image.stem+".txt")
                    shutil.copyfile(label, folder/"labels"/label.name)
                    if op == "clean":
                        shutil.copyfile(image, folder/"images"/image.name)
                        continue
                    pixels = cv2.imread(str(image))
                    if pixels is None or pixels.shape != (SIZE,SIZE,3):
                        raise ValueError(image.name)
                    changed = transform(pixels, op, level, image.stem)
                    roi = roi_mask(truth[image.name])
                    mask = region_mask(roi, region, plans[image.name])
                    if region.startswith("matched_") and not math.isclose(
                            mask.sum(dtype=np.float64), plans[image.name]["roi_weight_sum"], abs_tol=1e-8):
                        raise RuntimeError(f"Mask area changed for {image.name}")
                    delta = changed.astype(np.float32) - pixels
                    rendered = np.rint(pixels + mask[:,:,None]*delta).clip(0,255).astype(np.uint8)
                    actual = (rendered.astype(np.float32)-pixels)/255
                    intensity[image.name] = {"weight_sum": float(mask.sum(dtype=np.float64)),
                                             "image_rms": float(np.sqrt(np.mean(actual**2)))}
                    if not cv2.imwrite(str(folder/"images"/(image.stem+".png")), rendered):
                        raise OSError(image.name)
                data.update(path=str(folder), val="images")
                data_yaml = folder/"dataset.yaml"
                data_yaml.write_text(yaml.safe_dump(data))
                report = evaluate(checkpoint, data_yaml, out/key, cfg, truth, names)
                save_json(out/key/"pixel_diagnostics.json", intensity)
            ap = report["per_class_ap50_95"]
            scores[key] = float(np.mean([v for c,v in ap.items() if int(c)!=2]))
            print(f"D03 {key} fracture macro AP50-95 {scores[key]:.6f}", flush=True)
        save_json(out/"receipt.json", {"stage":"D03","status":"PASS","checkpoint_sha256":BEST_SHA,
                  "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
                  "input_images":len(files),"eligible_images":len(truth),"fracture_boxes":sum(map(len,truth.values())),
                  "trained_epochs":0,"fracture_macro_scores":scores})


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
