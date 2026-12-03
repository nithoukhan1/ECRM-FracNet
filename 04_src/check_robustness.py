"""D02: frozen seed-zero baseline, whole-image validation stress tests."""
import hashlib
import json
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision.transforms.functional import gaussian_blur

from check_baseline import REPO, ROOT
from diagnose_clean import diagnose
from train_baseline import HBFMIDValidator, save_json

BEST_SHA = "2c9424fc014dd9224444302e9f7eb2456e7b428e0387485af28277ad7281fd2d"
SERIES = {"blur": (0.8, 1.6, 3.2), "noise": (0.01, 0.03, 0.06),
          "contrast": (0.85, 0.65, 0.40), "resample": (0.75, 0.5, 0.25)}


def transform(pixels, operator, strength, stem):
    x = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
    if operator == "blur":
        k = 2 * math.ceil(3 * strength) + 1
        y = gaussian_blur(x, [k, k], [strength, strength])
    elif operator == "noise":
        seed = int.from_bytes(hashlib.sha256(("D02/0/" + stem).encode()).digest()[:8], "big")
        noise = torch.randn((1, *x.shape[-2:]), generator=torch.Generator().manual_seed(seed))
        y = x + strength * noise
    elif operator == "contrast":
        mean = x.mean(dim=(1, 2), keepdim=True)
        y = mean + strength * (x - mean)
    elif operator == "resample":
        small = F.interpolate(x[None], scale_factor=strength, mode="bilinear",
                              align_corners=False, antialias=True)
        y = F.interpolate(small, size=x.shape[-2:], mode="bilinear", align_corners=False)[0]
    else:
        raise ValueError(operator)
    return y.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().numpy()


def evaluate(checkpoint, data_yaml, result, cfg, truth, names):
    validator = HBFMIDValidator(save_dir=result, args={**{k: cfg[k] for k in
        ("imgsz", "batch", "workers", "device", "conf", "iou", "max_det", "rect", "agnostic_nms")},
        "model": str(checkpoint), "data": str(data_yaml), "mode": "val", "task": "detect",
        "split": "val", "half": False, "plots": False, "save_json": True})
    metrics = validator(model=str(checkpoint))
    if validator.seen != len(truth) or not all(math.isfinite(float(v)) for v in metrics.values()):
        raise RuntimeError("Incomplete validation")
    inverse = {cat: i for i, cat in enumerate(validator.class_map)}
    predictions = {}
    for idx, pred in enumerate(validator.jdict):
        original_name = names[Path(pred["file_name"]).stem]
        pred["file_name"] = original_name
        cls = inverse[pred["category_id"]]
        if cls != 2:
            x,y,w,h = pred["bbox"]
            predictions.setdefault(original_name, []).append((idx, pred["score"], cls, (x,y,x+w,y+h)))
    save_json(result / "predictions.json", validator.jdict)
    save_json(result / "category_map.json", dict(enumerate(validator.class_map)))
    summary = {"metrics": metrics, "per_class_ap50_95": dict(zip(
        map(int, validator.metrics.box.ap_class_index), map(float, validator.metrics.box.ap), strict=True)),
        "diagnostics": [diagnose(truth, predictions, c, i)[0] for c in (0.25, 0.05) for i in (0.5, 0.75)]}
    save_json(result / "summary.json", summary)
    return summary


def evaluate_conditions(checkpoint, root, work, out, cfg, data, baseline=None):
    data["train"] = str(root/"train/images")
    truth, names = {}, {}
    files = sorted((root/"valid/images").glob("*"))
    for image in files:
        names[image.stem] = image.name
        truth[image.name] = []
        for line in (root/"valid/labels"/(image.stem+".txt")).read_text().splitlines():
            cls,x,y,w,h = map(float, line.split())
            if int(cls) != 2:
                truth[image.name].append((int(cls), ((x-w/2)*640,(y-h/2)*640,(x+w/2)*640,(y+h/2)*640)))
    conditions = [("clean", 0)] + [(op, s) for op, levels in SERIES.items() for s in levels]
    scores = {}
    for op, level in conditions:
        key = f"{op}_{level}" if op != "clean" else "clean"
        with tempfile.TemporaryDirectory(dir=work) as stage:
            folder = Path(stage)
            (folder/"images").mkdir()
            shutil.copytree(root/"valid/labels", folder/"labels")
            for image in files:
                if op == "clean":
                    shutil.copyfile(image, folder/"images"/image.name)
                else:
                    pixels = cv2.imread(str(image))
                    if pixels is None or pixels.shape != (640,640,3):
                        raise ValueError(f"Unexpected source geometry for {image.name}")
                    dst = folder/"images"/(image.stem+".png")
                    if not cv2.imwrite(str(dst), transform(pixels, op, level, image.stem)):
                        raise OSError(dst)
            data.update(path=str(folder), val="images")
            data_yaml = folder/"dataset.yaml"
            data_yaml.write_text(yaml.safe_dump(data))
            report = evaluate(checkpoint, data_yaml, out/key, cfg, truth, names)
        scores[key] = report["metrics"]["metrics/mAP50-95(B)"]
        print(f"Validation {key} mAP50-95 {scores[key]:.6f}", flush=True)
        if baseline is not None and op == "clean" and any(abs(report["metrics"][metric] - baseline[metric]) > 0.001
                                 for metric in ("metrics/mAP50(B)", "metrics/mAP50-95(B)")):
            raise RuntimeError("Clean replay differs by more than 0.1 percentage point; inspect before stress testing")
    return scores


def run(archive, out):
    import subprocess
    torch.set_num_threads(2)
    cfg = json.loads((REPO / "03_environment/BL00.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        work = Path(tmp)
        checkpoint = work / "best.pt"
        checkpoint.write_bytes(z.read("train/weights/best.pt"))
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != BEST_SHA:
            raise ValueError("Expected the verified BL00 seed-0 best checkpoint")
        audit = work / "audit"
        subprocess.run([sys.executable, str(REPO/"04_src/preflight.py"), "--root", str(ROOT),
                        "--out", str(audit)], check=True)
        if json.loads((audit/"receipt.json").read_bytes()).get("reference_match") is not True:
            raise ValueError("P01 dataset fingerprint differs")
        data = yaml.safe_load((audit/"dataset_train_valid.yaml").read_text())
        baseline = json.loads(z.read("best_validation/metrics.json"))
        scores = evaluate_conditions(checkpoint, ROOT, work, out, cfg, data, baseline)
        save_json(out/"receipt.json", {"stage":"D02", "status":"PASS", "checkpoint_sha256":BEST_SHA,
                  "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
                  "images_per_condition":len(list((ROOT/"valid/images").glob("*"))), "scores":scores, "trained_epochs":0,
                  "mean_corrupted_map50_95":float(np.mean([s for k,s in scores.items() if k != "clean"]))})


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
