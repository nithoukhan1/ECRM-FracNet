"""Single-seed, exposure-matched C05/C06 validation pilot on HBFMID."""
import argparse
import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import init_seeds

from augmentation_smoke import detection_loss, view
from check_baseline import REPO, ROOT
from check_robustness import SERIES, evaluate_conditions
from train_baseline import HBFMIDValidator, save_json


MAP = "metrics/mAP50-95(B)"


def make_plan(root, policy):
    labels = {}
    for path in sorted((root / "train/images").iterdir()):
        label = root / "train/labels" / (path.stem + ".txt")
        labels[path.name] = (np.loadtxt(label, ndmin=2, dtype=np.float32)
                             if label.read_text().strip() else np.empty((0, 5), np.float32))
    rng = np.random.default_rng(policy["seed"])
    epochs = []
    for epoch in range(1, policy["epochs"] + 1):
        draws = []
        for name in rng.permutation(list(labels)).tolist():
            draws.append({
                "image": name, "epoch": epoch, "flip": bool(rng.random() < policy["flip_probability"]),
                "operator": str(rng.choice(list(SERIES))),
                "severity": "mild" if rng.random() < policy["mild_probability"] else "moderate",
                "region": str(rng.choice(["roi", "context", "whole"], p=policy["region_probabilities"])),
                "fracture": bool((labels[name][:, 0] != 2).any()),
            })
        epochs.append(draws)
    return labels, epochs


def write_checkpoint(path, model, names, epoch):
    snapshot = copy.deepcopy(model).cpu().float().eval()
    snapshot.criterion = None
    snapshot.names = dict(enumerate(names)) if isinstance(names, list) else names
    torch.save({"model": snapshot, "train_args": vars(model.args), "epoch": epoch}, path)


def clean_score(checkpoint, data_yaml, count, dest, cfg):
    args = {k: cfg[k] for k in ("imgsz", "batch", "workers", "device", "conf", "iou",
                                "max_det", "rect", "agnostic_nms")}
    validator = HBFMIDValidator(save_dir=dest, args={**args, "data": str(data_yaml),
        "model": str(checkpoint), "task": "detect", "mode": "val", "half": False,
        "plots": False, "save_json": False})
    stats = validator(model=str(checkpoint))
    score = float(stats[MAP])
    if validator.seen != count or not math.isfinite(score):
        raise RuntimeError("Clean validation incomplete")
    return score


def fit_arm(arm, root, out, policy, cfg, labels, epochs, data_yaml, names, val_count, *, amp=True, expected_initial=None):
    out.mkdir()
    init_seeds(policy["seed"], deterministic=True)
    model = DetectionModel(cfg["model"], nc=len(names), verbose=False).cuda().train()
    model.args = get_cfg(overrides={**cfg, "epochs": len(epochs), "batch": policy["batch"],
        "lr0": policy["lr"], "lrf": 1.0, "momentum": policy["momentum"], "weight_decay": 0.0,
        "warmup_epochs": 0, "amp": amp, "translate": 0.0, "scale": 0.0,
        "fliplr": policy["flip_probability"], "seed": policy["seed"], "nbs": policy["batch"]})
    initial = hashlib.sha256(b"".join(t.cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    if expected_initial is not None and initial != expected_initial:
        raise RuntimeError("Initialization differs from the archived pair for this seed")
    view_arm = arm
    if arm == "CMH":
        from compositional_head import install_compositional_head
        install_compositional_head(model)
        view_arm = "C06"
    optimizer = torch.optim.SGD(model.parameters(), lr=policy["lr"], momentum=policy["momentum"])
    scaler = torch.amp.GradScaler("cuda", init_scale=policy["loss_scale"], enabled=amp)
    best_score = -1.
    history = []
    steps = 0
    for draws in epochs:
        mild_count = 0
        clean_count = 0
        weighted_loss = 0.
        epoch = draws[0]["epoch"]
        for offset in range(0, len(draws), policy["batch"]):
            clean, mild = [], []
            for sample in draws[offset:offset + policy["batch"]]:
                img, changed, lab = view(root, sample, labels[sample["image"]], view_arm)
                clean.append((img, lab))
                if changed is not None and sample["severity"] == "mild":
                    mild.append((changed, lab))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = detection_loss(model, clean)
                if mild:
                    loss = loss + policy["mild_weight"] * detection_loss(model, mild)
                loss = loss / len(clean)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), policy["gradient_clip"])
            if not torch.isfinite(loss) or not torch.isfinite(norm) or norm <= 0:
                raise FloatingPointError(f"{arm} epoch {epoch} batch offset {offset} before step {steps + 1}: "
                                         f"loss={float(loss.detach())} norm={float(norm)} scale={scaler.get_scale()}")
            scaler.step(optimizer)
            if amp:
                scaler.update(new_scale=policy["loss_scale"])
            weighted_loss += float(loss.detach()) * len(clean)
            mild_count += len(mild)
            clean_count += len(clean)
            steps += 1
        last = out / "last.pt"
        write_checkpoint(last, model, names, epoch)
        score = clean_score(last, data_yaml, val_count, out / "epoch_validation", cfg)
        if score > best_score:
            best_epoch, best_score = epoch, score
            shutil.copyfile(last, out / "best.pt")
        row = dict(epoch=epoch, steps=steps, clean_views=clean_count, mild_views=mild_count,
                   mean_loss=weighted_loss / clean_count, clean_map50_95=score, best_epoch=best_epoch)
        if arm == "CLEAN_REPEAT":
            row["repeated_clean_views"] = row.pop("mild_views")
        with (out / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"Pilot {arm} epoch {epoch}/{len(epochs)} mAP50-95 {score:.5f} steps {steps}", flush=True)
        history.append(row)
    return {"initial_sha256": initial, "epochs": history, "best_epoch": best_epoch,
            "best_clean_map50_95": best_score}


def run(out, seed=None, clean_repeat=False, cmh=False):
    policy = json.loads((REPO / "03_environment/paired_pilot.json").read_bytes())
    if seed is not None:
        policy["seed"] = seed
    reference = None
    if clean_repeat or cmh:
        reference_path = REPO / "08_analysis" / f"PAIRED_PILOT_S{policy['seed']}.json"
        reference = json.loads(reference_path.read_bytes())
        if policy["seed"] != reference["seed"]:
            raise ValueError("Control and reference seeds differ")
    cfg = json.loads((REPO / "03_environment/BL00.json").read_bytes())
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    save_json(out / "policy.json", policy)
    save_json(out / "runtime.json", {
        "python": sys.version, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "packages": {key: version(key) for key in ("ultralytics", "torch", "torchvision", "numpy", "pillow", "pyyaml")},
    })
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        audit = work / "audit"
        subprocess.run([sys.executable, str(REPO / "04_src/preflight.py"), "--root", str(ROOT),
                        "--out", str(audit)], check=True)
        if json.loads((audit / "receipt.json").read_bytes()).get("reference_match") is not True:
            raise RuntimeError("P01 fingerprint mismatch")
        shutil.copyfile(audit / "receipt.json", out / "dataset_receipt.json")
        data = yaml.safe_load((audit / "dataset_train_valid.yaml").read_text())
        shutil.copytree(ROOT / "valid", work / "valid", ignore=shutil.ignore_patterns("*.cache"))
        data.update(path=str(work), train=str(ROOT / "train/images"), val="valid/images")
        data_yaml = work / "selection.yaml"
        data_yaml.write_text(yaml.safe_dump(data))
        labels, epochs = make_plan(ROOT, policy)
        val_count = len(list((work / "valid/images").iterdir()))
        if (len(labels), val_count) != (1347, 128):
            raise RuntimeError("Unexpected train or validation size")
        save_json(out / "plan.json", epochs)
        arms = {}
        if reference:
            plan_digest = hashlib.sha256((out / "plan.json").read_text(encoding="utf-8").encode()).hexdigest()
            if plan_digest != reference["plan_sha256"]:
                raise RuntimeError("Training plan differs from the archived plan for this seed")
        arm_names = ("C05", "C06")
        if cmh:
            arm_names = ("C06", "CMH")
        elif clean_repeat:
            arm_names = ("CLEAN_REPEAT",)
        for arm in arm_names:
            dest = out / arm
            result = fit_arm(arm, ROOT, dest, policy, cfg, labels, epochs, data_yaml, data["names"], val_count,
                             amp=not cmh,
                             expected_initial=reference["arms"]["C06"]["initial_sha256"] if reference else None)
            count_key = "repeated_clean_views" if clean_repeat else "mild_views"
            for row, draws in zip(result["epochs"], epochs, strict=True):
                expected_mild = sum(d["fracture"] and d["severity"] == "mild" for d in draws)
                if (row["steps"] != row["epoch"] * math.ceil(len(labels) / policy["batch"])
                        or row["clean_views"] != len(labels) or row[count_key] != expected_mild):
                    raise RuntimeError(f"{arm} view or update count differs from plan")
            if arms and result["initial_sha256"] != arms[arm_names[0]]["initial_sha256"]:
                raise RuntimeError("Arm initializations differ")
            scores = evaluate_conditions(dest / "best.pt", ROOT, work, dest / "evaluation",
                                         cfg, data.copy())
            if abs(scores["clean"] - result["best_clean_map50_95"]) > 0.001:
                raise RuntimeError(f"{arm} clean replay differs from epoch selection")
            result.update(scores=scores, mean_corrupted_map50_95=float(np.mean(
                [v for k, v in scores.items() if k != "clean"])))
            save_json(dest / "summary.json", result)
            arms[arm] = result
    stage = f"CLEAN_REPEAT_S{policy['seed']}" if clean_repeat else "PAIRED_PILOT"
    if cmh:
        stage = f"CMH_PILOT_S{policy['seed']}"
    receipt = dict(stage=stage, status="PASS", seed=policy["seed"],
                   source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                   precision="FP32" if cmh else "FP16 autocast, FP32 weights, fixed loss scale 1", gpu=torch.cuda.get_device_name(0),
                   torch=str(torch.__version__), epochs_per_arm=len(epochs), validation_images=val_count)
    if cmh:
        flat = arms["C06"]
        head = arms["CMH"]
        paired_ap = {}
        for arm in arms:
            clean = json.loads((out / arm / "evaluation/clean/summary.json").read_bytes())
            values = clean["per_class_ap50_95"]
            paired_ap[arm] = sum(values[cls] for cls in ("4", "5", "8", "9")) / 4
        receipt["reference_archive_sha256"] = reference["archive_sha256"]
        receipt["clean_paired_macro_ap50_95"] = paired_ap
        receipt["cmh_minus_flat_c06"] = {
            "clean_paired_macro_ap50_95": paired_ap["CMH"] - paired_ap["C06"],
            "clean_map50_95": head["scores"]["clean"] - flat["scores"]["clean"],
            "mean_corrupted_map50_95": head["mean_corrupted_map50_95"] - flat["mean_corrupted_map50_95"],
        }
    elif clean_repeat:
        control = arms["CLEAN_REPEAT"]
        receipt["reference_archive_sha256"] = reference["archive_sha256"]
        receipt["arm_minus_clean_repeat"] = {
            name: {"best_clean_map50_95": prior["scores"]["clean"] - control["best_clean_map50_95"],
                   "mean_corrupted_map50_95": prior["mean_corrupted_map50_95"] - control["mean_corrupted_map50_95"]}
            for name, prior in reference["arms"].items()
        }
    else:
        receipt["c06_minus_c05"] = {k: arms["C06"][k] - arms["C05"][k] for k in
                                   ("best_clean_map50_95", "mean_corrupted_map50_95")}
    save_json(out / "receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=(0, 42), help="Override the configured pilot seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clean-repeat", action="store_true", help="Run the matched clean-view control for the selected seed")
    mode.add_argument("--cmh", action="store_true", help="Train matched flat C06 and factorized CMH arms in FP32")
    args = parser.parse_args()
    run(args.out, args.seed, args.clean_repeat, args.cmh)
