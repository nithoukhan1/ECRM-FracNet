"""Matched FP32 pilots for flat-teacher transfer."""
import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import init_seeds

from check_joint_transfer import update
from check_teacher_alignment import BEST_SHA, REPO, ROOT, prepare_teacher, state_digest
from paired_pilot import clean_score, evaluate_conditions, make_plan, write_checkpoint
from train_baseline import save_json


COUNTS = ("clean_views", "mild_views", "moderate_views", "covered_boxes", "anchors")
TERMS = {"control": "both", "uniform": "both", "leaf_only": "leaf", "box_only": "box",
         "weighted_box": "box", "constant_box": "box"}
ARMS = {name: f"TRANSFER_PILOT_S0_{name.upper()}" for name in TERMS}


def coefficient(arm, epoch):
    # Five supervised epochs, then ten equal increments to 0.5 per divergence.
    return 0.0 if arm == "control" else 0.5 * min(1., max(0., (epoch - 5) / 10))


def fit(arm, teacher, criterion, root, out, labels, epochs, data_yaml, names, val_count, cfg, expected_initial,
        *, weight_schedule=None, seed=0, expected_tensor_digest=None, full_epochs=None, recovery=None):
    init_seeds(seed, deterministic=True)
    student = DetectionModel(cfg["model"], nc=len(names), verbose=False).cuda().train()
    budget = full_epochs or len(epochs)
    student.args = get_cfg(overrides={**cfg, "epochs": budget, "batch": 4, "amp": False,
        "lr0": 0.001, "lrf": 1., "momentum": 0.937, "weight_decay": 0., "warmup_epochs": 0,
        "nbs": 4, "scale": 0., "translate": 0., "seed": seed})
    initial = state_digest(student)
    if expected_initial is not None and initial != expected_initial:
        raise RuntimeError("Student initialization differs from the matched reference")
    if expected_tensor_digest is not None:
        # The archived augmentation runs hashed tensor bytes without parameter names.
        tensors = hashlib.sha256()
        for value in student.state_dict().values():
            tensors.update(value.cpu().numpy().tobytes())
        if tensors.hexdigest() != expected_tensor_digest:
            raise RuntimeError("Scratch weights differ from the archived student seed")
    optimizer = torch.optim.SGD(student.parameters(), lr=0.001, momentum=0.937)
    exposure = hashlib.sha256()
    best = -1.
    history = []
    steps = 0
    if recovery is not None:
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        if (state["arm"], state["seed"], state["budget"], state["initial"]) != (arm, seed, budget, initial):
            raise ValueError("Recovery belongs to a different training configuration")
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        if epochs[0][0]["epoch"] != history[-1]["epoch"] + 1 or not (out / "best.pt").is_file():
            raise ValueError("Missing epoch continuation or prior best checkpoint")
        steps = history[-1]["steps"]
        best_row = max(history, key=lambda row: row["clean_map50_95"])
        best, best_epoch = best_row["clean_map50_95"], best_row["epoch"]
        random.setstate(state["python_rng"])
        alg, keys, pos, gauss, cached = state["numpy_rng"]
        np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    with (out / "steps.jsonl").open("x", encoding="utf-8") as log:
        for draws in epochs:
            epoch = draws[0]["epoch"]
            weight = coefficient(arm, epoch) if weight_schedule is None else weight_schedule[epoch-1]
            totals = dict.fromkeys(COUNTS, 0)
            for offset in range(0, len(draws), 4):
                group = draws[offset:offset + 4]
                row = update(student, optimizer, teacher, criterion, root, labels, group, weight,
                             transfer_terms=TERMS[arm], weight_boxes=arm == "weighted_box")
                steps += 1
                for key in COUNTS:
                    totals[key] += row[key]
                exposure.update(json.dumps([row[k] for k in COUNTS]).encode() + b"\n")
                log.write(json.dumps({**row, "step": steps, "kd_weight": weight,
                                      "leaf_weight": 0. if TERMS[arm] == "box" else weight,
                                      "box_weight": 0. if TERMS[arm] == "leaf" else weight}) + "\n")
            log.flush()
            expected_mild = sum(s["fracture"] and s["severity"] == "mild" for s in draws)
            expected_moderate = sum(s["fracture"] and s["severity"] == "moderate" for s in draws)
            if (totals["clean_views"], totals["mild_views"], totals["moderate_views"]) != (
                    len(draws), expected_mild, expected_moderate):
                raise RuntimeError("Epoch exposure differs from the archived plan")
            last = out / "last.pt"
            write_checkpoint(last, student, names, epoch)
            score = clean_score(last, data_yaml, val_count, out / "epoch_validation", cfg)
            if score > best:
                best, best_epoch = score, epoch
                shutil.copyfile(last, out / "best.pt")
            row = dict(epoch=epoch, steps=steps, kd_weight=weight, best_epoch=best_epoch,
                       clean_map50_95=score, **totals)
            history.append(row)
            with (out / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(f"Pilot {arm} epoch {epoch}/{budget} mAP50-95 {score:.5f} steps {steps}", flush=True)
    if full_epochs is not None:
        alg, keys, pos, gauss, cached = np.random.get_state()
        torch.save({"arm": arm, "seed": seed, "budget": budget, "initial": initial, "student": student.state_dict(),
                    "optimizer": optimizer.state_dict(), "history": history, "python_rng": random.getstate(),
                    "numpy_rng": (alg, keys.tolist(), pos, gauss, cached), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()}, out / "recovery.pt")
    return dict(initial_sha256=initial, final_sha256=state_digest(student), steps=steps,
                exposure_sha256=exposure.hexdigest(), best_epoch=best_epoch, best_clean_map50_95=best,
                epochs=history)


def run(archive, out, arm, root=ROOT, *, seed=0, matched_initial=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    policy = json.loads((REPO / "03_environment/paired_pilot.json").read_bytes())
    cfg = json.loads((REPO / "03_environment/BL00.json").read_bytes())
    ref = json.loads((REPO / "08_analysis/JOINT_TRANSFER_S0.json").read_bytes())
    if (policy["seed"], policy["epochs"], policy["batch"], policy["lr"], policy["momentum"],
            policy["gradient_clip"], policy["mild_weight"]) != (0, 30, 4, 0.001, 0.937, 10., 0.5):
        raise RuntimeError("Pilot settings differ from the frozen matched protocol")
    policy["seed"] = seed
    plan_ref = json.loads((REPO / f"08_analysis/PAIRED_PILOT_S{seed}.json").read_bytes())
    schedule = [coefficient(arm, epoch) for epoch in range(1, 31)]
    if arm == "constant_box":
        weighted_ref = json.loads((REPO / "08_analysis/WEIGHTED_BOX_S0.json").read_bytes())
        calibration = weighted_ref["constant_weight_control"]
        scale = calibration["fixed_weight"]
        if not (0 < scale < 1 and scale == calibration["schedule_weighted_box_sum"] / calibration["schedule_ungated_box_sum"]):
            raise ValueError("Invalid Step 19 training-loss calibration")
        policy["constant_box_scale"] = scale
        policy["calibration_archive_sha256"] = weighted_ref["archive_sha256"]
        schedule = [weight * scale for weight in schedule]
    save_json(out / "policy.json", {**policy, "precision": "FP32", "loss_scale": None, "arm": arm, "transfer_terms": TERMS[arm],
              "kd_weight_by_epoch": schedule})
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        teacher, criterion = prepare_teacher(archive, out, root, work)
        if state_digest(teacher) != ref["teacher_state_sha256"]:
            raise RuntimeError("Frozen teacher differs from step 14")
        labels, epochs = make_plan(root, policy)
        save_json(out / "plan.json", epochs)
        plan_sha = hashlib.sha256((out / "plan.json").read_text(encoding="utf-8").encode()).hexdigest()
        if plan_sha != plan_ref["plan_sha256"] or len(labels) != 1347:
            raise RuntimeError(f"Unexpected seed-{seed} training plan")
        data = yaml.safe_load((work / "audit/dataset_train_valid.yaml").read_text())
        shutil.copytree(root / "valid", work / "valid", ignore=shutil.ignore_patterns("*.cache"))
        data.update(path=str(work), train=str(root / "train/images"), val="valid/images")
        data_yaml = work / "selection.yaml"
        data_yaml.write_text(yaml.safe_dump(data))
        val_count = len(list((work / "valid/images").iterdir()))
        if val_count != 128:
            raise RuntimeError("Unexpected validation size")
        result = fit(arm, teacher, criterion, root, out, labels, epochs, data_yaml, data["names"],
                     val_count, cfg, ref["initial_sha256"] if seed == 0 else matched_initial,
                     weight_schedule=schedule, seed=seed,
                     expected_tensor_digest=plan_ref["arms"]["C06"]["initial_sha256"] if seed == 42 else None)
        if (result["steps"] != 10110 or state_digest(teacher) != ref["teacher_state_sha256"]
                or any(m.training for m in teacher.modules())
                or any(p.requires_grad or p.grad is not None for p in teacher.parameters())):
            raise RuntimeError("Unexpected update count or frozen teacher state")
        if seed == 0 and arm in ("leaf_only", "box_only", "weighted_box", "constant_box"):
            reference = json.loads((REPO / "08_analysis/TRANSFER_PILOT_S0.json").read_bytes())["arms"]["control"]
            if result["exposure_sha256"] != reference["exposure_sha256"]:
                raise RuntimeError("Per-step exposure counts differ from the saved step-15 control")
        del teacher, criterion
        scores = evaluate_conditions(out / "best.pt", root, work, out / "evaluation", cfg, data.copy())
        if len(scores) != 13 or abs(scores["clean"] - result["best_clean_map50_95"]) > 0.001:
            raise RuntimeError("Incomplete evaluation or clean selection replay mismatch")
        avg = mean(value for key, value in scores.items() if key != "clean")
        if not all(math.isfinite(value) for value in scores.values()):
            raise RuntimeError("Nonfinite validation score")
        if seed == 0 and arm in ("weighted_box", "constant_box"):
            if [e["clean_map50_95"] for e in result["epochs"][:5]] != reference["clean_learning_curve"][:5]:
                raise RuntimeError("Supervised warm-up differs from the matched control")
            box_ref = json.loads((REPO / "08_analysis/TRANSFER_COMPONENTS_S0.json").read_bytes())["arms"]["box_only"]
            comparators = {"uniform_box": box_ref, "supervised": reference}
            if arm == "constant_box":
                comparators["weighted_box"] = weighted_ref
            comparisons = {name: {
                "archive_sha256": prior["archive_sha256"],
                "clean_difference": scores["clean"] - prior["clean_map50_95"],
                "corruption_mean_difference": avg - prior["mean_corrupted_map50_95"],
            } for name, prior in comparators.items()}
            save_json(out / "comparisons.json", comparisons)
        save_json(out / "summary.json", {**result, "scores": scores, "mean_corrupted_map50_95": avg})
    save_json(out / "receipt.json", dict(stage=f"TRANSFER_PILOT_S{seed}_{arm.upper()}", status="PASS", arm=arm, seed=seed, precision="FP32",
              source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              plan_sha256=plan_sha, teacher_state_sha256=ref["teacher_state_sha256"], checkpoint_sha256=BEST_SHA,
              epochs=30, steps=result["steps"], exposure_sha256=result["exposure_sha256"],
              best_epoch=result["best_epoch"], clean_map50_95=scores["clean"], mean_corrupted_map50_95=avg,
              validation_images=val_count, gpu=torch.cuda.get_device_name(0), python=sys.version,
              packages={k: version(k) for k in ("ultralytics", "torch", "torchvision", "numpy")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    run(args.archive, args.out, args.arm)
