"""Paired 300-epoch supervised and selective-box students, in resumable 50-epoch segments."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

import cv2
import torch
import yaml

from transfer_pilot import (coefficient, BEST_SHA, REPO, ROOT, evaluate_conditions, fit, make_plan, prepare_teacher,
                            save_json, state_digest)


ARMS = ("control", "weighted_box")
BUDGET = 300
SEGMENT = 50


def plan_digest(epochs):
    digest = hashlib.sha256()
    for draws in epochs:
        digest.update(json.dumps(draws, sort_keys=True).encode() + b"\n")
    return digest.hexdigest()


def restore(previous, work, out, identity, arms=ARMS):
    with zipfile.ZipFile(previous) as z:
        hashes = json.loads(z.read("checksums.json"))
        def verified(name):
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != hashes[name]:
                raise ValueError(f"Prior archive checksum mismatch for {name}")
            return data

        receipt = json.loads(verified("receipt.json"))
        if receipt["status"] != "PASS" or any(receipt[k] != v for k, v in identity.items()):
            raise ValueError("Prior archive does not match this full-budget run")
        start = receipt["completed_epochs"]
        if start not in range(SEGMENT, BUDGET, SEGMENT):
            raise ValueError("Prior run has no valid next segment")
        for arm in arms:
            (work / f"{arm}.pt").write_bytes(verified(f"{arm}/recovery.pt"))
            (out / arm / "best.pt").write_bytes(verified(f"{arm}/best.pt"))
        return start, receipt


def matched_segment(seed, end):
    for path in sorted((REPO / "08_analysis").glob(f"FULL_BOX_S{seed}_E*.json")):
        record = json.loads(path.read_bytes())
        for segment in record.get("segments", [record]):
            if segment["completed_epochs"] == end:
                return segment
    raise ValueError(f"Missing archived reference for seed {seed} epoch {end}")


def run(archive, out, seed, previous=None, root=ROOT, constant_only=False):
    arms = ("constant_box",) if constant_only else ARMS
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = json.loads((REPO / "03_environment/BL00.json").read_bytes())
    policy = json.loads((REPO / "03_environment/paired_pilot.json").read_bytes())
    identity = {"stage": "FULL_BOX", "seed": seed, "budget": BUDGET, "teacher_checkpoint_sha256": BEST_SHA,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()}
    schedule = None
    if constant_only:
        calibration = json.loads((REPO / "08_analysis/WEIGHTED_BOX_S0.json").read_bytes())["constant_weight_control"]
        scale = calibration["fixed_weight"]
        if scale != calibration["schedule_weighted_box_sum"] / calibration["schedule_ungated_box_sum"]:
            raise ValueError("Constant calibration mismatch")
        identity.update(stage="FULL_CONSTANT", fixed_weight=scale)
        schedule = [scale * coefficient("constant_box", epoch) for epoch in range(1, BUDGET + 1)]
    for arm in arms:
        (out / arm).mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        start, prior = restore(previous, work, out, identity, arms) if previous else (0, {})
        end = start + SEGMENT
        policy.update(seed=seed, epochs=end)
        labels, epochs = make_plan(root, policy)
        if start and plan_digest(epochs[:start]) != prior["plan_sha256"]:
            raise ValueError("Earlier image plan could not be reproduced")
        segment = epochs[start:end]
        save_json(out / "segment_plan.json", segment)
        teacher, criterion = prepare_teacher(archive, out, root, work)
        teacher_sha = json.loads((REPO / "08_analysis/WEIGHTED_BOX_S0.json").read_bytes())["teacher_state_sha256"]
        if state_digest(teacher) != teacher_sha:
            raise ValueError("Unexpected teacher state")
        data = yaml.safe_load((work / "audit/dataset_train_valid.yaml").read_text())
        shutil.copytree(root / "valid", work / "valid", ignore=shutil.ignore_patterns("*.cache"))
        data.update(path=str(work), train=str(root / "train/images"), val="valid/images")
        data_yaml = work / "selection.yaml"
        data_yaml.write_text(yaml.safe_dump(data))
        count = len(list((work / "valid/images").iterdir()))
        if (len(labels), count) != (1347, 128):
            raise ValueError("Unexpected split size")
        summaries = {}
        initial = prior.get("initial_sha256")
        if constant_only:
            reference = matched_segment(seed, end)
            if plan_digest(epochs) != reference["plan_sha256"]:
                raise ValueError("Image plan differs from the archived pair")
            initial = reference["initial_sha256"]
        for arm in arms:
            dest = out / arm
            result = fit(arm, teacher, criterion, root, dest, labels, segment, data_yaml, data["names"], count,
                         cfg, initial, weight_schedule=schedule, seed=seed, full_epochs=BUDGET, recovery=work / f"{arm}.pt" if start else None)
            initial = result["initial_sha256"]
            if (result["steps"] != end * 337 or len(result["epochs"]) != end or state_digest(teacher) != teacher_sha
                    or any(p.requires_grad or p.grad is not None for p in teacher.parameters())):
                raise RuntimeError("Incomplete training or teacher changed")
            if constant_only and result["exposure_sha256"] != reference["arms"]["control"]["exposure_sha256"]:
                raise ValueError("Exposure differs from the archived pair")
            if arm == "weighted_box":
                control = summaries["control"]
                if (result["exposure_sha256"] != control["exposure_sha256"]
                        or result["epochs"][:5] != control["epochs"][:5]):
                    raise RuntimeError("Unmatched exposure or supervised warm-up")
            if end == BUDGET:
                scores = evaluate_conditions(dest / "best.pt", root, work, dest / "evaluation", cfg, data.copy())
                if len(scores) != 13 or not all(math.isfinite(v) for v in scores.values()) or abs(
                        scores["clean"] - result["best_clean_map50_95"]) > .001:
                    raise RuntimeError("Incomplete final validation or selected score mismatch")
                result["scores"] = scores
                result["mean_corrupted_map50_95"] = mean(v for k, v in scores.items() if k != "clean")
            save_json(dest / "summary.json", result)
            summaries[arm] = result
        if end == BUDGET and constant_only:
            selected = reference["arms"]["weighted_box"]["scores"]
            constant = summaries["constant_box"]["scores"]
            delta = {k: selected[k] - constant[k] for k in selected}
            save_json(out / "comparisons.json", {"selective_minus_constant_by_condition": delta,
                      "mean_corrupted_difference": mean(v for k, v in delta.items() if k != "clean")})
        elif end == BUDGET:
            a, b = summaries["weighted_box"], summaries["control"]
            save_json(out / "comparisons.json", {
                "selective_minus_supervised_by_condition": {k: v-b["scores"][k] for k, v in a["scores"].items()},
                "mean_corrupted_difference": a["mean_corrupted_map50_95"] - b["mean_corrupted_map50_95"],
            })
        save_json(out / "receipt.json", {**identity, "status": "PASS", "start_epoch": start+1,
                  "completed_epochs": end, "prior_plan_sha256": prior.get("plan_sha256"), "plan_sha256": plan_digest(epochs),
                  "initial_sha256": initial, "teacher_state_sha256": teacher_sha, "full_comparison_complete": end == BUDGET})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=(123, 3407, 2030, 0, 42), default=123)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--constant-only", action="store_true")
    args = parser.parse_args()
    run(args.archive, args.out, args.seed, args.previous, constant_only=args.constant_only)
