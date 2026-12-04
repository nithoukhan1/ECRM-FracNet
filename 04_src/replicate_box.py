"""Seed-42 replication of the supervised, constant-box and selective-box students."""
import argparse
import json
from pathlib import Path

from transfer_pilot import ROOT, run, save_json


ARMS = ("control", "constant_box", "weighted_box")


def compare(results):
    selective = results["weighted_box"]
    differences = {}
    for arm in ("control", "constant_box"):
        reference = results[arm]
        differences[arm] = {
            "mean_corrupted_map50_95": selective["mean_corrupted_map50_95"] - reference["mean_corrupted_map50_95"],
            "clean_map50_95": selective["scores"]["clean"] - reference["scores"]["clean"],
            "by_condition": {k: v - reference["scores"][k] for k, v in selective["scores"].items() if k != "clean"},
        }
    return differences


def replicate(archive, out, root=ROOT):
    results = {}
    receipts = {}
    for arm in ARMS:
        dest = out / arm
        dest.mkdir()
        initial = results["control"]["initial_sha256"] if results else None
        run(archive, dest, arm, root, seed=42, matched_initial=initial)
        result = json.loads((dest / "summary.json").read_bytes())
        receipt = json.loads((dest / "receipt.json").read_bytes())
        if (receipt["status"], receipt["arm"], receipt["seed"], receipt["steps"]) != ("PASS", arm, 42, 10110):
            raise RuntimeError(f"Incomplete replication for {arm}")
        results[arm], receipts[arm] = result, receipt
        for key in ("plan_sha256", "exposure_sha256", "teacher_state_sha256", "checkpoint_sha256", "source_commit"):
            if receipt[key] != receipts["control"][key]:
                raise RuntimeError(f"{arm} differs from the supervised control on {key}")
        warmup = [row["clean_map50_95"] for row in result["epochs"][:5]]
        if warmup != [row["clean_map50_95"] for row in results["control"]["epochs"][:5]]:
            raise RuntimeError(f"{arm} differs from the supervised warm-up")
    differences = compare(results)
    save_json(out / "comparisons.json", differences)
    save_json(out / "receipt.json", {
        "stage": "TRANSFER_REPLICATION_S42", "status": "PASS", "student_seed": 42, "teacher_seed": 0,
        "source_commit": receipts["control"]["source_commit"], "initial_sha256": results["control"]["initial_sha256"],
        "arms": {arm: {key: receipts[arm][key] for key in
                       ("epochs", "steps", "best_epoch", "clean_map50_95", "mean_corrupted_map50_95")} for arm in ARMS},
        "replication_screen_passed": all(d["mean_corrupted_map50_95"] > 0 and d["clean_map50_95"] >= -0.01
                                         for d in differences.values()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replicate(args.archive, args.out)
