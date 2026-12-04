"""Verify the seed-0 transfer component archives and reproduce the four-arm comparison."""
import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ("clean_views", "mild_views", "moderate_views", "covered_boxes", "anchors")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sources(notebook):
    return [(c["cell_type"], "".join(c["source"]).splitlines()) for c in notebook["cells"]]


def verify(arm, control, control_policy, warmup):
    folder = ROOT / "07_runs/TRANSFER_PILOT_S0" / arm.upper()
    nb = folder / f"ECRM_Transfer_Pilot_S0_{arm.title()}.ipynb"
    stage = "TRANSFER_PILOT_S0_" + arm.upper()
    archive = folder / f"{stage}_results.zip"
    notebook = read(nb)
    template = read(ROOT / "06_notebooks" / nb.name)
    require(sources(notebook) == sources(template), "Notebook cells differ")
    outputs = [o for c in notebook["cells"] for o in c.get("outputs", [])]
    log = "".join("".join(o.get("text", [])) for o in outputs)
    archive_sha = digest(archive.read_bytes())
    require(not any(o["output_type"] == "error" for o in outputs) and stage+" PASS" in log
            and archive_sha in log, "Notebook does not confirm this archive")
    with zipfile.ZipFile(archive) as z:
        def get(name):
            return json.loads(z.read(name))

        names, hashes = z.namelist(), get("checksums.json")
        require(z.testzip() is None and len(set(names)) == len(names) and set(names) == set(hashes) | {"checksums.json"}
                and all(digest(z.read(k)) == v for k, v in hashes.items()), "Archive integrity failure")
        r, s, policy = get("receipt.json"), get("summary.json"), get("policy.json")
        require((r["stage"], r["arm"], r["status"], r["seed"], r["precision"], r["validation_images"])
                == (stage, arm, "PASS", 0, "FP32", 128), "Unexpected experiment")
        require(r["source_commit"] in "".join(template["cells"][1]["source"]), "Source pin differs")
        for key in ("teacher_state_sha256", "checkpoint_sha256", "plan_sha256", "exposure_sha256", "packages"):
            require(r[key] == control[key], f"Reference mismatch for {key}")
        audit = get("dataset_receipt.json")
        require(audit["reference_match"] and audit["source_commit"] == r["source_commit"] and
                all(audit[k] == v for k, v in read(ROOT/"02_dataset/p01_reference.json").items()), "Dataset mismatch")
        require(get("bl00_input.json")["checkpoint_sha256"] == r["checkpoint_sha256"] and
                hashes["plan.json"] == control["plan_sha256"] == r["plan_sha256"] and
                s["initial_sha256"] == control["initial_sha256"], "Plan, initial state or teacher mismatch")
        require(all(policy[k] == v for k, v in control_policy.items() if k not in ("arm", "kd_weight_by_epoch")),
                "Training policy differs from archived control")
        plan = get("plan.json")
        epochs = [json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
        steps = [json.loads(line) for line in z.read("steps.jsonl").splitlines()]
        require(len(steps) == r["steps"] == 10110 and len(plan) == len(epochs) == r["epochs"] == 30
                and epochs == s["epochs"] and policy["arm"] == arm and
                policy["transfer_terms"] == ("leaf" if arm == "leaf_only" else "box"), "Incomplete or wrong arm")
        exposure = hashlib.sha256()
        for epoch, (row, draws) in enumerate(zip(epochs, plan, strict=True), 1):
            weight = 0.5 * min(1., max(0., (epoch - 5) / 10))
            require(len(draws) == 1347 and row["epoch"] == epoch and row["kd_weight"] == weight
                    == policy["kd_weight_by_epoch"][epoch-1] and row["steps"] == epoch*337
                    and row["best_epoch"] == max(epochs[:epoch], key=lambda x: x["clean_map50_95"])["epoch"],
                    "Epoch selection or schedule mismatch")
            group = steps[(epoch-1)*337:epoch*337]
            for idx, q in enumerate(group):
                images = draws[idx*4:idx*4+4]
                require(q["step"] == (epoch-1)*337+idx+1 and q["epoch"] == epoch and q["kd_weight"] == weight
                        and q["clean_views"] == len(images) and all(q[v+"_views"] ==
                        sum(d["fracture"] and d["severity"] == v for d in images) for v in ("mild", "moderate")),
                        "Step exposure mismatch")
                rates = (weight, 0.) if arm == "leaf_only" else (0., weight)
                losses = q["losses"]
                expected = losses["clean"] + 0.5*losses["mild"] + rates[0]*losses["leaf"] + rates[1]*losses["box"]
                require((q["leaf_weight"], q["box_weight"]) == rates and
                        all(math.isfinite(v) and v >= -1e-5 for v in losses.values()) and
                        math.isclose(losses["total"], expected, rel_tol=1e-6)
                        and 0 < q["preclip_gradient_norm"] < math.inf, "Incorrect component update")
                exposure.update(json.dumps([q[k] for k in COUNTS]).encode() + b"\n")
            require(all(row[k] == sum(step[k] for step in group) for k in COUNTS), "Epoch totals differ")
        require(exposure.hexdigest() == r["exposure_sha256"] == s["exposure_sha256"], "Exposure digest differs")
        warm_match = all(all(row[k] == v for k, v in prior.items())
                         for row, prior in zip(steps[:1685], warmup, strict=True))
        require(warm_match and [x["clean_map50_95"] for x in epochs[:5]] == control["clean_learning_curve"][:5],
                "Warm-up trajectory differs from archived control")
        best = max(epochs, key=lambda x: x["clean_map50_95"])
        require(best["epoch"] == r["best_epoch"] == s["best_epoch"] and best["clean_map50_95"] == s["best_clean_map50_95"]
                and abs(best["clean_map50_95"] - r["clean_map50_95"]) <= 0.001, "Best checkpoint mismatch")
        if best["epoch"] == r["epochs"]:
            require(hashes["best.pt"] == hashes["last.pt"], "Selected final epoch checkpoint differs from last")
        scores, fracture = s["scores"], {}
        require(scores.keys() == control["scores"].keys(), "Condition names differ")
        for key, score in scores.items():
            ev = get(f"evaluation/{key}/summary.json")
            by = ev["per_class_ap50_95"]
            require(by.keys() == set(map(str, range(10))) and all(0 <= v <= 1 for v in by.values())
                    and math.isclose(mean(by.values()), score) and score == ev["metrics"]["metrics/mAP50-95(B)"],
                    "Per-class AP mismatch")
            fracture[key] = mean(v for c, v in by.items() if c != "2")
        require(scores["clean"] == r["clean_map50_95"] and s["mean_corrupted_map50_95"] == r["mean_corrupted_map50_95"]
                and math.isclose(mean(v for k, v in scores.items() if k != "clean"), r["mean_corrupted_map50_95"]),
                "Primary score mismatch")
        return {**r, "initial_sha256": s["initial_sha256"], "archive_sha256": archive_sha,
                "notebook_sha256": digest(nb.read_bytes()), "verified_member_hashes": len(hashes),
                "best_checkpoint_sha256": hashes["best.pt"], "last_checkpoint_sha256": hashes["last.pt"],
                "scores": scores, "fracture_macro_scores": fracture, "mean_corrupted_fracture_macro":
                mean(v for k, v in fracture.items() if k != "clean"), "warmup_matches_control": warm_match}


def run(out):
    reference = read(ROOT/"08_analysis/TRANSFER_PILOT_S0.json")["arms"]
    control = reference["control"]
    for name, prior in reference.items():
        archive = ROOT / "07_runs/TRANSFER_PILOT_S0" / name.upper() / (prior["stage"]+"_results.zip")
        require(digest(archive.read_bytes()) == prior["archive_sha256"], "Earlier archive differs")
        if name == "control":
            with zipfile.ZipFile(archive) as z:
                control_policy = json.loads(z.read("policy.json"))
                warmup = [json.loads(line) for line in z.read("steps.jsonl").splitlines()[:1685]]
    results = {arm: verify(arm, control, control_policy, warmup) for arm in ("leaf_only", "box_only")}
    arms = {**reference, **results}
    metrics = {k: {"clean": a["scores"]["clean"], "corrupted": a["mean_corrupted_map50_95"],
                   "fracture_clean": a["fracture_macro_scores"]["clean"],
                   "fracture_corrupted": a["mean_corrupted_fracture_macro"]} for k, a in arms.items()}
    interaction = {k: metrics["uniform"][k]-metrics["leaf_only"][k]-metrics["box_only"][k]+v
                   for k, v in metrics["control"].items()}
    deltas = {name: {k: v-metrics["control"][k] for k, v in values.items()} for name, values in metrics.items()}
    result = {"arms": results, "four_arm_metrics": metrics, "minus_control": deltas, "interaction": interaction}
    out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("four_arm_metrics", "interaction")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
