"""Matched two-epoch train-only check of label supervision plus uniform flat-teacher transfer."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import init_seeds

from augmentation_smoke import batch, create_plan, view
from audit_reliability import aligned_iou
from check_student_transfer import divergences
from check_teacher_alignment import BEST_SHA, REPO, ROOT, prepare_teacher, state_digest
from train_baseline import save_json


def update(student, optimizer, teacher, criterion, root, labels, draws, kd_weight, *, transfer_terms="both",
           weight_boxes=False):
    if weight_boxes and transfer_terms != "box":
        raise ValueError("The reliability pilot uses box transfer only")
    clean_items = []
    groups = {"mild": [], "moderate": []}
    for index, draw in enumerate(draws):
        img, changed, lab = view(root, draw, labels[draw["image"]], "C06")
        clean_items.append((img, lab))
        if changed is not None:
            groups[draw["severity"]].append((index, changed, lab))
    clean = batch(clean_items)
    with torch.no_grad():
        target = teacher(clean["img"])[1]
        assigned, _, _ = criterion.get_assigned_targets_and_loss(target, clean)
        foreground, gt_ids, assigned_boxes, points, strides = assigned
        if weight_boxes:
            clean_boxes = criterion.bbox_decode(points, target["boxes"].transpose(1, 2)) * strides

    optimizer.zero_grad(set_to_none=True)
    n = len(clean_items)
    clean_loss = student.loss(clean)[0].sum() / n
    zero = clean_loss * 0
    mild_loss = zero
    leaf_terms, box_terms, anchor_count = [], [], 0
    ungated_terms, gate_means = [], []
    for severity, entries in groups.items():
        if not entries:
            continue
        paired = batch([(img, lab) for _, img, lab in entries])
        if weight_boxes:
            with torch.no_grad():
                altered = teacher(paired["img"])[1]
                altered_boxes = criterion.bbox_decode(points, altered["boxes"].transpose(1, 2)) * strides
        raw = student(paired["img"])
        student_points, student_strides = make_anchors(raw["feats"], student.stride, 0.5)
        torch.testing.assert_close(points, student_points, rtol=0, atol=0)
        torch.testing.assert_close(strides, student_strides, rtol=0, atol=0)
        if severity == "mild":
            mild_loss = student.loss(paired, preds=raw)[0].sum() / n
        for j, (i, _, lab) in enumerate(entries):
            for gt_id, label in enumerate(lab):
                if int(label[0]) == 2:
                    continue
                active = foreground[i].bool() & (gt_ids[i] == gt_id)
                count = int(active.sum())
                if count:
                    leaf, box = divergences(target["scores"][i, :, active].T, target["boxes"][i, :, active].T,
                                            raw["scores"][j, :, active].T, raw["boxes"][j, :, active].T)
                    leaf_terms.append(leaf.mean())
                    if weight_boxes:
                        boxes = clean_boxes[i, active]
                        gate = aligned_iou(boxes, assigned_boxes[i, active]) * aligned_iou(boxes, altered_boxes[j, active])
                        ungated_terms.append(box.mean())
                        gate_means.append(gate.mean())
                        box = box * gate
                    box_terms.append(box.mean())
                    anchor_count += count
    leaf = torch.stack(leaf_terms).mean() if leaf_terms else zero
    box = torch.stack(box_terms).mean() if box_terms else zero
    if transfer_terms not in ("both", "leaf", "box"):
        raise ValueError(f"Unknown transfer terms: {transfer_terms}")
    kd_loss = leaf + box
    if kd_weight and transfer_terms == "leaf":
        kd_loss = leaf
    elif kd_weight and transfer_terms == "box":
        kd_loss = box
    loss = clean_loss + 0.5 * mild_loss + kd_weight * kd_loss
    parts = dict(clean=float(clean_loss.detach()), mild=float(mild_loss.detach()),
                 leaf=float(leaf.detach()), box=float(box.detach()), total=float(loss.detach()))
    if weight_boxes:
        parts["ungated_box"] = float(torch.stack(ungated_terms).mean().detach()) if ungated_terms else 0.
        parts["mean_box_weight"] = float(torch.stack(gate_means).mean()) if gate_means else 0.
        if not 0 <= parts["mean_box_weight"] <= 1 or parts["box"] > parts["ungated_box"] + 1e-5:
            raise RuntimeError("Invalid box reliability weighting")
    if not all(math.isfinite(v) and v >= -1e-5 for v in parts.values()):
        raise FloatingPointError(parts)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 10., error_if_nonfinite=True)
    if norm <= 0:
        raise RuntimeError("Zero combined gradient")
    optimizer.step()
    return dict(epoch=draws[0]["epoch"], clean_views=n, mild_views=len(groups["mild"]),
                moderate_views=len(groups["moderate"]), covered_boxes=len(leaf_terms),
                anchors=anchor_count, losses=parts, preclip_gradient_norm=float(norm))


def fit(name, kd_weight, teacher, criterion, root, labels, plan, out):
    init_seeds(0, deterministic=True)
    student = DetectionModel("yolo11n.yaml", nc=10, verbose=False).cuda().train()
    cfg = json.loads((REPO / "03_environment/BL00.json").read_bytes())
    student.args = get_cfg(overrides=cfg)
    initial = state_digest(student)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.001, momentum=0.937)
    steps = []
    for offset in range(0, len(plan), 4):
        row = update(student, optimizer, teacher, criterion, root, labels, plan[offset:offset+4], kd_weight)
        steps.append(row)
        print(name, "step", len(steps), "loss", row["losses"]["total"], flush=True)
    checkpoint = out / f"{name}.pt"
    torch.save(student.state_dict(), checkpoint)
    example = plan[0]
    img, _, lab = view(root, example, labels[example["image"]], "C06")
    test_input = batch([(img, lab)])["img"]
    with torch.inference_mode():
        expected = student.eval()(test_input)[0]
        restored = DetectionModel("yolo11n.yaml", nc=10, verbose=False).cuda().eval()
        restored.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
        actual = restored(test_input)[0]
        if expected.shape != (1, 14, 8400) or not torch.isfinite(actual).all():
            raise RuntimeError("Invalid restored student prediction")
        torch.testing.assert_close(actual, expected)
    return dict(initial_sha256=initial, final_sha256=state_digest(student), kd_weight=kd_weight, steps=steps)


def run(archive, out, root=ROOT):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        teacher, criterion = prepare_teacher(archive, out, root, Path(tmp))
    reference = json.loads((REPO / "08_analysis/STUDENT_TRANSFER_S0.json").read_bytes())
    before = state_digest(teacher)
    if before != reference["teacher_state_sha256"]:
        raise RuntimeError("Teacher differs from the verified step-13 run")
    labels, plan = create_plan(root)
    save_json(out / "plan.json", plan)
    results = {}
    for name, weight in (("supervised", 0.), ("uniform_transfer", 0.5)):
        result = fit(name, weight, teacher, criterion, root, labels, plan, out)
        save_json(out / f"{name}.json", result)
        results[name] = result
        if (state_digest(teacher) != before or any(m.training for m in teacher.modules())
                or any(p.requires_grad or p.grad is not None for p in teacher.parameters())):
            raise RuntimeError("Teacher state or gradients changed")
    a, b = results.values()
    if a["initial_sha256"] != b["initial_sha256"] or a["final_sha256"] == b["final_sha256"]:
        raise RuntimeError("Expected identical starts and distinct trained students")
    budgets = ("clean_views", "mild_views", "moderate_views", "covered_boxes", "anchors")
    if len(a["steps"]) != 8 or any(
            any(x[key] != y[key] for key in budgets)
            for x, y in zip(a["steps"], b["steps"], strict=True)):
        raise RuntimeError("Exposure or teacher assignment mismatch")
    totals = {key: sum(s[key] for s in a["steps"]) for key in budgets}
    if [totals[k] for k in budgets[:3]] != [32, 20, 8] or totals["covered_boxes"] <= 0:
        raise RuntimeError(f"Unexpected fixture totals {totals}")
    for key in ("clean", "mild", "leaf", "box"):
        first = [result["steps"][0]["losses"][key] for result in (a, b)]
        if not math.isclose(*first, rel_tol=1e-5, abs_tol=1e-6):
            raise RuntimeError(f"Different pre-update {key} losses")
    save_json(out / "receipt.json", dict(stage="JOINT_TRANSFER_S0", status="PASS", seed=0, precision="FP32",
              source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              teacher_state_sha256=before, checkpoint_sha256=BEST_SHA, epochs_per_arm=2, steps_per_arm=8,
              images=len(labels), exposure_per_arm=totals, checkpoint_reload=True,
              torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0)))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
