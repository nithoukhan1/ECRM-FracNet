"""Measure proposed HECC teacher weights on one frozen seed-0 training pass, without student updates."""
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.tal import make_anchors

from augmentation_smoke import batch, view
from check_teacher_alignment import BEST_SHA, REPO, ROOT, prepare_teacher, state_digest
from paired_pilot import make_plan
from train_baseline import save_json


EPS = 1e-6
PAIRS = {4: (4, 5), 5: (4, 5), 8: (8, 9), 9: (8, 9)}


def stability(p, q):
    def entropy(x):
        x = x.clamp(EPS, 1-EPS)
        return -(x*x.log() + (1-x)*torch.log1p(-x))
    js = entropy((p+q)/2) - (entropy(p)+entropy(q))/2
    return (1-js/math.log(2)).clamp(0, 1)


def aligned_iou(a, b):
    inter = (torch.minimum(a[:, 2:], b[..., 2:]) - torch.maximum(a[:, :2], b[..., :2])).clamp_min(0).prod(1)
    area_a = (a[:, 2:]-a[:, :2]).clamp_min(0).prod(1)
    area_b = (b[..., 2:]-b[..., :2]).clamp_min(0).prod(-1)
    return (inter / (area_a+area_b-inter).clamp_min(EPS)).clamp(0, 1)


def weights(cls, clean, paired, boxes, altered_boxes, gt):
    if not all(torch.isfinite(t).all() for t in (clean, paired, boxes, altered_boxes, gt)):
        raise FloatingPointError("Nonfinite teacher input")
    box = aligned_iou(boxes, gt) * aligned_iou(boxes, altered_boxes)
    if cls in PAIRS:
        displaced, other = PAIRS[cls]
        a, b = clean[:, displaced], clean[:, other]
        c, d = paired[:, displaced], paired[:, other]
        fc, fp = 1-(1-a)*(1-b), 1-(1-c)*(1-d)
    else:
        fc, fp = clean[:, cls], paired[:, cls]
    family = fc*stability(fc, fp)
    result = {"box": box.tolist(), "family": family.tolist(), "variant": [], "variant_valid_indices": []}
    if cls in PAIRS:
        valid = ((a+b)>EPS) & ((c+d)>EPS)
        vc, vp = a[valid]/(a+b)[valid], c[valid]/(c+d)[valid]
        quality = vc if cls == displaced else 1-vc
        variant = family[valid]*quality*stability(vc, vp)
        if (variant > family[valid]+EPS).any():
            raise RuntimeError("Conditional gate exceeded the parent family gate")
        result.update(variant=variant.tolist(), variant_valid_indices=torch.where(valid)[0].tolist())
    if not all(0 <= x <= 1 for key in ("box", "family", "variant") for x in result[key]):
        raise FloatingPointError("Invalid gate weight")
    return result


@torch.inference_mode()
def inspect(teacher, criterion, root, labels, draws):
    clean, paired = [], []
    for s in draws:
        img, changed, lab = view(root, s, labels[s["image"]], "C06")
        clean.append((img, lab))
        paired.append((img if changed is None else changed, lab))
    inputs = batch(clean)
    raw = teacher(inputs["img"])[1]
    other = teacher(batch(paired)["img"])[1]
    assignment, _, _ = criterion.get_assigned_targets_and_loss(raw, inputs)
    fg, ids, assigned, points, strides = assignment
    grid, stride2 = make_anchors(other["feats"], criterion.stride, 0.5)
    torch.testing.assert_close(points, grid, atol=0, rtol=0)
    torch.testing.assert_close(strides, stride2, atol=0, rtol=0)
    boxes, alt = [criterion.bbox_decode(points, r["boxes"].transpose(1, 2)) * strides for r in (raw, other)]
    pc, pp = [r["scores"].transpose(1, 2).sigmoid() for r in (raw, other)]
    records = []
    for i, (s, (_, lab)) in enumerate(zip(draws, clean, strict=True)):
        for j, (c, x, y, w, h) in enumerate(lab):
            cls = int(c)
            if cls == 2:
                continue
            active = torch.where(fg[i].bool() & (ids[i] == j))[0]
            gt = boxes.new_tensor([x-w/2, y-h/2, x+w/2, y+h/2])*640
            torch.testing.assert_close(assigned[i, active], gt.expand(len(active), -1), atol=1e-4, rtol=1e-5)
            gates = weights(cls, pc[i, active], pp[i, active], boxes[i, active], alt[i, active], gt)
            records.append({**s, "gt_row": j, "class": cls, "anchors": active.tolist(), **gates})
    return records


def describe(values):
    if not values:
        return {"instances": 0}
    a = np.asarray(values)
    return dict(instances=len(a), mean=float(a.mean()), q10=float(np.quantile(a, .1)),
                median=float(np.median(a)), q90=float(np.quantile(a, .9)),
                fraction_below_0_1=float((a < .1).mean()), weight_sum=float(a.sum()),
                effective_instances=float(a.sum()**2/(a@a)) if a.any() else 0.)


def summarize(records):
    stats = {}
    for key in ("all", "class", "operator", "severity", "region"):
        groups = defaultdict(list)
        for r in records:
            groups["all" if key == "all" else str(r[key])].append(r)
        stats[key] = {name: {"fractures": len(rows), "covered": sum(bool(r["anchors"]) for r in rows),
                             **{g: describe([float(np.mean(r[g])) for r in rows if r[g]])
                                for g in ("box", "family", "variant")}} for name, rows in groups.items()}
    return stats


def run(archive, out, root=ROOT):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        teacher, criterion = prepare_teacher(archive, out, root, Path(temp))
    before = state_digest(teacher)
    control = json.loads((REPO/"08_analysis/TRANSFER_PILOT_S0.json").read_bytes())["arms"]["control"]
    if before != control["teacher_state_sha256"]:
        raise RuntimeError("Unexpected teacher")
    policy = json.loads((REPO/"03_environment/paired_pilot.json").read_bytes())
    labels, epochs = make_plan(root, {**policy, "epochs": 1})
    draws = epochs[0]
    plan_sha = hashlib.sha256(json.dumps(draws, sort_keys=True).encode()).hexdigest()
    if len(draws) != 1347 or plan_sha != "c6717145c8c521d2e814e499270cf86038ffef0ff5dd33136e028d1f2720960d":
        raise RuntimeError("Unexpected seed-0 training plan")
    records = []
    for i in range(0, len(draws), 4):
        records.extend(inspect(teacher, criterion, root, labels, draws[i:i+4]))
    if before != state_digest(teacher) or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("Teacher state changed")
    expected = sum(int((lab[:, 0] != 2).sum()) for lab in labels.values())
    if len(records) != expected or not records:
        raise RuntimeError("Incomplete instance records")
    save_json(out/"plan.json", draws)
    save_json(out/"weights.json", records)
    stats = summarize(records)
    save_json(out/"distributions.json", stats)
    receipt = dict(stage="RELIABILITY_AUDIT_S0", status="PASS", seed=0, training_epochs=0,
                   source_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=REPO, text=True).strip(),
                   checkpoint_sha256=BEST_SHA, teacher_state_sha256=before, plan_sha256=plan_sha, training_images=len(draws),
                   fracture_instances=expected, covered_instances=sum(bool(r["anchors"]) for r in records),
                   eligible_anchors=sum(len(r["anchors"]) for r in records),
                   variant_candidate_anchors=sum(len(r["anchors"]) for r in records if r["class"] in PAIRS),
                   variant_valid_anchors=sum(len(r["variant"]) for r in records),
                   gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), precision="FP32")
    save_json(out/"receipt.json", receipt)
    print("Reliability audit", receipt, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
