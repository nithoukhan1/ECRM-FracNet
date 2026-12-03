"""Isolated one-update check of uniform teacher-to-student transfer on the seed-0 train fixture."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.tal import make_anchors

from augmentation_smoke import batch, create_plan, view
from check_teacher_alignment import BEST_SHA, REPO, ROOT, prepare_teacher, state_digest
from train_baseline import save_json


def divergences(teacher_scores, teacher_boxes, student_scores, student_boxes):
    # Rows are aligned anchors. Boxes store four categorical distributions of 16 bins.
    prob = teacher_scores.sigmoid()
    leaf = (prob * (F.logsigmoid(teacher_scores) - F.logsigmoid(student_scores))
            + (1 - prob) * (F.logsigmoid(-teacher_scores) - F.logsigmoid(-student_scores)))
    log_q = teacher_boxes.reshape(-1, 4, 16).log_softmax(-1)
    log_p = student_boxes.reshape(-1, 4, 16).log_softmax(-1)
    return leaf.mean(-1), (log_q.exp() * (log_q - log_p)).sum(-1).mean(-1)


def matched_batch(root):
    labels, plan = create_plan(root)
    epoch = [s for s in plan if s["epoch"] == 1]
    samples = [next(s for s in epoch if s["fracture"] and s["severity"] == severity)
               for severity in ("mild", "moderate")]
    samples.extend(s for s in epoch if not s["fracture"])
    clean, paired = [], []
    for s in samples:
        img, changed, lab = view(root, s, labels[s["image"]], "C06")
        clean.append((img, lab))
        paired.append((img if changed is None else changed, lab))
    return samples, clean, batch(clean), batch(paired)


def run(archive, out, root=ROOT):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        teacher, criterion = prepare_teacher(archive, out, root, Path(tmp))
    before = state_digest(teacher)
    reference = json.loads((REPO / "08_analysis/TEACHER_ALIGN_S0.json").read_bytes())
    if before != reference["teacher_state_sha256"]:
        raise RuntimeError("Frozen teacher differs from verified alignment run")
    samples, items, clean, paired = matched_batch(root)
    with torch.no_grad():
        target = teacher(clean["img"])[1]
        assignment, _, _ = criterion.get_assigned_targets_and_loss(target, clean)
        fg, gt_indices, _, points, strides = assignment
    torch.manual_seed(0)
    student = DetectionModel("yolo11n.yaml", nc=10, verbose=False).cuda().train()
    optimizer = torch.optim.SGD(student.parameters(), lr=0.001, momentum=0.937)
    raw = student(paired["img"])
    stu_points, stu_strides = make_anchors(raw["feats"], student.stride, 0.5)
    torch.testing.assert_close(stu_points, points, rtol=0, atol=0)
    torch.testing.assert_close(stu_strides, strides, rtol=0, atol=0)
    for key, channels in (("scores", 10), ("boxes", 64)):
        if raw[key].shape != target[key].shape or raw[key].shape != (4, channels, 8400):
            raise RuntimeError("Teacher/student dense output shape mismatch")

    leaf_groups, box_groups, records = [], [], []
    eligible = torch.zeros_like(fg, dtype=torch.bool)
    for i, (sample, (_, labels)) in enumerate(zip(samples, items, strict=True)):
        covered = []
        for j, label in enumerate(labels):
            if int(label[0]) == 2:
                continue
            active = fg[i].bool() & (gt_indices[i] == j)
            if not active.any():
                continue
            eligible[i] |= active
            tensors = [data[key][i, :, active].T for data in (target, raw) for key in ("scores", "boxes")]
            leaf, box = divergences(*tensors)
            if not torch.isfinite(leaf).all() or not torch.isfinite(box).all() or leaf.min() < -1e-5 or box.min() < -1e-5:
                raise FloatingPointError("Invalid per-anchor divergence")
            zeros = divergences(*tensors[:2], *tensors[:2])
            for check in zeros:
                torch.testing.assert_close(check, torch.zeros_like(check), atol=1e-6, rtol=0)
            leaf_groups.append(leaf.mean())
            box_groups.append(box.mean())
            covered.append({"gt_row": j, "class": int(label[0]), "anchors": torch.where(active)[0].tolist()})
        records.append({**sample, "assigned_fractures": covered})
    if [bool(r["assigned_fractures"]) for r in records] != [True, True, False, False]:
        raise RuntimeError("Unexpected coverage on mild, moderate and identity controls")
    leaf_loss, box_loss = torch.stack(leaf_groups).mean(), torch.stack(box_groups).mean()
    loss = leaf_loss + box_loss
    # Check each head receives a signal exclusively at the selected raw output locations.
    signals = {}
    for key, term in (("scores", leaf_loss), ("boxes", box_loss)):
        grad, = torch.autograd.grad(term, raw[key], retain_graph=True)
        grad = grad.transpose(1, 2)
        norm = grad[eligible].norm()
        if not torch.isfinite(norm) or norm <= 0 or torch.count_nonzero(grad[~eligible]):
            raise RuntimeError(f"Invalid {key} gradient on the aligned output grid")
        signals[key] = float(norm)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 10., error_if_nonfinite=True)
    # Snapshot a trainable weight with a real gradient to distinguish an update from buffer changes.
    weight = next(p for p in student.parameters() if p.grad is not None and torch.count_nonzero(p.grad))
    previous = weight.detach().clone()
    optimizer.step()
    change = (previous - weight.detach()).norm()
    if not torch.isfinite(change) or change <= 0 or any(not p.isfinite().all() for p in student.parameters()):
        raise RuntimeError("No finite student parameter update")
    if (before != state_digest(teacher) or any(m.training for m in teacher.modules())
            or any(p.grad is not None or p.requires_grad for p in teacher.parameters())):
        raise RuntimeError("Frozen teacher changed during student update")
    save_json(out / "assignments.json", records)
    receipt = dict(stage="STUDENT_TRANSFER_S0", status="PASS", seed=0, precision="FP32",
                   source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                   checkpoint_sha256=BEST_SHA, teacher_state_sha256=before, optimizer_steps=1,
                   images=len(samples), eligible_anchors=int(eligible.sum()), covered_boxes=len(leaf_groups),
                   leaf_kl=float(leaf_loss.detach()), box_kl=float(box_loss.detach()), output_gradient_norms=signals,
                   preclip_gradient_norm=float(norm), student_weight_change_norm=float(change),
                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0))
    save_json(out / "receipt.json", receipt)
    print("Student update verified", receipt, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
