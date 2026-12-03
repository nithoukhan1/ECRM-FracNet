"""Check seed-0 BL00 teacher outputs and clean foreground assignments on paired train views."""
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from augmentation_smoke import batch, create_plan, view
from check_baseline import REPO, ROOT
from check_robustness import BEST_SHA
from train_baseline import save_json


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def inspect_sample(model, criterion, root, sample, labels):
    clean, changed, labels = view(root, sample, labels, "C06")
    inputs = batch([(clean, labels)])
    clean_raw = model(inputs["img"])[1]
    other = inputs if changed is None else batch([(changed, labels)])
    other_raw = model(other["img"])[1]
    assigned, loss, _ = criterion.get_assigned_targets_and_loss(clean_raw, inputs)
    fg, gt_indices, assigned_boxes, points, strides = assigned
    other_points, other_strides = make_anchors(other_raw["feats"], criterion.stride, 0.5)
    torch.testing.assert_close(other_points, points, rtol=0, atol=0)
    torch.testing.assert_close(other_strides, strides, rtol=0, atol=0)
    for raw in (clean_raw, other_raw):
        if ([tuple(f.shape[-2:]) for f in raw["feats"]] != [(80, 80), (40, 40), (20, 20)]
                or raw["boxes"].shape != (1, 64, 8400) or raw["scores"].shape != (1, 10, 8400)
                or not torch.isfinite(raw["scores"]).all() or not torch.isfinite(raw["boxes"]).all()):
            raise RuntimeError("Unexpected teacher output grid, classes or box distributions")
    if not torch.isfinite(loss).all():
        raise RuntimeError("Nonfinite teacher assignment loss")
    if changed is None:
        torch.testing.assert_close(clean_raw["scores"], other_raw["scores"])
        torch.testing.assert_close(clean_raw["boxes"], other_raw["boxes"])

    # Single-image batches preserve label row order in the native assigner's padded targets.
    selected = torch.where(fg[0].bool())[0]
    ids = gt_indices[0, selected].long()
    if ids.numel() and (ids.min() < 0 or ids.max() >= len(labels)):
        raise RuntimeError("Foreground anchor refers to an invalid ground-truth row")
    if ids.numel():
        xy, wh = inputs["bboxes"][ids].split(2, dim=1)
        torch.testing.assert_close(assigned_boxes[0, selected], torch.cat((xy-wh/2, xy+wh/2), dim=1)*640)
    classes = inputs["cls"].flatten()[ids].long()
    keep = classes != 2
    anchors, fracture_ids, classes = selected[keep], ids[keep], classes[keep]
    # Index both raw score maps with the same clean assignment; no second assignment.
    clean_scores = clean_raw["scores"][0, classes, anchors].sigmoid()
    paired_scores = other_raw["scores"][0, classes, anchors].sigmoid()
    return {**sample, "gt_classes": labels[:, 0].astype(int).tolist(),
            "secondary_view": "identity" if changed is None else "C06",
            "all_foreground_anchors": len(selected), "fracture_anchors": anchors.tolist(),
            "fracture_gt_rows": fracture_ids.tolist(), "fracture_classes": classes.tolist(),
            "clean_leaf_scores": clean_scores.tolist(), "paired_leaf_scores": paired_scores.tolist()}


def prepare_teacher(archive, out, root, work):
    audit = work / "audit"
    subprocess.run([sys.executable, str(REPO / "04_src/preflight.py"), "--root", str(root),
                    "--out", str(audit)], check=True)
    dataset = json.loads((audit / "receipt.json").read_bytes())
    if dataset.get("reference_match") is not True:
        raise RuntimeError("HBFMID fingerprint mismatch")
    save_json(out / "dataset_receipt.json", dataset)
    with zipfile.ZipFile(archive) as bundle:
        data = bundle.read("train/weights/best.pt")
    if hashlib.sha256(data).hexdigest() != BEST_SHA:
        raise RuntimeError("BL00 checkpoint differs from the verified seed-0 teacher")
    checkpoint = work / "best.pt"
    checkpoint.write_bytes(data)
    model, _ = load_checkpoint(checkpoint, device=torch.device("cuda:0"), fuse=False)
    model.eval().requires_grad_(False)
    model.args = SimpleNamespace(**model.args)
    criterion = v8DetectionLoss(model)
    if criterion.stride.tolist() != [8, 16, 32] or criterion.reg_max != 16:
        raise RuntimeError("Unexpected teacher strides or DFL bin count")
    return model, criterion


def run(archive, out, root=ROOT):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        model, criterion = prepare_teacher(archive, out, root, work)
        before = state_digest(model)
        labels, plan = create_plan(root)
        rows = [inspect_sample(model, criterion, root, s, labels[s["image"]]) for s in plan if s["epoch"] == 1]
        if (before != state_digest(model) or any(m.training for m in model.modules())
                or any(p.requires_grad or p.grad is not None for p in model.parameters())):
            raise RuntimeError("Teacher parameters, buffers, mode or gradients changed")
        anchors = sum(len(row["fracture_anchors"]) for row in rows)
        if (len(set(r["image"] for r in rows)) != 16 or sum(r["fracture"] for r in rows) != 14
                or sum(r["secondary_view"] == "identity" for r in rows) != 2 or anchors == 0):
            raise RuntimeError("Incomplete foreground or identity-control coverage")
        save_json(out / "assignments.json", rows)
        receipt = dict(stage="TEACHER_ALIGN_S0", status="PASS", seed=0, training_epochs=0,
                       source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                       checkpoint_sha256=BEST_SHA, teacher_state_sha256=before, images=len(rows),
                       fracture_anchors=anchors, grid_locations=8400,
                       fracture_boxes=sum(sum(c != 2 for c in r["gt_classes"]) for r in rows),
                       covered_fracture_boxes=sum(len(set(r["fracture_gt_rows"])) for r in rows),
                       torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), precision="FP32")
        save_json(out / "receipt.json", receipt)
        print("Verified frozen teacher", receipt, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
