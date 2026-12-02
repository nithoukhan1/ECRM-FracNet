"""BL00 seed-zero training and clean validation on the original HBFMID split."""
import csv
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import SETTINGS

import check_baseline


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, default=str), encoding="utf-8")


class HBFMIDValidator(DetectionValidator):
    def eval_json(self, stats):
        # Export detections while retaining the same native YOLO metrics as checkpoint selection.
        return stats


def train(out, cfg, data_yaml, validation_count):
    started = time.monotonic()
    integrations = ("wandb", "clearml", "comet", "dvc", "mlflow", "neptune", "hub",
                    "raytune", "tensorboard", "sync")
    SETTINGS.update({key: False for key in integrations if key in SETTINGS})
    trainer = DetectionTrainer(overrides={**cfg, "data": str(data_yaml),
                                         "project": str(out), "name": "train"})
    steps = 0
    best_epoch = None
    progress = out / "epochs.jsonl"

    def count_step(*_):
        nonlocal steps
        steps += 1

    def start(t):
        t.optimizer.register_step_post_hook(count_step)
        if bool(t.amp) != cfg["amp"] or type(t.optimizer).__name__ != cfg["optimizer"]:
            raise RuntimeError("AMP or optimizer differs from the frozen baseline")
        save_json(out / "actual_args.json", vars(t.args))

    def record(t):
        nonlocal best_epoch
        epoch = t.epoch + 1
        if t.batch_size != cfg["batch"] or t.world_size > 1:
            raise RuntimeError("Training batch size or device count changed")
        if not all(math.isfinite(float(v)) for v in (*t.tloss.values(), *t.metrics.values())):
            raise FloatingPointError(f"Nonfinite training or validation result at epoch {epoch}")
        if t.best_fitness == t.fitness:
            best_epoch = epoch
        print(f"BL00 epoch {epoch}/{cfg['epochs']} | clean fitness {float(t.fitness):.5f} | steps {steps}", flush=True)
        with progress.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"epoch": epoch, "optimizer_steps": steps,
                                     "fitness": float(t.fitness), "best_epoch": best_epoch,
                                     "elapsed_seconds": time.monotonic() - started}) + "\n")
        if t.epoch % cfg["save_period"] == 0 or epoch == cfg["epochs"]:
            # Native final evaluation strips optimizer information from last.pt and best.pt.
            # Keep the latest unstripped checkpoint and the matching additional recovery state.
            recovery = out / "recovery"
            recovery.mkdir(exist_ok=True)
            shutil.copyfile(t.last, recovery / "latest.tmp")
            os.replace(recovery / "latest.tmp", recovery / "latest.pt")
            torch.save({"epoch": epoch, "optimizer_steps": steps, "scheduler": t.scheduler.state_dict(),
                        "model": t.model.state_dict(), "python_rng": random.getstate(),
                        "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all(),
                        "loader_rng": t.train_loader.generator.get_state() if t.train_loader.generator else None},
                       recovery / "state.tmp")
            os.replace(recovery / "state.tmp", recovery / "state.pt")

    trainer.add_callback("on_train_start", start)
    trainer.add_callback("on_model_save", record)
    trainer.train()
    with trainer.csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    if [int(row["epoch"]) for row in rows] != list(range(1, cfg["epochs"] + 1)):
        raise RuntimeError("Incomplete epoch history")
    if not steps or best_epoch is None or not all(p.is_file() for p in (trainer.best, trainer.last)):
        raise RuntimeError("Missing checkpoint or optimizer history")

    # Evaluate the selected checkpoint in FP32 and save the native post-NMS validation predictions.
    val_dir = out / "best_validation"
    validator = HBFMIDValidator(save_dir=val_dir, args={
        "model": str(trainer.best), "data": str(data_yaml), "task": "detect", "mode": "val",
        "split": "val", "device": cfg["device"], "imgsz": cfg["imgsz"], "batch": cfg["batch"],
        "workers": cfg["workers"], "conf": cfg["conf"], "iou": cfg["iou"],
        "max_det": cfg["max_det"], "rect": cfg["rect"], "agnostic_nms": cfg["agnostic_nms"],
        "half": False, "plots": False, "save_json": True})
    metrics = validator(model=str(trainer.best))
    if validator.seen != validation_count or not all(math.isfinite(float(v)) for v in metrics.values()):
        raise RuntimeError("Incomplete best-checkpoint validation")
    save_json(val_dir / "predictions.json", validator.jdict)
    save_json(val_dir / "category_map.json", dict(enumerate(validator.class_map)))
    save_json(val_dir / "metrics.json", metrics)
    return {"trained_epochs": len(rows), "best_epoch_one_based": best_epoch,
            "optimizer_steps": steps, "clean_validation_images": validator.seen,
            "best_validation_metrics": metrics, "elapsed_seconds": time.monotonic() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}


def main(out):
    check = out / "environment"
    check.mkdir()
    check_baseline.run(check)
    receipt = json.loads((check / "receipt.json").read_text())
    cfg = json.loads((check_baseline.REPO / "03_environment/BL00.json").read_text())
    began = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory() as temp:
        # Use writable copies of the verified images and text labels. Ultralytics creates its own caches.
        stage = Path(temp) / "hbfmid"
        for split in ("train", "valid"):
            for role in ("images", "labels"):
                shutil.copytree(check_baseline.ROOT / split / role, stage / split / role)
        data = yaml.safe_load((check / "dataset_train_valid.yaml").read_text())
        data["path"] = stage.as_posix()
        runtime_yaml = out / "training_data.yaml"
        runtime_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
        result = train(out, cfg, runtime_yaml, 128)
    save_json(out / "receipt.json", {"stage": "BL00", "status": "PASS", "seed": cfg["seed"],
              "started_utc": began, "finished_utc": datetime.now(timezone.utc).isoformat(),
              "source_commit": receipt["source_commit"], "config_sha256": receipt["config_sha256"],
              "test_access": "Preflight counts and matching stems only. Training and evaluation use train/valid.",
              **result})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
