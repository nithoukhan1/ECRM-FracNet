"""P02 GPU and protocol checks. No optimization or test evaluation."""
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torchvision
import ultralytics
from torchvision.ops import nms
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.metrics import Metric

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("/kaggle/input/datasets/nithoukhan2/hbfmid/Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection")


def run(out):
    if ultralytics.__version__ != "8.4.215":
        raise RuntimeError("Ultralytics version mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU accelerator in Kaggle and run the saved version again")
    cfg_path = REPO / "03_environment/BL00.json"
    overrides = json.loads(cfg_path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        audit = Path(tmp) / "audit"
        subprocess.run([sys.executable, str(REPO / "04_src/preflight.py"), "--root",
                        str(ROOT), "--out", str(audit)], check=True)
        if json.loads((audit / "receipt.json").read_text()).get("reference_match") is not True:
            raise RuntimeError("Input fingerprint not verified")
        for name in ("identity.json", "dataset_train_valid.yaml"):
            shutil.copyfile(audit / name, out / name)
    overrides["data"] = str(out / "dataset_train_valid.yaml")
    args = get_cfg(overrides=overrides)
    (out / "resolved_args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    torch.manual_seed(args.seed)
    model = DetectionModel(args.model, nc=10, verbose=False).eval().cuda(0)
    with torch.inference_mode():
        image = torch.zeros((1, 3, args.imgsz, args.imgsz), device="cuda:0")
        for mixed_precision in (False, True):
            with torch.autocast("cuda", enabled=mixed_precision):
                predictions, raw = model(image)
            if tuple(predictions.shape) != (1, 14, 8400) or not predictions.isfinite().all():
                raise RuntimeError("YOLO11n output shape or finiteness check failed")
        boxes = torch.tensor([[1., 1., 5., 5.], [1., 1., 5., 5.]], device="cuda:0")
        if nms(boxes, torch.tensor([0.9, 0.8], device="cuda:0"), args.iou).tolist() != [0]:
            raise RuntimeError("torchvision CUDA NMS failed")
    version_files = ["cfg/default.yaml", "cfg/models/11/yolo11.yaml", "utils/metrics.py",
                     "utils/tal.py", "utils/loss.py", "engine/trainer.py", "nn/modules/head.py"]
    package = Path(ultralytics.__file__).parent
    probe = Metric()
    probe.mean_results = lambda: [0.2, 0.3, 0.4, 0.55]
    if probe.fitness() != 0.55:
        raise RuntimeError("Native detector fitness differs from clean validation mAP50-95")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=freeze"], text=True)
    (out / "installed-packages.txt").write_text(freeze)
    receipt = {
        "stage": "P02", "status": "PASS", "trained_epochs": 0,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "runtime": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                    "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
                    "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "gpu": torch.cuda.get_device_name(0), "gpu_count_visible": torch.cuda.device_count(),
                    "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()},
        "model": {"raw_keys": sorted(raw), "decoded_shape": list(predictions.shape),
                  "reg_max": model.model[-1].reg_max, "strides": model.stride.tolist()},
        "model_selection": "Highest clean validation mAP50-95; native best.pt, latest tied epoch",
        "source_hashes": {f: hashlib.sha256((package / f).read_bytes()).hexdigest() for f in version_files}}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
