"""Run the two independent full_box.fit calls concurrently on isolated GPUs."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
import full_box
from transfer_pilot import fit, make_plan, REPO, ROOT, state_digest
from check_teacher_alignment import load_checkpoint, v8DetectionLoss


def weighted_worker(job):
    torch.set_num_threads(2)
    full_box.cv2.setNumThreads(1)
    teacher, _ = load_checkpoint(Path(job["teacher"]), device=torch.device("cuda:0"), fuse=False)
    teacher.eval().requires_grad_(False)
    teacher.args = SimpleNamespace(**teacher.args)
    if state_digest(teacher) != job["teacher_digest"]:
        raise RuntimeError("Teacher mismatch on second GPU")
    criterion = v8DetectionLoss(teacher)
    policy = json.loads((REPO / "03_environment/paired_pilot.json").read_bytes())
    labels, epochs = make_plan(ROOT, {**policy, "seed":123, "epochs":job["end"]})
    draws = epochs[job["start"]-1:]
    if full_box.plan_digest(draws) != job["plan_digest"]:
        raise RuntimeError("Second GPU training plan mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = yaml.safe_load(Path(job["yaml"]).read_text())
        shutil.copytree(Path(data["path"]) / "valid", work/"valid", ignore=shutil.ignore_patterns("*.cache"))
        data["path"] = str(work)
        selection = work/"selection.yaml"
        selection.write_text(yaml.safe_dump(data))
        result = fit("weighted_box", teacher, criterion, ROOT, Path(job["out"]), labels, draws,
                     selection, data["names"], 128, job["cfg"], job["initial"], seed=123,
                     full_epochs=300, recovery=Path(job["recovery"]))
    if state_digest(teacher) != job["teacher_digest"]:
        raise RuntimeError("Frozen teacher changed")
    Path(job["result"]).write_text(json.dumps(result))


def parallel_segment(archive, out, previous):
    child = None
    result_path = out/"gpu1_result.json"

    def paired_fit(arm, teacher, criterion, root, dest, labels, epochs, data_yaml, names,
                   count, cfg, initial, **kw):
        nonlocal child
        if arm == "weighted_box":
            if child.wait() != 0:
                raise RuntimeError("Second GPU training failed; inspect segment log")
            return json.loads(result_path.read_bytes())
        work = data_yaml.parent
        job = dict(teacher=str(work/"best.pt"), teacher_digest=state_digest(teacher),
                   start=epochs[0][0]["epoch"], end=epochs[-1][0]["epoch"],
                   plan_digest=full_box.plan_digest(epochs), yaml=str(data_yaml), cfg=cfg,
                   initial=initial, recovery=str(work/"weighted_box.pt"),
                   out=str(out/"weighted_box"), result=str(result_path))
        job_path = work/"worker.json"
        job_path.write_text(json.dumps(job))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ["ECRM_GPU1"],
                   YOLO_CONFIG_DIR=str(work/"settings-gpu1"))
        child = subprocess.Popen([sys.executable, __file__, "--worker", str(job_path)], env=env)
        return fit(arm, teacher, criterion, root, dest, labels, epochs, data_yaml, names, count, cfg, initial, **kw)

    full_box.fit = paired_fit
    try:
        full_box.run(archive, out, 123, previous)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        weighted_worker(json.loads(Path(sys.argv[2]).read_bytes()))
    else:
        parallel_segment(*map(Path,sys.argv[1:]))
