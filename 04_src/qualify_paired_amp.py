"""Qualify the paired AMP objective against the saved ENG00 FP32 fixture."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from augmentation_smoke import create_plan, run_arm
from check_baseline import REPO, ROOT
from train_baseline import save_json

FP32_PLAN = "d57ccc166353d8d0bfe393ca653e3132143185caa9cb1bc8ecab0ba12b2f7cb3"
FP32_INITIAL = "33fea17157cb3205e53f9412fe739630f6d20a8df07710fa2dc7e723193e65cc"


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a T4 accelerator")
    torch.set_num_threads(2)
    cfg = json.loads((REPO/"03_environment/BL00.json").read_bytes())
    with tempfile.TemporaryDirectory() as dirname:
        cache = Path(dirname)
        audit = cache/"audit"
        subprocess.run([sys.executable,str(REPO/"04_src/preflight.py"),"--root",str(ROOT),"--out",str(audit)],check=True)
        if json.loads((audit/"receipt.json").read_bytes()).get("reference_match") is not True:
            raise ValueError("Dataset fingerprint mismatch")
        labels, plan = create_plan(ROOT)
        plan_path = out/"plan.json"
        save_json(plan_path,plan)
        plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        if plan_sha != FP32_PLAN:
            raise RuntimeError("Training plan differs from the saved FP32 run")
        arms = {}
        for name in ("C05","C06"):
            result = run_arm(name,ROOT,cfg,labels,plan,cache,amp=True)
            if result["initial_sha256"] != FP32_INITIAL:
                raise RuntimeError("Initialization differs from the saved FP32 run")
            if "status" not in result:
                if (len(result["steps"])!=8 or result["reload_shape"]!=[1,14,8400]
                        or sum(s["mild_views"] for s in result["steps"])!=20):
                    raise RuntimeError("Incomplete AMP qualification")
                result["status"] = "PASS"
            arms[name] = result
            save_json(out/f"{name}.json",result)
            print(f"{name} {result['status']} after {len(result['steps'])} optimizer steps",flush=True)
    verdict = "AMP_PILOT_ELIGIBLE" if all(x["status"]=="PASS" for x in arms.values()) else "USE_MATCHED_FP32"
    save_json(out/"receipt.json",{"stage":"ENG00-AMP","status":"COMPLETE","verdict":verdict,
              "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
              "plan_sha256":plan_sha,"initial_sha256":FP32_INITIAL,"gpu":torch.cuda.get_device_name(0),
              "torch":torch.__version__,"precision":"FP16 autocast with FP32 weights, GradScaler initial scale 1",
              "arm_status":{name:v["status"] for name,v in arms.items()}})


if __name__=="__main__":
    run(Path(sys.argv[1]))
