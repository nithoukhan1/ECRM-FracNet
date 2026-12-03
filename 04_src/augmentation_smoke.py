"""Two-epoch engineering precheck of matched flat-detector augmentation arms."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from check_baseline import REPO, ROOT
from check_robustness import SERIES, transform
from check_spatial import roi_mask
from train_baseline import save_json


def create_plan(root):
    images = sorted((root/"train/images").glob("*"))
    rng = np.random.default_rng(0)
    rng.shuffle(images)
    groups = {"fracture": [], "healthy": [], "empty": []}
    for image in images:
        labels = np.loadtxt(root/"train/labels"/(image.stem+".txt"), ndmin=2, dtype=np.float32) if (
            root/"train/labels"/(image.stem+".txt")).stat().st_size else np.empty((0,5),np.float32)
        group = "empty" if not labels.size else "fracture" if (labels[:,0]!=2).any() else "healthy"
        groups[group].append((image,labels))
    chosen = groups["fracture"][:14] + groups["healthy"][:1] + groups["empty"][:1]
    if len(chosen)!=16:
        raise ValueError("Training fixture has insufficient fracture, Healthy or empty samples")
    plan = []
    for epoch in range(2):
        order = rng.permutation(len(chosen))
        for i,ix in enumerate(order):
            image,labels = chosen[ix]
            op = list(SERIES)[i%4]
            # Deliberately exercise each branch. These fixture frequencies are not a training policy.
            plan.append({"epoch":epoch+1,"image":image.name,"operator":op,"flip":bool((i//2)%2),
                         "region":("roi","context","whole")[(i+epoch)%3],
                         "severity":"moderate" if i%5==0 else "mild",
                         "fracture":bool(labels.size and (labels[:,0]!=2).any())})
    return {p.name: lab for p,lab in chosen}, plan


def view(root, sample, labels, arm):
    image = cv2.imread(str(root/"train/images"/sample["image"]))
    if image is None or image.shape != (640,640,3):
        raise ValueError(sample["image"])
    labels = labels.copy()
    if sample["flip"]:
        image = np.ascontiguousarray(image[:,::-1])
        labels[:,1] = 1-labels[:,1]
    if not sample["fracture"]:
        return image, None, labels
    if arm == "CLEAN_REPEAT":
        return image, image, labels
    op = sample["operator"]
    index = int(sample["severity"]=="moderate")
    changed = transform(image,op,SERIES[op][index],f"{sample['epoch']}/{sample['image']}")
    if arm=="C06" and sample["region"]!="whole":
        boxes = [(int(c),((x-w/2)*640,(y-h/2)*640,(x+w/2)*640,(y+h/2)*640))
                 for c,x,y,w,h in labels if c!=2]
        roi = roi_mask(boxes)
        mask = roi if sample["region"]=="roi" else 1-roi
        changed = np.rint(image+mask[:,:,None]*(changed.astype(np.float32)-image)).clip(0,255).astype(np.uint8)
        if not np.array_equal(changed[mask==0],image[mask==0]):
            raise RuntimeError("Protected pixels changed")
    return image, changed, labels


def batch(items):
    imgs, labels = zip(*items)
    targets = np.concatenate(labels)
    indices = np.concatenate([np.full(len(lab),i,dtype=np.int64) for i,lab in enumerate(labels)])
    rgb = np.ascontiguousarray(np.stack(imgs)[:,:,:,::-1].transpose(0,3,1,2))
    return {"img":torch.from_numpy(rgb).cuda().float()/255,
            "cls":torch.from_numpy(targets[:,:1]).cuda(),"bboxes":torch.from_numpy(targets[:,1:]).cuda(),
            "batch_idx":torch.from_numpy(indices).cuda()}


def detection_loss(model, items):
    return model.loss(batch(items))[0].sum()


def run_arm(arm, root, cfg, labels, plan, cache, *, amp=False):
    torch.manual_seed(0)
    model = DetectionModel(cfg["model"],nc=10,verbose=False).cuda().train()
    model.args = get_cfg(overrides=cfg)
    initial = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.SGD(model.parameters(),lr=0.001,momentum=cfg["momentum"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0, enabled=amp)
    steps = []
    for offset in range(0,len(plan),4):
        clean, mild = [], []
        for sample in plan[offset:offset+4]:
            img, paired, lab = view(root,sample,labels[sample["image"]],arm)
            clean.append((img,lab))
            if paired is not None and sample["severity"]=="mild":
                mild.append((paired,lab))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            clean_loss = detection_loss(model,clean)
            mild_loss = detection_loss(model,mild) if mild else clean_loss.new_zeros(())
            loss = (clean_loss + 0.5*mild_loss)/len(clean)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if amp:
            gradients = [(name,p.grad) for name,p in model.named_parameters() if p.grad is not None]
            total = torch.stack([g.norm() for _,g in gradients]).norm()
            if not torch.isfinite(loss) or not torch.isfinite(total) or total <= 0:
                return {"initial_sha256":initial,"steps":steps,"status":"NUMERIC_FAILURE",
                        "failed_step":len(steps)+1,"epoch":plan[offset]["epoch"],
                        "clean_loss":str(float(clean_loss.detach())),"mild_loss":str(float(mild_loss.detach())),
                        "preclip_gradient_norm":str(float(total)),"scale":scaler.get_scale(),
                        "nonfinite_gradients":[name for name,g in gradients if not g.isfinite().all()],
                        "clean_views":len(clean),"mild_views":len(mild)}
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
        if not torch.isfinite(loss) or not torch.isfinite(norm) or norm<=0:
            raise RuntimeError("Invalid loss or gradient")
        scaler.step(optimizer)
        scaler.update()
        steps.append({"epoch":plan[offset]["epoch"],"clean_views":len(clean),"mild_views":len(mild),
                      "loss":float(loss.detach()),"gradient_norm":float(norm)})
    state = cache/f"{arm}.pt"
    torch.save(model.state_dict(),state)
    example = batch(clean[:1])["img"]
    with torch.inference_mode():
        expected = model.eval()(example)[0]
        restored = DetectionModel(cfg["model"],nc=10,verbose=False).cuda().eval()
        restored.load_state_dict(torch.load(state,map_location="cuda",weights_only=True))
        actual = restored(example)[0]
        torch.testing.assert_close(actual,expected)
    return {"initial_sha256":initial,"steps":steps,"reload_shape":list(actual.shape)}


def main(out):
    torch.set_num_threads(2)
    cfg = json.loads((REPO/"03_environment/BL00.json").read_bytes())
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        audit = tmp/"audit"
        subprocess.run([sys.executable,str(REPO/"04_src/preflight.py"),"--root",str(ROOT),"--out",str(audit)],check=True)
        if json.loads((audit/"receipt.json").read_bytes()).get("reference_match") is not True:
            raise RuntimeError("Dataset fingerprint mismatch")
        labels, plan = create_plan(ROOT)
        save_json(out/"plan.json",plan)
        results = {arm:run_arm(arm,ROOT,cfg,labels,plan,tmp) for arm in ("C05","C06")}
    a,b = results.values()
    if (a["initial_sha256"]!=b["initial_sha256"] or
            [s["mild_views"] for s in a["steps"]]!=[s["mild_views"] for s in b["steps"]]):
        raise RuntimeError("Initial state or view budgets differ")
    save_json(out/"receipt.json",{"stage":"ENG00-augmentation","status":"PASS","arms":results,
              "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
              "epochs_per_arm":2,"fixture_images":len(labels),"gpu":torch.cuda.get_device_name(0),
              "torch":torch.__version__,"precision":"FP32","purpose":"Engineering fixture only; no performance metrics."})


if __name__=="__main__":
    main(Path(sys.argv[1]))
