"""Verify the saved D03 run and compute paired image-bootstrap intervals for recall."""
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from diagnose_clean import diagnose

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "07_runs/D03"
OPERATORS = ("blur_1.6", "noise_0.03", "contrast_0.65", "resample_0.5")
REGIONS = ("whole", "roi", "context", "matched_context", "matched_random")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def review():
    archive = RUN / "D03_results.zip"
    book = RUN / "ECRM_D03_Spatial.ipynb"
    nb = json.loads(book.read_bytes())
    template = json.loads((ROOT/"06_notebooks"/book.name).read_bytes())
    assert all("".join(a["source"]).strip() == "".join(b["source"]).strip()
               for a,b in zip(nb["cells"], template["cells"], strict=True))
    output = "".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
    checksum = digest(archive.read_bytes())
    assert "Report SHA-256 "+checksum in output and "D03 PASS" in output
    with zipfile.ZipFile(archive) as z:
        def read(name):
            return json.loads(z.read(name))
        sums = read("checksums.json")
        assert sorted(z.namelist()) == sorted([*sums, "checksums.json"]) and z.testzip() is None
        assert all(digest(z.read(k)) == v for k,v in sums.items())
        r = read("receipt.json")
        assert (r["status"],r["stage"],r["trained_epochs"]) == ("PASS","D03",0)
        assert r["source_commit"] in "".join(template["cells"][-1]["source"])
        assert r["checkpoint_sha256"] == read("bl00_input.json")["checkpoint_sha256"] == "2c9424fc014dd9224444302e9f7eb2456e7b428e0387485af28277ad7281fd2d"
        manifest = read("mask_manifest.json")
        names = sorted(k for k,v in manifest.items() if "excluded" not in v)
        assert len(manifest) == r["input_images"] == 128 and len(names) == r["eligible_images"] == 118
        truth = {}
        p01 = ROOT/"07_runs/P01/local-verified-002/manifest.csv"
        assert digest(p01.read_bytes()) == json.loads((ROOT/"02_dataset/p01_reference.json").read_bytes())["train_valid_manifest_sha256"]
        with p01.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                image = Path(row["relative_image_path"]).name
                if row["split"] != "valid" or image not in names:
                    continue
                labels = (ROOT/"Bone Fractures Detection"/row["relative_label_path"]).read_bytes()
                assert digest(labels) == row["label_sha256"]
                truth[image] = []
                for line in labels.decode().splitlines():
                    c,x,y,w,h = map(float,line.split())
                    if c != 2:
                        truth[image].append((int(c),((x-w/2)*640,(y-h/2)*640,(x+w/2)*640,(y+h/2)*640)))
        support = np.array([len(truth[n]) for n in names])
        assert sum(support) == r["fracture_boxes"] == 147
        keys = ["clean"]+[f"{op}_{region}" for op in OPERATORS for region in REGIONS]
        assert set(keys) == set(r["fracture_macro_scores"])
        counts, conditions, contrasts = {}, {}, {}
        for key in keys:
            s = read(key+"/summary.json")
            ap = [v for c,v in s["per_class_ap50_95"].items() if int(c)!=2]
            score = r["fracture_macro_scores"][key]
            assert len(ap)==9 and math.isclose(float(np.mean(ap)), score)
            pixels = read(key+"/pixel_diagnostics.json")
            if key != "clean":
                assert set(pixels)==set(names)
                if key.endswith(("_roi","_matched_context","_matched_random")):
                    assert all(math.isclose(pixels[n]["weight_sum"],manifest[n]["roi_weight_sum"],abs_tol=1e-8) for n in names)
            mapping = {v:int(k) for k,v in read(key+"/category_map.json").items()}
            pred = {}
            for idx,p in enumerate(read(key+"/predictions.json")):
                assert p["file_name"] in truth
                c = mapping[p["category_id"]]
                if c != 2:
                    x,y,w,h = p["bbox"]
                    pred.setdefault(p["file_name"],[]).append((idx,p["score"],c,(x,y,x+w,y+h)))
            for d in s["diagnostics"]:
                reproduced, matches = diagnose(truth,pred,d["confidence"],d["iou"])
                assert json.loads(json.dumps(reproduced)) == d
                if (d["confidence"],d["iou"]) == (0.25,0.5):
                    hit = {n:0 for n in names}
                    for n,*_,outcome in matches:
                        hit[n] += outcome!="missed"
                    counts[key] = np.array([hit[n] for n in names])
                    conditions[key] = {"fracture_macro_ap":score,"all_fractures":d["all_fractures"],
                        "paired_classes":d["paired_classes"],"unmatched_predictions":d["unmatched_predictions"],
                        "mean_image_rms":float(np.mean([v["image_rms"] for v in pixels.values()])) if pixels else 0}
        draws = np.random.default_rng(0).integers(0,len(names),(10000,len(names)))
        for op in OPERATORS:
            roi, ctx = op+"_roi", op+"_matched_context"
            diff = counts[ctx] - counts[roi]
            bootstrap = 100*diff[draws].sum(axis=1)/support[draws].sum(axis=1)
            contrasts[op] = {"context_minus_roi_ap_pp":100*(conditions[ctx]["fracture_macro_ap"]-conditions[roi]["fracture_macro_ap"]),
                "context_minus_roi_localization_recall_pp":100*int(diff.sum())/int(support.sum()),
                "recall_difference_paired_image_percentile_95":np.percentile(bootstrap,[2.5,97.5]).tolist()}
        return {"archive_sha256":checksum,"notebook_sha256":digest(book.read_bytes()),"verified_members":len(sums),
                "receipt":r,"conditions":conditions,"contrasts":contrasts,
                "interval_method":"Localization recall at confidence 0.25 and IoU 0.50. Paired resampling of 118 images, all boxes per image retained, 10000 draws, numpy seed 0; exploratory, no patient grouping."}


if __name__ == "__main__":
    result = review()
    (ROOT/"08_analysis/BL00_D03.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result["archive_sha256"], result["notebook_sha256"], result["verified_members"])
    print(json.dumps(result["contrasts"],indent=2))
