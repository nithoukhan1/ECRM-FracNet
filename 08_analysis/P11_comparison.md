# P11 · HBFMID comparison table

Scores are percentages. The study rows report arithmetic means over five seeds for the matched students. The primary endpoint averages mAP50–95 over twelve corrupted versions of the same publisher images.

| Method and evidence | Evaluation set | Clean mAP50 | Clean mAP50–95 | Corrupted mAP50–95 |
|---|---|---:|---:|---:|
| BL00 YOLO11n teacher, single seed | Validation | 90.60 | 48.96 | See D02 |
| Matched supervised YOLO11n | Validation | — | 43.54 | 38.09 |
| Selective box transfer | Validation | — | 43.52 | 38.99 |
| Matched supervised YOLO11n | Publisher test | 72.69 | 39.74 | 34.58 |
| Selective box transfer | Publisher test | 73.66 | 40.36 | 36.69 |
| Parvin and Rahman, YOLOv8 at 200 epochs | Published validation, Tables 4–5 | 92.00 | 48.00 | — |
| LiteFracNet paper, YOLO11n comparison | Published HBFMID evaluation | 89.88 | — | — |
| LiteFracNet | Published HBFMID evaluation | 93.53 | — | — |

Dashes indicate values omitted from this table. BL00 supplied the frozen teacher and used a different training recipe. The matched students isolate the addition of selective transfer. The held-out corruption difference was +2.11 points (paired sample SD 3.53, four positive seeds). Its validation counterpart was +0.90 points. Both findings belong in the manuscript.

The base paper identifies 92% as clean mAP50 for its 200-epoch model and labels the class table as validation. The LiteFracNet paper reports the same split counts (1,347/128/64) and a higher published clean mAP50. File identity, evaluation settings and training budget still need reconciliation for a controlled cross-paper comparison. A robustness ranking would require applying the same perturbations and scoring both methods with the same evaluator. [Base article](https://doi.org/10.1007/s10489-024-05588-7) · [LiteFracNet](https://doi.org/10.3390/app16157484)

## Held-out robustness by degradation

Each row pools three severities equally within seed, then averages across the five seeds. This descriptive breakdown uses the locked P10 predictions.

| Degradation | Supervised | Selective | Difference (points) |
|---|---:|---:|---:|
| Blur | 35.96 | 38.15 | +2.19 |
| Noise | 35.96 | 36.66 | +0.70 |
| Contrast | 28.55 | 32.04 | +3.49 |
| Resample | 37.84 | 39.90 | +2.06 |

[Held-out scores](P10.json) · [Validation scores](FULL_BOX_five_seed_summary.json) · [BL00 and D02 evidence](../00_management/TRACKER.md)

## Held-out corrupted AP by fracture class

Box counts refer to original annotations on 64 images. AP averages the 12 conditions and five seeds. A missing ground-truth class has undefined AP.

| Fracture | Boxes | Supervised (%) | Selective (%) | Difference (points) |
|---|---:|---:|---:|---:|
| Comminuted | 9 | 10.73 | 12.12 | +1.39 |
| Greenstick | 1 | 50.15 | 55.69 | +5.54 |
| Linear | 0 | undefined | undefined | undefined |
| Oblique Displaced | 17 | 33.62 | 34.81 | +1.19 |
| Oblique | 2 | 16.97 | 17.18 | +0.21 |
| Segmental | 0 | undefined | undefined | undefined |
| Spiral | 3 | 40.28 | 41.38 | +1.11 |
| Transverse Displaced | 23 | 25.03 | 25.69 | +0.66 |
| Transverse | 8 | 31.95 | 30.13 | -1.82 |

## Method novelty and remaining evidence

Localization distillation and selecting reliable teacher targets have published precedents. Our candidate contribution is the continuous product of clean teacher-to-annotation IoU and clean-to-altered teacher IoU at matched fracture locations under label-supervised YOLO11n training. Exact priority for this combination remains open. Compare the teacher signal and weighting equation directly with [Localization Distillation](https://arxiv.org/abs/2102.12252), [Soft Teacher box jittering](https://openaccess.thecvf.com/content/ICCV2021/papers/Xu_End-to-End_Semi-Supervised_Object_Detection_With_Soft_Teacher_ICCV_2021_paper.pdf) and [quality-guided supervised detector distillation](https://www.mdpi.com/2079-9292/15/23/5519).

The five-seed full-budget comparison establishes the effect of adding selective transfer to matched supervision. The constant-weight comparison covers two 30-epoch pilots. For stronger attribution, predeclare a validation-only full-budget constant-weight arm using the existing paired seeds and frozen settings. Treat it as a follow-up conceived after the publisher test. A separate external evaluation would address generalization.
