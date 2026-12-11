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
