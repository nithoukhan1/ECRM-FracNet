# Research decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-02 | Keep the publisher partitions and all ten labels. P01 reads training and validation contents and checks test filenames and counts only. | Preserve the study protocol and defer test diagnostics to the frozen evaluation. |
| 2026-12-02 | Use the existing local folder as the research archive and a public GitHub repository for selected reproducibility files. | The raw dataset, third-party paper, working research design, per-image manifests, and forthcoming checkpoints belong in the local archive. |
| 2026-12-02 | Run P01 on Kaggle before freezing BL00. | Confirm the exact mounted contents and capture the execution environment before spending accelerator time. |

## Baseline protocol prepared after P01

Use the scratch YOLO11n detector with the original ten labels and the versioned BL00 configuration. Start with seed 0, 640 px, batch 16, SGD and 300 epochs on GPU 0. The matched seed set planned for final comparisons is 0, 42, 123, 3407 and 2030. Disable optional Albumentations transforms with an empty list to keep blur and other appearance perturbations under experimental control. The pinned Ultralytics 8.4.215 wheel has SHA-256 `a1625f08b3148849ffad258f957801d84b690bdfd1ff60df0c0e0a297f9bf017`.

Select each checkpoint by highest clean validation mAP50–95. The pinned trainer saves the latest tied maximum. Record clean mAP50, mAP50–95 and class support. For the subsequent robustness comparison, average whole-image mAP50–95 equally across the four planned operators and three severities. Freeze severities and practical margins after baseline diagnostics and before candidate comparisons. P02 checks the Kaggle runtime and synthetic forward path; record actual training speed, batch memory and optimizer behavior during BL00.

## Open scientific decisions

D01 found zero wrong variants among 102 correctly localized, correct-family paired boxes at confidence 0.25 and IoU 0.50. Fourteen paired GT boxes were missed. Across all fracture classes 128/150 boxes matched at IoU 0.50 and 55/150 at IoU 0.75. G2 meets its label-support criterion but fails its clean confusion criterion. Defer CMH/HECC training. Keep the existing D02 four-operator, three-severity grid to test whether degradation changes the error pattern. Report missed boxes, conditional errors and denominators together. The clean result favors investigating localization and does not establish a cause for its errors.

Before implementing HECC, resolve the duplicated Jensen–Shannon normalization and test endpoint behavior. Evaluate whether a mean-weight-matched control isolates selective transfer. Before full training, freeze all decisions in the tracker’s P02 and subsequent design milestones as appropriate. These are open items, not measured results.
