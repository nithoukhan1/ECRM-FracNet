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

## D02 result and D03 spatial comparison

Proceed to D03 and keep model training on hold. Moderate contrast compression produced five within-family errors among 90 correct-family matches at confidence 0.25 and IoU 0.50. All five moved from the unqualified label toward the displaced label. Strong noise left only 24 of 150 fracture boxes matched. Conditional variant errors under strong corruption must be interpreted alongside declining coverage. All conditions reuse the same 128 images.

Freeze the middle D02 severity for each of the four operators in D03. Compare the union of expanded fracture boxes with the same mask translated into disjoint context, on the identical feasible subset. Use 10% margin per side (minimum two pixels), three-pixel outer feather and a deterministic placement per image across operators. Include clean, whole-image, full-context and randomly positioned equal-area controls. Record effective area, intensity-change RMS, exclusions, matching denominators and fracture-only macro AP. Translation preserves the mask shape and area; anatomical tissue and perturbation magnitude can differ by placement. The full-context comparison uses a larger area. A spatial effect across multiple operators and evidence beyond coverage loss would justify further investigation. G3 remains open.
## D03 review and training decision

On the same 118 eligible images (147 fracture boxes), disjoint context minus fracture-region macro AP50–95 was 4.02 points for blur, 5.53 for noise, 20.08 for contrast and 1.60 for resampling. At confidence 0.25 and IoU 0.50 the contrast conditions matched 126 and 57 fractures respectively. Three of 39 correct-family paired matches had the wrong variant under fracture-region contrast. Unmatched boxes dominated. With noise the two masks had similar mean whole-image RMS intensity changes (0.00573 and 0.00547 for region and context). With contrast the ROI had a larger RMS change (0.01712 versus 0.01497). Shifts in box coverage, altered anatomical content and mask-edge effects limit a causal interpretation. The strongest evidence supports localized degradation as a training-control experiment. The stricter claim that variants need separate teacher weights remains open.

Use a two-epoch engineering fixture for C05 and C06 with identical scratch weights, examples, ordering, flips, corruption draws, loss coefficients and optimizer steps. This narrow precheck exercises paired-view construction, gradients and weight reload. Full ENG00, full-budget controls and scientific comparisons remain pending. A successful precheck does not measure an accuracy gain.

### N00 working comparison

Box-restricted augmentation is established. Zoph et al. include bounding-box-only operations in a detection augmentation search. InterAug Algorithm 1 samples boxes to define an effective context and applies transforms within it; the authors examine localization errors and compare with whole-image augmentation. Include an established box-aware comparator or clearly limit a C05/C06 result to an internal ablation. [Zoph et al., section 3](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123720562.pdf) · [InterAug, section 2.1](https://openaccess.thecvf.com/content/ICCV2023W/VIPriors/papers/Thopalli_InterAug_A_Tuning-Free_Augmentation_Policy_for_Data-Efficient_and_Robust_Object_ICCVW_2023_paper.pdf)

Li et al. preserve foreground across background changes, adding consistency to the detection loss and contrasting pooled region and text features (equations 4–7). Gu and Chen describe a degradation proxy that conditions feature refinement during training. The HBFMID YOLOv9 paper describes a sequential anatomy/fracture hierarchy. The still-proposed ECRM output-level, task-specific reliability weights require a direct controlled test. N00 remains partial: full equation and implementation comparisons for the latter two works are outstanding. [Li et al.](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Consistency_Beyond_Contrast_Enhancing_Open-Vocabulary_Object_Detection_Robustness_via_Contextual_CVPR_2026_paper.pdf) · [Gu and Chen](https://www.nature.com/articles/s41598-026-63984-0) · [HBFMID hierarchical YOLOv9](https://ieeexplore.ieee.org/document/11031726/)
