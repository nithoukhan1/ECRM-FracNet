# Research decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-02 | Keep the publisher partitions and all ten labels. P01 reads training and validation contents and checks test filenames and counts only. | Preserve the study protocol and defer test diagnostics to the frozen evaluation. |
| 2026-12-02 | Use the existing local folder as the research archive and a public GitHub repository for selected reproducibility files. | The raw dataset, third-party paper, working research design, per-image manifests, and forthcoming checkpoints belong in the local archive. |
| 2026-12-02 | Run P01 on Kaggle before freezing BL00. | Confirm the exact mounted contents and capture the execution environment before spending accelerator time. |

## Open scientific decisions

Before implementing HECC, resolve the duplicated Jensen–Shannon normalization and test endpoint behavior. Evaluate whether a mean-weight-matched control isolates selective transfer. Before full training, freeze all decisions in the tracker’s P02 and subsequent design milestones as appropriate. These are open items, not measured results.
