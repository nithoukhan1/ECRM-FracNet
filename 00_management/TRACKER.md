# ECRM-FracNet progress

Current milestone: **P03, the BL00 seed-0 baseline**. P01 and P02 passed on Kaggle and their downloaded evidence passed local review. Full study training runs completed: **0**.

| Phase | Deliverable | Status | Evidence or exit condition |
|---|---|---|---|
| P00 | Unified research design | Draft ready | Local master file `HBFMID_ECRM_FracNet`; pilot decisions recorded in [decisions](DECISIONS.md) |
| P01 | Original-split preflight | Verified | Local and downloaded Kaggle fingerprints match the [reference](../02_dataset/p01_reference.json). |
| P02 | Frozen baseline protocol | Verified on Kaggle | [BL00 settings](../03_environment/BL00.json); ten-class FP32/AMP inference and CUDA NMS passed. |
| P03 | Fresh flat YOLO11n baseline (BL00) | Ready for Kaggle | Seed 0, 300 epochs. Review the completed epoch log, checkpoints, validation predictions, runtime and training receipt. |
| P04 | Error diagnostics and novelty review | Pending | Within-family errors, equal-area perturbations and nearest-method comparison |
| P05 | Compositional head | Pending | Native parity, tests and matched head controls |
| P06 | Paired views and flat teacher transfer | Pending | Verified geometry, frozen teacher and exposure-matched controls |
| P07 | Hierarchical reliability weighting | Pending | Full method versus uniform, shared and non-nested controls |
| P08 | Model selection | Pending | Frozen validation decision and rationale |
| P09 | Repeated seeds and efficiency | Pending | Paired runs and student-only profiling |
| P10 | Frozen publisher test evaluation | Pending | Model list and protocol locked before test inference |
| P11 | Manuscript and reproducibility archive | Pending | Tables traceable to saved runs; target journal eligibility checked |

## Run log

| Run | Environment | Result | Evidence |
|---|---|---|---|
| P01/local-reference-001 | Local | PASS | 1,347 training images / 1,548 boxes, 128 validation images / 157 boxes, 64 test file pairs. Three empty train labels. Full receipt, support and manifest in `07_runs/P01/local-reference-001/`. |
| P01/local-verified-002 | Local, pinned code | PASS | Reference matched; zip CRC and every member checksum verified. Source `f833e45ab9ac3270f4b6971f24783c482a0c6f8e`. Archive `07_runs/P01/local-verified-002/P01_results.zip`, SHA-256 `9b541475b9b8cc574ce6d55ab238c94b681ae2f3a8444e57dc705a7c94a5ae0c`. |
| P01/notebook integration | Local simulation | PASS | Tested a fresh clone, pinned checkout, data scan and archive verification with local input and temporary output. Missing version stopped execution; missing input produced a failure receipt. |
| P01/Kaggle attempt 1 | Kaggle | Stopped before audit | User reported the original notebook raised ValueError on its default version setting. No dataset result from this attempt. |
| P01/Kaggle retry | Kaggle | PASS, locally verified | `07_runs/P01/P01_results-v1.zip` SHA-256 `ee178eae8f1e529054ea4c0ba735e6ee9f2f86505e942aab6df8bcea9f21b987`; executed `07_runs/P01/ecrm-p01-preflight.ipynb` SHA-256 `203952ab19e41e5284a1338ee5a29123766f0969b1c00d3065133068e901a01b`. Source `f833e45ab9ac3270f4b6971f24783c482a0c6f8e`. Kaggle datasetVersion sourceId 22249040; display version and saved run URL unrecorded. Archive CRC, member hashes, printed hash, source, class support and dataset identity verified. |
| P02/local GPU smoke | GTX 1660 Ti, torch 2.5.1+cu121 | PASS | Ran the pinned wheel and protocol checker with the local dataset path. Finite FP32/AMP output shape [1, 14, 8400], strides [8, 16, 32], 16 DFL bins, CUDA NMS and checkpoint-fitness checks passed. Zero training epochs. |
| P02/Kaggle | Tesla T4, torch 2.11.0+cu130, Ultralytics 8.4.215 | PASS, locally verified | Run folder `07_runs/P02/kaggle-0514d431/`. ZIP SHA-256 `5a2451ebe6e03058ec19c4a221f8077c49122a261763120060f9d8b77314e03c`. Executed notebook SHA-256 `d05793d2e8c3858a7e2192a1457b8c177b2ac0590a90f529cea977363606afb7`. Output hash, source commit, seven source files, dataset and config matched. Two GPUs visible, zero epochs. Saved version URL unrecorded. |
| BL00/local integration | Reduced train/valid fixture, GTX 1660 Ti | Engineering check | First check caught dictionary-valued native losses in the epoch callback. Corrected and reran the train, checkpoint, best-validation and recovery paths for one epoch. Excluded from study results. |

For every subsequent run append a row, including failures. Update the phase status only after reviewing its deliverable. Keep unsuccessful attempts under their original run IDs.
