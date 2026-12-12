# ECRM-FracNet progress

Current milestone: **P10 publisher test evaluation verified. P11 comparison and manuscript work is next. Step 22 complete. All five matched pairs finished 300 epochs. Mean corrupted validation improved by 0.90 points, below the +1.0-point practical target.** Full-budget detectors completed: **11** (BL00 plus five matched pairs). Completed 30-epoch pilot detectors: **17** (six augmentation, nine teacher-transfer and two head-comparison models). The nearest-method review remains open.

| Phase | Deliverable | Status | Evidence or exit condition |
|---|---|---|---|
| P00 | Unified research design | Draft ready | Local master file `HBFMID_ECRM_FracNet`; pilot decisions recorded in [decisions](DECISIONS.md) |
| P01 | Original-split preflight | Verified | Local and downloaded Kaggle fingerprints match the [reference](../02_dataset/p01_reference.json). |
| P02 | Frozen baseline protocol | Verified on Kaggle | [BL00 settings](../03_environment/BL00.json); ten-class FP32/AMP inference and CUDA NMS passed. |
| P03 | Fresh flat YOLO11n baseline (BL00) | Verified | Seed 0, 300 epochs, 6,427 optimizer steps. Epoch 210 selected. Clean final FP32 mAP50 0.90602, mAP50–95 0.48961. |
| P04 | Error diagnostics and novelty review | D01–D03 complete; N00 partial | [D03 paired results](../08_analysis/BL00_D03.json). Spatial sensitivity supports a matched augmentation pilot. Clean variant-confusion criterion unmet. Full HECC novelty audit pending. |
| P05 | Compositional head | Seed-0 comparison verified; factorization-only head parked | Four-label macro AP fell 9.58 points and overall clean AP fell 5.70. Auxiliary supervision remains untested. |
| P06 | Paired views and flat teacher transfer | Augmentation controls piloted | C05/C06 verified at seeds 0 and 42. Clean repeat verified at both seeds. Teacher alignment verified on the T4. Isolated student update verified on Kaggle. Joint update check verified. The four-arm seed-0 comparison favored the supervised control. |
| P07 | Hierarchical reliability weighting | Localization component passed the seed-0 training screen | Selective weighting passed the seed-42 screen against both controls. Five-seed mean gain was +0.90 points, below the +1.0-point target. Family/variant-weighted training is outside the current localization comparison. |
| P08 | Model selection | Verified | [Ten checkpoint hashes and held-out protocol](../03_environment/held_out_protocol.json) |
| P09 | Repeated seeds and efficiency | Five pairs and T4 profiling verified | Paired runs and student-only profiling |
| P10 | Frozen publisher test evaluation | Verified | Model list and protocol locked before test inference |
| P11 | Manuscript and reproducibility archive | In progress | Tables traceable to saved runs; target journal eligibility checked |

## How to read project progress

All twenty-two numbered Kaggle workflow steps through full-budget validation are complete. Step 15 has a partial control notebook export and a complete result ZIP. D01 was a separate local analysis of saved predictions. The 12 research milestones above cover the full study. Six are verified (P01–P03, P08–P10), five are drafted or partly complete (P00, P04–P07), and one remains for manuscript and archiving (P11). There are eleven full-budget detectors and seventeen 30-epoch pilot detectors. The FP32 and AMP engineering fixtures are separate.

An epoch visits all 1,347 original training images once. The pilot budget was fixed at 30 epochs to screen augmentation choices at equal cost before longer comparisons. Each pilot uses 40,410 primary image presentations and 10,110 optimizer updates. The checkpoint with highest clean validation mAP50–95 is selected, with the earliest epoch breaking ties. The budget does not establish convergence. The 300-epoch BL00 baseline uses a different optimizer schedule and batch configuration.

### From baseline to the final comparison

| Kaggle step | Question answered |
|---|---|
| 1–3 | Are the data and GPU setup reproducible, and how well does ordinary YOLO11n perform at 300 epochs? |
| 4–5 | Where does this baseline lose performance when validation images are degraded? D01 also examined clean predictions locally. |
| 6–7 | Can we make paired image views and update the detector with finite gradients on the training hardware? |
| 8–11 | Does selecting the region to perturb beat whole-image augmentation or an extra clean view at the same 30-epoch budget? Six models cover three choices and two seeds. |
| 12–14 | Do the teacher and student refer to the same image locations, and can the student learn jointly from labels and teacher outputs? |
| 15–16 | Does copying class scores, boxes, or both beat the supervised control? All three scored lower on the seed-0 corruption mean. |
| 17 | Can we compute separate reliability weights for location, family and variant? The saved forward-only audit passed. |
| 18 | Does a family/variant head improve the four related labels under identical supervised training? Both advance criteria failed. |
| 19 | Does selectively weighting teacher boxes improve flat-student detection? Both reference comparisons favored weighting and the clean guardrail passed. |
| 20 | Can one constant box weight reproduce the selective result? Selective weighting led by 5.30 points on the 12-condition mean at seed 0. |
| 21 | Does selective box weighting beat both controls with a fresh student seed? Yes on the corruption mean; the advantage over supervised narrowed to 0.09 points at seed 42. |

The next comparison trains fresh supervised and selective-weight flat students at 300 epochs with matched training settings. The full three-component detector, full-budget candidate comparisons and test-set scoring remain open. Complete the nearest-method review before drawing novelty claims.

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

### BL00 and D01 evidence

The executed notebook and archive are in `07_runs/BL00/`. Archive SHA-256 `fc0d154813e9df0a8964f035371038e328159d6c92f3ec34531b5eefc6c6b529`; notebook SHA-256 `05c99daf977416699fcf9ae9da987dc0e05476b8f6bd2072c43d475ed017bdae`; best checkpoint SHA-256 `2c9424fc014dd9224444302e9f7eb2456e7b428e0387485af28277ad7281fd2d`. All 66 checksummed files, notebook source/output, epoch history, configuration, runtime and dataset reference verified. Saved Kaggle version URL unrecorded. A local FP32 replay on all 128 validation images reproduced the reported clean mAP50–95.

### D02 saved run

Both downloaded files are under `07_runs/D02/`. SHA-256 for the ZIP is `a995db8497be6b557f19a8268fc384e8cf704175afc356b6257b68f7a96cd4ba`; SHA-256 for the executed notebook is `6b9acb86e477510a708efdfbe91d7ad5edad2e816c93e0fb57fdd1d17d4eb06e`. Source `c9ee8bfb014ee7250dca6a6579116a2f44ecdc00`. Kaggle input source IDs 22249040 (dataset) and 377012353 (BL00 output). Saved D02 URL unrecorded. Verified all 40 member hashes, clean prediction and metric parity with BL00, all 13 condition means and all 52 matching summaries. Mean corrupted mAP50–95 was 0.38221 versus 0.48961 clean. Zero training epochs.

D03 local engineering check used the frozen seed-zero checkpoint and the clean, moderate-noise ROI, and matched-context views. All 118 eligible images had identical ROI and matched-context pixel weight sums. Seven images had no fracture boxes and three lacked a feasible disjoint translation; 147 fracture boxes remained.

### D03 Kaggle runs

D03 Kaggle attempt `125ed62f` stopped during input discovery after Ultralytics installed. The old runner required the literal filename `BL00_results.zip`. The pasted log is archived locally under `07_runs/D03/kaggle-125ed62f/`; the printed ZIP is a failure report. The revised notebook checks the supplied BL00 dataset mount for the verified checkpoint before setup. Local checks passed for an expanded package, a renamed ZIP, the original saved-run archive and rejection of altered weights. Kaggle retry pending.

The successful retry is archived in `07_runs/D03/`. ZIP SHA-256 `b9c27139d8d2bdb50e025698a0e51a69c8482273f2193c8682076fb2f9bf3522`, executed notebook SHA-256 `5c1e3159c3c214fe5483581e7fe347e0a85deab861efa4c2d28763a828f506a7`. Verified notebook and checkpoint identity, all 87 member hashes, all 21 AP summaries and all matching settings against local labels. Dataset source IDs 22249040 and 23306682; saved URL unrecorded. Zero training epochs. The paired analysis script is `04_src/review_spatial.py`.

### Augmentation precheck

The initial local FP16 mixed-precision paired run produced nonfinite gradients on the GTX 1660 Ti. Lowering the loss scale and running the detection criterion in FP32 still triggered the gradient check. The explicitly FP32 fixture passed on the same device for both arms.

2026-12-03: Verified the Kaggle FP32 precheck under `07_runs/ENG00/`. ZIP SHA-256 `985f6f2417cd858e9bdc31b98dc71f67b7d26fe1762daeabc938726b2b81d6e6`; executed notebook SHA-256 `21d054845173ac5ba8b321ea13e1eb89619bae8657e53b715abd4e51522c4d43`. Notebook source, output checksum, both archive members, 16 training filenames per epoch, fracture flags, common initial state, per-step view counts, finite positive losses and gradient norms, and reload checks verified. C05 and C06 each took 8 SGD steps on a Tesla T4, with 32 clean views and 20 supervised mild views. No validation AP was evaluated. Saved run URL unrecorded.

Local precision diagnostic replayed the Kaggle fixture on the GTX 1660 Ti. Both FP16-autocast arms reported a nonfinite clean loss before their first optimizer update; the mild loss was finite on that batch. The FP32 C05 regression check still passed all eight updates and the reload check. T4 AMP qualification pending.

### T4 qualification and matched pilot

| Run | Outcome | Evidence |
|---|---|---|
| ENG00-AMP, Kaggle | AMP_PILOT_ELIGIBLE | Source `7532f39f2491b88bcb5df82cbcd23c62f2a18664`. Both arms passed 8 updates with 32 clean and 20 supervised mild views each. The initial weights, ordered plan and per-step budgets matched the FP32 fixture. Finite losses and gradients and checkpoint reload verified. |
| C05/C06 pilot, seed 0 | PASS, locally verified | 30 epochs and 10,110 updates per arm. See the [condition scores and artifact hashes](../08_analysis/PAIRED_PILOT_S0.json). |
| C05/C06 pilot, seed 42 | PASS, locally verified | [Condition scores and artifact hashes](../08_analysis/PAIRED_PILOT_S42.json). |
| Clean-repeat pilot, seed 0 | PASS, locally verified | [Condition scores, deltas and artifact hashes](../08_analysis/CLEAN_REPEAT_S0.json). |
| Clean-repeat pilot, seed 42 | PASS, locally verified | [Condition scores, comparisons and hashes](../08_analysis/CLEAN_REPEAT_S42.json). |
| Frozen BL00 teacher alignment, seed 0 | PASS, locally verified | [Fixture counts and artifact hashes](../08_analysis/TEACHER_ALIGN_S0.json). Zero training epochs. |
| Flat student transfer, seed 0 | PASS, locally verified | [One-update receipt and hashes](../08_analysis/STUDENT_TRANSFER_S0.json). |
| Joint supervised and teacher training, seed 0 | PASS, locally verified | [Step-14 hashes and result](../08_analysis/JOINT_TRANSFER_S0.json). Two epochs per arm on 16 training images. |
| Transfer validation pilot, seed 0 | Both result ZIPs verified | [Scores, per-condition differences and provenance](../08_analysis/TRANSFER_PILOT_S0.json). Control notebook output ends at epoch 25. |
| Class-only and box-only transfer pilots, seed 0 | Both saved runs verified | [Four-arm comparison, interactions and archive hashes](../08_analysis/TRANSFER_COMPONENTS_S0.json). |
| Frozen-teacher reliability audit, seed 0 | Full local check passed; Kaggle pending | Forward passes on the original training split with one frozen C06 draw per image. |

The verified files are under `07_runs/ENG00/AMP/`. ZIP SHA-256 `3650d282ad7dd19f3a37af9e32dbe711b948455a84973a3d89277848e78210b4`. Executed notebook SHA-256 `c1455636859e7b7c7b9b6216c8772e5c59d9825d569f1014f6a1905725a90b95`. Notebook cell text, printed ZIP hash, archive CRC and all four member hashes in the manifest matched. Saved version URL unrecorded.

The local integration check used the pinned Ultralytics 8.4.215 wheel and the GTX 1660 Ti in FP32. Both arms trained on a four-image fixture, saved and reloaded checkpoints, and completed clean selection. The selected C06 checkpoint also completed all 12 D02 corruptions on four validation images.

### Seed-0 pilot results

The saved run on the Tesla T4 is archived in `07_runs/PAIRED_PILOT/`. The executed cells matched the pinned notebook. The printed ZIP digest, archive CRC, 92 member checksums, dataset fingerprint, configuration, training image sets, per-epoch view counts, updates, checkpoint selection and 26 condition summaries were checked. Each arm used the same initial weights, 40,410 clean views and 27,190 supervised mild views. On 128 validation images the selected C05 and C06 checkpoints scored 0.32461 and 0.35277 clean mAP50–95. Across 12 corruptions their means were 0.26614 and 0.31194. Selected epochs were 28 and 27, respectively. Dataset source IDs 22249040 and 23306682. Saved version URL unrecorded.

### Seed-42 pilot results

The executed notebook and ZIP are archived in `07_runs/PAIRED_PILOT/S42/`. Verified cell source, printed ZIP digest, CRC, all 92 manifest hashes, dataset fingerprint, pinned configuration, full training plan regenerated from local labels, per-epoch view budgets and steps, checkpoint selection and all 26 evaluation summaries. Each arm saw 40,410 clean views and 27,118 supervised mild views over 10,110 updates. Both started from identical seed-42 weights. C05 selected epoch 30 and C06 epoch 28. Dataset source IDs 22249040 and 23306682. Saved Kaggle version URL unrecorded.

| Seed | Clean C05 | Clean C06 | Clean gain (pp) | Corruption mean C05 | Corruption mean C06 | Corruption gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 32.46% | 35.28% | +2.82 | 26.61% | 31.19% | +4.58 |
| 42 | 31.73% | 35.22% | +3.49 | 28.01% | 30.86% | +2.85 |

Both seeds use the same 128 validation images. The two-seed mean paired differences are +3.15 percentage points clean and +3.71 across corruptions. No test inference.

The clean-repeat local FP32 check reproduced the complete seed-0 plan. On a four-image fixture, the extra eligible input was pixel-identical to the primary clean view after the shared flip. C05 and the new control completed the training step and checkpoint validation from identical local weights. The local torch 2.5.1 initialization differed from the archived Kaggle torch 2.11.0 initialization, and the archive-match check rejected it as intended. The Kaggle runner checks the original seed-0 weights before its first update.

### Clean-repeat pilot, seed 0

Verified the saved notebook source and printed ZIP hash, archive CRC and 49 member hashes, dataset fingerprint, exact seed-0 plan and initial state, per-epoch secondary views, optimizer steps, checkpoint selection, 13 condition summaries and both signed comparisons. Evidence is archived in `07_runs/CLEAN_REPEAT_S0/`. The control selected epoch 30, after 40,410 primary clean views and 27,190 repeated clean views. Clean validation mAP50–95 was 33.43%. The mean across 12 corruptions was 29.21%. C06 exceeded this control by 1.85 points clean and 1.99 points on corruptions. C05 scored 0.97 and 2.59 points lower, respectively. Kaggle dataset source IDs 22249040 and 23306682. Saved version URL unrecorded.

### Completed augmentation pilot

The seed-42 clean control selected epoch 30. The downloaded notebook and ZIP under `07_runs/CLEAN_REPEAT_S42/` matched the pinned notebook cells, printed archive hash, archive CRC, 49 member hashes, original dataset fingerprint, seed-42 initialization, ordered plan, epoch histories and the 13 condition metrics. There were 40,410 primary views, 27,118 repeated clean views and 10,110 updates. The saved Kaggle version URL is unrecorded.

| Training arm | Seed 0 clean / corrupted | Seed 42 clean / corrupted | Mean clean / corrupted |
|---|---:|---:|---:|
| Whole-image augmentation (C05) | 32.46 / 26.61 | 31.73 / 28.01 | 32.10 / 27.31 |
| Region-selective augmentation (C06) | 35.28 / 31.19 | 35.22 / 30.86 | 35.25 / 31.02 |
| Repeated clean view | 33.43 / 29.21 | 32.93 / 25.46 | 33.18 / 27.33 |

Entries are validation mAP50–95 in percent. Corrupted scores are the mean across 12 fixed conditions on the same 128 images. The two-seed mean C06 gains over clean repeat were 2.07 percentage points clean and 3.69 points corrupted. C05's corrupted difference from clean repeat changed sign across seeds. Both clean controls selected the final pilot epoch. The pilot supports carrying C06 forward as the supervised comparator for teacher experiments.

### Frozen-teacher engineering check

The local GTX 1660 Ti FP32 run used the hash-verified seed-0 BL00 checkpoint and the first 16-image training pass from the existing ENG00 fixture. The native clean assignment covered 14 of 14 fracture boxes with 140 foreground fracture anchors. Both views had the same 8,400 grid locations. Healthy-only and empty examples used an identity second view. Registered weights and buffers matched before and after inference, with gradients disabled. The T4 saved run under `07_runs/TEACHER_ALIGN_S0/` passed. Notebook source and printed archive hash matched, the archive CRC and all four manifest hashes passed, and the dataset, teacher checkpoint, frozen state and fixture matched the references. All row indices, classes, scores and anchor ranges were checked against local annotations. Strides 8, 16 and 32 contributed 110, 30 and zero selected fracture anchors, respectively. The fixture contains six fracture classes with one fracture per positive image. The saved version URL is unrecorded.

The local FP32 student check used the same teacher and four fixture images. Both fracture boxes contributed ten anchors each, with indices matching the saved alignment run. The class and box losses produced finite nonzero gradients and one optimizer update changed student weights. The teacher stayed frozen.

The Kaggle T4 student run is archived in `07_runs/STUDENT_TRANSFER_S0/`. Notebook cell text, printed ZIP hash, archive CRC, all four member hashes, teacher and dataset identities were verified. Both sets of ten anchors matched the archived teacher run and local fracture classes. The Healthy-only and empty images had zero selected fracture anchors. The class and box loss terms were 0.599900 and 1.884141. Both gradients were finite and nonzero, and the checked student weight changed after one SGD step. Saved version URL unrecorded.

The local FP32 joint check completed eight updates per arm. Each arm saw 32 clean, 20 mild and eight moderate views with 280 selected teacher anchors over both epochs. Identical initial weights and identical exposure produced distinct final students, and both checkpoints reproduced their original inference outputs after reload. The saved Kaggle run under `07_runs/JOINT_TRANSFER_S0/` passed. The executed cells and printed archive digest matched. Verified archive CRC, eight member hashes, dataset and frozen teacher identity, byte-identical ENG00 plan, all per-step loss equations, positive finite gradient norms and matched per-batch exposure. Both downloaded weight dictionaries were loaded on CPU and their parameter and buffer digests matched the per-arm results. The saved notebook version URL is unrecorded. This fixture measured training behavior without validation AP.

The step-15 local FP32 integration check exercised both arms on four training images at the warm-up boundary. Per-step exposures matched, students diverged once transfer was enabled, both checkpoints passed clean selection, and the uniform student completed the clean replay and all 12 corruptions on four validation images. Full results are recorded below.

### Step 15 validation results

Both ZIPs under `07_runs/TRANSFER_PILOT_S0/` passed CRC and all 50 member hashes each. Verified 10,110 step loss equations and per-step exposure counts per arm, 30 epoch summaries and clean selection, and all 26 condition summaries against native and per-class AP. The starting weights, teacher, dataset, augmentation plan and exposure digest matched. The first 1,685 step records and five clean validation scores were identical. Per arm there were 40,410 clean views, 27,190 mild views and 11,510 moderate views. The control notebook cell sources match the template and its 25 visible epoch lines match the archive. The ZIP contains all 30 epoch logs, evaluations and a PASS receipt. Its final printed digest is missing from the notebook export; the uniform notebook contains the matching printed digest. Saved Kaggle version URLs unrecorded.

| Validation mAP50–95 (%) | Control | Uniform | Uniform minus control (pp) |
|---|---:|---:|---:|
| Clean, ten classes | 35.35 | 31.03 | −4.32 |
| Mean over 12 corruptions, ten classes | 30.09 | 25.96 | −4.13 |
| Clean, nine fracture classes | 32.85 | 26.48 | −6.38 |
| Mean over 12 corruptions, nine fracture classes | 27.76 | 21.53 | −6.23 |

The clean selection rule chose epoch 30 for control and epoch 22 for uniform. Uniform trailed in all 12 corruptions, with the largest gap under strong blur (−8.07 points). All runs used the same 128 validation images. Full per-condition scores for both metrics are in the linked step-15 record.

### Step 16 component comparison

The two executed notebooks in `07_runs/TRANSFER_PILOT_S0/LEAF_ONLY/` and `BOX_ONLY/` matched the pinned source and the printed ZIP digests. Both archives passed CRC and all 50 member checksums. Verified all 10,110 step losses and branch coefficients per arm, epoch and step exposure against the original plan, identical first five epochs against the archived control, clean checkpoint selection and all 26 condition summaries. A reproducible local review is available in `04_src/review_transfer_components.py`. Saved version URLs unrecorded.

| Seed-0 arm | Best epoch | Clean mAP | Mean corrupted mAP | Nine-fracture clean macro AP | Nine-fracture corrupted macro AP |
|---|---:|---:|---:|---:|---:|
| Supervised | 30 | 35.35 | 30.09 | 32.85 | 27.76 |
| Class transfer only | 30 | 33.13 | 28.67 | 29.20 | 25.26 |
| Box transfer only | 30 | 32.93 | 29.49 | 30.52 | 27.50 |
| Both transfer terms | 22 | 31.03 | 25.96 | 26.48 | 21.53 |

Entries are percentages at IoU 0.50–0.95. Corrupted scores average the same 12 fixed validation conditions. The interaction (both − class − box + supervised) is −2.12 percentage points on the primary corrupted endpoint and +0.32 on clean. For the corresponding nine-fracture macro outcomes, it is −3.46 and −0.40 points. The older control notebook output ends at epoch 25; its ZIP contains the full metrics.

### Step 17 local engineering check

The FP32 audit ran locally with the pinned Ultralytics wheel and the verified BL00 teacher on the full 1,347-image training split. It reproduced the first seed-0 epoch's image order and perturbation draws. All 1,494 fracture instances had matched teacher locations (14,940 anchors). Of 11,400 candidate paired-variant anchors, 11,253 passed the declared denominator checks. Identical-view, disjoint-box and invalid-denominator arithmetic checks passed on explicit examples. These training-set counts are a local engineering reference for the saved Kaggle run. There were zero optimizer updates.

### Step 18 preparation

The [Kaggle pilot](../06_notebooks/ECRM_CMH_Pilot_S0.ipynb) trains fresh flat and compositional students for 30 epochs each using the same FP32 training settings. The local GTX 1660 Ti check passed decoder identities, finite gradients, one supervised FP32 update, checkpoint reload and four-image validation. A local AMP update on the same fixture produced a nonfinite loss before the first optimizer step. Both Kaggle arms therefore use FP32. See the [predeclared comparison](DECISIONS.md#step-18--supervised-head-comparison-at-seed-0). The saved Kaggle run is verified in the [Step 18 record](../08_analysis/CMH_PILOT_S0.json). The executed cells, printed digest, CRC and all 92 member checksums matched. Verified the dataset fingerprint, training plan, scratch initialization before head conversion, 60 epoch records, 26 condition summaries and best-checkpoint selection. Recomputed the clean matching diagnostics using archived predictions and local validation labels. Each model completed 10,110 steps. Saved Kaggle version URL unrecorded.

| Validation result, AP50–95 (%) | Flat C06 | CMH | CMH minus flat (points) |
|---|---:|---:|---:|
| Four related labels, clean | 29.41 | 19.83 | −9.58 |
| All ten labels, clean | 34.95 | 29.25 | −5.70 |
| All ten labels, mean over 12 corruptions | 31.16 | 23.05 | −8.11 |

The flat head selected epoch 30 and CMH selected epoch 23. At confidence 0.25 and IoU 0.50, the flat and CMH heads respectively missed 48 and 54 of 116 target-label boxes and made two and three within-family errors. This analysis cannot attribute the AP loss to subtype confusion alone.

### Step 19 saved Kaggle pilot

Both files in `07_runs/TRANSFER_PILOT_S0/WEIGHTED_BOX/` verified. The notebook source and printed ZIP digest, archive CRC and all 51 member hashes matched. Checked the dataset, teacher, initial weights, training plan, every update's exposure counts and loss equation, the 1,685-step supervised warm-up, checkpoint selection and all 13 condition summaries. Best checkpoint at epoch 29. Saved version URL unrecorded. See the [verified scores and training-loss calibration](../08_analysis/WEIGHTED_BOX_S0.json).

| Seed-0 flat student | Clean mAP50–95 (%) | Mean across 12 corruptions (%) |
|---|---:|---:|
| Supervised | 35.35 | 30.09 |
| Uniform teacher boxes | 32.93 | 29.49 |
| Selectively weighted teacher boxes | 36.92 | 31.67 |

Weighted transfer improved on supervised in nine of twelve conditions. All conditions used the same 128 validation images. The Step 19 advance rule passed. The [Step 20 notebook](../06_notebooks/ECRM_Constant_Box_S0.ipynb) applies a fixed multiplier derived from the Step 19 training log; the comparison and follow-up decision are in the [decision log](DECISIONS.md). Step 20 is verified below.

### Step 20 saved Kaggle control

The notebook exported as `ECRM_Weighted_Box_S0.ipynb` in the local CONSTANT_BOX folder matches the Step 20 constant-weight template cell for cell. The printed ZIP digest matched. Verified CRC and all 51 member hashes, the 10,110 updates, the common initial state, teacher, data plan, exposures, five-epoch warm-up, training-loss calibration, checkpoint selection and 13 evaluation summaries. Epoch 30 was selected. The saved-version URL is unrecorded. The [compact result](../08_analysis/CONSTANT_BOX_S0.json) includes scores for individual conditions and signed comparisons against all three references.

| Flat student, seed 0 | Clean mAP50–95 (%) | Mean across 12 corruptions (%) |
|---|---:|---:|
| Supervised | 35.35 | 30.09 |
| Uniform box transfer | 32.93 | 29.49 |
| Constant-weight box transfer | 31.63 | 26.37 |
| Selective box transfer | 36.92 | 31.67 |

Selective minus constant was +5.30 percentage points on the primary corruption mean and +5.30 on clean validation. Selective led in all 12 conditions, which share the same 128 validation images. A separate seed is needed to assess training variability. The [Step 21 Kaggle notebook](../06_notebooks/ECRM_Transfer_Replication_S42.ipynb) runs the three seed-42 students in one saved version. The verified results follow.

### Step 21 verified and Step 22 prepared

Verified the executed notebook and printed archive digest, CRC and 148 member hashes. Checked the data fingerprint, teacher identity, seed-42 plan, shared initial weights, 30,330 updates, loss equations and per-step exposures, five common warm-up epochs, 90 epoch records, best checkpoints and all 39 evaluation summaries. Recomputed the decision from the unrounded values. The downloaded files are under `07_runs/TRANSFER_REPLICATION_S42/`. Saved-version URL unrecorded. [Compact results and per-condition differences](../08_analysis/TRANSFER_REPLICATION_S42.json).

| Seed-42 flat student | Best epoch | Clean mAP50–95 (%) | Mean across 12 corruptions (%) |
|---|---:|---:|---:|
| Supervised | 27 | 36.20 | 31.05 |
| Constant box weight | 30 | 35.80 | 29.46 |
| Selective box weight | 24 | 35.48 | 31.14 |

The unrounded selective-minus-supervised differences were −0.72 points clean and +0.09 corrupted. The corresponding selective-minus-constant differences were −0.32 and +1.68. Selective led supervised in six of twelve conditions. Under moderate noise it gained 7.01 points, while under severe contrast degradation it lost 6.14. Two-seed mean differences versus supervised were +0.42 clean and +0.84 corrupted. This leaves the magnitude of the practical advantage uncertain.

[Step 22 notebook](../06_notebooks/ECRM_Full_Box.ipynb) starts a matched 300-epoch comparison on the first previously unused student seed, 123. The first saved version trains epochs 1–50 for both students. The 300-epoch results and test evaluation are pending.

### Step 22 · Seed 123, segment 1 of 6

Both students completed epochs 1–50 of 300 with 16,850 optimizer updates each. The executed cells and printed archive digest matched the template and download. Verified all 17 member hashes, dataset and teacher identities, reconstructed the 50-epoch draw plan from local training files, and checked the step logs, exposure counts and clean checkpoint selection. The pinned restore routine accepted the archive. Loaded each recovery file locally and verified the student tensor digest against the final state, the momentum buffers and the history through epoch 50. Elapsed Kaggle time was 3 h 58 min (rounded). Saved version URL unrecorded. [Verified segment summary](../08_analysis/FULL_BOX_S123_E050.json).

| Seed-123 student | Best epoch so far | Best clean mAP50–95 (%) | Clean mAP50–95 at epoch 50 (%) |
|---|---:|---:|---:|
| Supervised | 50 | 42.98 | 42.98 |
| Selective box weighting | 45 | 43.58 | 40.27 |

The interim numbers use the 128 clean validation images. The primary 12-corruption endpoint will be evaluated after epoch 300. Continue from the epoch-50 recovery of each student. The prepared local import copy is `07_runs/FULL_BOX/S123/E100/launch/ECRM_Full_Box_S123_E100.ipynb`. It uses the same pinned runner and locates the exact epoch-50 ZIP by filename and digest under the attached Kaggle inputs. Save the next output in `07_runs/FULL_BOX/S123/E100/`.

### Step 17 saved Kaggle audit

The executed notebook and archive in `07_runs/RELIABILITY_AUDIT_S0/` passed local verification. Notebook cells matched the template, the printed archive digest matched the download, and the CRC and six member hashes passed. The dataset fingerprint, frozen teacher identity, first epoch of the archived control plan, fracture classes and rows matched their local references. Recomputed all reported distributions by class, perturbation, severity and region from the saved weights. All weights were bounded and every valid variant weight was at most its family weight.

All 1,494 training fracture instances had matched locations. Of 11,400 candidate variant locations, 11,253 had valid conditional scores. No student was trained and no validation or test AP was measured. See the [verified audit record](../08_analysis/RELIABILITY_AUDIT_S0.json) for counts, averages and file digests. Saved Kaggle version URL unrecorded.

### BL00 selection and clean error analysis

The trainer selected epoch 210 at validation fitness 0.50647. The final standalone FP32 best-checkpoint evaluation produced 0.48961. The trainer uses AMP and rectangular validation batches, while the standalone evaluator requests FP32 and rect=False. Use the latter run for the clean reference in D02. No test predictions were used.

D01 used the archived post-NMS predictions, archived category mapping and hash-verified validation labels. All four confidence/IoU settings yielded zero within-family errors. Per-image matches are in `07_runs/D01/BL00-seed0/`. D02 local engineering replay checked all corruption implementations and exercised one mild contrast condition; use the full Kaggle run for the study summary.

### Step 22 · Seed 123, epoch 100

The segment took 3 h 57 min. Verified all 17 archive member hashes, the training-plan link and both cumulative histories against E050, and 33,700 updates per student. [Epoch-100 evidence](../08_analysis/FULL_BOX_S123_E100.json). The [two-T4 continuation notebook](../06_notebooks/ECRM_Full_Box_To_300.ipynb) runs one independent student per GPU, using the original pinned fit routine and the frozen teacher for each. It writes a separate resumable ZIP after each 50-epoch segment. The time check may finish the session at an intermediate endpoint. The final corruption comparison remains pending.

### Revised next saved version

Use the [epoch-200 launcher](../06_notebooks/ECRM_Full_Box_To_200.ipynb) for seed 123. It resumes from epoch 100, uses the pinned sequential paired runner, saves at epochs 150 and 200, and ends the session at 200. Two segments at the observed 3 h 56 min 52 s per segment give an estimated 7 h 53 min 44 s. The overall study budget remains 300 epochs.

### Seed 123 · Epoch 200 verified

Verified the E100 → E150 → E200 chain, both archive manifests and both cumulative histories. Each student completed 67,400 updates. The E100–E200 saved version took 7 h 34 min. [Segment evidence](../08_analysis/FULL_BOX_S123_E200.json). The final paired validation scores are pending.

### Seed 123 · Full-budget comparison complete

Verified E200 → E250 → E300 receipts, archives, shared exposure, epoch histories, updates, selected checkpoints and all 26 condition summaries. Both students trained for 101,100 updates. Earliest highest clean validation selected epoch 72 for supervised and 178 for selective. Clean mAP50–95 was 45.15% versus 45.51%, and the 12-condition mean was 40.19% versus 41.71%. Nine-fracture corrupted macro AP was 36.88% versus 38.96%. The +1.52-point primary difference and +0.36 clean difference met the practical target on this seed. Eleven conditions improved. Severe contrast contributed +11.55 points; the descriptive mean gain across the other eleven conditions was +0.61 points. [Verified results](../08_analysis/FULL_BOX_S123_E300.json). The next preplanned pair is seed 3407; full-study variability, profiling and held-out test evaluation remain pending.

### Seed 3407 · First 100 epochs verified

Verified the executed notebook, both archive digests and member checksums, cumulative training plans and checkpoint histories, shared exposures and update indices. Each student completed 33,700 updates. Best clean validation mAP50–95 was 43.33% for supervised at epoch 64 and 43.41% for selective at epoch 88. Epoch-100 values were 41.80% and 40.18%. Primary corrupted validation is due at epoch 300. [Segment summaries](../08_analysis/FULL_BOX_S3407_E100.json).

### Seed 3407 · Epoch 200 verified

Both students completed 67,400 updates. Verified E100 → E150 → E200 plan continuity, matching exposure hashes, archive checksums, and both epoch and step histories. The saved version took 7 h 31 min. Best clean validation mAP50–95 was 43.93% for supervised (epoch 136) and 43.41% for selective (epoch 88). Epoch-200 scores were 38.90% and 39.90%, respectively. The final paired robustness evaluation is due at epoch 300. The Kaggle saved-version URL is pending. [Segment evidence](../08_analysis/FULL_BOX_S3407_E200.json).

### Seed 3407 · Full-budget comparison complete

Both students reached 101,100 updates. Verified the archive manifests, plan and history continuity, matched exposures and final validation summaries. Supervised and selective clean-selected epochs were 136 and 88. Mean corrupted mAP50–95 increased from 37.77% to 38.50% (+0.72 points), with gains in seven of twelve conditions. Clean mAP50–95 changed from 43.93% to 43.41% (−0.51 points). Nine-fracture corrupted macro AP rose from 35.02% to 35.87%. The primary gain was below the +1.0-point target for this seed, with clean performance inside tolerance. Across seeds 123 and 3407 the interim mean gain is +1.12 points. Three seeds remain. Saved-version URL pending. [Verified results](../08_analysis/FULL_BOX_S3407_E300.json).

### Seed 2030 · First 100 epochs verified

Both students completed 33,700 optimizer updates. The archive checksums, cumulative plan, epoch histories, update sequences and matched exposure hashes passed verification. Best clean validation mAP50–95 was 41.74% for supervised at epoch 98 and 41.89% for selective at epoch 80. At epoch 100 the scores were 38.54% and 35.81%, respectively. The saved run took 7 h 45 min. Corruption evaluation is scheduled for epoch 300. Saved-version URL pending. [Verified segment record](../08_analysis/FULL_BOX_S2030_E100.json).

### Seed 2030 · Epoch 200 verified

Verified the E100 → E150 → E200 chain, archive checksums, epoch histories, step counts and matched exposure. Each student completed 67,400 updates. Best clean validation mAP50–95 was 42.13% for supervised (epoch 112) and 41.89% for selective (epoch 80). The primary robustness comparison is due at epoch 300. Saved-version URL pending. [Segment evidence](../08_analysis/FULL_BOX_S2030_E200.json).

### Seed 2030 · Full-budget comparison complete

Verified both segment archives, the cumulative training plan, paired exposures, 101,100 updates per student, checkpoint selection and all 26 validation summaries. Best epochs were 112 for supervised and 80 for selective. The primary corruption mean rose from 36.54% to 37.25% (+0.72 points), with nine of twelve conditions improving. Clean mAP50–95 changed from 42.13% to 41.89% (−0.24 points). Nine-fracture corrupted macro AP rose from 33.83% to 34.25%. The gain fell short of the +1.0-point target on this seed and clean performance stayed within tolerance. The interim primary gain across three seeds is +0.99 points. Saved-version URL pending. [Verified results](../08_analysis/FULL_BOX_S2030_E300.json).

### Seeds 0 and 42 · First 100 epochs verified

Both pairs completed 33,700 updates per student. Verification covered archive hashes, continuity of the epoch and update histories, shared exposure within each pair and the training plans. Best clean validation mAP50–95 was 42.49% supervised and 40.69% selective for seed 0, and 43.63% supervised and 46.11% selective for seed 42. The primary robustness evaluation for each seed is due at epoch 300. Saved-version URLs pending. [Seed 0 evidence](../08_analysis/FULL_BOX_S0_E100.json) and [seed 42 evidence](../08_analysis/FULL_BOX_S42_E100.json).

### Seeds 0 and 42 · Epoch 200 verified

Both pairs completed 67,400 updates per student. Verified the E100 → E150 → E200 training plans, member checksums, shared exposure and complete epoch and step histories. Seed 42’s exported notebook output ends during weighted-box epoch 187. Its E200 archive contains the PASS receipt and complete histories for both students. Best clean validation mAP50–95 was 42.49% supervised and 40.69% selective for seed 0, and 43.99% supervised and 46.11% selective for seed 42. Final corruption evaluation is due at epoch 300. Saved-version URLs pending. [Seed 0 evidence](../08_analysis/FULL_BOX_S0_E200.json) and [seed 42 evidence](../08_analysis/FULL_BOX_S42_E200.json).

### Step 22 · Five-seed validation complete

Both final runs passed the archive, training history, exposure and condition-summary checks. Each student completed 101,100 updates. The mean paired difference across 12 corruptions was +0.898 points (sample SD 1.144), positive for four of five seeds. Seed 0 reversed direction (−0.78), while seed 42 gave the largest gain (+2.30). Overall clean AP changed by −0.017 points, within tolerance. The nine-fracture corrupted macro AP difference was +1.19 points. Keep the full five-seed result for reporting. Next, document the checkpoint and evaluation protocol for both arms, profile student inference, and complete the locked publisher-test evaluation. Final saved-version URLs for seeds 0 and 42 remain pending. [Five-seed summary](../08_analysis/FULL_BOX_five_seed_summary.json).

### P09 · Student profiling ready for Kaggle

Prepared one input package with the ten P08-locked students and sixteen validation images in filename order. The T4 notebook measures FP32 and FP16 batch-one latency, model size, parameter count, estimated compute and peak GPU memory, and checks FP32 TorchScript parity. The primary latency comparison uses the arithmetic mean across seeds of the selective-to-supervised FP32 forward mean latency ratio minus one, expressed as a percentage, against the 5% overhead margin. T4 execution and verification pending. [Profiling notebook](../06_notebooks/ECRM_P09_Profile.ipynb).

### P09 · T4 profiling verified

Verified the 10 selected checkpoints against the lock, the 16 fixture fingerprints and all 36,000 timing samples across 60 model/precision/repeat combinations and two scopes. Mean paired FP32 forward overhead was −0.114%, inside the 5% margin. All students had 2,591,790 parameters and an estimated 6.509 GFLOPs. All ten FP32 exports passed parity on the fixture. Saved-version URL pending. [Timing summary](../08_analysis/P09.json).

### P10 · Locked publisher test complete

Verified the executed notebook, archive hash, member checksums, 128 image/label file hashes, class support, checkpoint identities and all 130 condition summaries. Corrupted mAP50–95 increased from 34.58% to 36.69% (+2.11 points, paired SD 3.53). Clean increased from 39.74% to 40.36% (+0.62). Four of five seeds improved on the primary endpoint. Seven fracture classes had ground truth. Keep the missing Linear and Segmental AP values undefined. Validation and test outcomes must both appear in the paper. Exact saved-version URL pending. [Verified P10 results](../08_analysis/P10.json).

P11 comparison work has started. The [comparison table](../08_analysis/P11_comparison.md) includes matched results, published benchmarks and held-out degradation-family means. Next, review class support and representative failures before drafting the Results and Discussion.

The post-P10 constant-weight validation follow-up is predeclared for five matched seeds. First saved run: seed 123 through epoch 100. [Kaggle notebook](../06_notebooks/ECRM_Full_Constant.ipynb). Training results pending.

Seed 123 constant-weight validation follow-up reached 100/300 epochs and 33,700 updates in 3 h 45 min. Both segment checksums, paired plan and exposure, history and applied weights were verified. Next saved version targets epoch 300 with recovery every 50 epochs. Saved-version URL pending. [Record](../08_analysis/FULL_CONSTANT_S123_E100.json) · [Continuation](../06_notebooks/ECRM_Full_Constant_S123_To_300.ipynb).

Constant-weight seed 123 passed E050 and E100 verification with matching reference plans, initialization, exposure and the fixed loss schedule. Both segments are archived in the [E100 record](../08_analysis/FULL_CONSTANT_S123_E100.json). The next parallel round resumes seed 123 through E200 and starts seeds 3407, 2030, 0 and 42 through E100. Saved-version URL pending.

Verified the constant-weight follow-up through epoch 200 for seed 123 and epoch 100 for seeds 3407, 2030, 0 and 42. The five continuation notebooks target epoch 300 independently, with 50-epoch recovery archives and final validation comparisons. Final results and saved-version URLs pending.

### Full-budget validation follow-up complete

All five constant-weight students reached epoch 300. Selective minus constant averaged −0.29 points on corrupted validation and −0.82 on clean. Report both the positive selective-versus-supervised held-out result and the absence of an average advantage over fixed weighting on validation. P11 manuscript synthesis is next. Final Kaggle version URLs pending. [Paired results](../08_analysis/FULL_CONSTANT_five_seed_summary.json).

P11 Results and Discussion drafted with a paired-seed figure. [Working draft](../08_analysis/P11_results_discussion.md). External dataset evaluation remains a separate possible extension.
