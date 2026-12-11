# ECRM-FracNet

ECRM-FracNet investigates whether separate reliability weights for fracture localization, family and variant recognition improve detection on the original HBFMID split. D03 spatial evaluation is complete. The matched augmentation pilots are complete for seeds 0 and 42. All six augmentation pilots are verified. The frozen-teacher and first student-update checks passed. Joint label and teacher training passed on Kaggle. The step-15 uniform-transfer student trailed the matched supervised control at seed 0. Step 16 found that neither isolated loss beat the control on mean corrupted AP. Step 17 verified the proposed teacher weights on all 1,494 training fracture instances. Step 18 found that the factorization-only head lost 9.58 points on its four-label primary endpoint. Step 19 passed its seed-0 screen for reliability-weighted boxes. Step 20 found a 5.30-point advantage on mean corrupted validation AP for selective over constant box weighting at seed 0. Step 21 met the seed-42 screen, with a +0.09-point advantage over supervised training on the corruption mean. Step 22 has completed the seed-123 full-budget pair. The selective student gained 1.52 points on mean corrupted validation AP. The full ECRM-FracNet comparison is pending. Start with the [progress tracker](00_management/TRACKER.md) and [decision log](00_management/DECISIONS.md).

## Step 1 · Verify the Kaggle input

1. Import [the P01 notebook](06_notebooks/ECRM_P01_Preflight.ipynb) into a new Kaggle notebook. Attach `nithoukhan2/hbfmid` as input and leave the settings cell as supplied. The notebook identifies the mounted training and validation files by comparing their fingerprint with the local reference. An unknown Kaggle version stays unrecorded.
2. Enable internet for the public Git clone. CPU is sufficient. Choose **Save Version** and **Save & Run All**. The notebook checks out its pinned code commit and audits the specified mount. Each execution writes a fresh directory under `/kaggle/working/ECRM_FRACNET/P01/`.
3. Open the finished saved version. Download its `P01_results.zip` and the executed notebook with outputs. Save both in `07_runs/P01/kaggle-v<N>/` locally, using the **notebook** version for N. Preserve the saved version URL and its dataset input version.
4. Before marking P01 complete, check the zip CRC, verify every entry against `checksums.json`, match the script and source commit to the pinned revision, and match `identity.json` to the [local reference](02_dataset/p01_reference.json). Read `receipt.json` for PASS and `reference_match: true`; check counts and warnings in the notebook output. Record the version URL, hashes and outcome in the tracker and commit the update. Preserve the logs and record the failure if a check fails. P02 follows the verified saved run.

## Step 2 · Check the baseline GPU environment

P01 has passed on Kaggle. Import the [P02 notebook](06_notebooks/ECRM_P02_Baseline_Check.ipynb), attach the same HBFMID input, select a T4 GPU, turn Internet on and choose **Save Version → Save & Run All**. Leave the cells as supplied. Download the executed notebook and `P02_results.zip` to `07_runs/P02/`. The archive records the resolved BL00 configuration, actual GPU and library versions, source hashes and a ten-class synthetic forward check. Compare the printed archive hash with the download and review the receipt before beginning BL00.

## Step 3 · Train BL00 on Kaggle

P02 passed and the downloaded evidence matched the committed protocol. Import the [BL00 notebook](06_notebooks/ECRM_BL00_Train.ipynb), attach `nithoukhan2/hbfmid`, select T4, enable Internet and choose **Save Version → Save & Run All**. The notebook uses seed 0 and the frozen 300-epoch scratch configuration. Training uses GPU 0. Progress appears once per epoch. After `BL00 PASS`, save `BL00_results.zip` and the executed notebook under `07_runs/BL00/`. The archive includes the native checkpoints, recovery files, metrics, validation predictions, runtime, logs and member hashes. If interrupted, preserve the available output for review before restarting. Exact resumption has not been validated.

## Step 4 · Evaluate the frozen baseline on degraded validation images

D01 found zero within-family errors among the 102 paired boxes matched at confidence 0.25 and IoU 0.50. Import [the D02 notebook](06_notebooks/ECRM_D02_Robustness.ipynb). Attach both `nithoukhan2/hbfmid` and the saved BL00 notebook output containing `BL00_results.zip`. Select T4, enable Internet and use **Save Version → Save & Run All**. D02 verifies the checkpoint, reproduces clean AP and evaluates the same 128 images under 12 fixed whole-image corruptions. Save the executed notebook and `D02_results.zip` in `07_runs/D02/`. Review localization and family/variant errors together before deciding whether to proceed to spatial tests.

## Step 5 · Compare fracture-region and context sensitivity

Import [the D03 notebook](06_notebooks/ECRM_D03_Spatial.ipynb). Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`. The runner checks the supplied package for the original checkpoint, either expanded or in a ZIP, and also supports the saved BL00 notebook output. It verifies the checkpoint SHA-256 before installing dependencies. Select T4, enable Internet and choose **Save Version → Save & Run All**. The notebook compares matched spatial masks across four operators, using one clean reference and twenty degraded conditions. After D03 PASS, save `D03_results.zip` and the executed notebook under `07_runs/D03/`.

## Step 6 · Check matched paired-view training

Import the [ENG00 augmentation precheck](06_notebooks/ECRM_ENG00_Augmentation.ipynb). Attach `nithoukhan2/hbfmid`, select T4, enable Internet and choose **Save Version → Save & Run All**. Both flat-detector arms start from the same scratch weights and run two FP32 epochs on a 16-image engineering fixture. The report records view counts, gradients, optimizer steps and reload checks. Save the executed notebook and `ENG00_augmentation_results.zip` under `07_runs/ENG00/`. Mixed-precision qualification and the full training comparison follow review of this fixture.

## Step 7 · Choose the precision for the augmentation pilot

The Kaggle FP32 precheck passed. Import the [paired AMP diagnostic](06_notebooks/ECRM_ENG00_AMP.ipynb), attach `nithoukhan2/hbfmid`, select T4, enable Internet and choose **Save Version → Save & Run All**. The notebook verifies the original 16-image fixture and initial state. It records either `AMP_PILOT_ELIGIBLE` or `USE_MATCHED_FP32`. Save `ENG00_AMP_results.zip` and the executed notebook in `07_runs/ENG00/AMP/` for review before the matched pilot.

## Step 8 · Run the matched augmentation pilot

1. Import the [C05/C06 pilot notebook](06_notebooks/ECRM_Paired_Pilot.ipynb) into a fresh Kaggle notebook. Attach `nithoukhan2/hbfmid`, select a T4 GPU and enable Internet. Leave the cells as supplied.
2. Choose **Save Version → Save & Run All**. The notebook trains C05 and C06 for 30 epochs each from the same scratch initialization, selects on clean validation and evaluates each selected checkpoint under the 12 D02 corruptions.
3. After **PAIRED_PILOT PASS**, save the executed notebook and `PAIRED_PILOT_results.zip` under `07_runs/PAIRED_PILOT/`. Record the saved version URL. If a run fails, retain the available output and failure receipt in its own attempt folder.

## Step 9 · Repeat the augmentation pilot at seed 42

Import the [seed-42 notebook](06_notebooks/ECRM_Paired_Pilot_S42.ipynb) into a fresh Kaggle notebook. Attach `nithoukhan2/hbfmid`, enable Internet, select a T4 and choose **Save Version → Save & Run All**. Leave the cells as supplied. After `PAIRED_PILOT_S42 PASS`, download the executed notebook and `PAIRED_PILOT_S42_results.zip` into `07_runs/PAIRED_PILOT/S42/` and retain the saved version URL.

## Step 10 · Run the matched clean-repeat control

Import the [seed-0 clean-repeat notebook](06_notebooks/ECRM_Clean_Repeat_S0.ipynb) into Kaggle. Attach `nithoukhan2/hbfmid`, enable Internet, select a T4 and choose **Save Version → Save & Run All**. Leave the cells as supplied. The notebook trains one model from scratch. It verifies the archived seed-0 training plan and starting weights, then compares the result with the two existing augmentation arms. Save the executed notebook and `CLEAN_REPEAT_S0_results.zip` under `07_runs/CLEAN_REPEAT_S0/` and retain the saved version URL.

## Step 11 · Complete the clean control at seed 42

Import the [seed-42 clean-repeat notebook](06_notebooks/ECRM_Clean_Repeat_S42.ipynb). Attach `nithoukhan2/hbfmid`, select a T4, enable Internet and choose **Save Version → Save & Run All**. The notebook trains one detector and compares it with the archived C05 and C06 detectors at seed 42. After `CLEAN_REPEAT_S42 PASS`, save the executed notebook and `CLEAN_REPEAT_S42_results.zip` under `07_runs/CLEAN_REPEAT_S42/` and retain the version URL.

## Step 12 · Check the frozen BL00 teacher

Import the [teacher alignment notebook](06_notebooks/ECRM_Teacher_Align_S0.ipynb). Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, select a T4, enable Internet and choose **Save Version → Save & Run All**. This FP32 check runs inference on 16 training images and checks which teacher grid locations correspond to the same annotated fracture on the two views. After `TEACHER_ALIGN_S0 PASS`, save the executed notebook and `TEACHER_ALIGN_S0_results.zip` under `07_runs/TEACHER_ALIGN_S0/` and keep the saved version URL.

## Step 13 · Check one student update

Import the [student transfer notebook](06_notebooks/ECRM_Student_Transfer_S0.ipynb) into Kaggle. Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`. Select a T4, enable Internet and choose **Save Version → Save & Run All**. The student takes one FP32 update on four training images. After `STUDENT_TRANSFER_S0 PASS`, save the executed notebook and `STUDENT_TRANSFER_S0_results.zip` under `07_runs/STUDENT_TRANSFER_S0/` and keep the saved version URL.

## Step 14 · Combine fracture labels and teacher targets

Import the [joint transfer notebook](06_notebooks/ECRM_Joint_Transfer_S0.ipynb). Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`. Select T4, enable Internet and choose **Save Version → Save & Run All**. Both students train for two epochs on the same 16 training images. One uses the labels alone and the other adds the frozen teacher's class and box targets. After `JOINT_TRANSFER_S0 PASS`, save the executed notebook and `JOINT_TRANSFER_S0_results.zip` under `07_runs/JOINT_TRANSFER_S0/` and retain the saved version URL.

## Step 15 · Compare supervised and teacher-trained students

Run the [supervised control notebook](06_notebooks/ECRM_Transfer_Pilot_S0_Control.ipynb) and the [uniform-transfer notebook](06_notebooks/ECRM_Transfer_Pilot_S0_Uniform.ipynb) as two separate Kaggle saved versions. Both use `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, one T4, Internet enabled and **Save Version → Save & Run All**. Each runs 30 FP32 epochs, selects one checkpoint on clean validation and evaluates 12 fixed corruptions. Keep the cells as supplied. Save the executed notebook, result ZIP and version URL for each arm in `07_runs/TRANSFER_PILOT_S0/CONTROL/` or `07_runs/TRANSFER_PILOT_S0/UNIFORM/`. Both runs start from scratch. The uniform notebook does not require the control output as input.

## Step 16 · Separate class and box transfer

Use the [class-only notebook](06_notebooks/ECRM_Transfer_Pilot_S0_Leaf_Only.ipynb) and [box-only notebook](06_notebooks/ECRM_Transfer_Pilot_S0_Box_Only.ipynb) as separate Kaggle saved versions. For each, attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, select T4, enable Internet and choose **Save Version → Save & Run All**. Leave the cells as supplied. The 30-epoch students use the original step-15 training plan and are checked against its exposure digest. Save each executed notebook, result ZIP and saved version URL in `07_runs/TRANSFER_PILOT_S0/LEAF_ONLY/` or `07_runs/TRANSFER_PILOT_S0/BOX_ONLY/`.

## Step 17 · Audit the proposed teacher reliability weights

Import the [reliability audit notebook](06_notebooks/ECRM_Reliability_Audit_S0.ipynb). Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, select a T4, enable Internet and choose **Save Version → Save & Run All**. The notebook runs a frozen teacher on clean and altered training views, saves the proposed box, family and conditional variant weights, and performs zero optimizer updates. After `RELIABILITY_AUDIT_S0 PASS`, save the executed notebook, `RELIABILITY_AUDIT_S0_results.zip` and the saved version URL in `07_runs/RELIABILITY_AUDIT_S0/`.

## Where records live

| Material | Local location | GitHub |
|---|---|---|
| Overall progress and run index | `00_management/TRACKER.md` | Same file |
| Method or protocol decisions | `00_management/DECISIONS.md` | Same file |
| Versioned implementation, notebook source, compact dataset fingerprint | `04_src/`, `06_notebooks/`, `02_dataset/` | Reviewed files explicitly included |
| Original HBFMID input, article, literature inventory and working design | Existing paths at project root | Local archive |
| Executed notebooks, manifests, predictions, logs, models and result archives | `07_runs/<stage>/<run-id>/` | Selected summaries and hashes in the tracker |

The repository uses an opt-in ignore file. Add a specific rule when a new source, config or summary is intended for publication. Review the staged filenames and diff before pushing. The GitHub copy backs up tracked files only. Retain an additional private copy of irreplaceable run archives before discarding their Kaggle outputs.

## Step 18 · Compare the supervised detection heads

Import [the CMH pilot notebook](06_notebooks/ECRM_CMH_Pilot_S0.ipynb), attach `nithoukhan2/hbfmid`, enable Internet, select a T4 GPU and choose **Save Version → Save & Run All**. Both students train from scratch for 30 epochs in FP32 using the same region-selective augmentation. The report compares clean AP on the four paired classes, overall clean AP and mean corrupted AP. Save the executed notebook, the saved version URL and `CMH_PILOT_S0_results.zip` under `07_runs/CMH_PILOT_S0/`.

## Step 19 · Test weighted teacher boxes on the flat student

Import [the weighted-box notebook](06_notebooks/ECRM_Weighted_Box_S0.ipynb), attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, enable Internet and select T4. Use **Save Version → Save & Run All**. Save the executed notebook, `TRANSFER_PILOT_S0_WEIGHTED_BOX_results.zip` and the saved version URL under `07_runs/TRANSFER_PILOT_S0/WEIGHTED_BOX/`. The report compares the same flat student with and without box reliability weighting and with the supervised reference.

## Step 20 · Compare selective weighting with a constant box weight

Import [the constant-box notebook](06_notebooks/ECRM_Constant_Box_S0.ipynb). Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, enable Internet, select a T4 and use **Save Version → Save & Run All**. The notebook trains one seed-0 flat student for 30 epochs with a fixed location-independent multiplier calibrated from Step 19 training losses. Save the executed notebook, `TRANSFER_PILOT_S0_CONSTANT_BOX_results.zip` and saved-version URL in `07_runs/TRANSFER_PILOT_S0/CONSTANT_BOX/`.

## Step 21 · Replicate the box-weighting result at student seed 42

Import [the seed-42 replication notebook](06_notebooks/ECRM_Transfer_Replication_S42.ipynb). Attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, select a T4 GPU, enable Internet and choose **Save Version → Save & Run All**. Leave the cells as supplied. The notebook trains three fresh students sequentially for 30 epochs each and saves the signed comparisons in `comparisons.json`. Save the executed notebook, `TRANSFER_REPLICATION_S42_results.zip` and saved-version URL under `07_runs/TRANSFER_REPLICATION_S42/`.

## Step 22 · Train the matched 300-epoch students

Import [the full-budget notebook](06_notebooks/ECRM_Full_Box.ipynb), attach `nithoukhan2/hbfmid` and `nithoukhan1/bl00-result-package`, select T4, enable Internet and choose **Save Version → Save & Run All**. Leave the settings as supplied for the first segment. It trains epochs 1–50 of the seed-123 supervised and selective students. Save the executed notebook, `FULL_BOX_S123_E050_results.zip` and saved-version URL in `07_runs/FULL_BOX/S123/E050/`. For each continuation attach the preceding saved output, enter its ZIP path in `PREVIOUS_ZIP`, and keep the same notebook and student seed. Use a new local folder for each segment endpoint. Epoch 300 produces the matched validation comparison.

Seed 123 has completed its first segment. For epochs 51–100 attach the previous Kaggle output containing `FULL_BOX_S123_E050_results.zip` as a third input alongside HBFMID and BL00. The local launch copy in `07_runs/FULL_BOX/S123/E100/launch/` finds the verified ZIP automatically. With the repository template, set `PREVIOUS_ZIP` to the mounted input ZIP path. Keep seed 123. [Epoch-50 evidence](08_analysis/FULL_BOX_S123_E050.json).

For the next saved version, import [the epoch-200 launcher](06_notebooks/ECRM_Full_Box_To_200.ipynb), attach the E100 output alongside HBFMID and BL00, select T4 and use Save Version → Save & Run All. It trains both students sequentially, saves ZIPs at 150 and 200, and stops at 200.

## Every later experiment

1. Record the question, comparator, split, metrics and selection rule. Commit the reviewed source, config and notebook locally, then push. Pin the preparing commit in the Kaggle runner.
2. Start a new saved Kaggle version. Record the exact dataset version, environment, code and config hashes, seed, effective arguments and hardware. Write results under a unique run ID. Save training checkpoints separately when the report archive omits weights.
3. Download and verify the output and executed notebook. Preserve each attempt. Enter the actual result, source commit, Kaggle version, artifact hashes and local archive path in the tracker. Log any protocol change with its reason before the next run. Commit and push the compact record.
4. Derive manuscript tables from identified run artifacts. Separate execution success from evidence for a research hypothesis.

Dataset source: [HBFMID v1 on Mendeley Data](https://data.mendeley.com/datasets/xwfs6xbk47/1).

For the final seed-123 run, import [the sequential E200–E300 notebook](06_notebooks/ECRM_Full_Box_E200_to_E300.ipynb). Attach the ecrm-claude E200 output alongside HBFMID and BL00 and save both segment archives.

For the next planned seed, import [the seed-3407 notebook](06_notebooks/ECRM_Full_Box_S3407_To_100.ipynb), attach HBFMID and BL00, select T4 and enable Internet. The first saved version targets epoch 100 for both fresh students, with a recovery ZIP at epoch 50.

Continue seed 3407 with [the epochs 101–200 notebook](06_notebooks/ECRM_Full_Box_S3407_To_200.ipynb). Attach the verified seed-3407 E100 output, HBFMID and BL00. Save both segment archives and the executed notebook under `07_runs/FULL_BOX/S3407/E200/`.

For seed 3407 epochs 201–300, import [the final continuation notebook](06_notebooks/ECRM_Full_Box_S3407_To_300.ipynb). Attach the saved output containing `FULL_BOX_S3407_E200_results.zip`, HBFMID and BL00. Select T4, enable Internet and use **Save Version → Save & Run All**. Save the E250 and E300 archives, executed notebook and version URL under `07_runs/FULL_BOX/S3407/E300/`. If the session stops after E250, attach that saved output and rerun the same notebook.

Start the third matched pair with [the seed-2030 epochs 1–100 notebook](06_notebooks/ECRM_Full_Box_S2030_To_100.ipynb). Attach HBFMID and BL00, select T4, enable Internet and choose **Save Version → Save & Run All**. Leave the default settings for the fresh start. Save the executed notebook, E050 and E100 archives and version URL under `07_runs/FULL_BOX/S2030/E100/`.

Continue seed 2030 with [the epochs 101–200 notebook](06_notebooks/ECRM_Full_Box_S2030_To_200.ipynb). Attach the saved output containing `FULL_BOX_S2030_E100_results.zip`, HBFMID and BL00. Select T4, enable Internet and choose **Save Version → Save & Run All**. Save the E150 and E200 archives, executed notebook and version URL under `07_runs/FULL_BOX/S2030/E200/`. If only E150 completes, attach that saved output and rerun the same notebook.

For seed 2030 epochs 201–300, import [the final continuation notebook](06_notebooks/ECRM_Full_Box_S2030_To_300.ipynb). Attach the E200 output at `/kaggle/input/notebooks/kashifhebut/ecrm-claude` alongside HBFMID and BL00. Use T4 with Internet and Save & Run All. Save the executed notebook, E250 and E300 ZIPs and version URL in `07_runs/FULL_BOX/S2030/E300/`.

Start the fourth full-budget pair with [the seed-0 epochs 1–100 notebook](06_notebooks/ECRM_Full_Box_S0_To_100.ipynb). Attach HBFMID and BL00, leave PREVIOUS_ZIP as None, select T4, enable Internet and choose Save Version → Save & Run All. Save the executed notebook, E050 and E100 ZIPs and version URL under `07_runs/FULL_BOX/S0/E100/`.

Run [seed 42, epochs 1–100](06_notebooks/ECRM_Full_Box_S42_To_100.ipynb) in a separate Kaggle notebook alongside seed 0. Use the same HBFMID and BL00 inputs and fresh-start settings. Archive the executed notebook, E050 and E100 ZIPs and saved-version URL in `07_runs/FULL_BOX/S42/E100/`.

Continue [seed 0](06_notebooks/ECRM_Full_Box_S0_To_200.ipynb) and [seed 42](06_notebooks/ECRM_Full_Box_S42_To_200.ipynb) in separate notebooks for epochs 101–200. Attach HBFMID, BL00 and the matching saved E100 notebook output to each. Save the E150 and E200 ZIPs, executed notebook and saved-version URL in each seed’s E200 folder.

For the final parallel round import the [seed-0](06_notebooks/ECRM_Full_Box_S0_To_300.ipynb) and [seed-42](06_notebooks/ECRM_Full_Box_S42_To_300.ipynb) continuation notebooks into separate Kaggle sessions. Attach each matching E200 output alongside HBFMID and BL00. Save the E250 and E300 ZIPs, executed notebook and version URL in each seed’s E300 folder.

All five full-budget pairs have completed validation. The [five-seed record](08_analysis/FULL_BOX_five_seed_summary.json) contains the paired outcomes, dispersion, selected epochs and condition-level mean differences. See the [tracker](00_management/TRACKER.md) for the next evaluation phase.

For student-only profiling, upload the local `07_runs/P09/P09_inputs.zip` as a private Kaggle dataset. Attach it to [the P09 notebook](06_notebooks/ECRM_P09_Profile.ipynb), select T4, enable Internet, and Save Version → Save & Run All. The package contains all ten locked student checkpoints and sixteen validation images. Download `P09_results.zip`, the executed notebook and the version URL into `07_runs/P09/`.

For the [locked P10 publisher test run](06_notebooks/ECRM_P10_Test.ipynb), attach the P09 input package and the original HBFMID dataset. Select T4, enable Internet and Save & Run All. Save the executed notebook, P10_results.zip and saved-version URL under `07_runs/P10/`.
