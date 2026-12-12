# Results and Discussion · working draft

## Results

Across five matched YOLO11n student pairs, selective teacher-box transfer increased mean validation mAP50–95 across the 12 corruption conditions from 38.09% to 38.99%. The paired gain of 0.90 percentage points fell below the prespecified 1.0-point practical target. Mean clean validation performance was 43.54% for supervised training and 43.52% for selective transfer. Each pair used the same student initialization, image schedule and optimizer budget. Checkpoint selection used clean validation performance. [Five-seed validation record](FULL_BOX_five_seed_summary.json)

On the 64-image publisher test split, mean corrupted mAP50–95 increased from 34.58% to 36.69% (+2.11 points). Mean clean mAP50–95 increased from 39.74% to 40.36% (+0.62 points). These results met the prespecified practical gain and clean-performance criteria. Four of five paired test differences were positive. They ranged from −2.53 to +5.74 points, with a sample standard deviation of 3.53 points. The largest mean gain across the four degradation families occurred under contrast degradation (+3.49 points), followed by blur (+2.19), resampling (+2.06), and noise (+0.70). Each family mean weights its three severities equally. [Held-out evaluation](P10.json)

Student-only inference retained 2,591,790 parameters in both arms. At batch size one on a Tesla T4, mean FP32 forward latency was 10.090 ms for the supervised students and 10.079 ms for the selective students. The mean paired overhead of −0.11% was within the prespecified 5% margin. These measurements concern inference. Selective training requires additional frozen-teacher computation. [Profiling results](P09.json)

After the locked publisher test, we conducted a validation-only follow-up to assess the contribution of instance-dependent weighting. Across the same five seeds and 300-epoch budget, the calibrated constant-weight students attained 39.28% mean corrupted validation mAP50–95. Selective minus constant averaged −0.29 points (paired sample SD 1.57) on corrupted validation and −0.82 points on clean validation. Selective weighting led at three seeds, including two differences smaller than 0.10 points. [Constant-weight follow-up](FULL_CONSTANT_five_seed_summary.json)

![Paired differences for five seeds on the publisher test and follow-up validation](P11_paired_effects.png)

**Figure 1.** Each circle shows one within-seed difference in mean mAP50–95 across the 12 corruptions. Diamonds show five-seed means. Positive values favor selective transfer. Each panel identifies its own split and comparator.

## Discussion

The held-out comparison supports a practical benefit from adding selectively weighted localization supervision to this training recipe. The constant-weight follow-up limits attribution of that benefit. Both transfer methods improved mean corrupted validation performance over the matched supervised students, and the simpler constant weighting had the highest validation mean. The full-budget findings therefore support teacher-box transfer more strongly than they support the specific two-factor reliability rule. Constant weighting was evaluated on validation only. Its relative performance on the publisher test remains unknown.

The strongest test improvement occurred under contrast degradation. This observation motivates examining individual boxes for localization failures under low contrast. Mean AP alone cannot identify whether the gain arose from better box placement, fewer missed detections, or changes in confidence ranking. Published clean-image comparisons address a separate performance criterion. LiteFracNet reports 93.53% clean mAP50 on HBFMID, while the selective students averaged 73.66% on the clean publisher test. A direct robustness ranking would require consistent split identities, corruption generation and evaluation settings. [Comparison table and source papers](P11_comparison.md)

The five seeds quantify training variability on one fixed dataset. The degraded views reuse the same 64 test images. Patient-level independence and transfer to other acquisition settings remain unestablished. The test split contained zero Linear and Segmental annotations and one Greenstick annotation. Reported class gains should be interpreted alongside these counts. The synthetic corruptions describe controlled image degradation. Validation on independent clinical images would be needed to assess robustness under real acquisition changes.
