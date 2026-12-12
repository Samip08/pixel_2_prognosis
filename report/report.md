# Nested-Sigmoid 3D Residual U-Net for Glioma Sub-region Segmentation

*A compact model trained from scratch in 4 T4-hours, with clean-up tuned for nested-region scoring*

## 1. Summary

We trained a 3D residual U-Net (11.2 M parameters) from scratch on the 457 provided cases to separate glioma into necrotic core, edema and enhancing tumour from T1, T1c, T2 and FLAIR. Training took 4.00 of the 9 permitted T4 hours. On 46 held-out cases the final pipeline reaches Dice 0.915 / 0.943 / 0.919 and HD95 5.7 / 3.5 / 2.5 mm for whole tumour (WT) / tumour core (TC) / enhancing tumour (ET). The weak spots are a few cases where edema is under-segmented and a few large tumours where the split between enhancing and necrotic tissue is wrong (Section 7).

## 2. Thought process

The score uses three nested regions, gives ET the most points (25 of 85), and adds points for lesion sensitivity and false-positive volume. Four decisions followed.

1. Predict WT, TC and ET directly as three nested sigmoid maps, so the output matches how it is scored.
2. Spend the effort on ET: double loss weight, patches centred on lesions, deep supervision.
3. Keep the network modest and invest in training and clean-up instead of architecture search, because the compute budget is fixed.
4. Tune post-processing on what the score measures: Dice, HD95 and stray false-positive blobs.

We developed this over three runs on the same split. The submitted run 3 added weight averaging, stronger intensity augmentation, lesion-balanced sampling, 26-connectivity clean-up and eight-view flip averaging to run 2.

## 3. Preprocessing

Each case has four co-registered, skull-stripped volumes of 240 × 240 × 155 voxels at 1 mm. Intensity ranges differ a lot between scans, so each modality is normalised on its own: crop to the brain bounding box (4-voxel margin), clip to the 0.5 to 99.5 percentile of brain voxels, z-score using brain voxels only, set everything outside the brain to zero. Volumes are cached as float16. No resampling is needed. Masks become three nested binary maps: WT (labels 1, 2, 3), TC (1, 3), ET (3). We held out 46 random cases (10 %, seed 42) for validation and trained on 411. Test inputs were used only for the final predictions.

## 4. Architecture

A 3D U-Net with five levels (24, 48, 96, 192, 320 channels, Figure 1). Each level has two 3 × 3 × 3 convolutions with instance normalisation and leaky ReLU, plus a residual connection. Instance norm was chosen because a batch is only two patches, too few for batch statistics. Downsampling is max pooling, upsampling a transposed convolution, with concatenated skips. The three outputs are independent sigmoids rather than a four-way softmax, so ET does not compete with core or edema for the same voxel. Two auxiliary 1 × 1 × 1 heads at half and quarter resolution give the small ET region a shorter gradient path during training and are dropped at inference. All weights are randomly initialised.

**Figure 1.** Network layout. Every block is two 3×3×3 convolutions with instance normalisation and leaky ReLU plus a residual connection. The dashed auxiliary heads are used only during training.

## 5. Training

- **Patches:** 128³, batch of 2. Two thirds are centred on a lesion voxel (half chosen uniformly over lesions, half by size; ET chosen half of the time when present); one third is random.
- **Augmentation:** flips (p = 0.5 per axis); rotation up to about 20° and scaling 0.85 to 1.25 (p = 0.3); gamma, contrast, brightness, Gaussian noise, light blur and simulated low resolution, to avoid relying on scanner-specific contrast.
- **Loss:** BCE plus soft Dice per region, weights 1, 1, 2 for WT, TC, ET, with Dice computed over the batch. Auxiliary heads use weights 0.5 and 0.25.
- **Optimiser:** AdamW, learning rate 5e-4, weight decay 1e-5, 300 warm-up iterations, polynomial decay (power 0.9), mixed precision, gradient clipping at 12.
- **Schedule:** driven by elapsed time, so the learning rate reaches zero exactly at the 4 h limit; validation time counts against it.
- **EMA:** exponential moving average of weights (decay 0.999); the averaged weights are what we submit.
- **Seed:** 42 for Python, NumPy and PyTorch.

## 6. Inference and post-processing

Sliding window of 128³ with 50 % overlap and Gaussian weighting, averaged over all eight axis-flip combinations, zeroed outside the brain. Per region we apply a probability threshold and remove connected components (26-connectivity) below a minimum size. Settings came from a grid search on the validation cases (thresholds 0.3 to 0.7, sizes 0 to 200 voxels), scored by mean of Dice and lesion-wise Dice minus HD95/100. A setting was kept only if it beat the plain 0.5 threshold by more than 0.002, to avoid fitting noise on 46 cases. Regions are then nested, converted to labels and pasted back into the original grid with the input affine.

| Region | Threshold | Min. component (voxels) |
|---|---|---|
| WT | 0.7 | 200 |
| TC | 0.7 | 100 |
| ET | 0.5 | 200 |

Two further rules were tested: filling holes in the core (rejected), and relabelling all predicted ET as core when total predicted ET is under 500 voxels (adopted, to avoid false-positive blobs in cases with no ET).

## 7. Results and failure analysis

All numbers are from the 46 held-out cases. We re-computed them from the submitted weights in a fresh session with `eval_val.py` and obtained identical values; per-case scores are in `logs/per_case_val.csv`.

| | WT | TC | ET |
|---|---|---|---|
| Dice, single pass, threshold 0.5 | 0.915 | 0.941 | 0.896 |
| Dice, eight-view TTA, threshold 0.5, no clean-up | 0.918 | 0.942 | 0.898 |
| **Dice, final pipeline (mean)** | **0.915** | **0.943** | **0.919** |
| Dice, final pipeline (median) | 0.952 | 0.959 | 0.936 |
| **HD95 mm, final pipeline (mean)** | **5.70** | **3.46** | **2.53** |
| HD95 mm, final pipeline (median) | 3.00 | 2.00 | 1.21 |
| Lesion-wise Dice, final pipeline | 0.886 | 0.920 | 0.897 |
| HD95 mm, TTA, threshold 0.5, no clean-up | 5.35 | 3.05 | 4.19 |
| Lesion-wise Dice, TTA, threshold 0.5, no clean-up | 0.805 | 0.872 | 0.810 |

The means sit well below the medians, so a few failures drive them. Where the model fails:

**Whole tumour: edema under-segmentation.** The worst case, R2-0452, has WT Dice 0.281 (HD95 31.9 mm). It is an edema-only tumour with no core and no enhancing part; the model predicted 7,831 voxels against 41,799 true. It got TC and ET right (both empty), but the edema was largely missed. Without this case mean WT Dice is 0.929. Overall the model under-segments edema: in 34 of 46 cases the predicted WT is smaller than the truth, and the next three worst WT cases (R2-0335, R2-0493, R2-0266) predicted only 59 to 77 % of the true volume. Our WT threshold of 0.7 probably contributes: plain 0.5 gave slightly better WT Dice (0.918 vs 0.915) and HD95 (5.35 vs 5.70 mm), but many more stray lesions (lesion-wise Dice 0.805 vs 0.886). We accepted that trade because false-positive volume is scored. Two cases go the other way (R2-0453 and R2-0110 at 126 % and 121 % of true volume). Two cases (R2-0335 and R2-0452) account for the long WT HD95 tail; without them mean WT HD95 is 4.4 mm.

**Enhancing tumour: failures are not about small lesions.** Eleven cases have ET Dice below 0.9, and six of them have more than 10,000 true ET voxels. The two worst, R2-0188 (0.694, 147 % of true ET volume) and R2-0283 (0.700, 59 %), have excellent WT (0.972, 0.989) and good TC (0.974, 0.928). The tumour is found and its extent is right; the division between enhancing and non-enhancing tissue is not. This is consistent with an inherently ambiguous boundary, but we did not inspect these cases visually, so it is an interpretation. Small lesions are somewhat worse: the five cases with fewer than 5,000 true ET voxels average 0.86 against about 0.92 for larger ones, though five cases is too few to be conclusive. R2-0199 has the worst TC (Dice 0.667), where the model predicted 91,357 core voxels against 57,430 true.

**Empty regions flatter ET.** Four of 46 cases have no ET and the model predicted none in each, scoring 1.0 under the empty-region rule. On the 42 cases that do have ET, mean ET Dice is 0.912 and HD95 2.77 mm.

**Lesion level.** Across 46 cases there are 2 false-positive components and 1 missed lesion per region (R2-0059 for WT, R2-0135 for TC and ET).

**Caveats.** Post-processing was tuned on the same 46 cases we report on, and the pipeline went through three iterations on this split, so the figures are somewhat optimistic. The ET gain from post-processing (+0.021 Dice) equals one case moving from 0 to 1, and only four cases lack ET, so that evidence is thin. We used a single split and a single seed. Figures 2 and 3 show the training history and an example prediction.

**Figure 2.** Training history of the averaged weights. (a) Loss on training batches and on 16 fixed validation patches. (b) Full-volume Dice on the first 20 validation cases every 2,000 iterations, single pass, threshold 0.5.

**Figure 3.** Predicted segmentation of test case R2-0008 as a 3D render: enhancing tumour (yellow) inside peritumoural edema (green), against a faint brain outline.

## 8. Compute and reproducibility

| | |
|---|---|
| GPU | One NVIDIA Tesla T4 (Kaggle notebook) |
| Training | One session, 12 Dec 2026, 11:54 to 15:54. 14,400 s (4.00 h) including validation passes, 21,455 iterations at about 0.67 s each. Limit 9 h. |
| Preprocessing | 8.6 min for all 572 cases on 4 CPU cores (7.0 min train, 1.6 min test). Not counted against the limit. |
| Inference | 13.5 min for the 115 test cases with eight-view TTA (about 7 s per case, cached inputs). `predict.py` from raw files takes up to about 10 s per case. Limit 1 h. |
| Seed | 42. cuDNN autotuning is on, so tiny numerical differences between runs are expected. |
| Software | PyTorch (mixed precision), nibabel, SciPy |

Two earlier development runs informed the design; the figures above are for the run that produced the submitted weights. Every weight starts from random initialisation, no external data or pretrained model was used, and the preprocessing has no learned component. The repository README explains how to run inference with `predict.py` and how to reproduce training with `pipeline.ipynb`.
