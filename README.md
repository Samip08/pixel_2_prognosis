# Pixels to Prognosis, Round 2: Glioma Segmentation

Segments glioma MRI (T1, T1c, T2, FLAIR) into 0 background, 1 necrotic/non-enhancing core, 2 edema, 3 enhancing tumour.
A 3D residual U-Net (11.2 M parameters) trained **from scratch on the provided training set only**: no external data, no pretrained weights.

Validation (46 held-out cases, final pipeline): Dice WT / TC / ET = 0.915 / 0.943 / 0.919, HD95 = 5.7 / 3.5 / 2.5 mm.

## Repository contents
| Path | What it is |
|---|---|
| `predict.py` | standalone inference: raw cases in, label maps out |
| `weights/weights.pt` | final weights (EMA state dict, ~45 MB) |
| `weights/postproc.json` | post-processing settings tuned on our validation split |
| `eval_val.py` | recomputes per-case validation scores from the weights (see below) |
| `notebooks/pipeline.ipynb` | full pipeline: preprocessing, training, validation, post-processing tuning, test prediction |
| `logs/config.json` | hyperparameters and seed |
| `logs/final_val.json` | final validation Dice |
| `logs/train_log.csv`, `logs/session_*.json`, `logs/split.json` | per-epoch log with timestamps, session durations, train/val split |
| `logs/per_case_val.csv` | per-case validation Dice, HD95 and lesion counts (output of `eval_val.py`) |
| `report/report.pdf`, `report/report.md` | technical report (PDF, and the text submitted as the Kaggle Writeup) |
| `requirements.txt` | Python dependencies |

Test predictions (`predictions.zip`, 115 masks) live in the attached Kaggle Dataset, not in this repo.

## Environment
Python 3.9+, CUDA GPU recommended (developed on a Kaggle Tesla T4, CPU also works but is slow).

```bash
pip install -r requirements.txt
```

## Run inference on a folder of cases
```bash
python predict.py \
    --input_dir  /path/to/test_inputs \
    --weights    weights/weights.pt \
    --post       weights/postproc.json \
    --output_dir preds
```
- `--input_dir` holds one sub-folder per case (`R2-xxxx/`). Each needs four modality files identified by the tokens `t1n`, `t1c`, `t2w`, `t2f` in the file name (`.nii` or `.nii.gz`). A single case folder can also be passed directly.
- Output: `preds/<case_id>.nii.gz`, same shape and affine as the input, `uint8` labels 0-3.
- Options: `--tta {1,4,8}` flip views (default 8), `--limit N` first N cases only, `--device cpu|cuda`.
- Speed on a T4: see the report (Table 3) for measured per-case and total time.

To zip for submission (masks at the top level, no subfolders):
```bash
cd preds && zip ../predictions.zip *.nii.gz
```

## Reproduce the validation scores
```bash
python eval_val.py --train_dir /path/to/competition/train --split logs/split.json \
    --weights weights/weights.pt --post weights/postproc.json --out per_case_val.csv
```
Takes about 8 min on a T4. Expected means: Dice WT/TC/ET 0.915 / 0.943 / 0.919, HD95 5.70 / 3.46 / 2.53 mm.

## Reproduce training
1. Create a Kaggle notebook, accelerator **GPU T4 x1**, and attach the competition data.
2. Upload `notebooks/pipeline.ipynb` (or paste it in) and set the data/working paths in the first cells if your dataset path differs.
3. Run top to bottom. Seed is 42. Training is a single session of **4.00 h** (14,400 s, ~21,455 iterations) because the LR schedule is driven by elapsed time. Budget limit is 9 T4-hours.
4. The notebook then tunes post-processing on the validation split and writes test predictions.
5. cuDNN autotuning is on, so tiny numerical differences between runs are expected.

Preprocessing takes about 12 min on 4 CPU cores and is not part of the training budget.

## Method summary
1. **Preprocessing**: crop to brain bounding box (4-5 voxel margin), clip each modality to its 0.5-99.5 percentile inside the brain, z-score inside the brain, background set to 0.
2. **Network**: 3D residual U-Net, instance norm, widths 24-48-96-192-320, sigmoid outputs for nested regions WT, TC, ET; deep supervision during training.
3. **Training**: AdamW (lr 5e-4, polynomial decay, 300 warm-up iters), batch 2 patches of 128^3, mixed precision, EMA 0.999. Loss = BCE + region Dice (weights 1, 1, 2). Patches centred on lesions two thirds of the time. Flip, rotation, scaling and intensity augmentation.
4. **Inference**: sliding window 128^3, 50 % overlap, Gaussian weighting, 8-view flip TTA, probabilities zeroed outside the brain.
5. **Post-processing**: per-region threshold and small-component removal (26-connectivity), small-ET relabelling (<500 voxels becomes core), nesting WT ⊇ TC ⊇ ET, paste back to 240 x 240 x 155.

Data split: 411 train / 46 validation, random, seed 42 (`split.json`). Test inputs were never used for training or tuning.
