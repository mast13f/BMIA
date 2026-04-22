# Lung Nodule Segmentation — LUNA16 / MONAI 3D UNet

End-to-end pipeline for segmenting pulmonary nodules in LUNA16 CT scans.
Preprocessing with SimpleITK, 3D UNet training with MONAI, and a multi-reference
evaluation strategy (tight/standard/loose masks + STAPLE consensus) that quantifies
how much the choice of ground-truth definition affects reported performance.

The whole project runs in **Google Colab**, with data and intermediate artifacts
persisted to Google Drive.

## Google Drive

All data, preprocessed patches, checkpoints, and result figures live here:

**https://drive.google.com/drive/folders/1o_6VZdCdDG19wmdDXmkKlLoir9HsPV_u?usp=sharing**

The notebooks mount Drive at `/content/drive` and use `lung_nodule_seg/` as the
project root on Drive. To keep Colab I/O fast, each notebook copies the data it
needs onto the Colab VM's local disk first and only writes back to Drive at the
end.

Live Drive layout:

```
MyDrive/lung_nodule_seg/
├── luna16/                              # raw LUNA16 input
│   ├── annotations.csv                  # 1186 annotated nodules
│   ├── subset0/subset0/                 # .mhd + .raw scan pairs
│   └── subset1/subset1/                 # .mhd + .raw scan pairs
│                                        # (178 scans total across both subsets)
├── preprocessed/                        # produced by 1_preprocessing.ipynb
│   ├── data_manifest.json
│   ├── images/                          # 64³ normalized CT patches (.npy)
│   ├── masks_tight/                     # diameter × 0.8
│   ├── masks_standard/                  # diameter × 1.0 (training GT)
│   ├── masks_loose/                     # diameter × 1.2
│   ├── negative_images/                 # lung patches with no nodule
│   └── negative_masks/                  # all-zero masks
└── checkpoints/                         # produced by 2_training & 3_evaluation
    ├── best_baseline.pth                # baseline 3D UNet
    ├── best_final.pth                   # fine-tuned best sweep config
    ├── sweep_dice_lr1e3.pth             # parameter sweep checkpoints
    ├── sweep_dice_lr1e4.pth
    ├── sweep_dicece_lr1e3.pth
    ├── sweep_dicece_lr1e4.pth
    ├── sweep_dicefocal_lr1e3.pth
    ├── sweep_dicefocal_lr1e4.pth
    ├── sweep_summary.json               # all sweep results
    ├── evaluation_results.csv           # per-nodule metrics
    ├── evaluation_summary.json          # summary statistics
    ├── fig_dice_vs_references.png       # Task 1: GT definition effect
    ├── fig_dice_by_size.png             # size-stratified analysis
    ├── fig_dice_vs_diameter.png         # scatter + trend
    ├── fig_qualitative_results.png      # best/median/worst overlays
    └── fig_sweep_results.png            # parameter sweep comparison
```

## Repository contents

```
BMIA/
├── 1_preprocessing.ipynb   # LUNA16 → isotropic patches + multi-scale masks
├── 2_training.ipynb        # MONAI 3D UNet + parameter sweep
└── 3_evaluation.ipynb      # multi-reference metrics, STAPLE, figures
```

## Pipeline

### 1. Preprocessing (`1_preprocessing.ipynb`)
- Loads LUNA16 `.mhd/.raw` scans with SimpleITK and parses `annotations.csv`
- Resamples each nodule neighborhood to isotropic **1×1×1 mm** (B-spline)
- Generates three spherical masks per nodule at scales **0.8 / 1.0 / 1.2** of
  annotated diameter to simulate inter-rater variability
- Clips HU to `[-1000, 400]` and normalizes to `[0, 1]`
- Extracts **64³** patches centered on each nodule, plus jittered variants and
  lung-parenchyma negative patches
- Splits by scan (120 train / 30 test) and writes `data_manifest.json`

### 2. Training (`2_training.ipynb`)
- MONAI **3D UNet** (channels 16/32/64/128, 2 residual units, 2-class output)
- `DiceCELoss`, AdamW, cosine LR schedule, mixed precision
- Weighted sampler over positive patches; MONAI flip/rotate/noise augmentation
- Baseline training → parameter sweep over loss function and learning rate →
  fine-tune the best config
- Saves checkpoints and `sweep_summary.json` to Drive

### 3. Evaluation (`3_evaluation.ipynb`)
- Runs inference on all test patches with the best model
- Metrics: **Dice, Hausdorff, Sensitivity, Specificity, Volume Similarity**
- Evaluates predictions against tight / standard / loose / **STAPLE** references
  (SimpleITK probabilistic consensus)
- Inter-reference agreement as an upper bound; size-stratified analysis
- SimpleITK post-processing (connected components + morphology) and re-evaluation
- Statistical significance testing; exports figures and CSV for the report

## Running the notebooks

Open each in Google Colab (GPU runtime recommended for `2_training.ipynb`) and
run in order: `1_preprocessing.ipynb` → `2_training.ipynb` → `3_evaluation.ipynb`.
The first cell of each mounts Drive; the `DRIVE_ROOT`/`DATA_DIR` paths at the top
assume `MyDrive/lung_nodule_seg/` as shown above.

## Dataset

[LUNA16](https://luna16.grand-challenge.org/) — 888 thoracic CT scans with
1186 expert-annotated nodules (`annotations.csv`). This project uses the subset
present in the linked Drive folder.
