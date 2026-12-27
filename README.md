# SAR-Based Surface Water Inundation Mapping

An end-to-end, reproducible Python solution for **Sentinel-1 SAR surface water inundation mapping** using a compact **U-Net encoder-decoder architecture** and multi-polarization feature engineering on the **Sen1Floods11** dataset.

---

## 🌟 Key Highlights & Performance Baseline

The model was trained on Bolivia chips only, then tested on held-out Bolivia chips and, without retraining, on chips from India to measure how performance drops in an unseen region:

| Metric | Bolivia (In-Domain Held-Out Test) | India (Cross-Domain Stress Test) | Performance Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **0.9541** (95.4%) | **0.9272** (92.7%) | -2.69% |
| **IoU (Jaccard Index)** | **0.7562** (75.6%) | **0.5320** (53.2%) | -22.42% |
| **F1 Score** | **0.8612** (86.1%) | **0.6945** (69.5%) | -16.67% |
| **Precision** | **0.8101** (81.0%) | **0.7238** (72.4%) | -8.63% |
| **Recall (Sensitivity)**| **0.9190** (91.9%) | **0.6675** (66.8%) | -25.15% |
| **Cohen's Kappa ($\kappa$)** | **0.8338** | **0.6533** | -0.1805 |

*Note: All evaluation metrics ignore invalid / nodata sentinel pixels ($255$).*

**Data sizes:** 8 training, 3 validation and 3 test chips from Bolivia, and 68 test chips from India (512 x 512 pixels each). The Bolivia test set is very small, so its scores carry wide uncertainty (see `outputs/metrics/metrics_with_ci.json`); the India result covers far more data.

![Predictions on Bolivia and India chips](outputs/figures/F6_prediction_gallery.png)

---

## 🛠️ Feature Engineering & Physical Rationale

The input feature stack consists of **5 spatially aligned channels**:

1. **$\text{VV}_{\text{dB}}$ (Calibrated Backscatter)**: Primary single-polarization co-polar channel ($10 \log_{10} \sigma^0_{\text{VV}}$). Smooth water bodies act as specular reflectors, scattering radar energy away from the sensor (producing low backscatter, $\approx -18$ to $-25\,\text{dB}$).
2. **$\text{VH}_{\text{dB}}$ (Cross-Polarization Backscatter)**: Sensitive to volume scattering from vegetation and canopy structures ($10 \log_{10} \sigma^0_{\text{VH}}$).
3. **$\text{VV}/\text{VH}$ Ratio ($\text{dB}$ Difference)**: Computed as $\text{VV}_{\text{dB}} - \text{VH}_{\text{dB}}$. Open water produces very low cross-polarization return relative to co-polarization, making the ratio a strong discriminant.
4. **Normalized Difference Polarisation Index ($\text{NDPI}$)**:
   $$\text{NDPI} = \frac{\sigma^0_{\text{VV, linear}} - \sigma^0_{\text{VH, linear}}}{\sigma^0_{\text{VV, linear}} + \sigma^0_{\text{VH, linear}}}$$
   Normalizes absolute power, making the index invariant to range and incidence angle variations across the swath.
5. **GLCM Spatial Texture Contrast**: Computed on a $32$-level quantized normalized image using a $5\times 5$ sliding window local variance. Smooth open water exhibits near-zero spatial texture contrast, whereas urban structures and agricultural fields produce high spatial contrast.

---

## 📐 Custom Speckle Filtering (Refined Lee-Sigma)

SAR images suffer from granular multiplicative speckle noise obeying:
$$I = R \cdot n$$
where $R$ is true reflectivity and $n$ is noise with unit mean and variance $\sigma_n^2 = \frac{1}{\text{ENL}}$.

A custom **Lee-Sigma Filter** is implemented from scratch working strictly in the **Linear Power domain** ($\sigma^0_{\text{linear}} = 10^{\text{dB}/10}$):
$$\hat{I} = \mu + W (I - \mu)$$
where the adaptive Wiener weight $W$ is defined as:
$$W = \frac{\sigma^2 - \sigma_n^2}{\sigma^2} = \frac{\max(\sigma^2 - \mu^2 / \text{ENL}, 0)}{\max(\sigma^2, \varepsilon)}$$
- $W \to 0$ in homogeneous open-water regions $\to$ maximum smoothing.
- $W \to 1$ near land-water boundaries and edges $\to$ sharp edge preservation.

---

## 📁 Repository Directory Layout

```
sar_flood_mapping/
├── code/
│   ├── config.py                 # Central hyperparameter & path configurations
│   ├── 01_download_data.py       # Discovery-based GCS API downloader
│   ├── 02_preprocessing.py       # Calibration, dB->linear, Lee filtering
│   ├── 03_feature_engineering.py # Ratio, NDPI, GLCM texture features
│   ├── 04_dataset_split.py       # Fixed split by chip ID order (8 train, 3 val, 1 buffer, 3 test)
│   ├── 05_train.py               # U-Net training, LR scheduler, stable threshold selection
│   ├── 06_evaluate.py            # Bolivia in-domain evaluation, calibration, CIs
│   ├── 07_cross_domain_test.py   # India cross-domain stress test & failure analysis
│   ├── 08_report_figures.py      # Publication figures generator (F1–F10)
│   ├── filters/
│   │   └── speckle_filter.py     # Custom Lee-Sigma & Frost speckle filters
│   ├── metrics/
│   │   └── confusion_metrics.py  # Precision, Recall, F1, IoU, Kappa metrics
│   ├── models/
│   │   └── unet.py               # Compact U-Net architecture (~7.85 M params)
│   └── utils/
│       └── data_loader.py        # PyTorch Dataset, DataLoader, z-score normalization
├── checkpoint/                   # Checkpoints (best_iou.pth, best_f1.pth, best_threshold.json)
├── data/                         # Datasets & split file manifests
└── outputs/
    ├── experiment/               # experiment_summary.json
    ├── figures/                  # Publication plots (F1 through F10)
    ├── logs/                     # Detailed training_log.txt
    ├── metrics/                  # CSV & JSON metric reports, CIs, domain shift stats
    └── predictions/              # Best/Worst probability maps, heatmaps, and overlays
```

---

## 🚀 Quickstart & Reproduction Guide

### 1. Prerequisites & Dependencies

- **Python**: 3.10+
- **Hardware**: Mac Apple Silicon (MPS), CUDA GPU, or CPU
- **Key packages**: `torch`, `torchvision`, `numpy`, `rasterio`, `scipy`, `matplotlib`

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Full Reproduction Workflow

The dataset (about 1 GB with preprocessed files) and trained model weights are not stored in this repository. Steps 1 to 5 recreate them.

Execute the scripts in numerical order:

```bash
cd sar_flood_mapping

# Step 1: Download Sen1Floods11 HandLabeled SAR chips & ground truth masks
python code/01_download_data.py

# Step 2: Preprocess SAR chips (calibration, linear power conversion, Lee filtering)
python code/02_preprocessing.py

# Step 3: Compute derived 5-channel feature stack (Ratio, NDPI, GLCM contrast)
python code/03_feature_engineering.py

# Step 4: Generate fixed train / val / test splits
python code/04_dataset_split.py

# Step 5: Train Compact U-Net with CosineAnnealing LR & post-training threshold selection
python code/05_train.py

# Step 6: Evaluate on Bolivia in-domain test set (dual reporting, calibration, CIs)
python code/06_evaluate.py

# Step 7: Evaluate on India cross-domain stress test (domain shift JSD/Wasserstein analysis)
python code/07_cross_domain_test.py

# Step 8: Generate all publication report figures (F1 through F10)
python code/08_report_figures.py
```

---

## 📊 Summary of Generated Output Artifacts

- **Publication Figures** (`outputs/figures/`):
  - `F1_speckle_filter_steps.png`: Intermediate Lee filter steps ($\mu, \sigma^2, W$).
  - `F2_cv_comparison.png`: Before vs After Speckle Filter comparisons.
  - `F3_feature_histograms.png`: Water vs Non-Water feature distributions.
  - `F4_scatter_ndpi_ratio.png`: NDPI vs Ratio feature scatter plot.
  - `F5_training_curves.png`: Training/Validation Loss, IoU, F1, Precision, Recall, & LR.
  - `F6_prediction_gallery.png`: 4-row publication gallery (Bolivia & India Best/Worst).
  - `F7_metric_drop_comparison.png`: In-domain vs Cross-domain metric comparison bar chart.
  - `F8_domain_shift_analysis.png`: Feature domain shift grouped bar chart with error bars.
  - `F9_threshold_curve.png`: Post-training threshold optimization search curves.
  - `F10_calibration.png`: Reliability Diagram & Probability Confidence Histogram.
- **CSV & JSON Reports** (`outputs/metrics/`):
  - `chip_metrics.csv`: Complete per-chip evaluation metrics sorted by IoU.
  - `best_predictions.csv` & `worst_predictions.csv`: Top 10 and Bottom 10 predictions.
  - `metrics_with_ci.json`: 95% Bootstrap Confidence Intervals for all test metrics.
  - `domain_shift_analysis.json`: JSD & Wasserstein distances per channel.
  - `dataset_summary.json`: Detailed pixel & chip count statistics.
- **Experiment Tracking** (`outputs/experiment/`):
  - `experiment_summary.json`: Reproducibility audit log (seed, device, versions, params, runtime).
- **Predictions & Maps** (`outputs/predictions/`):
  - Probability maps (`.npy`), color heatmaps (`.png`), and overlays (`.png`) for key evaluation chips.

---

## 📄 License & Citation

Dataset provided by the **Sen1Floods11** project (Cloud to Street / Sentinel-1).
