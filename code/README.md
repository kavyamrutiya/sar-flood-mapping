# SAR-Based Surface Water Inundation Mapping Source Code

This directory contains the complete, runnable source code for **SAR Surface Water Inundation Mapping**.

---

## 🌟 Key Highlights & Performance Baseline

| Metric | Bolivia (In-Domain Held-Out Test) | India (Cross-Domain Stress Test) | Performance Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **0.9541** (95.4%) | **0.9272** (92.7%) | -2.69% |
| **IoU (Jaccard Index)** | **0.7562** (75.6%) | **0.5320** (53.2%) | -22.42% |
| **F1 Score** | **0.8612** (86.1%) | **0.6945** (69.5%) | -16.67% |
| **Precision** | **0.8101** (81.0%) | **0.7238** (72.4%) | -8.63% |
| **Recall (Sensitivity)**| **0.9190** (91.9%) | **0.6675** (66.8%) | -25.15% |
| **Cohen's Kappa ($\kappa$)** | **0.8338** | **0.6533** | -0.1805 |

*Note: All evaluation metrics ignore invalid / nodata sentinel pixels ($255$).*

---

## 🚀 Reproduction Workflow

From the project root directory, run:

```bash
# 1. Download Sen1Floods11 HandLabeled SAR chips & ground truth masks
python code/01_download_data.py

# 2. Preprocess SAR chips (calibration, linear power conversion, Lee filtering)
python code/02_preprocessing.py

# 3. Compute derived 5-channel feature stack (Ratio, NDPI, GLCM contrast)
python code/03_feature_engineering.py

# 4. Generate fixed train / val / test splits
python code/04_dataset_split.py

# 5. Train Compact U-Net with CosineAnnealing LR & post-training threshold selection
python code/05_train.py

# 6. Evaluate on Bolivia in-domain test set (dual reporting, calibration, CIs)
python code/06_evaluate.py

# 7. Evaluate on India cross-domain stress test (domain shift JSD/Wasserstein analysis)
python code/07_cross_domain_test.py

# 8. Generate all publication report figures (F1 through F10)
python code/08_report_figures.py
```
