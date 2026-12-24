# SourceApportionmentCNN
PyTorch implementation of Convolutional Neural Network (CNN) for air quality source apportionment.

## 1. Software & Environment Requirements
The code is developed and tested in Python. The required dependencies are:
- `torch` (PyTorch, CUDA recommended for GPU acceleration)
- `numpy`
- `xarray` & `netCDF4` (for reading and saving `.nc` files)
- `scikit-learn`
- `pandas`
- `matplotlib`
- `tqdm`

Install all required packages via pip:
`pip install torch numpy xarray netCDF4 scikit-learn pandas matplotlib tqdm`

## 2. Data Preparation & Directory Structure
Place the preprocessed NetCDF (`.nc`) datasets into the `./Input` directory following this structure:

- `train.py`: Model training and 10-split circular date-blocked evaluation script (single-source template for `NH3` / `PN4_G1` / `FERTILIZER`)
- `predict.py`: Out-of-period 10-fold inference script for March 2026 (`UTC 2026-03-01 00:00` to `2026-03-13 23:00`, 312 hours)
- `Input/`
  - `CAMX/`: `CN03km_PN4_G1_rowcol_202401.nc`, `CN03km_PN4_G1_22sector_rowcol_202401.nc`, and `202603/` (major-source PSAT inputs for March 2026)
  - `MEIC/`: `MEIC202401_NH3_FERTILIZER_rowcol.nc`, and `202603/` (fine-sector emission inputs for March 2026)
  - `WRF/`: `CN03_WRF_[PBLH/PSFC/RAIN/RH/T2/WD/WS]_202401.nc`, and `202603/` (meteorological inputs for March 2026)
- `train_output/`: Automatically generated directory for saving 10-split training outputs from `train.py`
- `{EMISSION}/CNN_G{group}/train_output/fold_01..10/`: Per-source 10-fold trained checkpoints and normalization parameters read by `predict.py`
- `predict/`: Automatically generated directory for saving out-of-period inference outputs from `predict.py`

## 3. Usage
- **Step 1 (Model Training & 10-Split Evaluation):** Run `python train.py` to train and evaluate the CNN model across 10 1-day-shifted circular date-blocked splits (21 training days, 3 validation days, and 7 test days per split). To train other species or fine sectors, modify `TARGET_VAR`, `PSAT_VAR`, `SOURCE_NAME`, and `EMISSION_VAR` at the top of `train.py`.
- **Step 2 (Out-of-Period 10-Fold Inference):** Run `python predict.py` to load the trained 10-fold models and generate hourly predictions for March 1–13, 2026 (312 hours). Modify `EMISSIONS`, `SOURCE_IDS`, `CHECK_ONLY`, and `OVERWRITE` at the top of `predict.py` as needed.

## 4. Outputs
**Training outputs (`./train_output/`):**
- `date_split.csv`: Calendar date assignments (`train`, `val`, `test`) for each of the 10 splits.
- `cv_summary.csv`: Per-split validation and test evaluation metrics.
- `cv_metrics_summary.csv`: Mean and sample standard deviation of metrics across the 10 splits.
- `fold_01/` – `fold_10/`: Per-split outputs containing:
  - `best_PN4_G1_cnn.pth` & `final_PN4_G1_cnn.pth`: Best and final model weights.
  - `normalization_params_PN4_G1.pkl`: Training set normalization parameters.
  - `loss_curves_PN4_G1.png`: Training and validation loss curves.
  - `test_metrics_PN4_G1.csv`: Evaluation metrics (MSE, RMSE, MAE, R2, MAPE, IOA, MB) on the test set.
  - `test_predictions_PN4_G1.nc`: Gridded model predictions on the test set in NetCDF format.
  - `training_history_PN4_G1.pkl`: Saved training history and split metadata.

**Inference outputs (`./predict/`):**
- `prediction_summary_202603.csv` (or `check_summary_202603.csv`): Status summary for all processed species and source groups.
- `{EMISSION}/{TARGET_VAR}/fold_01..10/predictions_{TARGET_VAR}_20260301_0313_UTC.nc`: Per-fold hourly predictions in NetCDF format.
- `{EMISSION}/{TARGET_VAR}/predictions_{TARGET_VAR}_cv10_mean_20260301_0313_UTC.nc`: Equal-weight 10-fold ensemble mean predictions in NetCDF format.
> **Note:** Due to GitHub file size limits, only a representative single-fold output (`train_output/fold_01`, excluding large `.nc` files) and the 10-split summary tables are included in this repository as examples. Running `train.py` reproduces all 10 folds (`fold_01`–`fold_10`), which are required for full 10-fold ensemble inference with `predict.py`.
