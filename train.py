import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import xarray as xr
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from tqdm import tqdm
import pickle
import gc
import os
import pandas as pd

N_SPLITS = 10
TRAIN_DAYS = 21
VAL_DAYS = 3
TEST_DAYS = 7

print("已完成导入库")

TARGET_VAR = 'PN4_G1'
TARGET_VAR_LOWER = 'PN4'
PSAT_VAR = 'PN4_G1'
SOURCE_NAME = 'FERTILIZER' 
EMISSION_VAR = 'NH3'

MET_VARIABLES = ['PBLH', 'PSFC', 'RAIN', 'RH', 'T2', 'WD', 'WS']

INPUT_CHANNELS = 9  

TARGET_HEIGHT = 50
TARGET_WIDTH = 50

BASE_DATA_DIR = "./Input"
CAMX_DATA_DIR = f"{BASE_DATA_DIR}/CAMX"
MEIC_DATA_DIR = f"{BASE_DATA_DIR}/MEIC"
WRF_DATA_DIR = f"{BASE_DATA_DIR}/WRF"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

output_dir = Path("./train_output")
output_dir.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {output_dir}")

class CAMxDataset(Dataset):
    def __init__(self, input_data, target_data):
        
        self.input_data = input_data
        self.target_data = target_data
        
    def __len__(self):
        return len(self.input_data)
    
    def __getitem__(self, idx):
        
        input_tensor = torch.FloatTensor(self.input_data[idx])
        target_tensor = torch.FloatTensor(self.target_data[idx])
        return input_tensor, target_tensor

class SourceApportionmentCNN(nn.Module):
    def __init__(self, input_channels=INPUT_CHANNELS, output_channels=1, 
                 target_height=TARGET_HEIGHT, target_width=TARGET_WIDTH):
        super(SourceApportionmentCNN, self).__init__()
        self.target_height = target_height
        self.target_width = target_width
        
        # Encoder: feature extraction
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Decoder: restore spatial resolution
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Adjust the output size
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, output_channels, kernel_size=1),
            nn.ReLU()  
        )
        
        self.final_adjust = nn.Upsample(
            size=(target_height, target_width),
            mode='bilinear',
            align_corners=True
        )
        
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        if x.shape[2] != self.target_height or x.shape[3] != self.target_width:
            x = self.final_adjust(x)
        return x

def load_and_preprocess_data():
    """Load and preprocess data while preserving the original dimensions."""
    print("Loading data...")
    
    camx_psat_path = f"{CAMX_DATA_DIR}/CN03km_{PSAT_VAR}_rowcol_202401.nc"
    meic_path = f"{MEIC_DATA_DIR}/MEIC202401_{EMISSION_VAR}_{SOURCE_NAME}_rowcol.nc"
    camx_target_path = f"{CAMX_DATA_DIR}/CN03km_{TARGET_VAR}_22sector_rowcol_202401.nc"
    
    print(f"Loading PSAT data from: {camx_psat_path}")
    print(f"Loading {SOURCE_NAME} emission data from: {meic_path}")
    print(f"Loading target data from: {camx_target_path}")
    
    with xr.open_dataset(camx_target_path) as ds:
        target_data = ds[TARGET_VAR].values  
        time_coords = ds.time.values
        window_start_row = ds.window_start_row.values
        window_start_col = ds.window_start_col.values
        print(f"Target data shape: {target_data.shape}")
    
    input_datasets = []
    
    with xr.open_dataset(camx_psat_path) as ds:
        psat_data = ds[PSAT_VAR].values
        input_datasets.append(psat_data)
        print(f"PSAT data shape: {psat_data.shape}")
    
    with xr.open_dataset(meic_path) as ds:
        emission = ds[EMISSION_VAR].values
        input_datasets.append(emission)
        print(f"{EMISSION_VAR} {SOURCE_NAME} emission shape: {emission.shape}")
    
    for var in MET_VARIABLES:
        wrf_path = f"{WRF_DATA_DIR}/CN03_WRF_{var}_202401.nc"
        with xr.open_dataset(wrf_path) as ds:
            met_data = ds[var].values
            input_datasets.append(met_data)
            print(f"{var} shape: {met_data.shape}")
    
    # Shape: (time * window_row * window_col, channels, win_row, win_col)
    num_samples = target_data.shape[0] * target_data.shape[1] * target_data.shape[2]
    num_channels = len(input_datasets)
    height, width = target_data.shape[3], target_data.shape[4]
    
    input_combined = np.zeros((num_samples, num_channels, height, width))
    target_combined = np.zeros((num_samples, 1, height, width))
    
    # Track the original indices of each sample
    sample_info = []
    
    sample_idx = 0
    for t in range(target_data.shape[0]):
        for wr in range(target_data.shape[1]):
            for wc in range(target_data.shape[2]):
                for ch, data in enumerate(input_datasets):
                    input_combined[sample_idx, ch] = data[t, wr, wc]
                
                target_combined[sample_idx, 0] = target_data[t, wr, wc]
                
                sample_info.append({
                    'time_idx': t,
                    'window_row_idx': wr,
                    'window_col_idx': wc,
                    'time': time_coords[t] if t < len(time_coords) else None
                })
                sample_idx += 1
    
    print(f"Final input shape: {input_combined.shape}")
    print(f"Final target shape: {target_combined.shape}")
    
    original_dims = {
        'time': time_coords,
        'window_start_row': window_start_row,
        'window_start_col': window_start_col,
        'target_shape': target_data.shape,
        'sample_info': sample_info
    }
    
    del input_datasets
    gc.collect()
    
    return input_combined, target_combined, original_dims

def normalize_data(train_data, val_data=None, test_data=None):
    """Normalize data using statistics from the training set only."""
    normalization_params = {}
    normalized_train = np.zeros_like(train_data)
    
    for i in range(train_data.shape[1]):
        channel_data = train_data[:, i]
        
        channel_data = np.nan_to_num(channel_data, nan=0.0)
        
        mean_val = np.mean(channel_data)
        std_val = np.std(channel_data)
        
        normalization_params[f'channel_{i}_mean'] = mean_val
        normalization_params[f'channel_{i}_std'] = std_val
        
        if std_val > 0:
            normalized_train[:, i] = (channel_data - mean_val) / std_val
        else:
            normalized_train[:, i] = channel_data - mean_val
    
    # Normalize validation data using training statistics
    normalized_val = None
    if val_data is not None:
        normalized_val = np.zeros_like(val_data)
        for i in range(val_data.shape[1]):
            channel_data = np.nan_to_num(val_data[:, i], nan=0.0)
            mean_val = normalization_params[f'channel_{i}_mean']
            std_val = normalization_params[f'channel_{i}_std']
            
            if std_val > 0:
                normalized_val[:, i] = (channel_data - mean_val) / std_val
            else:
                normalized_val[:, i] = channel_data - mean_val
    
    # Normalize test data using training statistics
    normalized_test = None
    if test_data is not None:
        normalized_test = np.zeros_like(test_data)
        for i in range(test_data.shape[1]):
            channel_data = np.nan_to_num(test_data[:, i], nan=0.0)
            mean_val = normalization_params[f'channel_{i}_mean']
            std_val = normalization_params[f'channel_{i}_std']
            
            if std_val > 0:
                normalized_test[:, i] = (channel_data - mean_val) / std_val
            else:
                normalized_test[:, i] = channel_data - mean_val
    
    return normalized_train, normalized_val, normalized_test, normalization_params

def calculate_ioa(predictions, targets):
    """Calculate the Index of Agreement (IOA)."""
    predictions = predictions.flatten()
    targets = targets.flatten()
    
    mask = ~(np.isnan(predictions) | np.isnan(targets))
    predictions = predictions[mask]
    targets = targets[mask]
    
    if len(predictions) == 0:
        return np.nan
    
    mean_obs = np.mean(targets)
    numerator = np.sum((predictions - targets) ** 2)
    denominator = np.sum((np.abs(predictions - mean_obs) + np.abs(targets - mean_obs)) ** 2)
    
    if denominator == 0:
        return np.nan
    
    ioa = 1 - numerator / denominator
    return ioa

def calculate_metrics(predictions, targets, prefix=""):
    """Calculate evaluation metrics."""
    predictions = predictions.flatten()
    targets = targets.flatten()
    
    mask = ~(np.isnan(predictions) | np.isnan(targets))
    predictions = predictions[mask]
    targets = targets[mask]
    
    if len(predictions) == 0:
        return {
            f'{prefix}MSE': np.nan, 
            f'{prefix}RMSE': np.nan, 
            f'{prefix}MAE': np.nan, 
            f'{prefix}R2': np.nan, 
            f'{prefix}MAPE': np.nan,
            f'{prefix}IOA': np.nan,
            f'{prefix}MEAN_PRED': np.nan,
            f'{prefix}MEAN_TARGET': np.nan,
            f'{prefix}MB': np.nan
        }
    
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    ioa = calculate_ioa(predictions, targets)
    
    mean_pred = np.mean(predictions)
    mean_target = np.mean(targets)
    
    mb = mean_pred - mean_target
    
    # Avoid division by zero in MAPE
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((targets - predictions) / (np.abs(targets) + 1e-8))) * 100
    
    return {
        f'{prefix}MSE': mse,
        f'{prefix}RMSE': rmse,
        f'{prefix}MAE': mae,
        f'{prefix}R2': r2,
        f'{prefix}MAPE': mape,
        f'{prefix}IOA': ioa,
        f'{prefix}MEAN_PRED': mean_pred,
        f'{prefix}MEAN_TARGET': mean_target,
        f'{prefix}MB': mb
    }

def plot_loss_curves(train_losses, val_losses, save_path):
    """Plot training and validation loss curves."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.title(f'Training and Validation Loss ({TARGET_VAR} source)', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Loss curve saved to: {save_path}")

def evaluate_on_test_set(model, test_loader, criterion, device, original_dims, normalization_params):
    """Evaluate the model on the test set and return predictions."""
    model.eval()
    test_loss = 0.0
    all_preds = []
    all_targets = []
    
    print("Evaluating on test set...")
    with torch.no_grad():
        for batch_X, batch_y in tqdm(test_loader, desc="Testing"):
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            
            if outputs.shape != batch_y.shape:
                outputs = nn.functional.interpolate(outputs, size=batch_y.shape[2:], mode='bilinear', align_corners=True)
            
            loss = criterion(outputs, batch_y)
            test_loss += loss.item() * batch_X.size(0)
            
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())
    
    avg_test_loss = test_loss / len(test_loader.dataset)
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    test_metrics = calculate_metrics(all_preds, all_targets, prefix="TEST_")
    test_metrics['TEST_LOSS'] = avg_test_loss
    
    return test_metrics, all_preds, all_targets

def save_predictions_as_nc(predictions, original_dims, normalization_params, output_path, sample_indices=None):
    """Save predictions to a NetCDF file matching the target data format."""
    print(f"Saving predictions to {output_path}...")
    
    target_shape = original_dims['target_shape']  # (time, window_row, window_col, win_row, win_col)
    time_coords = original_dims['time']
    window_start_row = original_dims['window_start_row']
    window_start_col = original_dims['window_start_col']
    sample_info = original_dims['sample_info']
    
    if sample_indices is not None:
        pred_array = np.zeros(target_shape)
        pred_array[:] = np.nan  
        
        for i, sample_idx in enumerate(sample_indices):
            if sample_idx < len(sample_info):
                info = sample_info[sample_idx]
                t = info['time_idx']
                wr = info['window_row_idx']
                wc = info['window_col_idx']
                pred_array[t, wr, wc] = predictions[i, 0]  # predictions shape: (n_samples, 1, 50, 50)
    else:
        pred_array = np.zeros(target_shape)
        pred_array[:] = np.nan
        
        for i, info in enumerate(sample_info):
            if i < len(predictions):
                t = info['time_idx']
                wr = info['window_row_idx']
                wc = info['window_col_idx']
                pred_array[t, wr, wc] = predictions[i, 0]
    
    ds = xr.Dataset(
        {
            TARGET_VAR: (['time', 'window_row', 'window_col', 'win_row', 'win_col'], pred_array),
            'window_start_row': (['window_row', 'window_col'], window_start_row),
            'window_start_col': (['window_row', 'window_col'], window_start_col)
        },
        coords={
            'time': time_coords,
            'window_row': np.arange(pred_array.shape[1]),
            'window_col': np.arange(pred_array.shape[2]),
            'win_row': np.arange(pred_array.shape[3]),
            'win_col': np.arange(pred_array.shape[4])
        },
        attrs={
            'description': 'CNN model predictions for source apportionment',
            'variable': f'predicted_{TARGET_VAR}',
            'source_name': SOURCE_NAME,
            'emission_var': EMISSION_VAR,
            'model': 'SourceApportionmentCNN',
            'normalization_params': str(normalization_params)
        }
    )
    
    ds[TARGET_VAR].attrs = {
        '_FillValue': np.nan,
        'long_name': f'Predicted {TARGET_VAR} concentration',
        'units': 'ug/m3'
    }
    
    ds['window_start_row'].attrs = {
        'long_name': 'Starting row index in original grid (1-based)',
        'units': 'index'
    }
    
    ds['window_start_col'].attrs = {
        'long_name': 'Starting column index in original grid (1-based)',
        'units': 'index'
    }
    
    ds.to_netcdf(output_path)
    print(f"Predictions saved to: {output_path}")
    
    return ds

def build_date_folds(original_dims):
    """Shift each 21/3/7-day split by one day, wrapping within the month."""
    raw_times = np.asarray(original_dims['time'])
    if np.issubdtype(raw_times.dtype, np.number):
        if raw_times.ndim != 1 or raw_times.size == 0:
            raise ValueError("整数时间坐标必须是非空的一维数组。")
        if not np.all(np.isfinite(raw_times)) or not np.all(raw_times == np.floor(raw_times)):
            raise ValueError("整数时间坐标包含缺失值或非整数值。")
        hour_offsets = raw_times.astype(np.int64) - 17
        times = pd.DatetimeIndex(
            pd.Timestamp('2024-01-01 00:00:00') + pd.to_timedelta(hour_offsets, unit='h')
        )
    else:
        times = pd.DatetimeIndex(pd.to_datetime(raw_times))
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("time必须是无缺失、无重复且递增的真实日期时间坐标。")
    if len(times) != original_dims['target_shape'][0]:
        raise ValueError("time坐标长度与目标数据的时间维度不一致。")
    dates = times.normalize()
    unique_dates = dates.unique().sort_values()
    expected_times = pd.date_range(unique_dates[0], unique_dates[-1] + pd.Timedelta(hours=23), freq='h') if len(unique_dates) else pd.DatetimeIndex([])
    if len(times) == 0 or not times.equals(expected_times):
        raise ValueError("要求连续、完整的逐小时数据，每个日历日期包含00—23时；请先检查time坐标。")
    required_days = TRAIN_DAYS + VAL_DAYS + TEST_DAYS
    if len(unique_dates) != required_days:
        raise ValueError(f"当前方案要求{required_days}个完整日期，实际为{len(unique_dates)}天。")
    if N_SPLITS > len(unique_dates):
        raise ValueError("循环划分轮数不能超过日期数量，以免重复完全相同的划分。")

    sample_time_indices = np.asarray([info['time_idx'] for info in original_dims['sample_info']], dtype=np.int64)
    expected_samples = int(np.prod(original_dims['target_shape'][:3]))
    if len(sample_time_indices) != expected_samples:
        raise ValueError("sample_info样本数量与原始数据维度不一致。")
    if np.any(sample_time_indices < 0) or np.any(sample_time_indices >= len(times)):
        raise ValueError("样本time_idx超出时间坐标范围。")
    sample_dates = dates.to_numpy()[sample_time_indices]
    # Group all hours and spatial windows by date in circular order.
    day_indices = {day: np.flatnonzero(sample_dates == day) for day in unique_dates.to_numpy()}
    expected_daily_samples = 24 * int(np.prod(original_dims['target_shape'][1:3]))
    if any(len(indices) != expected_daily_samples for indices in day_indices.values()):
        raise ValueError("每个日期的样本数量应等于24小时乘以每小时窗口数。")

    folds = []
    assignment_rows = []
    for shift in range(N_SPLITS):
        fold = shift + 1
        rotated_dates = unique_dates.take((np.arange(required_days) + shift) % required_days)
        train_days = rotated_dates[:TRAIN_DAYS]
        val_days = rotated_dates[TRAIN_DAYS:TRAIN_DAYS + VAL_DAYS]
        test_days = rotated_dates[TRAIN_DAYS + VAL_DAYS:]
        train_indices = np.concatenate([day_indices[day] for day in train_days.to_numpy()])
        val_indices = np.concatenate([day_indices[day] for day in val_days.to_numpy()])
        test_indices = np.concatenate([day_indices[day] for day in test_days.to_numpy()])
        train_val_indices = np.concatenate([train_indices, val_indices])
        if train_days.intersection(val_days).size or train_days.intersection(test_days).size or val_days.intersection(test_days).size:
            raise ValueError("同一轮的训练、验证、测试日期存在交集。")
        all_indices = np.concatenate([train_indices, val_indices, test_indices])
        if not np.array_equal(np.sort(all_indices), np.arange(expected_samples)):
            raise ValueError("当前轮的样本必须无重复、无遗漏地覆盖全部数据。")
        folds.append({
            'fold': fold,
            'train_indices': train_indices, 'val_indices': val_indices,
            'test_indices': test_indices, 'train_val_indices': train_val_indices,
            'train_dates': train_days, 'val_dates': val_days, 'test_dates': test_days
        })
        for role, days in [('train', train_days), ('val', val_days), ('test', test_days)]:
            for day_order, day in enumerate(days, start=1):
                assignment_rows.append({
                    'fold': fold, 'split': role, 'day_order': day_order,
                    'date': pd.Timestamp(day).strftime('%Y-%m-%d')
                })
    return folds, pd.DataFrame(assignment_rows)


def train_one_fold(X, y, original_dims, fold, train_indices, val_indices,
                   train_val_indices, test_indices, train_dates, val_dates,
                   test_dates, output_dir):
    """Train one run using the original network, MSE, optimizer, 50 epochs, and evaluation process."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 60}\nFold {fold}/{N_SPLITS}: {output_dir}")
    print("Training dates:", [str(pd.Timestamp(d).date()) for d in train_dates])
    print("Validation dates:", [str(pd.Timestamp(d).date()) for d in val_dates])
    print("Test dates:", [str(pd.Timestamp(d).date()) for d in test_dates])
    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    print(f"Samples: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")

    print("Normalizing data using training set parameters...")
    X_train_norm, X_val_norm, X_test_norm, normalization_params = normalize_data(
        X_train, X_val, X_test
    )
    
    y_train = np.nan_to_num(y_train, nan=0.0)
    y_val = np.nan_to_num(y_val, nan=0.0)
    y_test = np.nan_to_num(y_test, nan=0.0)
    
    norm_params_path = output_dir / f"normalization_params_{TARGET_VAR}.pkl"
    with open(norm_params_path, 'wb') as f:
        pickle.dump(normalization_params, f)
    print(f"Normalization parameters saved to: {norm_params_path}")
    
    del X_train, X_val, X_test
    gc.collect()
    
    train_dataset = CAMxDataset(X_train_norm, y_train)
    val_dataset = CAMxDataset(X_val_norm, y_val)
    test_dataset = CAMxDataset(X_test_norm, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    del X_train_norm, y_train, X_val_norm, y_val, X_test_norm, y_test
    gc.collect()
    
    model = SourceApportionmentCNN(input_channels=INPUT_CHANNELS, output_channels=1, 
                                  target_height=TARGET_HEIGHT, target_width=TARGET_WIDTH)
    model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    num_epochs = 50
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    
    print(f"Starting training for {SOURCE_NAME} source...")
    for epoch in range(num_epochs):
        # Training
        model.train()
        epoch_train_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch_X, batch_y in train_pbar:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            
            if outputs.shape != batch_y.shape:
                outputs = nn.functional.interpolate(outputs, size=batch_y.shape[2:], mode='bilinear', align_corners=True)
            
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item() * batch_X.size(0)
            train_pbar.set_postfix({'Loss': f'{loss.item():.6f}'})
        
        # Validation
        model.eval()
        epoch_val_loss = 0.0
        all_preds = []
        all_targets = []
        
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
        with torch.no_grad():
            for batch_X, batch_y in val_pbar:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                
                if outputs.shape != batch_y.shape:
                    outputs = nn.functional.interpolate(outputs, size=batch_y.shape[2:], mode='bilinear', align_corners=True)
                
                loss = criterion(outputs, batch_y)
                epoch_val_loss += loss.item() * batch_X.size(0)
                
                all_preds.append(outputs.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())
                
                val_pbar.set_postfix({'Loss': f'{loss.item():.6f}'})
        
        avg_train_loss = epoch_train_loss / len(train_loader.dataset)
        avg_val_loss = epoch_val_loss / len(val_loader.dataset)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        val_metrics = calculate_metrics(all_preds, all_targets, prefix="VAL_")
        
        # Save the best model based on validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_metrics': val_metrics,
                'target_var': TARGET_VAR,
                'source_name': SOURCE_NAME,
                'emission_var': EMISSION_VAR
            }
            best_model_path = output_dir / f'best_{TARGET_VAR}_cnn.pth'
            torch.save(best_model_state, best_model_path)
            print(f"New best model saved with val_loss: {best_val_loss:.6f}")
        
        scheduler.step(avg_val_loss)
        
        del all_preds, all_targets
        gc.collect()
        
        print(f'Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {avg_train_loss:.6f}, '
              f'Val Loss: {avg_val_loss:.6f}, '
              f'Val R2: {val_metrics.get("VAL_R2", np.nan):.4f}, '
              f'Val RMSE: {val_metrics.get("VAL_RMSE", np.nan):.6f}, '
              f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
    
    final_model_state = {
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'target_var': TARGET_VAR,
        'source_name': SOURCE_NAME,
        'emission_var': EMISSION_VAR
    }
    final_model_path = output_dir / f'final_{TARGET_VAR}_cnn.pth'
    torch.save(final_model_state, final_model_path)
    
    loss_plot_path = output_dir / f'loss_curves_{TARGET_VAR}.png'
    plot_loss_curves(train_losses, val_losses, loss_plot_path)
    
    print(f"\nEvaluating best model on test set for {TARGET_VAR} source...")
    
    best_model = SourceApportionmentCNN(input_channels=INPUT_CHANNELS, output_channels=1, 
                                       target_height=TARGET_HEIGHT, target_width=TARGET_WIDTH)
    # Reload from disk to avoid using weights updated by later training.
    best_model_state = torch.load(best_model_path, map_location=device, weights_only=False)
    best_model.load_state_dict(best_model_state['model_state_dict'])
    best_model.to(device)
    
    test_metrics, test_predictions, test_targets = evaluate_on_test_set(
        best_model, test_loader, criterion, device, original_dims, normalization_params
    )
    
    test_metrics_df = pd.DataFrame([test_metrics])
    test_metrics_path = output_dir / f'test_metrics_{TARGET_VAR}.csv'
    test_metrics_df.to_csv(test_metrics_path, index=False)
    print(f"Test metrics saved to: {test_metrics_path}")
    print("\nTest Set Metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.6f}")
    
    test_predictions_path = output_dir / f'test_predictions_{TARGET_VAR}.nc'
    save_predictions_as_nc(
        predictions=test_predictions,
        original_dims=original_dims,
        normalization_params=normalization_params,
        output_path=test_predictions_path,
        sample_indices=test_indices  # Save only test predictions
    )
    
      
    print(f"\nTraining for {TARGET_VAR} source completed and models saved!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    train_history_path = output_dir / f'training_history_{TARGET_VAR}.pkl'
    with open(train_history_path, 'wb') as f:
        pickle.dump({
            'best_epoch': best_model_state['epoch'],
            'best_val_loss': best_model_state['val_loss'],
            'val_metrics': best_model_state.get('val_metrics', {}),
            'test_metrics': test_metrics,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'normalization_params': normalization_params,
            'target_var': TARGET_VAR,
            'source_name': SOURCE_NAME,
            'emission_var': EMISSION_VAR,
            'fold': fold,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'train_dates': train_dates,
            'val_dates': val_dates,
            'test_dates': test_dates.to_numpy(),
            'train_val_indices': train_val_indices,
            'test_indices': test_indices
        }, f)
    
    del model, best_model, train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    return best_model_state, test_metrics

def train_model():
    """Load data once and train 10 separate runs without using test results for selection or tuning."""
    X, y, original_dims = load_and_preprocess_data()
    folds, assignments = build_date_folds(original_dims)
    assignments.to_csv(output_dir / 'date_split.csv', index=False)
    summary = []
    for split in folds:
        fold = split['fold']
        train_indices = split['train_indices']
        val_indices = split['val_indices']
        test_indices = split['test_indices']
        train_val_indices = split['train_val_indices']
        train_dates = split['train_dates']
        val_dates = split['val_dates']
        test_dates = split['test_dates']
        best_state, test_metrics = train_one_fold(
            X, y, original_dims, fold, train_indices, val_indices,
            train_val_indices, test_indices, train_dates, val_dates,
            test_dates, output_dir / f'fold_{fold:02d}'
        )
        row = {
            'fold': fold, 'best_epoch': best_state['epoch'],
            'val_loss': best_state['val_loss'],
            'train_days': len(train_dates), 'val_days': len(val_dates),
            'test_days': len(test_dates),
            'train_samples': len(train_indices), 'val_samples': len(val_indices),
            'test_samples': len(test_indices),
            'train_dates': ','.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in train_dates),
            'val_dates': ','.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in val_dates),
            'test_dates': ','.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in test_dates),
            **best_state.get('val_metrics', {}), **test_metrics
        }
        summary.append(row)
        # Update the summary after each run.
        pd.DataFrame(summary).to_csv(output_dir / 'cv_summary.csv', index=False)
        del best_state
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary)
    metric_columns = [c for c in summary_df.columns if c.startswith(('VAL_', 'TEST_')) or c == 'val_loss']
    # Test dates overlap; report mean and sample standard deviation, not independent-run confidence intervals.
    stats = summary_df[metric_columns].agg(['mean', 'std']).T
    stats.index.name = 'metric'
    stats.to_csv(output_dir / 'cv_metrics_summary.csv')
    del X, y
    gc.collect()
    return summary_df


if __name__ == "__main__":
    cv_summary = train_model()
    print("\nTen circular-date runs completed successfully!")
    print(f"Target variable: {TARGET_VAR}; Source: {SOURCE_NAME}; Emission: {EMISSION_VAR}")
    print(f"All outputs saved to: {output_dir}")
    print(cv_summary[['fold', 'best_epoch', 'val_loss', 'TEST_R2', 'TEST_RMSE', 'TEST_IOA']].to_string(index=False))
