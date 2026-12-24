# -*- coding: utf-8 -*-
"""Out-of-period inference script using trained 10-fold CNN models.

Predicts hourly concentrations for UTC 2026-03-01 00:00 to 2026-03-13 23:00 (312 h).
Edit EMISSIONS and SOURCE_IDS below to select specific precursors or source groups.
Saves per-fold predictions and the 10-fold equal-weight ensemble mean in gridded
window format (without spatial stitching or PM2.5 summation).

Usage:
    python predict.py
"""
import os
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import ast
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xarray as xr

BASE_DIR = Path(__file__).resolve().parent
CAMX_DIR = BASE_DIR / 'Input/CAMX/202603'
MEIC_DIR = BASE_DIR / 'Input/MEIC/202603'
WRF_DIR = BASE_DIR / 'Input/WRF/202603'
OUTPUT_DIR = BASE_DIR / 'predict'

# ==================== Configuration ====================
EMISSIONS = ['NH3', 'SO2', 'NO', 'POC', 'PMOTHR', 'PEC', 'VOCs']
SOURCE_IDS = list(range(1, 22))
BATCH_SIZE = 32
TIME_BLOCK = 24
OVERWRITE = False   # False: reuse cached predictions matching the signature; True: recompute
CHECK_ONLY = False  # True: validate inputs and checkpoints only without running inference

START_UTC = np.datetime64('2026-03-01T00:00:00', 'ns')
END_UTC = np.datetime64('2026-03-13T23:00:00', 'ns')
EXPECTED_TIMES = np.arange(START_UTC, END_UTC + np.timedelta64(1, 'h'), np.timedelta64(1, 'h'))
MET_VARIABLES = ['PBLH', 'PSFC', 'RAIN', 'RH', 'T2', 'WD', 'WS']
EMISSION_MAP = {'NH3': 'PN4', 'SO2': 'PS4', 'NO': 'PN3', 'POC': 'HOA',
                'PMOTHR': 'PMOTH', 'PEC': 'PEC', 'VOCs': 'SOA'}
SOURCE_MAP = {
    1: ('FERTILIZER', 1), 2: ('LIVESTOCK', 1),
    3: ('RESIDENTIAL_BIOFUEL_COMBUSTION', 2), 4: ('RESIDENTIAL_COAL_COMBUSTION', 2),
    5: ('DOMESTICE_SOLVENT_USE', 2), 6: ('OTHER_RESIDENTIAL', 2),
    7: ('GASOLINE_VEHICLE', 3), 8: ('DIESEL_VEHICLE', 3),
    9: ('MOTORCYCLE', 3), 10: ('OFF_ROAD_MOBILE_SOURCE', 3),
    11: ('ARCHITECTURE_PAINT_USE', 4), 12: ('CEMENT', 4), 13: ('OIL_AND_GAS', 4),
    14: ('PRINTING', 4), 15: ('COKING', 4), 16: ('INDUSTRY_PAINT_USE', 4),
    17: ('IRON_AND_STEEL', 4), 18: ('OTHER_INDUSTRIES', 4), 19: ('PETROCHEMICAL', 4),
    20: ('HEATING', 4), 21: ('INDUSTRIAL_BOILER', 4),
}
INPUT_CHANNELS, TARGET_HEIGHT, TARGET_WIDTH = 9, 50, 50
DIMS = ('time', 'window_row', 'window_col', 'win_row', 'win_col')
SCRIPT_VERSION = '202603_prediction_v1'


class SourceApportionmentCNN(nn.Module):
    def __init__(self, input_channels=INPUT_CHANNELS, output_channels=1,
                 target_height=TARGET_HEIGHT, target_width=TARGET_WIDTH):
        super(SourceApportionmentCNN, self).__init__()
        self.target_height = target_height
        self.target_width = target_width

        # Encoder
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

        # Decoder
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


def load_configuration(train_dir, emission, group):
    prefix = EMISSION_MAP[emission]
    source, parent = SOURCE_MAP[group]
    config = dict(TARGET_VAR=f'{prefix}_G{group}', PSAT_VAR=f'{prefix}_G{parent}',
                  SOURCE_NAME=source, EMISSION_VAR=emission,
                  MET_VARIABLES=MET_VARIABLES, INPUT_CHANNELS=9,
                  TARGET_HEIGHT=50, TARGET_WIDTH=50)
    training_script = train_dir / 'train.py'
    model_type = SourceApportionmentCNN
    if training_script.is_file():
        text = training_script.read_text(encoding='utf-8')
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in config:
                        config[target.id] = ast.literal_eval(node.value)
        if config['TARGET_VAR'] != f'{prefix}_G{group}' or config['EMISSION_VAR'] != emission:
            raise ValueError(f'Configuration in {training_script} does not match directory')
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SourceApportionmentCNN']
        if len(classes) != 1:
            raise ValueError(f'{training_script} must define a single SourceApportionmentCNN class')
        namespace = dict(nn=nn, torch=torch, INPUT_CHANNELS=config['INPUT_CHANNELS'],
                         TARGET_HEIGHT=config['TARGET_HEIGHT'], TARGET_WIDTH=config['TARGET_WIDTH'])
        exec(compile(ast.Module(body=classes, type_ignores=[]), str(training_script), 'exec'), namespace)
        model_type = namespace['SourceApportionmentCNN']
    if config['INPUT_CHANNELS'] != 9 or len(config['MET_VARIABLES']) != 7:
        raise ValueError('Expected 9 input channels: 1 PSAT, 1 emission, and 7 meteorological variables')
    if (config['TARGET_HEIGHT'], config['TARGET_WIDTH']) != (50, 50):
        raise ValueError('Expected 50x50 input window size')
    return config, model_type, training_script


def time_index(ds, label):
    """Resolve time indices aligned to EXPECTED_TIMES (preferring UTC timestamps;
    integer hour indices 0..311 or 1..312 are mapped to START_UTC..END_UTC)."""
    coord = ds.coords.get('time_utc', ds.coords.get('time'))
    if coord is None:
        raise ValueError(f'{label}: missing time/time_utc coordinate')
    values = np.asarray(coord.values)
    if values.ndim != 1:
        raise ValueError(f'{label}: time coordinate must be 1D')
    if np.issubdtype(values.dtype, np.datetime64):
        times = values.astype('datetime64[ns]')
    elif np.issubdtype(values.dtype, np.number):
        if len(values) != len(EXPECTED_TIMES):
            raise ValueError(f'{label}: numeric time length ({len(values)}) does not match 312 hours')
        if not (np.array_equal(values, np.arange(312)) or np.array_equal(values, np.arange(1, 313))):
            raise ValueError(f'{label}: unrecognized numeric time index origin')
        print(f'  {label}: mapping first numeric time index to UTC 2026-03-01 00:00', flush=True)
        times = EXPECTED_TIMES.copy()
    else:
        raise ValueError(f'{label}: unsupported time dtype {values.dtype}')
    if np.isnat(times).any() or np.any(np.diff(times) != np.timedelta64(1, 'h')):
        raise ValueError(f'{label}: time axis has missing, duplicate, or non-hourly steps')
    positions = pd.Index(times).get_indexer(EXPECTED_TIMES)
    if np.any(positions < 0):
        missing = EXPECTED_TIMES[positions < 0]
        raise ValueError(f'{label}: missing {len(missing)} UTC hours (e.g., {missing[:6]})')
    return positions


def canonical_variable(ds, variable, label):
    if variable not in ds:
        raise ValueError(f'{label}: missing variable {variable}')
    da = ds[variable]
    row = next((n for n in ('win_row', 'window_y', 'row') if n in da.dims), None)
    col = next((n for n in ('win_col', 'window_x', 'col') if n in da.dims), None)
    if row is None or col is None or set(da.dims) != {'time', 'window_row', 'window_col', row, col}:
        raise ValueError(f'{label}: unexpected dimensions {da.dims}')
    da = da.transpose('time', 'window_row', 'window_col', row, col)
    if da.shape[1:] != (4, 4, 50, 50):
        raise ValueError(f'{label}: expected 4x4 windows of 50x50, got {da.shape}')
    return da


def get_inputs(stack, config):
    suffix = '_3D' if config['SOURCE_NAME'] in ('HEATING', 'INDUSTRIAL_BOILER', 'POWER', 'INDUSTRY') else ''
    files = [(CAMX_DIR / f"CN03km_{config['PSAT_VAR']}_rowcol_202603.nc", config['PSAT_VAR'])]
    files.append((MEIC_DIR / f"MEIC202603_{config['EMISSION_VAR']}_{config['SOURCE_NAME']}_rowcol{suffix}.nc", config['EMISSION_VAR']))
    files += [(WRF_DIR / f'CN03_WRF_{v}_202603.nc', v) for v in config['MET_VARIABLES']]
    channels = []
    starts = None
    units = []
    for path, name in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        ds = stack.enter_context(xr.open_dataset(path, decode_times=True, mask_and_scale=True))
        label = path.name
        positions = time_index(ds, label)
        da = canonical_variable(ds, name, label)
        channels.append((da, positions))
        units.append(str(da.attrs.get('units', ds.attrs.get('data_units', 'unknown'))))
        if starts is None:
            if 'window_start_row' not in ds or 'window_start_col' not in ds:
                raise ValueError('CAMx file is missing window_start_row/window_start_col')
            starts = (np.asarray(ds.window_start_row.values), np.asarray(ds.window_start_col.values))
            expected_r, expected_c = np.meshgrid([2, 51, 100, 149], [2, 52, 102, 152], indexing='ij')
            if not np.array_equal(starts[0], expected_r) or not np.array_equal(starts[1], expected_c):
                raise ValueError('CAMx window start indices do not match training 4x4 grid')
        elif 'window_start_row' in ds and 'window_start_col' in ds:
            if not np.array_equal(ds.window_start_row.values, starts[0]) or not np.array_equal(ds.window_start_col.values, starts[1]):
                raise ValueError(f'{label}: window start indices do not match CAMx')
    return channels, starts, files, units


def read_block(channels, begin, end):
    x = np.empty(((end - begin) * 16, 9, 50, 50), dtype=np.float64)
    for ch, (da, positions) in enumerate(channels):
        values = np.asarray(da.isel(time=positions[begin:end]).values, dtype=np.float64)
        if np.isinf(values).any():
            raise ValueError(f'Input channel {ch} contains infinite values')
        count = int(np.isnan(values).sum())
        if count:
            print(f'  Channel {ch}: replaced {count} NaN values with 0.0', flush=True)
        x[:, ch] = np.nan_to_num(values, nan=0.0).reshape(-1, 50, 50)
    return x


def read_norm(path):
    with path.open('rb') as f:
        params = pickle.load(f)
    result = []
    for ch in range(9):
        mean = float(params[f'channel_{ch}_mean'])
        std = float(params[f'channel_{ch}_std'])
        if not np.isfinite(mean) or not np.isfinite(std) or std < 0:
            raise ValueError(f'{path}: invalid normalization stats for channel {ch}')
        result.append((mean, std))
    return result


def normalize_block(x, norms):
    for ch, (mean, std) in enumerate(norms):
        x[:, ch] -= mean
        if std > 0:
            x[:, ch] /= std
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite values detected after normalization')
    return x


def file_signature(paths, config):
    records = []
    for p in paths:
        st = p.stat()
        records.append((str(p.resolve()), st.st_size, st.st_mtime_ns))
    payload = {'version': SCRIPT_VERSION, 'config': config, 'files': records,
               'start': str(START_UTC), 'end': str(END_UTC)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cached_prediction(path, var, signature):
    with xr.open_dataset(path) as ds:
        if ds.attrs.get('prediction_signature') != signature:
            raise ValueError(f'{path}: signature mismatch; set OVERWRITE=True to recompute')
        if not np.array_equal(ds.time.values.astype('datetime64[ns]'), EXPECTED_TIMES):
            raise ValueError(f'{path}: cached time axis mismatch')
        a = np.asarray(ds[var].transpose(*DIMS).values, dtype=np.float32)
        if a.shape != (312, 4, 4, 50, 50) or not np.isfinite(a).all():
            raise ValueError(f'{path}: invalid cached prediction shape or values')
    return a


def save_prediction(path, data, starts, config, signature, units, fold):
    attrs = {'description': 'Out-of-period CNN prediction; every fold predicts all 312 UTC hours',
             'source_name': config['SOURCE_NAME'], 'emission_var': config['EMISSION_VAR'],
             'psat_var': config['PSAT_VAR'], 'prediction_signature': signature,
             'channel_order': json.dumps([config['PSAT_VAR'], config['EMISSION_VAR']] + config['MET_VARIABLES']),
             'input_units': json.dumps(units), 'timezone': 'UTC',
             'fold': fold, 'fold_count': 10 if fold == 'mean' else 1,
             'averaging': 'equal weight over the ten model predictions' if fold == 'mean' else 'single model'}
    ds = xr.Dataset({config['TARGET_VAR']: (DIMS, data, {'units': 'ug/m3'}),
                     'window_start_row': (('window_row', 'window_col'), starts[0], {'index_base': 1}),
                     'window_start_col': (('window_row', 'window_col'), starts[1], {'index_base': 1})},
                    coords={'time': EXPECTED_TIMES, 'time_utc': ('time', EXPECTED_TIMES),
                            'window_row': np.arange(4), 'window_col': np.arange(4),
                            'win_row': np.arange(50), 'win_col': np.arange(50)}, attrs=attrs)
    ds.time.attrs['timezone'] = 'UTC'
    ds.time_utc.attrs['timezone'] = 'UTC'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        ds.to_netcdf(temporary, engine='netcdf4', encoding={config['TARGET_VAR']: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
        temporary.replace(path)
    finally:
        ds.close()
        if temporary.exists():
            temporary.unlink()


def predict_job(emission, group, device):
    train_dir = BASE_DIR / emission / f'CNN_G{group}'
    config, model_type, training_script = load_configuration(train_dir, emission, group)
    var = config['TARGET_VAR']
    folds = []
    for fold in range(1, 11):
        directory = train_dir / 'train_output' / f'fold_{fold:02d}'
        weight = directory / f'best_{var}_cnn.pth'
        norm = directory / f'normalization_params_{var}.pkl'
        if not weight.is_file() or not norm.is_file():
            return 'SKIP_MISSING_MODEL', f'Missing fold files: {weight} or {norm}'
        folds.append((fold, weight, norm))
    with ExitStack() as stack:
        channels, starts, files, units = get_inputs(stack, config)
        norms = [read_norm(norm) for _, _, norm in folds]
        print(f'  {var}: 312 h, 4x4 windows of 50x50; input units={units}', flush=True)
        if CHECK_ONLY:
            read_block(channels, 0, 1)
            return 'CHECK_OK', 'Inputs, time axis, windows, checkpoints, and normalization verified'
        total = np.zeros((312, 4, 4, 50, 50), dtype=np.float64)
        all_signatures = []
        for (fold, weight, norm), normalization in zip(folds, norms):
            fingerprint_paths = [p for p, _ in files] + [weight, norm]
            if training_script.is_file():
                fingerprint_paths.append(training_script)
            signature = file_signature(fingerprint_paths, config)
            all_signatures.append(signature)
            destination = OUTPUT_DIR / emission / var / f'fold_{fold:02d}' / f'predictions_{var}_20260301_0313_UTC.nc'
            if destination.is_file() and not OVERWRITE:
                prediction = cached_prediction(destination, var, signature)
                print(f'  fold_{fold:02d}: reused cached prediction', flush=True)
            else:
                model = model_type(input_channels=9, output_channels=1, target_height=50, target_width=50).to(device)
                # Fallback for older PyTorch versions without the weights_only argument
                try:
                    checkpoint = torch.load(weight, map_location='cpu', weights_only=False)
                except TypeError:
                    checkpoint = torch.load(weight, map_location='cpu')
                for field, expected in [('target_var', var), ('source_name', config['SOURCE_NAME']), ('emission_var', emission)]:
                    if field in checkpoint and checkpoint[field] != expected:
                        raise ValueError(f'{weight}: metadata mismatch for {field}')
                model.load_state_dict(checkpoint['model_state_dict'], strict=True)
                del checkpoint
                model.eval()
                prediction = np.empty((312, 4, 4, 50, 50), dtype=np.float32)
                with torch.inference_mode():
                    for begin in range(0, 312, TIME_BLOCK):
                        end = min(begin + TIME_BLOCK, 312)
                        x = normalize_block(read_block(channels, begin, end), normalization)
                        output = prediction[begin:end].reshape(-1, 50, 50)
                        for b in range(0, len(x), BATCH_SIZE):
                            tensor = torch.from_numpy(x[b:b + BATCH_SIZE]).to(device)
                            values = model(tensor).detach().cpu().numpy()
                            if values.shape != (len(tensor), 1, 50, 50) or not np.isfinite(values).all():
                                raise ValueError(f'{var} fold {fold}: invalid model output')
                            output[b:b + len(tensor)] = values[:, 0]
                        del x
                save_prediction(destination, prediction, starts, config, signature, units, str(fold))
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                print(f'  fold_{fold:02d}: saved {destination}', flush=True)
            total += prediction
            del prediction
        mean = (total / 10.0).astype(np.float32)
        mean_signature = hashlib.sha256(''.join(all_signatures).encode()).hexdigest()
        destination = OUTPUT_DIR / emission / var / f'predictions_{var}_cv10_mean_20260301_0313_UTC.nc'
        if destination.exists() and not OVERWRITE:
            cached_prediction(destination, var, mean_signature)
        else:
            save_prediction(destination, mean, starts, config, mean_signature, units, 'mean')
        print(f'  10-fold mean saved: {destination}', flush=True)
    return 'OK', str(destination)


def main():
    if BATCH_SIZE < 1 or TIME_BLOCK < 1:
        raise ValueError('BATCH_SIZE and TIME_BLOCK must be positive')
    if not EMISSIONS or any(e not in EMISSION_MAP for e in EMISSIONS):
        raise ValueError('EMISSIONS is empty or contains unknown species')
    if not SOURCE_IDS or any(g not in SOURCE_MAP for g in SOURCE_IDS):
        raise ValueError('SOURCE_IDS must contain valid source IDs in 1..21')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device={device}; Period: UTC {START_UTC} to {END_UTC} (312 hours)', flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    report = OUTPUT_DIR / ('check_summary_202603.csv' if CHECK_ONLY else 'prediction_summary_202603.csv')
    for emission in EMISSIONS:
        for group in SOURCE_IDS:
            print(f'\nProcessing {emission}/CNN_G{group}', flush=True)
            try:
                status, message = predict_job(emission, group, device)
            except Exception as error:
                status, message = 'ERROR', str(error)
                import traceback
                traceback.print_exc()
            print(f'[{status}] {message}', flush=True)
            rows.append(dict(emission=emission, source=group, status=status, message=message))
            pd.DataFrame(rows).to_csv(report, index=False, encoding='utf-8-sig')
            gc.collect()
    print(f'\nSummary saved to: {report}\n{pd.Series([r["status"] for r in rows]).value_counts().to_string()}', flush=True)
    return 1 if any(r['status'] == 'ERROR' for r in rows) or not any(r['status'] in ('OK', 'CHECK_OK') for r in rows) else 0


if __name__ == '__main__':
    sys.exit(main())
