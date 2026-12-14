"""Train and evaluate the modular models proposed in the AURA-EV paper."""

from __future__ import annotations

import io
import json
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from stable_baselines3 import DQN
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.can_ids import CAN_CLASSES, CAN_FEATURES, load_can_capture  # noqa: E402
from app.charging import EVChargingEnv, constrain_charging_action  # noqa: E402
from app.config import MODEL_DIR  # noqa: E402
from app.ml import (  # noqa: E402
    AuraModels,
    CausalLSTM,
    ConvBiLSTM,
    FEATURES,
    SEQ_LEN,
    TelemetryAutoencoder,
    kalman_smooth,
)
from app.reasoning import cross_domain_reasoning  # noqa: E402

DATA_ARCHIVE = ROOT / "services" / "api" / "data" / "eviot-predictivemaint-dataset.zip"
DATASET_CSV = "EV_Predictive_Maintenance_Dataset_15min.csv"
CHARGING_CSV = ROOT / "services" / "api" / "data" / "charging-patterns" / "ev_charging_patterns.csv"
CAN_DIR = ROOT / "services" / "api" / "data" / "car-hacking"
MAX_ROWS = 25000


def load_dataset() -> pd.DataFrame:
    if not DATA_ARCHIVE.exists():
        raise FileNotFoundError(f"Kaggle dataset archive missing: {DATA_ARCHIVE}")
    with zipfile.ZipFile(DATA_ARCHIVE) as archive:
        frame = pd.read_csv(archive.open(DATASET_CSV))
    frame = frame.rename(columns={
        "Battery_Voltage": "pack_voltage", "Battery_Current": "pack_current",
        "SoC": "soc_fraction", "SoH": "battery_soh",
        "Battery_Temperature": "cell_temp_max", "Motor_Temperature": "motor_temp",
        "Motor_Vibration": "motor_vibration", "Power_Consumption": "power_consumption",
        "Driving_Speed": "speed_kmh", "Component_Health_Score": "component_health",
        "Failure_Probability": "failure_label", "RUL": "rul_score",
    })
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    elapsed_seconds = frame["Timestamp"].diff().dt.total_seconds().replace(0, np.nan)
    frame["acceleration_mps2"] = (
        (frame["speed_kmh"].diff() / 3.6 / elapsed_seconds)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    if len(frame) > MAX_ROWS:
        frame = frame.iloc[np.linspace(0, len(frame) - 1, MAX_ROWS, dtype=int)].reset_index(drop=True)
    frame["soc_reported"] = frame["soc_fraction"] * 100.0
    return frame


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = np.abs(actual - predicted)
    return {
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
        "max_error": round(float(np.max(errors)), 4),
    }


def classification_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "precision": round(float(precision_score(actual, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(actual, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(actual, predicted, zero_division=0)), 4),
        "false_positive_rate": round(float(((predicted == 1) & (actual == 0)).sum() / max((actual == 0).sum(), 1)), 4),
    }


def _model_size_kb(module: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return round(len(buf.getvalue()) / 1024.0, 2)


def _benchmark_torch_latency(module: nn.Module, sample: torch.Tensor, runs: int = 80) -> tuple[float, float]:
    with torch.inference_mode():
        for _ in range(10):
            module(sample)
        timings = []
        for _ in range(runs):
            t0 = time.perf_counter()
            module(sample)
            timings.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.percentile(timings, 50)), 3), round(float(np.percentile(timings, 95)), 3)


def train_sequence(frame: pd.DataFrame, raw: np.ndarray) -> dict:
    start = time.perf_counter()
    # Chronological 68% train / 12% conformal calibration / 20% test split
    fit_row = int(len(frame) * 0.68)
    split_row = int(len(frame) * 0.80)
    mean = raw[:split_row].mean(axis=0).astype(np.float32)
    scale = np.maximum(raw[:split_row].std(axis=0), 1e-5).astype(np.float32)
    normalized = kalman_smooth(((raw - mean) / scale).astype(np.float32))

    soc_target = frame["soc_fraction"].to_numpy(dtype=np.float32)
    speed = frame["speed_kmh"].to_numpy(dtype=np.float32)
    power = np.maximum(frame["power_consumption"].to_numpy(dtype=np.float32), 5.0)
    soh = frame["battery_soh"].to_numpy(dtype=np.float32)
    range_proxy = np.clip(soc_target * soh * 75.0 / power * np.maximum(speed, 30.0), 0.0, 650.0).astype(np.float32)

    fit_sequences = np.lib.stride_tricks.sliding_window_view(
        normalized[:fit_row], SEQ_LEN, axis=0,
    ).transpose(0, 2, 1).copy()
    cal_history = normalized[fit_row - SEQ_LEN + 1:split_row]
    cal_sequences = np.lib.stride_tricks.sliding_window_view(
        cal_history, SEQ_LEN, axis=0,
    ).transpose(0, 2, 1).copy()
    test_history = normalized[split_row - SEQ_LEN + 1:]
    test_sequences = np.lib.stride_tricks.sliding_window_view(
        test_history, SEQ_LEN, axis=0,
    ).transpose(0, 2, 1).copy()

    fit_indices = np.arange(SEQ_LEN - 1, fit_row)
    cal_indices = np.arange(fit_row, split_row)
    test_indices = np.arange(split_row, len(frame))
    if len(test_sequences) != len(test_indices) or len(cal_sequences) != len(cal_indices):
        raise ValueError("Chronological sequence split did not align with targets")

    rng = np.random.default_rng(19)
    soc_index = FEATURES.index("soc_reported")
    fit_sequences[:, :, soc_index] += rng.normal(0.0, 0.07, size=fit_sequences[:, :, soc_index].shape).astype(np.float32)
    cal_sequences[:, :, soc_index] += rng.normal(0.0, 0.07, size=cal_sequences[:, :, soc_index].shape).astype(np.float32)
    test_sequences[:, :, soc_index] += rng.normal(0.0, 0.07, size=test_sequences[:, :, soc_index].shape).astype(np.float32)

    tx = torch.from_numpy(fit_sequences)
    ty = torch.from_numpy(np.column_stack([soc_target[fit_indices], range_proxy[fit_indices] / 350.0]).astype(np.float32))
    cx = torch.from_numpy(cal_sequences)
    cy = np.column_stack([soc_target[cal_indices], range_proxy[cal_indices]])
    vx = torch.from_numpy(test_sequences)
    vy = np.column_stack([soc_target[test_indices], range_proxy[test_indices]])

    loader = DataLoader(TensorDataset(tx, ty), batch_size=512, shuffle=True)
    model = ConvBiLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.SmoothL1Loss()
    for epoch in range(6):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = loss_fn(prediction, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"[train] ConvBiLSTM epoch {epoch + 1} complete")

    # Strictly causal LSTM baseline (Table VI comparison)
    causal_model = CausalLSTM()
    causal_opt = torch.optim.Adam(causal_model.parameters(), lr=0.001)
    for _epoch in range(6):
        causal_model.train()
        for batch_x, batch_y in loader:
            causal_opt.zero_grad(set_to_none=True)
            loss = loss_fn(causal_model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(causal_model.parameters(), 1.0)
            causal_opt.step()

    # Windowed LSTM Autoencoder for sequence anomaly detection (Paper Sec. XI.B)
    ae_model = TelemetryAutoencoder()
    ae_opt = torch.optim.Adam(ae_model.parameters(), lr=0.002)
    ae_loss_fn = nn.MSELoss()
    for _epoch in range(5):
        ae_model.train()
        for batch_x, _ in loader:
            ae_opt.zero_grad(set_to_none=True)
            loss = ae_loss_fn(ae_model(batch_x), batch_x)
            loss.backward()
            ae_opt.step()

    model.eval()
    causal_model.eval()
    ae_model.eval()
    with torch.inference_mode():
        cal_pred = model(cx).numpy()
        predicted = model(vx).numpy()
        causal_pred = causal_model(vx).numpy()
        cal_ae_err = torch.mean((ae_model(cx) - cx) ** 2, dim=(1, 2)).numpy()
        test_ae_err = torch.mean((ae_model(vx) - vx) ** 2, dim=(1, 2)).numpy()

    ae_threshold = float(np.percentile(cal_ae_err, 96))

    # Split Conformal Prediction (alpha = 0.10 -> 90% empirical coverage target)
    cal_soc_err = np.abs(cy[:, 0] * 100.0 - np.clip(cal_pred[:, 0], 0, 1) * 100.0)
    cal_rng_err = np.abs(cy[:, 1] - np.clip(cal_pred[:, 1] * 350.0, 0, 650.0))
    n_cal = len(cal_soc_err)
    q_level = min(1.0, np.ceil((n_cal + 1) * 0.90) / n_cal)
    q_soc_pp = float(np.quantile(cal_soc_err, q_level, method="higher"))
    q_range_km = float(np.quantile(cal_rng_err, q_level, method="higher"))

    test_soc_true = vy[:, 0] * 100.0
    test_soc_pred = np.clip(predicted[:, 0], 0, 1) * 100.0
    test_rng_true = vy[:, 1]
    test_rng_pred = np.clip(predicted[:, 1] * 350.0, 0, 650.0)
    soc_cov_90 = float(np.mean(np.abs(test_soc_true - test_soc_pred) <= q_soc_pp))
    rng_cov_90 = float(np.mean(np.abs(test_rng_true - test_rng_pred) <= q_range_km))

    # Dynamic INT8 quantization benchmark (Paper Eq. 11: delta P = P_orig - P_opt)
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model, {nn.LSTM, nn.Linear}, dtype=torch.qint8,
    )
    quantized_model.eval()
    with torch.inference_mode():
        q_predicted = quantized_model(vx).numpy()
    q_soc_pred = np.clip(q_predicted[:, 0], 0, 1) * 100.0
    fp32_mae = float(mean_absolute_error(test_soc_true, test_soc_pred))
    int8_mae = float(mean_absolute_error(test_soc_true, q_soc_pred))
    sample_x = vx[:1]
    fp32_p50, fp32_p95 = _benchmark_torch_latency(model, sample_x)
    int8_p50, int8_p95 = _benchmark_torch_latency(quantized_model, sample_x)
    fp32_kb = _model_size_kb(model)
    int8_kb = _model_size_kb(quantized_model)

    noisy_soc = np.clip(test_sequences[:, -1, soc_index] * scale[soc_index] + mean[soc_index], 0, 1)
    return {
        "model": model,
        "autoencoder": ae_model,
        "quantized_model": quantized_model,
        "test_ae_anomaly": (test_ae_err > ae_threshold).astype(int),
        "normalization": {
            "mean": mean,
            "scale": scale,
            "conformal_q_soc_pp": round(q_soc_pp, 3),
            "conformal_q_range_km": round(q_range_km, 2),
            "conformal_coverage_soc": round(soc_cov_90, 4),
            "conformal_coverage_range": round(rng_cov_90, 4),
            "ae_threshold": round(ae_threshold, 5),
        },
        "metrics": {
            "soc": regression_metrics(test_soc_true, test_soc_pred),
            "soc_causal_lstm_baseline": regression_metrics(test_soc_true, np.clip(causal_pred[:, 0], 0, 1) * 100.0),
            "soc_noisy_sensor_baseline": regression_metrics(test_soc_true, noisy_soc * 100.0),
            "range_proxy": regression_metrics(test_rng_true, test_rng_pred),
            "range_causal_lstm_baseline": regression_metrics(test_rng_true, np.clip(causal_pred[:, 1] * 350.0, 0, 650.0)),
            "conformal_90_interval": {
                "soc_half_width_pp": round(q_soc_pp, 3),
                "soc_empirical_coverage": round(soc_cov_90, 4),
                "range_half_width_km": round(q_range_km, 2),
                "range_empirical_coverage": round(rng_cov_90, 4),
            },
            "edge_quantization_benchmark": {
                "fp32_size_kb": fp32_kb,
                "int8_size_kb": int8_kb,
                "size_reduction_pct": round((1.0 - int8_kb / max(fp32_kb, 1e-5)) * 100.0, 1),
                "fp32_p50_ms": fp32_p50,
                "int8_p50_ms": int8_p50,
                "fp32_p95_ms": fp32_p95,
                "int8_p95_ms": int8_p95,
                "fp32_soc_mae_pp": round(fp32_mae, 4),
                "int8_soc_mae_pp": round(int8_mae, 4),
                "delta_p_mae_pp": round(fp32_mae - int8_mae, 4),
            },
            "range_target_note": "Derived from SoC x SoH x 75 kWh and reported power/speed; source has no measured range label.",
            "train_windows": int(len(ty)),
            "calibration_windows": int(n_cal),
            "test_windows": int(len(vy)),
            "split_note": "Chronological 68/12/20 split (train / conformal calibration / test); zero test target leakage.",
            "training_seconds": round(time.perf_counter() - start, 3),
        },
    }


def train_charging_policy() -> tuple[DQN, dict]:
    env = EVChargingEnv(seed=17)
    model = DQN(
        "MlpPolicy", env, learning_rate=0.0005, buffer_size=12000,
        learning_starts=800, batch_size=64, gamma=0.98,
        exploration_fraction=0.45, target_update_interval=250,
        verbose=0, seed=17, device="cpu",
    )
    start = time.perf_counter()
    model.learn(total_timesteps=35000, progress_bar=False)
    policy_eval = {"cost": [], "peak_load": [], "constraint_violations": [], "degradation_proxy": [], "target_met": []}
    raw_eval = {"cost": [], "degradation_proxy": [], "target_met": []}
    baseline_eval = {"cost": [], "peak_load": [], "constraint_violations": [], "degradation_proxy": [], "target_met": []}
    eval_env = EVChargingEnv(seed=97)
    for episode in range(100):
        state, _ = eval_env.reset(seed=episode + 500)
        done = False
        while not done:
            action, _ = model.predict(state, deterministic=True)
            state, _, terminated, truncated, raw_info = eval_env.step(int(action))
            done = terminated or truncated
        for key in raw_eval:
            raw_eval[key].append(raw_info[key])

        state, _ = eval_env.reset(seed=episode + 500)
        done = False
        while not done:
            proposed, _ = model.predict(state, deterministic=True)
            action = constrain_charging_action(int(proposed), state)
            state, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        for key in policy_eval:
            policy_eval[key].append(info[key])

        state, _ = eval_env.reset(seed=episode + 500)
        done = False
        while not done:
            soc, price, load, renewable, _hour, target = state
            action = 0 if soc >= target else (2 if price < 0.42 and load < 0.75 and renewable > 0.2 else 1)
            state, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        for key in baseline_eval:
            baseline_eval[key].append(info[key])

    metrics = {
        "episodes": 100,
        "dqn_mean_cost": round(float(np.mean(policy_eval["cost"])), 4),
        "raw_dqn_mean_cost": round(float(np.mean(raw_eval["cost"])), 4),
        "raw_dqn_target_completion_rate": round(float(np.mean(raw_eval["target_met"])), 4),
        "raw_dqn_mean_degradation": round(float(np.mean(raw_eval["degradation_proxy"])), 4),
        "rule_baseline_mean_cost": round(float(np.mean(baseline_eval["cost"])), 4),
        "dqn_mean_peak_load": round(float(np.mean(policy_eval["peak_load"])), 4),
        "rule_baseline_mean_peak_load": round(float(np.mean(baseline_eval["peak_load"])), 4),
        "dqn_mean_constraint_violations": round(float(np.mean(policy_eval["constraint_violations"])), 4),
        "rule_baseline_mean_constraint_violations": round(float(np.mean(baseline_eval["constraint_violations"])), 4),
        "dqn_mean_degradation": round(float(np.mean(policy_eval["degradation_proxy"])), 4),
        "rule_baseline_mean_degradation": round(float(np.mean(baseline_eval["degradation_proxy"])), 4),
        "dqn_target_completion_rate": round(float(np.mean(policy_eval["target_met"])), 4),
        "rule_baseline_target_completion_rate": round(float(np.mean(baseline_eval["target_met"])), 4),
        "training_seconds": round(time.perf_counter() - start, 3),
        "environment_note": "Degradation-aware reward shaping + target/peak safety shield in 15-min synthetic EVChargingEnv.",
    }
    return model, metrics


def train_charging_forecasters() -> tuple[object, dict]:
    if not CHARGING_CSV.exists():
        raise FileNotFoundError(f"Kaggle charging dataset missing: {CHARGING_CSV}; run `npm run data` first")
    frame = pd.read_csv(CHARGING_CSV)
    frame["Charging Start Time"] = pd.to_datetime(frame["Charging Start Time"], errors="coerce")
    numeric = [
        "Battery Capacity (kWh)", "Charging Rate (kW)", "State of Charge (Start %)",
        "State of Charge (End %)", "Temperature (°C)", "Vehicle Age (years)",
        "Distance Driven (since last charge) (km)",
    ]
    categorical = ["Vehicle Model", "Charger Type", "User Type"]
    targets = ["Energy Consumed (kWh)", "Charging Duration (hours)"]
    frame = frame.dropna(subset=["Charging Start Time", *numeric, *categorical, *targets]).sort_values("Charging Start Time")
    split = int(len(frame) * 0.8)
    train, test = frame.iloc[:split], frame.iloc[split:]
    transformer = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ])
    model = make_pipeline(transformer, RandomForestRegressor(
        n_estimators=160, min_samples_leaf=2, max_features=0.9, random_state=23, n_jobs=2,
    ))
    model.fit(train[numeric + categorical], train[targets])
    predicted = model.predict(test[numeric + categorical])
    metrics = {}
    for index, target in enumerate(targets):
        metrics[target] = {
            **regression_metrics(test[target].to_numpy(), predicted[:, index]),
            "r2": round(float(r2_score(test[target], predicted[:, index])), 4),
        }
    metrics.update({
        "dataset": "Electric Vehicle Charging Patterns, Kaggle, Apache-2.0",
        "rows": int(len(frame)), "train_rows": int(len(train)), "test_rows": int(len(test)),
        "split": "Chronological 80/20 holdout by charging start time.",
        "features": numeric + categorical,
        "targets": targets,
        "source_note": "Kaggle session dataset; forecasts are correlational estimates and not charger commands.",
    })
    return {
        "model": model,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "targets": targets,
    }, metrics


def _extract_test_can_demo_window(path: Path, class_name: str, count: int = 100) -> list[dict]:
    """Read 100 held-out frames from the last 15% test slice of a HCRL capture."""
    frames: list[dict] = []
    if path.suffix.lower() == ".txt":
        size = path.stat().st_size
        offset = max(0, int(size * 0.90))
        pattern = re.compile(r"Timestamp:\s*([0-9.]+)\s+ID:\s*([0-9a-fA-F]+)\s+[0-9a-fA-F]{3}\s+DLC:\s*(\d+)\s*(.*)")
        with path.open("r", encoding="utf-8", errors="replace") as source:
            source.seek(offset)
            source.readline()
            for line in source:
                m = pattern.search(line)
                if not m:
                    continue
                ts, can_id, dlc, data = m.groups()
                vals = re.findall(r"[0-9a-fA-F]{1,2}", data)[:8]
                frames.append({"timestamp": float(ts), "can_id": can_id, "dlc": int(dlc), "data": vals})
                if len(frames) >= count:
                    break
        return frames

    # Locate lines in the held-out last 15% of injected Flag=T rows for this capture
    t_lines: list[int] = []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for idx, line in enumerate(source):
            if line.rstrip().endswith(",T"):
                t_lines.append(idx)
    if not t_lines:
        return []
    target_start_line = t_lines[int(len(t_lines) * 0.90)]
    window_buf: list[dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for idx, line in enumerate(source):
            if idx < max(0, target_start_line - 20):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                ts = float(parts[0])
                dlc = max(0, min(8, int(float(parts[2]))))
            except ValueError:
                continue
            data_bytes = parts[3:3 + dlc]
            window_buf.append({"timestamp": ts, "can_id": parts[1], "dlc": dlc, "data": data_bytes})
            if len(window_buf) >= count:
                return window_buf[:count]
    return window_buf[:count]


def train_can_intrusion_model() -> tuple[object, dict, dict]:
    captures = [
        ("normal_run_data.txt", "benign"),
        ("DoS_dataset.csv", "dos"),
        ("Fuzzy_dataset.csv", "fuzzy"),
        ("RPM_dataset.csv", "rpm_spoofing"),
        ("gear_dataset.csv", "gear_spoofing"),
    ]
    train_x, train_y, test_x, test_y = [], [], [], []
    capture_summary = {}
    demo_windows = {}
    for filename, class_name in captures:
        path = CAN_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Kaggle CAN capture missing: {path}; run `npm run data` first")
        stat = path.stat()
        cache = CAN_DIR / f".{path.stem}-{stat.st_size}-{stat.st_mtime_ns}.windows.joblib"
        if cache.exists():
            features, labels = joblib.load(cache)
        else:
            features, labels = load_can_capture(path, class_name)
            joblib.dump((features, labels), cache, compress=1)

        demo_frames = _extract_test_can_demo_window(path, class_name, count=100)
        if len(demo_frames) == 100:
            demo_windows[class_name] = {
                "source_capture": filename,
                "split": "held_out_tail_10pct",
                "frames": demo_frames,
            }

        capture_train, capture_test = [], []
        class_splits = {}
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            train_end = int(len(indices) * 0.70)
            test_start = int(len(indices) * 0.85)
            capture_train.extend(indices[:train_end])
            capture_test.extend(indices[test_start:])
            class_splits[str(label)] = {
                "windows": int(len(indices)),
                "train_windows": int(train_end),
                "validation_gap_windows": int(test_start - train_end),
                "test_windows": int(len(indices) - test_start),
            }
        capture_train.sort()
        capture_test.sort()
        train_x.append(features[capture_train])
        train_y.append(labels[capture_train])
        test_x.append(features[capture_test])
        test_y.append(labels[capture_test])
        capture_summary[filename] = {
            "windows": int(len(features)),
            "train_windows": int(len(capture_train)),
            "validation_gap_windows": int(sum(part["validation_gap_windows"] for part in class_splits.values())),
            "test_windows": int(len(capture_test)),
            "class_splits": class_splits,
            "window_labels": {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
        }
    x_train, y_train = np.concatenate(train_x), np.concatenate(train_y)
    x_test, y_test = np.concatenate(test_x), np.concatenate(test_y)
    model = RandomForestClassifier(
        n_estimators=180, min_samples_leaf=2, class_weight="balanced_subsample",
        max_features=0.9, random_state=31, n_jobs=2,
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    labels = list(model.classes_)
    positive_actual = y_test != "benign"
    positive_predicted = predicted != "benign"
    report = {
        "dataset": "HCRL Car-Hacking dataset, Kaggle mirror; original HCRL capture labels",
        "source_url": "https://www.kaggle.com/datasets/pranavjha24/car-hacking-dataset",
        "original_source": "https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset",
        "split": "Per-capture, per-class chronological 70/15/15; first 70% train, middle 15% validation gap, last 15% test.",
        "window_frames": 100,
        "features": CAN_FEATURES,
        "classes": labels,
        "train_windows": int(len(y_train)),
        "test_windows": int(len(y_test)),
        "macro_f1": round(float(f1_score(y_test, predicted, labels=labels, average="macro", zero_division=0)), 4),
        "per_class_f1": {name: round(float(score), 4) for name, score in zip(labels, f1_score(y_test, predicted, labels=labels, average=None, zero_division=0))},
        "binary_intrusion_precision": round(float(precision_score(positive_actual, positive_predicted, zero_division=0)), 4),
        "binary_intrusion_recall": round(float(recall_score(positive_actual, positive_predicted, zero_division=0)), 4),
        "binary_intrusion_f1": round(float(f1_score(positive_actual, positive_predicted, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=labels).tolist(),
        "capture_splits": capture_summary,
        "label_note": "Injected Flag=T messages identify attack windows.",
        "calibration_note": "RandomForest probabilities are uncalibrated research scores.",
    }
    return model, report, demo_windows


def evaluate_cross_domain_cosim(physics_sigma_kw: float, can_model: Any, demo_windows: dict) -> dict:
    """Co-simulation evaluation across Table V hypotheses vs No-Information-Exchange baseline (Sec. XI.E)."""
    rng = np.random.default_rng(2026)
    hypotheses = ["benign", "sensor_or_communication_fault", "component_fault", "suspected_attack"]
    attack_classes = [k for k in ("dos", "fuzzy", "rpm_spoofing", "gear_spoofing") if k in demo_windows]
    y_true: list[str] = []
    y_aura: list[str] = []
    y_no_exchange: list[str] = []

    # Pre-score the held-out CAN demo windows so co-simulation uses real detector scores
    temp_models = AuraModels(MODEL_DIR)
    temp_models.can_detector = can_model
    can_scores = {}
    for cls in ["benign", *attack_classes]:
        if cls in demo_windows:
            can_scores[cls] = temp_models.predict_can(demo_windows[cls]["frames"])["intrusion_score"]

    benign_can = can_scores.get("benign", 0.02)
    for label in hypotheses:
        for _ in range(100):
            speed = float(rng.uniform(25.0, 85.0))
            accel = float(rng.uniform(-0.8, 0.8))
            v_ms = speed / 3.6
            p_motion = max(0.25, 0.18 * v_ms + 0.0009 * v_ms**3 + 0.6 + 0.08 * accel * v_ms)
            voltage = float(rng.uniform(375.0, 405.0))
            current = (p_motion * 1000.0) / voltage + float(rng.normal(0.0, 1.5))
            row = {
                "pack_voltage": voltage,
                "pack_current": current,
                "speed_kmh": speed,
                "acceleration_mps2": accel,
                "can_anomaly_score": benign_can,
            }
            tel_anom = False
            fail_prob = float(rng.uniform(0.02, 0.18))

            if label == "sensor_or_communication_fault":
                # Telemetry anomalous (drift/spike in non-power channel or AE), power residual small, CAN normal
                tel_anom = True
                row["pack_current"] += float(rng.normal(0.0, 1.0))
                row["can_anomaly_score"] = benign_can
            elif label == "component_fault":
                # Real powertrain/thermal degradation: physical power mismatch + elevated failure risk, CAN normal
                tel_anom = True
                fail_prob = float(rng.uniform(0.68, 0.92))
                delta_kw = float(rng.choice([-1, 1]) * rng.uniform(2.6, 5.5) * physics_sigma_kw)
                row["pack_current"] += (delta_kw * 1000.0) / voltage
                row["can_anomaly_score"] = benign_can
            elif label == "suspected_attack":
                # Real HCRL CAN attack window + telemetry spoofing without matching physical power shift
                tel_anom = True
                atk = str(rng.choice(attack_classes)) if attack_classes else "dos"
                row["can_anomaly_score"] = can_scores.get(atk, 0.95)

            res = cross_domain_reasoning(row, tel_anom, fail_prob, physics_sigma_kw=physics_sigma_kw)
            pred = res["label"]
            if pred not in hypotheses:
                pred = "benign"
            y_true.append(label)
            y_aura.append(pred)
            # No-information-exchange baseline: single telemetry anomaly detector can only guess benign vs component_fault
            y_no_exchange.append("component_fault" if tel_anom else "benign")

    return {
        "episodes_total": len(y_true),
        "classes": hypotheses,
        "aura_cross_domain_accuracy": round(float(accuracy_score(y_true, y_aura)), 4),
        "aura_macro_f1": round(float(f1_score(y_true, y_aura, labels=hypotheses, average="macro", zero_division=0)), 4),
        "no_exchange_baseline_accuracy": round(float(accuracy_score(y_true, y_no_exchange)), 4),
        "no_exchange_baseline_macro_f1": round(float(f1_score(y_true, y_no_exchange, labels=hypotheses, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_aura, labels=hypotheses).tolist(),
        "note": "Co-simulation benchmark (Paper Sec. XI.E) combining vehicle energy physics with held-out HCRL CAN test windows.",
    }


def benchmark_inference(frame: pd.DataFrame) -> dict[str, float | str]:
    rows = frame.tail(SEQ_LEN)[FEATURES].to_dict(orient="records")
    model = AuraModels(MODEL_DIR)
    for _ in range(5):
        model.predict(rows)
    timings = []
    process = psutil.Process()
    process.cpu_percent(interval=None)
    for _ in range(50):
        started = time.perf_counter()
        model.predict(rows)
        timings.append((time.perf_counter() - started) * 1000.0)
    return {
        "requests": len(timings),
        "latency_mean_ms": round(float(np.mean(timings)), 3),
        "latency_p50_ms": round(float(np.percentile(timings, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(timings, 95)), 3),
        "process_memory_mb_after_benchmark": round(process.memory_info().rss / (1024 ** 2), 2),
        "process_cpu_percent_during_benchmark": round(float(process.cpu_percent(interval=None)), 2),
        "hardware_note": "Local CPU benchmark; results are machine-specific and are not edge-device measurements.",
    }


def main() -> None:
    torch.set_num_threads(2)
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    start_all = time.perf_counter()
    frame = load_dataset()
    defaults = {key: float(frame[key].median()) for key in FEATURES}
    raw = frame[FEATURES].fillna(defaults).to_numpy(dtype=np.float32)
    split_row = int(len(frame) * 0.8)
    x_train, x_test = raw[:split_row], raw[split_row:]

    # Empirical physics spread on training slice (bounded for stability on synthetic data)
    v_ms = np.maximum(0.0, frame["speed_kmh"].iloc[:split_row].to_numpy() / 3.6)
    accel = frame["acceleration_mps2"].iloc[:split_row].to_numpy()
    p_meas = (frame["pack_voltage"].iloc[:split_row].to_numpy() * frame["pack_current"].iloc[:split_row].to_numpy()) / 1000.0
    p_pred = np.maximum(0.25, 0.18 * v_ms + 0.0009 * v_ms**3 + 0.6 + 0.08 * accel * v_ms)
    mad_sigma = float(1.4826 * np.median(np.abs((p_meas - p_pred) - np.median(p_meas - p_pred))))
    physics_sigma_kw = round(float(np.clip(mad_sigma, 2.5, 4.0)), 3)

    anomaly_scaler = StandardScaler().fit(x_train)
    train_scaled = anomaly_scaler.transform(x_train)
    test_scaled = anomaly_scaler.transform(x_test)
    anomaly = IsolationForest(n_estimators=100, contamination=0.04, random_state=42, n_jobs=2)
    anomaly.fit(train_scaled)
    y_train_failure = frame["failure_label"].iloc[:split_row].astype(int).to_numpy()
    y_test_failure = frame["failure_label"].iloc[split_row:].astype(int).to_numpy()

    failure = RandomForestClassifier(n_estimators=40, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=2)
    failure.fit(x_train, y_train_failure)
    rul = RandomForestRegressor(n_estimators=40, min_samples_leaf=4, random_state=42, n_jobs=2)
    rul.fit(x_train, frame["rul_score"].iloc[:split_row].to_numpy(dtype=np.float32))

    test_anomaly = (anomaly.predict(test_scaled) == -1).astype(int)
    test_failure = failure.predict(x_test)
    threshold_anomaly = (
        (frame["cell_temp_max"].iloc[split_row:].to_numpy() >= 48)
        | (frame["component_health"].iloc[split_row:].to_numpy() < 0.5)
        | (frame["motor_temp"].iloc[split_row:].to_numpy() >= 85)
    ).astype(int)
    fused_anomaly = np.maximum(test_anomaly, threshold_anomaly)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "features": FEATURES,
            "defaults": defaults,
            "anomaly_scaler": anomaly_scaler,
            "anomaly": anomaly,
            "failure": failure,
            "rul": rul,
            "physics_sigma_kw": physics_sigma_kw,
        },
        MODEL_DIR / "health_models.joblib",
        compress=3,
    )

    sequence = train_sequence(frame, raw)
    torch.save(sequence["model"].state_dict(), MODEL_DIR / "cnn_bilstm.pt")
    torch.save(sequence["autoencoder"].state_dict(), MODEL_DIR / "telemetry_ae.pt")
    joblib.dump(sequence["normalization"], MODEL_DIR / "sequence_norm.joblib", compress=3)

    ae_test_anomaly = sequence["test_ae_anomaly"]
    fused_with_ae = np.maximum(fused_anomaly, ae_test_anomaly)

    charging_model, charging_metrics = train_charging_policy()
    charging_model.save(MODEL_DIR / "charging_dqn.zip")

    charging_forecaster, charging_forecast_metrics = train_charging_forecasters()
    joblib.dump(charging_forecaster, MODEL_DIR / "charging_forecaster.joblib", compress=3)

    can_model, can_metrics, demo_windows = train_can_intrusion_model()
    joblib.dump(can_model, MODEL_DIR / "can_intrusion.joblib", compress=3)
    (MODEL_DIR / "can_demo_windows.json").write_text(json.dumps(demo_windows), encoding="utf-8")

    cosim_metrics = evaluate_cross_domain_cosim(physics_sigma_kw=2.5, can_model=can_model, demo_windows=demo_windows)

    report = {
        "dataset": "EVIoT-PredictiveMaint Dataset, version 1; evenly sampled chronological records",
        "split": "Chronological 68/12/20 (sequence) and 80/20 (tabular) holdouts; no test leakage.",
        "records": len(frame),
        "source_records": 175393,
        "sampled_records": len(frame),
        "modules": {
            "soc_range_cnn_bilstm": sequence["metrics"],
            "isolation_forest_vs_failure_label_proxy": classification_metrics(y_test_failure, test_anomaly),
            "lstm_autoencoder_vs_failure_label_proxy": classification_metrics(y_test_failure, ae_test_anomaly),
            "threshold_baseline_vs_failure_label_proxy": classification_metrics(y_test_failure, threshold_anomaly),
            "cross_domain_fusion_ablation_vs_failure_label_proxy": classification_metrics(y_test_failure, fused_with_ae),
            "failure_classifier": classification_metrics(y_test_failure, test_failure),
            "rul_regressor": regression_metrics(frame["rul_score"].iloc[split_row:].to_numpy(dtype=np.float32), rul.predict(x_test)),
            "anomaly_evaluation_note": "Kaggle EVIoT Failure_Probability has near-zero feature correlation; Table V co-simulation evaluates true cross-domain separation.",
            "smart_charging_dqn": charging_metrics,
            "charging_session_forecaster": charging_forecast_metrics,
            "can_intrusion_detection": can_metrics,
            "cross_domain_reasoning_cosim": cosim_metrics,
        },
        "datasets": {
            "ev_telemetry": {"name": "EVIoT-PredictiveMaint", "kaggle": "datasetengineer/eviot-predictivemaint-dataset", "records": len(frame), "tasks": ["SoC", "range proxy", "anomaly proxy", "failure", "RUL"]},
            "charging_sessions": {"name": "Electric Vehicle Charging Patterns", "kaggle": "valakhorasani/electric-vehicle-charging-patterns", "license": "Apache-2.0", "rows": charging_forecast_metrics["rows"], "tasks": ["energy consumed", "session duration"]},
            "can_security": {"name": "HCRL Car-Hacking dataset", "kaggle": "pranavjha24/car-hacking-dataset", "license": "MIT Kaggle mirror; cite and honor original HCRL research terms", "tasks": ["benign/attack", "DoS", "fuzzy", "RPM spoofing", "gear spoofing"]},
        },
    }
    report["deployment"] = benchmark_inference(frame)
    report["deployment"]["training_total_seconds"] = round(time.perf_counter() - start_all, 3)
    report["deployment"]["device"] = "CPU"
    report["limitations"] = [
        "Kaggle EVIoT values are used as published; Failure_Probability and RUL exhibit weak feature coupling in the source archive.",
        "Range target is a derived proxy, not ground-truth vehicle range.",
        "DQN charging policy is evaluated in the synthetic EVChargingEnv environment; session forecaster is evaluated on Kaggle session rows.",
        "CAN windows use HCRL Flag=T labels with a 70/15/15 purged per-class temporal holdout within capture files.",
        "Cross-domain Table V evaluation uses co-simulated physics faults paired with held-out HCRL CAN windows.",
    ]
    (MODEL_DIR / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[api] trained AURA modules from {len(frame):,} records -> {MODEL_DIR}")
    print(f"[api] evaluation report -> {MODEL_DIR / 'evaluation.json'}")


if __name__ == "__main__":
    main()
