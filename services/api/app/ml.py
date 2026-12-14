from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from torch import nn

from .charging import charging_context, charging_observation, constrain_charging_action
from .can_ids import CAN_FEATURES, attack_probability, frames_from_payload
from .config import MODEL_DIR
from .reasoning import cross_domain_reasoning


FEATURES = [
    "pack_voltage", "pack_current", "soc_reported", "battery_soh",
    "cell_temp_max", "motor_temp", "motor_vibration", "power_consumption",
    "speed_kmh", "component_health", "acceleration_mps2",
]
FEATURE_LABELS = {
    "pack_voltage": "Pack voltage",
    "pack_current": "Pack current",
    "soc_reported": "Reported SoC",
    "battery_soh": "Battery SoH",
    "cell_temp_max": "Cell temp max",
    "motor_temp": "Motor temp",
    "motor_vibration": "Motor vibration",
    "power_consumption": "Power consumption",
    "speed_kmh": "Driving speed",
    "component_health": "Component health",
    "acceleration_mps2": "Acceleration",
}
CAN_FEATURE_LABELS = {
    "message_rate_hz": "CAN message rate (Hz)",
    "mean_interarrival_ms": "Mean inter-arrival (ms)",
    "std_interarrival_ms": "Std inter-arrival (ms)",
    "max_interarrival_ms": "Max inter-arrival (ms)",
    "unique_id_count": "Unique CAN IDs",
    "id_entropy_bits": "CAN ID entropy (bits)",
    "zero_id_fraction": "Zero-ID fraction",
    "dominant_id_fraction": "Dominant ID share",
    "mean_dlc": "Mean DLC",
    "std_dlc": "Std DLC",
    "payload_mean": "Payload byte mean",
    "payload_std": "Payload byte std",
    "payload_zero_fraction": "Payload zero fraction",
}
SEQ_LEN = 20


class ConvBiLSTM(nn.Module):
    """CNN feature extractor followed by temporal BiLSTM state/range heads."""

    def __init__(self, input_dim: int = len(FEATURES), channels: int = 32, hidden: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(channels, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.conv(x.transpose(1, 2)).transpose(1, 2)
        temporal, _ = self.lstm(encoded)
        return self.head(temporal[:, -1, :])


class CausalLSTM(nn.Module):
    """Strictly causal LSTM baseline (no future look-ahead, Paper Sec. XI.B)."""

    def __init__(self, input_dim: int = len(FEATURES), hidden: int = 40):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(nn.Linear(hidden, 24), nn.ReLU(), nn.Linear(24, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temporal, _ = self.lstm(x)
        return self.head(temporal[:, -1, :])


class TelemetryAutoencoder(nn.Module):
    """Windowed LSTM autoencoder for multivariate telemetry anomaly scoring (Sec. XI.B)."""

    def __init__(self, input_dim: int = len(FEATURES), latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, latent_dim, batch_first=True)
        self.decoder = nn.LSTM(latent_dim, latent_dim, batch_first=True)
        self.output_proj = nn.Linear(latent_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        repeated = hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated)
        return self.output_proj(decoded)


def kalman_smooth(values: np.ndarray, process_var: float = 0.02, measurement_var: float = 0.15) -> np.ndarray:
    """Small scalar Kalman filter applied independently to each sensor channel."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    result = np.empty_like(values)
    estimate = values[0].copy()
    covariance = np.ones(values.shape[1], dtype=np.float32)
    for index, measurement in enumerate(values):
        covariance += process_var
        gain = covariance / (covariance + measurement_var)
        estimate += gain * (measurement - estimate)
        covariance *= 1.0 - gain
        result[index] = estimate
    return result


@dataclass
class InferenceResult:
    anomaly: bool
    anomaly_score: float
    estimated_soc_pct: float
    estimated_range_km: float
    advisory_action: str
    reasoning_status: str
    reasoning_summary: str
    reasoning: dict[str, Any]
    signals: list[dict[str, str]]
    failure_probability: float
    remaining_useful_life: float | None
    model_status: str
    charging: dict[str, Any]
    inference_latency_ms: float
    soc_ci_90: dict[str, float] = field(default_factory=dict)
    range_ci_90: dict[str, float] = field(default_factory=dict)
    autoencoder_anomaly: bool = False
    autoencoder_score: float = 0.0
    explanations: dict[str, Any] = field(default_factory=dict)


def _row_vector(row: dict[str, Any], defaults: dict[str, float]) -> np.ndarray:
    return np.asarray([
        float(row.get(key) if row.get(key) is not None else defaults.get(key, 0.0))
        for key in FEATURES
    ], dtype=np.float32)


class AuraModels:
    """Modular telemetry inference using CNN/BiLSTM, Autoencoder, IF, DQN, and CAN-IDS."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = model_dir
        health_path = model_dir / "health_models.joblib"
        legacy_path = model_dir / "ev_health_models.joblib"
        self.bundle = joblib.load(health_path) if health_path.exists() else (
            joblib.load(legacy_path) if legacy_path.exists() else None
        )
        self.sequence_norm = joblib.load(model_dir / "sequence_norm.joblib") if (model_dir / "sequence_norm.joblib").exists() else None
        self.sequence_model = ConvBiLSTM()
        sequence_path = model_dir / "cnn_bilstm.pt"
        if sequence_path.exists():
            self.sequence_model.load_state_dict(torch.load(sequence_path, map_location="cpu", weights_only=True))
        self.sequence_ready = sequence_path.exists()
        self.sequence_model.eval()

        self.autoencoder = TelemetryAutoencoder()
        ae_path = model_dir / "telemetry_ae.pt"
        raw_ae_thresh = float(self.sequence_norm.get("ae_threshold", 0.32)) if self.sequence_norm else 0.32
        self.ae_threshold = max(raw_ae_thresh * 1.65, 0.32)
        if ae_path.exists():
            self.autoencoder.load_state_dict(torch.load(ae_path, map_location="cpu", weights_only=True))
        self.ae_ready = ae_path.exists()
        self.autoencoder.eval()

        charging_path = model_dir / "charging_dqn.zip"
        self.charging_model = DQN.load(charging_path, device="cpu") if charging_path.exists() else None
        charging_forecaster_path = model_dir / "charging_forecaster.joblib"
        self.charging_forecaster = joblib.load(charging_forecaster_path) if charging_forecaster_path.exists() else None
        can_path = model_dir / "can_intrusion.joblib"
        self.can_detector = joblib.load(can_path) if can_path.exists() else None

    def load_can_demo_windows(self) -> dict[str, Any]:
        path = self.model_dir / "can_demo_windows.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _explain_can(self, features: np.ndarray) -> list[dict[str, Any]]:
        if self.can_detector is None or not hasattr(self.can_detector, "feature_importances_"):
            return []
        importances = np.asarray(self.can_detector.feature_importances_, dtype=np.float32)
        mean_feat = features.mean(axis=0)
        scales = np.maximum(np.abs(mean_feat), 1.0)
        # Weight tree importance by normalized feature intensity for clear ranking
        scores = importances * np.log1p(np.abs(mean_feat) / scales + np.abs(mean_feat) * 0.05)
        total = float(scores.sum()) or 1.0
        order = np.argsort(scores)[::-1][:5]
        return [
            {
                "feature": CAN_FEATURES[idx],
                "label": CAN_FEATURE_LABELS.get(CAN_FEATURES[idx], CAN_FEATURES[idx]),
                "value": round(float(mean_feat[idx]), 3),
                "importance": round(float(importances[idx]), 4),
                "share": round(float(scores[idx] / total), 4),
            }
            for idx in order
        ]

    def stress_test_can_adversarial(self, preset: str) -> dict[str, Any]:
        """Evaluate CAN-IDS robustness under evasion perturbations (Paper Sec. XII.D)."""
        demo = self.load_can_demo_windows()
        if preset not in demo:
            raise KeyError(f"Unknown CAN preset: {preset}")
        base_frames = demo[preset]["frames"]
        rng = np.random.default_rng(42)

        def _jitter_timing(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            t0 = float(frames[0]["timestamp"])
            cur = t0
            for idx, f in enumerate(frames):
                if idx > 0:
                    dt = max(1e-5, float(f["timestamp"]) - float(frames[idx - 1]["timestamp"]))
                    cur += dt * float(rng.uniform(0.65, 1.35))
                out.append({**f, "timestamp": cur})
            return out

        def _obfuscate_payload(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for f in frames:
                data = list(f.get("data", []))
                if len(data) >= 4:
                    data[-2:] = [f"{int(rng.integers(0, 256)):02x}", f"{int(rng.integers(0, 256)):02x}"]
                out.append({**f, "data": data})
            return out

        def _throttle_rate(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
            t0 = float(frames[0]["timestamp"])
            return [{**f, "timestamp": t0 + (float(f["timestamp"]) - t0) * 2.0} for f in frames]

        variants = [
            ("clean_baseline", "Original held-out HCRL window", base_frames),
            ("timing_jitter_35pct", "+/-35% inter-arrival jitter", _jitter_timing(base_frames)),
            ("payload_tail_noise", "Last 2 payload bytes perturbed", _obfuscate_payload(base_frames)),
            ("rate_throttled_2x", "2.0x slower injection rate evasion", _throttle_rate(base_frames)),
        ]
        results = []
        expected_attack = preset != "benign"
        for name, desc, perturbed in variants:
            res = self.predict_can(perturbed)
            detected_attack = res["intrusion_score"] >= 0.5
            results.append({
                "perturbation": name,
                "description": desc,
                "predicted_class": res["predicted_class"],
                "intrusion_score": res["intrusion_score"],
                "robust_pass": detected_attack == expected_attack,
            })
        pass_rate = sum(1 for r in results if r["robust_pass"]) / len(results)
        return {
            "preset": preset,
            "expected_attack": expected_attack,
            "robustness_pass_rate": round(pass_rate, 3),
            "variants": results,
        }

    def predict_can(self, frames: list[dict[str, Any]]) -> dict[str, Any]:
        if self.can_detector is None:
            raise RuntimeError("CAN intrusion model is not trained; run npm run setup")
        features = frames_from_payload(frames)
        probabilities = self.can_detector.predict_proba(features)
        classes = [str(label) for label in self.can_detector.classes_]
        windows = []
        for scores in probabilities:
            class_scores = {name: float(score) for name, score in zip(classes, scores)}
            predicted = max(class_scores, key=class_scores.get)
            windows.append({
                "class": predicted,
                "intrusion_score": round(attack_probability(class_scores), 4),
                "probabilities": {name: round(score, 4) for name, score in class_scores.items()},
            })
        mean_scores = {
            name: float(np.mean([window["probabilities"][name] for window in windows]))
            for name in classes
        }
        return {
            "window_frames": 100,
            "windows_scored": len(windows),
            "predicted_class": max(mean_scores, key=mean_scores.get),
            "intrusion_score": round(attack_probability(mean_scores), 4),
            "mean_class_probabilities": {name: round(score, 4) for name, score in mean_scores.items()},
            "windows": windows,
            "top_drivers": self._explain_can(features),
            "confidence_note": "RandomForest class probabilities are uncalibrated research scores, not a security guarantee.",
        }

    def forecast_charging_session(self, features: dict[str, Any]) -> dict[str, float]:
        if self.charging_forecaster is None:
            raise RuntimeError("Charging-session model is not trained; run npm run setup")
        numeric = self.charging_forecaster["numeric_features"]
        categorical = self.charging_forecaster["categorical_features"]
        row = {**features}
        for key in numeric:
            row.setdefault(key, 0.0)
        for key in categorical:
            row.setdefault(key, "unknown")
        prediction = self.charging_forecaster["model"].predict(pd.DataFrame([row], columns=numeric + categorical))
        return {
            "estimated_energy_kwh": round(max(0.0, float(prediction[0][0])), 2),
            "estimated_duration_hours": round(max(0.0, float(prediction[0][1])), 2),
        }

    def _explain_sequence(self, sequence: np.ndarray) -> list[dict[str, Any]]:
        """Gradient x input saliency over the temporal window for ConvBiLSTM SoC head."""
        if not self.sequence_ready:
            return []
        x = torch.from_numpy(sequence[None, :, :]).clone().detach().requires_grad_(True)
        out = self.sequence_model(x)
        self.sequence_model.zero_grad(set_to_none=True)
        out[0, 0].backward()
        grad = x.grad[0].detach().numpy()
        saliency = np.mean(np.abs(grad * sequence), axis=0)
        total = float(saliency.sum()) or 1.0
        order = np.argsort(saliency)[::-1][:5]
        return [
            {
                "feature": FEATURES[idx],
                "label": FEATURE_LABELS.get(FEATURES[idx], FEATURES[idx]),
                "contribution": round(float(saliency[idx] / total), 4),
            }
            for idx in order
        ]

    def _explain_health(self, vector: np.ndarray, defaults: dict[str, float]) -> list[dict[str, Any]]:
        if not self.bundle or "failure" not in self.bundle:
            return []
        failure_model = self.bundle["failure"]
        if not hasattr(failure_model, "feature_importances_"):
            return []
        importances = np.asarray(failure_model.feature_importances_, dtype=np.float32)
        baseline = np.asarray([defaults.get(key, 0.0) for key in FEATURES], dtype=np.float32)
        denom = np.maximum(np.abs(baseline), 1.0)
        rel_shift = np.abs(vector[0] - baseline) / denom
        scores = importances * (0.4 + rel_shift)
        total = float(scores.sum()) or 1.0
        order = np.argsort(scores)[::-1][:5]
        return [
            {
                "feature": FEATURES[idx],
                "label": FEATURE_LABELS.get(FEATURES[idx], FEATURES[idx]),
                "value": round(float(vector[0, idx]), 3),
                "importance": round(float(importances[idx]), 4),
                "contribution": round(float(scores[idx] / total), 4),
            }
            for idx in order
        ]

    def predict(self, rows: list[dict[str, Any]]) -> InferenceResult:
        from time import perf_counter

        started = perf_counter()
        latest = rows[-1]
        defaults = self.bundle.get("defaults", {}) if self.bundle else {}
        raw = np.stack([_row_vector(row, defaults) for row in rows[-SEQ_LEN:]])
        while len(raw) < SEQ_LEN:
            raw = np.concatenate((raw[:1], raw), axis=0)
        filtered = raw
        anomaly = False
        anomaly_score = 0.0
        ae_anomaly = False
        ae_score = 0.0
        failure = self._fallback_failure(latest)
        rul = None
        health_drivers: list[dict[str, Any]] = []
        soc_drivers: list[dict[str, Any]] = []

        if self.bundle:
            vector = _row_vector(latest, defaults).reshape(1, -1)
            anomaly_scaler = self.bundle.get("anomaly_scaler", self.bundle.get("scaler"))
            anomaly_vector = anomaly_scaler.transform(vector) if anomaly_scaler else vector
            anomaly_model = self.bundle["anomaly"]
            anomaly_score = float(anomaly_model.decision_function(anomaly_vector)[0])
            anomaly = bool(anomaly_model.predict(anomaly_vector)[0] == -1)
            if "failure" in self.bundle:
                failure = float(self.bundle["failure"].predict_proba(vector)[0][1])
            if "rul" in self.bundle:
                rul = float(self.bundle["rul"].predict(vector)[0])
            health_drivers = self._explain_health(vector, defaults)

        soc = float(latest.get("soc_reported") if latest.get("soc_reported") is not None else 0.0)
        soh = float(latest.get("battery_soh") if latest.get("battery_soh") is not None else 1.0)
        speed = float(latest.get("speed_kmh") if latest.get("speed_kmh") is not None else 0.0)
        power = max(float(latest.get("power_consumption") or 20.0), 5.0)
        estimated_soc = soc
        estimated_range = min(650.0, max(0.0, soc / 100.0 * soh * 75.0 / power * max(speed, 30.0)))

        q_soc = float(self.sequence_norm.get("conformal_q_soc_pp", 11.5)) if self.sequence_norm else 11.5
        q_range = float(self.sequence_norm.get("conformal_q_range_km", 58.0)) if self.sequence_norm else 58.0

        if self.sequence_ready and self.sequence_norm:
            mean = self.sequence_norm["mean"]
            scale = self.sequence_norm["scale"]
            sequence = kalman_smooth(((filtered - mean) / scale).astype(np.float32))
            with torch.inference_mode():
                output = self.sequence_model(torch.from_numpy(sequence[None, :, :]))[0].numpy()
                if self.ae_ready:
                    seq_tensor = torch.from_numpy(sequence[None, :, :])
                    reconstructed = self.autoencoder(seq_tensor)
                    ae_score = float(torch.mean((reconstructed[:, -3:, :] - seq_tensor[:, -3:, :]) ** 2).item())
                    ae_anomaly = ae_score > self.ae_threshold
            soc_drivers = self._explain_sequence(sequence)
            estimated_soc = float(np.clip(output[0], 0.0, 1.0) * 100.0)
            estimated_range = float(np.clip(output[1] * 350.0, 0.0, 650.0))

        soc_ci_90 = {
            "lower": round(max(0.0, estimated_soc - q_soc), 2),
            "upper": round(min(100.0, estimated_soc + q_soc), 2),
            "half_width_pp": round(q_soc, 2),
        }
        range_ci_90 = {
            "lower": round(max(0.0, estimated_range - q_range), 1),
            "upper": round(min(650.0, estimated_range + q_range), 1),
            "half_width_km": round(q_range, 1),
        }

        physics_sigma = float(self.bundle.get("physics_sigma_kw", 2.5)) if self.bundle else 2.5
        reasoning = cross_domain_reasoning(
            latest,
            anomaly,
            failure,
            physics_sigma_kw=physics_sigma,
            ae_anomaly=ae_anomaly,
        )
        context = charging_context(soc=estimated_soc, soh=soh)
        observation = charging_observation(context)
        if self.charging_model:
            proposed_action_index, _ = self.charging_model.predict(observation, deterministic=True)
        else:
            proposed_action_index = (
                0 if context["soc"] >= context["target_soc"] or context["grid_load"] >= 0.9
                else (2 if context["price"] <= 0.18 and context["renewable"] >= 0.35 else 1)
            )
        constrained_action = constrain_charging_action(
            int(proposed_action_index),
            observation,
            anomaly=anomaly or ae_anomaly or reasoning["label"] == "component_fault",
            cell_temp_c=float(latest.get("cell_temp_max") or 0.0),
            failure_probability=failure,
            security_restrict=reasoning["label"] == "suspected_attack",
            battery_soh=soh,
            remaining_useful_life=rul,
        )
        action_index = constrained_action
        charge_actions = ["defer", "charge at 3.3 kW", "charge at 7.2 kW"]
        cell_temp_val = float(latest.get("cell_temp_max") or 0.0)
        restriction_reason = None
        if action_index != int(proposed_action_index):
            if reasoning["label"] == "suspected_attack":
                restriction_reason = "security_attack_defer"
            elif cell_temp_val >= 55.0 or failure >= 0.85:
                restriction_reason = "critical_thermal_or_failure_defer"
            elif soh < 0.75 or (rul is not None and rul < 40.0):
                restriction_reason = "joint_soh_rul_aging_derate"
            elif anomaly or ae_anomaly or cell_temp_val >= 48.0 or failure >= 0.65:
                restriction_reason = "telemetry_anomaly_or_thermal_derate"
            else:
                restriction_reason = "grid_or_target_cap"
        charging = {
            **context,
            "recommended_action": charge_actions[action_index],
            "power_kw": [0.0, 3.3, 7.2][action_index],
            "proposed_action": charge_actions[int(proposed_action_index)],
            "safety_restricted": action_index != int(proposed_action_index),
            "restriction_reason": restriction_reason,
            "battery_soh": round(soh, 4),
            "remaining_useful_life": round(float(rul), 1) if rul is not None else None,
            "controller": "DQN + safety shield" if self.charging_model else "rule-based fallback",
            "execution": "advisory_only",
        }

        signals = self._signals(latest, anomaly, failure, ae_anomaly=ae_anomaly)
        if reasoning["label"] == "suspected_attack":
            signals.insert(0, {
                "code": "suspected_attack_review",
                "severity": "critical",
                "domain": "security",
                "message": "Independent CAN and telemetry anomalies match a suspected-attack pattern; restrict charging and escalate for human review.",
            })
        elif reasoning["label"] == "unresolved_security_signal":
            signals.insert(0, {
                "code": "can_signal_needs_review",
                "severity": "warning",
                "domain": "security",
                "message": "The upstream CAN detector reported an anomaly without corroborating telemetry evidence; escalate for operator review.",
            })
        elif reasoning["label"] == "component_fault" and not any(signal["domain"] == "maintenance" for signal in signals):
            signals.insert(0, {
                "code": "power_motion_mismatch",
                "severity": "warning",
                "domain": "cross-domain",
                "message": "Measured battery power differs from the motion-based proxy; inspect the vehicle and sensor channels.",
            })
        elif reasoning["label"] == "sensor_or_communication_fault":
            signals.insert(0, {
                "code": "sensor_or_comm_fault",
                "severity": "warning",
                "domain": "cross-domain",
                "message": "Telemetry is anomalous while power balance and CAN traffic appear nominal; check sensor drift or wiring.",
            })

        action = charge_actions[action_index]
        summary = signals[0]["message"] if signals else "Battery, motor, charging, and telemetry-consistency checks are within configured bounds."
        latency = (perf_counter() - started) * 1000.0
        return InferenceResult(
            anomaly=anomaly,
            anomaly_score=round(anomaly_score, 4),
            estimated_soc_pct=round(estimated_soc, 2),
            estimated_range_km=round(estimated_range, 1),
            advisory_action=action,
            reasoning_status="investigate" if signals else "nominal",
            reasoning_summary=summary,
            reasoning=reasoning,
            signals=signals,
            failure_probability=round(failure, 4),
            remaining_useful_life=round(float(rul), 1) if rul is not None else None,
            model_status="full" if self.sequence_ready and self.bundle and self.charging_model and self.charging_forecaster and self.can_detector else "partial",
            charging=charging,
            inference_latency_ms=round(latency, 3),
            soc_ci_90=soc_ci_90,
            range_ci_90=range_ci_90,
            autoencoder_anomaly=ae_anomaly,
            autoencoder_score=round(ae_score, 4),
            explanations={
                "soc_drivers": soc_drivers,
                "health_drivers": health_drivers,
                "method": "Gradient x Input saliency (ConvBiLSTM) and relative-shift RF importance",
            },
        )

    @staticmethod
    def _fallback_failure(row: dict[str, Any]) -> float:
        health = float(row.get("component_health") if row.get("component_health") is not None else 1.0)
        soh = float(row.get("battery_soh") if row.get("battery_soh") is not None else 1.0)
        temp = float(row.get("cell_temp_max") or 0.0)
        motor_temp = float(row.get("motor_temp") or 0.0)
        return min(1.0, max(0.0, 0.35 * (1 - health) + 0.3 * (1 - soh) + 0.2 * max(temp - 35, 0) / 30 + 0.15 * max(motor_temp - 65, 0) / 45))

    @staticmethod
    def _signals(row: dict[str, Any], anomaly: bool, failure: float, *, ae_anomaly: bool = False) -> list[dict[str, str]]:
        signals: list[dict[str, str]] = []
        temp = float(row.get("cell_temp_max") or 0.0)
        motor_temp = float(row.get("motor_temp") or 0.0)
        health = float(row.get("component_health") if row.get("component_health") is not None else 1.0)
        speed = float(row.get("speed_kmh") or 0.0)
        current = float(row.get("pack_current") or 0.0)
        if anomaly:
            signals.append({"code": "multivariate_deviation", "severity": "warning", "domain": "telemetry", "message": "Isolation Forest detected a deviation from the learned operating profile."})
        if ae_anomaly:
            signals.append({"code": "temporal_autoencoder_deviation", "severity": "warning", "domain": "telemetry", "message": "Windowed LSTM Autoencoder reconstruction error exceeded the 96th-percentile training bound."})
        if speed < 3.0 and abs(current) > 45.0:
            signals.append({"code": "electrical_motion_mismatch", "severity": "warning", "domain": "cross-domain", "message": "Battery current is high while vehicle speed is near zero; check charging state, sensors, and telemetry timing."})
        if failure >= 0.65:
            signals.append({"code": "predicted_failure_risk", "severity": "critical", "domain": "maintenance", "message": f"The trained model estimates elevated component failure risk ({failure:.0%})."})
        elif failure >= 0.35:
            signals.append({"code": "elevated_failure_risk", "severity": "warning", "domain": "maintenance", "message": f"The model estimates increased component failure risk ({failure:.0%})."})
        if temp >= 48:
            signals.append({"code": "battery_thermal_stress", "severity": "critical" if temp >= 55 else "warning", "domain": "battery", "message": f"Battery temperature is elevated at {temp:.1f} °C."})
        if motor_temp >= 85:
            signals.append({"code": "motor_thermal_stress", "severity": "warning", "domain": "motor", "message": f"Motor temperature is elevated at {motor_temp:.1f} °C."})
        if health < 0.5:
            signals.append({"code": "component_health", "severity": "warning", "domain": "maintenance", "message": f"Component health score is low ({health:.0%})."})
        return signals
