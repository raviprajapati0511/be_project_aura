from __future__ import annotations

from typing import Any


def _number(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


# Naive-Bayes conditional likelihoods P(evidence_active | hypothesis) aligned with
# Table V and Eq. (14) of the AURA-EV paper: P(c | e_t) \propto P(c) \prod P(e_{i,t} | c).
_PRIORS = {
    "benign": 0.64,
    "sensor_or_communication_fault": 0.14,
    "component_fault": 0.14,
    "suspected_attack": 0.08,
}

# Tuple order: (P(physical_deviation | c), P(telemetry_anomaly | c), P(can_anomaly | c))
_LIKELIHOODS = {
    "benign": (0.05, 0.06, 0.03),
    "sensor_or_communication_fault": (0.12, 0.88, 0.06),
    "component_fault": (0.85, 0.78, 0.08),
    "suspected_attack": (0.12, 0.85, 0.92),
}


def compute_hypothesis_posterior(
    physical_deviation: bool,
    telemetry_anomaly: bool,
    can_anomaly: bool,
    can_available: bool,
) -> dict[str, float]:
    """Compute normalized Naive-Bayes posterior over Table V hypotheses."""
    unnormalized: dict[str, float] = {}
    for hypothesis, prior in _PRIORS.items():
        p_phys, p_tel, p_can = _LIKELIHOODS[hypothesis]
        score = prior
        score *= p_phys if physical_deviation else (1.0 - p_phys)
        score *= p_tel if telemetry_anomaly else (1.0 - p_tel)
        if can_available:
            score *= p_can if can_anomaly else (1.0 - p_can)
        unnormalized[hypothesis] = score
    total = sum(unnormalized.values()) or 1.0
    return {k: round(v / total, 4) for k, v in unnormalized.items()}


def cross_domain_reasoning(
    row: dict[str, Any],
    telemetry_anomaly: bool,
    failure_probability: float,
    *,
    physics_sigma_kw: float = 2.5,
    ae_anomaly: bool = False,
) -> dict[str, Any]:
    """Fuse physical power residual, telemetry anomalies, and CAN evidence (Eq. 13-14).

    CAN evidence is accepted only when an upstream CAN detector supplies a score.
    The bundled EV dataset has no CAN frames, so absence is represented explicitly
    unless live CAN inference or co-simulation provides a score.
    """
    voltage = _number(row, "pack_voltage")
    current = _number(row, "pack_current")
    measured_power_kw = voltage * current / 1000.0
    speed_ms = max(0.0, _number(row, "speed_kmh") / 3.6)
    acceleration = _number(row, "acceleration_mps2")
    # Rolling + aerodynamic + acceleration + auxiliary load proxy.
    predicted_power_kw = max(
        0.25,
        0.18 * speed_ms + 0.0009 * speed_ms**3 + 0.6 + 0.08 * acceleration * speed_ms,
    )
    sigma_kw = max(0.5, float(physics_sigma_kw))
    residual_z = (measured_power_kw - predicted_power_kw) / sigma_kw
    physical_deviation = abs(residual_z) >= 2.0

    can_score_value = row.get("can_anomaly_score")
    can_score = None if can_score_value is None else max(0.0, min(1.0, _number(row, "can_anomaly_score")))
    can_available = can_score is not None
    can_anomaly = can_available and can_score >= 0.7
    telemetry_high = bool(telemetry_anomaly or ae_anomaly)

    posterior = compute_hypothesis_posterior(
        physical_deviation=physical_deviation,
        telemetry_anomaly=telemetry_high,
        can_anomaly=can_anomaly,
        can_available=can_available,
    )

    if telemetry_high and can_anomaly and not physical_deviation:
        label = "suspected_attack"
        action = "restrict_and_escalate"
        confidence = max(posterior["suspected_attack"], min(0.95, 0.55 + 0.35 * can_score))
        explanation = (
            "Telemetry and independently supplied CAN evidence are abnormal while the power residual "
            "is small. Pattern matches a suspected cyberattack; restrict charging and escalate."
        )
    elif physical_deviation and (telemetry_high or failure_probability >= 0.65) and not can_anomaly:
        label = "component_fault"
        action = "derate_and_alert"
        confidence = max(posterior["component_fault"], 0.66)
        explanation = (
            "Measured electrical power differs from the motion-based proxy alongside elevated telemetry/health risk; "
            "derate charging and inspect physical powertrain/BMS components."
        )
    elif telemetry_high and not physical_deviation and not can_anomaly:
        label = "sensor_or_communication_fault" if can_available else "unresolved_telemetry_anomaly"
        action = "flag_and_review"
        confidence = posterior["sensor_or_communication_fault"] if can_available else 0.45
        explanation = (
            "Telemetry is anomalous without a large power residual. CAN evidence is unavailable."
            if not can_available
            else "Telemetry is anomalous while the power residual and CAN score remain low; inspect sensor bias/drift or communication quality."
        )
    elif physical_deviation or failure_probability >= 0.65:
        label = "component_fault"
        action = "derate_and_alert"
        confidence = max(posterior["component_fault"], 0.58)
        explanation = "Physical power mismatch or elevated maintenance risk warrants derating and component inspection."
    elif can_anomaly:
        label = "unresolved_security_signal"
        action = "escalate_to_operator"
        confidence = max(posterior["suspected_attack"], 0.52)
        explanation = "The supplied CAN detector reports an anomaly without corroborating telemetry evidence; escalate for operator review."
    elif not can_available:
        label = "insufficient_security_evidence"
        action = "none"
        confidence = 0.0
        explanation = "No CAN/network detector is connected; physical telemetry checks pass, and no cyber assessment is claimed."
    else:
        label = "benign"
        action = "none"
        confidence = posterior["benign"]
        explanation = "Physical power balance, telemetry, and CAN traffic align within normal operating bounds."

    return {
        "label": label,
        "confidence": round(float(confidence), 3),
        "posterior": posterior,
        "recommended_action": action,
        "explanation": explanation,
        "evidence": {
            "measured_power_kw": round(measured_power_kw, 3),
            "motion_power_proxy_kw": round(predicted_power_kw, 3),
            "power_residual_z": round(residual_z, 3),
            "physics_sigma_kw": round(sigma_kw, 3),
            "telemetry_anomaly": bool(telemetry_high),
            "autoencoder_anomaly": bool(ae_anomaly),
            "failure_probability": round(float(failure_probability), 4),
            "can_detector_available": can_available,
            "can_anomaly_score": round(can_score, 4) if can_score is not None else None,
        },
        "limitations": (
            "Physics-informed Naive-Bayes + safety-rule fusion for decision support. "
            "CAN input requires live capture frames or co-simulated injection."
        ),
    }
