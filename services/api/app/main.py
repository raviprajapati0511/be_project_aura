from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import time
from typing import Any
import urllib.error
import urllib.request

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from . import db
from .config import MODEL_DIR
from .ml import AuraModels


app = FastAPI(title="AURA ML Backend", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

models = AuraModels()
INGEST_BASE_URL = (os.environ.get("INGEST_URL") or "http://localhost:4000").rstrip("/")


def _load_pune_stations() -> list[dict[str, Any]]:
    path = MODEL_DIR / "pune_charging_stations.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


PUNE_STATIONS = _load_pune_stations()
SANDBOX_HOLDS: dict[str, dict[str, Any]] = {}
AUDIT_LOG: list[dict[str, Any]] = []


def _record_audit(vehicle_id: str, trigger: str, hypothesis: str, action: str, detail: str) -> None:
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "vehicle_id": vehicle_id,
        "trigger": trigger,
        "hypothesis": hypothesis,
        "action": action,
        "detail": detail,
    }
    AUDIT_LOG.insert(0, entry)
    del AUDIT_LOG[30:]


def _active_hold(vehicle_id: str | None) -> dict[str, Any] | None:
    if not vehicle_id:
        return None
    hold = SANDBOX_HOLDS.get(vehicle_id)
    if not hold:
        return None
    if time.time() > float(hold.get("expires_at", 0)):
        SANDBOX_HOLDS.pop(vehicle_id, None)
        return None
    return hold


def _apply_sandbox_hold(vehicle_id: str, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    hold = _active_hold(vehicle_id)
    if not hold or not rows:
        return rows, None
    patched = [dict(r) for r in rows]
    overrides = hold.get("overrides") or {}
    patched[-1] = {**patched[-1], **overrides}
    return patched, {"scenario": hold.get("scenario"), "seconds_left": max(0, int(hold["expires_at"] - time.time()))}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _nearest_pune_station(lat: Any, lon: Any) -> dict[str, Any] | None:
    if not PUNE_STATIONS or lat is None or lon is None:
        return None
    vlat, vlon = float(lat), float(lon)
    best = min(PUNE_STATIONS, key=lambda s: _haversine_km(vlat, vlon, float(s["latitude"]), float(s["longitude"])))
    dist = _haversine_km(vlat, vlon, float(best["latitude"]), float(best["longitude"]))
    return {**best, "distance_km": round(dist, 2)}


def encode_row(row: dict[str, Any]) -> dict[str, Any]:
    encoded = dict(row)
    ts = encoded.get("time")
    if isinstance(ts, datetime):
        encoded["time"] = ts.isoformat()
    return encoded


def _post_to_ingest(payload: dict[str, Any]) -> bool:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{INGEST_BASE_URL}/ingest",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 201
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


@app.get("/health")
def health():
    db_ready = True
    try:
        db.fetch_vehicle_ids()
    except Exception:
        db_ready = False
    modules = {
        "kalman": True,
        "cnn_bilstm": models.sequence_ready,
        "lstm_autoencoder": models.ae_ready,
        "isolation_forest": bool(models.bundle),
        "dqn_charging": models.charging_model is not None,
        "cross_domain_reasoning": True,
        "can_intrusion_detector": models.can_detector is not None,
        "charging_session_forecaster": models.charging_forecaster is not None,
    }
    return {
        "status": "ok" if db_ready and all(modules.values()) else "degraded",
        "db": db_ready,
        "modules": modules,
    }


@app.get("/vehicles")
def vehicles():
    return {"vehicles": db.fetch_vehicle_ids()}


@app.get("/telemetry/latest")
def telemetry_latest(vehicle_id: str | None = None):
    row = db.fetch_latest(vehicle_id)
    if row is None:
        raise HTTPException(status_code=404, detail="no telemetry found")
    return encode_row(row)


@app.get("/telemetry/recent")
def telemetry_recent(
    vehicle_id: str | None = None,
    limit: int = Query(default=120, ge=1, le=1000),
):
    return {"items": [encode_row(row) for row in db.fetch_recent(vehicle_id, limit)]}


@app.get("/inference")
def inference(
    vehicle_id: str | None = None,
    limit: int = Query(default=80, ge=20, le=250),
):
    rows = db.fetch_recent(vehicle_id, limit)
    if not rows:
        raise HTTPException(status_code=404, detail="no telemetry found")
    target_vid = str(rows[-1].get("vehicle_id") or vehicle_id or "")
    rows, hold_info = _apply_sandbox_hold(target_vid, rows)
    result = models.predict(rows)
    latest = encode_row(rows[-1])
    return {
        "vehicle_id": latest["vehicle_id"],
        "time": latest["time"],
        "latest": latest,
        "sandbox_hold": hold_info,
        "anomaly": result.anomaly,
        "anomaly_score": result.anomaly_score,
        "autoencoder_anomaly": result.autoencoder_anomaly,
        "autoencoder_score": result.autoencoder_score,
        "estimated_range_km": result.estimated_range_km,
        "estimated_soc_pct": result.estimated_soc_pct,
        "soc_ci_90": result.soc_ci_90,
        "range_ci_90": result.range_ci_90,
        "failure_probability": result.failure_probability,
        "remaining_useful_life": result.remaining_useful_life,
        "model_status": result.model_status,
        "charging": {**result.charging, "nearest_station": _nearest_pune_station(latest.get("latitude"), latest.get("longitude"))},
        "inference_latency_ms": result.inference_latency_ms,
        "advisory_action": result.advisory_action,
        "reasoning_status": result.reasoning_status,
        "reasoning_summary": result.reasoning_summary,
        "reasoning": result.reasoning,
        "signals": result.signals,
        "explanations": result.explanations,
    }


@app.get("/fleet/summary")
def fleet_summary():
    latest_rows = db.fetch_fleet_latest()
    vehicles_list = []
    for row in latest_rows:
        rows = db.fetch_recent(row["vehicle_id"], limit=40)
        if not rows:
            continue
        rows, _hold = _apply_sandbox_hold(row["vehicle_id"], rows)
        result = models.predict(rows)
        vehicle = encode_row(rows[-1])
        vehicles_list.append({
            **vehicle,
            "estimated_soc_pct": result.estimated_soc_pct,
            "estimated_range_km": result.estimated_range_km,
            "soc_ci_90": result.soc_ci_90,
            "failure_probability": result.failure_probability,
            "anomaly": result.anomaly,
            "reasoning_status": result.reasoning_status,
            "reasoning_label": result.reasoning.get("label"),
            "signals": result.signals,
        })
    return {
        "vehicles": vehicles_list,
        "vehicle_count": len(vehicles_list),
        "at_risk_count": sum(v["reasoning_status"] == "investigate" for v in vehicles_list),
        "mean_soc_pct": round(sum(float(v.get("soc_reported") or 0) for v in vehicles_list) / len(vehicles_list), 1) if vehicles_list else None,
        "mean_battery_health_pct": round(sum(float(v.get("battery_soh") or 0) * 100 for v in vehicles_list) / len(vehicles_list), 1) if vehicles_list else None,
    }


@app.get("/research/evaluation")
def research_evaluation():
    path = MODEL_DIR / "evaluation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="model evaluation report not found; run the model training script")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/charging/stations/pune")
def pune_charging_stations():
    return {
        "city": "Pune, Maharashtra, India",
        "dataset": "Kaggle Indian EV Charging Stations + OpenChargeMap India",
        "count": len(PUNE_STATIONS),
        "stations": PUNE_STATIONS,
    }


@app.get("/routes/pune")
def pune_routes():
    path = MODEL_DIR / "pune_road_routes.json"
    routes = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"city": "Pune, Maharashtra, India", "routes": routes}


@app.get("/charging/forecast")
def charging_forecast(
    battery_capacity_kwh: float = Query(default=75.0, gt=0, le=250),
    charging_rate_kw: float = Query(default=7.2, gt=0, le=500),
    soc_start_pct: float = Query(default=30.0, ge=0, le=100),
    soc_target_pct: float = Query(default=80.0, ge=0, le=100),
    temperature_c: float = Query(default=25.0, ge=-50, le=100),
    vehicle_age_years: float = Query(default=2.0, ge=0, le=100),
    distance_since_charge_km: float = Query(default=100.0, ge=0, le=2000),
    vehicle_model: str = Query(default="unknown", max_length=80),
    charger_type: str = Query(default="unknown", max_length=80),
    user_type: str = Query(default="unknown", max_length=80),
):
    if soc_target_pct < soc_start_pct:
        raise HTTPException(status_code=422, detail="soc_target_pct must be at least soc_start_pct")
    try:
        result = models.forecast_charging_session({
            "Battery Capacity (kWh)": battery_capacity_kwh,
            "Charging Rate (kW)": charging_rate_kw,
            "State of Charge (Start %)": soc_start_pct,
            "State of Charge (End %)": soc_target_pct,
            "Temperature (°C)": temperature_c,
            "Vehicle Age (years)": vehicle_age_years,
            "Distance Driven (since last charge) (km)": distance_since_charge_km,
            "Vehicle Model": vehicle_model,
            "Charger Type": charger_type,
            "User Type": user_type,
        })
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "forecast": result,
        "execution": "advisory_only",
        "dataset": "Kaggle Electric Vehicle Charging Patterns",
        "confidence_note": "Chronological holdout performance is weak on this dataset; treat these values as illustrative estimates.",
    }


@app.post("/security/can/inference")
def can_inference(payload: dict[str, Any] = Body(...)):
    frames = payload.get("frames")
    if not isinstance(frames, list) or not 100 <= len(frames) <= 5000:
        raise HTTPException(status_code=422, detail="frames must contain between 100 and 5000 CAN records")
    if models.can_detector is None:
        raise HTTPException(status_code=503, detail="CAN intrusion model is not trained; run `npm run setup`")
    try:
        result = models.predict_can(frames)
        vehicle_id = payload.get("vehicle_id")
        if vehicle_id is not None:
            if not isinstance(vehicle_id, str) or not vehicle_id.strip() or len(vehicle_id) > 64:
                raise HTTPException(status_code=422, detail="vehicle_id must be a non-empty string of at most 64 characters")
            attached = db.store_can_anomaly_score(vehicle_id.strip(), result["intrusion_score"])
            if not attached:
                raise HTTPException(status_code=404, detail="no telemetry found for vehicle_id")
        result["vehicle_id"] = vehicle_id.strip() if isinstance(vehicle_id, str) else None
        result["telemetry_score_attached"] = vehicle_id is not None
        return result
    except HTTPException:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=f"invalid CAN frame window: {error}") from error


@app.get("/security/can/demo-presets")
def can_demo_presets():
    demo = models.load_can_demo_windows()
    return {
        "presets": [
            {
                "id": key,
                "source_capture": value.get("source_capture"),
                "split": value.get("split"),
                "frame_count": len(value.get("frames", [])),
            }
            for key, value in demo.items()
        ]
    }


@app.post("/security/can/demo-inject")
def can_demo_inject(payload: dict[str, Any] = Body(...)):
    """Run real held-out HCRL CAN test frames and optionally fuse with a vehicle's telemetry."""
    preset = str(payload.get("preset", "dos")).strip().lower()
    vehicle_id = str(payload.get("vehicle_id") or "EV-AURA-001").strip()
    attach = bool(payload.get("attach", True))
    demo = models.load_can_demo_windows()
    if preset not in demo:
        raise HTTPException(status_code=404, detail=f"unknown CAN demo preset '{preset}'; retrain models first")
    if models.can_detector is None:
        raise HTTPException(status_code=503, detail="CAN intrusion model is not trained")

    frames = demo[preset]["frames"]
    can_result = models.predict_can(frames)
    can_result["preset"] = preset
    can_result["source_capture"] = demo[preset].get("source_capture")
    can_result["split"] = demo[preset].get("split")
    can_result["sample_frames"] = frames[:6]

    if attach:
        attached = db.store_can_anomaly_score(vehicle_id, can_result["intrusion_score"])
        if not attached:
            raise HTTPException(status_code=404, detail=f"no telemetry found for {vehicle_id}")
        if can_result["intrusion_score"] >= 0.5:
            SANDBOX_HOLDS[vehicle_id] = {
                "scenario": f"can_{preset}",
                "expires_at": time.time() + 45.0,
                "overrides": {"can_anomaly_score": can_result["intrusion_score"]},
            }
        else:
            SANDBOX_HOLDS.pop(vehicle_id, None)
        _record_audit(
            vehicle_id,
            f"can_demo:{preset}",
            can_result["predicted_class"],
            "restrict_if_anomalous" if can_result["intrusion_score"] >= 0.5 else "nominal",
            f"HCRL window scored {can_result['predicted_class']} (score={can_result['intrusion_score']})",
        )
    can_result["vehicle_id"] = vehicle_id
    can_result["telemetry_score_attached"] = attach
    return can_result


@app.get("/security/audit-log")
def get_audit_log():
    return {"items": AUDIT_LOG}


@app.delete("/security/audit-log")
def clear_audit_log():
    AUDIT_LOG.clear()
    return {"cleared": True}


@app.post("/simulation/clear")
def simulation_clear(payload: dict[str, Any] = Body(default={})):
    vehicle_id = str(payload.get("vehicle_id") or "").strip()
    if vehicle_id:
        SANDBOX_HOLDS.pop(vehicle_id, None)
    else:
        SANDBOX_HOLDS.clear()
    return {"cleared": True, "vehicle_id": vehicle_id or "all"}


@app.post("/security/can/adversarial-test")
def can_adversarial_test(payload: dict[str, Any] = Body(...)):
    """Stress-test the CAN-IDS under timing jitter, payload noise, and rate evasion."""
    preset = str(payload.get("preset", "dos")).strip().lower()
    if models.can_detector is None:
        raise HTTPException(status_code=503, detail="CAN intrusion model is not trained")
    try:
        return models.stress_test_can_adversarial(preset)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/simulation/inject")
def simulation_inject(payload: dict[str, Any] = Body(...)):
    """Inject a co-simulated cyber-physical scenario (Table V) into the live vehicle stream."""
    vehicle_id = str(payload.get("vehicle_id") or "EV-AURA-001").strip()
    scenario = str(payload.get("scenario") or "benign").strip().lower()
    can_preset = str(payload.get("can_preset") or ("dos" if scenario == "cyber_attack" else "benign")).strip().lower()

    latest = db.fetch_latest(vehicle_id)
    if latest is None:
        raise HTTPException(status_code=404, detail=f"no telemetry found for {vehicle_id}")

    demo = models.load_can_demo_windows()
    can_result = None
    if can_preset in demo and models.can_detector is not None:
        frames = demo[can_preset]["frames"]
        can_result = models.predict_can(frames)
        can_result["sample_frames"] = frames[:6]
        can_score = float(can_result["intrusion_score"])
    else:
        can_score = 0.94 if scenario == "cyber_attack" else 0.02

    speed_kmh = 54.0
    v_ms = speed_kmh / 3.6
    p_motion = 0.18 * v_ms + 0.0009 * (v_ms ** 3) + 0.6
    voltage = 394.0
    current = round((p_motion * 1000.0) / voltage, 3)

    sample = {
        "time": datetime.now(timezone.utc).isoformat(),
        "vehicle_id": vehicle_id,
        "pack_voltage": voltage,
        "pack_current": current,
        "soc_reported": float(latest.get("soc_reported") or 72.0),
        "cell_temp_max": 29.5,
        "speed_kmh": speed_kmh,
        "odometer_km": float(latest.get("odometer_km") or 14254.0) + 0.02,
        "latitude": float(latest.get("latitude") or 18.5619),
        "longitude": float(latest.get("longitude") or 73.8768),
        "battery_soh": 0.94,
        "motor_temp": 58.0,
        "motor_vibration": 0.35,
        "power_consumption": round(p_motion, 3),
        "component_health": 0.93,
        "failure_probability": 0.08,
        "rul_score": 180.0,
        "maintenance_type": "Type 0",
        "acceleration_mps2": 0.0,
        "can_anomaly_score": can_score,
    }

    if scenario == "component_fault":
        # Thermal runaway + powertrain power mismatch + degraded component health, CAN benign
        sample["pack_current"] = round(current + 78.0, 3)
        sample["cell_temp_max"] = 56.4
        sample["motor_temp"] = 96.5
        sample["motor_vibration"] = 4.2
        sample["component_health"] = 0.34
        sample["failure_probability"] = 0.89
        sample["maintenance_type"] = "Type 2"
    elif scenario == "sensor_fault":
        # Sensor drift / extreme out-of-profile spike in non-power channel while power residual stays small & CAN benign
        sample["pack_voltage"] = 215.0
        sample["pack_current"] = round((p_motion * 1000.0) / 215.0, 3)
        sample["motor_vibration"] = 9.5
        sample["cell_temp_max"] = 44.0
    elif scenario == "cyber_attack":
        # Spoofed/anomalous telemetry + real HCRL CAN attack window while physical power residual remains small
        sample["pack_voltage"] = 210.0
        sample["pack_current"] = round((p_motion * 1000.0) / 210.0, 3)
        sample["motor_vibration"] = 8.8
        sample["cell_temp_max"] = 43.0
    elif scenario == "benign":
        SANDBOX_HOLDS.pop(vehicle_id, None)
        # Push a short steady-state sequence so a prior injected spike clears the 20-step window
        for offset_ms in (3, 2, 1):
            clean = dict(sample)
            clean["time"] = datetime.fromtimestamp(datetime.now(timezone.utc).timestamp() - offset_ms * 0.05, tz=timezone.utc).isoformat()
            _post_to_ingest(clean)
    else:
        raise HTTPException(status_code=422, detail=f"unknown scenario '{scenario}'")

    ingested = _post_to_ingest(sample)
    if not ingested:
        raise HTTPException(status_code=503, detail="ingestion service unreachable for scenario injection")

    hold = bool(payload.get("hold", True))
    if scenario != "benign" and hold:
        hold_fields = {
            k: sample[k]
            for k in (
                "pack_voltage", "pack_current", "cell_temp_max", "motor_temp",
                "motor_vibration", "power_consumption", "component_health",
                "failure_probability", "maintenance_type", "speed_kmh", "can_anomaly_score",
            )
        }
        SANDBOX_HOLDS[vehicle_id] = {
            "scenario": scenario,
            "expires_at": time.time() + 45.0,
            "overrides": hold_fields,
        }

    rows = db.fetch_recent(vehicle_id, 80)
    rows, hold_info = _apply_sandbox_hold(vehicle_id, rows)
    result = models.predict(rows)
    _record_audit(
        vehicle_id,
        f"cosim:{scenario}",
        result.reasoning.get("label", "unknown"),
        result.advisory_action,
        result.reasoning_summary,
    )
    return {
        "scenario": scenario,
        "can_preset": can_preset,
        "can_result": can_result,
        "ingested": ingested,
        "sandbox_hold": hold_info,
        "inference": {
            "vehicle_id": vehicle_id,
            "sandbox_hold": hold_info,
            "reasoning_status": result.reasoning_status,
            "reasoning_summary": result.reasoning_summary,
            "reasoning": result.reasoning,
            "advisory_action": result.advisory_action,
            "charging": {**result.charging, "nearest_station": _nearest_pune_station(latest.get("latitude"), latest.get("longitude"))},
            "signals": result.signals,
            "explanations": result.explanations,
            "soc_ci_90": result.soc_ci_90,
            "range_ci_90": result.range_ci_90,
        },
    }
