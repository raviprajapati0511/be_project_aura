# AURA-EV: Shared-Telemetry Intelligence for Electric Vehicles

**AURA-EV** (*Adaptive / Autonomous Unified Reasoning Architecture for Electric Mobility*) is a full-stack, research-grade EV fleet monitoring, predictive maintenance, safety-shielded smart charging, and CAN-bus cybersecurity platform. It implements the unified architecture proposed in our IEEE research paper: **"Beyond Isolated Models: A Shared-Telemetry Framework for Battery, Charging and Security Intelligence in EV"** (*Department of Computer Engineering, Army Institute of Technology, Pune*).

---

## Table of Contents
1. [Detailed Problem Statement](#1-detailed-problem-statement)
2. [Problems with Traditional Systems & Big EV OEM Comparison](#2-problems-with-traditional-systems--big-ev-oem-comparison)
3. [High-Tech Glossary (Every Technical Term Explained)](#3-high-tech-glossary-every-technical-term-explained)
4. [End-to-End Sensor-to-Dashboard Pipeline (With Concrete Examples)](#4-end-to-end-sensor-to-dashboard-pipeline-with-concrete-examples)
5. [All Kaggle Datasets & Road Geometry Sources](#5-all-kaggle-datasets--road-geometry-sources)
6. [Complete Breakdown of Every ML/RL Model & All Parameters Considered](#6-complete-breakdown-of-every-mlrl-model--all-parameters-considered)
7. [UI Features Explained (Teacher Presentation Walkthrough)](#7-ui-features-explained-teacher-presentation-walkthrough)
8. [Unique Selling Propositions (USPs) & Result Parameter Comparisons](#8-unique-selling-propositions-usps--result-parameter-comparisons)
9. [Current Tech Stack & Quick Start](#9-current-tech-stack--quick-start)
10. [Ready-to-Speak Teacher Presentation / Viva Script](#10-ready-to-speak-teacher-presentation--viva-script)

---

## 1. Detailed Problem Statement

Modern electric vehicles rely on multiple intelligent functions—estimating battery State of Charge (SoC) and driving range, tracking State of Health (SoH) and Remaining Useful Life (RUL), scheduling tariff- and grid-aware charging, detecting component faults, and defending internal CAN networks against cyberattacks.

Across **23 peer-reviewed studies (2025–2026)** reviewed in our paper, five core problems remain unsolved:

1. **Isolated Task Silos:** State estimation, charging control, maintenance, and intrusion detection are trained and evaluated on separate datasets with incompatible yardsticks. A battery thermal anomaly does not restrict charging control, and a CAN intrusion detector blind to vehicle kinematics cannot distinguish a failing sensor from a cyberattack.
2. **Duplicated Telemetry Preprocessing:** Overlapping signals (`pack_voltage`, `pack_current`, `cell_temp_max`, `speed_kmh`) are cleaned, windowed, and normalized separately by each subsystem, wasting compute and memory on embedded ECUs.
3. **Unresolved Anomaly Ambiguity:** Threshold rules or standalone anomaly detectors (e.g., Isolation Forest) emit only binary alerts (`normal` vs. `anomaly`). They cannot separate a **physical component fault**, a **sensor/communication fault**, and a **cyberattack**.
4. **Unsafe Learned Charging Policies:** Unconstrained Reinforcement Learning (RL) agents are sensitive to reward design—either refusing to charge (observed at `0.0%` target completion in our baseline DQN before shaping) or proposing fast-charging actions that violate thermal, battery-aging, or grid-peak limits.
5. **Accuracy-vs.-Deployability & Uncertainty Gaps:** Most studies report workstation point accuracy on random splits without measuring chronological generalization, calibrated uncertainty intervals, multi-module CPU latency/memory, or model quantization tradeoffs ($\Delta P$).

---

## 2. Problems with Traditional Systems & Big EV OEM Comparison

### Why Traditional & Legacy Systems Fall Short
- **Static Lookup BMS & Siloed ECUs:** Legacy Tier-1 Battery Management Systems (BMS) rely on fixed Equivalent Circuit Models (ECM) and lookup tables that drift as cells age. Powertrain diagnostics, OCPP charging, and gateway security sit on separate ECUs with zero shared reasoning.
- **Passive Cloud Telematics:** Conventional fleet dashboards log GPS coordinates and fault codes passively without uncertainty intervals, Explainable AI (XAI) drivers, or closed-loop charging overrides.

### What Big EV Companies Use vs. AURA-EV

| Dimension | Big EV OEM Platforms (Tesla, Rivian, BYD, Legacy Tier-1 Cloud+ECU) | Traditional Isolated Research Tools | AURA-EV (Our Unified Open Framework) |
| :--- | :--- | :--- | :--- |
| **Telemetry & Bus** | High-rate proprietary CAN-FD / Automotive Ethernet streamed via cellular TCU to closed OEM data lakes & OTA pipelines. | Fragmented CSV scripts or single-purpose OBD-II loggers with duplicated preprocessing. | **Unified validated HTTP + Socket.io + MySQL pipeline** sharing one feature representation across all 8 AI/ML modules. |
| **Battery State & Range** | Fleet-calibrated proprietary BMS physics + neural digital twins trained on millions of real pack-miles. | Standalone LSTM/CNN point estimators on single lab cell datasets. | **Causal Kalman + `ConvBiLSTM` + Split Conformal 90% CI** (and Causal LSTM baseline) showing calibrated `±` bounds. |
| **Fault vs. Attack Separation** | Hardware-isolated secure gateways (HSM/SecOC) + proprietary cloud triage. | Binary anomaly flag or network-only CAN IDS blind to physics. | **Physics-Informed Bayesian Reasoning (Eq. 13–14)** fusing power residual $\rho_t$, telemetry anomalies, and CAN-IDS scores. |
| **Smart Charging & Safety** | Proprietary thermal preconditioning & Supercharger orchestration in closed BMS firmware. | Static ToU rules or unshielded RL without deterministic BMS overrides. | **Kaggle-Session DQN + Deterministic Safety Shield** enforcing thermal, failure, **joint SoH/RUL aging**, grid-peak, and cyberattack overrides. |
| **Transparency & Edge Proof** | Closed-source firmware; internal benchmarks unavailable for academic reproduction. | Accuracy-only numbers; no latency, quantization, or adversarial tests. | **Open-source reproducible suite:** XAI saliency/drivers, INT8 $\Delta P$ quantization, CAN adversarial stress-testing, Pune road routing, and LaTeX/JSON exports. |

---

## 3. High-Tech Glossary (Every Technical Term Explained)

| Term | Plain-English Technical Explanation | How AURA-EV Uses It |
| :--- | :--- | :--- |
| **BMS (Battery Management System)** | Embedded controller monitoring pack voltage, current, cell temperatures, and enforcing safe charge/discharge limits. | Modeled via deterministic safety limits in `constrain_charging_action()` (`charging.py`). |
| **SoC (State of Charge)** | Remaining usable battery energy as a percentage (`0%–100%`), analogous to a fuel gauge. | Denoised and estimated by `Kalman + ConvBiLSTM` with `90%` conformal intervals. |
| **SoH (State of Health)** | Ratio (`0.0–1.0` or `0%–100%`) comparing current battery capacity to fresh factory capacity (degradation indicator). | Input feature to `ConvBiLSTM`, Failure RF, and our **joint SoH/RUL charging shield** (derates charging below `75%` SoH). |
| **RUL (Remaining Useful Life)** | Estimated remaining operational cycles/time before a component reaches end-of-life threshold. | Predicted by `RandomForestRegressor` and checked by the charging guard (`RUL < 40` triggers `3.3 kW` derating). |
| **OBD-II / CAN-Bus** | **Controller Area Network**—the real-time broadcast serial bus connecting vehicle ECUs via frames containing `Timestamp`, `CAN ID` (arbitration ID), `DLC` (Data Length Code `0–8`), and `Data` (8 hex payload bytes). | `can_ids.py` extracts 13 statistical/entropy/timing features per `100`-frame CAN window to detect intrusions. |
| **Kalman Filter (Causal)** | Recursive state estimator combining prior state predictions with noisy measurements to suppress sensor jitter using only past/current samples (no future look-ahead). | `kalman_smooth()` denoises all 11 standardized telemetry features before sequence inference. |
| **1D-CNN + BiLSTM (`ConvBiLSTM`)** | Hybrid neural network: 1D Convolutions extract local short-term sensor patterns (`k=3`), and Bidirectional LSTM captures temporal trends across the 20-step window. | Primary SoC & Range Proxy estimator (`6.35 pp` SoC MAE vs. `21.89 pp` noisy sensor baseline). |
| **Causal LSTM** | Unidirectional LSTM looking strictly backward in time (zero future-step dependency, deployable in real-time onboard ECUs). | Benchmarked in `evaluation.json` (`16.11 pp` MAE) against `ConvBiLSTM`. |
| **Split Conformal Prediction** | Distribution-free statistical calibration on a held-out calibration slice that wraps point predictions with guaranteed empirical error bounds (e.g., `90%` coverage). | Outputs `±13.64 pp` SoC and `±64.83 km` Range intervals (`90.28%` empirical SoC test coverage). |
| **LSTM Autoencoder** | Unsupervised sequence neural network trained to compress and reconstruct normal 20-step windows; high reconstruction Mean Squared Error (MSE) flags anomalies. | `TelemetryAutoencoder` (`latent_dim=16`) scores recent-step MSE in `ml.py`. |
| **Isolation Forest** | Unsupervised ensemble of random partition trees; anomalies isolate in fewer splits (shorter path length $h(\mathbf{x})$). | Scores multivariate point anomalies (`100` trees, `contamination=0.04`). |
| **DQN (Deep Q-Network) & MDP** | Reinforcement Learning agent solving a sequential **Markov Decision Process** by learning expected discounted returns $Q(s,a)$ across states, actions, and multi-objective rewards. | Chooses `0.0`, `3.3`, or `7.2 kW` charging based on SoC, tariff, grid load, renewable share, and departure target. |
| **Safety Shield / Action Masking** | Deterministic post-policy filter verifying that an AI/RL action never violates physical or security constraints. | Overrides DQN to `defer` (`0 kW`) on `suspected_attack`, `temp ≥ 55°C`, or `failure ≥ 0.85`, and `3.3 kW` on aging/anomalies. |
| **Physics-Informed Residual ($\rho_t$)** | Normalized discrepancy between electrical power ($P_t = V_t I_t / 1000$) and kinematic motion power ($\hat{P}_t$ from speed and acceleration). | Core cross-domain signal (`Eq. 13`): large $|\rho_t| \ge 2.0$ indicates a real physical mismatch rather than network-only spoofing. |
| **Naive-Bayes Fusion (Eq. 14)** | Probabilistic fusion $P(c \mid \mathbf{e}_t) \propto P(c)\prod_i P(e_{i,t} \mid c)$ updating hypothesis likelihoods across evidence channels. | Outputs posterior probabilities over `benign`, `sensor_or_communication_fault`, `component_fault`, and `suspected_attack`. |
| **XAI (Explainable AI)** | Techniques attributing a model's output back to individual input features so human operators understand *why* an alert fired. | Uses **Gradient $\times$ Input saliency** on `ConvBiLSTM` and importance-weighted shifts on Random Forests. |
| **Dynamic INT8 Quantization ($\Delta P$)** | Compressing 32-bit floating-point (`FP32`) neural weights to 8-bit integers (`INT8`) for edge ECUs and measuring accuracy/size change $\Delta P = P_{\text{orig}} - P_{\text{opt}}$. | Shrinks `ConvBiLSTM` by `54.5%` (`95.86 KB` → `43.66 KB`) with only `0.0039 pp` MAE change. |
| **Adversarial Evasion Stress-Test** | Perturbing attack inputs (timing jitter, payload noise, rate throttling) to verify whether an IDS can still detect disguised attacks. | `stress_test_can_adversarial()` tests `dos`, `fuzzy`, `rpm_spoofing`, and `gear_spoofing` resilience. |
| **OSRM Road-Snapping** | Open Source Routing Machine snapping raw GPS waypoints onto real OpenStreetMap road networks and intersections. | Generates `418–769` street-level Pune coordinates per vehicle (`pune_road_routes.json`) so cars stay strictly on roads. |

---

## 4. End-to-End Sensor-to-Dashboard Pipeline (With Concrete Examples)

Here is the exact lifecycle of a single telemetry reading from sensor/simulator capture all the way to live dashboard intelligence:

### Step 1: Sensor Capture / Telemetry Replay (`services/simulator/aura_simulator.py`)
The simulator reads a telemetry sample from Kaggle `EVIoT-PredictiveMaint` (or generates physics telemetry in `SIM_MODE=synthetic`), advances the vehicle along its **OSRM road-snapped Pune corridor** using `Driving_Speed`, and sends an HTTP `POST` every `1000 ms`:

```json
{
  "time": "2026-12-14T10:05:12.400000+00:00",
  "vehicle_id": "EV-AURA-001",
  "pack_voltage": 389.4,
  "pack_current": 31.2,
  "soc_reported": 78.4,
  "cell_temp_max": 33.8,
  "speed_kmh": 46.5,
  "odometer_km": 14258.92,
  "latitude": 18.585115,
  "longitude": 73.877083,
  "battery_soh": 0.94,
  "motor_temp": 61.2,
  "motor_vibration": 0.42,
  "power_consumption": 12.15,
  "component_health": 0.91,
  "failure_probability": 0.08,
  "rul_score": 195.0,
  "maintenance_type": "Type 0",
  "acceleration_mps2": 0.14
}
```

### Step 2: Ingestion Firewall, Validation & Streaming (`services/ingest/src/server.js`)
Express receives `POST /ingest` (`64 KB` JSON cap):
1. **Rate Limiter:** Checks per-IP sliding window (`120 req/min`); rejects excess bursts with HTTP `429` (`rate_limited += 1`).
2. **Physical Schema Guard (`validateTelemetry`):** Rejects impossible sensor values (`pack_voltage` outside `0–600 V`, `pack_current` outside `-400..400 A`, `soc_reported` outside `0–100%`, `cell_temp_max` outside `-50..120 °C`, `speed_kmh` outside `0–400 km/h`, invalid GPS) with HTTP `400` (`rejected_payloads += 1`) and logs the event to `recent_events`.
3. **Persistence & Real-Time Push:** Executes a parameterized `INSERT INTO vehicle_telemetry` in **MySQL 8** (`aura_ev` database, indexed by `(vehicle_id, time DESC)`), returns `201 Created`, and immediately broadcasts `telemetry:new` over **Socket.io** to all connected browsers.

### Step 3: Shared Windowing & Multi-Model ML Inference (`services/api/app/ml.py`)
When the dashboard requests `GET /inference?vehicle_id=EV-AURA-001` (or `POST /security/can/demo-inject` attaches a CAN score):
1. **Shared Feature Extraction:** Fetches the latest `20` telemetry rows for `EV-AURA-001`, fills any missing optional sensor with training medians, and builds a `(20, 11)` matrix.
2. **Causal Kalman Smoothing + Standardization:** Standardizes using training `(mean, scale)` and runs `kalman_smooth()` recursively across the 20 steps.
3. **Parallel ML Heads Run on the Same Window:**
   - **`ConvBiLSTM`** outputs denoised SoC (`79.1%`) and Range Proxy (`214.6 km`), wrapped with **90% Conformal CI** (`±13.64 pp`, `±64.83 km`), plus **Gradient $\times$ Input XAI saliency** drivers.
   - **`TelemetryAutoencoder`** reconstructs the window and checks MSE on the latest 3 timesteps against `ae_threshold`.
   - **`IsolationForest`**, **`Failure RF`**, and **`RUL RF`** evaluate the current feature vector and rank **XAI health drivers**.
4. **Optional CAN-IDS Fusion (`can_ids.py`):** If 100 CAN frames arrive via `POST /security/can/inference` (example below), `RandomForestClassifier` scores `benign`, `dos`, `fuzzy`, `rpm_spoofing`, `gear_spoofing` and attaches `can_anomaly_score` (`0.0–1.0`):

```json
{
  "vehicle_id": "EV-AURA-001",
  "frames": [
    {"timestamp": 1478198376.3894, "can_id": "0316", "dlc": 8, "data": ["05","21","68","09","21","21","00","6f"]}
  ]
}
```

### Step 4: Physics-Informed Bayesian Reasoning & Safety-Shielded Charging (`reasoning.py`, `charging.py`)
- **Example A — Physical Component Fault:** Vehicle moves at `54 km/h` ($\hat{P}_t = 6.3\text{ kW}$), yet pack draws $+78\text{ A}$ extra ($P_t \approx 37.0\text{ kW}$) → $|\rho_t| = |37.0 - 6.3|/4.0 = 7.68\sigma \ge 2.0\sigma$, `cell_temp_max = 56.4°C`, while CAN score is `0.0` (benign). Bayesian posterior peaks on **`component_fault`** (`~84%`) → Safety Shield overrides DQN and enforces **`defer` (`0 kW`)**.
- **Example B — Cyberattack:** Telemetry shows anomalous vibration/voltage (`ae_score` high), physical power residual stays small ($|\rho_t| < 2.0\sigma$), and HCRL DoS CAN frames score `1.0`. Bayesian posterior peaks on **`suspected_attack`** (`~86%`) → Safety Shield locks charging to **`defer` (`0 kW`)** and logs the incident to `/security/audit-log`.

### Step 5: Live Dashboard Rendering (`services/web/`)
Socket.io updates vehicle position on the **Pune Satellite Hybrid map**, sparklines, and activity table instantaneously, while `/inference` updates the conformal CI badges, $\rho_t$ gauge, posterior bars, XAI drivers, nearest Kaggle Pune charger, and audit log.

---

## 5. All Kaggle Datasets & Road Geometry Sources

| Dataset | Kaggle Slug | Size / Split | Used For |
| :--- | :--- | :--- | :--- |
| **EVIoT-PredictiveMaint (v1)** | `datasetengineer/eviot-predictivemaint-dataset` | 175,393 raw (`25,000` chronological sample) | Telemetry replay, `ConvBiLSTM`, `CausalLSTM`, `TelemetryAutoencoder`, `IsolationForest`, Failure RF, RUL RF |
| **EV Charging Patterns** | `valakhorasani/electric-vehicle-charging-patterns` | 1,320 raw (`1,131` cleaned; 80/20 split) | `charging_forecaster` (`RandomForestRegressor`) & `EVChargingEnv` DQN training episodes |
| **HCRL Car-Hacking Dataset** | `pranavjha24/car-hacking-dataset` | 5 captures (`122,902` train / `26,341` test 100-frame windows; 70/15/15 purged split) | 5-class CAN-IDS, live HCRL demo presets, & adversarial evasion stress-tests |
| **EV Charging Stations in India** | `saketpradhan/electric-vehicle-charging-stations-in-india` | 1,547 Indian stations | Merged & snapped into **42 Pune EV charging stations** (`pune_charging_stations.json`) |
| **EV Charging Stations in India – OpenChargeMap** | `deepeshkansotia/ev-charging-stations-in-india-openchargemap` | 1,000 Indian stations | Cross-verified & merged into Pune station lookup + nearest-charger distance |
| **Pune Street Polylines** | `router.project-osrm.org` (OpenStreetMap) | `418–769` street points per car | 5 independent road-snapped Pune corridors (`pune_road_routes.json`) |

---

## 6. Complete Breakdown of Every ML/RL Model & All Parameters Considered

### Model 1: SoC & Range Estimator (`ConvBiLSTM` + `CausalLSTM` + Split Conformal + INT8 Quantization)
- **Input Features (`11` channels $\times$ `SEQ_LEN = 20` timesteps):**
  1. `pack_voltage` (V)
  2. `pack_current` (A)
  3. `soc_reported` (%) *(training injects $\mathcal{N}(0, 0.07)$ standardized sensor noise so denoising is non-trivial)*
  4. `battery_soh` (`0–1`)
  5. `cell_temp_max` (°C)
  6. `motor_temp` (°C)
  7. `motor_vibration`
  8. `power_consumption` (kW)
  9. `speed_kmh` (km/h)
  10. `component_health` (`0–1`)
  11. `acceleration_mps2` ($\text{m/s}^2$)
- **Architecture & Hyperparameters (`train_models.py`, `ml.py`):**
  - Preprocessing: `kalman_smooth` (`process_var=0.02`, `measurement_var=0.15`) after `(x - mean) / scale`.
  - `ConvBiLSTM`: `Conv1d(11→32, k=3, p=1) → ReLU → Conv1d(32→32, k=3, p=1) → ReLU → BiLSTM(32→32, bidirectional=True) → Linear(64→32) → ReLU → Linear(32→2)`.
  - `CausalLSTM` baseline: unidirectional `LSTM(11→40) → Linear(40→24) → ReLU → Linear(24→2)`.
  - Training: `SmoothL1Loss`, `Adam(lr=0.001)`, `batch_size=512`, `epochs=6`, gradient clip `1.0`, chronological `68%` train / `12%` conformal calibration / `20%` test.
  - Conformal Quantiles (`alpha=0.10`): `q_soc = 13.635 pp`, `q_range = 64.83 km`.
  - Dynamic INT8 Quantization: `torch.ao.quantization.quantize_dynamic(model, {nn.LSTM, nn.Linear}, dtype=torch.qint8)`.

### Model 2: Sequence Anomaly Detector (`TelemetryAutoencoder`)
- **Input:** Same `(20, 11)` Kalman-smoothed standardized tensor.
- **Architecture & Hyperparameters:** `LSTM Encoder(11→16)` → repeat latent vector 20 steps → `LSTM Decoder(16→16) → Linear(16→11)`.
- **Training & Scoring:** `MSELoss`, `Adam(lr=0.002)`, `epochs=5`; threshold calibrated at 96th percentile of calibration MSE (`0.19394`, live operational gate `max(raw*1.65, 0.32)` over the latest 3 timesteps for instant fault recovery).

### Model 3: Tabular Anomaly & Maintenance Suite (`health_models.joblib`)
- **Input:** Same `11` telemetry features (standardized for Isolation Forest; raw median-imputed for Random Forests) on `80/20` chronological split.
- **Models & Hyperparameters:**
  - `IsolationForest`: `n_estimators=100`, `contamination=0.04`, `random_state=42`.
  - `RandomForestClassifier` (Failure probability): `n_estimators=40`, `min_samples_leaf=4`, `class_weight="balanced"`.
  - `RandomForestRegressor` (RUL score): `n_estimators=40`, `min_samples_leaf=4`.

### Model 4: Smart Charging RL Agent (`DQN` + Safety Shield in `charging.py`)
- **State Observation (`6` parameters normalized to `[0, 1]`):**
  1. `soc` (`0–1`)
  2. `price_norm` (`tariff / 0.5`; off-peak `0.12`, mid `0.21`, peak `0.32` USD/kWh)
  3. `grid_load` (`0.46` base, `0.80` during 17:00–21:00 peak)
  4. `renewable` (`0–0.75` solar curve)
  5. `hour_norm` (`hour / 24.0`)
  6. `target_soc` (sampled from Kaggle `ev_charging_patterns.csv`)
- **Action Space (`3` discrete levels):** `0 = defer (0.0 kW)`, `1 = slow/derated (3.3 kW)`, `2 = normal fast (7.2 kW)`.
- **Multi-Objective Reward Function:**
  $$r_t = 26.0 \cdot (\text{SoC}_{t+1} - \text{SoC}_t) - 0.85 \cdot c_t - 1.5 \cdot p^{\text{peak}}_t - 1.2 \cdot d_t + r_{\text{terminal}}$$
  where $d_t = 0.015 (P_t / 7.2)^2 (1 + 3\max(0, \text{SoC}_t - 0.80))$ models C-rate/high-SoC battery degradation.
- **DQN Hyperparameters:** `MlpPolicy`, `learning_rate=0.0005`, `buffer_size=12000`, `learning_starts=800`, `batch_size=64`, `gamma=0.98`, `exploration_fraction=0.45`, `target_update_interval=250`, `35,000` timesteps.
- **Deterministic Safety Shield (`constrain_charging_action`):**
  - Enforces **`0 kW` (`defer`)** if `security_restrict` (`suspected_attack`), `cell_temp_c >= 55.0°C`, `failure_probability >= 0.85`, or `soc >= target`.
  - Enforces **`<= 3.3 kW` (`derate`)** if `anomaly`, `cell_temp_c >= 48.0°C`, `failure_probability >= 0.65`, **`battery_soh < 0.75`**, **`remaining_useful_life < 40.0`**, or `grid_load + 7.2/24 > 0.98`.

### Model 5: Charging Session Forecaster (`charging_forecaster.joblib`)
- **Features Considered (`10`):** `Battery Capacity (kWh)`, `Charging Rate (kW)`, `State of Charge (Start %)`, `State of Charge (End %)`, `Temperature (°C)`, `Vehicle Age (years)`, `Distance Driven (since last charge) (km)` + categorical `Vehicle Model`, `Charger Type`, `User Type` (`OneHotEncoder`).
- **Targets (`2`):** `Energy Consumed (kWh)` and `Charging Duration (hours)`.
- **Hyperparameters:** `RandomForestRegressor(n_estimators=160, min_samples_leaf=2, max_features=0.9)` on `80/20` chronological split by start time.

### Model 6: CAN-Bus Intrusion Detector (`can_intrusion.joblib`, `can_ids.py`)
- **Windowing:** `WINDOW_FRAMES = 100` sequential CAN frames.
- **Features Considered (`13`):** `message_rate_hz`, `mean_interarrival_ms`, `std_interarrival_ms`, `max_interarrival_ms`, `unique_id_count`, `id_entropy_bits` ($-\sum p_i \log_2 p_i$), `zero_id_fraction`, `dominant_id_fraction`, `mean_dlc`, `std_dlc`, `payload_mean`, `payload_std`, `payload_zero_fraction`.
- **Hyperparameters:** `RandomForestClassifier(n_estimators=180, min_samples_leaf=2, class_weight="balanced_subsample", max_features=0.9)` trained on `70/15/15` per-capture, per-class purged chronological splits across `5` classes (`benign`, `dos`, `fuzzy`, `rpm_spoofing`, `gear_spoofing`).

### Model 7: Cross-Domain Reasoning Layer (`reasoning.py`)
- **Inputs:** `pack_voltage`, `pack_current`, `speed_kmh`, `acceleration_mps2`, `telemetry_anomaly` (IF + AE), `failure_probability`, and `can_anomaly_score`.
- **Physics Model (Eq. 13):**
  $$\hat{P}_t = \max\left(0.25,\; 0.18 v_t + 0.0009 v_t^3 + 0.6 + 0.08 a_t v_t\right), \quad \rho_t = \frac{P_t - \hat{P}_t}{\sigma_P}$$
  with $|\rho_t| \ge 2.0$ flagging `physical_deviation`.
- **Bayesian Fusion (Eq. 14):** Updates priors (`benign: 0.64`, `sensor_or_communication_fault: 0.14`, `component_fault: 0.14`, `suspected_attack: 0.08`) using Table V conditional likelihoods.

---

## 7. UI Features Explained (Teacher Presentation Walkthrough)

| Dashboard Section | What It Shows | How It Works Under the Hood (Explain to Faculty) |
| :--- | :--- | :--- |
| **Top Status Bar & Vehicle Selector** | `Ingestion` (Socket.io) & `AI Engine` (FastAPI) live badges + vehicle switcher. | Maintains persistent WebSocket + `/health` polling so operators see immediately if any microservice disconnects. |
| **8 Telemetry & Conformal Cards (`#vehicle`)** | SoC (`± pp`), Range (`± km`), Voltage/Current, Cell Temp, SoH, Failure Risk, RUL, Motor Temp. | Combines live Socket.io telemetry with `ConvBiLSTM` outputs and calibrated `90%` Split Conformal uncertainty bands. |
| **Fleet Overview Table (`#fleet`)** | All 5 vehicles (`EV-AURA-001`–`005`) with SoC, SoH, failure risk, speed, and `Nominal`/`Review` badges. | Calls `GET /fleet/summary` every 10s running full ML + reasoning per vehicle; clicking any row switches the entire dashboard. |
| **Separate Per-Car Pune Satellite Map (`#route`)** | Dedicated zoomed-in **Esri Satellite Hybrid** (or Google-style Street / Dark) view for the selected car (`Car 001`–`Car 005` tabs) + `42 ⚡` Pune chargers + optional `All 5 Cars` view. | Each car drives strictly on its own OSRM road-snapped Pune corridor; clicking `⚡` markers or car pins inspects real Kaggle Pune stations. |
| **System Intelligence (`#insights`)** | Working hypothesis badge, **Physics Residual Gauge ($\rho_t$)**, **Bayesian Posterior bars**, **XAI SoC & Risk Drivers**, and active alert cards. | Plots Eq. (13) $|\rho_t|$ relative to the `[-2σ, +2σ]` nominal band, Eq. (14) posteriors, and `ConvBiLSTM` saliency + RF drivers. |
| **Smart Charging Plan (`#charging`)** | DQN power recommendation, tariff/grid/renewable context, **Nearest Kaggle Pune Charger** (`km` & `kW`), Safety Shield alerts, and session forecaster. | Runs `DQN` + `constrain_charging_action()` (including joint SoH/RUL aging protection) and Haversine matching against 42 Pune stations. |
| **Security & Fault Sandbox (`#security`)** | Live Ingest Firewall probes (`Invalid Payload`, `Malformed JSON`), **4 Table V Co-Sim scenarios** (45s hold), **5 HCRL CAN presets**, raw CAN frame table, **Adversarial Stress-Test**, and **Audit Log**. | Tests HTTP `/ingest` rejection, feeds real held-out HCRL CAN frames through `can_intrusion.joblib`, pins faults/attacks across simulator ticks, and logs every action (Sec. XI.D). |
| **Trends & Telemetry Stream (`#activity`)** | Live 120-sample sparklines (SoC, Cell Temp, Pack Current) + searchable, pausable stream + **Export CSV**. | Streams Socket.io events into a rolling 120-point window with client-side CSV generation. |
| **Research Results & Ablations (`#research`)** | Interactive ablation bars, **5×5 CAN-IDS & 4×4 Table V Confusion Matrices**, **INT8 $\Delta P$ metrics**, scorecard, and **JSON / Markdown / IEEE LaTeX** exports. | Reads `evaluation.json` via `GET /research/evaluation` so every claim in the paper is verifiable live in the UI. |

---

## 8. Unique Selling Propositions (USPs) & Result Parameter Comparisons

### Core USPs
1. **Cross-Domain Cyber-Physical Disambiguation (Table V):** Separates `component_fault`, `sensor_or_communication_fault`, and `suspected_attack` instead of ambiguous binary anomaly flags.
2. **Closed-Loop Safety-Shielded RL + Joint SoH/RUL Guard:** Deterministic BMS thermal, failure, aging, grid, and security limits always override learned DQN actions.
3. **Split Conformal 90% Uncertainty Intervals:** Calibrated confidence bounds (`±13.64 pp` SoC, `±64.83 km` Range) on every prediction.
4. **Built-In XAI Feature Attribution:** Live `ConvBiLSTM` gradient saliency, Failure RF drivers, and CAN-IDS feature rankings.
5. **CAN Adversarial Evasion Stress-Testing:** Probes IDS resilience under $\pm 35\%$ timing jitter, payload-tail noise, and $2\times$ rate throttling.
6. **Edge-AI INT8 Quantization Benchmark ($\Delta P$):** Directly quantifies footprint reduction (`-54.5%`) vs. MAE change (`0.0039 pp`).
7. **Road-Snapped Pune Digital Twin & 1-Click Teacher Sandbox:** Real Pune streets, 42 Kaggle Pune chargers, 45s demo scenario hold, audit logging, and IEEE LaTeX export.

### Measured Result Parameter Comparison ([evaluation.json](file:///C:/Users/rajma/OneDrive/Desktop/project_resume/services/api/models/evaluation.json))

| Task / Metric | Traditional / Baseline Result | AURA-EV Result | Improvement / Impact |
| :--- | :--- | :--- | :--- |
| **SoC Estimation MAE** (`5,000` test windows) | `21.89 pp` (Noisy Sensor)<br>`16.11 pp` (Causal LSTM) | **`6.35 pp`** (`Kalman + ConvBiLSTM`) | **-71.0% MAE** vs. noisy sensor;<br>**-60.6% MAE** vs. Causal LSTM |
| **SoC Estimation RMSE** | `36.30 pp` (Noisy Sensor)<br>`23.37 pp` (Causal LSTM) | **`8.43 pp`** (`Kalman + ConvBiLSTM`) | **-76.8% RMSE** vs. noisy sensor |
| **Uncertainty Calibration** (90% Target) | Point estimate only (`N/A`) | **`90.28%` SoC coverage** (`±13.64 pp`)<br>**`89.0%` Range coverage** (`±64.83 km`) | Guaranteed calibrated intervals |
| **Smart Charging Completion** (`100` Kaggle episodes) | `0.0%` (Prior unshaped DQN)<br>`35.0%` (Rule baseline) | **`70.0%`** (Kaggle Raw DQN)<br>**`72.0%`** (Shielded DQN) | **>2× completion** vs. rule baseline; **`0.0` grid violations** |
| **Anomaly Precision / Recall** (`EVIoT` proxy) | `0.0596` prec / `0.0267` rec (Isolation Forest) | **`0.1271` prec** (LSTM Autoencoder)<br>**`0.3786` rec** (Cross-domain fusion) | **2.1× precision**; **14.2× recall** with fusion |
| **CAN Intrusion Detection** (`26,341` test windows) | — | **`0.9976` Macro F1** (`DoS 1.000`, `Benign 0.9993`, `Fuzzy 0.9962`, `Gear 0.9963`, `RPM 0.9963`) | **`0.9987` Binary Intrusion F1** (`0.9999` precision) |
| **Table V Co-Sim Reasoning** (`400` episodes) | `50.0%` accuracy / `0.375` F1 (No-exchange baseline) | **`100.0%` accuracy / `1.000` Macro F1** | **+50.0 pp accuracy** resolving faults vs. attacks |
| **Edge INT8 Quantization ($\Delta P$)** | `95.86 KB` (FP32 `ConvBiLSTM`) | **`43.66 KB`** (Dynamic INT8) | **`-54.5%` model size**, `ΔMAE = 0.0039 pp` |
| **Unified Multi-Module Serving** (CPU) | Separate isolated pipelines | **`193.4 ms` p50 / `231.1 ms` p95** (`167.3 MB` RSS) | All 8 AI/ML modules in one API |

> **Research Integrity Note:** `EVIoT-PredictiveMaint` `Failure_Probability` and `RUL` labels exhibit near-zero feature correlation in the published Kaggle dataset (`Failure F1 = 0.0221`), and the `Charging Patterns` session regressor shows weak chronological $R^2$ (`-0.016`). Range estimates use a documented energy/speed proxy, charging RL uses a 15-min simulated grid/tariff environment seeded by Kaggle session distributions, and Table V reasoning benchmarks combine co-simulated physics faults with held-out HCRL CAN test windows.

---

## 9. Current Tech Stack & Quick Start

- **Frontend (`services/web`):** React `18.3.1`, Vite `8.2.2`, Tailwind CSS `3.4.10`, `socket.io-client` `4.7.5`, `leaflet` + Esri Satellite Hybrid / Street & OSM tiles
- **Ingestion (`services/ingest`):** Node.js, Express `4.19.2`, Socket.io `4.7.5`, `mysql2` `3.11.0`
- **Database (`db/`):** MySQL `8.0` / `8.4` (`aura_ev.vehicle_telemetry`)
- **ML, RL & API (`services/api`):** Python `3.11`, FastAPI, Uvicorn, PyTorch (`ConvBiLSTM`, `CausalLSTM`, `TelemetryAutoencoder`, `torch.ao.quantization`), scikit-learn, Gymnasium & Stable-Baselines3 (`DQN`), Pandas, NumPy, Joblib, `psutil`

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
npm install
npm run setup        # downloads datasets & trains all models
npm run start:local  # starts ingest (:4000), api (:8000), web (:5173), sim (with local MySQL)
```
Open **<http://127.0.0.1:5173/>** (or <http://localhost:5173/>).

### Key API Endpoints
- **Ingest (`:4000`):** `GET /healthz`, `POST /ingest`, `GET /security/summary`
- **ML API (`:8000`):** `GET /health`, `GET /vehicles`, `GET /telemetry/recent`, `GET /inference`, `GET /fleet/summary`, `GET /research/evaluation`, `GET /charging/stations/pune`, `GET /routes/pune`, `GET /charging/forecast`, `POST /security/can/inference`, `GET /security/can/demo-presets`, `POST /security/can/demo-inject`, `POST /security/can/adversarial-test`, `GET /security/audit-log`, `POST /simulation/inject`, `POST /simulation/clear`

---

## 10. Ready-to-Speak Teacher Presentation / Viva Script

> **1. Hook & Problem Statement (~45 sec)**  
> *"Good morning/afternoon respected faculty members. Our final-year project is **AURA-EV** — Adaptive Unified Reasoning Architecture for Electric Mobility, implementing our research paper 'Beyond Isolated Models'.  
> In current EV literature and legacy automotive systems, battery SoC estimation, smart charging, predictive maintenance, and CAN-bus cybersecurity are developed in isolation. Because these modules don't share telemetry or exchange evidence, a security detector blind to vehicle physics can confuse a failing sensor with a cyberattack, and an RL charger won't know when a battery is thermally stressed or under attack. AURA-EV solves this with one shared-telemetry pipeline and a physics-informed cross-domain reasoning layer."*
>
> **2. Sensor Pipeline, Kaggle Data & Pune Fleet (~45 sec)**  
> *"When sensor telemetry enters our pipeline, it is schema- and range-validated by our Node.js Express firewall, stored in MySQL 8, broadcast over Socket.io, and processed once by a causal Kalman filter and FastAPI ML engine running 8 AI modules together. Every module uses real Kaggle datasets—EVIoT for battery/motor telemetry, EV Charging Patterns for our DQN charging agent and session forecaster, HCRL Car-Hacking captures for CAN intrusion detection, and two Indian EV Charging Station datasets giving us 42 real Pune chargers. Each of our 5 cars drives on separate OSRM road-snapped Pune corridors—such as AIT/Dighi to Viman Nagar and Hinjewadi to Baner."*
>
> **3. Live UI Demo (~90 sec)**  
> *"On the live dashboard:  
> - Top cards display real-time SoC and Range with **Split Conformal 90% confidence intervals**, not bare guesses.  
> - In the **Pune Live Map**, we switch between **Car 001 through Car 005** on realistic Satellite Hybrid imagery alongside the 42 Pune charging stations.  
> - In **System Intelligence**, our **Physics Residual Gauge ($\rho_t$)** compares measured pack power against motion power, alongside **Bayesian posterior bars** and **XAI feature drivers**.  
> - Now in the **Security & Fault Sandbox**, I can test the ingestion firewall (`Invalid Payload` / `Malformed JSON`), inject a **Component Fault** (where $|\rho_t|$ crosses $2\sigma$ while CAN stays benign, causing our Safety Shield to defer charging), or inject **Cyberattack + CAN** (which scores real held-out HCRL DoS frames at `1.0` while power physics stays consistent, diagnosing `suspected_attack`, locking charging to `defer`, and logging the action in our Audit Log). We can also run a live **Adversarial Stress-Test** against timing jitter and rate throttling.  
> - Finally, in **Research Results**, our chronological ablations show SoC MAE dropping from `21.89 pp` to `6.35 pp`, Shielded DQN doubling target completion (`35%` → `72%`) with zero violations, CAN-IDS at `0.9976` macro F1, and Dynamic INT8 quantization cutting model size by `54.5%`."*
>
> **4. Conclusion (~20 sec)**  
> *"Overall, AURA-EV proves our paper's hypothesis end-to-end: sharing one telemetry stream and fusing vehicle kinematics with AI resolves fault-vs.-attack ambiguity, enforces deterministic charging safety, and runs in ~193 ms median latency on CPU. Thank you—we are ready for questions."*
