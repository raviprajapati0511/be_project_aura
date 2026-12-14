# AURA-EV: Shared-Telemetry Intelligence for Electric Vehicles

**AURA-EV** (*Adaptive / Autonomous Unified Reasoning Architecture for Electric Mobility*) is a full-stack, research-oriented EV fleet monitoring, predictive maintenance, safety-shielded smart charging, and CAN-bus cybersecurity platform. It implements the unified framework proposed in our IEEE-style research paper, **"Beyond Isolated Models: A Shared-Telemetry Framework for Battery, Charging and Security Intelligence in EV"** (Department of Computer Engineering, Army Institute of Technology, Pune).

---

## 1. Detailed Problem Statement

Modern electric vehicles rely on multiple machine learning functions—estimating battery State of Charge (SoC) and driving range, forecasting State of Health (SoH) and Remaining Useful Life (RUL), scheduling cost- and grid-aware charging, detecting component faults, and defending in-vehicle CAN networks against cyberattacks.

Across **23 peer-reviewed studies (2025–2026)** analyzed in our paper, five core research and engineering gaps persist:

1. **Isolated Task Silos:** State estimation, charging optimization, predictive maintenance, and intrusion detection are trained and evaluated on separate datasets with incompatible metrics. A thermal or battery anomaly rarely constrains charging control, and a CAN intrusion detector blind to vehicle physics cannot tell a failing sensor from a spoofing attack.
2. **Duplicated Telemetry Preprocessing:** Overlapping signals (`pack_voltage`, `pack_current`, `cell_temp_max`, `speed_kmh`) are windowed, filtered, and normalized redundantly by each subsystem, wasting compute and memory on embedded automotive ECUs.
3. **Unresolved Anomaly Ambiguity:** Conventional threshold rules or standalone anomaly detectors (e.g., Isolation Forest) emit only binary alerts (`normal` vs. `anomaly`). They cannot disambiguate a **physical component fault**, a **sensor/communication fault**, and a **cyberattack**.
4. **Unsafe Learned Charging Policies:** Unconstrained Reinforcement Learning (RL) charging agents are highly sensitive to reward shaping—either collapsing into degenerate no-charge policies or proposing fast-charging actions that violate thermal, aging, or grid peak constraints.
5. **Accuracy-vs.-Deployability & Calibration Gaps:** Most papers report workstation point-estimate accuracy on random splits without measuring chronological generalization, uncertainty bounds, multi-module CPU latency/memory, or quantization accuracy-size tradeoffs ($\Delta P$).

---

## 2. Problems with Traditional Systems & Comparison with Big EV OEM Architectures

### Problems with Traditional / Legacy Automotive & Academic Systems
- **Rule-Based Thresholds & Static BMS:** Legacy Tier-1 Battery Management Systems (BMS) use static lookup tables and Extended Kalman Filters (EKF) tuned per cell chemistry, which drift as cells age or operate outside lab temperature bands.
- **Siloed ECU / AUTOSAR Subsystems:** Powertrain diagnostics, telematics, charging control (OCPP), and gateway IDS run on isolated ECUs without cross-domain semantic fusion.
- **Standalone Cloud Dashboards:** Standard fleet telematics platforms store GPS, voltage, and DTC fault codes passively without real-time uncertainty quantification, explainable attributions, or closed-loop charging safety overrides.

### What Big EV Companies Use vs. AURA-EV

| Dimension | Big EV OEM Platforms (e.g., Tesla, Rivian, BYD, Legacy Tier-1 Cloud+ECU) | Traditional Isolated Research / Fleet Tools | AURA-EV (Our Unified Open Framework) |
| :--- | :--- | :--- | :--- |
| **Telemetry & Data Bus** | High-rate proprietary CAN-FD / Ethernet telemetry streamed via cellular TCU to massive proprietary cloud data lakes & OTA pipelines. | Fragmented CSV/batch scripts or single-purpose OBD-II loggers with duplicated preprocessing. | **Unified validated HTTP + Socket.io + MySQL pipeline** feeding all ML/RL/security heads from one shared feature representation. |
| **Battery State & Range** | Proprietary fleet-calibrated BMS physics + neural digital twins trained on millions of real-world pack-miles. | Standalone LSTM/CNN point estimators trained on single lab cell datasets. | **Causal Kalman + `ConvBiLSTM` + Split Conformal 90% CI** (and Causal LSTM baseline), reporting uncertainty intervals alongside point estimates. |
| **Fault vs. Attack Disambiguation** | Hardware-isolated secure gateways (HSM/SecOC) + proprietary cloud triage; closed black-box heuristics. | Binary anomaly score or network-only CAN IDS with zero visibility into physical drivetrain kinematics. | **Transparent Physics-Informed Bayesian Reasoning (Eq. 13–14)** fusing power-vs.-motion residual $\rho_t$, telemetry anomalies, and CAN-IDS scores into Table V hypotheses. |
| **Smart Charging & BMS Protection** | Proprietary thermal preconditioning and Supercharger/utility orchestration tied directly to OEM BMS firmware. | Static Time-of-Use (ToU) rules or unshielded RL policies without deterministic BMS guards. | **Degradation-Aware DQN + Deterministic Safety Shield** enforcing thermal, failure-risk, joint **SoH/RUL aging**, grid-peak, and security overrides. |
| **Explainability, Edge & Reproducibility** | Closed-source proprietary firmware; metrics unavailable for external academic reproduction. | Accuracy-only metrics; no latency, memory, quantization, or adversarial stress tests. | **Open-source, reproducible benchmark suite**: XAI saliency/feature drivers, FP32 vs. INT8 $\Delta P$ quantization, CAN adversarial stress-testing, and LaTeX/JSON exports. |

---

## 3. End-to-End Workflow Solution

```text
Kaggle EVIoT / Synthetic EVSim ──► Node.js Ingest (:4000) ──► MySQL 8 (aura_ev)
HCRL CAN Test Captures ──────────┐   (Validate + Rate Limit)        │
                                 │         │ Socket.io              ▼
                                 ▼         ▼                 FastAPI ML (:8000)
                        React Dashboard (:5173) ◄────┬─► Kalman + ConvBiLSTM (+ Conformal 90% CI)
                                 ▲                   ├─► Isolation Forest + LSTM Autoencoder + RF Health/RUL
                                 │                   ├─► Shielded DQN Charging (SoH/RUL/Thermal/Sec Guard)
                                 └─ Live Sandbox ◄───┴─► CAN-IDS (100-frame RF) ──► Bayesian Table V Reasoning
```

1. **Telemetry Acquisition & Replay ([services/simulator/aura_simulator.py](services/simulator/aura_simulator.py)):** Replays 175,393 15-minute records from Kaggle `EVIoT-PredictiveMaint` across 5 demo vehicles (`EV-AURA-001`–`EV-AURA-005`) or runs `SIM_MODE=synthetic` procedural pack dynamics.
2. **Validated Ingestion & Streaming ([services/ingest/src/server.js](services/ingest/src/server.js)):** Express + Socket.io service (`:4000`) validates physical bounds, enforces a `120 req/min` rate limit and `64 KB` payload cap, tracks security counters (`/security/summary`), writes to MySQL ([db/init.sql](db/init.sql)), and broadcasts `telemetry:new`.
3. **Shared Feature Pipeline & ML/RL Inference ([services/api/app/ml.py](services/api/app/ml.py), [charging.py](services/api/app/charging.py), [can_ids.py](services/api/app/can_ids.py)):**
   - Standardizes and causally Kalman-smooths 20-step windows of 11 features.
   - Runs `ConvBiLSTM` (SoC + range proxy with 90% Split Conformal intervals), `TelemetryAutoencoder` (sequence reconstruction MSE), `IsolationForest`, Random Forest failure/RUL heads, and `RandomForestRegressor` session forecasting (`/charging/forecast`).
   - Scores 100-frame CAN windows (`benign`, `dos`, `fuzzy`, `rpm_spoofing`, `gear_spoofing`) via `/security/can/inference` and `/security/can/demo-inject`.
4. **Physics-Informed Bayesian Reasoning ([services/api/app/reasoning.py](services/api/app/reasoning.py)):** Computes electrical power $P_t = V_t I_t / 1000$ vs. kinematic motion proxy $\hat{P}_t$ and normalized residual $\rho_t = (P_t - \hat{P}_t)/\sigma_P$ (Eq. 13), then updates a Naive-Bayes posterior $P(c \mid \mathbf{e}_t)$ (Eq. 14) across Table V hypotheses.
5. **Closed-Loop Safety-Shielded Charging:** `constrain_charging_action()` overrides proposed DQN actions whenever `suspected_attack`, `cell_temp_c >= 55°C`, `failure_probability >= 0.85`, grid peak limits, or aged battery indicators (`battery_soh < 0.75` or `RUL < 40`) occur.
6. **Command-Center Dashboard ([services/web/src/App.jsx](services/web/src/App.jsx), [ResearchPanels.jsx](services/web/src/components/ResearchPanels.jsx)):** Visualizes live telemetry, conformal intervals, live physics residual $\rho_t$ gauge, Bayesian posterior bars, XAI drivers, interactive Cyber-Physical & Adversarial Stress-Test sandbox, and confusion matrix / ablation charts.

---

## 4. Unique Selling Propositions (USPs)

1. **Cross-Domain Cyber-Physical Disambiguation (Table V Co-Simulation):** Separates physical component faults, sensor/communication drift, and CAN cyberattacks instead of emitting ambiguous binary anomaly flags.
2. **Closed-Loop Safety-Shielded RL + Joint SoH/RUL Protection:** Deterministic BMS thermal, security, grid-peak, and battery-aging constraints always override the DQN charging controller (`execution: advisory_only`).
3. **Split Conformal Uncertainty Quantification:** Provides distribution-free `90%` confidence intervals (`SoC ± pp`, `Range ± km`) calibrated on a chronological holdout slice.
4. **Built-In Explainable AI (XAI):** Real-time gradient $\times$ input saliency for `ConvBiLSTM`, relative-shift importance for Failure RF, and feature contribution ranking for CAN-IDS.
5. **Adversarial Robustness Stress-Testing:** Live `/security/can/adversarial-test` suite probes CAN-IDS evasion resilience under $\pm 35\%$ timing jitter, payload byte noise, and $2\times$ rate throttling.
6. **Edge-AI Dynamic INT8 Quantization Benchmark ($\Delta P$):** Directly measures FP32 vs. INT8 footprint reduction and accuracy delta (Paper Eq. 11).
7. **Live Interactive Sandbox & IEEE Export:** One-click injection of held-out HCRL CAN captures and Table V fault scenarios, plus JSON, Markdown, and LaTeX table export.

---

## 5. Comparison of Result Parameters (Observed Benchmarks)

All metrics below are measured on strict chronological holdouts in [`services/api/models/evaluation.json`](services/api/models/evaluation.json) (zero test leakage):

| Task / Metric | Traditional / Baseline Result | AURA-EV Result | Improvement / Impact |
| :--- | :--- | :--- | :--- |
| **SoC Estimation MAE** (`5,000` test windows) | `21.89 pp` (Noisy Sensor)<br>`16.11 pp` (Causal LSTM) | **`6.35 pp`** (`Kalman + ConvBiLSTM`) | **-71.0% MAE** vs. noisy sensor;<br>**-60.6% MAE** vs. Causal LSTM |
| **SoC Estimation RMSE** | `36.30 pp` (Noisy Sensor)<br>`23.37 pp` (Causal LSTM) | **`8.43 pp`** (`Kalman + ConvBiLSTM`) | **-76.8% RMSE** vs. noisy sensor |
| **Uncertainty Calibration** (90% Target) | Point estimate only (`N/A`) | **`90.28%` SoC coverage** (`±13.64 pp`)<br>**`89.0%` Range coverage** (`±64.83 km`) | Guaranteed calibrated intervals for safety decisions |
| **Smart Charging Completion** (`100` episodes) | `0.0%` (Prior unshaped DQN)<br>`35.0%` (Rule baseline) | **`89.0%`** (Shaped Raw DQN)<br>**`92.0%`** (Shielded DQN) | **+57 pp** completion vs. rule baseline; **`0.0` grid violations** |
| **Anomaly Recall / Precision** (`EVIoT` proxy) | `0.0267` recall / `0.0596` prec (Isolation Forest) | **`0.1271` prec** (LSTM Autoencoder)<br>**`0.3786` recall** (Cross-domain fusion) | **2.1× precision** over IF; **14.2× recall** with fusion |
| **CAN Intrusion Detection** (`26,341` test windows) | — | **`0.9976` Macro F1** (`DoS 1.000`, `Benign 0.9993`, `Fuzzy 0.9962`, `Gear 0.9963`, `RPM 0.9963`) | **`0.9987` Binary Intrusion F1** (`0.9999` precision) |
| **Table V Hypothesis Classification** (`400` co-sim episodes) | `50.0%` accuracy / `0.375` F1 (No-exchange baseline) | **`100.0%` accuracy / `1.000` Macro F1** | **+50.0 pp accuracy** distinguishing faults vs. attacks |
| **Edge INT8 Quantization ($\Delta P$)** | `95.86 KB` (FP32 `ConvBiLSTM`) | **`43.66 KB`** (Dynamic INT8) | **`-54.5%` model size**, `ΔMAE = 0.0039 pp` |
| **Unified Multi-Module Serving** (CPU) | Separate isolated pipelines | **`193.4 ms` p50 / `231.1 ms` p95** (`167.3 MB` RSS) | All 8 AI/ML modules served together in one API |

> **Research Integrity Note:** `EVIoT-PredictiveMaint` `Failure_Probability` and `RUL` labels exhibit near-zero feature correlation in the source Kaggle dataset (`Failure F1 = 0.0221`), and the `Charging Patterns` session regressor shows weak chronological $R^2$ (`-0.016`). Range estimates use a documented energy/speed proxy, charging RL runs in a synthetic 15-min environment, and Table V reasoning benchmarks use co-simulated physics faults paired with held-out HCRL CAN test windows.

---

## 6. Current Tech Stack

- **Frontend (`services/web`):** React `18.3.1`, Vite `8.2.2`, Tailwind CSS `3.4.10`, `socket.io-client` `4.7.5`, `mapbox-gl` `3.6.0` (with built-in schematic map fallback)
- **Ingestion & Streaming (`services/ingest`):** Node.js (ESM), Express `4.19.2`, Socket.io `4.7.5`, `mysql2` `3.11.0`
- **Database (`db/`, `docker-compose.yml`):** MySQL `8.0` / `8.4` (`aura_ev.vehicle_telemetry` with composite index `idx_telemetry_vehicle_time`)
- **ML, RL & API Backend (`services/api`):** Python `3.11`, FastAPI, Uvicorn, PyTorch (`ConvBiLSTM`, `CausalLSTM`, `TelemetryAutoencoder`, `torch.ao.quantization`), scikit-learn (`IsolationForest`, `RandomForestClassifier`, `RandomForestRegressor`), Gymnasium & Stable-Baselines3 (`DQN`), Pandas, NumPy, Joblib, `psutil`
- **Orchestration & Datasets:** `concurrently` `^9.0.0`, Kaggle `EVIoT-PredictiveMaint` (CC BY-NC-SA 4.0), Kaggle `EV Charging Patterns` (Apache-2.0), and `HCRL Car-Hacking` dataset

---

## 7. Quick Start (Windows PowerShell)

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
npm install
npm run setup
npm start
```

Open **<http://localhost:5173>**.  
If MySQL `8.0` is already running locally (e.g., `MySQL80` Windows service), create the `aura_ev` database, apply `db/init.sql`, and run without Docker:

```powershell
npm run start:local
```

### Key API Endpoints
- **Ingest (`:4000`):** `GET /healthz`, `POST /ingest`, `GET /security/summary`
- **ML API (`:8000`):** `GET /health`, `GET /vehicles`, `GET /telemetry/recent`, `GET /inference`, `GET /fleet/summary`, `GET /research/evaluation`, `GET /charging/forecast`, `POST /security/can/inference`, `GET /security/can/demo-presets`, `POST /security/can/demo-inject`, `POST /security/can/adversarial-test`, `POST /simulation/inject`
