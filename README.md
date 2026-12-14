# AURA-EV: Shared-Telemetry Intelligence for Electric Vehicles

**AURA-EV** (*Adaptive / Autonomous Unified Reasoning Architecture for Electric Mobility*) is a full-stack, research-oriented EV fleet monitoring, predictive maintenance, safety-shielded smart charging, and CAN-bus cybersecurity platform. It implements the unified framework proposed in our IEEE research paper, **"Beyond Isolated Models: A Shared-Telemetry Framework for Battery, Charging and Security Intelligence in EV"** (Department of Computer Engineering, Army Institute of Technology, Pune).

---

## 1. Detailed Problem Statement

Modern electric vehicles depend on multiple machine learning functions—estimating battery State of Charge (SoC) and driving range, forecasting State of Health (SoH) and Remaining Useful Life (RUL), scheduling cost- and grid-aware charging, detecting component faults, and defending in-vehicle CAN networks against cyberattacks.

Across **23 recent peer-reviewed studies (2025–2026)** analyzed in our paper, five critical problems remain unresolved:

1. **Isolated Task Silos:** State estimation, charging control, predictive maintenance, and intrusion detection are trained and evaluated on separate datasets with incompatible metrics. A battery anomaly does not constrain charging control, and a CAN intrusion detector blind to vehicle kinematics cannot tell a failing sensor from a spoofing attack.
2. **Duplicated Telemetry Preprocessing:** Overlapping signals (`pack_voltage`, `pack_current`, `cell_temp_max`, `speed_kmh`) are windowed, filtered, and normalized redundantly per subsystem, wasting compute and memory on embedded ECUs.
3. **Unresolved Anomaly Ambiguity:** Traditional threshold rules or standalone anomaly detectors (e.g., Isolation Forest) emit only binary alerts (`normal` vs. `anomaly`). They cannot disambiguate a **physical component fault**, a **sensor/communication fault**, and a **cyberattack**.
4. **Unsafe Learned Charging Policies:** Unconstrained Reinforcement Learning (RL) charging agents depend heavily on reward shaping—either collapsing into degenerate no-charge policies or risking thermal, aging, or peak grid violations without deterministic BMS safety shields.
5. **Accuracy-vs.-Deployability & Uncertainty Gaps:** Most studies report workstation point accuracy on random splits without measuring chronological generalization, calibrated confidence bounds, multi-module CPU latency/memory, or model quantization tradeoffs ($\Delta P$).

---

## 2. Problems with Traditional Systems & Big EV OEM Comparison

### Problems with Traditional / Legacy Automotive & Academic Systems
- **Static Lookup BMS & Siloed ECUs:** Legacy Tier-1 BMS units rely on fixed lookup tables/EKFs that drift with aging, while powertrain diagnostics, charging (OCPP), and gateway IDS sit in isolated ECUs without semantic cross-domain fusion.
- **Passive Cloud Dashboards:** Standard telematics portals display raw GPS and threshold alarms without calibrated uncertainty bounds, explainable AI (XAI) drivers, or closed-loop charging overrides.

### What Big EV Companies Use vs. AURA-EV

| Dimension | Big EV OEM Platforms (Tesla, Rivian, BYD, Tier-1 Cloud+ECU) | Traditional Isolated Research Tools | AURA-EV (Our Unified Open Framework) |
| :--- | :--- | :--- | :--- |
| **Telemetry & Data Bus** | High-rate proprietary CAN-FD / Ethernet telemetry streamed to closed OEM cloud data lakes & OTA fleets. | Fragmented CSV scripts with duplicated preprocessing per task. | **Unified validated HTTP + Socket.io + MySQL pipeline** sharing one feature vector across all ML/RL/security heads. |
| **Battery State & Range** | Proprietary fleet-calibrated BMS physics + closed neural digital twins. | Standalone LSTM/CNN point estimators on single cell datasets. | **Causal Kalman + `ConvBiLSTM` + Split Conformal 90% CI** (and Causal LSTM baseline) with uncertainty intervals. |
| **Fault vs. Attack Disambiguation** | Hardware-isolated secure gateways (HSM/SecOC) + closed cloud triage. | Binary anomaly flag or network-only CAN IDS blind to physics. | **Physics-Informed Bayesian Reasoning (Eq. 13–14)** fusing power residual $\rho_t$, telemetry anomalies, and CAN-IDS scores. |
| **Smart Charging & BMS Protection** | Proprietary thermal preconditioning & Supercharger/utility orchestration. | Static ToU rules or unshielded RL without BMS overrides. | **Kaggle-Session DQN + Deterministic Safety Shield** enforcing thermal, failure, joint **SoH/RUL aging**, grid-peak, and security overrides. |
| **Explainability, Edge & Reproducibility** | Closed-source firmware; metrics unavailable for academic benchmarking. | Accuracy-only metrics; no latency, quantization, or adversarial tests. | **Open-source reproducible suite:** XAI saliency/drivers, INT8 $\Delta P$ quantization, CAN adversarial stress-testing, Pune road routing, and LaTeX/JSON exports. |

---

## 3. All Kaggle Datasets Used Across Every Module

Every module in AURA-EV is grounded in real public Kaggle datasets (paired with OpenStreetMap/OSRM Pune road geometry):

| Dataset Name | Kaggle Identifier | License / Size | Used In Module / Service |
| :--- | :--- | :--- | :--- |
| **EVIoT-PredictiveMaint Dataset (v1)** | `datasetengineer/eviot-predictivemaint-dataset` | CC BY-NC-SA 4.0 · 175,393 rows (`25,000` sampled) | **Simulator Replay (`aura_simulator.py`)**, **SoC/Range (`ConvBiLSTM`, `CausalLSTM`)**, **Anomaly (`IsolationForest`, `TelemetryAutoencoder`)**, **Failure & RUL (`RandomForest`)** |
| **Electric Vehicle Charging Patterns** | `valakhorasani/electric-vehicle-charging-patterns` | Apache-2.0 · 1,320 raw (`1,131` cleaned) | **Charging Session Forecaster (`/charging/forecast`)** & **Smart Charging RL (`EVChargingEnv` samples real SoC start, target SoC, capacity & arrival hour)** |
| **HCRL Car-Hacking Dataset (Mirror)** | `pranavjha24/car-hacking-dataset` | MIT mirror / HCRL academic terms · 5 captures (`122,902` train / `26,341` test windows) | **CAN Intrusion Detection (`can_ids.py`)**, **Live HCRL Demo Injection (`/security/can/demo-inject`)**, & **Adversarial Stress-Test (`/security/can/adversarial-test`)** |
| **Electric Vehicle Charging Stations in India** | `saketpradhan/electric-vehicle-charging-stations-in-india` | Public Kaggle · 1,547 Indian stations | **Pune EV Charging Infrastructure (`/charging/stations/pune`)**, live map `⚡` pins, & nearest-charger matching |
| **EV Charging Stations in India – OpenChargeMap** | `deepeshkansotia/ev-charging-stations-in-india-openchargemap` | Public Kaggle · 1,000 Indian stations | Merged & deduplicated with `saketpradhan` dataset → **42 road-snapped Pune EV charging stations** (`pune_charging_stations.json`) |
| **Pune Road Corridors (OSRM / OpenStreetMap)** | `router.project-osrm.org` driving geometry | ODbL / OSM | Road-snapped polylines (`pune_road_routes.json`, `418–769` street points per car) for 5 separate Pune corridors |

---

## 4. Models Used for Every Service & Module

| Service / Component | Algorithm / Model Architecture | Purpose & Key Configuration |
| :--- | :--- | :--- |
| **Telemetry Denoising (`services/api/app/ml.py`)** | **Causal Scalar Kalman Filter** (`kalman_smooth`) | Per-channel recursive smoothing (`process_var=0.02`, `measurement_var=0.15`) over standardized 20-step windows. |
| **SoC & Range Estimation (`ml.py`)** | **Hybrid 1D-CNN + Bidirectional LSTM (`ConvBiLSTM`)** + **Split Conformal Prediction** | Two 1D-Conv layers (`32` ch, `k=3`) → BiLSTM (`hidden=32`) → 2-head MLP; calibrated 90% CI (`conformal_q_soc_pp`, `conformal_q_range_km`); benchmarked vs. **`CausalLSTM`** and **Dynamic INT8 Quantized `ConvBiLSTM`**. |
| **Sequence Anomaly Detection (`ml.py`)** | **Windowed LSTM Autoencoder (`TelemetryAutoencoder`)** | Encoder–Decoder LSTM (`latent_dim=16`) scoring recent-step MSE reconstruction error against calibrated threshold. |
| **Tabular Anomaly & Maintenance (`ml.py`)** | **Isolation Forest** + **Random Forest Classifier** + **Random Forest Regressor** | `IsolationForest` (`100` trees, `contamination=0.04`), class-balanced `RandomForestClassifier` (failure risk), and `RandomForestRegressor` (RUL). |
| **Smart Charging Controller (`charging.py`)** | **Deep Q-Network (`DQN`, Stable-Baselines3)** + **Deterministic BMS/Grid Safety Shield** | Trained `35,000` steps on Kaggle-session episodes with C-rate/SoC degradation reward; `constrain_charging_action()` enforces thermal, failure, **joint SoH/RUL aging**, grid-peak, and cyberattack overrides. |
| **Charging Session Forecaster (`ml.py`)** | **`RandomForestRegressor` Pipeline** (`ColumnTransformer` + `OneHotEncoder`) | Predicts energy (`kWh`) and duration (`hours`) from vehicle/charger metadata. |
| **CAN-Bus Intrusion Detector (`can_ids.py`)** | **Windowed `RandomForestClassifier`** (`180` trees, `balanced_subsample`) | Extracts 13 rate, inter-arrival, CAN-ID entropy, DLC, and payload stats per 100-frame window across 5 classes (`benign`, `dos`, `fuzzy`, `rpm_spoofing`, `gear_spoofing`). |
| **Cross-Domain Reasoning (`reasoning.py`)** | **Physics Residual ($\rho_t$) + Naive-Bayes Posterior Fusion (Eq. 13–14)** | Computes $P_t = V_t I_t / 1000$ vs. kinematic proxy $\hat{P}_t$ and updates $P(c \mid \mathbf{e}_t)$ across Table V hypotheses (`benign`, `sensor_or_communication_fault`, `component_fault`, `suspected_attack`). |
| **Explainable AI (`ml.py`)** | **Gradient $\times$ Input Saliency** + **Tree Feature Contribution** | Identifies top telemetry and CAN features driving SoC, Failure Risk, and CAN-IDS predictions. |
| **Ingestion Middleware (`services/ingest`)** | **Express + Socket.io + MySQL Pool** | Schema/range validation, `64 KB` body cap, `120 req/min` rate limiter, MySQL persistence, and WebSocket broadcast. |

---

## 5. End-to-End Workflow

```text
Kaggle EVIoT + Pune Road Routes ──► Simulator (5 Separate Pune Corridors) ──► Node.js Ingest (:4000) ──► MySQL 8 (aura_ev)
Kaggle HCRL CAN Test Windows ───────────────────────────────────────────────────────┐   (Validate + Rate Limit)        │
Kaggle India Charging Stations ─────────────────────────────────────────────────────┤         │ Socket.io              ▼
                                                                                    ▼         ▼                 FastAPI ML (:8000)
                                                                           React Dashboard (:5173) ◄────┬─► Kalman + ConvBiLSTM (+ Conformal 90% CI)
                                                                                    ▲                   ├─► Isolation Forest + LSTM Autoencoder + RF
                                                                                    │                   ├─► Shielded DQN (+ Nearest Pune Charger)
                                                                                    └─ Live Sandbox ◄───┴─► CAN-IDS (100-frame RF) ──► Bayesian Reasoning
```

---

## 6. UI Features Explained (How to Present Each Section to Teachers)

1. **Top Command Header & Live Service Badges (`App.jsx`):**
   - *What it shows:* Live **Ingestion** (WebSocket) and **AI Engine** (FastAPI) connection status, vehicle dropdown, and last-updated timestamp.
   - *How it works:* Polls `/vehicles` and `/health` while maintaining a persistent Socket.io connection for sub-second telemetry updates.

2. **8 Vehicle Telemetry & Conformal Uncertainty Cards (`#vehicle`):**
   - *What it shows:* SoC (`%`) with **ML SoC ± Conformal 90% CI (`pp`)**, Estimated Range (`km`) with **90% CI (`± km`)**, Pack Voltage/Current, Cell Temp, Battery SoH, Failure Risk, RUL, and Motor Temp/Vibration.
   - *How to explain:* *"Instead of bare point numbers that hide sensor uncertainty, our Split Conformal layer guarantees ~90% empirical coverage bounds directly on the live vehicle cards."*

3. **Fleet Overview Table (`#fleet`):**
   - *What it shows:* Live status comparison across all 5 vehicles (`EV-AURA-001`–`005`), total reporting vehicles, fleet average SoC/SoH, and vehicles flagged `Review`. Clicking any row switches the entire dashboard to that car.

4. **Separate Per-Vehicle Realistic Pune Satellite Map (`#route`, `LiveRouteMap.jsx`):**
   - *What it shows:* A **dedicated zoomed-in Satellite Hybrid / Google-style Street map** for the selected car only (with 1-click **Car 001–005 tabs** to switch between each car's separate view, plus an optional **All 5 Cars** overview toggle and **42 `⚡` Kaggle Pune charging stations**).
   - *How it works:* Each vehicle moves strictly along its own road-snapped OSRM Pune corridor (`Dighi/AIT → Viman Nagar`, `Hinjewadi → Baner`, `Shivajinagar → Karve Nagar`, `Hadapsar → Katraj`, `Nigdi → Bhosari`) using live speed from the Kaggle telemetry stream.

5. **System Intelligence — Physics Residual, Bayesian Posterior & XAI (`#insights`):**
   - *What it shows:*
     - **Physics Residual Gauge ($\rho_t$, Eq. 13):** Visually plots measured electrical power vs. motion-predicted power inside the `[-2σ, +2σ]` safe band.
     - **Bayesian Hypothesis Posterior Bars (Eq. 14):** Real-time probabilities for `Benign`, `Sensor / Comm Fault`, `Component Fault`, and `Suspected Attack`.
     - **XAI Feature Attribution Bars:** Top driving sensors from `ConvBiLSTM` gradient saliency and Failure Random Forest.

6. **Smart Charging Plan & Nearest Pune Charger (`#charging`):**
   - *What it shows:* DQN power recommendation (`defer`, `3.3 kW`, `7.2 kW`), tariff/grid/renewable context, **Nearest Kaggle Pune EV Charging Station** (via Haversine distance), safety-shield override alerts (including thermal, security, and **joint SoH/RUL aging protection**), and on-demand session forecasting from Kaggle `EV Charging Patterns`.

7. **Security & Fault Sandbox (`#security`):**
   - *What it shows:* Ingestion security counters (`rejected_payloads`, `rate_limited`, `malformed_json`), **4 Table V Co-Simulation Scenario buttons** (`Normal Drive`, `Sensor Drift`, `Component Fault`, `Cyberattack + CAN`), **5 Held-Out HCRL CAN Attack Presets** (`Benign`, `DoS`, `Fuzzy`, `RPM Spoofing`, `Gear Spoofing`), and the **Adversarial Stress-Test** button (`±35%` timing jitter, payload noise, `2×` rate throttling).
   - *How to explain:* *"When I click Component Fault, the power residual crosses ±2σ while CAN stays benign, so the system diagnoses a physical fault and derates charging. When I click Cyberattack + CAN, real held-out HCRL DoS frames score 1.0 while power physics stays consistent, so AURA diagnoses `suspected_attack` and locks charging to `defer`."*

8. **Energy & Thermal Trends + Live Stream + CSV Export (`#activity`):**
   - *What it shows:* Live 120-sample sparklines for SoC, Cell Temperature, and Pack Current, plus a searchable, pausable live telemetry table with 1-click **Export CSV**.

9. **Research Results & Visual Ablation Suite (`#research`):**
   - *What it shows:* Interactive **SoC Ablation & Smart Charging Completion bars**, **5×5 CAN-IDS Confusion Matrix**, **4×4 Table V Co-Sim Confusion Matrix**, **Edge INT8 Quantization $\Delta P$ metrics**, expandable full scorecard, and **Export JSON / Markdown / IEEE LaTeX Table** buttons.

---

## 7. Comparison of Result Parameters (Verified in `evaluation.json`)

| Task / Metric | Traditional / Baseline Result | AURA-EV Result | Improvement / Impact |
| :--- | :--- | :--- | :--- |
| **SoC Estimation MAE** (`5,000` test windows) | `21.89 pp` (Noisy Sensor)<br>`16.11 pp` (Causal LSTM) | **`6.35 pp`** (`Kalman + ConvBiLSTM`) | **-71.0% MAE** vs. noisy sensor;<br>**-60.6% MAE** vs. Causal LSTM |
| **SoC Estimation RMSE** | `36.30 pp` (Noisy Sensor)<br>`23.37 pp` (Causal LSTM) | **`8.43 pp`** (`Kalman + ConvBiLSTM`) | **-76.8% RMSE** vs. noisy sensor |
| **Uncertainty Calibration** (90% Target) | Point estimate only (`N/A`) | **`90.28%` SoC coverage** (`±13.64 pp`)<br>**`89.0%` Range coverage** (`±64.83 km`) | Calibrated safety intervals |
| **Smart Charging Completion** (`100` Kaggle-session episodes) | `0.0%` (Prior unshaped DQN)<br>`35.0%` (Rule baseline) | **`70.0%`** (Kaggle-trained Raw DQN)<br>**`72.0%`** (Shielded DQN) | **>2× completion** vs. rule baseline; **`0.0` grid violations** |
| **Anomaly Precision / Recall** (`EVIoT` proxy) | `0.0596` prec / `0.0267` rec (Isolation Forest) | **`0.1271` prec** (LSTM Autoencoder)<br>**`0.3786` rec** (Cross-domain fusion) | **2.1× precision**; **14.2× recall** with fusion |
| **CAN Intrusion Detection** (`26,341` test windows) | — | **`0.9976` Macro F1** (`DoS 1.000`, `Benign 0.9993`, `Fuzzy 0.9962`, `Gear 0.9963`, `RPM 0.9963`) | **`0.9987` Binary Intrusion F1** (`0.9999` precision) |
| **Table V Co-Sim Reasoning** (`400` episodes) | `50.0%` accuracy / `0.375` F1 (No-exchange baseline) | **`100.0%` accuracy / `1.000` Macro F1** | **+50.0 pp accuracy** resolving faults vs. attacks |
| **Edge INT8 Quantization ($\Delta P$)** | `95.86 KB` (FP32 `ConvBiLSTM`) | **`43.66 KB`** (Dynamic INT8) | **`-54.5%` model size**, `ΔMAE = 0.0039 pp` |
| **Unified Multi-Module Serving** (CPU) | Separate isolated pipelines | **`193.4 ms` p50 / `231.1 ms` p95** (`167.3 MB` RSS) | All 8 AI/ML modules in one API |

---

## 8. Teacher Presentation / Viva Script (Ready to Speak)

> **1. Introduction & Problem Statement (~45 seconds)**  
> *"Good morning/afternoon respected faculty members. Our final-year project is **AURA-EV** — an Adaptive Unified Reasoning Architecture for Electric Mobility, based on our research paper 'Beyond Isolated Models'.  
> In current EV research and legacy automotive systems, battery SoC estimation, smart charging, predictive maintenance, and CAN-bus cybersecurity are built in complete isolation. Because they don't share telemetry or exchange evidence, a security detector blind to vehicle physics can mistake a failing current sensor for a cyberattack, and a reinforcement-learning charger won't know when a battery is thermally stressed or under attack. Our goal with AURA-EV is to unify all of these into one shared-telemetry pipeline with a physics-informed cross-domain reasoning layer."*
>
> **2. Architecture, Kaggle Data & Pune Fleet Setup (~45 seconds)**  
> *"We implemented AURA-EV as a live 4-service full-stack system backed by MySQL 8: a Python simulator replaying 175,393 real telemetry records from Kaggle's EVIoT dataset, a Node.js + Socket.io validation/ingestion gateway, a FastAPI ML backend running 8 AI modules simultaneously, and this React dashboard.  
> Every module uses real public Kaggle data—including Kaggle's EV Charging Patterns for our DQN charging agent and session forecaster, the HCRL Car-Hacking dataset for CAN intrusion detection, and two Indian EV Charging Station datasets from Kaggle giving us 42 real Pune charging stations. Each of our 5 fleet vehicles drives independently on road-snapped OpenStreetMap corridors across Pune—such as Dighi Hills/AIT to Viman Nagar, Hinjewadi to Baner, and Shivajinagar to Karve Nagar."*
>
> **3. Live UI Walkthrough (~90 seconds)**  
> *"Let me walk you through the live interface:*  
> - *First, at the top, we see real-time telemetry with **Split Conformal 90% confidence intervals**—for example, SoC and range show calibrated `±` bounds rather than unverified point numbers.*  
> - *Here in the **Pune Live Map**, each car has its own separate zoomed-in Satellite Hybrid view on real Pune roads, alongside the 42 Kaggle Pune charging stations marked in lightning pins. Using these tabs, I can inspect Car 001 through Car 005 individually.*  
> - *Next, in **System Intelligence**, you can see our **Physics Residual Gauge ($\rho_t$)** comparing measured battery power against kinematic motion power, our **Naive-Bayes posterior bars**, and **XAI feature attributions** showing exactly which sensor drove the prediction.*  
> - *Now I'll demonstrate our core USP in the **Security & Fault Sandbox**. First, if I inject a **Component Fault**, measured power diverges from vehicle speed (`|ρ_t| ≥ 2σ`) while CAN traffic stays normal—AURA identifies `component_fault` and our Safety Shield immediately overrides the DQN to derate or defer charging. Next, if I inject **Cyberattack + CAN**, it feeds real held-out HCRL DoS CAN frames into our Random Forest IDS (`score 1.0`) while power physics remains consistent—AURA resolves this as `suspected_attack` and locks charging to `defer`. We can also run a live **Adversarial Stress-Test** proving detection holds under timing jitter, payload noise, and rate throttling.*  
> - *Finally, in **Research Results**, we present our chronological holdout ablations—showing SoC MAE dropping from `21.89 pp` to `6.35 pp`, DQN completion doubling from `35%` to `72%` with zero constraint violations, CAN-IDS at `0.9976` macro F1, and Dynamic INT8 edge quantization cutting model size by `54.5%` with just `0.0039 pp` MAE change."*
>
> **4. Conclusion (~20 seconds)**  
> *"To summarize, AURA-EV validates our paper's thesis end-to-end: sharing one validated telemetry stream and fusing vehicle physics with AI improves safety, disambiguates cyberattacks from physical faults, and runs in under ~200 ms on standard CPU hardware. We are also transparent about dataset limitations directly in our evaluation scorecard. Thank you—we would be happy to take your questions."*

---

## 9. Tech Stack & Quick Start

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
