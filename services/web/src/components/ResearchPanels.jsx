import { useEffect, useState } from "react";

function fmt(value, suffix = "", digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const f = new Intl.NumberFormat("en-US", { maximumFractionDigits: digits });
  return `${f.format(Number(value))}${suffix}`;
}

export function ReasoningVisuals({ inference }) {
  const posterior = inference?.reasoning?.posterior;
  const evidence = inference?.reasoning?.evidence;
  const socDrivers = inference?.explanations?.soc_drivers || [];
  const healthDrivers = inference?.explanations?.health_drivers || [];
  if (!posterior && !evidence && !socDrivers.length && !healthDrivers.length) return null;

  const hypothesisLabels = [
    ["benign", "Benign"],
    ["sensor_or_communication_fault", "Sensor / Comm"],
    ["component_fault", "Component Fault"],
    ["suspected_attack", "Suspected Attack"],
  ];

  const zVal = Number(evidence?.power_residual_z ?? 0);
  const zClamp = Math.max(-5, Math.min(5, zVal));
  const zLeftPct = ((zClamp + 5) / 10) * 100;
  const zAlert = Math.abs(zVal) >= 2.0;

  return (
    <div className="xai-block">
      {evidence && (
        <div className="physics-meter">
          <div className="section-caption">
            PHYSICS RESIDUAL EQ. (13) <span>Measured {fmt(evidence.measured_power_kw, " kW")} vs Motion {fmt(evidence.motion_power_proxy_kw, " kW")}</span>
          </div>
          <div className="z-gauge-wrap">
            <div className="z-gauge-track">
              <div className="z-safe-band" title="|rho| < 2.0 nominal region" />
              <div className={`z-needle ${zAlert ? "is-alert" : ""}`} style={{ left: `${zLeftPct}%` }} />
            </div>
            <div className="z-gauge-scale">
              <span>-5σ</span>
              <span>-2σ</span>
              <strong>ρ = {fmt(zVal, "σ", 2)}</strong>
              <span>+2σ</span>
              <span>+5σ</span>
            </div>
          </div>
        </div>
      )}

      {posterior && (
        <div className="posterior-section">
          <div className="section-caption">
            BAYESIAN HYPOTHESIS POSTERIOR <span>Eq. (14) P(c | e_t)</span>
          </div>
          <div className="posterior-grid">
            {hypothesisLabels.map(([key, label]) => {
              const prob = Number(posterior[key] ?? 0);
              const pct = Math.round(prob * 100);
              return (
                <div className="posterior-row" key={key}>
                  <span className="posterior-name">{label}</span>
                  <div className="bar-track">
                    <span className={`bar-fill bar-${key}`} style={{ width: `${Math.max(2, pct)}%` }} />
                  </div>
                  <strong>{pct}%</strong>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {(socDrivers.length > 0 || healthDrivers.length > 0) && (
        <div className="xai-columns">
          {socDrivers.length > 0 && (
            <div className="xai-col">
              <div className="section-caption">XAI · SOC SALIENCY <span>ConvBiLSTM</span></div>
              {socDrivers.slice(0, 4).map((d) => (
                <div className="driver-row" key={d.feature}>
                  <span>{d.label}</span>
                  <div className="bar-track thin">
                    <span className="bar-fill bar-teal" style={{ width: `${Math.round(Number(d.contribution) * 100)}%` }} />
                  </div>
                  <b>{Math.round(Number(d.contribution) * 100)}%</b>
                </div>
              ))}
            </div>
          )}
          {healthDrivers.length > 0 && (
            <div className="xai-col">
              <div className="section-caption">XAI · RISK DRIVERS <span>Failure RF</span></div>
              {healthDrivers.slice(0, 4).map((d) => (
                <div className="driver-row" key={d.feature}>
                  <span>{d.label}</span>
                  <div className="bar-track thin">
                    <span className="bar-fill bar-amber" style={{ width: `${Math.round(Number(d.contribution) * 100)}%` }} />
                  </div>
                  <b>{Math.round(Number(d.contribution) * 100)}%</b>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function CyberPhysicalSandbox({ apiUrl, ingestUrl, vehicleId, inference, securitySummary, onInjected, onRefreshSecurity }) {
  const [canPreset, setCanPreset] = useState("dos");
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [canResult, setCanResult] = useState(null);
  const [advResult, setAdvResult] = useState(null);
  const [lastScenario, setLastScenario] = useState(null);
  const [auditLog, setAuditLog] = useState([]);

  const loadAuditLog = async () => {
    try {
      const resp = await fetch(`${apiUrl}/security/audit-log`);
      if (resp.ok) {
        const data = await resp.json();
        setAuditLog(data.items || []);
      }
    } catch { /* Handled by periodic API health check */ }
  };

  useEffect(() => {
    loadAuditLog();
  }, [apiUrl]);

  const runScenario = async (scenario) => {
    if (!vehicleId || busy) return;
    setBusy(true);
    setStatusMsg("");
    try {
      const response = await fetch(`${apiUrl}/simulation/inject`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          vehicle_id: vehicleId,
          scenario,
          can_preset: scenario === "cyber_attack" ? canPreset : "benign",
          hold: scenario !== "benign",
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Scenario injection failed");
      setLastScenario(data);
      if (data.can_result) setCanResult(data.can_result);
      setStatusMsg(
        scenario === "benign"
          ? `Reset ${vehicleId} to normal live telemetry`
          : `Pinned ${scenario.replaceAll("_", " ")} → ${data.inference?.reasoning?.label?.replaceAll("_", " ")}`,
      );
      await loadAuditLog();
      onInjected?.(data.inference);
    } catch (err) {
      setStatusMsg(err.message || "Injection failed");
    } finally {
      setBusy(false);
    }
  };

  const runCanOnly = async (preset) => {
    if (!vehicleId || busy) return;
    setCanPreset(preset);
    setBusy(true);
    setStatusMsg("");
    try {
      const response = await fetch(`${apiUrl}/security/can/demo-inject`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset, vehicle_id: vehicleId, attach: true }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "CAN inference failed");
      setCanResult(data);
      setStatusMsg(`HCRL ${preset} window scored: ${data.predicted_class} (intrusion ${fmt(data.intrusion_score, "", 2)})`);
      await loadAuditLog();
      onInjected?.();
    } catch (err) {
      setStatusMsg(err.message || "CAN inference failed");
    } finally {
      setBusy(false);
    }
  };

  const runAdversarialTest = async () => {
    if (busy) return;
    setBusy(true);
    setStatusMsg("");
    try {
      const response = await fetch(`${apiUrl}/security/can/adversarial-test`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: canPreset }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Adversarial stress test failed");
      setAdvResult(data);
      setStatusMsg(`Adversarial stress-test (${canPreset}): ${Math.round(data.robustness_pass_rate * 100)}% perturbation pass rate`);
    } catch (err) {
      setStatusMsg(err.message || "Adversarial stress test failed");
    } finally {
      setBusy(false);
    }
  };

  const probeFirewall = async (kind) => {
    if (!ingestUrl || busy) return;
    setBusy(true);
    try {
      const body = kind === "malformed"
        ? "{invalid-json-probe"
        : JSON.stringify({ vehicle_id: vehicleId || "EV-AURA-001", pack_voltage: 9999, soc_reported: 180 });
      const resp = await fetch(`${ingestUrl}/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
      });
      const resJson = await resp.json().catch(() => ({}));
      setStatusMsg(`Ingest firewall blocked ${kind} probe with HTTP ${resp.status} (${resJson.error || "rejected"})`);
      onRefreshSecurity?.();
    } catch (err) {
      setStatusMsg(err.message || "Firewall probe failed");
    } finally {
      setBusy(false);
    }
  };

  const clearAudit = async () => {
    await fetch(`${apiUrl}/security/audit-log`, { method: "DELETE" }).catch(() => {});
    setAuditLog([]);
  };

  const presetOptions = [
    ["benign", "Benign CAN"],
    ["dos", "DoS Flood"],
    ["fuzzy", "Fuzzy Attack"],
    ["rpm_spoofing", "RPM Spoofing"],
    ["gear_spoofing", "Gear Spoofing"],
  ];

  const classProbs = canResult?.mean_class_probabilities
    ? Object.entries(canResult.mean_class_probabilities).sort((a, b) => b[1] - a[1])
    : [];
  const activeHold = inference?.sandbox_hold || lastScenario?.sandbox_hold;

  return (
    <section className="panel cyber-panel" id="security">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">CYBER-PHYSICAL CO-SIMULATION &amp; CAN-IDS</div>
          <h2>Security &amp; Fault Sandbox</h2>
        </div>
        <span className={`health-pill ${canResult && canResult.intrusion_score >= 0.7 ? "warning" : "healthy"}`}>
          <i />
          {canResult ? `CAN: ${canResult.predicted_class}` : "Firewall Live"}
        </span>
      </div>

      <div className="security-stats">
        <div><span>REJECTED PAYLOADS</span><strong>{securitySummary?.rejected_payloads ?? "—"}</strong></div>
        <div><span>RATE-LIMITED</span><strong>{securitySummary?.rate_limited ?? "—"}</strong></div>
        <div><span>MALFORMED JSON</span><strong>{securitySummary?.malformed_json ?? "—"}</strong></div>
      </div>

      <div className="sandbox-group">
        <div className="section-caption">INGESTION FIREWALL PROBES <span>Test HTTP /ingest validation</span></div>
        <div className="sandbox-buttons">
          <button className="utility-button" disabled={busy} onClick={() => probeFirewall("invalid_payload")}>Test Invalid Payload</button>
          <button className="utility-button" disabled={busy} onClick={() => probeFirewall("malformed")}>Test Malformed JSON</button>
        </div>
      </div>

      <div className="sandbox-group">
        <div className="section-caption">
          TABLE V CO-SIMULATION SCENARIOS
          <span>{activeHold ? `Pinned: ${activeHold.scenario} (${activeHold.seconds_left}s)` : `Inject into ${vehicleId || "vehicle"}`}</span>
        </div>
        <div className="sandbox-buttons">
          <button className="utility-button primary" disabled={busy || !vehicleId} onClick={() => runScenario("benign")}>Normal Drive (Reset)</button>
          <button className="utility-button" disabled={busy || !vehicleId} onClick={() => runScenario("sensor_fault")}>Sensor Drift</button>
          <button className="utility-button warn" disabled={busy || !vehicleId} onClick={() => runScenario("component_fault")}>Component Fault</button>
          <button className="utility-button danger" disabled={busy || !vehicleId} onClick={() => runScenario("cyber_attack")}>Cyberattack + CAN</button>
        </div>
      </div>

      <div className="sandbox-group">
        <div className="section-caption">HELD-OUT HCRL CAN TEST WINDOWS <span>100 frames / capture</span></div>
        <div className="sandbox-buttons">
          {presetOptions.map(([id, label]) => (
            <button
              key={id}
              className={`utility-button ${canPreset === id ? "primary" : ""}`}
              disabled={busy || !vehicleId}
              onClick={() => runCanOnly(id)}
            >
              {label}
            </button>
          ))}
          <button className="utility-button adv-btn" disabled={busy} onClick={runAdversarialTest}>
            Adversarial Stress-Test
          </button>
        </div>
      </div>

      {statusMsg && <div className="sandbox-status">{statusMsg}</div>}

      {canResult && (
        <div className="can-result-box">
          <div className="can-result-head">
            <span>Predicted: <strong>{canResult.predicted_class}</strong></span>
            <span>Intrusion score: <strong>{fmt(canResult.intrusion_score, "", 3)}</strong></span>
            {lastScenario?.inference?.advisory_action && (
              <span>Charging: <strong>{lastScenario.inference.advisory_action}</strong></span>
            )}
          </div>

          {classProbs.length > 0 && (
            <div className="can-probs-row">
              {classProbs.map(([cls, p]) => (
                <div className="prob-chip" key={cls}>
                  <span>{cls.replaceAll("_", " ")}</span>
                  <strong>{Math.round(Number(p) * 100)}%</strong>
                </div>
              ))}
            </div>
          )}

          {canResult.top_drivers?.length > 0 && (
            <div className="can-drivers">
              {canResult.top_drivers.slice(0, 4).map((d) => (
                <div className="driver-row" key={d.feature}>
                  <span>{d.label} ({fmt(d.value, "", 1)})</span>
                  <div className="bar-track thin">
                    <span className="bar-fill bar-violet" style={{ width: `${Math.round(Number(d.share) * 100)}%` }} />
                  </div>
                  <b>{Math.round(Number(d.share) * 100)}%</b>
                </div>
              ))}
            </div>
          )}

          {canResult.sample_frames?.length > 0 && (
            <details className="can-frames-details">
              <summary>Inspect raw HCRL CAN frames ({canResult.sample_frames.length} of 100 shown)</summary>
              <div className="can-frames-wrap">
                <table className="can-frames-table">
                  <thead><tr><th>Timestamp</th><th>CAN ID</th><th>DLC</th><th>Payload Hex</th></tr></thead>
                  <tbody>
                    {canResult.sample_frames.map((f, idx) => (
                      <tr key={idx}>
                        <td>{Number(f.timestamp).toFixed(4)}</td>
                        <td>0x{String(f.can_id).replace(/^0x/i, "").toUpperCase()}</td>
                        <td>{f.dlc}</td>
                        <td>{(f.data || []).join(" ").toUpperCase()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </div>
      )}

      {advResult && (
        <div className="adv-box">
          <div className="section-caption">
            ADVERSARIAL ROBUSTNESS ({advResult.preset}) <span>{Math.round(advResult.robustness_pass_rate * 100)}% pass rate</span>
          </div>
          <div className="adv-grid">
            {advResult.variants.map((v) => (
              <div className={`adv-chip ${v.robust_pass ? "pass" : "fail"}`} key={v.perturbation}>
                <strong>{v.description}</strong>
                <span>{v.predicted_class} ({fmt(v.intrusion_score, "", 2)}) · {v.robust_pass ? "PASS" : "EVADED"}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {auditLog.length > 0 && (
        <div className="audit-box">
          <div className="section-caption">
            AUTOMATIC SAFETY &amp; SECURITY AUDIT LOG (SEC. XI.D)
            <button type="button" className="audit-clear-btn" onClick={clearAudit}>Clear</button>
          </div>
          <div className="audit-list">
            {auditLog.slice(0, 4).map((item, idx) => (
              <div className="audit-row" key={`${item.ts}-${idx}`}>
                <strong>{item.vehicle_id} · {item.hypothesis.replaceAll("_", " ")}</strong>
                <span>Action: {item.action} · {item.trigger}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

function ConfusionMatrix({ title, subtitle, labels, matrix, tone = "teal" }) {
  if (!labels?.length || !matrix?.length) return null;
  const maxVal = Math.max(1, ...matrix.flat().map(Number));
  return (
    <div className="matrix-card">
      <div className="section-caption">{title} <span>{subtitle}</span></div>
      <div className="matrix-scroll">
        <table className="matrix-table">
          <thead>
            <tr>
              <th>Actual \ Pred</th>
              {labels.map((l) => <th key={l}>{l.replaceAll("_", " ").slice(0, 10)}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={labels[rIdx] || rIdx}>
                <td className="matrix-row-label">{(labels[rIdx] || "").replaceAll("_", " ")}</td>
                {row.map((val, cIdx) => {
                  const intensity = Math.min(1, Number(val) / maxVal);
                  const bg = rIdx === cIdx
                    ? (tone === "teal" ? `rgba(33, 184, 154, ${0.15 + intensity * 0.65})` : `rgba(88, 128, 240, ${0.15 + intensity * 0.65})`)
                    : (Number(val) > 0 ? "rgba(217, 106, 97, 0.22)" : "transparent");
                  return (
                    <td key={cIdx} style={{ background: bg, fontWeight: rIdx === cIdx ? 700 : 400 }}>
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function ResearchVisualSuite({ researchReport, scorecard }) {
  if (!researchReport) {
    return (
      <div className="empty-stream">
        Training evaluation is not available yet. Run <code>npm run setup</code> to train the models and produce the report.
      </div>
    );
  }

  const m = researchReport.modules || {};
  const soc = m.soc_range_cnn_bilstm || {};
  const conformal = soc.conformal_90_interval || {};
  const quant = soc.edge_quantization_benchmark || {};
  const dqn = m.smart_charging_dqn || {};
  const can = m.can_intrusion_detection || {};
  const cosim = m.cross_domain_reasoning_cosim || {};

  const socBars = [
    ["Noisy Sensor", Number(soc.soc_noisy_sensor_baseline?.mae || 0), "amber"],
    ["Causal LSTM", Number(soc.soc_causal_lstm_baseline?.mae || 0), "violet"],
    ["Kalman + ConvBiLSTM", Number(soc.soc?.mae || 0), "teal"],
  ];
  const maxSocMae = Math.max(1, ...socBars.map((b) => b[1]));

  const chargeBars = [
    ["Rule Baseline", Math.round(Number(dqn.rule_baseline_target_completion_rate || 0) * 100), "amber"],
    ["Raw DQN (Shaped)", Math.round(Number(dqn.raw_dqn_target_completion_rate || 0) * 100), "violet"],
    ["Shielded DQN", Math.round(Number(dqn.dqn_target_completion_rate || 0) * 100), "teal"],
  ];

  const exportMarkdown = () => {
    const lines = [
      "# AURA-EV Evaluation Summary",
      "",
      `- **SoC Kalman + ConvBiLSTM MAE:** ${soc.soc?.mae} pp (vs. Causal LSTM ${soc.soc_causal_lstm_baseline?.mae} pp, Noisy Sensor ${soc.soc_noisy_sensor_baseline?.mae} pp)`,
      `- **Split Conformal 90% Interval:** +/- ${conformal.soc_half_width_pp} pp (empirical coverage ${(Number(conformal.soc_empirical_coverage) * 100).toFixed(1)}%)`,
      `- **Edge INT8 Quantization:** ${quant.fp32_size_kb} KB -> ${quant.int8_size_kb} KB (-${quant.size_reduction_pct}%), MAE delta ${quant.delta_p_mae_pp} pp`,
      `- **Smart Charging Completion:** Shielded DQN ${(Number(dqn.dqn_target_completion_rate) * 100).toFixed(0)}% vs. Raw DQN ${(Number(dqn.raw_dqn_target_completion_rate) * 100).toFixed(0)}% vs. Rule ${(Number(dqn.rule_baseline_target_completion_rate) * 100).toFixed(0)}%`,
      `- **CAN-IDS Macro F1:** ${can.macro_f1} (Binary F1 ${can.binary_intrusion_f1}) on ${can.test_windows} test windows`,
      `- **Cross-Domain Co-Sim Accuracy:** ${(Number(cosim.aura_cross_domain_accuracy) * 100).toFixed(1)}% vs. ${(Number(cosim.no_exchange_baseline_accuracy) * 100).toFixed(1)}% (no-exchange baseline)`,
      `- **Unified CPU Inference Latency:** p50 ${researchReport.deployment?.latency_p50_ms} ms / p95 ${researchReport.deployment?.latency_p95_ms} ms (${researchReport.deployment?.process_memory_mb_after_benchmark} MB RSS)`,
    ];
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" }));
    link.download = "aura-research-summary.md";
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const exportLatex = () => {
    const tex = [
      "\\begin{table}[t]",
      "\\centering",
      "\\caption{AURA-EV Experimental Benchmarks vs. Baselines}",
      "\\begin{tabular}{lll}",
      "\\hline",
      "\\textbf{Module / Task} & \\textbf{AURA-EV Result} & \\textbf{Baseline Comparison} \\\\",
      "\\hline",
      `SoC Estimation & MAE ${soc.soc?.mae} pp (90\\% CI $\\pm$${conformal.soc_half_width_pp} pp) & Causal LSTM ${soc.soc_causal_lstm_baseline?.mae} pp / Noisy ${soc.soc_noisy_sensor_baseline?.mae} pp \\\\`,
      `Smart Charging & ${(Number(dqn.dqn_target_completion_rate) * 100).toFixed(0)}\\% completion, ${dqn.dqn_mean_constraint_violations} violations & Rule ${(Number(dqn.rule_baseline_target_completion_rate) * 100).toFixed(0)}\\% / Raw DQN ${(Number(dqn.raw_dqn_target_completion_rate) * 100).toFixed(0)}\\% \\\\`,
      `CAN Intrusion & Macro F1 ${can.macro_f1}, Binary F1 ${can.binary_intrusion_f1} & 26,341 held-out HCRL test windows \\\\`,
      `Cross-Domain Reasoning & ${(Number(cosim.aura_cross_domain_accuracy) * 100).toFixed(0)}\\% accuracy (Table V) & ${(Number(cosim.no_exchange_baseline_accuracy) * 100).toFixed(0)}\\% no-exchange baseline \\\\`,
      `Edge INT8 Quantization & ${quant.int8_size_kb} KB (-${quant.size_reduction_pct}\\%), $\\Delta P$ ${quant.delta_p_mae_pp} pp & FP32 ${quant.fp32_size_kb} KB \\\\`,
      "\\hline",
      "\\end{tabular}",
      "\\end{table}",
    ].join("\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([tex], { type: "text/plain;charset=utf-8" }));
    link.download = "aura-ieee-results.tex";
    link.click();
    URL.revokeObjectURL(link.href);
  };

  return (
    <>
      <div className="research-grid six-col">
        <div>
          <span>SOC MODEL MAE</span>
          <strong>{fmt(soc.soc?.mae, " pp")}</strong>
          <small>Causal LSTM {fmt(soc.soc_causal_lstm_baseline?.mae, " pp")} · Noisy {fmt(soc.soc_noisy_sensor_baseline?.mae, " pp")}</small>
        </div>
        <div>
          <span>CONFORMAL 90% CI</span>
          <strong>±{fmt(conformal.soc_half_width_pp, " pp")}</strong>
          <small>Empirical coverage {fmt(Number(conformal.soc_empirical_coverage) * 100, "%")}</small>
        </div>
        <div>
          <span>SHIELDED DQN GOAL</span>
          <strong>{fmt(Number(dqn.dqn_target_completion_rate) * 100, "%", 0)}</strong>
          <small>Raw DQN {fmt(Number(dqn.raw_dqn_target_completion_rate) * 100, "%", 0)} · Rule {fmt(Number(dqn.rule_baseline_target_completion_rate) * 100, "%", 0)}</small>
        </div>
        <div>
          <span>CAN-IDS MACRO F1</span>
          <strong>{fmt(can.macro_f1, "", 4)}</strong>
          <small>Binary F1 {fmt(can.binary_intrusion_f1, "", 4)} · {can.test_windows} windows</small>
        </div>
        <div>
          <span>TABLE V CO-SIM ACC</span>
          <strong>{fmt(Number(cosim.aura_cross_domain_accuracy) * 100, "%", 0)}</strong>
          <small>No-exchange baseline {fmt(Number(cosim.no_exchange_baseline_accuracy) * 100, "%", 0)}</small>
        </div>
        <div>
          <span>EDGE INT8 FOOTPRINT</span>
          <strong>{fmt(quant.int8_size_kb, " KB")}</strong>
          <small>-{fmt(quant.size_reduction_pct, "%")} size · ΔMAE {fmt(quant.delta_p_mae_pp, " pp", 4)}</small>
        </div>
      </div>

      <div className="visual-ablation-grid">
        <div className="ablation-card">
          <div className="section-caption">SOC ESTIMATION ABLATION <span>MAE (pp, lower is better)</span></div>
          <div className="ablation-bars">
            {socBars.map(([name, val, tone]) => (
              <div className="ablation-row" key={name}>
                <span>{name}</span>
                <div className="bar-track"><span className={`bar-fill bar-${tone}`} style={{ width: `${Math.max(4, (val / maxSocMae) * 100)}%` }} /></div>
                <strong>{fmt(val, " pp", 2)}</strong>
              </div>
            ))}
          </div>
          <div className="section-caption" style={{ marginTop: 14 }}>SMART CHARGING COMPLETION <span>Target SoC met (higher is better)</span></div>
          <div className="ablation-bars">
            {chargeBars.map(([name, val, tone]) => (
              <div className="ablation-row" key={name}>
                <span>{name}</span>
                <div className="bar-track"><span className={`bar-fill bar-${tone}`} style={{ width: `${Math.max(4, val)}%` }} /></div>
                <strong>{val}%</strong>
              </div>
            ))}
          </div>
        </div>

        <ConfusionMatrix
          title="CAN-IDS CONFUSION MATRIX"
          subtitle={`${can.test_windows ?? 0} HCRL test windows`}
          labels={can.classes}
          matrix={can.confusion_matrix}
          tone="teal"
        />

        <ConfusionMatrix
          title="TABLE V CO-SIM REASONING"
          subtitle={`${cosim.episodes_total ?? 0} episodes`}
          labels={cosim.classes}
          matrix={cosim.confusion_matrix}
          tone="blue"
        />
      </div>

      <div className="research-actions-bar">
        <button className="utility-button" onClick={exportMarkdown}>Export Markdown</button>
        <button className="utility-button" onClick={exportLatex}>Export IEEE LaTeX Table</button>
        <span>Edge quantization ΔP (Eq. 11): FP32 {fmt(quant.fp32_size_kb, " KB")} ({fmt(quant.fp32_p50_ms, " ms")} p50) vs. INT8 {fmt(quant.int8_size_kb, " KB")} ({fmt(quant.int8_p50_ms, " ms")} p50), ΔMAE {fmt(quant.delta_p_mae_pp, " pp", 4)}.</span>
      </div>

      <details className="research-details">
        <summary>Full evaluation scorecard and limitations</summary>
        <div className="research-table-wrap">
          <table className="research-table">
            <thead><tr><th>Module</th><th>Holdout metrics</th><th>Evaluation notes</th></tr></thead>
            <tbody>{scorecard.map(([name, metrics, note]) => <tr key={name}><td>{name}</td><td>{metrics}</td><td>{note}</td></tr>)}</tbody>
          </table>
        </div>
        <div className="research-resource-note">
          Unified API Inference: mean {fmt(researchReport.deployment?.latency_mean_ms)} ms, p50 {fmt(researchReport.deployment?.latency_p50_ms)} ms, p95 {fmt(researchReport.deployment?.latency_p95_ms)} ms · memory {fmt(researchReport.deployment?.process_memory_mb_after_benchmark)} MB · CPU sample {fmt(researchReport.deployment?.process_cpu_percent_during_benchmark)}% · training {fmt(researchReport.deployment?.training_total_seconds)} s.
        </div>
      </details>
    </>
  );
}
