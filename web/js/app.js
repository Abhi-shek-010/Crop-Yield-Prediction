/**
 * Main SPA controller for Crop Yield Prediction Dashboard.
 */

import {
  getFeatureSchema,
  initInferenceEngine,
  predictYield,
} from "./inference.js";
import {
  renderEdaCharts,
  renderImportanceChart,
  renderResidualChart,
  renderScatterChart,
  renderSensitivityChart,
} from "./charts.js";
import {
  appendCustomLogEntry,
  initRecordsModule,
} from "./records.js";

let metricsData = null;
let edaData = null;
let activeBaseInput = null;
let activeBasePrediction = null;
let loadedActualYield = null;

function formatNumber(val, decimals = 2) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
  return Number(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function showGlobalError(msg) {
  const banner = document.getElementById("global-error-banner");
  const text = document.getElementById("global-error-msg");
  text.textContent = msg;
  banner.classList.remove("hidden");
}

function setEngineStatus(state, label) {
  const pill = document.getElementById("engine-status-pill");
  const text = document.getElementById("engine-status-text");
  pill.classList.remove("status-loading", "status-ready", "status-error");
  pill.classList.add(`status-${state}`);
  text.textContent = label;
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabId}`);
  });
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

function readFormInputs() {
  return {
    Crop: document.getElementById("input-crop").value,
    State: document.getElementById("input-state").value,
    Season: document.getElementById("input-season").value,
    Crop_Year: Number(document.getElementById("input-year").value),
    Area: Number(document.getElementById("input-area").value),
    Annual_Rainfall: Number(document.getElementById("input-rainfall").value),
    Fertilizer: Number(document.getElementById("input-fertilizer").value),
    Pesticide: Number(document.getElementById("input-pesticide").value),
  };
}

function populateFormInputs(inputs, actualYield = null) {
  document.getElementById("input-crop").value = inputs.Crop;
  document.getElementById("input-state").value = inputs.State;
  document.getElementById("input-season").value = inputs.Season;
  document.getElementById("input-year").value = inputs.Crop_Year;
  document.getElementById("input-area").value = inputs.Area;
  document.getElementById("input-rainfall").value = inputs.Annual_Rainfall;
  document.getElementById("input-fertilizer").value = inputs.Fertilizer;
  document.getElementById("input-pesticide").value = inputs.Pesticide;

  loadedActualYield = actualYield;
  const badge = document.getElementById("preset-actual-badge");
  if (actualYield !== null && actualYield !== undefined && Number.isFinite(Number(actualYield))) {
    badge.textContent = `Ground Truth Yield: ${Number(actualYield).toFixed(4)} t/ha`;
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");
  }
}

function renderPredictionResult(res, formInput) {
  document.getElementById("pred-yield-value").textContent = formatNumber(res.predictedYield, 4);
  document.getElementById("pred-production-value").textContent = formatNumber(res.estimatedProduction, 1);
  document.getElementById("pred-latency-badge").textContent = `${res.latencyMs.toFixed(2)} ms WASM`;
  document.getElementById("pred-log-value").textContent = res.logPred.toFixed(5);
  document.getElementById("pred-fert-ha").textContent = `${formatNumber(res.engineered.fertPerHa, 2)} kg/ha`;
  document.getElementById("pred-pest-ha").textContent = `${formatNumber(res.engineered.pestPerHa, 3)} kg/ha`;

  const box = document.getElementById("baseline-comparison-box");
  const cmp = res.baselineComparison;
  const parts = [];
  if (cmp.pctDiff !== null) {
    const sign = cmp.pctDiff >= 0 ? "+" : "";
    const cls = cmp.pctDiff >= 0 ? "badge-emerald" : "badge-amber";
    parts.push(
      `<span class="badge ${cls}">${sign}${cmp.pctDiff.toFixed(1)}% vs historical median</span> ` +
      `<span>(${formatNumber(cmp.referenceMedian, 3)} t/ha for ${cmp.scope})</span>`
    );
  } else {
    parts.push(`<span class="muted-text">No historical baseline available for ${formInput.Crop}.</span>`);
  }

  if (loadedActualYield !== null && loadedActualYield !== undefined) {
    const absErr = Math.abs(loadedActualYield - res.predictedYield);
    parts.push(
      `<div style="margin-top:0.35rem;"><strong>Benchmark Ground Truth:</strong> ` +
      `<code>${Number(loadedActualYield).toFixed(4)}</code> t/ha ` +
      `(Abs Error: <code>${absErr.toFixed(4)}</code>)</div>`
    );
  }
  box.innerHTML = parts.join("");
}

function resetWhatIfSliders() {
  ["rainfall", "fertilizer", "pesticide"].forEach((k) => {
    document.getElementById(`slider-${k}`).value = "0";
    document.getElementById(`slider-${k}-val`).textContent = "0%";
  });
}

async function updateWhatIfSimulation() {
  if (!activeBaseInput || !activeBasePrediction) return;

  const rainPct = Number(document.getElementById("slider-rainfall").value);
  const fertPct = Number(document.getElementById("slider-fertilizer").value);
  const pestPct = Number(document.getElementById("slider-pesticide").value);

  document.getElementById("slider-rainfall-val").textContent = `${rainPct > 0 ? "+" : ""}${rainPct}%`;
  document.getElementById("slider-fertilizer-val").textContent = `${fertPct > 0 ? "+" : ""}${fertPct}%`;
  document.getElementById("slider-pesticide-val").textContent = `${pestPct > 0 ? "+" : ""}${pestPct}%`;

  const scenarioInput = {
    ...activeBaseInput,
    Annual_Rainfall: activeBaseInput.Annual_Rainfall * (1 + rainPct / 100),
    Fertilizer: activeBaseInput.Fertilizer * (1 + fertPct / 100),
    Pesticide: activeBaseInput.Pesticide * (1 + pestPct / 100),
  };

  const scenRes = await predictYield(scenarioInput);
  const baseY = activeBasePrediction.predictedYield;
  const delta = scenRes.predictedYield - baseY;
  const deltaPct = baseY > 0 ? (delta / baseY) * 100 : 0;

  document.getElementById("whatif-yield").textContent = `${scenRes.predictedYield.toFixed(4)} t/ha`;
  document.getElementById("whatif-delta-val").textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(4)} (${deltaPct >= 0 ? "+" : ""}${deltaPct.toFixed(2)}%)`;

  // Compute sensitivity curve across -30, -15, 0, +15, +30 for each factor independently
  const steps = [-30, -15, 0, 15, 30];
  const rainfall = [];
  const fertilizer = [];
  const pesticide = [];

  for (const pct of steps) {
    const factor = 1 + pct / 100;
    rainfall.push(
      (await predictYield({ ...activeBaseInput, Annual_Rainfall: activeBaseInput.Annual_Rainfall * factor })).predictedYield
    );
    fertilizer.push(
      (await predictYield({ ...activeBaseInput, Fertilizer: activeBaseInput.Fertilizer * factor })).predictedYield
    );
    pesticide.push(
      (await predictYield({ ...activeBaseInput, Pesticide: activeBaseInput.Pesticide * factor })).predictedYield
    );
  }

  renderSensitivityChart("sensitivity-chart", { steps, rainfall, fertilizer, pesticide });
}

async function executePrediction(formInput, shouldLog = true) {
  const res = await predictYield(formInput);
  activeBaseInput = { ...formInput };
  activeBasePrediction = res;

  renderPredictionResult(res, formInput);
  resetWhatIfSliders();
  await updateWhatIfSimulation();

  if (shouldLog) {
    appendCustomLogEntry({
      ...formInput,
      predicted_yield: Number(res.predictedYield.toFixed(4)),
      estimated_production: Number(res.estimatedProduction.toFixed(2)),
      baseline_pct_diff: res.baselineComparison.pctDiff,
    });
  }
  return res;
}

function initPredictorTab(schema) {
  const { dropdown_options: opts, numeric_feature_stats: stats, sample_presets: presets } = schema.ui_metadata;

  const fillSelect = (id, items) => {
    const sel = document.getElementById(id);
    sel.innerHTML = items.map((v) => `<option value="${v}">${v}</option>`).join("");
  };
  fillSelect("input-crop", opts.Crop);
  fillSelect("input-state", opts.State);
  fillSelect("input-season", opts.Season);

  const setDefaults = () => {
    document.getElementById("input-crop").value = opts.Crop.includes("Rice") ? "Rice" : opts.Crop[0];
    document.getElementById("input-state").value = opts.State.includes("Punjab") ? "Punjab" : opts.State[0];
    document.getElementById("input-season").value = opts.Season.includes("Kharif") ? "Kharif" : opts.Season[0];
    document.getElementById("input-year").value = Math.round(stats.Crop_Year.median);
    document.getElementById("input-area").value = stats.Area.median;
    document.getElementById("input-rainfall").value = stats.Annual_Rainfall.median;
    document.getElementById("input-fertilizer").value = stats.Fertilizer.median;
    document.getElementById("input-pesticide").value = stats.Pesticide.median;
  };

  Object.entries(stats).forEach(([col, s]) => {
    const hint = document.getElementById(`hint-${col}`);
    if (hint) {
      hint.textContent = `Range: ${formatNumber(s.min, 1)}–${formatNumber(s.max, 1)} ${s.unit} (median ${formatNumber(s.median, 1)})`;
    }
  });

  // Preset chips
  const chipRow = document.getElementById("preset-chips");
  chipRow.innerHTML = "";
  presets.forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = p.label;
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".chip-btn").forEach((c) => c.classList.toggle("active", c === btn));
      populateFormInputs(p.inputs, p.actual_yield);
      await executePrediction(p.inputs, true);
    });
    chipRow.appendChild(btn);
    if (idx === 0) {
      btn.classList.add("active");
      populateFormInputs(p.inputs, p.actual_yield);
    }
  });

  if (!presets.length) setDefaults();

  document.getElementById("predict-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    loadedActualYield = null;
    document.getElementById("preset-actual-badge").classList.add("hidden");
    document.querySelectorAll(".chip-btn").forEach((c) => c.classList.remove("active"));
    await executePrediction(readFormInputs(), true);
  });

  document.getElementById("predict-reset-btn").addEventListener("click", async () => {
    loadedActualYield = null;
    document.getElementById("preset-actual-badge").classList.add("hidden");
    document.querySelectorAll(".chip-btn").forEach((c) => c.classList.remove("active"));
    setDefaults();
    await executePrediction(readFormInputs(), false);
  });

  ["slider-rainfall", "slider-fertilizer", "slider-pesticide"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      updateWhatIfSimulation().catch(console.error);
    });
  });

  document.getElementById("whatif-reset-btn").addEventListener("click", () => {
    resetWhatIfSliders();
    updateWhatIfSimulation().catch(console.error);
  });

  document.getElementById("predict-submit-btn").disabled = false;
}

function renderPerformanceTab(metrics) {
  const best = metrics.best_model_metrics;
  const meta = metrics.model_metadata;

  const kpis = [
    { label: "Winning Model", value: meta.winning_model, unit: `${meta.num_features} features` },
    { label: "Holdout R²", value: best.r2.toFixed(4), unit: "Original scale" },
    { label: "Holdout RMSLE", value: best.rmsle.toFixed(4), unit: "Selection metric" },
    { label: "Holdout MAE", value: best.mae.toFixed(2), unit: "t/ha" },
    { label: "Holdout RMSE", value: best.rmse.toFixed(2), unit: "t/ha" },
    { label: "Median APE", value: `${best.median_ape.toFixed(1)}%`, unit: "Holdout 2017–2020" },
  ];

  document.getElementById("perf-kpis").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <span class="kpi-label">${k.label}</span>
        <div class="kpi-value">${k.value}</div>
        <span class="kpi-unit">${k.unit}</span>
      </div>`
    )
    .join("");

  // Leaderboard table
  const lbBody = document.querySelector("#leaderboard-table tbody");
  lbBody.innerHTML = metrics.leaderboard
    .map((row) => {
      const isWinner = row.model_name === meta.winning_model;
      return `
        <tr class="${isWinner ? "winner-row" : ""}">
          <td>${row.model_name}${isWinner ? ' <span class="badge badge-emerald">Winner</span>' : ""}</td>
          <td class="mono">${row.cv_rmsle_mean.toFixed(4)} ± ${row.cv_rmsle_std.toFixed(4)}</td>
          <td class="mono">${row.holdout_rmsle.toFixed(4)}</td>
          <td class="mono">${row.holdout_r2.toFixed(4)}</td>
          <td class="mono">${row.holdout_rmse.toFixed(2)}</td>
          <td class="mono">${row.holdout_mae.toFixed(2)}</td>
          <td class="mono">${row.holdout_median_ape.toFixed(1)}%</td>
          <td class="mono">${row.runtime_sec.toFixed(2)}s</td>
        </tr>`;
    })
    .join("");

  // Charts
  const scatterToggle = document.getElementById("scatter-log-toggle");
  renderScatterChart(metrics.actual_vs_predicted_sample, scatterToggle.checked);
  scatterToggle.addEventListener("change", () => {
    renderScatterChart(metrics.actual_vs_predicted_sample, scatterToggle.checked);
  });

  renderResidualChart(metrics.residual_histogram);

  const impSelect = document.getElementById("importance-mode-select");
  const drawImportance = () => {
    const items =
      impSelect.value === "detailed"
        ? metrics.feature_importances_detailed
        : metrics.feature_importances;
    renderImportanceChart(items);
  };
  drawImportance();
  impSelect.addEventListener("change", drawImportance);

  // Per-crop table
  const renderCropTable = (filterText = "") => {
    const q = filterText.trim().toLowerCase();
    const rows = metrics.per_crop_performance.filter((c) => !q || c.crop.toLowerCase().includes(q));
    document.querySelector("#per-crop-table tbody").innerHTML = rows
      .map(
        (c) => `
        <tr>
          <td>${c.crop}</td>
          <td class="mono">${c.test_count}</td>
          <td class="mono">${c.median_actual_yield.toFixed(3)}</td>
          <td class="mono">${c.rmsle.toFixed(4)}</td>
          <td class="mono">${c.mae.toFixed(3)}</td>
        </tr>`
      )
      .join("");
  };
  renderCropTable();
  document.getElementById("crop-perf-search").addEventListener("input", (ev) => {
    renderCropTable(ev.target.value);
  });
}

function renderExplorerTab(eda) {
  const ov = eda.dataset_overview;
  const kpis = [
    { label: "Total Records", value: ov.rows.toLocaleString(), unit: `${ov.columns} raw cols` },
    { label: "Year Span", value: `${ov.year_range.min_year}–${ov.year_range.max_year}`, unit: `${ov.year_range.unique_years} years` },
    { label: "Unique Crops", value: ov.unique_counts.crops, unit: "Cultivated varieties" },
    { label: "States / UTs", value: ov.unique_counts.states, unit: "Regional coverage" },
    { label: "Seasons", value: ov.unique_counts.seasons, unit: "Kharif, Rabi, etc." },
    { label: "Global Skewness", value: ov.target_distribution.skewness.toFixed(2), unit: `Median ${ov.target_distribution.median}` },
  ];

  document.getElementById("eda-kpis").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <span class="kpi-label">${k.label}</span>
        <div class="kpi-value">${k.value}</div>
        <span class="kpi-unit">${k.unit}</span>
      </div>`
    )
    .join("");

  renderEdaCharts(eda);
}

function renderModelCardTab(metrics, schema, eda) {
  const meta = metrics.model_metadata;
  const spec = schema.onnx_graph_spec;

  const metaItems = [
    ["Winning Model", meta.winning_model],
    ["Trained At (UTC)", meta.trained_at_utc],
    ["Git Commit SHA", meta.git_commit_sha],
    ["Temporal Split Cutoff", `Train < ${meta.split_year} / Test ≥ ${meta.split_year}`],
    ["Train / Test Rows", `${meta.train_rows.toLocaleString()} / ${meta.test_rows.toLocaleString()}`],
    ["Target Transform", `${meta.target_transform} (clip_min = ${schema.clip_min})`],
  ];
  document.getElementById("model-card-meta").innerHTML = metaItems
    .map(([k, v]) => `<div class="meta-kv-item"><span class="k">${k}</span><span class="v">${v}</span></div>`)
    .join("");

  document.getElementById("model-card-flags").innerHTML = eda.data_quality_flags
    .map((f) => `<li><strong>[${f.severity.toUpperCase()}] ${f.id}:</strong> ${f.description}</li>`)
    .join("");

  const onnxItems = [
    ["ONNX File Size", `${spec.file_size_kb} KB (${spec.file_size_mb} MB)`],
    ["Input Tensor", `${schema.model_input_name} float32 [null, ${schema.n_features}]`],
    ["Output Tensor", `${schema.model_output_name} float32 [null, 1]`],
    ["Opset Domain", spec.opsets.map((o) => `${o.domain} v${o.version}`).join(", ")],
  ];
  document.getElementById("model-card-onnx").innerHTML = onnxItems
    .map(([k, v]) => `<div class="meta-kv-item"><span class="k">${k}</span><span class="v">${v}</span></div>`)
    .join("");

  document.getElementById("footer-model-info").textContent =
    `${meta.winning_model} · ONNX ${spec.file_size_mb} MB · Trained ${meta.trained_at_utc.slice(0, 10)}`;
}

async function fetchJson(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to load ${url} (HTTP ${resp.status})`);
  }
  return resp.json();
}

async function bootstrap() {
  setupTabs();

  try {
    const [engineRes, metrics, testRecords, eda] = await Promise.all([
      initInferenceEngine(),
      fetchJson("./artifacts/metrics.json"),
      fetchJson("./artifacts/test_records.json"),
      fetchJson("./artifacts/eda_summary.json"),
    ]);

    metricsData = metrics;
    edaData = eda;
    const schema = getFeatureSchema();

    setEngineStatus("ready", `Model Ready (${engineRes.initLatencyMs.toFixed(0)} ms)`);

    initPredictorTab(schema);
    renderPerformanceTab(metricsData);
    renderExplorerTab(edaData);
    renderModelCardTab(metricsData, schema, edaData);

    initRecordsModule(testRecords, async (record, actualYield = null) => {
      switchTab("predict");
      populateFormInputs(record, actualYield);
      document.querySelectorAll(".chip-btn").forEach((c) => c.classList.remove("active"));
      await executePrediction(readFormInputs(), false);
    });

    // Run initial prediction cleanly for preset #1 without polluting localStorage on first paint
    if (schema.ui_metadata.sample_presets.length > 0) {
      const p0 = schema.ui_metadata.sample_presets[0];
      await executePrediction(p0.inputs, false);
    }
  } catch (err) {
    console.error("Dashboard initialization failed:", err);
    setEngineStatus("error", "Engine Error");
    showGlobalError(err.message || String(err));
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
