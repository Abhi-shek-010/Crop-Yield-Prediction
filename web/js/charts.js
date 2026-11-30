/**
 * Chart.js 4.x visualization builders for Predict (Sensitivity),
 * Model Performance, and Data Explorer tabs.
 */

const chartRegistry = new Map();

function upsertChart(canvasId, config) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || typeof globalThis.Chart === "undefined") return null;

  const existing = chartRegistry.get(canvasId);
  if (existing) {
    existing.destroy();
  }
  const chart = new globalThis.Chart(canvas.getContext("2d"), config);
  chartRegistry.set(canvasId, chart);
  return chart;
}

export function renderSensitivityChart(canvasId, seriesData) {
  const labels = seriesData.steps.map((s) => `${s > 0 ? "+" : ""}${s}%`);
  return upsertChart(canvasId, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Rainfall",
          data: seriesData.rainfall,
          borderColor: "#0284c7",
          backgroundColor: "rgba(2, 132, 199, 0.12)",
          tension: 0.25,
          borderWidth: 2,
          pointRadius: 3,
        },
        {
          label: "Fertilizer",
          data: seriesData.fertilizer,
          borderColor: "#059669",
          backgroundColor: "rgba(5, 150, 105, 0.12)",
          tension: 0.25,
          borderWidth: 2,
          pointRadius: 3,
        },
        {
          label: "Pesticide",
          data: seriesData.pesticide,
          borderColor: "#d97706",
          backgroundColor: "rgba(217, 119, 6, 0.12)",
          tension: 0.25,
          borderWidth: 2,
          pointRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(3)} t/ha`,
          },
        },
      },
      scales: {
        y: {
          title: { display: true, text: "Predicted Yield", font: { size: 11 } },
          ticks: { font: { size: 10 } },
        },
        x: {
          ticks: { font: { size: 10 } },
        },
      },
    },
  });
}

export function renderScatterChart(samplePoints, useLogScale = true) {
  const pts = samplePoints
    .filter((p) => (!useLogScale || (p.actual_yield > 0 && p.predicted_yield > 0)))
    .map((p) => ({
      x: useLogScale ? Math.log10(p.actual_yield) : p.actual_yield,
      y: useLogScale ? Math.log10(p.predicted_yield) : p.predicted_yield,
      rawActual: p.actual_yield,
      rawPred: p.predicted_yield,
      crop: p.crop,
      year: p.year,
    }));

  const coords = pts.flatMap((p) => [p.x, p.y]);
  const minVal = coords.length ? Math.min(...coords) : 0;
  const maxVal = coords.length ? Math.max(...coords) : 1;

  return upsertChart("scatter-chart", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Test Sample",
          data: pts,
          backgroundColor: "rgba(5, 150, 105, 0.52)",
          borderColor: "#047857",
          pointRadius: 3.5,
        },
        {
          type: "line",
          label: "Ideal y = x",
          data: [
            { x: minVal, y: minVal },
            { x: maxVal, y: maxVal },
          ],
          borderColor: "#dc2626",
          borderDash: [6, 4],
          borderWidth: 1.8,
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom" },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const r = ctx.raw;
              if (!r || r.crop === undefined) return "Ideal y = x";
              return `${r.crop} (${r.year}): Actual=${r.rawActual.toFixed(2)}, Pred=${r.rawPred.toFixed(2)}`;
            },
          },
        },
      },
      scales: {
        x: {
          title: {
            display: true,
            text: useLogScale ? "log10(Actual Yield)" : "Actual Yield",
          },
        },
        y: {
          title: {
            display: true,
            text: useLogScale ? "log10(Predicted Yield)" : "Predicted Yield",
          },
        },
      },
    },
  });
}

export function renderResidualChart(residualHist) {
  const { counts, bin_edges: edges } = residualHist;
  const labels = counts.map((_, i) => {
    const mid = (edges[i] + edges[i + 1]) / 2;
    return mid.toFixed(2);
  });

  return upsertChart("residual-chart", {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Test Records",
          data: counts,
          backgroundColor: "rgba(13, 148, 136, 0.72)",
          borderColor: "#0f766e",
          borderWidth: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: { title: { display: true, text: "Log Error: log1p(Actual) - log1p(Predicted)" } },
        y: { title: { display: true, text: "Count" }, beginAtZero: true },
      },
    },
  });
}

export function renderImportanceChart(items) {
  const sorted = [...items].slice(0, 15).reverse();
  return upsertChart("importance-chart", {
    type: "bar",
    data: {
      labels: sorted.map((d) => d.feature),
      datasets: [
        {
          label: "Normalized Importance",
          data: sorted.map((d) => Number((d.importance * 100).toFixed(2))),
          backgroundColor: "rgba(5, 150, 105, 0.78)",
          borderColor: "#047857",
          borderWidth: 1,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.parsed.x.toFixed(2)}%`,
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "Importance (%)" }, beginAtZero: true },
      },
    },
  });
}

export function renderEdaCharts(eda) {
  // 1. Yearly Yield Trend
  upsertChart("yearly-trend-chart", {
    type: "line",
    data: {
      labels: eda.yield_by_year.map((r) => r.year),
      datasets: [
        {
          label: "Median Yield",
          data: eda.yield_by_year.map((r) => r.median_yield),
          borderColor: "#059669",
          backgroundColor: "rgba(5, 150, 105, 0.14)",
          yAxisID: "y",
          tension: 0.25,
        },
        {
          label: "Mean Yield",
          data: eda.yield_by_year.map((r) => r.mean_yield),
          borderColor: "#0284c7",
          backgroundColor: "rgba(2, 132, 199, 0.12)",
          yAxisID: "y1",
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
      scales: {
        y: { type: "linear", position: "left", title: { display: true, text: "Median Yield" } },
        y1: {
          type: "linear",
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Mean Yield" },
        },
      },
    },
  });

  // 2. Top Crops by Area
  const topCrops = [...eda.top_crops_by_area].reverse();
  upsertChart("top-crops-chart", {
    type: "bar",
    data: {
      labels: topCrops.map((c) => c.crop),
      datasets: [
        {
          label: "Total Cultivated Area (M ha)",
          data: topCrops.map((c) => Number((c.total_area / 1e6).toFixed(2))),
          backgroundColor: "rgba(5, 150, 105, 0.75)",
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Total Area (Million ha)" }, beginAtZero: true },
      },
    },
  });

  // 3. Season Distribution
  upsertChart("season-chart", {
    type: "bar",
    data: {
      labels: eda.season_distribution.map((s) => s.season),
      datasets: [
        {
          label: "Record Count",
          data: eda.season_distribution.map((s) => s.record_count),
          backgroundColor: "rgba(13, 148, 136, 0.78)",
          yAxisID: "y",
        },
        {
          label: "Median Yield",
          type: "line",
          data: eda.season_distribution.map((s) => s.median_yield),
          borderColor: "#d97706",
          backgroundColor: "#d97706",
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
      scales: {
        y: { type: "linear", position: "left", title: { display: true, text: "Records" }, beginAtZero: true },
        y1: {
          type: "linear",
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Median Yield" },
          beginAtZero: true,
        },
      },
    },
  });

  // 4. State Average Rainfall vs Median Yield
  upsertChart("state-chart", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "States (n=30)",
          data: eda.state_summary.map((s) => ({
            x: s.avg_rainfall,
            y: s.median_yield,
            state: s.state,
            count: s.record_count,
          })),
          backgroundColor: "rgba(2, 132, 199, 0.65)",
          borderColor: "#0369a1",
          pointRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const r = ctx.raw;
              return `${r.state}: Rain=${r.x.toFixed(0)} mm, Median Yield=${r.y.toFixed(2)} (n=${r.count})`;
            },
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "Average Annual Rainfall (mm)" } },
        y: { title: { display: true, text: "Median Yield (t/ha)" }, beginAtZero: true },
      },
    },
  });
}
