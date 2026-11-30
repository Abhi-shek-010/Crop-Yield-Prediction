/**
 * Tab 3: Held-Out Benchmark Records explorer + localStorage My Test Log + CSV export.
 */

const STORAGE_KEY = "crop_yield_custom_test_log_v1";
const PAGE_SIZE = 15;

let allBenchmarkRecords = [];
let filteredRecords = [];
let currentPage = 1;
let sortKey = "id";
let sortAsc = true;
let onLoadIntoPredictorCb = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function getCustomLog() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveCustomLog(entries) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
  renderCustomLogTable();
}

export function appendCustomLogEntry(entry) {
  const entries = getCustomLog();
  entries.unshift({
    logId: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    timestamp: new Date().toISOString(),
    ...entry,
  });
  // Cap to latest 200 runs so localStorage stays lightweight
  saveCustomLog(entries.slice(0, 200));
}

export function deleteCustomLogEntry(logId) {
  const entries = getCustomLog().filter((e) => e.logId !== logId);
  saveCustomLog(entries);
}

export function clearCustomLog() {
  saveCustomLog([]);
}

export function exportCustomLogToCsv() {
  const entries = getCustomLog();
  if (!entries.length) {
    alert("No custom test runs logged yet.");
    return;
  }
  const cols = [
    "timestamp",
    "Crop",
    "Crop_Year",
    "Season",
    "State",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "predicted_yield",
    "estimated_production",
    "baseline_pct_diff",
  ];
  const csvEscape = (v) => {
    const s = String(v ?? "");
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [
    cols.join(","),
    ...entries.map((row) => cols.map((c) => csvEscape(row[c])).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `crop_yield_test_log_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function applyBenchmarkFilters() {
  const q = document.getElementById("rec-search").value.trim().toLowerCase();
  const crop = document.getElementById("rec-filter-crop").value;
  const state = document.getElementById("rec-filter-state").value;
  const season = document.getElementById("rec-filter-season").value;
  const errMode = document.getElementById("rec-filter-error").value;

  filteredRecords = allBenchmarkRecords.filter((r) => {
    if (crop && r.Crop !== crop) return false;
    if (state && r.State !== state) return false;
    if (season && r.Season !== season) return false;
    if (errMode === "le10" && r.pct_error > 10) return false;
    if (errMode === "le25" && r.pct_error > 25) return false;
    if (errMode === "gt25" && r.pct_error <= 25) return false;
    if (errMode === "gt50" && r.pct_error <= 50) return false;
    if (q) {
      const hay = `${r.Crop} ${r.State} ${r.Season} ${r.Crop_Year}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filteredRecords.sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    if (typeof av === "number" && typeof bv === "number") {
      return sortAsc ? av - bv : bv - av;
    }
    return sortAsc
      ? String(av).localeCompare(String(bv))
      : String(bv).localeCompare(String(av));
  });

  currentPage = 1;
  renderBenchmarkTable();
}

function renderBenchmarkTable() {
  const tbody = document.querySelector("#benchmark-records-table tbody");
  const pageInfo = document.getElementById("rec-page-info");
  const prevBtn = document.getElementById("rec-prev-btn");
  const nextBtn = document.getElementById("rec-next-btn");

  const total = filteredRecords.length;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  currentPage = Math.min(Math.max(1, currentPage), totalPages);
  const startIdx = (currentPage - 1) * PAGE_SIZE;
  const slice = filteredRecords.slice(startIdx, startIdx + PAGE_SIZE);

  if (!slice.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted-text">No matching records found.</td></tr>`;
    pageInfo.textContent = "Showing 0–0 of 0";
  } else {
    tbody.innerHTML = slice
      .map(
        (r) => `
      <tr>
        <td>${escapeHtml(r.Crop)}</td>
        <td class="mono">${r.Crop_Year}</td>
        <td>${escapeHtml(r.Season)}</td>
        <td>${escapeHtml(r.State)}</td>
        <td class="mono">${Number(r.actual_yield).toFixed(3)}</td>
        <td class="mono">${Number(r.predicted_yield).toFixed(3)}</td>
        <td class="mono">${Number(r.pct_error).toFixed(1)}%</td>
        <td>
          <button class="btn btn-ghost btn-sm load-rec-btn" data-id="${r.id}" type="button">
            Load into Predictor
          </button>
        </td>
      </tr>`
      )
      .join("");

    pageInfo.textContent = `Showing ${startIdx + 1}–${startIdx + slice.length} of ${total} (Page ${currentPage}/${totalPages})`;
  }

  prevBtn.disabled = currentPage <= 1;
  nextBtn.disabled = currentPage >= totalPages;
}

export function renderCustomLogTable() {
  const entries = getCustomLog();
  const countEl = document.getElementById("custom-log-count");
  if (countEl) countEl.textContent = String(entries.length);

  const tbody = document.querySelector("#custom-log-table tbody");
  if (!tbody) return;

  if (!entries.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted-text">No predictions logged yet. Run a prediction in Tab 1.</td></tr>`;
    return;
  }

  tbody.innerHTML = entries
    .map((e) => {
      const timeShort = e.timestamp ? e.timestamp.replace("T", " ").slice(0, 19) : "—";
      const diffText =
        e.baseline_pct_diff === null || e.baseline_pct_diff === undefined
          ? "—"
          : `${e.baseline_pct_diff >= 0 ? "+" : ""}${Number(e.baseline_pct_diff).toFixed(1)}%`;
      return `
        <tr>
          <td class="mono">${escapeHtml(timeShort)}</td>
          <td>${escapeHtml(e.Crop)}</td>
          <td class="mono">${e.Crop_Year}</td>
          <td>${escapeHtml(e.Season)}</td>
          <td>${escapeHtml(e.State)}</td>
          <td class="mono">${Number(e.Area).toLocaleString()}</td>
          <td class="mono"><strong>${Number(e.predicted_yield).toFixed(3)}</strong></td>
          <td class="mono">${diffText}</td>
          <td class="btn-group">
            <button class="btn btn-ghost btn-sm reload-custom-btn" data-log-id="${escapeHtml(e.logId)}" type="button">Load</button>
            <button class="btn btn-danger btn-sm del-custom-btn" data-log-id="${escapeHtml(e.logId)}" type="button">Delete</button>
          </td>
        </tr>`;
    })
    .join("");
}

export function initRecordsModule(records, onLoadIntoPredictor) {
  allBenchmarkRecords = Array.isArray(records) ? records : [];
  onLoadIntoPredictorCb = onLoadIntoPredictor;

  const populateFilter = (id, key) => {
    const sel = document.getElementById(id);
    const vals = [...new Set(allBenchmarkRecords.map((r) => r[key]))].sort();
    for (const v of vals) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      sel.appendChild(opt);
    }
  };

  populateFilter("rec-filter-crop", "Crop");
  populateFilter("rec-filter-state", "State");
  populateFilter("rec-filter-season", "Season");

  ["rec-search", "rec-filter-crop", "rec-filter-state", "rec-filter-season", "rec-filter-error"].forEach(
    (id) => {
      document.getElementById(id).addEventListener("input", applyBenchmarkFilters);
      document.getElementById(id).addEventListener("change", applyBenchmarkFilters);
    }
  );

  document.querySelectorAll("#benchmark-records-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (sortKey === key) {
        sortAsc = !sortAsc;
      } else {
        sortKey = key;
        sortAsc = true;
      }
      applyBenchmarkFilters();
    });
  });

  document.getElementById("rec-prev-btn").addEventListener("click", () => {
    if (currentPage > 1) {
      currentPage -= 1;
      renderBenchmarkTable();
    }
  });
  document.getElementById("rec-next-btn").addEventListener("click", () => {
    currentPage += 1;
    renderBenchmarkTable();
  });

  document.querySelector("#benchmark-records-table tbody").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".load-rec-btn");
    if (!btn) return;
    const id = Number(btn.dataset.id);
    const rec = allBenchmarkRecords.find((r) => r.id === id);
    if (rec && onLoadIntoPredictorCb) {
      onLoadIntoPredictorCb(rec, rec.actual_yield);
    }
  });

  document.querySelector("#custom-log-table tbody").addEventListener("click", (ev) => {
    const delBtn = ev.target.closest(".del-custom-btn");
    if (delBtn) {
      deleteCustomLogEntry(delBtn.dataset.logId);
      return;
    }
    const reloadBtn = ev.target.closest(".reload-custom-btn");
    if (reloadBtn) {
      const entry = getCustomLog().find((e) => e.logId === reloadBtn.dataset.logId);
      if (entry && onLoadIntoPredictorCb) {
        onLoadIntoPredictorCb(entry, null);
      }
    }
  });

  document.getElementById("export-csv-btn").addEventListener("click", exportCustomLogToCsv);
  document.getElementById("clear-log-btn").addEventListener("click", () => {
    if (confirm("Clear all custom prediction logs from localStorage?")) {
      clearCustomLog();
    }
  });

  // Subtab switching
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".subtab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `subtab-${target}`);
      });
    });
  });

  applyBenchmarkFilters();
  renderCustomLogTable();
}
