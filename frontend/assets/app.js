// Sentinel · web frontend. Consumes the Sentinel REST API (FastAPI).
// Works served by the API itself (/app/) or as a static site (GitHub Pages / Vercel) pointing to the API URL.
const $ = (s) => document.querySelector(s);
const fmt = (x, d = 3) => (x === null || x === undefined || x === "") ? "—" : Number(x).toFixed(d);
const pct = (x, d = 1) => (x === null || x === undefined) ? "—" : (100 * x).toFixed(d) + " %";
const r4 = (v) => (typeof v === "number" && !Number.isInteger(v)) ? +v.toFixed(4) : (v ?? "missing");
const COLOR = { APPROVE: "#1a7f4b", REVIEW: "#b26a00", BLOCK: "#b42318" };
const LEVEL = { STABLE: "#1a7f4b", WATCH: "#b26a00", ALERT: "#b42318" };
const MODEL = { logistic_regression: "Logistic regression", gradient_boosting: "Gradient boosting", lightgbm: "LightGBM" };
const mname = (n) => MODEL[n] || n;

const LABEL = {
  customer_age: "Age", income: "Income (decile)", employment_status: "Employment status",
  housing_status: "Housing status", credit_risk_score: "Credit risk score", proposed_credit_limit: "Proposed limit",
  payment_type: "Plan type", has_other_cards: "Other cards", bank_months_count: "Prev. account months",
  intended_balcon_amount: "Initial amount", name_email_similarity: "Name-email similarity",
  email_is_free: "Free email", phone_home_valid: "Valid home phone", phone_mobile_valid: "Valid mobile",
  prev_address_months_count: "Months prev. address", current_address_months_count: "Months curr. address",
  foreign_request: "Foreign request", velocity_6h: "Applications/h (6 h)", velocity_24h: "Applications/h (24 h)",
  velocity_4w: "Applications/h (4 wk)", zip_count_4w: "Same zip code apps", bank_branch_count_8w: "Same branch apps",
  date_of_birth_distinct_emails_4w: "Emails same birth date", days_since_request: "Days since request",
  source: "Channel", device_os: "Operating system", session_length_in_minutes: "Session minutes",
  keep_alive_session: "Stay logged in", device_distinct_emails_8w: "Emails same device",
};
const GROUPS = {
  "Applicant": ["customer_age", "income", "employment_status", "housing_status", "credit_risk_score",
    "proposed_credit_limit", "payment_type", "has_other_cards", "bank_months_count", "intended_balcon_amount"],
  "Identity & contact": ["name_email_similarity", "email_is_free", "phone_home_valid", "phone_mobile_valid",
    "prev_address_months_count", "current_address_months_count", "foreign_request"],
  "Behaviour (velocity)": ["velocity_6h", "velocity_24h", "velocity_4w", "zip_count_4w",
    "bank_branch_count_8w", "date_of_birth_distinct_emails_4w", "days_since_request"],
  "Device & session": ["source", "device_os", "session_length_in_minutes", "keep_alive_session", "device_distinct_emails_8w"],
};
const VIEWS = {
  score: ["Score an application", "Real-time fraud score for a digital bank account opening application."],
  queue: ["Alert queue", "Batch scoring: ranks which applications the fraud prevention team reviews first."],
  monitoring: ["Monitoring & drift", "Is the model still working? Monthly performance and changes in the input data."],
  model: ["Model & fairness", "Model card of the model registered with MLflow: comparison, fairness and lineage."],
};
const COLS = { score: "Score", decision: "Decision", fraud_bool: "Actual fraud", month: "Month", customer_age: "Age",
  income: "Income", device_os: "OS", source: "Channel", credit_risk_score: "Credit score" };

let API = "", SCHEMA = null, CARD = null;

function resolveApi() {
  const q = new URLSearchParams(location.search).get("api");
  if (q) { localStorage.setItem("sentinel_api", q); return q; }
  if (window.SENTINEL_API) return window.SENTINEL_API;
  if (location.pathname.startsWith("/app")) return "";            // served by the API itself
  return localStorage.getItem("sentinel_api") || null;            // static hosting: needs a URL
}
async function api(path, opts) {
  if (API === null) throw new Error("Not connected to an API. Paste the API URL above.");
  const r = await fetch(API.replace(/\/+$/, "") + path, opts);
  const j = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(j.detail ? (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)) : r.statusText);
  return j;
}

// ---------- navigation ----------
document.querySelectorAll(".nav").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".nav").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + b.dataset.view));
  const [t, s] = VIEWS[b.dataset.view]; $("#view-title").textContent = t; $("#crumb-view").textContent = t; $("#view-sub").textContent = s;
}));

// ---------- form ----------
function buildForm() {
  const box = $("#fields"); box.innerHTML = "";
  for (const [group, vars] of Object.entries(GROUPS)) {
    const fs = document.createElement("fieldset");
    fs.innerHTML = `<legend>${group}</legend>`;
    for (const v of vars) {
      const n = SCHEMA.numeric[v], c = SCHEMA.categorical[v];
      const d = document.createElement("div"); d.className = "field";
      const tip = (n || c).description;
      if (c) {
        d.innerHTML = `<label title="${tip}">${LABEL[v] || v}</label><select name="${v}">${
          c.values.map((x) => `<option ${x === c.mode ? "selected" : ""}>${x}</option>`).join("")}</select>`;
      } else if (n.min === 0 && n.max === 1 && n.integer) {
        d.innerHTML = `<label title="${tip}">${LABEL[v] || v}</label><select name="${v}"><option value="0">No</option><option value="1">Yes</option></select>`;
        d.querySelector("select").value = String(Math.round(n.median));
      } else {
        d.innerHTML = `<label title="${tip}">${LABEL[v] || v}</label><input name="${v}" type="number" step="any" value="${n.median}" placeholder="${n.nullable ? "empty = missing" : ""}">`;
      }
      fs.appendChild(d);
    }
    box.appendChild(fs);
  }
}
function readForm() {
  const o = {};
  for (const el of $("#form").querySelectorAll("input,select")) {
    if (!el.name) continue;
    o[el.name] = SCHEMA.categorical[el.name] ? el.value : (el.value === "" ? null : Number(el.value));
  }
  return o;
}
function fillForm(s) {
  for (const [k, v] of Object.entries(s)) {
    const el = $(`#form [name="${k}"]`);
    if (el) el.value = v === null ? "" : (SCHEMA.categorical[k] ? v : +Number(v).toFixed(4));
  }
}
document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", async () => {
  try { fillForm(await api("/v1/example/" + b.dataset.example)); $("#form").requestSubmit(); }
  catch (err) { $("#result").innerHTML = `<div class="error">${err.message}</div>`; }
}));

// position on the gauge: 0-50 % up to the review threshold, 50-80 % up to block, 80-100 % above
function gauge(s, tr, tb) {
  if (s < tr) return 50 * s / tr;
  if (s < tb) return 50 + 30 * (s - tr) / (tb - tr);
  return Math.min(100, 80 + 20 * (s - tb) / (1 - tb));
}
$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = $("#result");
  try {
    const r = await api("/v1/applications/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(readForm()) });
    const maxEf = Math.max(...r.reasons.map((x) => Math.abs(x.effect)), 1e-9);
    box.innerHTML = `
      <div class="verdict ${r.decision}"><small>Model decision</small><b>${r.decision}</b>${r.action}</div>
      <div class="scale"><div class="needle" style="left:${gauge(r.score, r.thresholds.review, r.thresholds.block)}%"></div></div>
      <div class="scale-labels"><span>0</span><span>review ${fmt(r.thresholds.review, 3)}</span><span>block ${fmt(r.thresholds.block, 3)}</span><span>1</span></div>
      <div class="metrics">
        <div><small>Fraud score</small><b>${fmt(r.score, 4)}</b></div>
        <div><small>Risk vs. review</small><b>${fmt(r.relative_risk, 2)}</b></div>
        <div><small>Latency</small><b>${fmt(r.latency_ms, 0)} ms</b></div>
      </div>
      <h3>Key risk drivers</h3>
      <p class="note">Change in the score if the feature had a typical value. Red = raises the risk.</p>
      ${r.reasons.map((x) => `<div class="reason"><div>${LABEL[x.feature] || x.feature}
          <em>value ${r4(x.value)} · typical ${r4(x.typical_value)}</em></div>
          <div><div class="bar" style="width:${Math.max(4, 100 * Math.abs(x.effect) / maxEf)}%;background:${x.effect > 0 ? "#b42318" : "#1a7f4b"}"></div>
          <em>${x.effect > 0 ? "+" : ""}${fmt(x.effect, 4)}</em></div></div>`).join("")}
      <p class="note" style="margin-top:10px">ID ${r.id} · ${r.model}</p>`;
  } catch (err) { box.innerHTML = `<div class="error">${err.message}</div>`; }
});

// ---------- alert queue ----------
async function runBatch(file) {
  const fd = new FormData(); fd.append("file", file);
  const t = $("#batch-table"); t.classList.add("empty"); t.innerHTML = "Scoring…";
  try {
    const r = await api("/v1/applications/batch?top=50", { method: "POST", body: fd });
    const s = r.summary, d = s.decisions;
    const kpi = (title, v, c) => `<div class="kpi" style="border-top-color:${c}"><small>${title}</small><b>${v}</b></div>`;
    $("#batch-kpis").innerHTML = kpi("Applications", s.rows.toLocaleString("en-US"), "#1e4f91") +
      kpi("Block", d.BLOCK, COLOR.BLOCK) + kpi("Review", d.REVIEW, COLOR.REVIEW) + kpi("Approve", d.APPROVE, COLOR.APPROVE) +
      (s.recall !== undefined ? kpi("Frauds caught", `${s.frauds_caught}/${s.actual_frauds}`, "#0d1b2a") + kpi("Legit flagged", pct(s.fpr), "#0d1b2a") : "");
    const cols = Object.keys(r.alerts[0] || {});
    t.classList.remove("empty");
    t.innerHTML = `<h3>Top 50 by risk</h3><table><tr>${cols.map((c) => `<th>${COLS[c] || c}</th>`).join("")}</tr>${
      r.alerts.map((f) => `<tr>${cols.map((c) => c === "decision" ? `<td><span class="tag" style="background:${COLOR[f[c]]}">${f[c]}</span></td>` :
        `<td>${r4(f[c])}</td>`).join("")}</tr>`).join("")}</table>`;
    const g = new FormData(); g.append("file", file);
    const blob = await (await fetch(API.replace(/\/+$/, "") + "/v1/applications/batch?format=csv", { method: "POST", body: g })).blob();
    const a = $("#batch-download"); a.href = URL.createObjectURL(blob); a.download = "alert_queue.csv"; a.hidden = false;
  } catch (err) { t.innerHTML = `<div class="error">${err.message}</div>`; }
}
async function sample() { const b = await (await fetch("data/sample_month7.csv")).blob(); return new File([b], "sample_month7.csv"); }
$("#batch-csv").addEventListener("change", (e) => e.target.files[0] && runBatch(e.target.files[0]));
$("#batch-sample").addEventListener("click", async () => runBatch(await sample()));

// ---------- monitoring ----------
function lineChart(months) {
  const ks = Object.keys(months).map(Number).sort((a, b) => a - b);
  const W = 460, H = 270, L = 44, R = 30, T = 16, B = 62;
  const x = (i) => L + 24 + (ks.length === 1 ? (W - L - R - 48) / 2 : i * (W - L - R - 48) / (ks.length - 1));
  const y = (v) => T + (1 - v / 0.8) * (H - T - B);
  const series = (k, c) => `<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${ks.map((m, i) => `${x(i)},${y(months[m][k])}`).join(" ")}"/>` +
    ks.map((m, i) => `<circle cx="${x(i)}" cy="${y(months[m][k])}" r="4" fill="${c}"/><text x="${x(i)}" y="${y(months[m][k]) + (-9)}" font-size="10" text-anchor="middle" fill="#0f172a">${(100 * months[m][k]).toFixed(1)}%</text>`).join("");
  let g = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
  for (const v of [0, .2, .4, .6, .8]) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#e2e8f0"/><text x="${L - 6}" y="${y(v) + 3}" font-size="10" text-anchor="end" fill="#64748b">${v * 100}%</text>`;
  g += `<line x1="${L}" x2="${W - R}" y1="${y(.05)}" y2="${y(.05)}" stroke="#b26a00" stroke-dasharray="4 3"/><text x="${(x(0) + x(ks.length - 1)) / 2}" y="${y(.05) + 13}" font-size="10" text-anchor="middle" fill="#64748b">FPR target 5 %</text>`;
  g += series("recall", "#1e4f91") + series("fpr", "#b42318");
  g += ks.map((m, i) => `<text x="${x(i)}" y="${H - 36}" font-size="11" text-anchor="middle" fill="#0f172a">month ${m}</text>`).join("");
  g += `<text x="${L}" y="${H - 8}" font-size="11" fill="#0f172a"><tspan fill="#1e4f91">●</tspan> fraud caught (recall)</text><text x="${L + 190}" y="${H - 8}" font-size="11" fill="#0f172a"><tspan fill="#b42318">●</tspan> legit flagged (FPR)</text></svg>`;
  return g;
}
function barsH(rows) {
  const W = 460, rh = 20, L = 190, H = rows.length * rh + 10, max = Math.max(0.3, ...rows.map((f) => f.psi));
  return `<svg viewBox="0 0 ${W} ${H}" width="100%">${rows.map((f, i) => `
    <text x="${L - 6}" y="${i * rh + 14}" font-size="10.5" text-anchor="end" fill="#0f172a">${LABEL[f.feature] || f.feature}</text>
    <rect x="${L}" y="${i * rh + 4}" width="${Math.max(2, (W - L - 60) * f.psi / max)}" height="13" rx="3" fill="${LEVEL[f.level]}"/>
    <text x="${L + Math.max(2, (W - L - 60) * f.psi / max) + 5}" y="${i * rh + 14}" font-size="10" fill="#64748b">${f.psi.toFixed(3)}</text>`).join("")}
    <line x1="${L + (W - L - 60) * 0.1 / max}" x2="${L + (W - L - 60) * 0.1 / max}" y1="0" y2="${H}" stroke="#b26a00" stroke-dasharray="3 3"/></svg>`;
}
async function runDrift(file) {
  const fd = new FormData(); fd.append("file", file);
  const box = $("#drift-chart"); box.classList.add("empty"); box.innerHTML = "Computing PSI…";
  try {
    const r = await api("/v1/monitoring/drift", { method: "POST", body: fd });
    const p = r.performance ? ` · fraud caught ${pct(r.performance.recall)} · legit flagged ${pct(r.performance.fpr)}` : "";
    box.classList.remove("empty");
    box.innerHTML = `<p><span class="tag" style="background:${LEVEL[r.status]}">${r.status}</span>
      <span class="note"> ${r.rows.toLocaleString("en-US")} applications${p}</span></p>${barsH(r.features.slice(0, 15))}`;
  } catch (err) { box.innerHTML = `<div class="error">${err.message}</div>`; }
}
$("#drift-csv").addEventListener("change", (e) => e.target.files[0] && runDrift(e.target.files[0]));
$("#drift-sample").addEventListener("click", async () => runDrift(await sample()));

// ---------- model ----------
function renderModel() {
  const champ = CARD.champion_model, comp = CARD.comparison;
  $("#model-chip").textContent = `${CARD.name} · ${mname(champ)} · ${CARD.data.data_version}`;
  $("#months-chart").innerHTML = lineChart(comp[champ].test_by_month);
  $("#models-table").innerHTML = `<p class="note">Champion chosen by % of fraud caught on the validation month with 5 % of legitimate customers flagged (the paper's metric). Test months were never seen by the model.</p>
    <table><tr><th>Model</th><th>Recall validation</th><th>Recall test</th><th>FPR test</th><th>AUC test</th><th>Precision</th><th>Alerts /1000</th><th>Fairness ratio</th><th>Training</th></tr>${
    Object.entries(comp).map(([n, m]) => `<tr class="${n === champ ? "champion" : ""}"><td>${mname(n)}${n === champ ? ' <span class="badge">Champion</span>' : ""}</td><td>${pct(m.validation.recall)}</td><td>${pct(m.test.recall)}</td>
      <td>${pct(m.test.fpr)}</td><td>${fmt(m.test.auc, 3)}</td><td>${pct(m.test.precision)}</td><td>${m.test.alerts_per_1000}</td><td>${fmt(m.test.fairness_fpr_ratio, 2)}</td><td>${m.training_seconds} s</td></tr>`).join("")}</table>`;
  const W = 460, H = 230, mods = Object.entries(comp), bw = 34, gap = (W - 60) / mods.length;
  const top = 1.15 * Math.max(...mods.map(([, m]) => Math.max(m.test.fpr_under_50, m.test.fpr_50_plus)));
  const y = (v) => 190 - v / top * 150;
  $("#fairness-chart").innerHTML = `<p class="note">% of legitimate customers flagged, by age group. A ratio of 1.0 means equal treatment; the paper uses this metric (predictive equality).</p>
    <svg viewBox="0 0 ${W} ${H}" width="100%">${mods.map(([n, m], i) => {
      const x0 = 50 + i * gap, a = m.test.fpr_under_50, b = m.test.fpr_50_plus;
      return `<rect x="${x0}" y="${y(a)}" width="${bw}" height="${190 - y(a)}" fill="#1e4f91"/><text x="${x0 + bw / 2}" y="${y(a) - 4}" font-size="10" text-anchor="middle">${pct(a)}</text>
      <rect x="${x0 + bw + 4}" y="${y(b)}" width="${bw}" height="${190 - y(b)}" fill="#c58b2c"/><text x="${x0 + 1.5 * bw + 4}" y="${y(b) - 4}" font-size="10" text-anchor="middle">${pct(b)}</text>
      <text x="${x0 + bw}" y="206" font-size="10.5" text-anchor="middle">${mname(n)}</text><text x="${x0 + bw}" y="220" font-size="10" text-anchor="middle" fill="#64748b">ratio ${fmt(m.test.fairness_fpr_ratio, 2)}</text>`;
    }).join("")}<line x1="40" x2="${W}" y1="190" y2="190" stroke="#64748b"/>
    <rect x="50" y="4" width="10" height="10" fill="#1e4f91"/><text x="64" y="13" font-size="10.5">under 50</text>
    <rect x="140" y="4" width="10" height="10" fill="#c58b2c"/><text x="154" y="13" font-size="10.5">50 or older</text></svg>`;
  const dd = CARD.data, pol = CARD.policy;
  $("#lineage").innerHTML = `<dl class="lineage">
    <dt>Registered model</dt><dd>${CARD.name} · champion ${mname(champ)}</dd>
    <dt>Trained</dt><dd>${CARD.trained_at}</dd>
    <dt>Data</dt><dd>${dd.source} · version ${dd.data_version}</dd>
    <dt>Months</dt><dd>train ${dd.months.train.join(",")} · validation ${dd.months.validation} · test ${dd.months.test.join(",")}</dd>
    <dt>Rows / % fraud</dt><dd>${Object.entries(dd.rows).map(([k, v]) => `${k} ${v.toLocaleString("en-US")} (${dd["fraud_rate_%"][k]} %)`).join(" · ")}</dd>
    <dt>Policy</dt><dd>REVIEW if score ≥ ${fmt(pol.review_threshold, 4)} (5 % of legitimate) · BLOCK if ≥ ${fmt(pol.block_threshold, 4)} (1 %)</dd>
    <dt>Versions</dt><dd>scikit-learn ${CARD.versions["scikit-learn"]} · mlflow ${CARD.versions.mlflow}</dd></dl>`;
}

async function status() {
  try {
    const s = await api("/health");
    $("#service-status").innerHTML = `<b>● online</b><br>${s.scored} scored · p95 ${s.latency_p95_ms} ms<br>uptime ${s.uptime_min} min`;
  } catch { $("#service-status").textContent = "● offline"; }
}

async function connect(url) {
  API = url;
  $("#swagger-link").href = (API || "") + "/docs";
  try {
    [SCHEMA, CARD] = await Promise.all([api("/v1/schema"), api("/v1/model")]);
    $("#connection").hidden = API === "" ? true : $("#connection").hidden;
    $("#connection-msg").textContent = "Connected ✓";
    $("#snapshot-note").hidden = true;
    buildForm(); renderModel(); status();
    return true;
  } catch (err) {
    $("#connection").hidden = false;
    $("#connection-msg").textContent = API === null ? "" : "Could not connect: " + err.message;
    return false;
  }
}

(async function start() {
  const url = resolveApi();
  $("#api-url").value = url || "";
  $("#connect").addEventListener("click", () => {
    const v = $("#api-url").value.trim().replace(/\/+$/, "");
    localStorage.setItem("sentinel_api", v); connect(v);
  });
  const ok = await connect(url);
  if (!ok) {  // snapshot-then-live: show the bundled model card while there is no API
    CARD = await (await fetch("data/model_card.json")).json();
    renderModel(); $("#snapshot-note").hidden = false;
    $("#service-status").textContent = "● no API connected";
  }
  setInterval(() => API !== null && SCHEMA && status(), 15000);
})();
