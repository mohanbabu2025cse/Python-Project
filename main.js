"use strict";

const API = "/api";

// ── DOM ──────────────────────────────────────────────────────────────────
const dz          = document.getElementById("dz");
const fileInput   = document.getElementById("file-input");
const browseBtn   = document.getElementById("browse-btn");
const previewZone = document.getElementById("preview-zone");
const loadingZone = document.getElementById("loading-zone");
const pvImg       = document.getElementById("pv-img");
const pvName      = document.getElementById("pv-name");
const pvSize      = document.getElementById("pv-size");
const analyzeBtn  = document.getElementById("analyze-btn");
const clearBtn    = document.getElementById("clear-btn");
const resultWrap  = document.getElementById("result-wrap");
const plantGrid   = document.getElementById("plant-grid");
const statScans   = document.getElementById("stat-scans");
const dbBadge     = document.getElementById("db-badge");

let currentFile = null;

// ── Helpers ───────────────────────────────────────────────────────────────
const fmt = b => b < 1024 ? b + " B" : b < 1048576 ? (b/1024).toFixed(1)+" KB" : (b/1048576).toFixed(1)+" MB";
const show = (...els) => els.forEach(e => e?.classList.remove("hidden"));
const hide = (...els) => els.forEach(e => e?.classList.add("hidden"));
const cap  = s => s ? s[0].toUpperCase() + s.slice(1) : "";

// ── MongoDB health check ──────────────────────────────────────────────────
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health/`);
    const d = await r.json();
    if (dbBadge) {
      dbBadge.textContent = d.mongodb === "connected" ? "MongoDB ●" : "MongoDB ✕";
      dbBadge.className   = "badge " + (d.mongodb === "connected" ? "badge-blue" : "badge-amber");
    }
    if (statScans) {
      const s = await fetch(`${API}/stats/`);
      const sd = await s.json();
      if (sd.success) statScans.textContent = sd.total_scans ?? 0;
    }
  } catch {}
}

// ── File handling ─────────────────────────────────────────────────────────
function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  currentFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    pvImg.src = e.target.result;
    pvName.textContent = file.name;
    pvSize.textContent = fmt(file.size);
    hide(resultWrap, loadingZone);
    resultWrap.innerHTML = "";
    resultWrap.className = "result-wrap hidden";
    dz.style.display = "none";
    show(previewZone);
  };
  reader.readAsDataURL(file);
}

fileInput.addEventListener("change", e => loadFile(e.target.files[0]));
browseBtn?.addEventListener("click", () => fileInput.click());

dz.addEventListener("click", e => {
  if (e.target === browseBtn) return;
  fileInput.click();
});
dz.addEventListener("dragover",  e => { e.preventDefault(); dz.classList.add("drag-over"); });
dz.addEventListener("dragleave", ()  => dz.classList.remove("drag-over"));
dz.addEventListener("drop", e => {
  e.preventDefault();
  dz.classList.remove("drag-over");
  loadFile(e.dataTransfer.files[0]);
});

clearBtn?.addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  hide(previewZone, loadingZone, resultWrap);
  resultWrap.innerHTML = "";
  resultWrap.className = "result-wrap hidden";
  dz.style.display = "";
});

// ── Analyze ───────────────────────────────────────────────────────────────
analyzeBtn?.addEventListener("click", analyze);

async function analyze() {
  if (!currentFile) return;
  hide(previewZone);
  show(loadingZone);
  hide(resultWrap);
  resultWrap.innerHTML = "";

  const fd = new FormData();
  fd.append("file", currentFile);

  try {
    const res  = await fetch(`${API}/predict/`, { method: "POST", body: fd });
    const data = await res.json();
    hide(loadingZone);
    show(previewZone);

    if (data.success) {
      renderResult(data.result, data.demo || false);
      checkHealth(); // refresh scan count
    } else {
      renderError(data.error || "Prediction failed.");
    }
  } catch (err) {
    hide(loadingZone);
    show(previewZone);
    renderError("Network error: " + err.message);
  }
}

// ── Render result ─────────────────────────────────────────────────────────
function renderResult(r, isDemo) {
  const conf     = r.confidence ?? 0;
  const sev      = r.severity   ?? "moderate";
  const imgSrc   = r.image_url  ?? pvImg.src;
  const barColor = conf >= 75 ? "#639922" : conf >= 45 ? "#BA7517" : "#E24B4A";

  const prevHtml = r.prevention?.length
    ? `<ul class="prev-list">${r.prevention.map(p => `<li>${p}</li>`).join("")}</ul>`
    : `<p class="res-text">Maintain regular plant care.</p>`;

  const altsHtml = r.alternatives?.length
    ? `<div class="alts-row">
         <h4>Other possibilities</h4>
         <div class="alt-chips">
           ${r.alternatives.map(a => `<span class="alt-chip">${a.name} <span>${a.confidence}%</span></span>`).join("")}
         </div>
       </div>` : "";

  const demoNotice = "";

  resultWrap.className = `result-wrap sev-${sev}`;
  resultWrap.innerHTML = `
    ${demoNotice}
    <div class="result-header">
      <div class="res-img"><img src="${imgSrc}" alt="Leaf" /></div>
      <div>
        <p class="res-plant">${r.plant ?? ""}</p>
        <p class="res-disease">${r.disease ?? r.class_name}</p>
        <span class="sev-pill sp-${sev}">${cap(sev)}</span>
        <div class="conf-bar-wrap">
          <p class="conf-bar-lbl">Confidence: ${conf}%</p>
          <div class="conf-bar"><div class="conf-fill" style="width:${conf}%;background:${barColor}"></div></div>
        </div>
      </div>
    </div>
    <div class="result-body">
      <div class="res-sec"><h4>Diagnosis</h4><p class="res-text">${r.description ?? ""}</p></div>
      <div class="res-sec"><h4>Treatment</h4><p class="res-text">${r.treatment ?? ""}</p></div>
      <div class="res-sec"><h4>Prevention</h4>${prevHtml}</div>
    </div>
    ${altsHtml}
    <div class="mongo-tag">✓ Saved to MongoDB</div>
    <p class="res-disclaimer">AI-generated result. Consult a certified plant pathologist for critical decisions.</p>
  `;
  show(resultWrap);
  resultWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderError(msg) {
  resultWrap.className = "result-wrap sev-severe";
  resultWrap.innerHTML = `<div style="padding:1.5rem"><p style="color:#A32D2D;font-weight:500;margin-bottom:6px">Analysis failed</p><p style="font-size:.875rem">${msg}</p></div>`;
  show(resultWrap);
}

// ── Plant grid ────────────────────────────────────────────────────────────
const PLANTS = [
  ["Apple",      ["Apple scab","Black rot","Cedar apple rust","Healthy"]],
  ["Blueberry",  ["Healthy"]],
  ["Cherry",     ["Powdery mildew","Healthy"]],
  ["Corn",       ["Cercospora leaf spot","Common rust","Northern leaf blight","Healthy"]],
  ["Grape",      ["Black rot","Esca (black measles)","Leaf blight","Healthy"]],
  ["Orange",     ["Citrus greening (HLB)"]],
  ["Peach",      ["Bacterial spot","Healthy"]],
  ["Pepper",     ["Bacterial spot","Healthy"]],
  ["Potato",     ["Early blight","Late blight","Healthy"]],
  ["Raspberry",  ["Healthy"]],
  ["Soybean",    ["Healthy"]],
  ["Squash",     ["Powdery mildew"]],
  ["Strawberry", ["Leaf scorch","Healthy"]],
  ["Tomato",     ["Bacterial spot","Early blight","Late blight","Leaf mold","Septoria leaf spot","Spider mites","Target spot","Yellow leaf curl virus","Mosaic virus","Healthy"]],
];

function buildGrid() {
  if (!plantGrid) return;
  plantGrid.innerHTML = PLANTS.map(([p, ds]) => `
    <div class="plant-card">
      <p class="plant-name">${p}</p>
      <div>${ds.map(d => `<span class="d-pill${d==="Healthy"?" healthy":""}">${d}</span>`).join("")}</div>
    </div>
  `).join("");
}

buildGrid();
checkHealth();
