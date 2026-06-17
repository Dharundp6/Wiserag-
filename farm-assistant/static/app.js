/**
 * Farm Assistant — front-end logic
 *
 * Handles image selection, drop-zone, preview, and the /analyze API call.
 * All state lives in local variables; no external libraries required.
 */

"use strict";

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone      = document.getElementById("drop-zone");
const fileInput     = document.getElementById("file-input");
const previewSection = document.getElementById("preview-section");
const previewImg    = document.getElementById("preview-img");
const analyzeBtn    = document.getElementById("analyze-btn");
const btnLabel      = document.getElementById("btn-label");
const btnSpinner    = document.getElementById("btn-spinner");
const clearBtn      = document.getElementById("clear-btn");
const resultsSection = document.getElementById("results-section");
const resultsBody   = document.getElementById("results-body");

let selectedFile = null;

// ── File selection ────────────────────────────────────────────────────────────

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showError("Please select an image file (JPEG, PNG, WEBP, …).");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError("File is too large. Please upload an image under 20 MB.");
    return;
  }

  selectedFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewSection.classList.add("visible");
  resultsSection.classList.remove("visible");
  resultsBody.innerHTML = "";
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) handleFile(fileInput.files[0]);
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) handleFile(file);
});

clearBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewImg.src = "";
  previewSection.classList.remove("visible");
  resultsSection.classList.remove("visible");
  resultsBody.innerHTML = "";
});

// ── Analysis ──────────────────────────────────────────────────────────────────

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  setLoading(true);
  resultsSection.classList.remove("visible");
  resultsBody.innerHTML = "";

  try {
    const formData = new FormData();
    formData.append("image", selectedFile);

    const resp = await fetch("/analyze", { method: "POST", body: formData });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || "Server error");
    }

    const data = await resp.json();
    renderResults(data);
  } catch (err) {
    showError("Analysis failed: " + err.message);
  } finally {
    setLoading(false);
  }
});

// ── Rendering ─────────────────────────────────────────────────────────────────

function renderResults(data) {
  resultsBody.innerHTML = "";

  // Backend badge
  const isStub = data.backend && data.backend.includes("stub");
  const badgeEl = document.createElement("div");
  badgeEl.className = "backend-badge " + (isStub ? "badge-stub" : "badge-yolo");
  badgeEl.textContent = isStub
    ? "⚠ Stub detector — sample prediction only"
    : "✓ YOLO model — real inference";
  resultsBody.appendChild(badgeEl);

  if (!data.detections || data.detections.length === 0) {
    const empty = document.createElement("p");
    empty.style.color = "var(--neutral-600)";
    empty.textContent = "No detections returned.";
    resultsBody.appendChild(empty);
    resultsSection.classList.add("visible");
    return;
  }

  data.detections.forEach((det, idx) => {
    const item = document.createElement("div");
    item.className = "detection-item";

    const header = document.createElement("div");
    header.className = "detection-header";

    const name = document.createElement("div");
    name.className = "disease-name";
    // Replace underscores so "Tomato___Late_blight" reads naturally
    name.textContent = det.disease.replace(/_{2,}/g, " › ").replace(/_/g, " ");

    const pill = document.createElement("span");
    pill.className = "confidence-pill " + (det.source === "stub" ? "conf-stub" : "conf-real");
    pill.textContent = det.source === "stub"
      ? "Sample"
      : (det.confidence * 100).toFixed(1) + "% confidence";

    header.appendChild(name);
    header.appendChild(pill);
    item.appendChild(header);

    // Explanation for primary detection
    if (idx === 0 && data.explanation) {
      const box = document.createElement("div");
      box.className = "explanation-box";
      box.textContent = data.explanation;
      item.appendChild(box);
    }

    resultsBody.appendChild(item);
  });

  resultsSection.classList.add("visible");
}

function showError(msg) {
  resultsBody.innerHTML = `<div class="error-banner">⚠ ${escapeHtml(msg)}</div>`;
  resultsSection.classList.add("visible");
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setLoading(on) {
  analyzeBtn.disabled = on;
  btnLabel.textContent = on ? "Analyzing…" : "🔍 Analyze";
  btnSpinner.style.display = on ? "inline-block" : "none";
}
