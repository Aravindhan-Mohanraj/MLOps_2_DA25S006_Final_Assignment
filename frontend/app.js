const API_BASE = (window.API_BASE || "http://localhost:8000");

// ── PDF extraction via pdfjs-dist CDN ──────────────────────────────────────
const PDFJS_CDN = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
let pdfjsLib = null;

async function loadPdfJs() {
  if (pdfjsLib) return pdfjsLib;
  await new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = PDFJS_CDN;
    s.onload = res; s.onerror = rej;
    document.head.appendChild(s);
  });
  pdfjsLib = window["pdfjs-dist/build/pdf"];
  pdfjsLib.GlobalWorkerOptions.workerSrc =
    "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
  return pdfjsLib;
}

async function extractPdfText(file) {
  const lib = await loadPdfJs();
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await lib.getDocument({ data: arrayBuffer }).promise;
  let text = "";
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    text += content.items.map(item => item.str).join(" ") + "\n";
  }
  return text.trim();
}

// ── File drag-and-drop ──────────────────────────────────────────────────────
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("resume-file");
const fileName  = document.getElementById("file-name");

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", async e => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) await handleFile(file);
});

fileInput.addEventListener("change", async () => {
  if (fileInput.files[0]) await handleFile(fileInput.files[0]);
});

async function handleFile(file) {
  fileName.textContent = `📄 ${file.name}`;
  try {
    const text = await extractPdfText(file);
    document.getElementById("resume-text").value = text;
  } catch {
    fileName.textContent = `⚠️ Could not parse PDF — paste text manually`;
  }
}

// ── Main analyze ────────────────────────────────────────────────────────────
async function analyze() {
  const resumeText = document.getElementById("resume-text").value.trim();
  const jdText     = document.getElementById("jd-text").value.trim();

  document.getElementById("result-section").style.display  = "none";
  document.getElementById("error-section").style.display   = "none";

  if (!resumeText) { showError("Please provide resume text."); return; }
  if (!jdText)     { showError("Please provide a job description."); return; }

  document.getElementById("loading-section").style.display = "block";
  document.getElementById("analyze-btn").disabled = true;

  try {
    const resp = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ resume_text: resumeText, job_description: jdText }),
    });

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }

    const data = await resp.json();
    renderResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    document.getElementById("loading-section").style.display = "none";
    document.getElementById("analyze-btn").disabled = false;
  }
}

function renderResult(data) {
  const section = document.getElementById("result-section");
  const banner  = document.getElementById("verdict-banner");
  const icon    = document.getElementById("verdict-icon");
  const text    = document.getElementById("verdict-text");
  const conf    = document.getElementById("verdict-confidence");
  const bars    = document.getElementById("prob-bars");
  const meta    = document.getElementById("meta-row");

  // Clear classes
  banner.className = "verdict-banner";
  text.className   = "verdict-text";

  const v = data.verdict;
  if (v === "Good Fit")      { banner.classList.add("good");      text.classList.add("good");      icon.textContent = "✅"; }
  else if (v === "Potential Fit") { banner.classList.add("potential"); text.classList.add("potential"); icon.textContent = "🔶"; }
  else                       { banner.classList.add("not");       text.classList.add("not");       icon.textContent = "❌"; }

  text.textContent = v;
  conf.textContent = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

  // Probability bars
  const colorMap = { "Good Fit": "good", "Potential Fit": "potential", "Not Fit": "not" };
  bars.innerHTML = Object.entries(data.probabilities).map(([label, prob]) => `
    <div class="prob-row">
      <div class="prob-label">${label}</div>
      <div class="prob-bar-wrap">
        <div class="prob-bar ${colorMap[label]}" style="width:${(prob*100).toFixed(1)}%"></div>
      </div>
      <div class="prob-pct">${(prob*100).toFixed(1)}%</div>
    </div>
  `).join("");

  // Meta chips
  meta.innerHTML = `
    <div class="meta-chip">Model v<span>${data.model_version}</span></div>
    <div class="meta-chip">Latency <span>${data.inference_latency_ms} ms</span></div>
  `;

  section.style.display = "block";
  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

function showError(msg) {
  document.getElementById("error-msg").textContent = msg;
  document.getElementById("error-section").style.display = "block";
}
