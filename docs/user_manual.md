# User Manual — Resume Fit Analyzer

## What Does This Tool Do?

Resume Fit Analyzer tells you how well a resume matches a job description. Paste or upload your resume and the job posting — the AI gives you one of three verdicts:

- **Good Fit** — Strong alignment. You meet the core requirements.
- **Potential Fit** — Partial match. Some gaps but not a complete mismatch.
- **Not Fit** — Weak alignment. The resume and job are substantially different.

---

## Getting Started

Open your browser and go to: **http://localhost:3000**

You will see two panels: one for your resume and one for the job description.

---

## Step-by-Step: Analyzing a Resume

### Step 1 — Add your resume

You have two options:

**Option A — Upload a PDF**
1. Click the dashed upload box on the left panel (or drag your PDF file onto it).
2. The tool will automatically extract the text from your PDF.
3. The extracted text appears in the text area below the upload box.

**Option B — Paste text directly**
1. Copy your resume content.
2. Paste it into the text area on the left panel.

### Step 2 — Add the job description

1. Copy the full job description from the job posting.
2. Paste it into the text area on the right panel.

### Step 3 — Click "Analyze Fit"

The button at the bottom submits both texts to the AI model. Analysis takes 1–3 seconds.

### Step 4 — Read your result

The result section appears below the button:

- The **verdict banner** shows the classification with a color indicator (green = Good Fit, orange = Potential Fit, red = Not Fit).
- The **confidence score** shows how certain the model is (e.g., "Confidence: 91%").
- The **probability bars** show the likelihood for all three categories.
- The **metadata chips** show the model version and how long the analysis took.

---

## Common Questions

**My PDF didn't upload correctly — what do I do?**
If the text area shows garbled characters or nothing, paste your resume text manually instead.

**The analysis says "Not Fit" but I think I'm qualified. Why?**
The model compares the words and context in both documents. If your resume uses different terminology than the job description (e.g., "ML engineer" vs "AI scientist"), the score may be lower. Try rephrasing key skills to match the job's language.

**How long does the analysis take?**
Usually 1–3 seconds. If it takes longer, the backend may be starting up.

**Is my data stored anywhere?**
No. The text is sent to the local backend for analysis and not stored or logged.

---

## Pipeline Visualization Page

Click **Pipeline** in the top navigation bar to see the ML pipeline status:

- **DVC Pipeline Stages** — shows which pipeline stages have completed (Data Ingestion, Preprocessing, Training, etc.)
- **Production Model** — shows the currently deployed model's run ID, F1 score, and registry info.
- **Tool Stack** — lists all MLOps tools used and links to their UIs (MLflow, Grafana, Prometheus, Airflow).

Click any of the tool links to open their dashboards in a new tab.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| Page won't load | Make sure `docker compose up` is running |
| "Model not loaded" error | Wait 30–60 seconds for the backend to load the model, then refresh |
| API error 503 | Backend is starting — retry in a moment |
| PDF text not extracted | Use Option B (paste text manually) |
