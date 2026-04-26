"""
Prometheus metrics instrumentation for the Resume Fit API.

Exposes:
  - request_count_total       : labelled by endpoint + verdict
  - request_latency_seconds   : histogram of inference latency
  - prediction_label_total    : per-label prediction counts (for drift detection)
  - resume_char_length        : histogram of resume character lengths at inference
  - jd_char_length            : histogram of JD character lengths at inference
  - model_load_errors_total   : counter for model load failures
"""

from prometheus_client import Counter, Histogram, Gauge

REQUEST_COUNT = Counter(
    "resume_fit_request_count_total",
    "Total prediction requests",
    ["endpoint", "verdict"],
)

REQUEST_LATENCY = Histogram(
    "resume_fit_request_latency_seconds",
    "End-to-end inference latency in seconds",
    buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
)

PREDICTION_LABEL = Counter(
    "resume_fit_prediction_label_total",
    "Count of predictions per label",
    ["label"],
)

RESUME_CHAR_LENGTH = Histogram(
    "resume_fit_resume_char_length",
    "Character length of submitted resumes",
    buckets=[500, 1000, 2000, 5000, 10000, 20000, 50000],
)

JD_CHAR_LENGTH = Histogram(
    "resume_fit_jd_char_length",
    "Character length of submitted job descriptions",
    buckets=[200, 500, 1000, 2000, 5000],
)

MODEL_LOAD_ERRORS = Counter(
    "resume_fit_model_load_errors_total",
    "Number of times model failed to load",
)

MODEL_VERSION_GAUGE = Gauge(
    "resume_fit_model_version_info",
    "Currently loaded model version (label carries the version string)",
    ["version"],
)
