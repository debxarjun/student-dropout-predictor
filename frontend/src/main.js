import "./styles.css";

const form = document.querySelector("#predict-form");
const button = document.querySelector("#predict-button");
const message = document.querySelector("#form-message");
const status = document.querySelector("#model-status");
const scoreList = document.querySelector("#score-list");
const historyList = document.querySelector("#history-list");
const clearHistoryButton = document.querySelector("#clear-history");
const downloadButton = document.querySelector("#download-report");
const labels = ["Dropout", "Enrolled", "Graduate"];
const history = [];
let latestResult = null;

const presets = {
  steady: {
    label: "Steady progress",
    values: {
      admission_grade: 154,
      sem1_grade: 15.2,
      sem1_enrolled: 6,
      sem1_approved: 6,
      age: 19,
      tuition_up_to_date: true,
    },
  },
  checkin: {
    label: "Needs a check-in",
    values: {
      admission_grade: 101,
      sem1_grade: 8.4,
      sem1_enrolled: 6,
      sem1_approved: 2,
      age: 22,
      tuition_up_to_date: false,
    },
  },
  mixed: {
    label: "Mixed signals",
    values: {
      admission_grade: 127,
      sem1_grade: 11.3,
      sem1_enrolled: 7,
      sem1_approved: 4,
      age: 20,
      tuition_up_to_date: true,
    },
  },
};

function setStatus(text, state) {
  status.className = "status status-" + state;
  status.querySelector("span:last-child").textContent = text;
}

function setMessage(text, kind = "error") {
  message.textContent = text;
  message.className = "form-message" + (kind === "success" ? " form-message-success" : "");
}

async function readResponse(response) {
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(data?.detail || data?.error || "Prediction could not be completed.");
  }
  if (!data || typeof data !== "object" || !data.scores) {
    throw new Error("The prediction service returned an unexpected result. Please try again.");
  }
  return data;
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health", { signal: AbortSignal.timeout(10000) });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data?.model_ready) {
      setStatus("Model needs attention", "error");
      return;
    }
    setStatus("Model ready", "ready");
    document.querySelector("#model-accuracy").textContent =
      Math.round(data.accuracy * 100) + "%";
  } catch {
    setStatus("API not reachable", "error");
  }
}

function getPayload() {
  const fields = new FormData(form);
  return {
    admission_grade: Number(fields.get("admission_grade")),
    sem1_enrolled: Number(fields.get("sem1_enrolled")),
    sem1_approved: Number(fields.get("sem1_approved")),
    sem1_grade: Number(fields.get("sem1_grade")),
    age: Number(fields.get("age")),
    tuition_up_to_date: fields.get("tuition_up_to_date") === "true",
  };
}

function getSupportPrompts(input) {
  const prompts = [];
  const approvalRatio = input.sem1_enrolled > 0
    ? input.sem1_approved / input.sem1_enrolled
    : 0;

  if (approvalRatio < 0.5) {
    prompts.push("Ask about course workload and offer tutoring or study support.");
  }
  if (input.sem1_grade < 10) {
    prompts.push("Explore academic advising and targeted help with challenging subjects.");
  }
  if (!input.tuition_up_to_date) {
    prompts.push("With the student's consent, connect them with financial-aid guidance.");
  }
  if (prompts.length === 0) {
    prompts.push("Ask what is helping, what feels difficult, and what support would be useful next.");
  }
  prompts.push("Let the student choose a next step; this score is not a decision.");
  return prompts.slice(0, 3);
}

function renderSupportPrompts(input) {
  const list = document.querySelector("#support-suggestions");
  list.replaceChildren();
  getSupportPrompts(input).forEach((prompt) => {
    const item = document.createElement("li");
    item.textContent = prompt;
    list.append(item);
  });
}

function showScores(data, input) {
  const scores = Object.fromEntries(
    labels.map((label) => [label, Number(data.scores[label] || 0)])
  );
  const outcome = labels.includes(data.outcome)
    ? data.outcome
    : labels.reduce((best, label) => scores[label] > scores[best] ? label : best, labels[0]);

  document.querySelector("#result-empty").hidden = true;
  document.querySelector("#result-content").hidden = false;
  document.querySelector("#result-outcome").textContent = outcome;
  document.querySelector("#result-notice").textContent = data.notice ||
    "Scores are a screening aid and do not determine a student's future.";

  const summaries = {
    Dropout: "Consider a supportive check-in",
    Enrolled: "The outcome remains uncertain",
    Graduate: "The model leans toward completion",
  };
  document.querySelector("#outcome-summary").textContent = summaries[outcome];

  const badge = document.querySelector("#outcome-badge");
  badge.className = "outcome-badge outcome-" + outcome.toLowerCase();

  scoreList.replaceChildren();
  labels.forEach((label) => {
    const score = scores[label];
    const row = document.createElement("div");
    row.className = "score-row";

    const top = document.createElement("div");
    top.className = "score-row-top";
    const name = document.createElement("span");
    name.textContent = label;
    const value = document.createElement("strong");
    value.textContent = Math.round(score * 100) + "%";
    top.append(name, value);

    const track = document.createElement("div");
    track.className = "score-track";
    track.setAttribute("role", "meter");
    track.setAttribute("aria-label", label + " score");
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(Math.round(score * 100)));
    const fill = document.createElement("div");
    fill.className = "score-fill score-fill-" + label.toLowerCase();
    fill.style.width = Math.max(0, Math.min(score * 100, 100)) + "%";
    track.append(fill);
    row.append(top, track);
    scoreList.append(row);
  });

  renderSupportPrompts(input);
}

function formatPercent(value) {
  return Math.round(Number(value || 0) * 100) + "%";
}

function renderHistory() {
  clearHistoryButton.disabled = history.length === 0;
  historyList.replaceChildren();

  if (!history.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.innerHTML = '<span aria-hidden="true">◷</span><p>Your recent checks will appear here for comparison.</p>';
    historyList.append(empty);
    return;
  }

  const entries = document.createElement("div");
  entries.className = "history-entries";
  history.forEach((entry, index) => {
    const item = document.createElement("article");
    item.className = "history-entry";
    const number = document.createElement("span");
    number.className = "history-number";
    number.textContent = String(history.length - index).padStart(2, "0");
    const copy = document.createElement("div");
    copy.className = "history-entry-copy";
    const title = document.createElement("strong");
    title.textContent = entry.label;
    const detail = document.createElement("span");
    detail.textContent = new Date(entry.timestamp).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    copy.append(title, detail);
    const outcome = document.createElement("span");
    outcome.className = "history-outcome history-outcome-" + entry.outcome.toLowerCase();
    outcome.textContent = entry.outcome;
    const score = document.createElement("strong");
    score.className = "history-confidence";
    score.textContent = formatPercent(entry.scores[entry.outcome]);
    item.append(number, copy, outcome, score);
    entries.append(item);
  });
  historyList.append(entries);

  if (history.length > 1) {
    const compare = document.createElement("div");
    compare.className = "comparison-wrap";
    const heading = document.createElement("h3");
    heading.textContent = "Compare the two latest checks";
    const table = document.createElement("table");
    table.className = "comparison-table";
    table.innerHTML = "<thead><tr><th>Check</th><th>Dropout</th><th>Enrolled</th><th>Graduate</th></tr></thead>";
    const body = document.createElement("tbody");
    history.slice(0, 2).forEach((entry) => {
      const row = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = entry.label;
      row.append(name);
      labels.forEach((label) => {
        const cell = document.createElement("td");
        cell.textContent = formatPercent(entry.scores[label]);
        if (label === entry.outcome) cell.className = "comparison-leading";
        row.append(cell);
      });
      body.append(row);
    });
    table.append(body);
    compare.append(heading, table);
    historyList.append(compare);
  }
}

function recordResult(data, input, label) {
  const scores = Object.fromEntries(labels.map((name) => [name, Number(data.scores[name] || 0)]));
  const outcome = labels.includes(data.outcome)
    ? data.outcome
    : labels.reduce((best, name) => scores[name] > scores[best] ? name : best, labels[0]);
  const entry = {
    label: label || "Custom profile",
    outcome,
    scores,
    timestamp: new Date().toISOString(),
  };
  history.unshift(entry);
  if (history.length > 4) history.pop();
  latestResult = { ...entry, input: { ...input }, notice: data.notice || "" };
  renderHistory();
}

async function runPrediction(input, label = "Custom profile") {
  message.textContent = "";
  if (input.sem1_approved > input.sem1_enrolled) {
    setMessage("Approved units cannot be greater than enrolled units.");
    form.elements.sem1_approved.focus();
    return;
  }

  button.disabled = true;
  button.querySelector("span:first-child").textContent = "Calculating…";
  setStatus("Running a check", "checking");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
      signal: AbortSignal.timeout(20000),
    });
    const data = await readResponse(response);
    showScores(data, input);
    recordResult(data, input, label);
    setMessage("Check complete. Use the result to guide a supportive conversation.", "success");
    setStatus("Model ready", "ready");
    document.querySelector("#result-title").focus?.();
  } catch (error) {
    setMessage(error.message || "The prediction service could not be reached.");
    setStatus("Check failed", "error");
  } finally {
    button.disabled = false;
    button.querySelector("span:first-child").textContent = "Explore outcome";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  runPrediction(getPayload());
});

document.querySelectorAll("[data-preset]").forEach((presetButton) => {
  presetButton.addEventListener("click", () => {
    const preset = presets[presetButton.dataset.preset];
    if (!preset) return;
    Object.entries(preset.values).forEach(([name, value]) => {
      form.elements[name].value = String(value);
    });
    runPrediction(preset.values, preset.label);
  });
});

clearHistoryButton.addEventListener("click", () => {
  history.length = 0;
  renderHistory();
  setMessage("Recent checks cleared from this tab.", "success");
});

downloadButton.addEventListener("click", () => {
  if (!latestResult) return;
  const report = {
    title: "Student outcome screening summary",
    generated_at: latestResult.timestamp,
    profile_label: latestResult.label,
    outcome_scores: latestResult.scores,
    highest_model_score: latestResult.outcome,
    inputs: latestResult.input,
    note: latestResult.notice || "Screening aid only. Review with context; do not use for automated decisions.",
  };
  const file = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(file);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "student-screening-summary.json";
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
});

renderHistory();
loadHealth();
