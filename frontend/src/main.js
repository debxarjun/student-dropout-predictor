import "./styles.css";

const form = document.querySelector("#predict-form");
const button = document.querySelector("#predict-button");
const message = document.querySelector("#form-message");
const status = document.querySelector("#model-status");
const scoreList = document.querySelector("#score-list");
const labels = ["Dropout", "Enrolled", "Graduate"];

function setStatus(text, state) {
  status.className = "status status-" + state;
  status.querySelector("span:last-child").textContent = text;
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok || !data.model_ready) {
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

function showScores(data) {
  document.querySelector("#result-empty").hidden = true;
  document.querySelector("#result-content").hidden = false;
  document.querySelector("#result-outcome").textContent = data.outcome;
  document.querySelector("#result-notice").textContent = data.notice;

  const summaries = {
    Dropout: "Consider a supportive check-in",
    Enrolled: "The outcome remains uncertain",
    Graduate: "The model leans toward completion",
  };
  document.querySelector("#outcome-summary").textContent =
    summaries[data.outcome] || "Review alongside context";

  const badge = document.querySelector("#outcome-badge");
  badge.className = "outcome-badge outcome-" + data.outcome.toLowerCase();

  scoreList.replaceChildren();
  labels.forEach((label) => {
    const score = Number(data.scores[label] || 0);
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
    const fill = document.createElement("div");
    fill.className = "score-fill score-fill-" + label.toLowerCase();
    fill.style.width = Math.max(0, Math.min(score * 100, 100)) + "%";
    track.append(fill);
    row.append(top, track);
    scoreList.append(row);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  message.textContent = "";
  const fields = new FormData(form);
  const enrolled = Number(fields.get("sem1_enrolled"));
  const approved = Number(fields.get("sem1_approved"));

  if (approved > enrolled) {
    message.textContent = "Approved units cannot be greater than enrolled units.";
    form.elements.sem1_approved.focus();
    return;
  }

  const payload = {
    admission_grade: Number(fields.get("admission_grade")),
    sem1_enrolled: enrolled,
    sem1_approved: approved,
    sem1_grade: Number(fields.get("sem1_grade")),
    age: Number(fields.get("age")),
    tuition_up_to_date: fields.get("tuition_up_to_date") === "true",
  };

  button.disabled = true;
  button.querySelector("span:first-child").textContent = "Calculating…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || data.error || "Prediction could not be completed.");
    }
    showScores(data);
  } catch (error) {
    message.textContent = error.message || "The prediction service could not be reached.";
  } finally {
    button.disabled = false;
    button.querySelector("span:first-child").textContent = "Explore outcome";
  }
});

loadHealth();
