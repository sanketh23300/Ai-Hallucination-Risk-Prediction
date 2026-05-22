// ============================================================
// AI Hallucination Risk Predictor - Frontend Logic
// ============================================================

const API_BASE = "http://localhost:8000";
const HISTORY_KEY = "hallucination_history";

// ---- DOM Elements ----
const promptInput = document.getElementById("prompt-input");
const analyzeBtn = document.getElementById("analyze-btn");
const charCount = document.getElementById("char-count");
const inputSection = document.getElementById("input-section");
const loadingSection = document.getElementById("loading-section");
const resultsSection = document.getElementById("results-section");
const errorSection = document.getElementById("error-section");
const statusText = document.getElementById("status-text");
const headerBadge = document.querySelector(".header-badge");

// ---- Character Counter ----
promptInput.addEventListener("input", () => {
    charCount.textContent = `${promptInput.value.length} characters`;
});

// ---- Main Analysis Function ----
async function analyzePrompt() {
    const prompt = promptInput.value.trim();
    if (!prompt) {
        promptInput.focus();
        return;
    }

    showLoading();
    animateLoadingSteps();

    try {
        const res = await fetch(`${API_BASE}/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt }),
        });

        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || `Server error: ${res.status}`);
        }

        const data = await res.json();
        showResults(data);
        saveToHistory(data);
    } catch (err) {
        showError(err.message);
    }
}

// ---- Loading Animation ----
function showLoading() {
    inputSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    errorSection.classList.add("hidden");
    loadingSection.classList.remove("hidden");
    analyzeBtn.disabled = true;
    setStatus("Analyzing...", "var(--yellow)");
}

let stepInterval;
function animateLoadingSteps() {
    const steps = [1, 2, 3, 4, 5];
    let current = 0;
    clearInterval(stepInterval);
    steps.forEach((s) => {
        const el = document.getElementById(`step-${s}`);
        el.className = "loading-step";
    });
    document.getElementById("step-1").classList.add("active");

    stepInterval = setInterval(() => {
        if (current > 0) {
            document.getElementById(`step-${current}`).className = "loading-step done";
        }
        current++;
        if (current <= 5) {
            document.getElementById(`step-${current}`).classList.add("active");
            const msgs = [
                "Generating AI response...",
                "Running ML hallucination models...",
                "Checking self-consistency...",
                "LLM judge evaluating...",
                "Computing final score...",
            ];
            document.getElementById("loading-status").textContent = msgs[current - 1];
        } else {
            clearInterval(stepInterval);
        }
    }, 3000);
}

// ---- Display Results ----
function showResults(data) {
    clearInterval(stepInterval);
    loadingSection.classList.add("hidden");
    errorSection.classList.add("hidden");
    resultsSection.classList.remove("hidden");
    analyzeBtn.disabled = false;
    setStatus("Ready", "var(--green)");

    // Animate gauge
    animateGauge(data.hallucination_score, data.risk_level);

    // Display response
    document.getElementById("response-content").textContent = data.response;

    // Score description
    document.getElementById("score-description").textContent =
        `Analyzed using 5 detection methods (2 ML models + 3 algorithmic). Risk level: ${data.risk_level}`;

    // Render breakdown cards
    renderBreakdown(data.breakdown);

    // Render flagged content
    renderFlagged(data.breakdown);
}

// ---- Gauge Animation ----
function animateGauge(score, riskLevel) {
    const gaugeEl = document.getElementById("gauge");
    const valueEl = document.getElementById("gauge-value");
    const badgeEl = document.getElementById("risk-badge");

    const color = getScoreColor(score);
    const deg = (score / 100) * 360;

    // Animate the conic gradient
    gaugeEl.style.background = `conic-gradient(${color} 0deg, ${color} ${deg}deg, rgba(255,255,255,0.05) ${deg}deg)`;

    // Animate counter
    let current = 0;
    const duration = 1500;
    const start = performance.now();
    function tick(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        current = Math.round(eased * score);
        valueEl.textContent = current;
        valueEl.style.color = color;
        if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);

    // Risk badge
    const levelClass = `risk-${riskLevel.toLowerCase()}`;
    badgeEl.textContent = `${riskLevel} RISK`;
    badgeEl.className = `risk-badge ${levelClass}`;
}

// ---- Render Breakdown Cards ----
function renderBreakdown(breakdown) {
    const grid = document.getElementById("breakdown-grid");
    grid.innerHTML = "";

    const entries = Object.entries(breakdown);
    entries.forEach(([key, data]) => {
        const isML = key === "hallucination_model" || key === "nli_contradiction";
        const color = getScoreColor(data.score);
        const weightPct = Math.round(data.weight * 100);

        const card = document.createElement("div");
        card.className = `breakdown-card${isML ? " ml-model" : ""}`;
        card.innerHTML = `
            ${isML ? '<div class="card-ml-badge">🧠 ML MODEL</div>' : ""}
            <div class="card-header">
                <span class="card-title">${data.name}</span>
                <span class="card-score" style="color:${color}">${data.score.toFixed(1)}</span>
            </div>
            <div class="card-weight">Weight: ${weightPct}% · Contribution: ${data.weighted_contribution.toFixed(1)} pts</div>
            <div class="progress-bar">
                <div class="progress-fill" style="width:0%;background:${color}"></div>
            </div>
            <div class="card-detail">${getCardDetail(key, data.details)}</div>
        `;
        grid.appendChild(card);

        // Animate progress bar
        requestAnimationFrame(() => {
            const fill = card.querySelector(".progress-fill");
            fill.style.width = `${data.score}%`;
        });
    });
}

function getCardDetail(key, details) {
    if (!details) return "";
    switch (key) {
        case "hallucination_model":
            return `<strong>${details.sentences_analyzed || 0}</strong> sentences analyzed · Avg consistency: <strong>${details.avg_consistency || "N/A"}</strong> · <strong>${(details.flagged_sentences || []).length}</strong> flagged`;
        case "nli_contradiction":
            return `<strong>${details.pairs_checked || 0}</strong> pairs checked · <strong>${details.contradictions_found || 0}</strong> contradictions found`;
        case "self_consistency":
            return `<strong>${details.num_responses || 0}</strong> responses compared · Avg similarity: <strong>${details.avg_similarity || "N/A"}</strong>`;
        case "llm_judge":
            return details.reasoning || "No reasoning provided";
        case "linguistic":
            return `Hedge words: <strong>${details.hedge_words || 0}</strong> · Overconfidence: <strong>${details.overconfidence_markers || 0}</strong> · Vague refs: <strong>${details.vague_references || 0}</strong> · Fabrication: <strong>${details.fabrication_patterns || 0}</strong>`;
        default:
            return "";
    }
}

// ---- Render Flagged Content ----
function renderFlagged(breakdown) {
    const section = document.getElementById("flagged-section");
    const list = document.getElementById("flagged-list");
    list.innerHTML = "";

    let items = [];

    // Flagged sentences from hallucination model
    const hallFlags = breakdown.hallucination_model?.details?.flagged_sentences || [];
    hallFlags.forEach((f) => {
        items.push({ type: "Low Consistency (ML Model)", text: f.sentence, detail: `Score: ${f.consistency_score}` });
    });

    // Contradictions from NLI model
    const nliFlags = breakdown.nli_contradiction?.details?.contradictions || [];
    nliFlags.forEach((c) => {
        items.push({ type: "Contradiction Detected (ML Model)", text: `"${c.sentence_1}" vs "${c.sentence_2}"`, detail: `Confidence: ${c.confidence}` });
    });

    // Flagged claims from LLM judge
    const judgeFlags = breakdown.llm_judge?.details?.flagged_claims || [];
    judgeFlags.forEach((claim) => {
        items.push({ type: "LLM Judge Flag", text: claim });
    });

    // Linguistic patterns
    const lingPatterns = breakdown.linguistic?.details?.detected_patterns || [];
    lingPatterns.slice(0, 5).forEach((p) => {
        items.push({ type: `Linguistic: ${p.type}`, text: p.pattern });
    });

    if (items.length === 0) {
        section.classList.add("hidden");
        return;
    }

    section.classList.remove("hidden");
    items.slice(0, 15).forEach((item) => {
        const div = document.createElement("div");
        div.className = "flagged-item";
        div.innerHTML = `
            <div class="flag-type">${item.type}</div>
            <div>${item.text}</div>
            ${item.detail ? `<div style="color:var(--text-muted);font-size:0.75rem;margin-top:4px">${item.detail}</div>` : ""}
        `;
        list.appendChild(div);
    });
}

// ---- Error Display ----
function showError(message) {
    clearInterval(stepInterval);
    loadingSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    errorSection.classList.remove("hidden");
    document.getElementById("error-message").textContent = message;
    analyzeBtn.disabled = false;
    setStatus("Error", "var(--red)");
}

// ---- Reset UI ----
function resetUI() {
    loadingSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    errorSection.classList.add("hidden");
    inputSection.classList.remove("hidden");
    analyzeBtn.disabled = false;
    promptInput.value = "";
    charCount.textContent = "0 characters";
    setStatus("Ready", "var(--green)");
    promptInput.focus();
}

// ---- Status Badge ----
function setStatus(text, color) {
    statusText.textContent = text;
    document.querySelector(".badge-dot").style.background = color;
    headerBadge.style.borderColor = color.replace("var(", "").replace(")", "") ? undefined : color;
}

// ---- History Management ----
function saveToHistory(data) {
    const history = getHistory();
    history.unshift({
        prompt: data.prompt,
        score: data.hallucination_score,
        risk: data.risk_level,
        timestamp: new Date().toISOString(),
        data: data,
    });
    // Keep last 20
    if (history.length > 20) history.pop();
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    renderHistory();
}

function getHistory() {
    try {
        return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
        return [];
    }
}

function renderHistory() {
    const list = document.getElementById("history-list");
    const empty = document.getElementById("history-empty");
    const history = getHistory();

    if (history.length === 0) {
        list.innerHTML = "";
        list.appendChild(empty);
        empty.style.display = "block";
        return;
    }

    list.innerHTML = "";
    history.forEach((item, idx) => {
        const color = getScoreColor(item.score);
        const time = new Date(item.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        const div = document.createElement("div");
        div.className = "history-item";
        div.onclick = () => loadFromHistory(idx);
        div.innerHTML = `
            <div class="history-prompt">${escapeHtml(item.prompt)}</div>
            <div class="history-meta">
                <span class="history-score" style="color:${color}">${item.score}/100</span>
                <span class="history-time">${time}</span>
            </div>
        `;
        list.appendChild(div);
    });
}

function loadFromHistory(idx) {
    const history = getHistory();
    if (history[idx]?.data) {
        inputSection.classList.add("hidden");
        loadingSection.classList.add("hidden");
        errorSection.classList.add("hidden");
        resultsSection.classList.remove("hidden");
        showResults(history[idx].data);
    }
}

function clearHistory() {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
}

// ---- Helpers ----
function getScoreColor(score) {
    if (score < 20) return "var(--green)";
    if (score < 40) return "var(--yellow)";
    if (score < 60) return "var(--orange)";
    return "var(--red)";
}

function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

// ---- Keyboard Shortcut ----
promptInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        analyzePrompt();
    }
});

// ---- Init ----
renderHistory();
promptInput.focus();
