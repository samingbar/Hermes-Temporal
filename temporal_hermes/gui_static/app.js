const state = {
  provider: "openai",
  workflowType: "verify-step",
  recentRuns: [],
  lastResult: null,
};

const $ = (id) => document.getElementById(id);

function setChip(element, text, tone) {
  element.textContent = text;
  element.className = `chip ${tone}`;
}

function setVerdict(text, tone) {
  const chip = $("verdictChip");
  chip.textContent = text;
  chip.className = `verdict ${tone}`;
}

function selectedButton(selector, attr, value) {
  document.querySelectorAll(selector).forEach((button) => {
    button.classList.toggle("selected", button.dataset[attr] === value);
  });
}

function providerDefaults(provider) {
  if (provider === "deepseek") {
    return { reasoning: "deepseek-chat", auxiliary: "deepseek-chat" };
  }
  return { reasoning: "gpt-5.4-mini", auxiliary: "gpt-5.4-mini" };
}

function collectPayload() {
  return {
    temporalAddress: $("temporalAddress").value.trim(),
    namespace: $("namespace").value.trim(),
    taskQueue: $("taskQueue").value.trim(),
    modelProvider: state.provider,
    workflowType: state.workflowType,
    prompt: $("promptInput").value,
    reasoningModel: $("reasoningModel").value.trim(),
    auxiliaryModel: $("auxiliaryModel").value.trim(),
    reasoningEffort: $("reasoningEffort").value,
    openaiBaseUrl: $("openaiBaseUrl").value.trim(),
    dryRun: $("dryRun").checked,
    workflowTimeoutSeconds: Number($("workflowTimeout").value || 1800),
    activityTimeoutSeconds: Number($("activityTimeout").value || 1500),
    maxAttempts: Number($("maxAttempts").value || 2),
    maxAgentTurns: Number($("maxAgentTurns").value || 12),
    retryLiveSideEffects: $("retryLiveSideEffects").checked,
  };
}

function toneForResult(result) {
  const serialized = JSON.stringify(result).toLowerCase();
  if (serialized.includes("incorrect") || serialized.includes("invalid")) return "bad";
  if (serialized.includes("verification_failure") || serialized.includes("failure")) return "warn";
  if (serialized.includes("correct") || serialized.includes("dry-run")) return "ok";
  return "neutral";
}

function updateResult(result) {
  state.lastResult = result;
  const tone = toneForResult(result);
  const verdict = result.verdict || result.mode || "complete";
  setVerdict(verdict.replaceAll("_", " "), tone);

  const feedback = result.feedback || result.answer || "Workflow completed.";
  $("feedbackOutput").textContent = feedback;
  $("feedbackOutput").className = `feedback ${tone === "bad" ? "bad" : tone === "ok" ? "ok" : ""}`;
  $("leanOutput").textContent = result.lean_artifact || "/- no Lean artifact returned -/";
  $("jsonOutput").textContent = JSON.stringify(result, null, 2);

  state.recentRuns.unshift({
    workflowType: state.workflowType,
    verdict,
    dryRun: $("dryRun").checked,
    time: new Date().toLocaleTimeString(),
  });
  state.recentRuns = state.recentRuns.slice(0, 6);
  renderRuns();
}

function renderRuns() {
  const list = $("recentRuns");
  list.innerHTML = "";
  state.recentRuns.forEach((run) => {
    const item = document.createElement("li");
    item.innerHTML = `
      <div>
        <strong>${run.workflowType.replace("-", " ")}</strong>
        <span>${run.time}${run.dryRun ? " · dry-run" : ""}</span>
      </div>
      <span class="chip ${run.verdict === "incorrect" ? "bad" : "ok"}">${run.verdict}</span>
    `;
    list.appendChild(item);
  });
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status");
    const status = await response.json();
    $("temporalAddress").value = status.temporalAddress || $("temporalAddress").value;
    $("namespace").value = status.namespace || $("namespace").value;
    $("taskQueue").value = status.taskQueue || $("taskQueue").value;
    setChip($("temporalStatus"), status.temporalConnected ? "Connected" : "Offline", status.temporalConnected ? "ok" : "bad");
    const workerTone = status.embeddedWorker === "ready" ? "ok" : status.embeddedWorker === "error" ? "bad" : "warn";
    setChip($("workerStatus"), status.embeddedWorker, workerTone);
    setChip($("leanStatus"), status.leanReady ? "Ready" : "Missing", status.leanReady ? "ok" : "warn");
    setChip($("openaiStatus"), status.openaiKeyReady ? "Set" : "Missing", status.openaiKeyReady ? "ok" : "warn");
  } catch (error) {
    setChip($("temporalStatus"), "Unknown", "bad");
    setChip($("workerStatus"), "Unknown", "bad");
  }
}

async function runWorkflow() {
  const button = $("runWorkflow");
  $("runState").textContent = "Running";
  button.disabled = true;
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectPayload()),
    });
    const payload = await response.json();
    if (!payload.ok) throw new Error(payload.error || "Workflow failed");
    updateResult(payload.result);
    $("runState").textContent = "Complete";
  } catch (error) {
    const result = { verdict: "error", feedback: error.message, mode: "gui" };
    updateResult(result);
    $("runState").textContent = "Error";
  } finally {
    button.disabled = false;
  }
}

function loadExample() {
  if (state.workflowType === "batch-verify") {
    $("promptInput").value = "Prove that 2 + 2 = 4.\nProve that 2 + 2 = 5.";
  } else if (state.workflowType === "solve-problem") {
    $("promptInput").value = "Prove that the sum of the first n odd integers is n^2.";
  } else {
    $("promptInput").value = "Prove that 2 + 2 = 4.";
  }
}

document.querySelectorAll("[data-provider]").forEach((button) => {
  button.addEventListener("click", () => {
    state.provider = button.dataset.provider;
    selectedButton("[data-provider]", "provider", state.provider);
    const defaults = providerDefaults(state.provider);
    $("reasoningModel").value = defaults.reasoning;
    $("auxiliaryModel").value = defaults.auxiliary;
  });
});

document.querySelectorAll("[data-workflow]").forEach((button) => {
  button.addEventListener("click", () => {
    state.workflowType = button.dataset.workflow;
    selectedButton("[data-workflow]", "workflow", state.workflowType);
    loadExample();
  });
});

$("runWorkflow").addEventListener("click", runWorkflow);
$("loadExample").addEventListener("click", loadExample);
$("refreshStatus").addEventListener("click", refreshStatus);
$("clearRuns").addEventListener("click", () => {
  state.recentRuns = [];
  renderRuns();
});
$("copyResult").addEventListener("click", async () => {
  if (state.lastResult) {
    await navigator.clipboard.writeText(JSON.stringify(state.lastResult, null, 2));
  }
});

refreshStatus();
setInterval(refreshStatus, 8000);
