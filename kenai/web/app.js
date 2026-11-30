(() => {
  "use strict";

  const form = document.getElementById("generate-form");
  const promptInput = document.getElementById("prompt-input");
  const promptCount = document.getElementById("prompt-count");
  const contextHelp = document.getElementById("context-help");
  const maxNewTokensInput = document.getElementById("max-new-tokens");
  const temperatureInput = document.getElementById("temperature-input");
  const topKInput = document.getElementById("top-k-input");
  const topKAllCheckbox = document.getElementById("top-k-all");
  const seedInput = document.getElementById("seed-input");
  const randomSeedButton = document.getElementById("random-seed-button");
  const generateButton = document.getElementById("generate-button");

  const modelCheckpoint = document.getElementById("model-checkpoint");
  const modelStep = document.getElementById("model-step");
  const modelContext = document.getElementById("model-context");
  const modelVocab = document.getElementById("model-vocab");
  const modelDevice = document.getElementById("model-device");

  const workingBanner = document.getElementById("working-banner");
  const errorBanner = document.getElementById("error-banner");
  const errorTitle = document.getElementById("error-title");
  const errorMessage = document.getElementById("error-message");
  const errorDetails = document.getElementById("error-details");

  const fallbackNote = document.getElementById("fallback-note");
  const resultMeta = document.getElementById("result-meta");
  const outputEmpty = document.getElementById("output-empty");
  const outputPrompt = document.getElementById("output-prompt");
  const outputCompletion = document.getElementById("output-completion");

  const copyButton = document.getElementById("copy-button");
  const continueButton = document.getElementById("continue-button");
  const downloadTxtButton = document.getElementById("download-txt-button");
  const downloadJsonButton = document.getElementById("download-json-button");
  const actionStatus = document.getElementById("action-status");

  let limits = {
    max_prompt_characters: 8192,
    min_max_new_tokens: 0,
    max_max_new_tokens: 2000,
    min_temperature: 0,
    max_temperature: 5,
    min_top_k: 1,
    max_top_k: 100000,
    min_seed: 0,
    max_seed: 2147483647,
  };

  let modelInfo = null;
  let lastResult = null;
  let isGenerating = false;

  function codePointLength(value) {
    return Array.from(value).length;
  }

  function updatePromptCount() {
    const count = codePointLength(promptInput.value);
    const maxChars = limits.max_prompt_characters;
    promptCount.textContent = `${count.toLocaleString()} / ${maxChars.toLocaleString()} characters`;
  }

  function showError(title, message, detailsText = "") {
    errorTitle.textContent = title;
    errorMessage.textContent = message;
    if (detailsText) {
      errorDetails.textContent = detailsText;
      errorDetails.hidden = false;
    } else {
      errorDetails.textContent = "";
      errorDetails.hidden = true;
    }
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.hidden = true;
    errorTitle.textContent = "";
    errorMessage.textContent = "";
    errorDetails.textContent = "";
    errorDetails.hidden = true;
  }

  function setWorking(working) {
    isGenerating = working;
    generateButton.disabled = working;
    workingBanner.hidden = !working;
  }

  function syncTopKState() {
    topKInput.disabled = topKAllCheckbox.checked;
  }

  function updateResultActions() {
    const hasResult = lastResult !== null;
    copyButton.disabled = !hasResult;
    continueButton.disabled = !hasResult;
    downloadTxtButton.disabled = !hasResult;
    downloadJsonButton.disabled = !hasResult;
  }

  function renderResult(data) {
    lastResult = data;
    outputEmpty.hidden = true;
    // Always write textContent so HTML-like model output renders literally.
    outputPrompt.textContent = data.effective_prompt;
    outputCompletion.textContent = data.completion;

    if (data.prompt === "" && data.effective_prompt !== "") {
      const visibleSeed =
        data.effective_prompt === "\n"
          ? "a newline (\\n)"
          : JSON.stringify(data.effective_prompt);
      fallbackNote.textContent = `Empty prompt was seeded with ${visibleSeed} from the model vocabulary.`;
      fallbackNote.hidden = false;
    } else {
      fallbackNote.textContent = "";
      fallbackNote.hidden = true;
    }

    const elapsed =
      typeof data.elapsed_seconds === "number"
        ? `${data.elapsed_seconds.toFixed(2)}s`
        : "—";
    resultMeta.textContent = `${data.generated_characters} new characters · seed ${data.settings.seed} · ${elapsed}`;
    updateResultActions();
  }

  function parseStrictInteger(raw) {
    const trimmed = String(raw).trim();
    if (!/^-?\d+$/.test(trimmed)) {
      return null;
    }
    const parsed = Number(trimmed);
    return Number.isSafeInteger(parsed) ? parsed : null;
  }

  function validateForm() {
    const prompt = promptInput.value;
    const promptLength = codePointLength(prompt);
    if (promptLength > limits.max_prompt_characters) {
      return {
        error: `Prompt exceeds ${limits.max_prompt_characters.toLocaleString()} characters (currently ${promptLength.toLocaleString()}).`,
      };
    }

    const maxNewTokens = parseStrictInteger(maxNewTokensInput.value);
    if (
      maxNewTokens === null ||
      maxNewTokens < limits.min_max_new_tokens ||
      maxNewTokens > limits.max_max_new_tokens
    ) {
      return {
        error: `New characters must be an integer between ${limits.min_max_new_tokens} and ${limits.max_max_new_tokens}.`,
      };
    }

    const temperature = Number(temperatureInput.value);
    if (
      !Number.isFinite(temperature) ||
      temperature <= limits.min_temperature ||
      temperature > limits.max_temperature
    ) {
      return {
        error: `Temperature must be a finite number greater than 0 and at most ${limits.max_temperature}.`,
      };
    }

    let topK = null;
    if (!topKAllCheckbox.checked) {
      topK = parseStrictInteger(topKInput.value);
      if (topK === null || topK < limits.min_top_k || topK > limits.max_top_k) {
        return {
          error: `Top-k must be an integer between ${limits.min_top_k} and ${limits.max_top_k.toLocaleString()}, or select "All characters".`,
        };
      }
    }

    const seed = parseStrictInteger(seedInput.value);
    if (seed === null || seed < limits.min_seed || seed > limits.max_seed) {
      return {
        error: `Seed must be an integer between ${limits.min_seed} and ${limits.max_seed.toLocaleString()}.`,
      };
    }

    return {
      payload: {
        prompt,
        max_new_tokens: maxNewTokens,
        temperature,
        top_k: topK,
        seed,
      },
    };
  }

  async function loadModelInfo() {
    try {
      const response = await fetch("/api/model", { headers: { Accept: "application/json" } });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.error?.message || `HTTP ${response.status}`);
      }
      modelInfo = data;
      if (data.limits) {
        limits = { ...limits, ...data.limits };
      }
      if (data.defaults) {
        maxNewTokensInput.value = String(data.defaults.max_new_tokens);
        temperatureInput.value = String(data.defaults.temperature);
        if (data.defaults.top_k === null) {
          topKAllCheckbox.checked = true;
        } else {
          topKAllCheckbox.checked = false;
          topKInput.value = String(data.defaults.top_k);
        }
        syncTopKState();
        seedInput.value = String(data.defaults.seed);
      }

      modelCheckpoint.textContent = data.checkpoint_label || "Unknown";
      modelStep.textContent =
        data.step === null || data.step === undefined
          ? "Unavailable"
          : Number(data.step).toLocaleString();
      modelContext.textContent = `${data.block_size} characters`;
      modelVocab.textContent = `${data.vocab_size} characters`;
      modelDevice.textContent = data.device || "Unknown";
      contextHelp.textContent = `Leave blank to seed with the vocabulary’s default character. Longer prompts stay in the output, while each prediction reads the most recent ${data.block_size} characters.`;
      updatePromptCount();
    } catch (err) {
      modelCheckpoint.textContent = "Unavailable";
      showError(
        "Could not load model details",
        err instanceof Error ? err.message : "Failed to reach the local server."
      );
    }
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  promptInput.addEventListener("input", updatePromptCount);
  topKAllCheckbox.addEventListener("change", syncTopKState);

  randomSeedButton.addEventListener("click", () => {
    const span = limits.max_seed - limits.min_seed + 1;
    const randomValue = limits.min_seed + Math.floor(Math.random() * span);
    seedInput.value = String(randomValue);
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (isGenerating) {
      return;
    }

    clearError();
    actionStatus.textContent = "";

    const validated = validateForm();
    if (validated.error) {
      showError("Invalid settings", validated.error);
      return;
    }

    setWorking(true);
    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(validated.payload),
      });

      let body = null;
      try {
        body = await response.json();
      } catch {
        body = null;
      }

      if (!response.ok) {
        const err = body && body.error ? body.error : null;
        if (err && err.code === "unsupported_characters") {
          const chars = Array.isArray(err.details?.characters)
            ? err.details.characters.map((ch) => JSON.stringify(ch)).join(", ")
            : "";
          showError(
            "Unsupported characters",
            err.message || "The prompt contains characters outside this model's vocabulary.",
            chars ? `Outside vocabulary: ${chars}` : ""
          );
          return;
        }
        if (response.status === 409) {
          showError(
            "Model is busy",
            (err && err.message) || "Another generation is currently running. Wait and try again."
          );
          return;
        }
        showError(
          "Generation failed",
          (err && err.message) || `Request failed with status ${response.status}.`
        );
        return;
      }

      renderResult(body);
    } catch (err) {
      showError(
        "Connection error",
        err instanceof Error
          ? `Could not reach the local server (${err.message}).`
          : "Could not reach the local server."
      );
    } finally {
      setWorking(false);
    }
  });

  copyButton.addEventListener("click", async () => {
    if (!lastResult) {
      return;
    }
    try {
      await navigator.clipboard.writeText(lastResult.text);
      actionStatus.textContent = "Copied full text to clipboard.";
    } catch {
      actionStatus.textContent = "Clipboard access was unavailable; select the output box to copy.";
    }
  });

  continueButton.addEventListener("click", () => {
    if (!lastResult) {
      return;
    }
    promptInput.value = lastResult.text;
    updatePromptCount();
    promptInput.focus();
    actionStatus.textContent = "Copied result into prompt. Click Generate to continue.";
  });

  downloadTxtButton.addEventListener("click", () => {
    if (!lastResult) {
      return;
    }
    triggerDownload("kenai-completion.txt", lastResult.text, "text/plain; charset=utf-8");
    actionStatus.textContent = "Downloaded kenai-completion.txt.";
  });

  downloadJsonButton.addEventListener("click", () => {
    if (!lastResult) {
      return;
    }
    triggerDownload(
      "kenai-completion.json",
      JSON.stringify(lastResult, null, 2) + "\n",
      "application/json; charset=utf-8"
    );
    actionStatus.textContent = "Downloaded kenai-completion.json.";
  });

  updatePromptCount();
  syncTopKState();
  updateResultActions();
  loadModelInfo();
})();
