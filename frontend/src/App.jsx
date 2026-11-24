import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AiInput } from "./components/AiInput";
import { ThinkingSequence } from "./components/ThinkingSequence";
import { ExplainabilityPanel } from "./components/ExplainabilityPanel";
import { DEFAULT_MODEL_KEY, MODEL_CATALOG } from "./lib/modelCatalog";
import { computeContributions, extractDetectedTerms, severityBand, wait } from "./lib/utils";

const KEYWORD_TEMPLATES = [
  {
    label: "Headache + BP",
    text: "I have had severe headache and dizziness for 3 days. My blood pressure reading was 150/95 and symptoms are worsening at night.",
  },
  {
    label: "Low Mood",
    text: "I feel persistent low mood, poor sleep, low energy, and reduced appetite for about 3 weeks. Daily work is affected.",
  },
  {
    label: "Diabetes Pattern",
    text: "For the last 2 weeks I have excessive thirst, frequent urination, fatigue, and higher glucose readings after meals.",
  },
  {
    label: "Medication Side Effect",
    text: "After starting a new medication, I developed nausea, dizziness, and headache with moderate severity for 4 days.",
  },
];

const MODEL_UI_THEMES = {
  tfidf_lr: {
    panel: "border-emerald-200 bg-emerald-50",
    badge: "border-emerald-200 bg-white text-emerald-700",
    cueChip: "border-emerald-200 bg-emerald-100",
    bar: "bg-emerald-500",
    stroke: "#059669",
    dot: "#059669",
    deckBorder: "border-emerald-200",
    deckTag: "border-emerald-200 bg-emerald-50 text-emerald-700",
  },
  bilstm: {
    panel: "border-teal-200 bg-teal-50",
    badge: "border-teal-200 bg-white text-teal-700",
    cueChip: "border-teal-200 bg-teal-100",
    bar: "bg-teal-500",
    stroke: "#0f766e",
    dot: "#0f766e",
    deckBorder: "border-teal-200",
    deckTag: "border-teal-200 bg-teal-50 text-teal-700",
  },
  bert: {
    panel: "border-indigo-200 bg-indigo-50",
    badge: "border-indigo-200 bg-white text-indigo-700",
    cueChip: "border-indigo-200 bg-indigo-100",
    bar: "bg-indigo-500",
    stroke: "#4338ca",
    dot: "#4338ca",
    deckBorder: "border-indigo-200",
    deckTag: "border-indigo-200 bg-indigo-50 text-indigo-700",
  },
  biobert: {
    panel: "border-emerald-200 bg-emerald-50",
    badge: "border-emerald-200 bg-white text-emerald-700",
    cueChip: "border-emerald-200 bg-emerald-100",
    bar: "bg-emerald-500",
    stroke: "#047857",
    dot: "#047857",
    deckBorder: "border-emerald-200",
    deckTag: "border-emerald-200 bg-emerald-50 text-emerald-700",
  },
  clinicalbert: {
    panel: "border-amber-200 bg-amber-50",
    badge: "border-amber-200 bg-white text-amber-700",
    cueChip: "border-amber-200 bg-amber-100",
    bar: "bg-amber-500",
    stroke: "#b45309",
    dot: "#b45309",
    deckBorder: "border-amber-200",
    deckTag: "border-amber-200 bg-amber-50 text-amber-700",
  },
};

export function App() {
  const [input, setInput] = useState("");
  const [status, setStatus] = useState("Model idle");
  const [statusTone, setStatusTone] = useState("neutral");
  const [errorToast, setErrorToast] = useState("");
  const [result, setResult] = useState(null);
  const [expanded, setExpanded] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [stage, setStage] = useState("text-breakdown");
  const [models, setModels] = useState(MODEL_CATALOG);
  const [selectedModelKey, setSelectedModelKey] = useState(DEFAULT_MODEL_KEY);
  const [motionMode, setMotionMode] = useState("cinematic");
  const [analysisOpen, setAnalysisOpen] = useState(false);
  const [analysisMinimized, setAnalysisMinimized] = useState(false);
  const [mlBenchmark, setMlBenchmark] = useState({
    loading: true,
    available: false,
    error: "",
    results: [],
    best_model: "",
    updated_at: 0,
  });

  async function loadMlBenchmark() {
    setMlBenchmark((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      let response = await fetch("/api/ml/benchmark");
      if (!response.ok) {
        response = await fetch("/assets/ml_benchmark_results.json");
      }

      if (!response.ok) {
        throw new Error("ML benchmark request failed.");
      }

      const payload = await response.json();
      setMlBenchmark({
        loading: false,
        available: Array.isArray(payload) ? payload.length > 0 : !!payload.available,
        error: Array.isArray(payload) ? "" : payload.available ? "" : payload.message || "ML benchmark not available.",
        results: Array.isArray(payload) ? payload : Array.isArray(payload.results) ? payload.results : [],
        best_model: Array.isArray(payload) ? payload.reduce((best, row) => (!best || Number(row.f1_macro) > Number(best.f1_macro) ? row : best), null)?.model || "" : payload.best_model || "",
        updated_at: Array.isArray(payload) ? 0 : payload.updated_at || 0,
      });
    } catch (error) {
      setMlBenchmark((prev) => ({
        ...prev,
        loading: false,
        available: false,
        error: error?.message || "Failed to load ML benchmark.",
        results: [],
      }));
    }
  }

  useEffect(() => {
    const savedMode = window.localStorage.getItem("mednlp.motionMode");
    if (savedMode === "calm" || savedMode === "cinematic") {
      setMotionMode(savedMode);
    }
  }, []);

  useEffect(() => {
    window.localStorage.setItem("mednlp.motionMode", motionMode);
  }, [motionMode]);

  useEffect(() => {
    loadMlBenchmark();
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function loadModels() {
      try {
        const response = await fetch("/api/models");
        if (!response.ok) {
          throw new Error("Model list request failed");
        }

        const data = await response.json();
        if (cancelled) {
          return;
        }

        const serverModels = (data.models || []).map((model) => ({
          ...MODEL_CATALOG.find((entry) => entry.key === model.key),
          ...model,
        }));

        setModels(serverModels.length > 0 ? serverModels : MODEL_CATALOG);

        const readyModel = serverModels.find((model) => model.available) || serverModels[0] || MODEL_CATALOG[0];
        if (readyModel?.key) {
          setSelectedModelKey(readyModel.key);
        }
      } catch (_error) {
        if (!cancelled) {
          setModels(MODEL_CATALOG);
          setSelectedModelKey(DEFAULT_MODEL_KEY);
        }
      }
    }

    loadModels();

    return () => {
      cancelled = true;
    };
  }, []);

  const tokens = useMemo(
    () => input.split(/\s+/).filter(Boolean).map((token) => token.replace(/[^a-zA-Z]/g, "").toLowerCase()),
    [input]
  );

  const selectedModel = useMemo(
    () => models.find((model) => model.key === selectedModelKey) || models[0],
    [models, selectedModelKey]
  );

  const availableModels = useMemo(
    () => models.filter((model) => model.available),
    [models]
  );

  const previewConfidence = useMemo(
    () => estimatePreviewConfidence(selectedModel, tokens),
    [selectedModel, tokens]
  );

  const contributions = useMemo(() => {
    if (!result) {
      return [];
    }
    return computeContributions(input, result.prediction, selectedModelKey, result.class_probabilities || []);
  }, [input, result, selectedModelKey]);

  useEffect(() => {
    if (!errorToast) {
      return;
    }

    const timeoutId = setTimeout(() => {
      setErrorToast("");
    }, 5000);

    return () => clearTimeout(timeoutId);
  }, [errorToast]);

  useEffect(() => {
    if (!availableModels.length) {
      return;
    }

    if (!selectedModel || !selectedModel.available) {
      setSelectedModelKey(availableModels[0].key);
    }
  }, [availableModels, selectedModel]);

  function showError(message) {
    setStatus(message);
    setStatusTone("error");
    setErrorToast(message);
  }

  function applyKeywordTemplate(templateText) {
    setInput(templateText);
    setStatusTone("neutral");
    setStatus("Template inserted. Edit details if needed and run prediction.");
  }

  async function runPrediction() {
    if (input.trim().length < 10 || thinking) {
      showError("Enter at least 10 characters before running prediction.");
      return;
    }

    if (!selectedModel?.available) {
      showError(selectedModel?.reason || "Selected model is not available in this environment.");
      return;
    }

    setThinking(true);
    setExpanded(false);
    setStatusTone("neutral");
    setStatus(`Analyzing with ${selectedModel.name}...`);
    setResult(null);

    try {
      const timeline = async () => {
        setStage("text-breakdown");
        await wait(550);
        setStage("neural-processing");
        await wait(500);
        setStage("confidence-formation");
        await wait(550);
      };

      const request = fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review_text: input, model_key: selectedModelKey }),
      });

      const [response] = await Promise.all([request, timeline()]);

      if (!response.ok) {
        let message = "Prediction request failed.";
        try {
          const errorPayload = await response.json();
          if (typeof errorPayload?.detail === "string") {
            message = errorPayload.detail;
          } else if (errorPayload?.detail?.message) {
            const hint = errorPayload.detail.hint ? ` ${errorPayload.detail.hint}` : "";
            message = `${errorPayload.detail.message}${hint}`;
          }
        } catch (_parseError) {
          message = `Prediction request failed (HTTP ${response.status}).`;
        }
        throw new Error(message);
      }

      const data = await response.json();
      setResult(data);
      setAnalysisOpen(true);
      setAnalysisMinimized(false);
      setStatusTone(data.analysis_note ? "neutral" : "success");
      setStatus(data.analysis_note || "Prediction ready. Tap the result panel for explainability.");
    } catch (error) {
      showError(error?.message || "Could not reach API. Start the backend and try again.");
    } finally {
      setThinking(false);
    }
  }

  function reset() {
    setInput("");
    setResult(null);
    setExpanded(false);
    setStatusTone("neutral");
    setErrorToast("");
    setStatus("Model idle");
    setAnalysisOpen(false);
    setAnalysisMinimized(false);
  }

  const severity = severityBand(result?.confidence || 0);

  return (
    <main className="relative min-h-screen ai-theme text-slate-800">
      <MedicalBackdrop mode={motionMode} />
      <div className="relative z-10 w-full px-4 py-6 sm:px-6 sm:py-8 lg:px-10 lg:py-10 xl:px-14">
        <motion.header
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="surface-panel p-6 sm:p-7"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-xs uppercase tracking-[0.18em] text-emerald-700">Clinical NLP Assistant</p>
              <h1 className="mt-2 font-display text-xl text-slate-900 sm:text-2xl">Patient Condition Classifier</h1>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white/80 p-1">
              <div className="mb-1 px-2 text-[10px] font-semibold uppercase tracking-[0.1em] text-slate-500">Background Mode</div>
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => setMotionMode("calm")}
                  className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${motionMode === "calm" ? "bg-slate-800 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
                >
                  Calm Clinical
                </button>
                <button
                  type="button"
                  onClick={() => setMotionMode("cinematic")}
                  className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${motionMode === "cinematic" ? "bg-amber-700 text-white" : "bg-amber-100 text-amber-800 hover:bg-amber-200"}`}
                >
                  Neural Pulse
                </button>
              </div>
            </div>
          </div>

          <p className="mt-3 max-w-3xl text-sm text-slate-600 sm:text-base">
            Enter patient symptoms or review text to get a trained-model prediction and confidence reasoning.
          </p>
        </motion.header>

        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.08 }}
          className="surface-panel mt-5 p-5 sm:p-6"
        >
          <div className="mb-3 flex items-center justify-between">
            <p className="text-sm font-semibold uppercase tracking-[0.12em] text-slate-700">Patient Input</p>
            <p className="text-xs text-slate-500">Ctrl+Enter to run</p>
          </div>

          <AiInput value={input} onChange={setInput} onSubmit={runPrediction} disabled={thinking} />

          <div className="mt-3 rounded-2xl border border-emerald-200 bg-emerald-50 px-3 py-2">
            <p className="text-xs font-semibold uppercase tracking-[0.12em] text-emerald-700">Input Keywords</p>
            <p className="mt-1 text-xs text-slate-700">
              Include at least some of these: symptom, duration, severity, diagnosis, medication, side effect, BP/glucose reading.
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {KEYWORD_TEMPLATES.map((template) => (
                <button
                  key={template.label}
                  type="button"
                  onClick={() => applyKeywordTemplate(template.text)}
                  className="rounded-full border border-emerald-300 bg-white px-3 py-1 text-xs font-semibold text-emerald-700 transition hover:bg-emerald-100"
                >
                  {template.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-3 rounded-2xl border border-violet-200 bg-violet-50/80 px-3 py-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <p className="text-xs font-semibold uppercase tracking-[0.12em] text-violet-700">NLP Model Selection</p>
              <span className="rounded-full border border-violet-300 bg-white px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.1em] text-violet-700">Model Control</span>
            </div>
            <select
              id="nlp-model-select"
              value={selectedModelKey}
              onChange={(event) => setSelectedModelKey(event.target.value)}
              className="w-full rounded-xl border border-violet-300 bg-white px-3 py-2 text-sm font-medium text-slate-800 outline-none transition focus:border-violet-500 focus:ring-2 focus:ring-violet-200"
            >
              {(availableModels.length ? availableModels : models).map((model) => (
                <option key={model.key} value={model.key}>
                  {model.name}
                </option>
              ))}
            </select>
          </div>

          <div className="mt-3 rounded-2xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
            Using {selectedModel?.name || "selected model"}. {selectedModel?.available ? "Ready for prediction." : selectedModel?.reason || "Unavailable."}
          </div>

          <div className="mt-4 flex flex-wrap gap-2.5">
            <button onClick={runPrediction} className="action-btn" disabled={thinking}>
              {thinking ? "Processing..." : "Run Prediction"}
            </button>
            <button onClick={reset} className="secondary-btn" disabled={thinking}>
              Clear
            </button>
          </div>
          <p className={`mt-3 text-sm ${statusTone === "error" ? "font-medium text-rose-600" : statusTone === "success" ? "text-emerald-700" : "text-slate-600"}`}>
            {status}
          </p>
        </motion.section>

        <div className="mt-5">
          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.12 }}
            className="space-y-4"
          >
            <AnimatePresence mode="wait">
              {thinking ? (
                <motion.div key="thinking" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <ThinkingSequence
                    stage={stage}
                    tokens={tokens}
                    confidence={result?.confidence || previewConfidence}
                    model={selectedModel}
                  />
                </motion.div>
              ) : (
                <motion.div key="result" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  {!result ? (
                    <div className="surface-panel flex h-[286px] items-center justify-center rounded-3xl text-center text-sm text-slate-500">
                      Run prediction to reveal AI inference.
                    </div>
                  ) : (
                    <div className="space-y-4">
                      <ResultReveal
                        result={result}
                        model={selectedModel}
                        severity={severity}
                        expanded={expanded}
                        onToggleExpanded={() => setExpanded((prev) => !prev)}
                        contributions={contributions}
                      />
                      <div className="surface-panel rounded-2xl border border-slate-200 bg-white/90 p-4">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <div>
                            <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-600">Analysis Popup</p>
                            <p className="mt-1 text-sm text-slate-600">Open split-view popup for Drug Intelligence and ML Benchmark insights.</p>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              setAnalysisOpen(true);
                              setAnalysisMinimized(false);
                            }}
                            className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-2 text-sm font-semibold text-amber-800 transition hover:bg-amber-100 glow-btn"
                          >
                            Open Analysis Desk
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </motion.section>
        </div>

      </div>

      <AnimatePresence>
        {errorToast && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 12 }}
            transition={{ duration: 0.2 }}
            className="fixed bottom-5 left-1/2 z-50 w-[96%] max-w-3xl -translate-x-1/2 rounded-2xl border-2 border-rose-500 bg-rose-50 px-6 py-5 text-base font-bold text-rose-800 shadow-[0_20px_40px_-16px_rgba(190,24,93,0.55)]"
          >
            <p className="text-lg font-extrabold uppercase tracking-[0.08em] text-rose-700">Input Error</p>
            <p className="mt-1 text-base font-semibold leading-6 text-rose-800">{errorToast}</p>
          </motion.div>
        )}
      </AnimatePresence>

      <AnalysisWorkbenchModal
        open={analysisOpen}
        minimized={analysisMinimized}
        result={result}
        selectedModel={selectedModel}
        benchmark={mlBenchmark}
        onRefresh={loadMlBenchmark}
        onClose={() => {
          setAnalysisOpen(false);
          setAnalysisMinimized(false);
        }}
        onMinimize={() => {
          setAnalysisOpen(false);
          setAnalysisMinimized(true);
        }}
        onRestore={() => {
          setAnalysisOpen(true);
          setAnalysisMinimized(false);
        }}
      />
    </main>
  );
}

function MedicalBackdrop({ mode }) {
  const cinematic = mode === "cinematic";
  const floatingNodes = [
    { id: "plus-a", type: "plus", left: "8%", top: "14%", delay: 0.1, duration: 7.2 },
    { id: "pill-a", type: "pill", left: "17%", top: "76%", delay: 0.3, duration: 8.3 },
    { id: "plus-b", type: "plus", left: "29%", top: "30%", delay: 0.7, duration: 9.1 },
    { id: "pill-b", type: "pill", left: "42%", top: "84%", delay: 0.6, duration: 7.7 },
    { id: "plus-c", type: "plus", left: "58%", top: "20%", delay: 1.2, duration: 8.8 },
    { id: "pill-c", type: "pill", left: "67%", top: "68%", delay: 1.1, duration: 7.5 },
    { id: "plus-d", type: "plus", left: "79%", top: "34%", delay: 0.9, duration: 8.9 },
    { id: "pill-d", type: "pill", left: "87%", top: "81%", delay: 1.4, duration: 8.2 },
  ];

  return (
    <div className={`bg-live-layer ${cinematic ? "mode-cinematic" : "mode-calm"}`} aria-hidden="true">
      <div className="bg-aurora bg-aurora-a" />
      <div className="bg-aurora bg-aurora-b" />
      <div className="bg-aurora bg-aurora-c" />

      {cinematic && <div className="scan-sweep" />}

      <motion.svg className="ecg-loop ecg-loop-a" viewBox="0 0 1200 160" preserveAspectRatio="none">
        <motion.path
          d="M0 100 L140 100 L180 66 L228 132 L278 32 L328 116 L398 100 L560 100 L608 42 L668 138 L718 76 L770 100 L1200 100"
          fill="none"
          strokeWidth="2.5"
          strokeLinecap="round"
          className="ecg-path"
          animate={{ pathLength: [0, 1], opacity: [0, 0.9, 0] }}
          transition={{ duration: cinematic ? 5.5 : 8.5, ease: "linear", repeat: Infinity, repeatDelay: cinematic ? 0.2 : 0.45 }}
        />
      </motion.svg>

      <motion.svg className="ecg-loop ecg-loop-b" viewBox="0 0 1200 160" preserveAspectRatio="none">
        <motion.path
          d="M0 86 L180 86 L225 52 L272 118 L322 24 L368 108 L462 86 L626 86 L680 40 L742 128 L802 74 L860 86 L1200 86"
          fill="none"
          strokeWidth="2"
          strokeLinecap="round"
          className="ecg-path ecg-path-soft"
          animate={{ pathLength: [0, 1], opacity: [0, 0.75, 0] }}
          transition={{ duration: cinematic ? 6.4 : 9.8, ease: "linear", repeat: Infinity, repeatDelay: cinematic ? 0.45 : 0.8, delay: 1.1 }}
        />
      </motion.svg>

      {floatingNodes.map((node) => (
        <motion.div
          key={node.id}
          className={`med-node ${node.type === "plus" ? "med-node-plus" : "med-node-pill"}`}
          style={{ left: node.left, top: node.top }}
          animate={{ y: [0, -10, 0, 10, 0], rotate: [0, 4, -4, 0], opacity: cinematic ? [0.35, 0.9, 0.45] : [0.2, 0.5, 0.25] }}
          transition={{ duration: cinematic ? node.duration : node.duration * 1.5, delay: node.delay, repeat: Infinity, ease: "easeInOut" }}
        />
      ))}
    </div>
  );
}

function ResultReveal({ result, model, severity, expanded, onToggleExpanded, contributions }) {
  const modelTheme = getModelTheme(model?.key);
  const severityTone =
    severity === "high"
      ? "border-rose-200 bg-rose-100 text-rose-700"
      : severity === "medium"
        ? "border-amber-200 bg-amber-100 text-amber-700"
        : "border-emerald-200 bg-emerald-100 text-emerald-700";

  const matched = extractDetectedTerms(result.cleaned_text || "");

  return (
    <div className="space-y-4">
      <motion.button
        type="button"
        onClick={onToggleExpanded}
        initial={{ opacity: 0, scale: 0.96, filter: "blur(6px)" }}
        animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
        transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
        className={`relative w-full overflow-hidden rounded-3xl border ${modelTheme.panel} p-5 text-left shadow-soft`}
      >
        <div className="medical-mark absolute inset-0 opacity-50" />
        <div className="relative z-[1] flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Predicted condition</p>
            <h3 className="mt-1 text-lg font-semibold text-slate-900">{result.prediction}</h3>
            <p className="mt-1 text-xs text-slate-600">Model: {result.model}</p>
          </div>
          <div className="flex flex-col items-end gap-1">
            <p className={`rounded-full border px-3 py-1 text-xs font-semibold ${modelTheme.badge}`}>
              Confidence {(result.confidence * 100).toFixed(1)}%
            </p>
            <p className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.1em] ${severityTone}`}>
              {severity} severity
            </p>
          </div>
        </div>

        <div className="relative z-[1] mt-4 space-y-4">
          <PredictionTrends result={result} modelTheme={modelTheme} />
          <div>
            <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Matched symptom cues</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {matched.map((term) => (
                <span
                  key={term}
                  className={`rounded-full border px-3 py-1 text-xs text-slate-700 ${modelTheme.cueChip}`}
                >
                  {term}
                </span>
              ))}
              {!matched.length && <span className="text-xs text-slate-500">No direct keyword match, prediction used broader context.</span>}
            </div>
          </div>

          <DrugRecommendationDeck recommendations={result.recommendations || []} modelTheme={modelTheme} />
        </div>
      </motion.button>

      <AnimatePresence>{expanded && <ExplainabilityPanel contributions={contributions} model={model} />}</AnimatePresence>
    </div>
  );
}

function PredictionTrends({ result, modelTheme }) {
  const classes = [...(result.class_probabilities || [])].sort((a, b) => b.probability - a.probability);
  const trendPoints = buildConfidenceTrend(result.confidence || 0, result.model_key);
  const path = trendPoints
    .map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(1)},${point.y.toFixed(1)}`)
    .join(" ");

  return (
    <div className="grid gap-3 md:grid-cols-2">
      <div className="rounded-2xl border border-slate-200 bg-white p-3">
        <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Class probability trend</p>
        <div className="mt-2 space-y-2">
          {classes.map((entry) => {
            const width = Math.max(5, entry.probability * 100);
            return (
              <div key={entry.condition}>
                <div className="mb-1 flex items-center justify-between text-xs text-slate-600">
                  <span>{entry.condition}</span>
                  <span>{(entry.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 rounded-full bg-slate-200">
                  <motion.div
                    className={`h-2 rounded-full ${modelTheme.bar}`}
                    initial={{ width: 0 }}
                    animate={{ width: `${width}%` }}
                    transition={{ duration: 0.35 }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-3">
        <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Confidence progression</p>
        <svg viewBox="0 0 220 120" className="mt-3 h-[120px] w-full">
          <rect x="0" y="0" width="220" height="120" fill="#f8fafc" rx="10" />
          <path d={path} fill="none" stroke={modelTheme.stroke} strokeWidth="3" strokeLinecap="round" />
          {trendPoints.map((point, index) => (
            <circle key={index} cx={point.x} cy={point.y} r="3" fill={modelTheme.dot} />
          ))}
        </svg>
      </div>
    </div>
  );
}

function DrugRecommendationDeck({ recommendations, modelTheme }) {
  const tones = [
    "from-emerald-50 to-teal-50 border-emerald-200",
    "from-cyan-50 to-sky-50 border-cyan-200",
    "from-amber-50 to-orange-50 border-amber-200",
    "from-violet-50 to-fuchsia-50 border-violet-200",
  ];

  return (
    <div className={`rounded-2xl border bg-white p-3 ${modelTheme.deckBorder}`}>
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Drug Recommendation Deck</p>
        <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.12em] ${modelTheme.deckTag}`}>
          Data-driven
        </span>
      </div>

      {!!recommendations.length && (
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {recommendations.slice(0, 4).map((drug, index) => (
            (() => {
              const drugTone = drugToneClass(drug.name);
              return (
            <motion.div
              key={drug.name}
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ delay: 0.06 * index, duration: 0.22 }}
              className={`relative overflow-hidden rounded-2xl border bg-gradient-to-br p-3 ${tones[index % tones.length]} ${drugTone}`}
            >
              <motion.div
                className="pointer-events-none absolute inset-y-0 -left-8 w-8 bg-gradient-to-r from-transparent via-white/55 to-transparent"
                animate={{ x: [0, 240] }}
                transition={{ duration: 1.2, delay: 0.3 + index * 0.15, ease: "easeOut" }}
              />
              <div className="flex items-start justify-between gap-2">
                <p className="text-sm font-semibold text-slate-800">{drug.name}</p>
                <span className="rounded-full bg-white/80 px-2 py-0.5 text-[10px] font-bold uppercase tracking-[0.1em] text-slate-700">
                  #{index + 1}
                </span>
              </div>
              <div className="mt-2 flex items-center justify-between text-xs text-slate-700">
                <span>Rating {Number(drug.avg_rating).toFixed(2)}</span>
                <span>{Number(drug.reviews).toLocaleString()} reviews</span>
              </div>
              <div className="mt-1 text-xs text-slate-700">Relevance {(Number(drug.input_match || 0) * 100).toFixed(0)}%</div>
              <div className="mt-2 h-1.5 rounded-full bg-white/70">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.min(100, Number(drug.avg_rating) * 10)}%` }}
                  transition={{ delay: 0.1 + 0.06 * index, duration: 0.3 }}
                  className="h-1.5 rounded-full bg-slate-700"
                />
              </div>
            </motion.div>
              );
            })()
          ))}
        </div>
      )}

      {!recommendations.length && (
        <p className="mt-2 text-xs text-slate-500">No matching drug recommendations found for this condition in training data.</p>
      )}
    </div>
  );
}

function MLBenchmarkPanel({ benchmark, onRefresh }) {
  const rows = benchmark.results || [];
  const hasRows = rows.length > 0;
  const sorted = [...rows].sort((a, b) => b.f1_macro - a.f1_macro);
  const bestByAccuracy = hasRows ? [...rows].sort((a, b) => b.accuracy - a.accuracy)[0] : null;
  const bestByF1 = hasRows ? sorted[0] : null;
  const fastest = hasRows ? [...rows].sort((a, b) => a.train_time_s - b.train_time_s)[0] : null;
  const maxTrainTime = hasRows ? Math.max(...rows.map((row) => Number(row.train_time_s) || 1)) : 1;

  return (
    <div className="rounded-3xl border border-white/15 bg-black/25 p-4 backdrop-blur-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.14em] text-amber-200">ML Benchmark Board</p>
          <p className="mt-1 text-xs text-slate-300">Real trained results with live comparison analytics.</p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="rounded-lg border border-amber-300/60 bg-amber-300/10 px-3 py-1 text-xs font-semibold text-amber-100 hover:bg-amber-300/20"
        >
          Refresh
        </button>
      </div>

      {benchmark.loading && <p className="mt-3 text-sm text-slate-300">Loading benchmark data...</p>}

      {!benchmark.loading && !benchmark.available && (
        <div className="mt-3 rounded-xl border border-rose-300/50 bg-rose-300/10 px-3 py-2 text-sm text-rose-100">
          {benchmark.error || "ML benchmark not found."}
        </div>
      )}

      {!benchmark.loading && benchmark.available && hasRows && (
        <>
          <div className="mt-3 grid gap-2 md:grid-cols-3">
            <MetricTile label="Best Accuracy" value={`${(Number(bestByAccuracy?.accuracy || 0) * 100).toFixed(2)}%`} sub={bestByAccuracy?.model || "-"} tone="border-emerald-300/40 bg-emerald-300/10" delay={0.03} />
            <MetricTile label="Best F1" value={Number(bestByF1?.f1_macro || 0).toFixed(4)} sub={bestByF1?.model || "-"} tone="border-sky-300/40 bg-sky-300/10" delay={0.06} />
            <MetricTile label="Fastest" value={`${Number(fastest?.train_time_s || 0).toFixed(1)}s`} sub={fastest?.model || "-"} tone="border-fuchsia-300/40 bg-fuchsia-300/10" delay={0.09} />
          </div>

          <div className="mt-3 grid gap-3 xl:grid-cols-2">
            <div className="rounded-2xl border border-white/10 bg-black/25 p-3">
              <p className="text-[11px] uppercase tracking-[0.1em] text-slate-300">Accuracy vs F1</p>
              <div className="mt-2 space-y-2.5">
                {sorted.map((row, idx) => (
                  <div key={`mini-score-${row.model}`}>
                    <div className="mb-1 flex items-center justify-between text-[11px] text-slate-300">
                      <span>{row.model}</span>
                      <span>{Number(row.f1_macro).toFixed(4)}</span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-700/70">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.max(3, Number(row.f1_macro) * 100)}%` }}
                        transition={{ delay: 0.04 * idx, duration: 0.4 }}
                        className="h-2 rounded-full bg-gradient-to-r from-amber-400 to-orange-300"
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-white/10 bg-black/25 p-3">
              <p className="text-[11px] uppercase tracking-[0.1em] text-slate-300">Training Time</p>
              <div className="mt-2 space-y-2.5">
                {sorted.map((row, idx) => (
                  <div key={`mini-time-${row.model}`}>
                    <div className="mb-1 flex items-center justify-between text-[11px] text-slate-300">
                      <span>{row.model}</span>
                      <span>{Number(row.train_time_s).toFixed(1)}s</span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-700/70">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.max(3, (Number(row.train_time_s) / maxTrainTime) * 100)}%` }}
                        transition={{ delay: 0.04 * idx, duration: 0.4 }}
                        className="h-2 rounded-full bg-gradient-to-r from-fuchsia-400 to-violet-300"
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="mt-3 overflow-x-auto rounded-2xl border border-white/10 bg-black/25 p-2">
            <table className="min-w-full text-xs sm:text-sm">
              <thead>
                <tr className="text-left text-slate-300">
                  <th className="px-2 py-1.5">Rank</th>
                  <th className="px-2 py-1.5">Model</th>
                  <th className="px-2 py-1.5">Acc</th>
                  <th className="px-2 py-1.5">Precision</th>
                  <th className="px-2 py-1.5">Recall</th>
                  <th className="px-2 py-1.5">F1</th>
                  <th className="px-2 py-1.5">Time(s)</th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((row, index) => (
                  <tr key={`mini-table-${row.model}`} className={index === 0 ? "bg-emerald-300/10" : ""}>
                    <td className="px-2 py-1.5 text-amber-200">#{index + 1}</td>
                    <td className="px-2 py-1.5 text-slate-100">{row.model}</td>
                    <td className="px-2 py-1.5 text-slate-200">{Number(row.accuracy).toFixed(4)}</td>
                    <td className="px-2 py-1.5 text-slate-200">{Number(row.precision).toFixed(4)}</td>
                    <td className="px-2 py-1.5 text-slate-200">{Number(row.recall).toFixed(4)}</td>
                    <td className="px-2 py-1.5 text-slate-200">{Number(row.f1_macro).toFixed(4)}</td>
                    <td className="px-2 py-1.5 text-slate-200">{Number(row.train_time_s).toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function AnalysisWorkbenchModal({
  open,
  minimized,
  result,
  selectedModel,
  benchmark,
  onRefresh,
  onClose,
  onMinimize,
  onRestore,
}) {
  const [showPartyPop, setShowPartyPop] = useState(false);

  useEffect(() => {
    if (!open) {
      return;
    }

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    function onEscape(event) {
      if (event.key === "Escape") {
        onClose();
      }
    }

    window.addEventListener("keydown", onEscape);
    return () => {
      window.removeEventListener("keydown", onEscape);
      document.body.style.overflow = previousOverflow;
    };
  }, [open, onClose]);

  useEffect(() => {
    if (!open) {
      return;
    }

    setShowPartyPop(true);
    const timeoutId = setTimeout(() => {
      setShowPartyPop(false);
    }, 1400);

    return () => clearTimeout(timeoutId);
  }, [open]);

  if (!result) {
    return null;
  }

  if (minimized) {
    return (
      <motion.button
        type="button"
        onClick={onRestore}
        initial={{ opacity: 0, y: 15, scale: 0.96 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        className="fixed bottom-5 right-5 z-[160] rounded-2xl border border-amber-300/50 bg-slate-950 px-4 py-3 text-left shadow-[0_20px_45px_-18px_rgba(251,146,60,0.7)]"
      >
        <p className="text-[10px] uppercase tracking-[0.12em] text-amber-200">Analysis Minimized</p>
        <p className="mt-1 text-sm font-semibold text-white">Open Drug + ML Desk</p>
      </motion.button>
    );
  }

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-[150] bg-slate-950/70 backdrop-blur-md"
          />

          <motion.div
            initial={{ opacity: 0, y: 24, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 18, scale: 0.98 }}
            transition={{ duration: 0.28, ease: [0.2, 0.9, 0.2, 1] }}
            className="fixed inset-3 z-[160] mx-auto flex max-w-[1500px] flex-col overflow-hidden rounded-3xl border border-white/20 bg-gradient-to-br from-slate-950 via-zinc-900 to-slate-900 shadow-[0_35px_80px_-25px_rgba(15,23,42,0.9)]"
          >
            <AnimatePresence>
              {showPartyPop && <PartyPopBurst />}
            </AnimatePresence>

            <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
              <div>
                <p className="text-[10px] uppercase tracking-[0.14em] text-amber-200">Analysis Popup</p>
                <h3 className="text-lg font-semibold text-white">Drug Intelligence + ML Engine Room</h3>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onMinimize}
                  className="h-7 w-7 rounded-full border border-amber-300/60 bg-amber-300/10 text-sm font-bold text-amber-100 hover:bg-amber-300/20"
                  aria-label="Minimize"
                >
                  -
                </button>
                <button
                  type="button"
                  onClick={onClose}
                  className="h-7 w-7 rounded-full border border-rose-300/60 bg-rose-300/10 text-sm font-bold text-rose-100 hover:bg-rose-300/20"
                  aria-label="Close"
                >
                  x
                </button>
              </div>
            </div>

            <div className="grid flex-1 gap-4 overflow-auto p-4 lg:grid-cols-[0.42fr_0.58fr]">
              <div className="rounded-3xl border border-cyan-300/35 bg-cyan-50/95 p-4 text-slate-800">
                <p className="text-xs font-semibold uppercase tracking-[0.12em] text-cyan-700">Drug Side</p>
                <h4 className="mt-1 text-xl font-semibold text-slate-900">Recommendation Focus</h4>
                <p className="mt-1 text-sm text-slate-600">Predicted condition: {result.prediction}</p>
                <p className="mt-1 text-sm text-slate-600">NLP model: {selectedModel?.name || result.model}</p>

                <div className="mt-3 rounded-2xl border border-cyan-200 bg-white p-3">
                  <p className="text-xs uppercase tracking-[0.1em] text-slate-500">Confidence</p>
                  <p className="mt-1 text-lg font-semibold text-slate-900">{(Number(result.confidence || 0) * 100).toFixed(1)}%</p>
                </div>

                <div className="mt-3 grid gap-2">
                  {(result.recommendations || []).slice(0, 4).map((drug, index) => (
                    <motion.div
                      key={`popup-drug-${drug.name}`}
                      initial={{ opacity: 0, x: -14 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: 0.06 * index }}
                      className="rounded-2xl border border-cyan-200 bg-white p-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <p className="text-sm font-semibold text-slate-900">{drug.name}</p>
                        <span className="rounded-full bg-cyan-100 px-2 py-0.5 text-[10px] font-bold text-cyan-800">#{index + 1}</span>
                      </div>
                      <div className="mt-1 flex items-center justify-between text-xs text-slate-600">
                        <span>Rating {Number(drug.avg_rating).toFixed(2)}</span>
                        <span>{Number(drug.reviews).toLocaleString()} reviews</span>
                      </div>
                      <div className="mt-1 text-xs text-slate-600">Relevance {(Number(drug.input_match || 0) * 100).toFixed(0)}%</div>
                    </motion.div>
                  ))}
                </div>
              </div>

              <MLBenchmarkPanel benchmark={benchmark} onRefresh={onRefresh} />
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}

function PartyPopBurst() {
  const particles = [
    { id: 1, x: "12%", color: "bg-amber-300", drift: -60 },
    { id: 2, x: "20%", color: "bg-cyan-300", drift: -30 },
    { id: 3, x: "28%", color: "bg-emerald-300", drift: -72 },
    { id: 4, x: "36%", color: "bg-fuchsia-300", drift: -48 },
    { id: 5, x: "44%", color: "bg-orange-300", drift: -68 },
    { id: 6, x: "52%", color: "bg-lime-300", drift: -36 },
    { id: 7, x: "60%", color: "bg-sky-300", drift: -74 },
    { id: 8, x: "68%", color: "bg-violet-300", drift: -50 },
    { id: 9, x: "76%", color: "bg-rose-300", drift: -64 },
    { id: 10, x: "84%", color: "bg-teal-300", drift: -40 },
  ];

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="pointer-events-none absolute inset-0 z-[3] overflow-hidden"
      aria-hidden="true"
    >
      {particles.map((particle, index) => (
        <motion.span
          key={particle.id}
          initial={{ y: -20, x: 0, opacity: 0, scale: 0.5, rotate: 0 }}
          animate={{
            y: [0, 120, 220],
            x: [0, particle.drift, particle.drift * 1.2],
            opacity: [0, 1, 0],
            scale: [0.5, 1, 0.85],
            rotate: [0, 120, 210],
          }}
          transition={{ duration: 1.05, delay: index * 0.04, ease: "easeOut" }}
          className={`absolute top-8 h-2.5 w-2.5 rounded-sm ${particle.color}`}
          style={{ left: particle.x }}
        />
      ))}
    </motion.div>
  );
}

function MetricTile({ label, value, sub, tone, delay }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay }}
      className={`rounded-2xl border p-3 ${tone}`}
    >
      <p className="text-[10px] uppercase tracking-[0.1em] text-slate-200">{label}</p>
      <p className="mt-1 text-lg font-semibold text-white">{value}</p>
      <p className="mt-0.5 text-xs text-slate-300">{sub}</p>
    </motion.div>
  );
}

function buildConfidenceTrend(confidence, modelKey) {
  const finalPct = Math.max(0.05, Math.min(0.99, confidence));
  const templates = {
    tfidf_lr: [0.22, 0.34, 0.46, 0.74, 1],
    bilstm: [0.18, 0.26, 0.42, 0.68, 1],
    bert: [0.16, 0.25, 0.37, 0.79, 1],
    biobert: [0.2, 0.32, 0.51, 0.81, 1],
    clinicalbert: [0.19, 0.3, 0.49, 0.77, 1],
  };
  const base = templates[modelKey] || templates.tfidf_lr;
  const series = base.map((ratio) => Math.max(0.08, Math.min(0.99, finalPct * ratio)));
  return series.map((value, index) => ({
    x: 24 + index * 44,
    y: 102 - value * 80,
  }));
}

function estimatePreviewConfidence(model, tokens) {
  if (!model) {
    return 0.72;
  }

  const uniqueTokens = new Set(tokens).size;
  const richnessBoost = Math.min(0.08, uniqueTokens * 0.004);
  const baseline = model.accuracy * 0.8 + model.f1 * 0.2;
  return Math.max(0.45, Math.min(0.96, baseline + richnessBoost));
}

function getModelTheme(modelKey) {
  return MODEL_UI_THEMES[modelKey] || MODEL_UI_THEMES.tfidf_lr;
}

function drugToneClass(drugName) {
  const tones = [
    "shadow-[0_12px_24px_-18px_rgba(2,132,199,0.45)]",
    "shadow-[0_12px_24px_-18px_rgba(13,148,136,0.45)]",
    "shadow-[0_12px_24px_-18px_rgba(217,119,6,0.45)]",
    "shadow-[0_12px_24px_-18px_rgba(99,102,241,0.45)]",
  ];

  let hash = 0;
  for (let i = 0; i < drugName.length; i += 1) {
    hash = (hash + drugName.charCodeAt(i) * (i + 3)) % 97;
  }

  return tones[hash % tones.length];
}

