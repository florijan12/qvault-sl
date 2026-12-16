import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { open, ask } from "@tauri-apps/plugin-dialog";
import {
  getAiCapabilities,
  downloadModel,
  cancelModelDownload,
  importModel,
  importModelPaths,
  openManualDownload,
  deleteModel,
  setLayer3,
  setLayer3Detector,
  runAiSelfTest,
  setOcrDpi,
  setEntityEmbeddings,
  type AiCapabilities,
  type ImportOutcome,
  type Layer3Detector,
  type ModelInfo,
  type SelfTestReport,
} from "../lib/tauri-commands";

function formatBytes(n: number): string {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  if (n >= 1024 ** 2) return `${Math.round(n / 1024 ** 2)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

function hostOf(source: string): string {
  return source.toLowerCase().includes("hugging face") ? "huggingface.co" : source;
}

type Progress = Record<string, { received: number; total: number }>;

export default function ModelManager() {
  const { t } = useTranslation();
  const [caps, setCaps] = useState<AiCapabilities | null>(null);
  const [progress, setProgress] = useState<Progress>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [selfTest, setSelfTest] = useState<SelfTestReport | null>(null);

  const refresh = useCallback(async (probe = false) => {
    try {
      setCaps(await getAiCapabilities(probe));
    } catch (e) {
      console.warn("[Qvault] AI capabilities unavailable:", e);
    }
  }, []);

  useEffect(() => {
    refresh(false);
  }, [refresh]);

  // Download progress / completion events from the backend.
  useEffect(() => {
    let unlisteners: Array<() => void> = [];
    let cancelled = false;
    (async () => {
      try {
        const { listen } = await import("@tauri-apps/api/event");
        const u1 = await listen<{ id: string; received: number; total: number }>("ai-model-download", (e) => {
          setProgress((p) => ({ ...p, [e.payload.id]: { received: e.payload.received, total: e.payload.total } }));
        });
        const u2 = await listen<{ id: string; ok: boolean; error: string | null }>("ai-model-download-done", (e) => {
          setProgress((p) => {
            const next = { ...p };
            delete next[e.payload.id];
            return next;
          });
          if (e.payload.error) setError(t("ai.downloadFailed", { error: e.payload.error }));
          refresh(false);
        });
        if (cancelled) { u1(); u2(); } else unlisteners = [u1, u2];
      } catch {
        // Not running inside Tauri (browser preview).
      }
    })();
    return () => { cancelled = true; unlisteners.forEach((u) => u()); };
  }, [refresh, t]);

  const llms = useMemo(() => caps?.models.filter((m) => m.purpose === "llm") ?? [], [caps]);
  const pfModels = useMemo(() => caps?.models.filter((m) => m.purpose === "pii-classifier") ?? [], [caps]);
  const rudarModels = useMemo(() => caps?.models.filter((m) => m.purpose === "span-extractor") ?? [], [caps]);
  const ocr = useMemo(() => caps?.models.filter((m) => m.purpose === "ocr-detector" || m.purpose === "ocr-recognizer") ?? [], [caps]);
  const embedding = useMemo(() => caps?.models.filter((m) => m.purpose === "embedding") ?? [], [caps]);
  const installedLlms = llms.filter((m) => m.installed);
  const pfUsable = !!caps?.pfInstalled && caps?.pfEngine !== false;
  const rudarUsable = !!caps?.rudarInstalled && caps?.pfEngine !== false;
  const anyDetector = installedLlms.length > 0 || pfUsable || rudarUsable;
  // Catalog notes are English in the backend; show the translation when there is one.
  const noteOf = (m: ModelInfo) =>
    m.note ? t(`ai.modelNotes.${m.id.replace(/[^a-z0-9]/gi, "_")}`, { defaultValue: m.note }) : null;
  const hasRam = (m: ModelInfo) => m.purpose === "llm" || m.purpose === "embedding" || m.purpose === "pii-classifier" || m.purpose === "span-extractor";

  const run = async (key: string, fn: () => Promise<void>) => {
    setBusy(key);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
      refresh(false);
    }
  };

  // Before download only an estimate is possible (assessFit needs the file,
  // and the app never asks QVAC about files it does not have).
  const ramEstimate = (m: ModelInfo): "ok" | "low" | null => {
    if (!m.ramNeeded || !caps?.systemMemory) return null;
    // Leave room for the OS, the app and the document being scanned.
    return m.ramNeeded <= caps.systemMemory * 0.6 ? "ok" : "low";
  };

  const handleDownload = (m: ModelInfo) =>
    run(`dl-${m.id}`, async () => {
      const est = ramEstimate(m);
      const lines = [t("ai.confirmDownload", { name: m.name, size: formatBytes(m.size), host: hostOf(m.source) })];
      if (m.ramNeeded) lines.push(t("ai.ramNeeded", { size: formatBytes(m.ramNeeded) }));
      if (est === "low") lines.push(t("ai.ramEstimateLow", { total: formatBytes(caps!.systemMemory!) }));
      if (m.note) lines.push(noteOf(m)!);
      const ok = await ask(lines.join("\n\n"), { title: t("ai.downloadTitle"), kind: est === "low" ? "warning" : "info" });
      if (!ok) return;
      setProgress((p) => ({ ...p, [m.id]: { received: 0, total: m.size } }));
      await downloadModel(m.id);
    });

  const handleOcrDpi = (dpi: number) => run("ocr-dpi", async () => { await setOcrDpi(dpi); });

  const handleCancel = (m: ModelInfo) => run(`cancel-${m.id}`, async () => { await cancelModelDownload(m.id); });

  const handleDelete = (m: ModelInfo) =>
    run(`del-${m.id}`, async () => {
      const ok = await ask(t("ai.confirmDelete", { name: m.name, size: formatBytes(m.size) }), {
        title: t("ai.deleteTitle"),
        kind: "warning",
      });
      if (!ok) return;
      await deleteModel(m.id);
    });

  // Several files can be picked at once (e.g. both OCR models). Each one is
  // verified against the catalog; unknown files still need explicit consent.
  const handleImport = () =>
    run("import", async () => {
      const selected = await open({
        multiple: true,
        filters: [{ name: t("ai.modelFiles"), extensions: ["gguf", "onnx", "onnx_data", "json"] }],
      });
      if (!selected) return;
      const all = Array.isArray(selected) ? selected : [selected];
      const paths = all.filter((p) => p.toLowerCase().endsWith(".gguf"));
      const parts = all.filter((p) => !p.toLowerCase().endsWith(".gguf"));
      let imported = 0;
      if (parts.length > 0) imported += await importParts(parts);
      for (const path of paths) {
        let outcome = await importModel(path, false);
        if (outcome.status === "needsConsent") {
          const ok = await ask(
            t("ai.confirmUnknownImport", {
              file: outcome.fileName,
              size: formatBytes(outcome.size),
              sha: outcome.sha256.slice(0, 16),
            }),
            { title: t("ai.unknownImportTitle"), kind: "warning" }
          );
          if (!ok) continue;
          outcome = await importModel(path, true);
        }
        if (outcome.status !== "needsConsent") imported += 1;
      }
      if (imported > 0) setNotice((n) => [t("ai.importedCount", { count: imported }), n].filter(Boolean).join(" "));
    });

  // Files of multi-file models (Privacy Filter): verified and kept until the
  // set is complete. Returns how many models were completed.
  const importParts = async (paths: string[]): Promise<number> => {
    const summary = await importModelPaths(paths);
    const lines: string[] = [];
    let done = 0;
    for (const o of summary.outcomes as ImportOutcome[]) {
      if (o.status === "installed") done += 1;
      if (o.status === "incomplete") {
        const name = caps?.models.find((m) => m.id === o.id)?.name ?? o.id;
        lines.push(t("ai.importIncomplete", { name, count: o.missing.length, files: o.missing.join(", ") }));
      }
    }
    if (summary.ignored > 0) lines.push(t("ai.importIgnored", { count: summary.ignored }));
    if (lines.length > 0) setNotice(lines.join(" "));
    return done;
  };

  const handleImportFolder = () =>
    run("import", async () => {
      const dir = await open({ directory: true, multiple: false });
      if (!dir || Array.isArray(dir)) return;
      const done = await importParts([dir]);
      if (done > 0) setNotice((n) => [t("ai.importedCount", { count: done }), n].filter(Boolean).join(" "));
    });

  const handleManualDownload = (m: ModelInfo) =>
    run(`manual-${m.id}`, async () => { await openManualDownload(m.id); });

  const handleToggle = (enabled: boolean) =>
    run("toggle", async () => {
      await setLayer3(enabled, caps?.layer3Model ?? installedLlms[0]?.id);
    });

  const handleDetector = (d: Layer3Detector) => run("detector", async () => { await setLayer3Detector(d); });

  const handleThorough = (on: boolean) => run("thorough", async () => { await setLayer3Detector(undefined, on); });

  const handleSelectModel = (id: string) =>
    run("select", async () => {
      await setLayer3(caps?.layer3Enabled ?? false, id);
    });

  const handleEmbeddingToggle = (enabled: boolean) =>
    run("embedding-toggle", async () => { await setEntityEmbeddings(enabled); });

  const handleProbe = () => run("probe", async () => { await refresh(true); });

  const handleSelfTest = () =>
    run("selftest", async () => {
      setSelfTest(null);
      setSelfTest(await runAiSelfTest());
    });

  if (!caps) {
    return <p className="text-sm text-gray-500">{t("ai.loading")}</p>;
  }

  const engineStatus = !caps.sidecarBundled
    ? { dot: "bg-gray-400", text: t("ai.engineNotBundled") }
    : !caps.sidecarAvailable
    ? { dot: "bg-red-500", text: t("ai.engineUnavailable", { reason: caps.unavailableReason ?? "" }) }
    : caps.sidecarRunning
    ? { dot: "bg-green-500", text: t("ai.engineRunning", { version: caps.sidecarVersion ?? "" }) }
    : { dot: "bg-yellow-500", text: t("ai.engineIdle") };

  const renderModel = (m: ModelInfo) => {
    const p = progress[m.id] ?? (m.download?.active ? { received: m.download.received, total: m.download.total } : null);
    const pct = p && p.total > 0 ? Math.min(100, (p.received / p.total) * 100) : 0;
    return (
      <li key={m.id} className="py-3 border-t border-gray-100 first:border-t-0">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="text-sm font-medium text-gray-800 truncate">
              {m.name}
              {(m.purpose === "span-extractor" || (m.defaultLlm && !pfModels.length && !rudarModels.length)) && (
                <span className="ml-2 text-[10px] uppercase tracking-wide bg-blue-50 text-blue-600 px-1.5 py-0.5 rounded">
                  {t("ai.recommended")}
                </span>
              )}
            </div>
            <div className="text-xs text-gray-500">
              {formatBytes(m.size)}
              {m.fileCount > 1 && <> ({t("ai.files", { count: m.fileCount })})</>} · {m.licence}
              {hasRam(m) && m.ramNeeded > 0 && <> · {t("ai.ramNeeded", { size: formatBytes(m.ramNeeded) })}</>}
            </div>
            {hasRam(m) && !m.installed && ramEstimate(m) && (
              <div className={`text-xs mt-0.5 ${ramEstimate(m) === "ok" ? "text-gray-500" : "text-amber-600"}`}>
                {ramEstimate(m) === "ok"
                  ? t("ai.ramEstimateOk", { total: formatBytes(caps.systemMemory!) })
                  : t("ai.ramEstimateLow", { total: formatBytes(caps.systemMemory!) })}
              </div>
            )}
            {m.note && <div className="text-xs text-gray-500 mt-0.5">{noteOf(m)}</div>}
            {(m.purpose === "llm" || m.purpose === "pii-classifier" || m.purpose === "span-extractor") && m.installed && (
              <div className="text-xs mt-0.5">
                {m.fit ? (
                  <span
                    className={
                      m.fit.verdict === "likely-fits"
                        ? "text-green-600"
                        : m.fit.verdict === "likely-too-large"
                        ? "text-red-600"
                        : "text-gray-500"
                    }
                  >
                    {t(`ai.fit.${m.fit.verdict}`)}
                  </span>
                ) : (
                  <span className="text-gray-400">{t("ai.fit.notChecked")}</span>
                )}
              </div>
            )}
            {!m.installed && !m.downloadable && (
              <div className="text-xs text-amber-600 mt-0.5">{t("ai.importOnly")}</div>
            )}
            {m.download?.error && !p && <div className="text-xs text-red-600 mt-0.5">{m.download.error}</div>}
          </div>
          <div className="flex-shrink-0 flex gap-2">
            {m.installed ? (
              <button
                onClick={() => handleDelete(m)}
                disabled={busy !== null}
                className="px-3 py-1.5 text-xs rounded-lg bg-red-50 text-red-600 hover:bg-red-100 disabled:opacity-50"
              >
                {t("ai.delete")}
              </button>
            ) : p ? (
              <button
                onClick={() => handleCancel(m)}
                className="px-3 py-1.5 text-xs rounded-lg bg-gray-100 text-gray-700 hover:bg-gray-200"
              >
                {t("ai.cancel")}
              </button>
            ) : m.downloadable ? (
              <button
                onClick={() => handleDownload(m)}
                disabled={busy !== null}
                className="px-3 py-1.5 text-xs rounded-lg bg-blue-50 text-blue-600 hover:bg-blue-100 disabled:opacity-50"
              >
                {t("ai.download", { size: formatBytes(m.size) })}
              </button>
            ) : m.manualUrl ? (
              <button
                onClick={() => handleManualDownload(m)}
                disabled={busy !== null}
                title={m.manualUrl}
                className="px-3 py-1.5 text-xs rounded-lg bg-blue-50 text-blue-600 hover:bg-blue-100 disabled:opacity-50"
              >
                {t("ai.manualDownload", { size: formatBytes(m.size) })}
              </button>
            ) : null}
          </div>
        </div>
        {p && (
          <div className="mt-2">
            <div className="w-full bg-gray-200 rounded-full h-1.5">
              <div className="bg-blue-500 h-1.5 rounded-full transition-all duration-300" style={{ width: `${pct.toFixed(1)}%` }} />
            </div>
            <div className="text-[11px] text-gray-500 mt-1">
              {formatBytes(p.received)} / {formatBytes(p.total)} ({pct.toFixed(0)}%)
            </div>
          </div>
        )}
      </li>
    );
  };

  return (
    <div className="space-y-4">
      <p className="text-sm text-gray-600">{t("ai.description")}</p>

      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className={`inline-block w-2 h-2 rounded-full flex-shrink-0 ${engineStatus.dot}`} />
          <span className="text-sm text-gray-700 truncate">{engineStatus.text}</span>
        </div>
        {caps.sidecarBundled && caps.sidecarAvailable && (
          <button
            onClick={handleProbe}
            disabled={busy !== null}
            className="flex-shrink-0 px-3 py-1.5 text-xs rounded-lg bg-gray-100 text-gray-700 hover:bg-gray-200 disabled:opacity-50"
          >
            {busy === "probe" ? t("ai.checking") : t("ai.checkCompatibility")}
          </button>
        )}
      </div>

      {/* Layer 3: detector, thorough pass, language model */}
      <div className="rounded-lg bg-gray-50 p-3 space-y-2">
        <label className={`flex items-center gap-3 ${!anyDetector || !caps.sidecarBundled ? "opacity-50" : "cursor-pointer"}`}>
          <input
            type="checkbox"
            checked={caps.layer3Enabled}
            disabled={!anyDetector || !caps.sidecarBundled || busy !== null}
            onChange={(e) => handleToggle(e.target.checked)}
            className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
          />
          <span className="text-sm text-gray-700">{t("ai.layer3Toggle")}</span>
        </label>
        {!anyDetector ? (
          <p className="text-xs text-gray-500">{t("ai.layer3NeedsModel")}</p>
        ) : (
          <fieldset className="space-y-1.5" disabled={busy !== null}>
            <legend className="text-xs font-medium text-gray-600">{t("ai.layer3Detector")}</legend>
            {(["rudar", "privacy-filter", "llm"] as Layer3Detector[]).map((d) => {
              const available = d === "rudar" ? caps.rudarInstalled : d === "privacy-filter" ? caps.pfInstalled : installedLlms.length > 0;
              return (
                <label key={d} className={`flex items-start gap-2 text-sm ${available ? "text-gray-700 cursor-pointer" : "text-gray-400"}`}>
                  <input
                    type="radio"
                    name="layer3-detector"
                    className="mt-0.5"
                    checked={caps.layer3Detector === d}
                    disabled={!available}
                    onChange={() => handleDetector(d)}
                  />
                  <span>{d === "rudar" ? t("ai.detectorRudar") : d === "privacy-filter" ? t("ai.detectorPf") : t("ai.detectorLlm")}</span>
                </label>
              );
            })}
            {caps.layer3Detector === "rudar" && !caps.rudarInstalled && (
              <p className="text-xs text-amber-700">{t("ai.rudarNotInstalled")}</p>
            )}
            {caps.layer3Detector === "privacy-filter" && !caps.pfInstalled && (
              <p className="text-xs text-amber-700">{t("ai.pfNotInstalled")}</p>
            )}
            {caps.pfInstalled && caps.pfEngine === false && (
              <p className="text-xs text-amber-700">{t("ai.pfEngineUnavailable", { reason: caps.pfEngineReason ?? "" })}</p>
            )}
            {((caps.layer3Detector === "privacy-filter" && caps.pfInstalled) || (caps.layer3Detector === "rudar" && caps.rudarInstalled)) && (
              <div className="pl-5 space-y-1">
                <label className={`flex items-center gap-2 text-sm ${installedLlms.length === 0 ? "text-gray-400" : "text-gray-700 cursor-pointer"}`}>
                  <input
                    type="checkbox"
                    checked={caps.layer3Thorough}
                    disabled={installedLlms.length === 0}
                    onChange={(e) => handleThorough(e.target.checked)}
                    className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
                  />
                  <span>{t("ai.layer3Thorough")}</span>
                </label>
                <p className="text-xs text-gray-500">
                  {installedLlms.length === 0 ? t("ai.layer3ThoroughNeedsLlm") : t("ai.layer3ThoroughHelp")}
                </p>
              </div>
            )}
            {installedLlms.length > 0 && (caps.layer3Detector === "llm" || caps.layer3Thorough || !caps.pfInstalled) && (
              <label className="block text-xs text-gray-600 pt-1">
                {t("ai.layer3LlmModel")}
                <select
                  value={caps.layer3Model ?? ""}
                  onChange={(e) => handleSelectModel(e.target.value)}
                  className="mt-1 w-full px-3 py-1.5 border border-gray-300 rounded-lg text-sm bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  {installedLlms.map((m) => (
                    <option key={m.id} value={m.id} disabled={m.fit?.verdict === "likely-too-large" && m.id !== caps.layer3Model}>
                      {m.name} · {formatBytes(m.size)}
                      {m.fit ? ` · ${t(`ai.fit.${m.fit.verdict}`)}` : ""}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </fieldset>
        )}
        <p className="text-xs text-gray-500">{t("ai.layer3ReviewPf")}</p>
      </div>

      {/* Models */}
      <div>
        <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider">{t("ai.rudarModels")}</h4>
        <p className="text-xs text-gray-500 mt-1">{t("ai.rudarModelsDesc")}</p>
        <ul>{rudarModels.map(renderModel)}</ul>
      </div>
      <div>
        <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider">{t("ai.pfModels")}</h4>
        <p className="text-xs text-gray-500 mt-1">{t("ai.pfModelsDesc")}</p>
        <ul>{pfModels.map(renderModel)}</ul>
      </div>
      <div>
        <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider">{t("ai.llmModels")}</h4>
        <p className="text-xs text-gray-500 mt-1">{t("ai.llmModelsDesc")}</p>
        <ul>{llms.map(renderModel)}</ul>
      </div>
      <div>
        <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider">{t("ai.ocrModels")}</h4>
        <p className="text-xs text-gray-500 mt-1">{t("ai.ocrModelsDesc")}</p>
        <p
          className={`text-xs mt-1 ${caps.ocrAvailable ? "text-green-700" : "text-amber-700"}`}
          role="status"
        >
          {caps.ocrAvailable
            ? t("ai.ocrReady")
            : !caps.sidecarBundled
            ? t("ai.ocrNoEngine")
            : !caps.ocrInstalled
            ? t("ai.ocrNotInstalled")
            : t("ai.ocrEngineUnavailable")}
        </p>
        <ul>{ocr.map(renderModel)}</ul>
        {ocr.some((m) => !m.installed && m.manualUrl) && (
          <div className="mt-2 text-xs text-gray-600 bg-gray-50 rounded-lg p-3 space-y-2">
            <div className="font-medium text-gray-700">{t("ai.ocrHowToTitle")}</div>
            <ol className="list-decimal pl-4 space-y-1">
              <li>{t("ai.ocrHowToStep1")}</li>
              <li>{t("ai.ocrHowToStep2")}</li>
              <li>{t("ai.ocrHowToStep3")}</li>
              <li>{t("ai.ocrHowToStep4")}</li>
            </ol>
            <div className="space-y-1">
              {ocr.filter((m) => m.manualUrl).map((m) => (
                <div key={m.id} className="break-all">
                  <code className="text-gray-700">{m.manualUrl!.split("/").pop()}</code>
                  <span className="text-gray-400"> · {formatBytes(m.size)} · SHA-256 </span>
                  <code className="text-gray-500 select-all">{m.sha256}</code>
                </div>
              ))}
            </div>
            <p className="text-gray-500">{t("ai.ocrHowToAirGapped")}</p>
          </div>
        )}
        <label className="mt-2 flex items-center gap-2 text-sm text-gray-700">
          <span>{t("ai.ocrDpi")}</span>
          <select
            value={caps.ocrDpi}
            onChange={(e) => handleOcrDpi(Number(e.target.value))}
            disabled={busy !== null}
            className="px-2 py-1 border border-gray-300 rounded-lg text-sm bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {[200, 300, 400].map((d) => (
              <option key={d} value={d}>
                {d === 200 ? t("ai.ocrDpiDefault", { dpi: d }) : `${d} DPI`}
              </option>
            ))}
          </select>
        </label>
        <p className="text-xs text-gray-500 mt-1">{t("ai.ocrDpiHelp")}</p>
      </div>

      <div>
        <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider">{t("ai.embeddingModels")}</h4>
        <p className="text-xs text-gray-500 mt-1">{t("ai.embeddingModelsDesc")}</p>
        <ul>{embedding.map(renderModel)}</ul>
        <label className={`mt-1 flex items-center gap-3 ${!caps.embeddingInstalled ? "opacity-50" : "cursor-pointer"}`}>
          <input
            type="checkbox"
            checked={caps.entityEmbeddingsEnabled}
            disabled={!caps.embeddingInstalled || busy !== null}
            onChange={(e) => handleEmbeddingToggle(e.target.checked)}
            className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
          />
          <span className="text-sm text-gray-700">{t("ai.embeddingToggle")}</span>
        </label>
        <p className={`text-xs mt-1 ${caps.embeddingReady ? "text-green-700" : "text-gray-500"}`} role="status">
          {caps.embeddingReady
            ? t("ai.embeddingReady")
            : !caps.embeddingInstalled
            ? t("ai.embeddingNotInstalled")
            : !caps.entityEmbeddingsEnabled
            ? t("ai.embeddingOff")
            : t("ai.embeddingEngineUnavailable")}
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          onClick={handleImport}
          disabled={busy !== null}
          className="px-4 py-2 bg-blue-50 text-blue-600 text-sm rounded-lg hover:bg-blue-100 transition-colors disabled:opacity-50"
        >
          {busy === "import" ? t("ai.importing") : t("ai.importFromFile")}
        </button>
        <button
          onClick={handleImportFolder}
          disabled={busy !== null}
          className="px-4 py-2 bg-blue-50 text-blue-600 text-sm rounded-lg hover:bg-blue-100 transition-colors disabled:opacity-50"
        >
          {t("ai.importFolder")}
        </button>
        {caps.sidecarBundled && (
          <button
            onClick={handleSelfTest}
            disabled={busy !== null || !caps.sidecarAvailable}
            className="px-4 py-2 bg-gray-100 text-gray-700 text-sm rounded-lg hover:bg-gray-200 transition-colors disabled:opacity-50"
          >
            {busy === "selftest" ? t("ai.testing") : t("ai.selfTest")}
          </button>
        )}
      </div>

      {notice && <p className="text-xs text-green-700">{notice}</p>}
      {error && <p className="text-xs text-red-600 break-words">{error}</p>}
      {selfTest && (
        <div className="text-xs text-gray-600 bg-gray-50 rounded-lg p-3 space-y-1">
          {selfTest.error ? (
            <div className="text-red-600">{selfTest.error}</div>
          ) : (
            <>
              <div>{t("ai.selfTestEngine", { version: selfTest.sidecar ?? "" })}</div>
              <div>
                {selfTest.ocrError
                  ? t("ai.selfTestOcrSkipped", { reason: selfTest.ocrError })
                  : t("ai.selfTestOcr", { ms: selfTest.ocrMs ?? 0, text: selfTest.ocrText ?? "" })}
              </div>
              {(selfTest.pfMs !== null || selfTest.pfError) && (
                <div>
                  {selfTest.pfError
                    ? t("ai.selfTestPfSkipped", { reason: selfTest.pfError })
                    : t("ai.selfTestPf", { ms: selfTest.pfMs ?? 0, count: selfTest.pfEntities.length })}
                </div>
              )}
              <div>
                {selfTest.layer3Error
                  ? t("ai.selfTestLayer3Skipped", { reason: selfTest.layer3Error })
                  : t("ai.selfTestLayer3", { ms: selfTest.layer3Ms ?? 0, count: selfTest.layer3Entities.length })}
              </div>
              {(selfTest.embeddingMs !== null || selfTest.embeddingError) && (
                <div>
                  {selfTest.embeddingError
                    ? t("ai.selfTestEmbeddingSkipped", { reason: selfTest.embeddingError })
                    : t("ai.selfTestEmbedding", { ms: selfTest.embeddingMs ?? 0, dims: selfTest.embeddingDims ?? 0 })}
                </div>
              )}
            </>
          )}
        </div>
      )}
      <p className="text-[11px] text-gray-400">{t("ai.privacyNote")}</p>
    </div>
  );
}
