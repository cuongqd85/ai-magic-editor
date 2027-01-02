import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, KeyRound, RefreshCw, Shield, Trash2, Upload, X, XCircle } from "lucide-react";
import type { AppConfig } from "../types";
import {
  clearSavedKeys,
  discoverGeminiModels,
  testBackupKey,
  testGeminiKeys,
  updateConfig,
  uploadCustomFont,
} from "../api";

interface SettingsDialogProps {
  open: boolean;
  config: AppConfig | null;
  onClose: () => void;
  onConfigUpdated: (cfg: AppConfig) => void;
  onNotify: (msg: string, tone?: "ok" | "warn" | "err") => void;
}

export const SettingsDialog: React.FC<SettingsDialogProps> = ({
  open,
  config,
  onClose,
  onConfigUpdated,
  onNotify,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [gemKey1, setGemKey1] = useState("");
  const [gemKey2, setGemKey2] = useState("");
  const [gemVisionModel, setGemVisionModel] = useState("auto");
  const [gemImageModel, setGemImageModel] = useState("auto");
  const [discoveredVision, setDiscoveredVision] = useState<string[]>([]);
  const [discoveredImage, setDiscoveredImage] = useState<string[]>([]);

  const [ghKey, setGhKey] = useState("");
  const [ghModel, setGhModel] = useState("openai/gpt-4o");
  const [orKey, setOrKey] = useState("");
  const [orModel, setOrModel] = useState("qwen/qwen2.5-vl-72b-instruct:free");
  const [gqKey, setGqKey] = useState("");
  const [gqModel, setGqModel] = useState("meta-llama/llama-4-scout-17b-16e-instruct");
  const [cfAcc, setCfAcc] = useState("");
  const [cfTok, setCfTok] = useState("");
  const [repKey, setRepKey] = useState("");
  const [repInpaint, setRepInpaint] = useState("allenhooo/lama");
  const [repRembg, setRepRembg] = useState("lucataco/remove-bg");

  const [busy, setBusy] = useState(false);
  const [testLogs, setTestLogs] = useState<Array<{ label: string; ok: boolean; detail: string }>>([]);

  useEffect(() => {
    if (!config) return;
    setGemVisionModel(config.providers.gemini.vision_model || "auto");
    setGemImageModel(config.providers.gemini.image_model || "auto");
    setGhModel(config.providers.github.model || config.catalogs.github_models[0]);
    setOrModel(config.providers.openrouter.model || config.catalogs.openrouter_models[0]);
    setGqModel(config.providers.groq.model || config.catalogs.groq_models[0]);
    setRepInpaint(config.providers.replicate.inpaint_model || "allenhooo/lama");
    setRepRembg(config.providers.replicate.rembg_model || "lucataco/remove-bg");
  }, [config]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  // Fallback light-dismiss for browsers without closedby="any"
  const handleBackdropClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dlg = dialogRef.current;
    if (!dlg || e.target !== dlg) return;
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const rect = dlg.getBoundingClientRect();
      const inside =
        rect.top <= e.clientY &&
        e.clientY <= rect.top + rect.height &&
        rect.left <= e.clientX &&
        e.clientX <= rect.left + rect.width;
      if (!inside) {
        onClose();
      }
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const gemKeys = [gemKey1.trim(), gemKey2.trim()].filter(Boolean);
      const payload: Record<string, unknown> = {
        gemini_vision_model: gemVisionModel,
        gemini_image_model: gemImageModel,
        github_models_model: ghModel,
        openrouter_model: orModel,
        groq_model: gqModel,
        replicate_inpaint_model: repInpaint.trim() || "allenhooo/lama",
        replicate_rembg_model: repRembg.trim() || "lucataco/remove-bg",
      };
      if (gemKeys.length > 0) payload.gemini_api_keys = gemKeys;
      if (ghKey.trim()) payload.github_models_key = ghKey.trim();
      if (orKey.trim()) payload.openrouter_api_key = orKey.trim();
      if (gqKey.trim()) payload.groq_api_key = gqKey.trim();
      if (cfAcc.trim()) payload.cloudflare_account_id = cfAcc.trim();
      if (cfTok.trim()) payload.cloudflare_api_token = cfTok.trim();
      if (repKey.trim()) payload.replicate_api_key = repKey.trim();

      const res = await updateConfig(payload);
      onConfigUpdated(res.config);
      setGemKey1("");
      setGemKey2("");
      setGhKey("");
      setOrKey("");
      setGqKey("");
      setCfAcc("");
      setCfTok("");
      setRepKey("");
      onNotify(res.message, "ok");
    } catch (err) {
      onNotify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleClearKeys = async () => {
    setBusy(true);
    try {
      const res = await clearSavedKeys();
      onConfigUpdated(res.config);
      onNotify(res.message, "warn");
    } catch (err) {
      onNotify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleDiscover = async () => {
    setBusy(true);
    try {
      const res = await discoverGeminiModels();
      setDiscoveredVision(res.vision_models);
      setDiscoveredImage(res.image_models);
      onNotify(
        `Tìm thấy ${res.vision_models.length} model Vision & ${res.image_models.length} model Image`,
        "ok",
      );
    } catch (err) {
      onNotify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleTestGemini = async () => {
    setBusy(true);
    try {
      const res = await testGeminiKeys();
      setTestLogs(
        res.results.map((r) => ({
          label: `Gemini Key #${r.index} (${r.masked})`,
          ok: r.ok,
          detail: r.detail,
        })),
      );
    } catch (err) {
      onNotify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleTestBackup = async (prov: "github" | "openrouter" | "groq") => {
    setBusy(true);
    try {
      const res = await testBackupKey(
        prov,
        prov === "github" ? ghKey : prov === "openrouter" ? orKey : gqKey,
        prov === "github" ? ghModel : prov === "openrouter" ? orModel : gqModel,
      );
      setTestLogs((prev) => [{ label: prov.toUpperCase(), ok: res.ok, detail: res.detail }, ...prev]);
    } catch (err) {
      onNotify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleFontUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    try {
      const res = await uploadCustomFont(f);
      if (config) {
        onConfigUpdated({
          ...config,
          catalogs: { ...config.catalogs, fonts: res.fonts },
        });
      }
      onNotify(`Đã cài đặt font "${res.font_name}"`, "ok");
    } catch (err) {
      onNotify((err as Error).message, "err");
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  };

  const visionChoices = Array.from(
    new Set(["auto", ...discoveredVision, ...(config?.catalogs.gemini_vision_defaults || ["auto"])]),
  );
  const imageChoices = Array.from(
    new Set(["auto", ...discoveredImage, ...(config?.catalogs.gemini_image_defaults || ["auto"])]),
  );

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      onClose={onClose}
      onClick={handleBackdropClick}
      aria-labelledby="settings-dialog-title"
      className="studio-dialog w-full"
    >
      <div className="flex flex-col max-h-[88dvh]">
        <div
          className="flex items-center justify-between px-5 py-3.5 border-b"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-center gap-2.5">
            <KeyRound className="w-4 h-4" style={{ color: "var(--accent-primary)" }} aria-hidden="true" />
            <h2 id="settings-dialog-title" className="text-sm font-semibold m-0">
              Cấu hình API Key, Model AI &amp; Font chữ
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Đóng hộp thoại cài đặt"
            className="p-1.5 rounded-lg hover:opacity-80 cursor-pointer"
            style={{ background: "var(--bg-elevated)", color: "var(--text-primary)" }}
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <form onSubmit={handleSave} className="studio-scroll p-5 space-y-5 text-xs">
          {/* Status summary */}
          {config && (
            <div
              className="rounded-xl p-3 border grid grid-cols-2 sm:grid-cols-3 gap-2"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            >
              <div>
                <span className="font-semibold">Gemini:</span>{" "}
                {config.providers.gemini.configured
                  ? `${config.providers.gemini.key_count} key (${config.providers.gemini.masked_keys.join(", ")})`
                  : "Chưa cấu hình"}
              </div>
              <div>
                <span className="font-semibold">GitHub:</span>{" "}
                {config.providers.github.configured ? config.providers.github.masked_key : "Chưa có"}
              </div>
              <div>
                <span className="font-semibold">OpenRouter:</span>{" "}
                {config.providers.openrouter.configured ? config.providers.openrouter.masked_key : "Chưa có"}
              </div>
              <div>
                <span className="font-semibold">Groq:</span>{" "}
                {config.providers.groq.configured ? config.providers.groq.masked_key : "Chưa có"}
              </div>
              <div>
                <span className="font-semibold">Cloudflare:</span>{" "}
                {config.providers.cloudflare.configured ? "Đã kết nối" : "Chưa có"}
              </div>
              <div>
                <span className="font-semibold">Replicate:</span>{" "}
                {config.providers.replicate.configured ? config.providers.replicate.masked_key : "Chưa có"}
              </div>
            </div>
          )}

          {/* Gemini */}
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wide" style={{ color: "var(--text-secondary)" }}>
                1. Google Gemini API (Đa Key + Tự động Fallback)
              </h3>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleDiscover}
                  className="px-2.5 py-1 rounded-md border flex items-center gap-1 cursor-pointer"
                  style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
                >
                  <RefreshCw className="w-3 h-3" aria-hidden="true" /> Quét Model
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleTestGemini}
                  className="px-2.5 py-1 rounded-md border cursor-pointer"
                  style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
                >
                  Test Gemini
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <label className="block space-y-1">
                <span>Gemini Key 1 (để trống = giữ nguyên key cũ)</span>
                <input
                  type="password"
                  value={gemKey1}
                  onChange={(e) => setGemKey1(e.target.value)}
                  placeholder="AIzaSy..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
              <label className="block space-y-1">
                <span>Gemini Key 2 (Dự phòng khi 429)</span>
                <input
                  type="password"
                  value={gemKey2}
                  onChange={(e) => setGemKey2(e.target.value)}
                  placeholder="AIzaSy..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
              <label className="block space-y-1">
                <span>Model Vision / Ra lệnh</span>
                <select
                  value={gemVisionModel}
                  onChange={(e) => setGemVisionModel(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  {visionChoices.map((m) => (
                    <option key={m} value={m}>
                      {m === "auto" ? "auto (Ưu tiên model mới nhất)" : m}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block space-y-1">
                <span>Model Xóa vật thể / Tái tạo ảnh</span>
                <select
                  value={gemImageModel}
                  onChange={(e) => setGemImageModel(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  {imageChoices.map((m) => (
                    <option key={m} value={m}>
                      {m === "auto" ? "auto (Tự chọn model ảnh)" : m}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          {/* Free Backup Providers */}
          <section className="space-y-2.5 pt-2 border-t" style={{ borderColor: "var(--border-subtle)" }}>
            <div className="flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5" style={{ color: "var(--accent-secondary)" }} aria-hidden="true" />
              <h3 className="text-xs font-semibold uppercase tracking-wide" style={{ color: "var(--text-secondary)" }}>
                2. AI Miễn phí Dự phòng &amp; Inpainting
              </h3>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <label className="block space-y-1">
                <span className="flex justify-between">
                  <span>GitHub Models PAT</span>
                  <button
                    type="button"
                    onClick={() => handleTestBackup("github")}
                    className="underline cursor-pointer"
                    style={{ color: "var(--accent-secondary)" }}
                  >
                    Test
                  </button>
                </span>
                <input
                  type="password"
                  value={ghKey}
                  onChange={(e) => setGhKey(e.target.value)}
                  placeholder="github_pat_..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
              <label className="block space-y-1">
                <span>Model GitHub</span>
                <select
                  value={ghModel}
                  onChange={(e) => setGhModel(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  {(config?.catalogs.github_models || ["openai/gpt-4o"]).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="flex justify-between">
                  <span>OpenRouter API Key (:free)</span>
                  <button
                    type="button"
                    onClick={() => handleTestBackup("openrouter")}
                    className="underline cursor-pointer"
                    style={{ color: "var(--accent-secondary)" }}
                  >
                    Test
                  </button>
                </span>
                <input
                  type="password"
                  value={orKey}
                  onChange={(e) => setOrKey(e.target.value)}
                  placeholder="sk-or-v1-..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
              <label className="block space-y-1">
                <span>Model OpenRouter</span>
                <select
                  value={orModel}
                  onChange={(e) => setOrModel(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  {(config?.catalogs.openrouter_models || ["qwen/qwen2.5-vl-72b-instruct:free"]).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span>Groq API Key (tùy chọn)</span>
                <input
                  type="password"
                  value={gqKey}
                  onChange={(e) => setGqKey(e.target.value)}
                  placeholder="gsk_..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
              <label className="block space-y-1">
                <span>Replicate API Key (tùy chọn)</span>
                <input
                  type="password"
                  value={repKey}
                  onChange={(e) => setRepKey(e.target.value)}
                  placeholder="r8_..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>

              <label className="block space-y-1">
                <span>Cloudflare Account ID</span>
                <input
                  type="text"
                  value={cfAcc}
                  onChange={(e) => setCfAcc(e.target.value)}
                  placeholder="32 hex chars"
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
              <label className="block space-y-1">
                <span>Cloudflare Workers AI Token</span>
                <input
                  type="password"
                  value={cfTok}
                  onChange={(e) => setCfTok(e.target.value)}
                  placeholder="Token..."
                  className="w-full px-2.5 py-1.5 rounded-lg border mono-code"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
              </label>
            </div>
          </section>

          {/* Custom Font Upload */}
          <section className="space-y-2 pt-2 border-t" style={{ borderColor: "var(--border-subtle)" }}>
            <h3 className="text-xs font-semibold uppercase tracking-wide" style={{ color: "var(--text-secondary)" }}>
              3. Cài đặt Font chữ riêng (.ttf / .otf)
            </h3>
            <label
              className="flex items-center justify-center gap-2 p-3 rounded-xl border border-dashed cursor-pointer"
              style={{ borderColor: "var(--border-strong)", background: "var(--bg-elevated)" }}
            >
              <Upload className="w-4 h-4" aria-hidden="true" />
              <span>Chọn file .ttf / .otf để cài thêm vào studio ({config?.catalogs.fonts.length || 0} font sẵn có)</span>
              <input type="file" accept=".ttf,.otf,.ttc" className="sr-only" onChange={handleFontUpload} />
            </label>
          </section>

          {testLogs.length > 0 && (
            <div
              className="rounded-xl p-3 border space-y-1.5"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            >
              {testLogs.map((item, idx) => (
                <div key={idx} className="flex items-start gap-2">
                  {item.ok ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0" style={{ color: "var(--status-ok)" }} aria-hidden="true" />
                  ) : (
                    <XCircle className="w-4 h-4 shrink-0" style={{ color: "var(--status-danger)" }} aria-hidden="true" />
                  )}
                  <div>
                    <span className="font-semibold">{item.label}:</span> {item.detail}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div
            className="flex items-center justify-between pt-3 border-t"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <button
              type="button"
              disabled={busy}
              onClick={handleClearKeys}
              className="px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ borderColor: "var(--status-danger)", color: "var(--status-danger)" }}
            >
              <Trash2 className="w-3.5 h-3.5" aria-hidden="true" /> Xóa Key cục bộ
            </button>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={onClose}
                className="px-3.5 py-1.5 rounded-lg border cursor-pointer"
                style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
              >
                Đóng
              </button>
              <button
                type="submit"
                disabled={busy}
                className="px-4 py-1.5 rounded-lg font-semibold cursor-pointer"
                style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              >
                {busy ? "Đang lưu..." : "Lưu cấu hình"}
              </button>
            </div>
          </div>
        </form>
      </div>
    </dialog>
  );
};
