// 处理：左边是步骤列表（就是原来的步骤图，竖着排），点一步，右边是这一步的设置、状态和上次的日志。改了自动保存。
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { api } from "../api";
import { ModelPicker } from "../components/ModelPicker";
import { RegionEditor, type Region } from "../components/RegionEditor";
import { REDO_STAGES, RunBar } from "../components/RunBar";
import { SeriesPicker } from "../components/SeriesPicker";
import { SaveChip, templateChange, useDoc, useDraft, useUnsaved, type ConfigDoc } from "../doc";
import { showVal, stepOf } from "../settingLabels";
import { useStore } from "../store";
import type { Cfg, Change, ModelOption, Provider, StageStatus } from "../types";
import { briefError, deepGet, langName, pct, setIn, STAGE_LBL } from "../util";

const STATUS_LBL: Record<string, string> = { pending: "待执行", done: "可复用", cached: "复用", stale: "要重做", missing: "未运行", running: "运行中",
  failed: "失败", waiting: "等外部翻译", cancelled: "已取消", off: "关", empty: "没有内容" };
const DOT: Record<string, string> = { done: "done", cached: "done", stale: "stale", missing: "stale", pending: "stale", running: "run", failed: "fail",
  waiting: "stale", cancelled: "stale", off: "off", empty: "off" };
const SEP_LBL: Record<string, string> = { auto: "自动", on: "开", off: "关", hybrid: "双轨自适应" };
const SEP_MODEL_LBL: Record<string, string> = {
  kim_vocal_2: "Kim_Vocal_2（轻量快速 · 64 MB）",
  mel_band_roformer: "Mel-Band RoFormer（高精 · CUDA / MLX）",
};
const ALIGN_ENGINE_LBL: Record<string, string> = {
  auto: "自动（Qwen3 为主，低置信/小语种回退 MMS）",
  qwen3: "Qwen3-ForcedAligner 0.6B（纯 Qwen3 · 913 MB）",
  mms: "MMS-300M CTC（轻量旧版 · 300 MB）",
};
const SEGMENT_MODE_LBL: Record<string, string> = {
  auto: "自动（SaT-3L-SM 神经断句 + 文节 DP）",
  sbd: "强制 SaT-3L-SM + 文节 DP（143 MB ONNX）",
  rules: "仅规则 + 文节 DP（离线轻量）",
  off: "关闭（保留接口原始分段）",
};
const ASR_API_KINDS = {
  transcribe: { label: "转写接口", model: "gpt-transcribe", desc: "OpenAI / OpenRouter 兼容的 /v1/audio/transcriptions。OpenRouter 上推荐填 microsoft/mai-transcribe-2.5（自动启用 Azure 说话人分离、术语表 phraseList 偏置、clean/verbatim 风格与 -40ms 开口补偿），也支持 whisper-1 / voxtral 等" },
  gemini: { label: "多模态大模型", model: "gemini-2.5-flash", desc: "Gemini 等能听音频的大模型（chat/completions + 音频），按句给时间，可配合本机 Qwen3 强制对齐或 MAI-2.5 借时间。会带上「资料」里的节目说明，和术语表里手动加的、导入的名字（汉字和读音），人名能写对，例如八犬伝的「四白（よしろ）」；自动整理的术语不带" },
  elevenlabs: { label: "ElevenLabs Scribe", model: "scribe_v2", desc: "ElevenLabs Speech-to-Text（scribe_v2 / scribe_v3）：原生逐词时间戳、说话人分离、音频事件过滤与 keyterms 术语表偏置（v2 最多 100 词、v3 最多 1000 词）；接口地址默认 https://api.elevenlabs.io/v1，按 7 分钟切块避开 8 分钟服务端接缝漂移" },
  moss: { label: "MOSS Pro", model: "moss-transcribe-diarize", desc: "MOSS-Transcribe-Diarize（OpenAI 兼容接口）：端到端联合转写与说话人分离（[S01] 编号），带跨语种幻觉自检重转；常规短段保留原生段级时间戳，超长段（>7s）可按需用本机强制对齐细拆字幕行" },
};
const LLM_MODE: Record<string, string> = { auto: "自动", api: "调接口", export: "导出任务文件", off: "不翻译" };

type StepId = "basic" | "subs" | "asr" | "ocr" | "ocr_refine" | "align" | "fuse" | "organize" | "translate";
const VALID_STEPS: StepId[] = ["basic", "subs", "asr", "ocr", "ocr_refine", "align", "fuse", "organize", "translate"];
const GROUPS: { title: string; sub?: string; steps: StepId[] }[] = [
  { title: "开始", steps: ["basic"] },
  { title: "来源", sub: "识别出原文", steps: ["subs", "asr", "ocr", "ocr_refine"] },
  { title: "合成", sub: "合成一份字幕", steps: ["align", "fuse", "organize", "translate"] },
];
const STEP_NAME: Record<StepId, string> = { ...STAGE_LBL, basic: "语言与作品" } as Record<StepId, string>;
// 每一步开关的是哪个设置（开 / 关两个值）
const TOGGLE: Partial<Record<StepId, [string, unknown, unknown]>> = {
  subs: ["subs.enabled", true, false], asr: ["asr.enabled", true, false], ocr: ["ocr.enabled", true, false], ocr_refine: ["ocr.refine", "vlm", "none"],
};

type ModelCache = Record<string, { loading?: boolean; loaded?: boolean; error?: string; models: ModelOption[] }>;
const DEFAULT_EFFORTS = ["low", "medium", "high", "xhigh"];
const AGY_SUFFIX_RE = /-(low|medium|high|xhigh|max)$/i;

function resolveAgyModel(model: string, effort: string, models?: ModelOption[]) {
  if (!model) return { actual: "", overridden: false, missing: false };
  const availIds = new Set((models ?? []).map((m) => m.id));
  const eff = effort.trim().toLowerCase();
  if (eff) {
    const base = model.replace(AGY_SUFFIX_RE, "");
    const cand = `${base}-${eff}`;
    if (availIds.size > 0) {
      if (availIds.has(cand)) return { actual: cand, overridden: cand !== model && AGY_SUFFIX_RE.test(model), missing: false };
      return { actual: model, overridden: false, missing: true };
    }
    return { actual: cand, overridden: cand !== model && AGY_SUFFIX_RE.test(model), missing: false };
  }
  if (availIds.size > 0 && !availIds.has(model)) {
    const pref = `${model}-`;
    for (const suf of ["medium", "high", "low"]) {
      if (availIds.has(pref + suf)) return { actual: pref + suf, overridden: false, missing: false };
    }
    const first = [...availIds].sort().find((id) => id.startsWith(pref));
    if (first) return { actual: first, overridden: false, missing: false };
  }
  return { actual: model, overridden: false, missing: false };
}

function EffortField({
  value,
  onChange,
  kind,
  effectiveModel,
  models,
  tip,
}: {
  value: string;
  onChange: (v: string) => void;
  kind?: string;
  effectiveModel?: string;
  models?: ModelOption[];
  tip?: string;
}) {
  const listId = useId();
  const base = (effectiveModel ?? "").replace(AGY_SUFFIX_RE, "");
  const matched = models?.find((m) => m.id === effectiveModel)
    ?? (base ? models?.find((m) => m.id.replace(AGY_SUFFIX_RE, "") === base && (m.efforts?.length ?? 0) > 0) : undefined);
  const opts = matched?.efforts?.length ? matched.efforts : DEFAULT_EFFORTS;
  const preview = kind === "agy" && effectiveModel ? resolveAgyModel(effectiveModel, value, models) : null;
  return (
    <div className="row">
      <input
        className="inp"
        list={listId}
        style={{ maxWidth: 160 }}
        placeholder="不设（默认）"
        value={value}
        onChange={(e) => onChange(e.target.value.trim())}
      />
      <datalist id={listId}>{opts.map((x) => <option key={x} value={x} />)}</datalist>
      {value && <button type="button" className="btn sm ghost" title="清空思考程度（改回默认）" onClick={() => onChange("")}>×</button>}
      {tip && <Tip text={tip} />}
      {preview && (
        preview.missing
          ? <span className="hint" style={{ color: "var(--warn)" }}>该模型无 {value} 档，将回退到 {preview.actual || effectiveModel}</span>
          : value
            ? <span className="hint">实际调用：<code>{preview.actual}</code>{preview.overridden ? "（已覆盖模型后缀）" : ""}</span>
            : <span className="hint">留空 = 按模型自带档位（<code>{preview.actual}</code>）</span>
      )}
    </div>
  );
}

export function ProcessPage({ onTab }: { onTab: (t: "review" | "output" | "notes") => void }) {
  const s = useStore();
  const doc = useDoc();
  // 草稿就是这一份设置；保存时只把改过的项写回去（别的页面同时改了别的项也不会被冲掉）
  const touched = useRef(new Set<string>());
  const { v: draft, update, state } = useDraft<Cfg>(doc, (d) => structuredClone(d.raw),
    (raw, v) => [...touched.current].reduce((out, p) => setIn(out, p, deepGet(v, p)), raw));
  const [step, setStep] = useState<StepId>(() => {
    const saved = localStorage.getItem("nyasub.step") as StepId;
    return VALID_STEPS.includes(saved) ? saved : "basic";
  });
  const [modelLists, setModelLists] = useState<ModelCache>({});
  useEffect(() => { localStorage.setItem("nyasub.step", step); }, [step]);
  const episode = doc?.kind === "episode";

  const status = useMemo(() => {
    const m: Record<string, StageStatus> = {};
    for (const p of s.summary?.plan ?? []) m[p.stage] = p.status;
    m.render = s.summary?.render?.status ?? "missing";
    const live = Object.fromEntries(Object.entries(s.live).filter(([k, v]) => !((m[k] === "off" || m[k] === "empty") && v !== "failed")));
    return { ...m, ...live };
  }, [s.summary, s.live]);
  if (!doc || !draft) return <div className="empty">加载中…</div>;
  const eff = doc.effective;
  const rawVal = (path: string) => deepGet(draft, path);
  const val = (path: string) => deepGet(draft, path) ?? deepGet(eff, path);
  const set = (path: string, value: unknown) => { touched.current.add(path); update((d) => setIn(d, path, value)); };
  const setMany = (entries: Record<string, unknown>) => {
    for (const k of Object.keys(entries)) touched.current.add(k);
    update((d) => Object.entries(entries).reduce((acc, [k, v]) => setIn(acc, k, v), d));
  };
  const modelKey = (p?: Provider, legacyBase = "") =>
    p ? `${p.name}|${p.kind ?? "openai"}|${p.base_url}|${p.command ?? ""}` : (legacyBase ? `__legacy__|${legacyBase}` : "__none__");
  const fetchModels = async (p?: Provider, legacyBase = "", blockReason = "") => {
    const k = modelKey(p, legacyBase);
    setModelLists((m) => ({ ...m, [k]: { ...(m[k] ?? { models: [] }), loading: true, error: "" } }));
    if (blockReason) {
      setModelLists((m) => ({ ...m, [k]: { loading: false, loaded: true, error: blockReason, models: [] } }));
      return;
    }
    if (!p && !legacyBase) {
      setModelLists((m) => ({ ...m, [k]: { loading: false, loaded: true, error: "请先在「设置」中添加可用接口", models: [] } }));
      return;
    }
    try {
      const pk = p?.kind ?? "openai";
      const r = await api.providerModels(p
        ? (pk === "agy" || pk === "codex"
          ? { name: p.name, kind: pk, command: p.command ?? "" }
          : { name: p.name, kind: "openai", base_url: p.base_url, api_key_env: p.api_key_env ?? "" })
        : { kind: "openai", base_url: legacyBase });
      setModelLists((m) => ({
        ...m,
        [k]: { loading: false, loaded: true, error: r.ok ? "" : (r.error || "读取失败"), models: r.models ?? [] },
      }));
    } catch (e) {
      setModelLists((m) => ({ ...m, [k]: { ...(m[k] ?? { models: [] }), loading: false, loaded: true, error: (e as Error).message } }));
    }
  };
  const seconds = (st: string) => (st in s.liveSec ? s.liveSec[st] : ["pending", "running"].includes(status[st]) ? null
    : s.summary?.plan.find((p) => p.stage === st)?.seconds);
  const note = (st: string) => (st === "render" ? s.summary?.render?.note : s.summary?.plan.find((p) => p.stage === st)?.note);
  const stepStatus = (id: StepId): string => (id === "basic" ? "" : status[id] ?? "missing");
  const changes = doc.template?.changes ?? [];
  const diffs = (id: StepId) => changes.filter((c) => stepOf(c.keys) === id);
  const ctx: StepCtx = { doc, val, rawVal, set, setMany, modelLists, modelKey, fetchModels, episode, onTab, status: stepStatus, note, seconds, diffs };

  return (
    <div className="page"><div className="wide">
      {episode && (
        <div className="card proc-runbar">
          <span className={`dot ${s.running ? "run" : (s.summary?.plan ?? []).some((p) => !["done", "off", "empty"].includes(p.status)) ? "stale" : "done"}`} />
          <b style={{ fontSize: 13.5 }}>{s.running ? "处理流水线运行中" : "处理流水线"}</b>
          <span className="sp" />
          <RunBar />
        </div>
      )}
      <div className="md">
        <div className="steps">
          <div className="row" style={{ padding: "2px 6px 4px" }}><span className="grp" style={{ padding: 0 }}>步骤</span><span className="sp" /><SaveChip state={state} /></div>
          {GROUPS.map((g) => (
            <div key={g.title}>
              <div className="grp">{g.title}{g.sub && <span className="dim"> · {g.sub}</span>}</div>
              {g.steps.map((id) => <StepRow key={id} id={id} ctx={ctx} sel={step === id} onClick={() => setStep(id)} />)}
            </div>
          ))}
          <div className="steps-out-link" onClick={() => onTab("output")}>
            <div className="nm">
              <b>输出与注音设置</b>
              <small>{outputLinkSummary(val)}</small>
            </div>
            <span className="link">去「输出」→</span>
          </div>
        </div>
        <div className="detail">
          <StepDetail id={step} ctx={ctx} />
        </div>
      </div>
    </div></div>
  );
}

interface StepCtx {
  doc: ConfigDoc;
  val: (p: string) => unknown;
  rawVal: (p: string) => unknown;
  set: (p: string, v: unknown) => void;
  setMany: (entries: Record<string, unknown>) => void;
  modelLists: ModelCache;
  modelKey: (p?: Provider, legacyBase?: string) => string;
  fetchModels: (p?: Provider, legacyBase?: string, blockReason?: string) => Promise<void>;
  episode: boolean;
  onTab: (t: "review" | "output" | "notes") => void;
  status: (id: StepId) => string;
  note: (st: string) => string | undefined;
  seconds: (st: string) => number | null | undefined;
  diffs: (id: StepId) => Change[];   // 这一步里和模板不一样的项
}

/** 设置项的标签：和模板不一样时标紫，旁边一个 ↺ 只把这一项恢复成模板的值 */
function Lbl({ ctx, k, children }: { ctx: StepCtx; k: string | string[]; children: ReactNode }) {
  const unsaved = useUnsaved();
  const ch = (Array.isArray(k) ? k : [k]).map((p) => templateChange(ctx.doc, p.split("."))).filter(Boolean) as Change[];
  if (!ch.length || !ctx.episode) return <span className="lbl">{children}</span>;
  return (
    <span className="lbl mod" title={`和模板不一样，模板里是：${ch.map((c) => showVal(c.after)).join(" / ")}`}>
      {children}
      <button className="rv" disabled={unsaved} title={`恢复成模板的值：${ch.map((c) => showVal(c.after)).join(" / ")}`}
              onClick={() => ctx.doc.applyTemplate?.(ch.map((c) => c.keys), "episode")}>↺</button>
    </span>
  );
}

function summary(id: StepId, val: (p: string) => unknown, langs: { code: string; name: string }[]): string {
  const ln = (c: string) => (c === "auto" ? "自动判断" : langName(c, langs));
  switch (id) {
    case "basic": return `${ln(String(val("project.source") ?? "auto"))} → ${((val("project.targets") as string[]) ?? []).map(ln).join("、") || "—"}${val("project.series") ? ` · ${val("project.series")}` : ""}`;
    case "subs": return val("subs.path") ? `指定：${String(val("subs.path")).split(/[\\/]/).pop()}` : "自动找同名 / 内封字幕";
    case "asr": return val("asr.backend") === "api" ? `云端 · ${String(val("asr.api_model") || "默认模型")}` : `本机 · ${String(val("asr.model"))} · 人声分离${SEP_LBL[String(val("asr.separate") ?? "auto")]}`;
    case "ocr": return `${String(val("ocr.fps"))} 帧/秒 · ${((val("ocr.regions") as unknown[]) ?? []).length} 个区域`;
    case "ocr_refine": return val("ocr.refine") === "vlm" ? (val("ocr.refine_mode") === "crop" ? "看本地截图逐处确认" : "看整帧画面逐处确认") : "关 · 用视觉大模型逐处确认";
    case "align": return "按语音校准字幕时间";
    case "fuse": return "几路结果合成一份";
    case "organize": return `合并来源、分类、丢杂字 · 只出原文${val("subs.skip_sound_annotations") ? " · 跳过声音说明" : ""}`;
    case "translate": {
      const effort = String(val("llm.reasoning_effort") ?? "");
      const how = `${val("llm.grouped") ? " · 分组翻" : ""}${effort ? ` · 思考 ${effort}` : ""}`;
      return `${LLM_MODE[String(val("llm.mode") ?? "auto")]}${how}${val("llm.frames") ? " · 附画面" : ""}${val("llm.listen_audio") ? " · 听原声" : ""}`;
    }
  }
}

function outputLinkSummary(val: (p: string) => unknown): string {
  const files = ((val("render.profiles") as { enabled?: boolean }[]) ?? []).filter((p) => p.enabled !== false).length;
  const lays = (val("render.layouts") as Record<string, { layers?: { annotate?: { kind: string } }[] }>) ?? {};
  const ann = Object.values(lays).flatMap((l) => l.layers ?? []).filter((l) => l.annotate && l.annotate.kind !== "none").length;
  const m = String(val("render.video.mode") ?? "off");
  const v = m === "mux" ? " · 自动封装 MKV" : m === "burn" ? " · 自动压制硬字幕" : "";
  return `${files} 个字幕文件${ann ? ` · ${ann} 层注音` : ""}${v}`;
}

function StepRow({ id, ctx, sel, onClick }: { id: StepId; ctx: StepCtx; sel: boolean; onClick: () => void }) {
  const s = useStore();
  const st = ctx.status(id);
  const tg = TOGGLE[id];
  const on = tg ? ctx.val(tg[0]) === tg[1] : undefined;
  const redo = REDO_STAGES.includes(id) && (s.runOpts.redo.includes("all") || s.runOpts.redo.includes(id));
  const p = st === "running" ? s.stageProg[id] : undefined;
  const sec = ctx.seconds(id);
  return (
    <div className={`step${sel ? " sel" : ""}${on === false ? " offs" : ""}`} onClick={onClick}>
      <span className={`dot ${ctx.episode && st ? DOT[st] ?? "na" : "na"}`} />
      <div className="nm">
        <b>{STEP_NAME[id]}{redo && <span className="chip mini warn" title="下次运行一定重做">↻</span>}
          {ctx.episode && ctx.diffs(id).length > 0 && <span className="moddot" title={`和模板不一样：${ctx.diffs(id).length} 项`}>●</span>}</b>
        <small>{p && p.total > 0 ? `${p.label || "运行中"} ${pct(p)}%` : summary(id, ctx.val, s.langs)}</small>
      </div>
      {tg ? <button className={`sw${on ? " on" : ""}`} title={on ? "开（点一下关掉）" : "关（点一下打开）"} onClick={(e) => { e.stopPropagation(); ctx.set(tg[0], on ? tg[2] : tg[1]); }} />
        : ctx.episode && st ? <span className="dim st-lbl">{st === "done" && sec ? `${sec}s` : STATUS_LBL[st] ?? ""}</span> : null}
    </div>
  );
}

// ---------------- 每一步 ----------------
function StepDetail({ id, ctx }: { id: StepId; ctx: StepCtx }) {
  const body: Record<StepId, () => ReactNode> = {
    basic: () => <BasicStep ctx={ctx} />, subs: () => <SubsStep ctx={ctx} />, asr: () => <AsrStep ctx={ctx} />, ocr: () => <OcrStep ctx={ctx} />,
    ocr_refine: () => <RefineStep ctx={ctx} />, align: () => <Plain text="按语音识别的时间校准自带字幕的时间（广播字幕常整体偏移 1~2 秒）。没有可调的设置。" />,
    fuse: () => <><Plain text="把字幕、语音、画面字三路结果按时间合成一份：去重、分出台词和说明、补上字幕漏掉的话。没有可调的设置。" />{ctx.episode && <FuseStats />}</>,
    organize: () => <OrganizeStep ctx={ctx} />, translate: () => <TranslateStep ctx={ctx} />,
  };
  return (
    <div className="col">
      <StepHead id={id} ctx={ctx} />
      {body[id]()}
      {ctx.episode && id !== "basic" && <LastRun stage={id} ctx={ctx} />}
    </div>
  );
}

function StepHead({ id, ctx }: { id: StepId; ctx: StepCtx }) {
  const s = useStore();
  const st = ctx.status(id);
  const note = ctx.note(id);
  const canRedo = REDO_STAGES.includes(id) && st !== "off";
  const all = s.runOpts.redo.includes("all");
  const redo = canRedo && (all || s.runOpts.redo.includes(id));
  const tg = TOGGLE[id];
  const unsaved = useUnsaved();
  const diffs = ctx.episode ? ctx.diffs(id) : [];
  return (
    <div className="dh">
      <h2>{STEP_NAME[id]}</h2>
      {ctx.episode && st && <span className={`chip ${DOT[st] === "done" ? "ok" : DOT[st] === "fail" ? "bad" : DOT[st] === "stale" ? "warn" : ""}`}>{STATUS_LBL[st] ?? st}</span>}
      {ctx.episode && note && <span className="hint">{note}</span>}
      <span className="sp" />
      {diffs.length > 0 && <button className="btn sm tplb" disabled={unsaved} title={`这一步有 ${diffs.length} 项和模板不一样，全部恢复成模板的值（先备份）`}
                                   onClick={() => ctx.doc.applyTemplate?.(diffs.map((c) => c.keys), "episode")}>↺ 这一步恢复成模板</button>}
      {tg && <label className="row dim"><button className={`sw${ctx.val(tg[0]) === tg[1] ? " on" : ""}`} onClick={() => ctx.set(tg[0], ctx.val(tg[0]) === tg[1] ? tg[2] : tg[1])} />{ctx.val(tg[0]) === tg[1] ? "开" : "关"}</label>}
      {ctx.episode && canRedo && !s.running && (
        <button className={`btn sm${redo ? " warn" : ""}`} title={redo ? "已勾选：下次运行一定重做这一步（再点取消）" : "下次运行一定重做这一步（平时不用：改了设置会自动重做）"}
                onClick={() => s.setRunOpts((o) => ({ ...o, redo: all ? REDO_STAGES.filter((x) => x !== id) : redo ? o.redo.filter((x) => x !== id) : [...o.redo, id] }))}>
          ↻ {redo ? "下次会重做" : "下次重做这一步"}</button>
      )}
    </div>
  );
}

function Plain({ text }: { text: string }) {
  return <div className="card"><div className="hint">{text}</div></div>;
}

function Adv({ children }: { children: ReactNode }) {
  return <details className="adv"><summary>高级</summary>{children}</details>;
}

function Tip({ text }: { text: string }) {
  return <span className="tip" title={text}>ⓘ</span>;
}

function Seg({ value, options, onChange }: { value: string; options: [string, string][]; onChange: (v: string) => void }) {
  return <div className="seg">{options.map(([v, l]) => <button key={v} className={value === v ? "on" : ""} onClick={() => onChange(v)}>{l}</button>)}</div>;
}

function BasicStep({ ctx }: { ctx: StepCtx }) {
  const s = useStore();
  const { val, set } = ctx;
  const m = s.summary?.meta;
  const targets = (val("project.targets") as string[]) ?? [];
  return (
    <div className="card">
      <div className="kv">
        <Lbl ctx={ctx} k="project.source">源语言</Lbl>
        <select className="inp" style={{ maxWidth: 220 }} value={String(val("project.source"))} onChange={(e) => set("project.source", e.target.value)}>
          <option value="auto">自动判断</option>{s.langs.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
        </select>
        <Lbl ctx={ctx} k="project.targets">翻译成</Lbl>
        <div className="row wrap">
          {s.langs.map((l) => {
            const on = targets.includes(l.code);
            return <span key={l.code} className={`chip ${on ? "acc" : ""}`} style={{ cursor: "pointer" }} title={on && targets[0] === l.code ? "第一个目标语言：融合和翻译以它为准" : ""}
                         onClick={() => set("project.targets", on ? targets.filter((t) => t !== l.code) : [...targets, l.code])}>
              {on && targets.length > 1 ? `${targets.indexOf(l.code) + 1}. ` : ""}{l.name}</span>;
          })}
        </div>
        <Lbl ctx={ctx} k="project.content_kind">节目类型</Lbl>
        <div className="row wrap">
          <select className="inp" style={{ maxWidth: 220 }} value={String(val("project.content_kind") ?? "auto")} onChange={(e) => set("project.content_kind", e.target.value)}>
            <option value="auto">自动</option>
            <option value="anime">动画</option>
            <option value="drama">电视剧 / 电影</option>
            <option value="documentary">纪录片</option>
            <option value="variety">综艺 / 单元剧</option>
          </select>
          <span className="hint">决定独白/旁白倾向与自动术语是否回写作品表（纪录片/综艺默认仅存单集）</span>
        </div>
        <Lbl ctx={ctx} k="project.glossary_sync">自动术语</Lbl>
        <div className="row wrap">
          <select className="inp" style={{ maxWidth: 220 }} value={String(val("project.glossary_sync") ?? "auto")} onChange={(e) => set("project.glossary_sync", e.target.value)}>
            <option value="auto">按节目类型自动</option>
            <option value="series">同步到作品共享表</option>
            <option value="episode">仅存本集（不污染作品表）</option>
          </select>
        </div>
        {ctx.episode && (<>
          <span className="lbl">所属作品</span>
          <div className="row"><div style={{ maxWidth: 320, flex: 1 }}><SeriesPicker value={String(val("project.series") ?? "")} onChange={(v) => set("project.series", v)} /></div>
            <span className="hint">同一作品的各集共用术语表、读音词典</span></div>
          <span className="lbl">视频</span>
          <div className="muted" style={{ wordBreak: "break-all" }}>{s.summary?.video}{m ? ` · ${m.video ? `${m.video.width}×${m.video.height} · ` : "纯音频 · "}${Math.floor(m.duration / 60)} 分 ${Math.round(m.duration % 60)} 秒` : ""}</div>
        </>)}
      </div>
    </div>
  );
}

function SubsStep({ ctx }: { ctx: StepCtx }) {
  const { val, set } = ctx;
  return (
    <div className="card">
      <div className="kv">
        <span className="lbl">用哪条字幕</span>
        <input className="inp" placeholder="空 = 自动找同名外挂字幕 / 内封字幕；也可以写字幕文件的路径" value={String(val("subs.path") ?? "")} onChange={(e) => set("subs.path", e.target.value)} />
        <span /><span className="hint">最可信的来源：有字幕时以它为准，语音和画面字用来补漏、对时间。来自电视广播时还能输出“广播字幕原样”（在「输出」里）。</span>
      </div>
    </div>
  );
}

const providerOpt = (p: Provider, vision = false) => {
  const tag = p.kind === "agy" ? " [agy]" : p.kind === "codex" ? " [codex]" : "";
  const m = vision ? (p.vision_model || p.model) : p.model;
  return `${p.name}${tag}${m ? ` · ${m}` : ""}`;
};

const ASR_SCENARIO_PRESETS: {
  id: string;
  label: string;
  tag: string;
  desc: string;
  patch: Record<string, unknown>;
  match: (val: (p: string) => unknown) => boolean;
}[] = [
  {
    id: "hq_cloud_refine",
    label: "高精度云端精校",
    tag: "推荐",
    desc: "MAI-Transcribe-2.5 精准时间轴 + Mel-Band RoFormer 双轨人声分离 + SaT 神经断句 + Gemini 锚点精校 + Silero VAD 空窗召回 + CAM++ 跨块声纹与角色名推断",
    patch: {
      "asr.backend": "api",
      "asr.api_kind": "transcribe",
      "asr.api_model": "microsoft/mai-transcribe-2.5",
      "asr.api_diarize": true,
      "asr.segment_mode": "auto",
      "asr.separate": "hybrid",
      "asr.separate_model": "mel_band_roformer",
      "asr.api_refine": true,
      "asr.gap_recall": true,
      "asr.gap_recall_vad": true,
      "asr.diarize": "auto",
      "asr.speaker_names": true,
    },
    match: (v) => v("asr.backend") === "api" && v("asr.api_kind") === "transcribe" && Boolean(v("asr.api_refine")) && Boolean(v("asr.gap_recall")) && v("asr.diarize") === "auto",
  },
  {
    id: "gemini_qwen3",
    label: "Gemini + Qwen3 直听",
    tag: "多模态",
    desc: "Gemini 直接听音（含专名/剧情上下文）+ 本机 Qwen3-ForcedAligner 0.6B 卡准时间轴 + Mel-Band RoFormer 双轨 + 空窗召回 + CAM++ 声纹与角色名",
    patch: {
      "asr.backend": "api",
      "asr.api_kind": "gemini",
      "asr.api_timing_provider": "forced_align",
      "asr.align_engine": "auto",
      "asr.separate": "hybrid",
      "asr.separate_model": "mel_band_roformer",
      "asr.api_refine": false,
      "asr.gap_recall": true,
      "asr.gap_recall_vad": true,
      "asr.diarize": "auto",
      "asr.speaker_names": true,
    },
    match: (v) => v("asr.backend") === "api" && v("asr.api_kind") === "gemini" && v("asr.api_timing_provider") === "forced_align" && v("asr.diarize") === "auto",
  },
  {
    id: "fast_cloud",
    label: "高速云端转写",
    tag: "省时",
    desc: "MAI-Transcribe-2.5 + Kim_Vocal_2 轻量人声分离 + SaT 断句 + 云端说话人分离；关闭二轮精校与空窗召回，速度最快、花费最低",
    patch: {
      "asr.backend": "api",
      "asr.api_kind": "transcribe",
      "asr.api_model": "microsoft/mai-transcribe-2.5",
      "asr.api_diarize": true,
      "asr.segment_mode": "auto",
      "asr.separate": "auto",
      "asr.separate_model": "kim_vocal_2",
      "asr.api_refine": false,
      "asr.gap_recall": false,
      "asr.diarize": "off",
      "asr.speaker_names": false,
    },
    match: (v) => v("asr.backend") === "api" && v("asr.api_kind") === "transcribe" && !v("asr.api_refine") && !v("asr.gap_recall") && v("asr.diarize") === "off",
  },
  {
    id: "local_offline",
    label: "本机全离线",
    tag: "免费",
    desc: "本机 Whisper（macOS 自动 MLX / 其余 faster-whisper）+ Kim_Vocal_2 + SaT 断句 + CAM++ 离线声纹分离，零云端 API 费用",
    patch: {
      "asr.backend": "local",
      "asr.separate": "auto",
      "asr.separate_model": "kim_vocal_2",
      "asr.segment_mode": "sbd",
      "asr.api_refine": false,
      "asr.gap_recall": false,
      "asr.diarize": "auto",
      "asr.speaker_names": false,
    },
    match: (v) => v("asr.backend") === "local" && !v("asr.api_refine") && !v("asr.gap_recall") && v("asr.diarize") === "auto",
  },
];

function AsrStep({ ctx }: { ctx: StepCtx }) {
  const s = useStore();
  const { val, set, setMany, doc, modelLists, modelKey, fetchModels } = ctx;
  const [models, setModels] = useState<{ id: string; label: string; desc: string }[]>([]);
  const [gpu, setGpu] = useState<{ platform?: string; asr_mlx?: boolean; asr_cuda?: boolean } | null>(null);
  useEffect(() => {
    api.asrModels().then(setModels).catch(() => {});
    api.components().then((r) => setGpu(r.gpu)).catch(() => {});
  }, []);
  const isMac = gpu?.platform === "darwin";
  const hasMlx = Boolean(gpu?.asr_mlx);
  const localEngine = String(val("asr.local_engine") ?? "auto");
  const localEngineLabel = isMac && hasMlx
    ? (localEngine === "faster-whisper" ? "faster-whisper（CPU）" : "MLX-Whisper（Metal GPU）")
    : isMac ? "faster-whisper（CPU）" : "faster-whisper";
  const localTimingOption = isMac && hasMlx
    ? `本机 Whisper（${localEngine === "faster-whisper" ? "faster-whisper CPU" : "MLX GPU"} · 免费逐字时间）`
    : isMac ? "本机 faster-whisper（免费 · CPU 逐字时间）" : "本机 faster-whisper（免费 · 借 GPU 逐字时间）";
  const localBackendHint = isMac && hasMlx
    ? "Apple Silicon MLX-Whisper（Metal GPU）或 faster-whisper（CPU），免费"
    : isMac ? "faster-whisper（CPU int8），免费；安装 nyasub[mlx] 可启用 GPU" : "faster-whisper，免费，要显卡才快";
  const backend = String(val("asr.backend") ?? "local");
  const kind = (String(val("asr.api_kind") ?? "transcribe") in ASR_API_KINDS ? String(val("asr.api_kind") ?? "transcribe") : "transcribe") as keyof typeof ASR_API_KINDS;
  const allProviders = (deepGet(doc.effective, "llm.providers") as Provider[] | undefined) ?? [];
  const providers = allProviders.filter((p) => !p.kind || p.kind === "openai" || p.kind === "agy");
  const translateName = String(deepGet(doc.effective, "llm.translate") ?? "");
  const asrProviderName = String(val("asr.api_provider") ?? "").trim() || String(deepGet(doc.effective, "llm.asr") ?? "").trim() || translateName;
  const asrProvider = allProviders.find((p) => p.name === asrProviderName);
  const asrKind = asrProvider?.kind ?? "openai";
  const legacyBase = String(deepGet(doc.effective, "llm.base_url") ?? "");
  const cacheKey = modelKey(asrProvider, legacyBase);
  const apiFetched = modelLists[cacheKey];
  const onFetch = () => fetchModels(
    asrProvider,
    legacyBase,
    asrProvider && asrKind === "codex" ? "当前翻译接口为 Codex CLI（不支持音频），请在上方选 OpenAI 兼容接口或 Antigravity CLI" : "",
  );
  const timingProviderName = String(val("asr.api_timing_provider") ?? "").trim();
  const timingLocal = timingProviderName === "local";
  const timingForcedAlign = timingProviderName === "forced_align";
  const timingProviderObj = (timingLocal || timingForcedAlign) ? undefined : (timingProviderName ? allProviders.find((p) => p.name === timingProviderName) : asrProvider);
  const timingKind = timingProviderObj?.kind ?? "openai";
  const timingKey = modelKey(timingProviderObj, legacyBase);
  const timingFetched = modelLists[timingKey];
  const onFetchTiming = () => fetchModels(
    timingProviderObj,
    legacyBase,
    timingKind !== "openai" ? "对时需 OpenAI 兼容的转写接口（或将对时接口选为「本机强制对齐」/「本机 Whisper」）" : "",
  );
  const listenProviderName = String(deepGet(doc.effective, "llm.listen") ?? "").trim();
  const refineProviderName = String(val("asr.refine_provider") ?? "").trim();
  const effectiveRefineProviderName = refineProviderName || listenProviderName || asrProviderName;
  const refineProviderObj = allProviders.find((p) => p.name === effectiveRefineProviderName);
  const refineKind = refineProviderObj?.kind ?? "openai";
  const refineKey = modelKey(refineProviderObj, legacyBase);
  const refineFetched = modelLists[refineKey];
  const onFetchRefine = () => fetchModels(
    refineProviderObj,
    legacyBase,
    refineProviderObj && refineKind === "codex" ? "Codex CLI 不支持音频输入，请选 OpenAI 兼容接口或 Antigravity CLI" : "",
  );
  const refineEnabled = Boolean(val("asr.api_refine")) || Boolean(val("asr.gap_recall"));
  const setKind = (k: keyof typeof ASR_API_KINDS) => {
    set("asr.api_kind", k);
    const m = String(val("asr.api_model") ?? "");
    if (!m || Object.values(ASR_API_KINDS).some((x) => x.model === m)) set("asr.api_model", ASR_API_KINDS[k].model);
  };
  const cur = models.find((m) => m.id === val("asr.model"));
  const effectiveAsrModel = String(val("asr.api_model") || ASR_API_KINDS[kind].model);
  const applyPreset = (p: (typeof ASR_SCENARIO_PRESETS)[number]) => {
    const patch = { ...p.patch };
    if (p.id === "gemini_qwen3") {
      const curModel = String(val("asr.api_model") ?? "").trim();
      if (!curModel || !/gemini/i.test(curModel)) {
        if (asrKind === "agy" && (asrProvider?.listen_model || asrProvider?.model)) {
          patch["asr.api_model"] = asrProvider.listen_model || asrProvider.model;
        } else if ((asrProvider?.base_url ?? "").includes("openrouter")) {
          patch["asr.api_model"] = "google/gemini-2.5-flash";
        } else {
          patch["asr.api_model"] = ASR_API_KINDS.gemini.model;
        }
      }
    }
    setMany(patch);
    s.toast(`已套用「${p.label}」预设（下方所有选项仍可随时微调，Ctrl+Z 可撤销）`);
  };
  return (
    <div className="card">
      <div className="row wrap" style={{ gap: 6, marginBottom: 12, paddingBottom: 10, borderBottom: "1px solid var(--bd)" }}>
        <span className="lbl" style={{ minWidth: "auto" }}>场景预设</span>
        {ASR_SCENARIO_PRESETS.map((p) => {
          const active = p.match(val);
          return (
            <button key={p.id} type="button" className={`btn sm${active ? " pri" : ""}`} title={p.desc}
                    onClick={() => applyPreset(p)}>
              {p.label} <span style={{ opacity: 0.72, fontSize: 10.5 }}>· {p.tag}</span>
            </button>
          );
        })}
        <Tip text="一键配齐常用转写/分离/精校/声纹组合；套用后下方每个开关仍完全开放自定义。本机 ONNX/MLX 模型可在「设置 › 本地 AI 模型」提前预下载。" />
      </div>
      <div className="kv">
        <Lbl ctx={ctx} k="asr.backend">识别方式</Lbl>
        <div className="row"><Seg value={backend} options={[["local", "本机"], ["api", "云端接口"]]} onChange={(v) => set("asr.backend", v)} />
          <span className="hint">{backend === "api" ? "按音频时长付费，一小时节目约 0.2~0.4 美元" : localBackendHint}</span></div>
        {backend === "api" ? (<>
          <Lbl ctx={ctx} k="asr.api_provider">接口</Lbl>
          <select className="inp" value={String(val("asr.api_provider") ?? "")} onChange={(e) => set("asr.api_provider", e.target.value)}>
            <option value="">和翻译用同一个{translateName ? `（${translateName}）` : ""}</option>
            {providers.map((p) => <option key={p.name} value={p.name}>{p.kind === "agy" ? `${p.name} [agy]` : p.name}</option>)}
          </select>
          <Lbl ctx={ctx} k="asr.api_kind">接口类型</Lbl>
          <div className="row wrap"><div className="seg">{(Object.keys(ASR_API_KINDS) as (keyof typeof ASR_API_KINDS)[]).map((k) =>
            <button key={k} className={kind === k ? "on" : ""} onClick={() => setKind(k)}>{ASR_API_KINDS[k].label}</button>)}</div><Tip text={ASR_API_KINDS[kind].desc} />
            {asrKind === "agy" && kind !== "gemini" && <span className="hint" style={{ color: "var(--warn)" }}>Antigravity CLI 仅支持「多模态大模型」模式，请切到「多模态大模型」</span>}
          </div>
          <Lbl ctx={ctx} k="asr.api_model">模型</Lbl>
          <div className="row">
            <ModelPicker
              value={String(val("asr.api_model") ?? "")}
              placeholder={ASR_API_KINDS[kind].model}
              filterModality="audio"
              models={apiFetched?.models}
              loading={apiFetched?.loading}
              error={apiFetched?.error}
              loaded={apiFetched?.loaded}
              onFetch={onFetch}
              onChange={(v) => set("asr.api_model", v)}
            />
            <Tip text={kind === "elevenlabs"
              ? "ElevenLabs 推荐填 scribe_v2（默认）或 scribe_v3（支持 1000 条 keyterms 术语表偏置）。接口配置里填 ElevenLabs API Key，Base URL 留空或填 https://api.elevenlabs.io/v1。"
              : kind === "moss"
                ? "填写 MOSS Pro 服务端提供的模型名（默认 moss-transcribe-diarize），接口使用 OpenAI 兼容 Base URL + Bearer Key。"
                : kind === "transcribe"
                  ? "要选给时间戳的模型。OpenRouter 推荐填 microsoft/mai-transcribe-2.5（自动启用说话人分离、术语表 phraseList 偏置与 -40ms 开口补偿），也支持 mistralai/voxtral-mini-transcribe-3-0、whisper-1 等。"
                  : "选支持音频输入的多模态模型（如 google/gemini-2.5-flash）；用 Antigravity CLI 可选 gemini-4-argon-medium / gemini-4-hydrogen-medium 等。"} />
          </div>
          {(kind === "transcribe" || kind === "elevenlabs") && (<>
            <Lbl ctx={ctx} k="asr.api_diarize">说话人分离</Lbl>
            <div className="row wrap">
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={val("asr.api_diarize") !== false} onChange={(e) => set("asr.api_diarize", e.target.checked)} />
                <span>启用云端说话人分离（换人处强制分行，并把 S1/S2 编号带入后续整理与翻译）</span>
              </label>
            </div>
            <Lbl ctx={ctx} k="asr.keep_fillers">保留语气词与事件</Lbl>
            <div className="row wrap">
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={Boolean(val("asr.keep_fillers"))} onChange={(e) => set("asr.keep_fillers", e.target.checked)} />
                <span>{kind === "elevenlabs"
                  ? "保留 Scribe 标注的笑声/叹息/鼓掌等 audio_event（默认按影视字幕习惯过滤）"
                  : "MAI-Transcribe-2.5 切换 verbatim 逐字风格（默认 clean 影视字幕风格）"}</span>
              </label>
            </div>
          </>)}
          {kind === "moss" && (<>
            <Lbl ctx={ctx} k="asr.moss_align_long">长段局部对齐</Lbl>
            <div className="row wrap">
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={val("asr.moss_align_long") !== false} onChange={(e) => set("asr.moss_align_long", e.target.checked)} />
                <span>短段保留 MOSS 原生段级时间，仅对超长段（&gt;7 秒）按需用本机强制对齐细拆</span>
              </label>
              {val("asr.moss_align_long") !== false && (
                <select className="inp" style={{ maxWidth: 260 }} value={String(val("asr.align_engine") ?? "auto")} onChange={(e) => set("asr.align_engine", e.target.value)}>
                  {Object.entries(ALIGN_ENGINE_LBL).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
                </select>
              )}
            </div>
          </>)}
          {kind !== "gemini" && (<>
            <Lbl ctx={ctx} k="asr.segment_mode">智能断句</Lbl>
            <div className="row">
              <select className="inp" style={{ maxWidth: 360 }} value={String(val("asr.segment_mode") ?? "auto")} onChange={(e) => set("asr.segment_mode", e.target.value)}>
                {Object.entries(SEGMENT_MODE_LBL).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
              </select>
              <Tip text="把转写接口返回的长逐词段（常见 30~80 秒一整块）经说话人/长停顿硬边界 + ONNX SaT-3L-SM（85+ 语种神经断句）+ 日/中文节保护 DP 切出自然影视字幕行，不在助词（は/が/を/に/の 等）前生硬腰斩。" />
            </div>
          </>)}
          {kind === "gemini" && (<>
            <Lbl ctx={ctx} k="asr.api_effort">思考程度</Lbl>
            <EffortField
              value={String(val("asr.api_effort") ?? "")}
              onChange={(v) => set("asr.api_effort", v)}
              kind={asrKind}
              effectiveModel={effectiveAsrModel}
              models={apiFetched?.models}
              tip="多模态大模型听音转写时的思考程度（空 = 使用模型/接口默认）。通常 low 或不设即可。"
            />
            <Lbl ctx={ctx} k="asr.api_visual">参考画面</Lbl>
            <div className="row wrap">
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={Boolean(val("asr.api_visual"))} onChange={(e) => set("asr.api_visual", e.target.checked)} />
                <span>听音时附带画面网格拼图</span>
              </label>
              {Boolean(val("asr.api_visual")) && (
                <label className="row" style={{ gap: 6 }}>
                  <span className="muted">间隔</span>
                  <input className="inp" type="number" min={2} max={30} step={1} style={{ width: 68 }}
                         value={Number(val("asr.api_visual_interval") ?? 5)}
                         onChange={(e) => set("asr.api_visual_interval", Math.max(2, Number(e.target.value) || 5))} />
                  <span className="muted">秒/帧</span>
                </label>
              )}
              <span className="hint">辅助分辨称呼（如姐姐/哥哥）、说话人形象、画面人名条与 OP/ED</span>
            </div>
            <Lbl ctx={ctx} k="asr.keep_fillers">保留语气词与感叹</Lbl>
            <div className="row wrap">
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={Boolean(val("asr.keep_fillers"))} onChange={(e) => set("asr.keep_fillers", e.target.checked)} />
                <span>逐字保留无词义的纯气声、哼声与句首单音惊叹（默认按影视字幕习惯省略）</span>
              </label>
            </div>
            <Lbl ctx={ctx} k="asr.api_timing_provider">对时接口</Lbl>
            <div className="row">
              <select className="inp" style={{ maxWidth: 360 }} value={timingProviderName} onChange={(e) => set("asr.api_timing_provider", e.target.value)}>
                <option value="">和识别用同一个{asrProviderName ? `（${asrProviderName}）` : ""}</option>
                <option value="forced_align">本机强制对齐（ONNX · 免费，推荐）</option>
                <option value="local">{localTimingOption}</option>
                {allProviders.filter((p) => !p.kind || p.kind === "openai").map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
              </select>
              <Tip text="大模型听得准（人名、方言、整句意思），但时间是估的，常差几秒。推荐选「本机强制对齐（ONNX）」：免费、无需重新听写，支持 Qwen3-ForcedAligner-0.6B（直接吃原文字并输出逐词时间）与 MMS-300M 切换对照；也可选本机 Whisper 或云端转写接口（如 MAI-Transcribe）。" />
            </div>
            {timingForcedAlign ? (<>
              <Lbl ctx={ctx} k="asr.align_engine">对齐引擎</Lbl>
              <div className="row">
                <select className="inp" style={{ maxWidth: 360 }} value={String(val("asr.align_engine") ?? "auto")} onChange={(e) => set("asr.align_engine", e.target.value)}>
                  {Object.entries(ALIGN_ENGINE_LBL).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
                </select>
                <Tip text="Qwen3-ForcedAligner-0.6B 直接吃日/中/英等 11 语种原文，单调有序 DP 解码且输出逐词时间，不再依赖汉字→罗马字转换；切回 MMS-300M 可在同一集上零成本对照（复用大模型听写缓存）。" />
              </div>
              <span /><div className="hint">{String(val("asr.align_engine") ?? "auto") === "mms"
                ? "使用本机 MMS-300M CTC 声学模型将文字转音素卡拍（约 300 MB，支持 1130 语种），适合与 Qwen3 同片对照。"
                : "使用本机 Qwen3-ForcedAligner-0.6B ONNX 直接将原文卡准到物理发声并生成逐词时间（约 913 MB，支持日/中/粤/英/韩/欧等 11 语种；小语种自动回退 MMS-300M）。"}</div>
            </>) : timingLocal ? (<>
              {isMac && hasMlx && (<>
                <Lbl ctx={ctx} k="asr.local_engine">本机引擎</Lbl>
                <div className="row">
                  <Seg value={localEngine} options={[["auto", "自动（MLX）"], ["mlx", "MLX GPU"], ["faster-whisper", "faster-whisper"]]} onChange={(v) => set("asr.local_engine", v)} />
                  <span className="hint">MLX 走 Apple Silicon GPU，faster-whisper 走 CPU</span>
                </div>
              </>)}
              <Lbl ctx={ctx} k="asr.align_fallback">漏句补对齐</Lbl>
              <div className="row wrap">
                <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                  <input type="checkbox" checked={Boolean(val("asr.align_fallback"))} onChange={(e) => set("asr.align_fallback", e.target.checked)} />
                  <span>本机 Whisper 漏听的哭喊/歌词/专名句，自动用本机强制对齐局部补卡</span>
                </label>
                {Boolean(val("asr.align_fallback")) && (
                  <select className="inp" style={{ maxWidth: 260 }} value={String(val("asr.align_engine") ?? "auto")} onChange={(e) => set("asr.align_engine", e.target.value)}>
                    {Object.entries(ALIGN_ENGINE_LBL).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
                  </select>
                )}
              </div>
              <span /><div className="hint">使用本机 {localEngineLabel}（{String(val("asr.model") || "large-v3")}）提取逐字时间，对齐上面多模态大模型识别出的精准文字。</div>
            </>) : (<>
              <Lbl ctx={ctx} k="asr.api_timing_model">对时用</Lbl>
              <div className="row">
                <ModelPicker
                  value={String(val("asr.api_timing_model") ?? "")}
                  placeholder="可选：转写模型，比如 microsoft/mai-transcribe-2.5"
                  filterModality="audio"
                  allowClear
                  models={timingFetched?.models}
                  loading={timingFetched?.loading}
                  error={timingFetched?.error}
                  loaded={timingFetched?.loaded}
                  onFetch={onFetchTiming}
                  onChange={(v) => set("asr.api_timing_model", v.trim())}
                />
                <Tip text="填一个转写模型时，会再用它识别一遍：字用大模型的，句子的起止对到转写模型的逐字时间上，大模型漏掉的短感叹（「え？」「うわあ！」）也补上。八犬伝第 1 集对字幕组的人工时间轴：开头差半秒以上的从 48% 降到 18%。多花一次转写模型的钱（mai-transcribe 很便宜）。" />
                {timingKind === "agy" && <span className="hint" style={{ color: "var(--warn)" }}>Antigravity CLI 不支持转写对时接口（可上方改选「本机强制对齐」/「本机 faster-whisper」或 OpenAI 兼容接口）</span>}
              </div>
              {Boolean(String(val("asr.api_timing_model") ?? "").trim()) && (<>
                <Lbl ctx={ctx} k="asr.align_fallback">漏句补对齐</Lbl>
                <div className="row wrap">
                  <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                    <input type="checkbox" checked={Boolean(val("asr.align_fallback"))} onChange={(e) => set("asr.align_fallback", e.target.checked)} />
                    <span>转写模型漏听的哭喊/歌词/专名句，自动用本机强制对齐局部补卡</span>
                  </label>
                  {Boolean(val("asr.align_fallback")) && (
                    <select className="inp" style={{ maxWidth: 260 }} value={String(val("asr.align_engine") ?? "auto")} onChange={(e) => set("asr.align_engine", e.target.value)}>
                      {Object.entries(ALIGN_ENGINE_LBL).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
                    </select>
                  )}
                </div>
              </>)}
            </>)}
          </>)}
        </>) : (<>
          {isMac && hasMlx && (<>
            <Lbl ctx={ctx} k="asr.local_engine">本机引擎</Lbl>
            <div className="row">
              <Seg value={localEngine} options={[["auto", "自动（MLX）"], ["mlx", "MLX GPU"], ["faster-whisper", "faster-whisper"]]} onChange={(v) => set("asr.local_engine", v)} />
              <span className="hint">MLX 走 Apple Silicon GPU，faster-whisper 走 CPU</span>
            </div>
          </>)}
          <Lbl ctx={ctx} k="asr.model">模型</Lbl>
          <div className="row">
            <select className="inp" value={String(val("asr.model"))} onChange={(e) => set("asr.model", e.target.value)}>
              {(models.length ? models : [{ id: String(val("asr.model")), label: String(val("asr.model")), desc: "" }]).map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
              {models.length > 0 && !cur && <option value={String(val("asr.model"))}>{String(val("asr.model"))}（自定义）</option>}
            </select>
            {cur?.desc && <Tip text={cur.desc} />}
          </div>
        </>)}
        <Lbl ctx={ctx} k="asr.separate">人声分离</Lbl>
        <div className="row"><Seg value={String(val("asr.separate") ?? "auto")} options={Object.entries(SEP_LBL)} onChange={(v) => set("asr.separate", v)} />
          <span className="hint">先去掉背景音乐再识别；自动 = 没有字幕时才做</span></div>
        {String(val("asr.separate") ?? "auto") !== "off" && (<>
          <Lbl ctx={ctx} k="asr.separate_model">分离模型</Lbl>
          <div className="row">
            <select className="inp" style={{ maxWidth: 360 }} value={String(val("asr.separate_model") ?? "kim_vocal_2")} onChange={(e) => set("asr.separate_model", e.target.value)}>
              {Object.entries(SEP_MODEL_LBL).map(([k, lbl]) => <option key={k} value={k}>{lbl}</option>)}
            </select>
            <Tip text="Kim_Vocal_2 轻量极快；Mel-Band RoFormer 对重背景音乐、OP/ED 歌曲与哭喊剥离极干净（Apple Silicon 自动走 MLX Metal 约 456 MB，Windows/Linux 走融合注意力 FP16 ONNX 约 472 MB），可随时切换对照。" />
          </div>
        </>)}
        {(backend === "local" || kind !== "gemini") && (<>
          <Lbl ctx={ctx} k="asr.api_refine">多模态精校</Lbl>
          <div className="row wrap">
            <label className="row" style={{ gap: 6, cursor: "pointer" }}>
              <input type="checkbox" checked={Boolean(val("asr.api_refine"))} onChange={(e) => set("asr.api_refine", e.target.checked)} />
              <span>转写后用 Gemini 等多模态模型对照原声锚点精校（修专名/错字/幻觉、补漏句，保留原毫秒级时间轴）</span>
            </label>
          </div>
        </>)}
        <Lbl ctx={ctx} k="asr.gap_recall">漏句空窗召回</Lbl>
        <div className="col" style={{ gap: 4 }}>
          <label className="row" style={{ gap: 6, cursor: "pointer" }}>
            <input type="checkbox" checked={Boolean(val("asr.gap_recall"))} onChange={(e) => set("asr.gap_recall", e.target.checked)} />
            <span>频谱扫描人声轨未覆盖的哭喊/低语/歌曲能量区，送多模态复听召回并本机强制对齐卡拍</span>
          </label>
          {Boolean(val("asr.gap_recall")) && (
            <label className="row" style={{ gap: 6, cursor: "pointer", paddingLeft: 20 }}>
              <input type="checkbox" checked={val("asr.gap_recall_vad") !== false} onChange={(e) => set("asr.gap_recall_vad", e.target.checked)} />
              <span className="dim" style={{ fontSize: 12 }}>叠加 Silero VAD 二次门控（纯 ONNX ~1.2 MB：过滤纯小提琴/吉他/萨克斯独奏误报，保留真实哭喊与歌声）</span>
            </label>
          )}
        </div>
        <Lbl ctx={ctx} k="asr.diarize">声纹说话人分离</Lbl>
        <div className="row wrap">
          <Seg value={String(val("asr.diarize") ?? "off")} options={[["off", "关"], ["auto", "开（CAM++ 声纹）"]]} onChange={(v) => set("asr.diarize", v)} />
          <Tip text="本机 ONNX WeSpeaker CAM++ LM（约 29 MB，Apache 2.0，零 PyTorch）：为本机 Whisper / Gemini 补全全集说话人编号 S1/S2，并对 MAI-2.5 / Scribe / MOSS 等切片云端转写做跨块全局声纹统一，防止每 3~10 分钟重置说话人编号。" />
          <label className="row" style={{ gap: 6, cursor: "pointer", marginLeft: 8 }}>
            <input type="checkbox" checked={Boolean(val("asr.speaker_names"))} onChange={(e) => set("asr.speaker_names", e.target.checked)} />
            <span>纯文本 AI 推断角色名</span>
          </label>
          <Tip text="识别完成后额外花一次轻量纯文本 LLM 请求，结合节目资料、角色表与互相呼称，将高置信度的 S1/S2 编号映射为具体角色名（如「犬塚信乃」），供翻译阶段准确把握称呼与语气；拿不准的保留原编号。" />
        </div>
        {refineEnabled && (<>
          <Lbl ctx={ctx} k="asr.refine_provider">精校/召回接口</Lbl>
          <div className="row">
            <select className="inp" style={{ maxWidth: 360 }} value={refineProviderName} onChange={(e) => set("asr.refine_provider", e.target.value)}>
              <option value="">自动{effectiveRefineProviderName ? `（${effectiveRefineProviderName}）` : "（跟随听音/识别接口）"}</option>
              {providers.map((p) => <option key={p.name} value={p.name}>{p.kind === "agy" ? `${p.name} [agy]` : p.name}</option>)}
            </select>
            <Tip text="用于多模态锚点精校和人声空窗召回的接口，需支持音频输入（如 OpenRouter、Google AI Studio 或 Antigravity CLI）。" />
          </div>
          <Lbl ctx={ctx} k="asr.refine_model">精校/召回模型</Lbl>
          <div className="row">
            <ModelPicker
              value={String(val("asr.refine_model") ?? "")}
              placeholder="留空自动（如 google/gemini-2.5-flash）"
              filterModality="audio"
              allowClear
              models={refineFetched?.models}
              loading={refineFetched?.loading}
              error={refineFetched?.error}
              loaded={refineFetched?.loaded}
              onFetch={onFetchRefine}
              onChange={(v) => set("asr.refine_model", v.trim())}
            />
            <Tip text="推荐填能精准听日/中/英语音且自带角色资料理解的多模态模型（如 google/gemini-2.5-flash、gemini-2.5-pro 或 Antigravity CLI 模型）。留空时自动沿用所选接口的听音模型/默认模型。" />
          </div>
          {(backend === "local" || kind !== "gemini") && (<>
            <Lbl ctx={ctx} k="asr.api_visual">参考画面</Lbl>
            <div className="row wrap">
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={Boolean(val("asr.api_visual"))} onChange={(e) => set("asr.api_visual", e.target.checked)} />
                <span>精校/召回时附带低帧率画面拼图（辅助辨别称呼、说话人与 OP/ED）</span>
              </label>
              {Boolean(val("asr.api_visual")) && (
                <label className="row" style={{ gap: 6 }}>
                  <span className="muted">间隔</span>
                  <input className="inp" type="number" min={2} max={30} step={1} style={{ width: 68 }}
                         value={Number(val("asr.api_visual_interval") ?? 5)}
                         onChange={(e) => set("asr.api_visual_interval", Math.max(2, Number(e.target.value) || 5))} />
                  <span className="muted">秒/帧</span>
                </label>
              )}
            </div>
          </>)}
        </>)}
      </div>
      <Adv>
        <div className="kv">
          {backend === "api" ? (<>
            <Lbl ctx={ctx} k="asr.api_chunk_seconds">每块时长</Lbl>
            <div className="row">
              <select className="inp" value={String(Number(val("asr.api_chunk_seconds") ?? 0))} onChange={(e) => set("asr.api_chunk_seconds", Number(e.target.value))}>
                <option value="0">自动（OpenRouter / agy 3 分钟，ElevenLabs 7 分钟，其它 10 分钟）</option>
                {[1, 2, 3, 5, 7, 10, 20].map((m) => <option key={m} value={String(m * 60)}>{m} 分钟</option>)}
              </select>
              <Tip text="音频切成多长一块上传。太长可能超过接口的处理时间上限（OpenRouter 是 60 秒）而失败；太短切点多，句子被切断的机会多一点" />
            </div>
          </>) : (<>
            <Lbl ctx={ctx} k="asr.vad_threshold">人声门槛</Lbl>
            <div className="row"><input type="range" min={0.1} max={0.6} step={0.05} value={Number(val("asr.vad_threshold"))} onChange={(e) => set("asr.vad_threshold", Number(e.target.value))} />
              <span className="dim">{String(val("asr.vad_threshold"))}</span>
              <Tip text="多大的声音算有人说话。调低：小声、远处的话不容易漏，但杂音也可能被当成台词；调高则相反。" /></div>
            <Lbl ctx={ctx} k="asr.segment_mode">智能断句</Lbl>
            <div className="row">
              <select className="inp" style={{ maxWidth: 360 }} value={String(val("asr.segment_mode") ?? "auto")} onChange={(e) => set("asr.segment_mode", e.target.value)}>
                <option value="auto">默认（保留 Whisper 原始分段）</option>
                <option value="sbd">SaT-3L-SM + 文节 DP 重切（143 MB ONNX）</option>
                <option value="rules">仅规则 + 文节 DP 重切（离线轻量）</option>
                <option value="off">关闭</option>
              </select>
              <Tip text="本机 Whisper 默认沿用自身解码分段；选择 SaT-3L-SM 或规则 DP 后，会对逐词结果按文节保护重新切出更整齐的字幕行。" />
            </div>
          </>)}
        </div>
      </Adv>
    </div>
  );
}

function OcrStep({ ctx }: { ctx: StepCtx }) {
  const s = useStore();
  const { val, set } = ctx;
  const fps = Number(val("ocr.fps") || 1);
  return (
    <div className="card">
      <div className="kv">
        <Lbl ctx={ctx} k="ocr.fps">每秒看几帧</Lbl>
        <div className="row"><input type="range" min={1} max={10} step={0.5} value={fps} onChange={(e) => set("ocr.fps", Number(e.target.value))} />
          <span className="dim">{fps} 帧/秒 · 时间误差约 ±{(0.5 / fps).toFixed(2)} 秒</span>
          <Tip text="越大，画面字出现 / 消失的时间越准、越不容易漏掉一闪而过的字，但扫描越慢。台词类画面字建议 2~3；片尾滚动字幕、跑马灯可以调到 6~10。" /></div>
        <Lbl ctx={ctx} k="ocr.regions">识别区域</Lbl>
        {ctx.episode && s.pid && s.summary?.meta?.video ? (
          <div className="src-region"><RegionEditor pid={s.pid} duration={s.summary.meta.duration} aspect={s.summary.meta.video.aspect}
            regions={(val("ocr.regions") as Region[]) ?? [{ rect: [0, 0, 1, 1] }]} boxes={s.data?.ocr ?? []} onChange={(r) => set("ocr.regions", r)} /></div>
        ) : <span className="hint">{ctx.episode ? "纯音频，没有画面" : `${((val("ocr.regions") as unknown[]) ?? []).length} 个区域（在一集里对着画面框选）`}</span>}
      </div>
    </div>
  );
}

function RefineStep({ ctx }: { ctx: StepCtx }) {
  const { val, rawVal, set, doc, modelLists, modelKey, fetchModels } = ctx;
  const on = val("ocr.refine") === "vlm";
  const crop = val("ocr.refine_mode") === "crop";
  const providers = (deepGet(doc.effective, "llm.providers") as Provider[] | undefined) ?? [];
  const rawName = String(rawVal("llm.vision") ?? "").trim();
  const effName = String(deepGet(doc.effective, "llm.vision") ?? "").trim();
  const trName = String(val("llm.translate") ?? "").trim();
  const visName = rawName || effName || trName;
  const visProvider = providers.find((p) => p.name === visName);
  const legacyBase = String(deepGet(doc.effective, "llm.base_url") ?? "");
  const mKey = modelKey(visProvider, legacyBase);
  const fetched = modelLists[mKey];
  const defaultModel = visProvider ? (visProvider.vision_model || visProvider.model) : String(deepGet(doc.effective, "llm.vision_model") || deepGet(doc.effective, "llm.model") || "");
  const effectiveModel = String(val("llm.refine_model") || defaultModel).trim();
  return (
    <div className="card">
      <div className="hint" style={{ marginBottom: 10 }}>视觉大模型重新看画面字，纠正错字，并判断是后期叠加的字幕还是实物上的字（招牌、瓶子标签…）。可以和「翻译」分开选不同接口、模型与思考程度。</div>
      <div className="kv" style={on ? undefined : { opacity: 0.45, pointerEvents: "none" }}>
        <Lbl ctx={ctx} k="llm.vision">接口</Lbl>
        <div className="row"><select className="inp" value={rawName} onChange={(e) => set("llm.vision", e.target.value || undefined)}>
          <option value="">跟随默认{effName ? `（${effName}）` : trName ? `（同翻译：${trName}）` : ""}</option>{providers.map((p) => <option key={p.name} value={p.name}>{providerOpt(p, true)}</option>)}</select>
          <span className="hint">可单独指定 OpenAI 兼容接口或本机 CLI</span></div>
        <Lbl ctx={ctx} k="llm.refine_model">模型</Lbl>
        <div className="row">
          <ModelPicker
            value={String(val("llm.refine_model") ?? "")}
            placeholder={defaultModel ? `默认：${defaultModel}` : "可留空（用接口视觉/默认模型）"}
            filterModality="image"
            allowClear
            models={fetched?.models}
            loading={fetched?.loading}
            error={fetched?.error}
            loaded={fetched?.loaded}
            onFetch={() => fetchModels(visProvider, legacyBase)}
            onChange={(v) => set("llm.refine_model", v)}
          />
          <Tip text="当前作品或剧集覆盖复核模型；留空时使用全局接口的视觉模型/默认模型。" />
        </div>
        <Lbl ctx={ctx} k="llm.vision_effort">思考程度</Lbl>
        <EffortField
          value={String(val("llm.vision_effort") ?? "")}
          onChange={(v) => set("llm.vision_effort", v)}
          kind={visProvider?.kind ?? "openai"}
          effectiveModel={effectiveModel}
          models={fetched?.models}
          tip="画面字复核时的思考程度（空 = 不设/使用默认）。一般不需要高思考。"
        />
        <Lbl ctx={ctx} k="ocr.refine_mode">复核方式</Lbl>
        <div className="row"><select className="inp" value={crop ? "crop" : "frame"} onChange={(e) => set("ocr.refine_mode", e.target.value)}>
          <option value="frame">整帧画面（默认）</option><option value="crop">本地截图（省）</option></select>
          <Tip text={"整帧画面：模型看画面字出现时的整帧画面，自己找字、框位置、转写，时间按本地识别的。本地切开的标题会合成一条，本地漏掉的花字、手写字、书法片名会补上；字很小或两边读得不一样的，按原视频分辨率截特写再问一次。\n本地截图：把本地识别时截的每处字的特写连同本地认出的字几处一批发给模型改错。省，但本地切碎的标题合不起来、漏掉的字补不出来，位置用本地的框，本地读错时模型容易顺着错。"} /></div>
        {crop ? <>
          <Lbl ctx={ctx} k="ocr.refine_boxed">特写</Lbl>
          <label className="row"><input type="checkbox" checked={!!val("ocr.refine_boxed")} onChange={(e) => set("ocr.refine_boxed", e.target.checked)} />框出要转写的字
            <Tip text="用截图那一刻的画面重新截每处字的特写，并用红框框出要转写的字（镜头移动时，原来的特写会把片名、别处的字截进来）。" /></label>
          <Lbl ctx={ctx} k="ocr.refine_batch">每批几处</Lbl>
          <div className="row"><select className="inp" value={Number(val("ocr.refine_batch") ?? 4)} onChange={(e) => set("ocr.refine_batch", Number(e.target.value))}>
            <option value={1}>1（每处单独问，不会串图）</option><option value={2}>2</option><option value={4}>4（默认）</option><option value={6}>6（最省）</option></select>
            <Tip text="几处字放在一次请求里问。越多越省；模型偶尔会把同一批另一张图上的字写过来（串图）。" /></div>
          <Lbl ctx={ctx} k={["ocr.refine_context", "ocr.refine_context_width"]}>整帧画面</Lbl>
          <div className="row"><select className="inp" value={val("ocr.refine_context") ? Number(val("ocr.refine_context_width") ?? 640) : 0}
            onChange={(e) => { const w = Number(e.target.value); set("ocr.refine_context", !!w); if (w) set("ocr.refine_context_width", w); }}>
            <option value={0}>不附</option><option value={640}>640 宽（省）</option><option value={1024}>1024 宽</option><option value={1280}>1280 宽（最清楚）</option></select>
            <Tip text="每处字附上它所在时刻的整帧画面，大模型能看到字是印在东西上，还是叠加在画面上的字幕。每张的输入用量：640 约 300 token，1024 约 700，1280 约 1300。" /></div>
        </> : <>
          <Lbl ctx={ctx} k="ocr.refine_frame_width">整帧画面</Lbl>
          <div className="row"><select className="inp" value={Number(val("ocr.refine_frame_width") ?? 1920) >= 1024 ? Number(val("ocr.refine_frame_width") ?? 1920) : 1920}
            onChange={(e) => set("ocr.refine_frame_width", Number(e.target.value))}>
            <option value={1024}>1024 宽（省）</option><option value={1280}>1280 宽</option><option value={1920}>1920 宽（默认，1080p/4K 更清晰）</option></select>
            <Tip text="给模型读的整帧画面缩到多宽（不超过原视频自身分辨率）。1920 对 1080p/4K 片源的浅色背景细字、艺术字识别最准；1280 约 1300 token；1024 约 700 token（小字易漏读）。" /></div>
          <Lbl ctx={ctx} k="ocr.refine_vlm_box">模型分框</Lbl>
          <label className="row"><input type="checkbox" checked={!!val("ocr.refine_vlm_box")}
            onChange={(e) => set("ocr.refine_vlm_box", e.target.checked)} />优先使用视觉大模型的分块与位置框
            <Tip text="开启后，非滚动的静态画面字优先采用视觉大模型给出的文字框坐标（若单框异常压扁自动回退本地框）；当本地 OCR 把左右/上下多块独立文字（如播出时间与艺术字标题）粘连进同一个框时，直接按大模型的分块拆成各自独立的画面字。" /></label>
          <Lbl ctx={ctx} k="ocr.refine_scroll">滚动字幕</Lbl>
          <div className="col" style={{ gap: 4 }}>
            <div className="row">
              <select className="inp" value={String(val("ocr.refine_scroll") ?? "single")}
                onChange={(e) => set("ocr.refine_scroll", e.target.value)}>
                <option value="single">单帧快照（默认 · 常规无滚屏视频）</option>
                <option value="filmstrip">连续抽帧序列（适应变速 / 缓动滚屏）</option>
                <option value="slit">全景长条拼接（匀速片尾表 / 跑马灯推荐）</option>
              </select>
              <Tip text={
                "三种滚动字幕复核方式的适用场景：\n" +
                "1. 单帧快照（默认）：每条移动字幕仅在滚入画面的一帧单独复核。适用于没有长片尾演职员表、或无需精细提取滚动字幕的普通视频，最省时间。\n" +
                "2. 连续抽帧序列：按约 60% 重叠步长连续抽取原生帧序列拼图，单次请求结合平移去重转写。适用于缓入缓出、中途变速或带动态特效的非匀速滚屏，原生帧生僻字锐度极高；但不适合单组宽度超过一整屏的超长跑马灯。\n" +
                "3. 全景长条拼接（推荐）：自动测速校验匀速性后将整段滚动条带无缝拼成一张紧凑全景图（非匀速段自动回退），单次请求读完全部署名并由像素坐标精确反推入画/出画时间（误差约 0.05s）。适用于纪录片、影视剧、动画的标准匀速横滚跑马灯或竖滚片尾演职员表，最省 Token、无惧跨屏超长字幕，配合「输出 › 跟随原片滚动（\\move）」效果最佳。"
              } />
            </div>
            <span className="hint">
              {String(val("ocr.refine_scroll") ?? "single") === "slit"
                ? "适用：标准匀速横滚跑马灯 / 竖滚片尾演职员表（最省 Token、跨屏不截断、时间轴与 \\move 精度最高；非匀速段自动回退）"
                : String(val("ocr.refine_scroll") ?? "single") === "filmstrip"
                  ? "适用：缓入缓出、中途变速或带特效的滚动字幕（原生单帧锐度高、单次去重；不适合超出一整屏宽的单组长跑马灯）"
                  : "适用：无片尾滚动演职员表或仅需常规处理的视频（长滚屏在边缘易产生碎片或重复，有片尾滚屏建议选后两种）"}
            </span>
          </div>
          <Lbl ctx={ctx} k="ocr.refine_lock_local">本地锁定</Lbl>
          <label className="row"><input type="checkbox" checked={!!val("ocr.refine_lock_local")}
            onChange={(e) => set("ocr.refine_lock_local", e.target.checked)} />锁定高分本地识别（仅弱视觉模型建议开启）
            <Tip text="默认关闭：直接采用视觉模型经整帧+高清特写确认的文字（能完整识别多列艺术字并修正本地高分错字）。若使用能力较弱的小视觉模型、担心模型不听指令乱改台词，开启后对本地置信度 ≥0.9 的框禁止模型改字或句中补字。" /></label>
          <Lbl ctx={ctx} k="ocr.refine_skip_small_scene">小字实物</Lbl>
          <label className="row"><input type="checkbox" checked={!!val("ocr.refine_skip_small_scene")}
            onChange={(e) => set("ocr.refine_skip_small_scene", e.target.checked)} />跳过小字实物（scene）的特写复核
            <Tip text="模型看整帧已判为实物上的字（scene）且字很小时，不再额外截高清特写再问一遍（条目仍保留，后续可被融合逻辑兜底）。开启可减少绘马、远景招牌等无谓请求。" /></label>
        </>}
        <Lbl ctx={ctx} k="ocr.refine_concurrency">并发数</Lbl>
        <div className="row"><select className="inp" value={Number(val("ocr.refine_concurrency") ?? 4)}
          onChange={(e) => set("ocr.refine_concurrency", Number(e.target.value))}>
          <option value={1}>1（串行，最稳）</option><option value={2}>2</option>
          <option value={4}>4（默认）</option><option value={6}>6</option>
          <option value={8}>8（最快，注意接口限流）</option></select>
          <Tip text="同时发出的视觉复核请求数量，不影响识别准确度。仅对 OpenAI 兼容 HTTP 接口生效；本机 CLI 后端（Antigravity / Codex）自动保持串行。" /></div>
      </div>
    </div>
  );
}

function TranslateStep({ ctx }: { ctx: StepCtx }) {
  const s = useStore();
  const { val, rawVal, set, doc, modelLists, modelKey, fetchModels } = ctx;
  const providers = (deepGet(doc.effective, "llm.providers") as Provider[] | undefined) ?? [];
  const audioProviders = providers.filter((p) => !p.kind || p.kind === "openai" || p.kind === "agy");
  const rawTrName = String(rawVal("llm.translate") ?? "").trim();
  const effTrName = String(deepGet(doc.effective, "llm.translate") ?? "").trim();
  const activeTrName = rawTrName || effTrName;
  const trProvider = providers.find((p) => p.name === activeTrName);
  const legacyBase = String(deepGet(doc.effective, "llm.base_url") ?? "");
  const trKey = modelKey(trProvider, legacyBase);
  const trFetched = modelLists[trKey];
  const defaultTrModel = trProvider?.model || String(deepGet(doc.effective, "llm.model") ?? "");
  const effectiveTrModel = String(val("llm.translate_model") || defaultTrModel).trim();

  const rawLiName = String(rawVal("llm.listen") ?? "").trim();
  const effLiName = String(deepGet(doc.effective, "llm.listen") ?? "").trim();
  const activeLiName = rawLiName || effLiName || activeTrName;
  const liProvider = providers.find((p) => p.name === activeLiName);
  const liKey = modelKey(liProvider, legacyBase);
  const liFetched = modelLists[liKey];
  const defaultLiModel = liProvider ? (liProvider.listen_model || ((rawLiName || effLiName) ? liProvider.model : "")) : "";
  const effectiveLiModel = String(val("llm.listen_model") || defaultLiModel).trim();

  const mode = String(val("llm.mode") ?? "auto");
  const context = String(val("project.context") ?? "");
  const terms = s.data?.glossary?.terms.length ?? 0;
  return (
    <div className="card">
      <div className="kv">
        <Lbl ctx={ctx} k="llm.mode">方式</Lbl>
        <div className="row"><Seg value={mode} options={Object.entries(LLM_MODE)} onChange={(v) => set("llm.mode", v)} />
          <span className="hint">{mode === "export" ? "把翻译任务写成文件，交给 Claude Code 之类的助手完成后再运行一次" : mode === "off" ? "只做识别和合并，不输出译文" : mode === "auto" ? "配了接口就调接口，否则导出任务文件" : ""}</span></div>
        <Lbl ctx={ctx} k="llm.translate">接口</Lbl>
        <div className="row"><select className="inp" value={rawTrName} onChange={(e) => set("llm.translate", e.target.value || undefined)}>
          <option value="">跟随全局设置{effTrName ? `（${effTrName}）` : ""}</option>{providers.map((p) => <option key={p.name} value={p.name}>{providerOpt(p)}</option>)}</select>
          <span className="hint">支持 OpenAI 兼容接口和本机 CLI（agy / codex）；在「设置」里管理</span></div>
        <Lbl ctx={ctx} k="llm.translate_model">模型</Lbl>
        <div className="row">
          <ModelPicker
            value={String(val("llm.translate_model") ?? "")}
            placeholder={defaultTrModel ? `默认：${defaultTrModel}` : "可留空（用接口默认模型）"}
            allowClear
            models={trFetched?.models}
            loading={trFetched?.loading}
            error={trFetched?.error}
            loaded={trFetched?.loaded}
            onFetch={() => fetchModels(trProvider, legacyBase)}
            onChange={(v) => set("llm.translate_model", v)}
          />
          <Tip text="可在当前作品 / 剧集上单独覆盖翻译模型；留空则使用全局接口默认模型。" />
        </div>
        <Lbl ctx={ctx} k="llm.reasoning_effort">思考程度</Lbl>
        <EffortField
          value={String(val("llm.reasoning_effort") ?? "")}
          onChange={(v) => set("llm.reasoning_effort", v)}
          kind={trProvider?.kind ?? "openai"}
          effectiveModel={effectiveTrModel}
          models={trFetched?.models}
          tip="请求里的 reasoning_effort，只用在翻译正文（普通分段 / 分组翻）；整理、人物表、分组、补翻不用。若所选接口为 agy，设了此项会优先覆盖模型名里的后缀。"
        />
        <Lbl ctx={ctx} k="llm.grouped">分组按顺序翻</Lbl>
        <label className="row"><input type="checkbox" checked={!!val("llm.grouped")} onChange={(e) => set("llm.grouped", e.target.checked)} />按话题几句一组，从头到尾一组一组翻
          <Tip text="代替普通翻译（不是再翻一遍）：先整理一份人物表（同一个人 / 动物的各种叫法对到同一个译名），再按话题把字幕分成几句一组，从头到尾一组一组翻，每次带上前后文、前面已经翻好的译法和这几句的画面。省略主语、改口、调侃这类要看上下文的句子更准，名字和前后译法更统一。比普通翻译慢，请求次数多（每组一次），前后文会重复发送；某一组失败时，那几句之后逐条补翻。" /></label>
        <Lbl ctx={ctx} k="llm.frames">参考画面</Lbl>
        <label className="row"><input type="checkbox" checked={!!val("llm.frames")} onChange={(e) => set("llm.frames", e.target.checked)} />每条附一张画面截图
          <Tip text="翻译时每条字幕附一张它出现时的画面小图，让大模型看到场景再翻（比如「揚げる」是炸还是收网、省略的主语是谁）。输入用量大约多一倍；接口不支持图片时自动改为不带图。" /></label>
        <Lbl ctx={ctx} k="llm.song_align">歌曲识别与对齐</Lbl>
        <label className="row"><input type="checkbox" checked={val("llm.song_align") !== false} onChange={(e) => set("llm.song_align", e.target.checked)} />自动辨认 OP / ED / 插曲并对齐作品歌曲库
          <Tip text="遇到歌曲片段时先匹配作品歌曲库（保证多集歌词原文与译文一字不差）；未命中则切完整原声辨曲并查官方歌词对齐，翻完后自动沉淀到作品歌曲库供后续集数复用。" /></label>
        <Lbl ctx={ctx} k="llm.listen_audio">参考语音</Lbl>
        <label className="row"><input type="checkbox" checked={!!val("llm.listen_audio")} onChange={(e) => set("llm.listen_audio", e.target.checked)} />翻译前先听对话原声，标出问句 / 陈述、语气
          <Tip text="翻译前把对话的原声一段段（几十秒）发给能听音频的模型，逐条标出问句还是陈述、说话的语气（生气地骂、开玩笑……），只有语音识别来源的句子还标出听到的说法，翻译时附在每条后面作参考。解决光看文字分不出的：「…あれなの」是在讲解还是在问、「いじめて」是骂还是逗。支持 OpenAI 兼容接口和 Antigravity CLI（agy）。" /></label>
        {!!val("llm.listen_audio") && (<>
          <Lbl ctx={ctx} k="llm.listen">听音接口</Lbl>
          <div className="row">
            <select className="inp" value={rawLiName} onChange={(e) => set("llm.listen", e.target.value || undefined)}>
              <option value="">跟随默认{effLiName ? `（${effLiName}）` : activeTrName ? `（同翻译：${activeTrName}）` : ""}</option>
              {audioProviders.map((p) => <option key={p.name} value={p.name}>{providerOpt(p)}</option>)}
            </select>
            {liProvider?.kind === "codex" && <span className="hint" style={{ color: "var(--warn)" }}>Codex CLI 不支持音频，请在左侧选 OpenAI 接口或 agy</span>}
          </div>
          <Lbl ctx={ctx} k="llm.listen_model">听音模型</Lbl>
          <div className="row">
            <ModelPicker
              value={String(val("llm.listen_model") ?? "")}
              placeholder={defaultLiModel ? `默认：${defaultLiModel}` : "必填：支持音频的模型（或先在设置页填听音模型）"}
              filterModality="audio"
              allowClear
              models={liFetched?.models}
              loading={liFetched?.loading}
              error={liFetched?.error}
              loaded={liFetched?.loaded}
              onFetch={() => fetchModels(liProvider, legacyBase, liProvider?.kind === "codex" ? "Codex CLI 不支持音频" : "")}
              onChange={(v) => set("llm.listen_model", v)}
            />
          </div>
          <Lbl ctx={ctx} k="llm.listen_effort">听音思考</Lbl>
          <EffortField
            value={String(val("llm.listen_effort") ?? "")}
            onChange={(v) => set("llm.listen_effort", v)}
            kind={liProvider?.kind ?? "openai"}
            effectiveModel={effectiveLiModel}
            models={liFetched?.models}
            tip="听音标注阶段的思考程度（空 = 不设/使用模型默认）。通常 low 或 medium 就够用。"
          />
        </>)}
        {ctx.episode && (<>
          <span className="lbl">背景资料</span>
          <div className="col" style={{ gap: 4 }}>
            <div className="muted">节目说明：{context ? `「${context.length > 40 ? context.slice(0, 40) + "…" : context}」` : "没写"}</div>
            <div className="muted">术语表 {terms} 条</div>
            <span className="link" onClick={() => ctx.onTab("notes")}>在「资料」里编辑 →</span>
          </div>
        </>)}
      </div>
    </div>
  );
}

function OrganizeStep({ ctx }: { ctx: StepCtx }) {
  const { val, rawVal, set, doc, modelLists, modelKey, fetchModels } = ctx;
  const providers = (deepGet(doc.effective, "llm.providers") as Provider[] | undefined) ?? [];
  const rawName = String(rawVal("llm.organize") ?? "").trim();
  const effName = String(deepGet(doc.effective, "llm.organize") ?? "").trim();
  const trName = String(val("llm.translate") ?? "").trim();
  const orgName = rawName || effName || trName;
  const orgProvider = providers.find((p) => p.name === orgName);
  const legacyBase = String(deepGet(doc.effective, "llm.base_url") ?? "");
  const mKey = modelKey(orgProvider, legacyBase);
  const fetched = modelLists[mKey];
  const defaultModel = orgProvider?.model || String(deepGet(doc.effective, "llm.model") ?? "");
  const effectiveModel = String(val("llm.organize_model") || defaultModel).trim();
  return (
    <div className="card">
      <div className="hint" style={{ marginBottom: 10 }}>用大模型把合成后的字幕整理成一条条字幕，只整理原文、不翻译：几路来源说的同一句话合成一条（半句在字幕、半句在画面字里的也接上），按上下文和术语表纠正画面字、语音识别的错字，分出台词、旁白、说明，丢掉画面上的杂字和重复的语音。原来分开的几屏照样分开，要不要合成一条、怎么分屏，翻译时按译文再定。</div>
      <div className="kv">
        <Lbl ctx={ctx} k="llm.organize">接口</Lbl>
        <div className="row"><select className="inp" value={rawName} onChange={(e) => set("llm.organize", e.target.value || undefined)}>
          <option value="">跟随默认{effName ? `（${effName}）` : trName ? `（同翻译：${trName}）` : ""}</option>{providers.map((p) => <option key={p.name} value={p.name}>{providerOpt(p)}</option>)}</select>
          <span className="hint">可与翻译拆开，例如整理用便宜快速的模型、翻译用旗舰模型</span></div>
        <Lbl ctx={ctx} k="llm.organize_model">模型</Lbl>
        <div className="row">
          <ModelPicker
            value={String(val("llm.organize_model") ?? "")}
            placeholder={defaultModel ? `默认：${defaultModel}` : "可留空（用接口默认模型）"}
            allowClear
            models={fetched?.models}
            loading={fetched?.loading}
            error={fetched?.error}
            loaded={fetched?.loaded}
            onFetch={() => fetchModels(orgProvider, legacyBase)}
            onChange={(v) => set("llm.organize_model", v)}
          />
          <Tip text="可在当前作品或剧集上覆盖整理阶段用的模型；留空则用该接口的默认模型。" />
        </div>
        <Lbl ctx={ctx} k="llm.organize_effort">思考程度</Lbl>
        <EffortField
          value={String(val("llm.organize_effort") ?? "")}
          onChange={(v) => set("llm.organize_effort", v)}
          kind={orgProvider?.kind ?? "openai"}
          effectiveModel={effectiveModel}
          models={fetched?.models}
          tip="整理阶段（含生成术语表、说话人拆分辅助判断）的思考程度；空 = 不设/使用默认。"
        />
        <Lbl ctx={ctx} k="subs.skip_sound_annotations">声音说明</Lbl>
        <label className="row">
          <input type="checkbox" checked={!!val("subs.skip_sound_annotations")} onChange={(e) => set("subs.skip_sound_annotations", e.target.checked)} />
          跳过声音说明
          <span className="hint">整理时由大模型结合上下文跳过笑声、掌声、环境音、伴奏等标注，保留台词、歌词和说话人标注。</span>
        </label>
      </div>
    </div>
  );
}

function FuseStats() {
  const s = useStore();
  const st = s.data?.fused.stats;
  if (!st) return null;
  const cues = s.data!.cues;
  return (
    <div className="card">
      <h3>结果</h3>
      <div className="stats">
        <div className="stat"><div className="n" style={{ color: "var(--c-sub)" }}>{st.subs}</div><div className="d">字幕条目</div></div>
        <div className="stat"><div className="n" style={{ color: "var(--c-ocr)" }}>{st.ocr_total}</div>
          <div className="d">画面字：{st.ocr_kept != null ? <>保留 {st.ocr_kept}</> : <>台词 {st.telop ?? 0} · 说明 {st.info ?? 0}</>} · 重复 {st.ocr_dup} · 丢弃 {st.ocr_logo + st.ocr_junk + st.ocr_scene}</div></div>
        <div className="stat"><div className="n" style={{ color: "var(--c-asr)" }}>{st.asr_total}</div><div className="d">语音：无覆盖 {st.asr_uncovered} · 作为参考 {st.asr_hint}</div></div>
        <div className="stat"><div className="n" style={{ color: "var(--acc)" }}>{cues.length}</div><div className="d">最终字幕 · 待审校 {cues.filter((c) => c.review === "todo").length}</div></div>
      </div>
    </div>
  );
}

/** 这一步上次（或这一次正在跑）的日志：平时默认折叠成一行（记忆展开状态），运行中或报错时自动展开 */
function LastRun({ stage, ctx }: { stage: string; ctx: StepCtx }) {
  const s = useStore();
  const [saved, setSaved] = useState<string[] | null>(null);
  const [all, setAll] = useState(false);
  const [userOpen, setUserOpen] = useState<boolean>(() => localStorage.getItem("nyasub.procLogOpen") === "1");
  const st = ctx.status(stage as StepId) || "";
  useEffect(() => {
    setSaved(null);
    if (!s.pid || stage === "off") return;
    api.stageLog(s.pid, stage).then((r) => setSaved(r.lines)).catch(() => setSaved([]));
  }, [stage, s.pid, s.version]);
  if (stage === "off") return null;
  const live = s.logs.filter((l) => l.stage === stage).map((l) => l.msg);
  const fresh = st === "pending" || st === "running";
  const lines = live.length ? live : fresh ? [] : saved ?? [];
  const sec = ctx.seconds(stage);
  const job = s.summary?.job;
  const hasErr = (st === "failed" && !!job?.error) || (s.summary?.failed?.stage === stage && !s.running);
  const forceOpen = st === "running" || hasErr;
  const isOpen = forceOpen || userOpen;
  const lastLine = lines.length ? lines[lines.length - 1].trim() : "";
  return (
    <div className="card proc-log-card">
      <div className="row proc-log-hd" onClick={() => {
        if (forceOpen) return;
        const next = !userOpen;
        setUserOpen(next);
        try { localStorage.setItem("nyasub.procLogOpen", next ? "1" : "0"); } catch { /* ignore */ }
      }}>
        <span className="dim">{isOpen ? "▾" : "▸"}</span>
        <h3 style={{ margin: 0 }}>{live.length || fresh ? "这一次运行日志" : "上次运行日志"}</h3>
        {sec ? <span className="chip mini">{sec}s</span> : null}
        {!isOpen && (
          <span className="dim proc-log-sub">
            {saved === null && !live.length ? "加载中…" : lines.length ? `${lines.length} 行 · ${lastLine}` : "暂无日志 / 复用缓存"}
          </span>
        )}
        <span className="sp" />
        <button type="button" className="btn sm ghost" onClick={(e) => { e.stopPropagation(); setAll(true); }}>全部日志</button>
      </div>
      {isOpen && (
        <div style={{ marginTop: 8 }}>
          {st === "failed" && job?.error ? <div className="run-err">{job.error}</div>
            : s.summary?.failed?.stage === stage && !s.running && <div className="run-err" title={s.summary.failed.error ?? ""}>上次运行在这一步失败：{briefError(s.summary.failed.error)}</div>}
          <LogView lines={lines} empty={st === "pending" ? "这一轮还没运行到这一步" : st === "running" ? "运行中…" : saved === null ? "加载中…" : "这一步还没有日志（还没运行过，或者直接复用了以前的结果）"} />
        </div>
      )}
      {all && <AllLogs onClose={() => setAll(false)} />}
    </div>
  );
}

export function AllLogs({ onClose }: { onClose: () => void }) {
  const s = useStore();
  // 这次打开以后没运行过（或程序重启过）：按步骤顺序把每一步上次的日志拼起来，不用一步步点开看
  const [saved, setSaved] = useState<string[] | null>(null);
  useEffect(() => {
    if (s.logs.length || !s.pid) return;
    const pid = s.pid;
    const stages = (s.summary?.plan ?? []).map((p) => p.stage);
    Promise.all(stages.map((st) => api.stageLog(pid, st).then((r) => r.lines).catch(() => [] as string[])))
      .then((all) => setSaved(all.flatMap((lines, i) => (lines.length ? [`── ${STAGE_LBL[stages[i]] ?? stages[i]} ──`, ...lines, ""] : []))));
  }, [s.pid, s.logs.length, s.summary?.plan]);
  const failed = s.summary?.failed;
  const head = failed ? [`✕ 上次${failed.stage ? `在「${STAGE_LBL[failed.stage] ?? failed.stage}」` : ""}失败：${failed.error ?? ""}`, ""] : [];
  const lines = s.logs.length ? s.logs.map((l) => (l.stage ? `[${STAGE_LBL[l.stage] ?? l.stage}] ${l.msg}` : l.msg)) : saved ?? [];
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return createPortal(
    <div className="modal" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal-body log-dialog">
        <div className="row" style={{ marginBottom: 10 }}><h3 style={{ margin: 0 }}>全部日志</h3><span className="dim">{s.logs.length ? "这一次运行" : "各步骤上次运行"}</span><span className="sp" /><button type="button" className="modal-x" title="关闭（Esc）" onClick={onClose}>✕</button></div>
        <LogView lines={lines.length ? [...head, ...lines] : head} empty={saved === null && !s.logs.length ? "加载中…" : "（还没有运行过）"} />
      </div>
    </div>, document.body);
}

function LogView({ lines, empty }: { lines: string[]; empty: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { if (ref.current) ref.current.scrollTop = ref.current.scrollHeight; }, [lines]);
  return <div className="log" ref={ref}>{lines.length ? lines.join("\n") : empty}</div>;
}
