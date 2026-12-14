// 打开的一集：单行紧凑工作顶栏（四个标签 + 语言/模板菜单/审校/Token 胶囊 + 运行按钮）。
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { DocProvider, type ConfigDoc } from "../doc";
import { EditorPage } from "../pages/Editor";
import { NotesPage } from "../pages/Notes";
import { OutputPage } from "../pages/Output";
import { ProcessPage } from "../pages/Process";
import { useStore } from "../store";
import type { TemplateInfo, UsageStats } from "../types";
import { langName } from "../util";
import { FailBanner } from "./FailBanner";
import { Modal } from "./Modal";
import { PageGuard } from "./PageGuard";
import { RunBar } from "./RunBar";
import { SavePresetDialog, TemplateDialog, templateTitle } from "./TemplateDialogs";

export type EpTab = "process" | "review" | "output" | "notes";

export function EpisodeShell({ tab, setTab, onSeries }: { tab: EpTab; setTab: (t: EpTab) => void; onSeries: (name: string) => void }) {
  const s = useStore();
  const d = s.data;
  const [template, setTemplate] = useState<TemplateInfo | null>(null);
  const [epoch, setEpoch] = useState(0);   // 设置在页面外面被换掉了（恢复成模板、回到上次运行时）：各页重新读
  const [dialog, setDialog] = useState<"template" | "preset" | "usage" | null>(null);
  const [tplMenu, setTplMenu] = useState(false);
  const tplBox = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!tplMenu) return;
    const close = (e: MouseEvent) => { if (tplBox.current && !tplBox.current.contains(e.target as Node)) setTplMenu(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [tplMenu]);
  useEffect(() => {
    if (!s.pid || (s.summary?.probe_check !== "checking" && s.summary?.broadcast_check !== "checking")) return;
    const t = window.setInterval(() => { s.refreshSummary(); }, 3000);
    return () => window.clearInterval(t);
  }, [s.pid, s.summary?.probe_check, s.summary?.broadcast_check, s.refreshSummary]);
  useEffect(() => {
    if (!s.pid) return;
    api.template(s.pid).then(setTemplate).catch(() => setTemplate(null));
  }, [s.pid, s.version]);
  // 4K 日本广播（ARIB-TTML）内嵌的 SVG 外字：通过 @font-face 只覆盖私有区 U+E000-F8FF，有外字时原样渲染
  useEffect(() => {
    if (!s.pid) return;
    const url = api.aribGlyphsFontUrl(s.pid, s.version);
    let el = document.getElementById("arib-gaiji-font") as HTMLStyleElement | null;
    if (!el) {
      el = document.createElement("style");
      el.id = "arib-gaiji-font";
      document.head.appendChild(el);
    }
    el.textContent = `@font-face { font-family: "NyaSubAribGaiji"; src: url("${url}") format("truetype"); unicode-range: U+E000-F8FF; }`;
    return () => { el?.remove(); };
  }, [s.pid, s.version]);
  const applyTemplate = useCallback(async (keys: string[][], to: "episode" | "template") => {
    if (!s.pid) return;
    try {
      const r = await api.applyTemplate(s.pid, keys, to);
      s.syncConfig(r.config, r.plan, to === "episode");
      api.template(s.pid).then(setTemplate).catch(() => setTemplate(null));
      if (to === "episode") setEpoch((n) => n + 1);
    } catch (e) { s.setError((e as Error).message); }
  }, [s.pid, s.syncConfig, s.setError]);
  // 这一集的设置：处理页、输出页编辑的就是这一份
  const doc = useMemo<ConfigDoc | null>(() => (s.config ? {
    kind: "episode", title: s.summary?.name ?? "", raw: s.config.project, effective: s.config.effective,
    factory: s.config.factory?.styles ?? {}, factoryLayouts: s.config.factory?.layouts ?? {},
    save: (raw) => s.setConfig(raw), onError: s.setError, template, applyTemplate,
  } : null), [s.config, s.summary?.name, s.setConfig, s.setError, template, applyTemplate]);
  const todo = d?.cues.filter((c) => c.review === "todo").length ?? 0;
  const stale = s.summary?.plan.filter((p) => !["done", "off", "empty"].includes(p.status)).length ?? 0;
  const files = ((s.config?.effective?.render?.profiles ?? []) as { enabled?: boolean }[]).filter((p) => p.enabled !== false).length;
  const terms = d?.glossary?.terms.length ?? 0;
  const nDiff = template?.changes?.length ?? 0;
  const TABS: [EpTab, string, string][] = [
    ["process", "处理", s.running ? "运行中" : stale ? `${stale} 步待运行` : ""],
    ["review", "审校", d?.cues.length ? `${d.cues.length} 条` : ""],
    ["output", "输出", files ? `${files} 个文件` : ""],
    ["notes", "资料", terms ? `术语 ${terms}` : ""],
  ];
  return (
    <div className="ep">
      <div className="epbar">
        <div className="tabs eptabs">
          {TABS.map(([t, label, sub]) => (
            <button type="button" key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{label}{sub && <small>{sub}</small>}</button>
          ))}
        </div>
        <span className="epbar-sep" />
        <div className="epmeta">
          {d && <span className="chip">{langName(d.src, s.langs)} → {d.targets.map((t) => langName(t, s.langs)).join("、")}</span>}
          <div className="tpl-drop" ref={tplBox}>
            <button type="button" className="chip tpl click"
                    title={template?.kind ? `这一集的模板：${templateTitle(template)}` : "保存为预设或管理模板"}
                    onClick={() => setTplMenu((v) => !v)}>
              {template?.kind ? (nDiff ? `和模板不同 ${nDiff} 项` : "和模板一样") : "预设"} ▾
            </button>
            {tplMenu && (
              <div className="menu tpl-menu">
                {template?.kind && (
                  <button type="button" className="oi" onClick={() => { setTplMenu(false); setDialog("template"); }}>
                    查看与模板的差异{nDiff ? `（${nDiff} 项）` : "（一致）"}…
                  </button>
                )}
                {template?.kind === "series" && (
                  <button type="button" className="oi" onClick={() => { setTplMenu(false); onSeries(template.name!); }}>
                    修改「{template.name}」默认设置 →
                  </button>
                )}
                <button type="button" className="oi" onClick={() => { setTplMenu(false); setDialog("preset"); }}>
                  把这一集的设置存成新预设…
                </button>
              </div>
            )}
          </div>
          {s.summary?.probe_check === "checking" && (
            <span className="chip warn" title="正在后台扫描延迟出现的广播字幕，不影响你浏览、配置或启动运行">正在探测内封字幕…</span>
          )}
          {d && d.cues.length > 0 && (
            <span className={`chip click ${todo ? "warn" : "ok"}`} title="切到「审校」标签页" onClick={() => setTab("review")}>
              {todo ? `待审校 ${todo} / ${d.cues.length}` : "审校完成"}
            </span>
          )}
          {s.summary?.usage && (s.summary.usage.total.calls > 0 || s.summary.usage.total.cached > 0) && (
            <span className="chip click" title="查看本集大模型 Token 用量与各步骤 / 各接口明细" onClick={() => setDialog("usage")}>
              Token {fmtTok(s.summary.usage.total.total)}
            </span>
          )}
        </div>
        <span className="sp" />
        {tab !== "process" && <RunBar compact />}
      </div>
      <FailBanner />
      <div className={`epbody${tab === "review" ? " fill" : ""}`}>
        <DocProvider doc={doc}>
          <PageGuard key={`${tab}:${epoch}`} onBack={() => setTab("process")}>
            {tab === "process" && <ProcessPage onTab={setTab} />}
            {tab === "review" && <EditorPage />}
            {tab === "output" && <OutputPage />}
            {tab === "notes" && <NotesPage />}
          </PageGuard>
        </DocProvider>
      </div>
      {dialog === "template" && doc && template?.kind && (
        <TemplateDialog doc={doc} onClose={() => setDialog(null)} onRestoredLastRun={() => { s.reload().then(() => setEpoch((n) => n + 1)); setDialog(null); }} />
      )}
      {dialog === "preset" && <SavePresetDialog onClose={() => setDialog(null)} />}
      {dialog === "usage" && s.pid && s.summary?.usage && (
        <UsageModal usage={s.summary.usage} onClose={() => setDialog(null)} onClear={async () => {
          await api.clearUsage(s.pid!);
          await s.reload();
          s.toast("已清空本集用量统计");
        }} />
      )}
    </div>
  );
}

const PURPOSE_LBL: Record<string, string> = {
  vision: "画面字复核", organize: "整理", translate: "翻译", listen: "听音标注",
  asr: "云端语音识别", asr_refine: "多模态锚点精校", asr_recall: "人声空窗召回", research: "资料/歌词检索",
};
const KIND_LBL: Record<string, string> = { openai: "API", agy: "agy", codex: "codex" };

function fmtTok(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function UsageModal({ usage, onClose, onClear }: { usage: UsageStats; onClose: () => void; onClear: () => Promise<void> }) {
  const [confirming, setConfirming] = useState(false);
  const [clearing, setClearing] = useState(false);
  const t = usage.total;
  const purposes = Object.entries(usage.by_purpose).sort((a, b) => b[1].total - a[1].total || b[1].calls - a[1].calls);
  const models = Object.entries(usage.by_model).sort((a, b) => b[1].total - a[1].total || b[1].calls - a[1].calls);
  return (
    <Modal onClose={onClose} width={680}>
      <div className="row" style={{ marginBottom: 10 }}>
        <h3 style={{ margin: 0 }}>本集 Token 用量统计</h3>
        <span className="sp" />
        <button type="button" className="modal-x" title="关闭（Esc）" onClick={onClose}>✕</button>
      </div>
      <div className="row wrap" style={{ gap: 8, marginBottom: 12 }}>
        <span className="chip">合计 <b>{fmtTok(t.total)}</b></span>
        <span className="chip">输入 {fmtTok(t.input)}</span>
        <span className="chip">输出 {fmtTok(t.output)}</span>
        <span className="chip">真实请求 {t.calls} 次</span>
        {t.cached > 0 && <span className="chip ok">缓存命中 {t.cached} 次</span>}
        {(t.images ?? 0) > 0 && <span className="chip">图片 {t.images} 张</span>}
        {(t.audio ?? 0) > 0 && <span className="chip">音频 {t.audio} 段</span>}
      </div>
      {(t.unreported ?? 0) > 0 && (
        <div className="hint" style={{ marginBottom: 8 }}>注：有 {t.unreported} 次请求接口未返回 token 明细，已计入请求次数。</div>
      )}
      {purposes.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          <b style={{ fontSize: 12.5 }}>按步骤</b>
          <table className="tb" style={{ marginTop: 4 }}>
            <thead><tr><th>步骤</th><th>请求 / 缓存</th><th>图片 / 音频</th><th>输入</th><th>输出</th><th>合计</th><th>占比</th></tr></thead>
            <tbody>
              {purposes.map(([k, b]) => (
                <tr key={k}>
                  <td>{PURPOSE_LBL[k] ?? k}</td>
                  <td>{b.calls}{b.cached ? <span className="dim"> / {b.cached}</span> : null}</td>
                  <td className="dim">{(b.images ?? 0) || (b.audio ?? 0) ? `${b.images ?? 0} 图 / ${b.audio ?? 0} 音` : "-"}</td>
                  <td>{fmtTok(b.input)}</td>
                  <td>{fmtTok(b.output)}</td>
                  <td><b>{fmtTok(b.total)}</b></td>
                  <td className="dim">{t.total > 0 ? `${Math.round((b.total / t.total) * 100)}%` : "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {models.length > 0 && (
        <div style={{ marginBottom: 10 }}>
          <b style={{ fontSize: 12.5 }}>按接口与模型</b>
          <table className="tb" style={{ marginTop: 4 }}>
            <thead><tr><th>接口</th><th>模型</th><th>请求 / 缓存</th><th>输入</th><th>输出</th><th>合计</th></tr></thead>
            <tbody>
              {models.map(([k, b]) => (
                <tr key={k}>
                  <td><span className="chip mini">{KIND_LBL[b.kind] ?? b.kind}</span> {b.provider || "默认"}</td>
                  <td><code>{b.model}</code></td>
                  <td>{b.calls}{b.cached ? <span className="dim"> / {b.cached}</span> : null}</td>
                  <td>{fmtTok(b.input)}</td>
                  <td>{fmtTok(b.output)}</td>
                  <td><b>{fmtTok(b.total)}</b></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="row wrap" style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--line)", gap: 8 }}>
        <span className="hint" style={{ flex: 1, minWidth: 220 }}>仅统计启用本功能后的新请求；命中 llm_cache 的请求不消耗配额，记在「缓存」列。</span>
        {confirming ? (
          <div className="row" style={{ gap: 6 }}>
            <span style={{ fontSize: 12, color: "var(--bad)" }}>确定清空本集统计？</span>
            <button type="button" className="btn sm bad" disabled={clearing} onClick={async () => {
              setClearing(true);
              try { await onClear(); setConfirming(false); } finally { setClearing(false); }
            }}>{clearing ? "清空中…" : "确认清空"}</button>
            <button type="button" className="btn sm" disabled={clearing} onClick={() => setConfirming(false)}>取消</button>
          </div>
        ) : (
          <button type="button" className="btn sm ghost dim-danger" onClick={() => setConfirming(true)}>清空统计…</button>
        )}
      </div>
    </Modal>
  );
}
