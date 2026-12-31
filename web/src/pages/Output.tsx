// 输出：左边一份清单（字幕文件 · 视频 · 版式 · 样式 · 通用），右边编辑 + 预览。改了自动保存。
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Modal } from "../components/Modal";
import { lastPos, Player, type PlayerHandle } from "../components/Player";
import { SaveChip, templateChange, useDoc, useDraft, useUnsaved, type ConfigDoc } from "../doc";
import { usePreview } from "../hooks";
import { isRealTextInput } from "./Editor";
import { useStore } from "../store";
import type { Annotate, Cfg, LangInfo, Layer, Layout, PreviewHl, Profile, Style } from "../types";
import { fmt, langName, pct, setIn, STAGE_LBL, TYPE_LBL } from "../util";

type Video = {
  mode: "off" | "mux" | "burn"; profiles: string[]; keep_subs: boolean; fonts: string; encoder: string;
  quality: number; height: number; broadcast: boolean; default: string; burn: string;
  bit_depth?: "auto" | "8" | "10"; color_709?: "off" | "auto" | "force"; resumable?: boolean; extra_args?: string; extra_vf?: string;
};
interface R {
  profiles: Profile[]; layouts: Record<string, Layout>; styles: Record<string, Style>;
  strip_marks: string[]; video: Video;
  broadcast: boolean; broadcast_font: string; fallback_style: string; fallback_layout: string;
}
type Upd = (f: (r: R) => R) => void;

const KEYS: (keyof R)[] = ["profiles", "layouts", "styles", "strip_marks", "video", "broadcast", "broadcast_font", "fallback_style", "fallback_layout"];
const load = (doc: ConfigDoc): R => {
  const r = structuredClone(doc.effective.render ?? {});
  return {
    ...r,
    layouts: r.layouts ?? {},
    styles: r.styles ?? {},
    strip_marks: r.strip_marks ?? ["➡"],
    fallback_style: r.fallback_style ?? "main",
    fallback_layout: r.fallback_layout ?? "bilingual",
    broadcast_font: r.broadcast_font ?? "",
  } as R;
};
const write = (raw: Cfg, r: R) => KEYS.reduce((out, k) => setIn(out, `render.${k}`, r[k]), raw);

const ROLE_LBL = { original: "原文", translation: "译文", transliteration: "整行转写" } as const;
const ANN_LBL: Record<string, string> = { none: "无", furigana: "振假名", pinyin: "拼音", zhuyin: "注音符号" };
const PLACEMENT_LBL: Record<Layout["placement"], string> = { bottom: "常规底部", near: "贴原文旁", dock: "九宫格停靠" };
const ALIGN_PRESETS: [number, string, string][] = [
  [7, "↖ 左上", "画面左上角"], [8, "↑ 中上", "画面顶部正中"], [9, "↗ 右上", "画面右上角"],
  [4, "← 左中", "画面左侧居中"], [5, "· 正中", "画面正中央"], [6, "→ 右中", "画面右侧居中"],
  [1, "↙ 左下", "画面左下角"], [2, "↓ 中下", "画面底部正中"], [3, "↘ 右下", "画面右下角"],
];
const FONTS = ["Microsoft YaHei", "PingFang SC", "Yu Gothic", "Hiragino Sans", "Meiryo", "Yu Mincho", "Hiragino Mincho ProN", "BIZ UDGothic", "SimHei", "KaiTi", "Segoe UI", "Arial"];
const FONTS_LBL: Record<string, string> = { subset: "嵌入字体（只含用到的字）", full: "嵌入完整字体", none: "不嵌入字体" };
const IS_MAC = typeof navigator !== "undefined" && /Mac/i.test(navigator.platform || navigator.userAgent);
const ENCODERS: [string, string][] = IS_MAC
  ? [
      ["auto", "自动（和原片同一种编码，先试 VideoToolbox）"],
      ["h264_videotoolbox", "H.264 · Apple VideoToolbox"],
      ["libx264", "H.264 · CPU"],
      ["hevc_videotoolbox", "H.265 · Apple VideoToolbox"],
      ["libx265", "H.265 · CPU"],
    ]
  : [
      ["auto", "自动（和原片同一种编码，先试显卡）"],
      ["h264_nvenc", "H.264 · NVIDIA 显卡"],
      ["libx264", "H.264 · CPU"],
      ["hevc_nvenc", "H.265 · NVIDIA 显卡"],
      ["libx265", "H.265 · CPU"],
    ];
const DEFAULT_ANN: Annotate = { kind: "none", scope: "all", easy_kanji: "grade2", known_words: [], numbers: false, script: "hiragana", tone: "mark", size: 0.5, color: "", srt: "paren" };
const newLayer = (role: Layer["role"], style: string): Layer => ({ role, lang: "", of: "original", show: role === "original" ? "auto" : "on", style, max_chars: 0, annotate: { ...DEFAULT_ANN }, tone: "mark" });
const FACTORY_STYLE_LBL: Record<string, string> = { main: "正文", sub: "小字", orig_main: "原文大字", info: "说明", translit: "转写" };
const FACTORY_LAYOUT_LBL: Record<string, string> = { bilingual: "双语正文", translation: "纯译文", info: "画面说明", info_top: "顶部说明", learn: "学语言" };

function layoutSummary(ly: Layout | undefined): string {
  if (!ly) return "未找到版式";
  const ls = ly.layers.filter((x) => x.show !== "off").map((x) => ROLE_LBL[x.role]).join(" + ") || "没有图层";
  const pos = ly.placement === "dock" ? (ALIGN_PRESETS.find(([a]) => a === ly.align)?.[1] ?? "停靠") : PLACEMENT_LBL[ly.placement];
  return `${ls} · ${pos}`;
}

/** 一个版式用在哪：字幕文件的默认版式或类型映射 */
function layoutUsedBy(r: R, name: string) {
  const out: { label: string; sel: string }[] = [];
  r.profiles.forEach((p, i) => {
    if (p.default_layout === name) out.push({ label: `${p.name} › 默认版式`, sel: `f:${i}` });
    Object.entries(p.type_layouts ?? {}).forEach(([t, v]) => {
      if (v === name) out.push({ label: `${p.name} › ${TYPE_LBL[t] ?? t}`, sel: `f:${i}` });
    });
  });
  return out;
}

/** 一个样式用在哪：各版式的图层 */
function styleUsedBy(r: R, name: string) {
  const out: { label: string; sel: string }[] = [];
  Object.entries(r.layouts).forEach(([lname, ly]) => {
    ly.layers.forEach((l) => { if (l.style === name) out.push({ label: `版式「${lname}」 › ${ROLE_LBL[l.role]}层`, sel: `l:${lname}` }); });
  });
  return out;
}

export function OutputPage() {
  const s = useStore();
  const doc = useDoc();
  const { v: r, update, state } = useDraft(doc, load, write);
  const [sel, setSel] = useState("f:0");
  const [li, setLi] = useState(0);   // 版式里展开的图层（预览里框出来）
  const [inlineStyleKey, setInlineStyleKey] = useState<string | null>(null);  // 字幕文件页就地展开微调的样式名（预览同步高亮）
  const [showPrev, setShowPrev] = useState<boolean>(() => localStorage.getItem("nyasub.outPrev") !== "0");
  const togglePrev = (v: boolean) => {
    setShowPrev(v);
    try { localStorage.setItem("nyasub.outPrev", v ? "1" : "0"); } catch { /* ignore */ }
  };
  if (!doc || !r) return <div className="empty">加载中…</div>;
  const [kind, key] = [sel.slice(0, 1), sel.slice(2)];
  const episode = doc.kind === "episode";
  const bc = episode ? s.summary?.broadcast : null;
  const subsRead = s.summary?.broadcast_check !== "checking";
  const fileIdx = kind === "f" && key !== "broadcast" ? Number(key) : -1;
  const prof = r.profiles[fileIdx];
  const firstAss = r.profiles.find((p) => p.enabled && p.format === "ass") ?? r.profiles[0];
  const layoutProfIdx = kind === "l" ? Number(layoutUsedBy(r, key)[0]?.sel.slice(2)) : -1;
  const styleLayoutKey = kind === "s" ? styleUsedBy(r, key)[0]?.sel.slice(2) : undefined;
  const styleProfIdx = styleLayoutKey ? Number(layoutUsedBy(r, styleLayoutKey)[0]?.sel.slice(2)) : -1;
  const previewName = prof?.name
    ?? (kind === "l" && layoutProfIdx >= 0 ? r.profiles[layoutProfIdx]?.name : undefined)
    ?? (kind === "s" && styleProfIdx >= 0 ? r.profiles[styleProfIdx]?.name : undefined)
    ?? (kind === "v" && key === "burn" && r.video.burn && r.video.burn !== "broadcast" ? r.video.burn : firstAss?.name);
  const ctx = { r, update, setSel, doc };
  const curLayout = kind === "l" ? r.layouts[key] : undefined;
  const hl: PreviewHl | undefined = kind === "f" && inlineStyleKey && r.styles[inlineStyleKey]
    ? { style: inlineStyleKey }
    : kind === "l" && curLayout?.layers[li]
      ? { layout: key, layer: li }
      : kind === "s" ? { style: key } : undefined;
  const hlLabel = kind === "f" && inlineStyleKey && r.styles[inlineStyleKey]
    ? `样式「${inlineStyleKey}」`
    : kind === "l" && curLayout?.layers[li]
      ? `版式「${key}」› ${ROLE_LBL[curLayout.layers[li].role]}层`
      : kind === "s" ? `样式「${key}」` : "";

  return (
    <div className="page outpage"><div className="wide">
      {episode && <DeliveryBar r={r} sel={sel} setSel={setSel} showPrev={showPrev} onTogglePrev={togglePrev} />}
      <div className="out">
        <OutList {...ctx} sel={sel} bc={bc ?? null} subsRead={subsRead} state={state} />
        <div className={`oed${episode && !showPrev ? " no-prev" : ""}`}>
          <div className="col">
            {kind === "f" && prof && <FileEditor {...ctx} i={fileIdx} setInlineStyleKey={setInlineStyleKey} />}
            {kind === "f" && key === "broadcast" && <BroadcastEditor {...ctx} bc={bc ?? null} subsRead={subsRead} />}
            {kind === "v" && <VideoEditor {...ctx} mode={key as "mux" | "burn"} bc={bc ?? null} />}
            {kind === "l" && curLayout && <LayoutEditor {...ctx} name={key} li={li} setLi={setLi} />}
            {kind === "s" && r.styles[key] && <StyleEditor {...ctx} name={key} />}
            {kind === "g" && <CleanEditor {...ctx} />}
            {((kind === "s" && !r.styles[key]) || (kind === "l" && !curLayout) || (kind === "f" && key !== "broadcast" && !prof)) && <div className="card dim">在左边选一项</div>}
          </div>
          {episode ? (
            showPrev ? <OutPreview profile={previewName} exportable={kind === "f" ? prof?.name : undefined} hl={hl} hlLabel={hlLabel} onCollapse={() => togglePrev(false)} />
              : null
          ) : <div className="card dim" style={{ fontSize: 12.5 }}>预览要用一集的画面和字幕，打开一集时在「输出」里看。</div>}
        </div>
      </div>
    </div></div>
  );
}

/** 单集输出页顶部的快捷交付栏：把“立即导出字幕 / 封装 MKV / 压制硬字幕”与下方复杂样式配置分离 */
function DeliveryBar({ r, sel, setSel, showPrev, onTogglePrev }: {
  r: R; sel: string; setSel: (s: string) => void; showPrev: boolean; onTogglePrev: (v: boolean) => void;
}) {
  const s = useStore();
  const [exporting, setExporting] = useState(false);
  const enabled = r.profiles.filter((p) => p.enabled);
  const hasCues = !!s.data?.cues.length;
  const hasVideo = !!s.summary?.meta?.video;
  const busy = s.running || !!s.queued;
  const muxProg = s.running && s.progress?.stage === "mux" ? s.progress : null;
  const burnProg = s.running && s.progress?.stage === "burn" ? s.progress : null;
  const doneMux = s.summary?.videos?.mux;
  const doneBurn = s.summary?.videos?.burn;

  const exportAllSubs = async () => {
    if (!s.pid || !enabled.length || exporting) return;
    setExporting(true);
    try {
      const res = await api.export(s.pid, enabled.map((p) => p.name));
      s.toast(`已导出 ${res.files.length} 个字幕文件：${res.files.join("、")}`);
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="out-deliver">
      <div className={`deliver-card${sel.startsWith("f:") ? " active" : ""}`} onClick={() => setSel("f:0")}>
        <div className="dc-info">
          <div className="row" style={{ gap: 6 }}>
            <b>字幕文件</b>
            <span className="chip mini">{enabled.length} 个启用</span>
          </div>
          <small>{enabled.length ? enabled.map((p) => `${p.name}.${p.format}`).join(" · ") : "未启用任何字幕文件"}</small>
        </div>
        <button type="button" className="btn sm pri" disabled={!hasCues || !enabled.length || exporting}
                title={!hasCues ? "请先在「处理」页运行生成字幕" : "立即把所有已启用的字幕文件写入视频同目录"}
                onClick={(e) => { e.stopPropagation(); e.currentTarget.blur(); void exportAllSubs(); }}>
          {exporting ? "导出中…" : "导出全部字幕"}
        </button>
      </div>

      <div className={`deliver-card${sel === "v:mux" ? " active" : ""}`} onClick={() => setSel("v:mux")}>
        <div className="dc-info">
          <div className="row" style={{ gap: 6 }}>
            <b>封装软字幕 MKV</b>
            {doneMux && <span className="chip mini ok">已输出</span>}
            {r.video.mode === "mux" && <span className="chip mini acc">运行完自动</span>}
          </div>
          <small>{muxProg ? `正在封装 ${pct(muxProg)}%…` : "内嵌字幕轨与子集字体，几秒完成"}</small>
        </div>
        {muxProg ? (
          <button type="button" className="btn sm" onClick={(e) => { e.stopPropagation(); s.cancel(); }}>取消</button>
        ) : (
          <button type="button" className="btn sm" disabled={!hasCues || busy}
                  title={!hasCues ? "先运行生成字幕" : "点击卡片可调轨道与字体，点此按钮立即封装"}
                  onClick={(e) => { e.stopPropagation(); e.currentTarget.blur(); s.exportVideo("mux"); }}>现在封装</button>
        )}
      </div>

      <div className={`deliver-card${sel === "v:burn" ? " active" : ""}${burnProg ? " running" : ""}`} onClick={() => setSel("v:burn")}>
        <div className="dc-info">
          <div className="row" style={{ gap: 6 }}>
            <b>压制硬字幕 MP4</b>
            {doneBurn && <span className="chip mini ok">已输出</span>}
            {r.video.mode === "burn" && <span className="chip mini acc">运行完自动</span>}
          </div>
          <small>{burnProg ? `正在压制 ${pct(burnProg)}%…` : `压入 ${r.video.burn || enabled[0]?.name || "默认字幕"} · ${r.video.encoder}`}</small>
        </div>
        {burnProg ? (
          <button type="button" className="btn sm" onClick={(e) => { e.stopPropagation(); s.cancel(); }}>停止</button>
        ) : (
          <button type="button" className="btn sm" disabled={!hasCues || !hasVideo || busy}
                  title={!hasCues ? "先运行生成字幕" : "点击卡片可调编码与画质，点此按钮立即压制"}
                  onClick={(e) => { e.stopPropagation(); e.currentTarget.blur(); s.exportVideo("burn"); }}>现在压制</button>
        )}
      </div>

      {!showPrev && (
        <button type="button" className="btn sm out-prev-open" title="展开右侧实时画面预览" onClick={() => onTogglePrev(true)}>
          ⇤ 展开画面预览
        </button>
      )}
    </div>
  );
}

function Sw({ on, onChange, disabled, title }: { on: boolean; onChange: (v: boolean) => void; disabled?: boolean; title?: string }) {
  return <button className={`sw${on ? " on" : ""}`} disabled={disabled} title={title} onClick={(e) => { e.stopPropagation(); onChange(!on); }} />;
}

function Swatch({ st }: { st?: Style }) {
  return <span className="swatch" style={{ color: st?.color, textShadow: `0 0 2px ${st?.outline_color}`, background: st?.box ? st.box_color : undefined }}>字</span>;
}

// ---------------- 清单 ----------------
function OutList({ r, update, setSel, doc, sel, bc, subsRead, state }: {
  r: R; update: Upd; setSel: (s: string) => void; doc: ConfigDoc; sel: string;
  bc: { file: string | null } | null; subsRead: boolean; state: "saved" | "pending" | "saving";
}) {
  const [menu, setMenu] = useState<{ kind: "style" | "layout"; css: React.CSSProperties } | null>(null);
  const openMenu = (kind: "style" | "layout", el: HTMLElement) => {
    if (menu?.kind === kind) return setMenu(null);
    const rc = el.getBoundingClientRect();
    const below = window.innerHeight - rc.bottom - 12, above = rc.top - 12;
    setMenu({
      kind,
      css: {
        position: "fixed", left: rc.left, right: "auto", width: 260, overflow: "auto",
        ...(below >= 360 || below >= above ? { top: rc.bottom + 4, bottom: "auto", maxHeight: below } : { top: "auto", bottom: window.innerHeight - rc.top + 4, maxHeight: above }),
      },
    });
  };
  useEffect(() => {
    if (!menu) return;
    const close = (e: Event) => { if (!(e.target instanceof Element && e.target.closest(".menu"))) setMenu(null); };
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => { window.removeEventListener("scroll", close, true); window.removeEventListener("resize", close); };
  }, [menu]);
  const [importing, setImporting] = useState<"style" | "layout" | null>(null);

  const lNames = Object.keys(r.layouts);
  const lInUse = lNames.filter((n) => layoutUsedBy(r, n).length || n === r.fallback_layout);
  const lUnused = lNames.filter((n) => !lInUse.includes(n));
  const curLayout = sel.startsWith("l:") ? sel.slice(2) : r.fallback_layout;
  const freeLayoutName = (base: string) => { let n = 2; while (r.layouts[`${base}${n}`]) n++; return `${base}${n}`; };
  const addLayout = (name: string, ly: Layout) => { update((x) => ({ ...x, layouts: { ...x.layouts, [name]: structuredClone(ly) } })); setSel(`l:${name}`); setMenu(null); };

  const sNames = Object.keys(r.styles);
  const sInUse = sNames.filter((n) => styleUsedBy(r, n).length || n === r.fallback_style);
  const sUnused = sNames.filter((n) => !sInUse.includes(n));
  const curStyle = sel.startsWith("s:") ? sel.slice(2) : r.fallback_style;
  const freeStyleName = (base: string) => { let n = 2; while (r.styles[`${base}${n}`]) n++; return `${base}${n}`; };
  const addStyle = (name: string, st: Style) => { update((x) => ({ ...x, styles: { ...x.styles, [name]: st } })); setSel(`s:${name}`); setMenu(null); };

  const muxOn = r.video.mode === "mux", burnOn = r.video.mode === "burn";
  return (
    <div className="olist">
      <div className="row" style={{ padding: "2px 6px 6px" }}><span className="grp" style={{ padding: 0 }}>字幕文件</span><span className="sp" /><SaveChip state={state} /></div>
      {r.profiles.map((p, i) => (
        <div key={i} className={`oi${sel === `f:${i}` ? " sel" : ""}`} onClick={() => setSel(`f:${i}`)}>
          <Sw on={p.enabled} title={p.enabled ? "输出（点一下不输出）" : "不输出（点一下输出）"}
              onChange={(v) => update((x) => ({ ...x, profiles: x.profiles.map((q, j) => (j === i ? { ...q, enabled: v } : q)) }))} />
          <div className="t">{p.name} <span className="dim">· {p.format.toUpperCase()}</span><small>{p.default_layout} · {layoutSummary(r.layouts[p.default_layout])}</small></div>
        </div>
      ))}
      <div className={`oi${sel === "f:broadcast" ? " sel" : ""}${doc.kind === "episode" && !bc ? " na" : ""}`} onClick={() => setSel("f:broadcast")}>
        <Sw on={r.broadcast && (doc.kind !== "episode" || !!bc)} disabled={doc.kind === "episode" && !bc}
            title={doc.kind === "episode" && !bc ? (subsRead ? "这个视频的字幕不是电视广播字幕（或者没用视频里的字幕）" : "正在检查视频里有没有电视广播字幕") : ""}
            onChange={(v) => update((x) => ({ ...x, broadcast: v }))} />
        <div className="t">广播字幕原样 <span className="dim">· ASS</span><small>{doc.kind === "episode" && !bc ? (subsRead ? "这个视频没有广播字幕" : "正在检查…") : "日语原文，照搬电视上的样子"}</small></div>
      </div>
      <div className="oadd" onClick={() => {
        const name = (() => { let n = 2; while (r.profiles.some((p) => p.name === `新字幕${n}`)) n++; return `新字幕${n}`; })();
        update((x) => ({
          ...x,
          profiles: [...x.profiles, {
            name, enabled: true, format: "ass", filename: "{stem}.{name}.{ext}",
            default_layout: x.fallback_layout, type_layouts: { info: "info", name: "info", title: "info" },
            follow_cue_layout: true, avoid_hardsub: true, max_lines: 2, min_duration: 1, simultaneous: "stack",
          }],
        }));
        setSel(`f:${r.profiles.length}`);
      }}>＋ 新建字幕文件</div>

      <div className="grp">视频</div>
      <div className={`oi${sel === "v:mux" ? " sel" : ""}`} onClick={() => setSel("v:mux")}>
        <span className={`dot ${muxOn ? "done" : "off"}`} /><div className="t">封装 MKV<small>{muxOn ? "运行完自动" : "手动"}</small></div></div>
      <div className={`oi${sel === "v:burn" ? " sel" : ""}`} onClick={() => setSel("v:burn")}>
        <span className={`dot ${burnOn ? "done" : "off"}`} /><div className="t">压制硬字幕<small>{burnOn ? "运行完自动" : "手动"}</small></div></div>

      <div className="grp">版式</div>
      {lInUse.map((n) => <LayoutItem key={n} r={r} name={n} sel={sel} setSel={setSel} doc={doc} />)}
      {lUnused.length > 0 && (<>
        <div className="grp" style={{ paddingTop: 4 }}>没在用
          <span className="link" style={{ marginLeft: 8, letterSpacing: 0 }} title="删掉所有没在用的版式（出厂版式以后还能加回来）"
                onClick={() => update((x) => ({ ...x, layouts: Object.fromEntries(Object.entries(x.layouts).filter(([k]) => !lUnused.includes(k))) }))}>清理</span></div>
        {lUnused.map((n) => <LayoutItem key={n} r={r} name={n} sel={sel} setSel={setSel} doc={doc} />)}
      </>)}
      <div>
        <div className="oadd" onClick={(e) => openMenu("layout", e.currentTarget)}>＋ 新版式 ▾</div>
        {menu?.kind === "layout" && (
          <div className="menu" style={menu.css} onMouseLeave={() => setMenu(null)}>
            <div className="oi" onClick={() => addLayout(freeLayoutName("版式"), {
              layers: [newLayer("original", r.styles.sub ? "sub" : r.fallback_style), newLayer("translation", r.fallback_style)],
              placement: "bottom", align: 2, text_align: "auto", vertical: "auto",
            })}>新建空白版式</div>
            {r.layouts[curLayout] && <div className="oi" onClick={() => addLayout(freeLayoutName(curLayout), { ...structuredClone(r.layouts[curLayout]), base: "" })}>复制「{curLayout}」</div>}
            <div className="oi" onClick={() => { setMenu(null); setImporting("layout"); }}>从别的作品 / 预设 / 集导入…</div>
            <div className="dim" style={{ fontSize: 11.5, padding: "6px 8px 2px" }}>从出厂版式添加</div>
            {Object.entries(doc.factoryLayouts).map(([k, f]) => (
              <div key={k} className={`oi${r.layouts[k] ? " na" : ""}`} onClick={() => addLayout(r.layouts[k] ? freeLayoutName(k) : k, { ...structuredClone(f), base: k })}>
                <div className="t">{k}<small>{FACTORY_LAYOUT_LBL[k] ?? ""}{r.layouts[k] ? " · 已有，会加成副本" : ""}</small></div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="grp">样式</div>
      {sInUse.map((n) => <StyleItem key={n} r={r} name={n} sel={sel} setSel={setSel} doc={doc} />)}
      {sUnused.length > 0 && (<>
        <div className="grp" style={{ paddingTop: 4 }}>没在用
          <span className="link" style={{ marginLeft: 8, letterSpacing: 0 }} title="删掉所有没在用的样式（出厂样式以后还能加回来）"
                onClick={() => update((x) => ({ ...x, styles: Object.fromEntries(Object.entries(x.styles).filter(([k]) => !sUnused.includes(k))) }))}>清理</span></div>
        {sUnused.map((n) => <StyleItem key={n} r={r} name={n} sel={sel} setSel={setSel} doc={doc} />)}
      </>)}
      <div>
        <div className="oadd" onClick={(e) => openMenu("style", e.currentTarget)}>＋ 新样式 ▾</div>
        {menu?.kind === "style" && (
          <div className="menu" style={menu.css} onMouseLeave={() => setMenu(null)}>
            {r.styles[curStyle] && <div className="oi" onClick={() => addStyle(freeStyleName(curStyle), { ...r.styles[curStyle] })}>复制「{curStyle}」</div>}
            <div className="oi" onClick={() => { setMenu(null); setImporting("style"); }}>从别的作品 / 预设 / 集导入…</div>
            <div className="dim" style={{ fontSize: 11.5, padding: "6px 8px 2px" }}>从出厂样式添加</div>
            {Object.entries(doc.factory).map(([k, f]) => (
              <div key={k} className={`oi${r.styles[k] ? " na" : ""}`} onClick={() => addStyle(r.styles[k] ? freeStyleName(k) : k, { ...f, base: k })}>
                <Swatch st={f} /><div className="t">{k}<small>{FACTORY_STYLE_LBL[k] ?? ""}{r.styles[k] ? " · 已有，会加成副本" : ""}</small></div>
              </div>
            ))}
          </div>
        )}
      </div>

      {importing === "style" && <ImportItems kind="style" existing={r.styles} factory={doc.factory} doc={doc} onClose={() => setImporting(null)}
        onImport={(add, first) => { update((x) => ({ ...x, styles: { ...x.styles, ...add } })); setImporting(null); if (first) setSel(`s:${first}`); }} />}
      {importing === "layout" && <ImportItems kind="layout" existing={r.layouts} factory={doc.factoryLayouts} doc={doc} onClose={() => setImporting(null)}
        onImport={(add, first) => { update((x) => ({ ...x, layouts: { ...x.layouts, ...add } })); setImporting(null); if (first) setSel(`l:${first}`); }} />}

      <div className="grp">通用</div>
      <div className={`oi${sel === "g:clean" ? " sel" : ""}`} onClick={() => setSel("g:clean")}>
        <div className="t">文字清理<small>{r.strip_marks.length ? `去掉 ${r.strip_marks.join(" ")}` : "不去掉符号"}</small></div></div>
    </div>
  );
}

function LayoutItem({ r, name, sel, setSel, doc }: { r: R; name: string; sel: string; setSel: (s: string) => void; doc: ConfigDoc }) {
  const ly = r.layouts[name], n = layoutUsedBy(r, name).length;
  const mod = doc.kind === "episode" && !!templateChange(doc, ["render", "layouts", name]);
  return (
    <div className={`oi${sel === `l:${name}` ? " sel" : ""}`} onClick={() => setSel(`l:${name}`)}>
      <div className="t">{name}{name === r.fallback_layout && <span className="chip mini">兜底</span>}{mod && <span className="moddot" title="和模板不一样">●</span>}
        <small>{layoutSummary(ly)}{n ? ` · 用在 ${n} 处` : ""}</small></div>
    </div>
  );
}

function StyleItem({ r, name, sel, setSel, doc }: { r: R; name: string; sel: string; setSel: (s: string) => void; doc: ConfigDoc }) {
  const st = r.styles[name], n = styleUsedBy(r, name).length;
  const mod = doc.kind === "episode" && !!templateChange(doc, ["render", "styles", name]);
  return (
    <div className={`oi${sel === `s:${name}` ? " sel" : ""}`} onClick={() => setSel(`s:${name}`)}>
      <Swatch st={st} />
      <div className="t">{name}{name === r.fallback_style && <span className="chip mini">兜底</span>}{mod && <span className="moddot" title="和模板不一样">●</span>}
        <small>{st.font} {st.size}{n ? ` · 用在 ${n} 处` : ""}</small></div>
    </div>
  );
}

/** 从别处导入样式或版式：作品默认设置、预设、库里的其他集。 */
type Src<T> = { id: string; label: string; group: string; load: () => Promise<Record<string, T>> };
function ImportItems<T extends { base?: string }>({ kind, existing, factory, doc, onClose, onImport }: {
  kind: "style" | "layout"; existing: Record<string, T>; factory: Record<string, T>; doc: ConfigDoc;
  onClose: () => void; onImport: (add: Record<string, T>, first?: string) => void;
}) {
  const s = useStore();
  const [srcs, setSrcs] = useState<Src<T>[]>([]);
  const [src, setSrc] = useState("");
  const [items, setItems] = useState<Record<string, T> | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [same, setSame] = useState<"copy" | "replace">("copy");
  const field = kind === "style" ? "styles" : "layouts";
  const lbl = kind === "style" ? "样式" : "版式";
  const pickFrom = (c: Cfg | undefined) => (c?.render?.[field] ?? {}) as Record<string, T>;
  useEffect(() => {
    Promise.all([api.series(), api.presets(), api.projects()]).then(([sr, pr, pj]) => setSrcs([
      ...sr.filter((x) => x.settings && !(doc.kind === "series" && x.name === doc.title))
        .map((x) => ({ id: `s:${x.name}`, label: x.name, group: "作品默认设置", load: () => api.seriesDoc(x.name).then((d) => pickFrom(d.effective)) })),
      ...pr.filter((x) => !(doc.kind === "preset" && x.name === doc.title))
        .map((x) => ({ id: `p:${x.id}`, label: `${x.name}${x.builtin ? "" : "（我的）"}`, group: "预设", load: () => api.preset(x.id).then((d) => pickFrom(d.effective)) })),
      ...pj.filter((x) => x.exists && x.configured !== false && !(doc.kind === "episode" && x.id === s.pid))
        .map((x) => ({ id: `e:${x.id}`, label: `${x.series ? `${x.series} › ` : ""}${x.name}`, group: "库里的集", load: () => api.config(x.id).then((c) => pickFrom(c.effective)) })),
    ])).catch((e) => s.setError(e.message));
  }, []);  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const x = srcs.find((y) => y.id === src);
    setItems(null); setPicked([]);
    if (x) x.load().then(setItems).catch((e) => s.setError(e.message));
  }, [src]);  // eslint-disable-line react-hooks/exhaustive-deps
  const groups = [...new Set(srcs.map((x) => x.group))];
  const nameFor = (n: string, taken: Set<string>) => {
    if (!taken.has(n) || same === "replace") return n;
    let k = 2; while (taken.has(`${n}${k}`)) k++;
    return `${n}${k}`;
  };
  const go = () => {
    if (!items) return;
    const taken = new Set(Object.keys(existing));
    const add: Record<string, T> = {};
    let first: string | undefined;
    for (const n of picked) {
      const to = nameFor(n, taken);
      taken.add(to);
      add[to] = { ...structuredClone(items[n]), base: items[n].base || (to !== n && factory[n] ? n : undefined) };
      first ??= to;
    }
    onImport(add, first);
  };
  const clash = picked.filter((n) => existing[n]).length;
  return <Modal onClose={onClose} width={620}>
    <h3>导入{lbl}</h3>
    <div className="kv" style={{ marginBottom: 10 }}>
      <span className="lbl">从</span>
      <select className="inp" value={src} onChange={(e) => setSrc(e.target.value)}>
        <option value="">选一个…</option>
        {groups.map((g) => <optgroup key={g} label={g}>{srcs.filter((x) => x.group === g).map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</optgroup>)}
      </select>
    </div>
    {src && !items && <div className="dim">加载中…</div>}
    {items && (<>
      <div className="row" style={{ marginBottom: 6 }}><span className="dim">勾选要导入的{lbl}</span><span className="sp" />
        <span className="link" onClick={() => setPicked(picked.length === Object.keys(items).length ? [] : Object.keys(items))}>{picked.length === Object.keys(items).length ? "全不选" : "全选"}</span></div>
      <div className="usedby" style={{ maxHeight: 300, overflow: "auto" }}>
        {Object.entries(items).map(([n, it]) => (
          <label key={n} className="row" style={{ cursor: "pointer" }}>
            <input type="checkbox" checked={picked.includes(n)} onChange={(e) => setPicked(e.target.checked ? [...picked, n] : picked.filter((x) => x !== n))} />
            {kind === "style" && <Swatch st={it as unknown as Style} />}
            <b style={{ fontWeight: 500 }}>{n}</b>
            <span className="dim">{kind === "style" ? `${(it as unknown as Style).font} ${(it as unknown as Style).size}` : layoutSummary(it as unknown as Layout)}</span>
            {existing[n] && <span className="chip mini warn">这里已有同名</span>}
          </label>
        ))}
        {!Object.keys(items).length && <div className="dim">那里没有{lbl}。</div>}
      </div>
      {clash > 0 && <div className="kv" style={{ marginTop: 10 }}><span className="lbl">同名的</span>
        <div className="seg"><button className={same === "copy" ? "on" : ""} onClick={() => setSame("copy")}>加成副本（改个名）</button>
          <button className={same === "replace" ? "on" : ""} onClick={() => setSame("replace")}>覆盖这里的</button></div></div>}
      <div className="hint" style={{ marginTop: 8 }}>导入的是那边现在的样子，之后两边各自独立。</div>
    </>)}
    <div className="row" style={{ marginTop: 12, justifyContent: "flex-end" }}>
      <button className="btn" onClick={onClose}>取消</button>
      <button className="btn pri" disabled={!picked.length} onClick={go}>导入 {picked.length || ""} 个</button>
    </div>
  </Modal>;
}

// ---------------- 字幕文件 ----------------
function FileEditor({ r, update, setSel, doc, i, setInlineStyleKey }: {
  r: R; update: Upd; setSel: (s: string) => void; doc: ConfigDoc; i: number;
  setInlineStyleKey: (k: string | null) => void;
}) {
  const s = useStore();
  const p = r.profiles[i];
  const [name, setName] = useState(p.name);
  const [openLayerIdx, setOpenLayerIdx] = useState<number | null>(null);
  useEffect(() => { setName(p.name); setOpenLayerIdx(null); setInlineStyleKey(null); }, [i]);  // eslint-disable-line react-hooks/exhaustive-deps
  const src = s.data?.src ?? String(doc.effective.project?.source ?? "auto");
  const targets: string[] = s.data?.targets ?? doc.effective.project?.targets ?? [];
  const updP = (patch: Partial<Profile>) => update((x) => ({ ...x, profiles: x.profiles.map((q, j) => (j === i ? { ...q, ...patch } : q)) }));
  const rename = () => {
    const n = name.trim();
    if (!n || n === p.name) { setName(p.name); return; }
    if (r.profiles.some((q, j) => j !== i && q.name === n)) { s.toast(`已经有叫「${n}」的字幕文件了`); setName(p.name); return; }
    const old = p.name;
    update((x) => ({
      ...x,
      profiles: x.profiles.map((q, j) => (j === i ? { ...q, name: n } : q)),
      video: { ...x.video, profiles: x.video.profiles.map((v) => (v === old ? n : v)), default: x.video.default === old ? n : x.video.default, burn: x.video.burn === old ? n : x.video.burn },
    }));
  };
  const stem = (s.summary?.name ?? "视频名").replace(/\.[^.]+$/, "");
  const dlay = r.layouts[p.default_layout] ?? r.layouts[r.fallback_layout];
  const trLang = dlay?.layers.find((l) => l.role === "translation")?.lang || targets[0] || "";
  const fname = p.filename.replace("{stem}", stem).replace("{tr}", trLang).replace("{src}", src).replace("{ext}", p.format).replace("{name}", p.name);
  const layoutNames = Object.keys(r.layouts);
  const tmap = p.type_layouts ?? {};
  const setTypeLayout = (typ: string, val: string) => {
    const next = { ...tmap };
    if (!val) delete next[typ];
    else next[typ] = val;
    updP({ type_layouts: next });
  };
  return (<>
    <div className="card">
      <div className="row" style={{ marginBottom: 12 }}>
        <input className="inp title-inp" value={name} onChange={(e) => setName(e.target.value)} onBlur={rename} onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
        <Sw on={p.enabled} onChange={(v) => updP({ enabled: v })} /><span className="dim">{p.enabled ? "输出" : "不输出"}</span>
        <span className="sp" />
        <button className="btn sm" onClick={() => {
          let n = 2; while (r.profiles.some((q) => q.name === `${p.name}-${n}`)) n++;
          update((x) => ({ ...x, profiles: [...x.profiles, { ...structuredClone(p), name: `${p.name}-${n}` }] }));
          setSel(`f:${r.profiles.length}`);
        }}>复制</button>
        <button className="btn sm ghost" disabled={r.profiles.length <= 1} onClick={() => {
          if (!confirm(`删除字幕文件「${p.name}」？`)) return;
          update((x) => ({
            ...x,
            profiles: x.profiles.filter((_, j) => j !== i),
            video: { ...x.video, profiles: x.video.profiles.filter((v) => v !== p.name), default: x.video.default === p.name ? "" : x.video.default, burn: x.video.burn === p.name ? "" : x.video.burn },
          }));
          setSel("f:0");
        }}>删除</button>
      </div>
      <div className="kv">
        <span className="lbl">格式</span>
        <div className="seg">{(["ass", "srt"] as const).map((f) => <button key={f} className={p.format === f ? "on" : ""} onClick={() => updP({ format: f })}>{f.toUpperCase()}</button>)}</div>
        <span className="lbl">文件名</span>
        <div className="col" style={{ gap: 3 }}>
          <input className="inp" value={p.filename} onChange={(e) => updP({ filename: e.target.value })} />
          <span className="hint">→ {fname} <span className="dim">（可用 {"{stem}"} 视频名 {"{tr}"} 译文语言 {"{src}"} 原文语言 {"{ext}"} {"{name}"}）</span></span>
        </div>
      </div>
    </div>

    <div className="card">
      <h3>版式映射</h3>
      <div className="kv">
        <span className="lbl">默认版式</span>
        <div className="col" style={{ gap: 3 }}>
          <div className="row">
            <select className="inp" value={p.default_layout} onChange={(e) => { updP({ default_layout: e.target.value }); setOpenLayerIdx(null); setInlineStyleKey(null); }}>
              {!r.layouts[p.default_layout] && <option value={p.default_layout}>{p.default_layout}（没有这个版式）</option>}
              {layoutNames.map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
            <span className="link" onClick={() => setSel(`l:${r.layouts[p.default_layout] ? p.default_layout : r.fallback_layout}`)}>完整版式设置 →</span>
          </div>
          <span className="hint">{layoutSummary(dlay)}</span>
        </div>
        {dlay && (() => {
          const layKey = r.layouts[p.default_layout] ? p.default_layout : r.fallback_layout;
          const styleNames = Object.keys(r.styles);
          const updLayLayer = (k: number, patch: Partial<Layer>) => update((x) => ({
            ...x,
            layouts: {
              ...x.layouts,
              [layKey]: {
                ...x.layouts[layKey],
                layers: x.layouts[layKey].layers.map((ly, m) => (m === k ? { ...ly, ...patch } : ly)),
              },
            },
          }));
          const updSt = (stKey: string, patch: Partial<Style>) => update((x) => ({
            ...x,
            styles: { ...x.styles, [stKey]: { ...x.styles[stKey], ...patch } },
          }));
          return (
            <>
              <span className="lbl">图层与字号</span>
              <div className="inline-layers">
                {dlay.layers.map((l, k) => {
                  const stKey = r.styles[l.style] ? l.style : r.fallback_style;
                  const st = r.styles[stKey];
                  const isOpen = openLayerIdx === k;
                  return (
                    <div key={k} className={`inlay${isOpen ? " open" : ""}`}>
                      <div className="inlay-hd" onClick={() => {
                        const next = isOpen ? null : k;
                        setOpenLayerIdx(next);
                        setInlineStyleKey(next !== null ? stKey : null);
                      }}>
                        <Swatch st={st} />
                        <b>{ROLE_LBL[l.role]}层</b>
                        <span className="dim">{st ? `${stKey} · ${st.font} ${st.size}` : stKey}</span>
                        {l.annotate.kind !== "none" && <span className="chip mini">{ANN_LBL[l.annotate.kind]}</span>}
                        <span className="sp" />
                        <div className="seg" onClick={(e) => e.stopPropagation()}>
                          {(l.role === "original" ? (["on", "auto", "off"] as const) : (["on", "off"] as const)).map((v) => (
                            <button type="button" key={v} className={l.show === v ? "on" : ""}
                                    title={v === "auto" ? "画面已有原文硬字幕时不重复显示" : ""}
                                    onClick={(e) => { e.currentTarget.blur(); updLayLayer(k, { show: v }); }}>
                              {{ on: "开", auto: "自动", off: "关" }[v]}
                            </button>
                          ))}
                        </div>
                        <span className="link" style={{ fontSize: 12 }}>{isOpen ? "收起 ▴" : "调字号/颜色 ▾"}</span>
                      </div>
                      {isOpen && st && (
                        <div className="inlay-bd">
                          <div className="kv" style={{ gridTemplateColumns: "60px 1fr", gap: "6px 8px" }}>
                            <span className="lbl">引用样式</span>
                            <div className="row">
                              <select className="inp" style={{ maxWidth: 160 }} value={l.style} onChange={(e) => {
                                updLayLayer(k, { style: e.target.value });
                                setInlineStyleKey(e.target.value);
                                e.currentTarget.blur();
                              }}>
                                {styleNames.map((n) => <option key={n} value={n}>{n}</option>)}
                              </select>
                              <span className="hint">（共享样式，改了其它引用「{stKey}」的版式同步生效）</span>
                              <span className="sp" />
                              <span className="link" onClick={() => setSel(`s:${stKey}`)}>更多样式项 →</span>
                            </div>
                            <span className="lbl">字体</span>
                            <input className="inp" list="out-fonts" value={st.font} onChange={(e) => updSt(stKey, { font: e.target.value })} />
                            <span className="lbl">字号</span>
                            <div className="row">
                              <input type="range" min={14} max={120} value={st.size}
                                     onChange={(e) => updSt(stKey, { size: Number(e.target.value) })}
                                     onMouseUp={(e) => e.currentTarget.blur()} />
                              <span className="dim" style={{ width: 28 }}>{st.size}</span>
                            </div>
                            <span className="lbl">颜色描边</span>
                            <div className="row wrap">
                              <input type="color" value={st.color} title="文字颜色" onChange={(e) => { updSt(stKey, { color: e.target.value }); e.currentTarget.blur(); }} />
                              <label className="row dim"><input type="checkbox" checked={st.bold} onChange={(e) => { updSt(stKey, { bold: e.target.checked }); e.currentTarget.blur(); }} />粗体</label>
                              {!st.box && (
                                <>
                                  <span className="dim" style={{ marginLeft: 6 }}>描边</span>
                                  <input type="color" value={st.outline_color} title="描边颜色" onChange={(e) => { updSt(stKey, { outline_color: e.target.value }); e.currentTarget.blur(); }} />
                                  <input type="range" style={{ maxWidth: 90 }} min={0} max={8} step={0.2} value={st.outline}
                                         onChange={(e) => updSt(stKey, { outline: Number(e.target.value) })}
                                         onMouseUp={(e) => e.currentTarget.blur()} />
                                  <span className="dim">{st.outline}</span>
                                </>
                              )}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
                <datalist id="out-fonts">{FONTS.map((f) => <option key={f} value={f} />)}</datalist>
              </div>
            </>
          );
        })()}
        <span className="lbl">单条覆盖</span>
        <label className="row">
          <input type="checkbox" checked={p.follow_cue_layout ?? true} onChange={(e) => updP({ follow_cue_layout: e.target.checked })} />
          响应审校页里给单条 / 单段手动指定的版式<span className="dim">（纯译文 SRT 建议关闭）</span>
        </label>
      </div>
      <div style={{ marginTop: 12 }}>
        <div className="row" style={{ marginBottom: 6 }}>
          <b style={{ fontSize: 12.5 }}>按字幕类型映射</b>
          <span className="hint">为歌词、旁白、说明等类型指定专用版式，或设为不输出</span>
        </div>
        <div className="kv" style={{ gridTemplateColumns: "84px 1fr", gap: "6px 10px" }}>
          {Object.entries(TYPE_LBL).map(([typ, lbl]) => {
            const v = tmap[typ] ?? "";
            return (
              <div key={typ} style={{ display: "contents" }}>
                <span className="lbl">{lbl}</span>
                <div className="row">
                  <select className="inp" style={{ minWidth: 180 }} value={v} onChange={(e) => setTypeLayout(typ, e.target.value)}>
                    <option value="">跟随默认（{p.default_layout}）</option>
                    {v && v !== "off" && !r.layouts[v] && <option value={v}>{v}（没有这个版式）</option>}
                    {layoutNames.map((n) => <option key={n} value={n}>{n} · {layoutSummary(r.layouts[n])}</option>)}
                    <option value="off">不输出</option>
                  </select>
                  {v && v !== "off" && r.layouts[v] && <span className="link" onClick={() => setSel(`l:${v}`)}>编辑 →</span>}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>

    <div className="card">
      <h3>排版</h3>
      <div className="kv">
        <span className="lbl">最多行数</span>
        <div className="seg">{[1, 2, 3].map((n) => <button key={n} className={p.max_lines === n ? "on" : ""} onClick={() => updP({ max_lines: n })}>{n}</button>)}</div>
        <span className="lbl">避开硬字幕</span>
        <label className="row"><input type="checkbox" checked={p.avoid_hardsub} onChange={(e) => updP({ avoid_hardsub: e.target.checked })} />画面下方已经有字时，常规底部字幕往上让</label>
        <span className="lbl">同时出现</span>
        <div className="row">
          <div className="seg">{([["stack", "分开显示"], ["merge", "合成一屏"]] as const).map(([v, t]) =>
            <button key={v} className={(p.simultaneous ?? "stack") === v ? "on" : ""} onClick={() => updP({ simultaneous: v })}>{t}</button>)}</div>
          <span className="hint">{(p.simultaneous ?? "stack") === "stack" ? "几条几乎同时开始时，每条单独一块、上下错开" : "放在同一屏里，每条的译文和原文仍挨在一起"}</span>
        </div>
        {p.format === "ass" && (
          <>
            <span className="lbl">滚动字幕</span>
            <div className="col" style={{ gap: 4 }}>
              <div className="row">
                <div className="seg">
                  {([[false, "普通固定位置"], [true, "跟随原片滚动（\\move）"]] as const).map(([v, t]) => (
                    <button key={String(v)} className={Boolean(p.scroll_move) === v ? "on" : ""} onClick={() => updP({ scroll_move: v })}>{t}</button>
                  ))}
                </div>
              </div>
              <span className="hint">
                {p.scroll_move
                  ? "适用：片尾演职员表与底部新闻/信息跑马灯——译文贴在原滚动条带旁按相同方向和速度同步滑过画面（避免多条同时在屏堆成高塔；建议配合「处理 › 全景长条拼接」获得最准起止时间）"
                  : "适用：常规阅读习惯或滚速较快的画面——与其他说明字幕一样固定位置显示（多条时间重叠时自动上下错开）"}
              </span>
            </div>
          </>
        )}
      </div>
    </div>
  </>);
}

// ---------------- 版式 ----------------
function LayoutEditor({ r, update, setSel, doc, name, li, setLi }: {
  r: R; update: Upd; setSel: (s: string) => void; doc: ConfigDoc; name: string; li: number; setLi: (k: number) => void;
}) {
  const s = useStore();
  const ly = r.layouts[name];
  const [nm, setNm] = useState(name);
  const [del, setDel] = useState(false);
  useEffect(() => { setNm(name); setLi(0); }, [name]);  // eslint-disable-line react-hooks/exhaustive-deps
  const src = s.data?.src ?? String(doc.effective.project?.source ?? "auto");
  const targets: string[] = s.data?.targets ?? doc.effective.project?.targets ?? [];
  const pack = (code: string) => s.langs.find((x) => x.code === code);
  const used = layoutUsedBy(r, name);
  const fb = name === r.fallback_layout;
  const facKey = ly.base && doc.factoryLayouts[ly.base] ? ly.base : doc.factoryLayouts[name] ? name : "";
  const fac = facKey ? doc.factoryLayouts[facKey] : null;
  const upd = (patch: Partial<Layout>) => update((x) => ({ ...x, layouts: { ...x.layouts, [name]: { ...x.layouts[name], ...patch } } }));
  const updLayers = (layers: Layer[]) => upd({ layers });
  const unsaved = useUnsaved();
  const tplLayouts = doc.template?.effective?.render?.layouts as Record<string, Layout> | undefined;
  const tplHas = !!tplLayouts?.[name];
  const tplMod = doc.kind === "episode" && !!templateChange(doc, ["render", "layouts", name]);
  const layer = ly.layers[li];
  const layerLang = (l: Layer) => (l.role === "original" ? src : l.role === "translation" ? l.lang || targets[0] : l.of === "original" ? src : l.of);
  const styleNames = Object.keys(r.styles);

  const rename = () => {
    const n = nm.trim();
    if (n === name) return;
    if (!n || n.includes(",") || n === "off") { s.toast("版式名不能是空的、不能有逗号，也不能叫 off"); setNm(name); return; }
    if (r.layouts[n]) { s.toast(`已经有叫「${n}」的版式了`); setNm(name); return; }
    update((x) => renameLayout(x, name, n));
    setSel(`l:${n}`);
  };
  const moveTo = (k: number, to: number) => {
    if (to < 0 || to >= ly.layers.length || to === k) return;
    const ls = [...ly.layers];
    const [m] = ls.splice(k, 1);
    ls.splice(to, 0, m);
    updLayers(ls);
    setLi(to);
  };
  const rows = useRef<(HTMLDivElement | null)[]>([]);
  const [drag, setDrag] = useState<{ k: number; to: number } | null>(null);
  const startDrag = (k: number, e: React.PointerEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    let to = k;
    setDrag({ k, to });
    const move = (ev: PointerEvent) => {
      const idx = rows.current.slice(0, ly.layers.length).findIndex((el) => { const rc = el?.getBoundingClientRect(); return rc && ev.clientY < rc.top + rc.height / 2; });
      to = idx < 0 ? ly.layers.length : idx;
      setDrag({ k, to });
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      setDrag(null);
      moveTo(k, to > k ? to - 1 : to);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  const dropLine = (k: number) => !!drag && drag.to === k && drag.to !== drag.k && drag.to !== drag.k + 1;
  const isVert = ly.vertical === "vertical";
  const textAlignOpts: [Layout["text_align"], string][] = isVert
    ? [["auto", "默认"], ["start", "顶对齐"], ["center", "居中"], ["end", "底对齐"]]
    : [["auto", "默认"], ["start", "左对齐"], ["center", "居中"], ["end", "右对齐"]];

  return (<>
    <div className="card">
      <div className="row" style={{ marginBottom: 12 }}>
        <h2 className="ed-title">版式</h2>
        {fb && <span className="chip">兜底版式</span>}
        <span className="sp" />
        <button className="btn sm" onClick={() => { let n = 2; while (r.layouts[`${name}${n}`]) n++; update((x) => ({ ...x, layouts: { ...x.layouts, [`${name}${n}`]: { ...structuredClone(ly), base: "" } } })); setSel(`l:${name}${n}`); }}>复制</button>
        <button className="btn sm ghost" disabled={fb} title={fb ? "字幕文件找不到版式时用它。先把别的版式设成兜底，才能删这个" : ""} onClick={() => setDel(true)}>删除</button>
      </div>
      <div className="kv">
        <span className="lbl">名字</span>
        <div className="col" style={{ gap: 3 }}>
          <input className="inp" style={{ maxWidth: 220 }} value={nm} onChange={(e) => setNm(e.target.value)} onBlur={rename} onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
          <span className="hint">可以用中文（如“歌词”“旁白”），不能有逗号。改名时，引用它的字幕文件一起改。</span>
        </div>
        <span className="lbl">来自</span>
        <span className="muted">{fac ? `出厂版式「${facKey}」${FACTORY_LAYOUT_LBL[facKey] ? `（${FACTORY_LAYOUT_LBL[facKey]}）` : ""}` : "自己新建"}</span>
      </div>
      <div className="row wrap restore">
        <span className="dim">恢复：</span>
        {doc.kind === "episode" && doc.template?.kind && (
          <button className={`btn sm${tplMod ? " tplb" : ""}`} disabled={!tplHas || !tplMod || unsaved}
                  title={!tplHas ? "模板里没有这个版式" : !tplMod ? "和模板里一样" : "变回模板里的样子"}
                  onClick={() => doc.applyTemplate?.([["render", "layouts", name]], "episode")}>恢复成模板里的样子</button>)}
        <button className="btn sm" disabled={!fac} title={fac ? "变回软件自带的样子（名字不变）" : "自己新建的版式没有出厂值"}
                onClick={() => fac && upd({ ...structuredClone(fac), base: facKey === name ? "" : facKey })}>恢复出厂{fac ? `（${facKey}）` : ""}</button>
        <span className="sp" />
        {!fb && <button className="btn sm ghost" onClick={() => update((x) => ({ ...x, fallback_layout: name }))}>设为兜底版式</button>}
      </div>
    </div>

    <div className="card">
      <div className="row" style={{ marginBottom: 8 }}><h3 style={{ margin: 0 }}>图层</h3><span className="hint">从上到下 = 画面中从上到下（拖动左侧把手可调换原文/译文顺序）</span></div>
      <div className={`stack${drag ? " dragging" : ""}${dropLine(ly.layers.length) ? " drop-end" : ""}`}>
        {ly.layers.map((l, k) => (
          <div key={k} ref={(el) => { rows.current[k] = el; }} className={`lay${k === li ? " sel" : ""}${drag?.k === k ? " moving" : ""}${dropLine(k) ? " drop-before" : ""}`}>
            <div className="lh" onClick={() => setLi(k)}>
              <span className="grip" tabIndex={0} title="拖动调整上下顺序（也可以选中后按 ↑ ↓）" onPointerDown={(e) => startDrag(k, e)} onClick={(e) => e.stopPropagation()}
                    onKeyDown={(e) => { if (e.key === "ArrowUp" || e.key === "ArrowDown") { e.preventDefault(); moveTo(k, k + (e.key === "ArrowUp" ? -1 : 1)); } }}>⠿</span>
              <b>{ROLE_LBL[l.role]}</b><span className="dim">{langName(layerLang(l) ?? "", s.langs)}</span>
              <span className={`chip${r.styles[l.style] ? "" : " warn"}`} title={r.styles[l.style] ? "" : `没有这个样式，会用兜底样式「${r.fallback_style}」`}>{l.style}</span>
              {l.annotate.kind !== "none" && <span className="chip">{ANN_LBL[l.annotate.kind]}</span>}
              <span className="sp" />
              <div className="seg" onClick={(e) => e.stopPropagation()}>
                {(l.role === "original" ? (["on", "auto", "off"] as const) : (["on", "off"] as const)).map((v) =>
                  <button key={v} className={l.show === v ? "on" : ""} title={v === "auto" ? "画面上已经有原文硬字幕时不重复显示" : ""}
                          onClick={() => updLayers(ly.layers.map((x, m) => (m === k ? { ...x, show: v } : x)))}>{{ on: "开", auto: "自动", off: "关" }[v]}</button>)}
              </div>
              <button className="del" title="删除图层" onClick={(e) => { e.stopPropagation(); updLayers(ly.layers.filter((_, m) => m !== k)); setLi(0); }}>×</button>
            </div>
            {k === li && layer && (
              <div className="lb">
                <div className="kv">
                  {l.role === "translation" && (<><span className="lbl">语言</span>
                    <select className="inp" value={l.lang || targets[0] || ""} onChange={(e) => {
                      const pk = pack(e.target.value);
                      updLayers(ly.layers.map((x, m) => (m === k ? { ...x, lang: e.target.value, annotate: pk?.annotations.includes(x.annotate.kind) ? x.annotate : { ...x.annotate, kind: "none" } } : x)));
                    }}>{targets.map((t) => <option key={t} value={t}>{langName(t, s.langs)}</option>)}</select></>)}
                  {l.role === "original" && (<><span className="lbl">语言</span><span className="muted">{src === "auto" ? "源语言（自动判断）" : `${langName(src, s.langs)}（源语言）`}</span></>)}
                  {l.role === "transliteration" && (<><span className="lbl">转写对象</span>
                    <select className="inp" value={l.of} onChange={(e) => updLayers(ly.layers.map((x, m) => (m === k ? { ...x, of: e.target.value } : x)))}>
                      {[["original", src], ...targets.map((t) => [t, t])].filter(([, c]) => pack(c)?.translit).map(([v, c]) =>
                        <option key={v} value={v}>{v === "original" ? "原文" : "译文"}（{langName(c, s.langs)}）→ {pack(c)?.translit}</option>)}
                    </select>
                    {pack(layerLang(l))?.code.startsWith("zh") && (<><span className="lbl">声调</span>
                      <div className="seg">{([["mark", "pīn"], ["number", "pin1"], ["none", "pin"]] as const).map(([v, t]) =>
                        <button key={v} className={l.tone === v ? "on" : ""} onClick={() => updLayers(ly.layers.map((x, m) => (m === k ? { ...x, tone: v } : x)))}>{t}</button>)}</div></>)}</>)}
                  <span className="lbl">样式</span>
                  <div className="row">
                    <select className="inp" value={l.style} onChange={(e) => updLayers(ly.layers.map((x, m) => (m === k ? { ...x, style: e.target.value } : x)))}>
                      {!r.styles[l.style] && <option value={l.style}>{l.style}（没有这个样式）</option>}
                      {styleNames.map((n) => <option key={n} value={n}>{n}</option>)}
                    </select>
                    <span className="link" onClick={() => setSel(`s:${r.styles[l.style] ? l.style : r.fallback_style}`)}>编辑这个样式 →</span>
                  </div>
                  {l.role !== "transliteration" && (<><span className="lbl">每行字数</span>
                    <div className="row"><input type="range" min={0} max={60} value={l.max_chars} onChange={(e) => updLayers(ly.layers.map((x, m) => (m === k ? { ...x, max_chars: Number(e.target.value) } : x)))} />
                      <span className="dim" style={{ width: 70 }}>{l.max_chars || "语言默认"}</span></div></>)}
                </div>
                {l.role !== "transliteration" && <AnnotateBox layer={l} pack={pack(layerLang(l) ?? "")} baseColor={r.styles[l.style]?.color ?? "#ffffff"}
                  onChange={(a) => updLayers(ly.layers.map((x, m) => (m === k ? { ...x, annotate: { ...x.annotate, ...a } } : x)))} />}
              </div>
            )}
          </div>
        ))}
      </div>
      <div className="row wrap" style={{ marginTop: 8 }}>
        <button className="btn sm" onClick={() => { updLayers([...ly.layers, newLayer("translation", r.fallback_style)]); setLi(ly.layers.length); }}>＋ 译文层</button>
        <button className="btn sm" onClick={() => { updLayers([...ly.layers, newLayer("original", r.styles.sub ? "sub" : r.fallback_style)]); setLi(ly.layers.length); }}>＋ 原文层</button>
        <button className="btn sm" onClick={() => { updLayers([...ly.layers, newLayer("transliteration", r.styles.translit ? "translit" : r.fallback_style)]); setLi(ly.layers.length); }}>＋ 转写层</button>
      </div>
    </div>

    <div className="card">
      <h3>位置与排布</h3>
      <div className="kv">
        <span className="lbl">画面位置</span>
        <div className="col" style={{ gap: 6 }}>
          <div className="seg">
            {(["bottom", "near", "dock"] as const).map((pl) => (
              <button key={pl} className={ly.placement === pl ? "on" : ""} onClick={() => upd({ placement: pl })}>{PLACEMENT_LBL[pl]}</button>
            ))}
          </div>
          {ly.placement === "dock" && (
            <div className="aligngrid" style={{ maxWidth: 260 }}>
              {ALIGN_PRESETS.map(([an, short, tip]) => (
                <button key={an} className={`btn sm${(ly.align ?? 2) === an ? " pri" : ""}`} title={tip} onClick={() => upd({ align: an })}>{short}</button>
              ))}
            </div>
          )}
          <span className="hint">
            {ly.placement === "bottom" ? "常规底部：自动避开画面硬字幕，后一句开始时前一句自动结束"
              : ly.placement === "near" ? "贴原文旁：优先贴在对应画面字旁边（没有画面框时退回顶部正中）"
              : "固定停靠在画面九宫格位置，同停靠点重叠时自动顺延叠放，不截断底部台词"}
          </span>
        </div>
        <span className="lbl">对齐方式</span>
        <div className="seg">
          {textAlignOpts.map(([v, lbl]) => (
            <button key={v} className={(ly.text_align ?? "auto") === v ? "on" : ""} onClick={() => upd({ text_align: v })}>{lbl}</button>
          ))}
        </div>
        <span className="lbl">排布方向</span>
        <div className="seg">
          {([["auto", "自动（竖排字旁竖排）"], ["horizontal", "横排"], ["vertical", "竖排"]] as const).map(([v, lbl]) => (
            <button key={v} className={(ly.vertical ?? "auto") === v ? "on" : ""} onClick={() => upd({ vertical: v })}>{lbl}</button>
          ))}
        </div>
      </div>
    </div>

    <div className="card">
      <h3>用在 {used.length} 处 <span className="dim" style={{ fontWeight: 400 }}>改这里，这些字幕文件一起变</span></h3>
      <div className="usedby">
        {used.map((u, k) => <div key={k}>{u.label}<span className="sp" /><span className="link" onClick={() => setSel(u.sel)}>去看 →</span></div>)}
        {fb && <div className="muted">兜底：字幕文件或单条字幕指定的版式不存在时用它</div>}
        {!used.length && !fb && <div className="dim">没有字幕文件在用（仍可在审校页手动指定给单条字幕）。</div>}
      </div>
    </div>

    {del && <DeleteLayout r={r} name={name} fac={facKey} onClose={() => setDel(false)} onDelete={(rep) => {
      update((x) => deleteLayout(x, name, rep));
      setDel(false);
      setSel(`l:${rep ?? r.fallback_layout}`);
    }} />}
  </>);
}

function renameLayout(x: R, from: string, to: string): R {
  const layouts = Object.fromEntries(Object.entries(x.layouts).map(([k, v]) => (k === from ? [to, { ...v, base: v.base || (from in FACTORY_LAYOUT_LBL ? from : v.base) }] : [k, v])));
  return { ...x, layouts, fallback_layout: x.fallback_layout === from ? to : x.fallback_layout, profiles: replaceLayoutRefs(x.profiles, from, to) };
}

function deleteLayout(x: R, name: string, rep: string | null): R {
  const layouts = { ...x.layouts };
  delete layouts[name];
  return { ...x, layouts, profiles: rep ? replaceLayoutRefs(x.profiles, name, rep) : x.profiles };
}

function replaceLayoutRefs(profiles: Profile[], from: string, to: string): Profile[] {
  return profiles.map((p) => ({
    ...p,
    default_layout: p.default_layout === from ? to : p.default_layout,
    type_layouts: Object.fromEntries(Object.entries(p.type_layouts ?? {}).map(([t, v]) => [t, v === from ? to : v])),
  }));
}

function DeleteLayout({ r, name, fac, onClose, onDelete }: { r: R; name: string; fac: string; onClose: () => void; onDelete: (rep: string | null) => void }) {
  const used = layoutUsedBy(r, name);
  const others = Object.keys(r.layouts).filter((k) => k !== name);
  const [rep, setRep] = useState(others.includes(r.fallback_layout) ? r.fallback_layout : others[0]);
  return <Modal onClose={onClose}>
    <h3>删除版式「{name}」</h3>
    {used.length ? (<>
      <div className="hint" style={{ marginBottom: 8 }}>还有 {used.length} 处在用：</div>
      <div className="usedby" style={{ marginBottom: 10 }}>{used.map((u, k) => <div key={k}>{u.label}</div>)}</div>
      <div className="kv"><span className="lbl">改用</span>
        <select className="inp" value={rep} onChange={(e) => setRep(e.target.value)}>{others.map((k) => <option key={k} value={k}>{k}</option>)}</select></div>
    </>) : <div className="hint">没有字幕文件在用，可以直接删。</div>}
    <div className="hint" style={{ marginTop: 8 }}>{fac ? `删了以后要用，可以“＋ 新版式 › 从出厂版式添加”把「${fac}」加回来。` : "这是自己新建的版式，删了就没有了。"}</div>
    <div className="row" style={{ marginTop: 12, justifyContent: "flex-end" }}>
      <button className="btn" onClick={onClose}>取消</button>
      <button className="btn pri" onClick={() => onDelete(used.length ? rep : null)}>{used.length ? "替换并删除" : "删除"}</button>
    </div>
  </Modal>;
}

function AnnotateBox({ layer, pack, baseColor, onChange }: { layer: Layer; pack?: LangInfo; baseColor: string; onChange: (a: Partial<Annotate>) => void }) {
  const a = layer.annotate;
  if (!pack?.annotations.length) return <div className="hint" style={{ marginTop: 8 }}>{pack?.name ?? "这门语言"}没有可用的注音。</div>;
  return (
    <div className="kv" style={{ marginTop: 10 }}>
      <span className="lbl">注音</span>
      <div className="seg">{["none", ...pack.annotations].map((k) => <button key={k} className={a.kind === k ? "on" : ""} onClick={() => onChange({ kind: k as Annotate["kind"] })}>{ANN_LBL[k]}</button>)}</div>
      {a.kind === "furigana" && (<>
        <span className="lbl">范围</span>
        <div className="seg">{([["all", "全部"], ["difficult", "难读"], ["proper", "专有名词"], ["first", "首次出现"]] as const).map(([v, l]) => <button key={v} className={a.scope === v ? "on" : ""} onClick={() => onChange({ scope: v })}>{l}</button>)}</div>
        {a.scope === "difficult" && (<><span className="lbl">简单汉字</span>
          <div className="seg">{([["grade1", "小学一年级"], ["grade2", "一、二年级"]] as const).map(([v, l]) => <button key={v} className={a.easy_kanji === v ? "on" : ""} onClick={() => onChange({ easy_kanji: v })}>{l}</button>)}</div>
          <span className="lbl">已会的词</span><input className="inp ja" placeholder="用空格分隔，这些词不注音" value={a.known_words.join(" ")} onChange={(e) => onChange({ known_words: e.target.value.split(/\s+/).filter(Boolean) })} /></>)}
        <span className="lbl">文字</span>
        <div className="seg">{([["hiragana", "ひらがな"], ["katakana", "カタカナ"], ["romaji", "romaji"]] as const).map(([v, l]) => <button key={v} className={a.script === v ? "on" : ""} onClick={() => onChange({ script: v })}>{l}</button>)}</div>
        <span className="lbl">数字</span><label className="row dim"><input type="checkbox" checked={a.numbers} onChange={(e) => onChange({ numbers: e.target.checked })} />数字也注音（读音易错）</label>
      </>)}
      {a.kind === "pinyin" && (<><span className="lbl">声调</span>
        <div className="seg">{([["mark", "pīn yīn"], ["number", "pin1 yin1"], ["none", "pin yin"]] as const).map(([v, l]) => <button key={v} className={a.tone === v ? "on" : ""} onClick={() => onChange({ tone: v })}>{l}</button>)}</div></>)}
      {a.kind !== "none" && (<>
        <span className="lbl">大小 / 颜色</span>
        <div className="row"><input type="range" min={0.3} max={0.7} step={0.02} value={a.size} onChange={(e) => onChange({ size: Number(e.target.value) })} />
          <input type="color" value={a.color || baseColor} onChange={(e) => onChange({ color: e.target.value })} />
          {a.color && <button className="btn sm ghost" onClick={() => onChange({ color: "" })}>同底字</button>}</div>
        <span className="lbl">SRT</span>
        <div className="seg">{([["paren", "漢字(かんじ)"], ["none", "不输出"]] as const).map(([v, l]) => <button key={v} className={a.srt === v ? "on" : ""} onClick={() => onChange({ srt: v })}>{l}</button>)}</div>
      </>)}
    </div>
  );
}

function BroadcastEditor({ r, update, doc, bc, subsRead }: { r: R; update: Upd; doc: ConfigDoc; bc: { file: string | null } | null; subsRead: boolean }) {
  const s = useStore();
  const na = doc.kind === "episode" && !bc;
  const stem = (s.summary?.name ?? "视频名").replace(/\.[^.]+$/, "");
  const converted = doc.kind === "episode" && s.summary?.broadcast?.source === "arib" && (s.summary?.meta?.video?.height ?? 0) > 1080;
  return (
    <div className="card">
      <div className="row" style={{ marginBottom: 12 }}><h2 className="ed-title">广播字幕原样</h2>
        <Sw on={r.broadcast && !na} disabled={na} onChange={(v) => update((x) => ({ ...x, broadcast: v }))} /><span className="dim">{na ? "没有广播字幕" : r.broadcast ? "输出" : "不输出"}</span></div>
      <div className="hint" style={{ marginBottom: 10 }}>字幕来自电视广播（4K 的 ARIB-TTML、2K 的 ARIB）时才有：日语原文，位置、字号、颜色、半透明底色、振假名照搬电视上的样子，时间按字幕对时的偏移挪过（还没对时就照字幕数据原样）。
        {converted && <b style={{ color: "var(--warn)" }}> 注意：这个 4K 视频带的是 2K 广播字幕，多半是录制时从 4K 字幕转出来的：符号（➡ ♬ ⚟）会显示成“〓”，每行的位置、说话人的颜色丢了，振假名会变成单独的一整行。建议换成保留 4K 原始字幕的片源（比如 .m2ts）。</b>}
        {na && <b style={{ color: "var(--warn)" }}> {subsRead ? "这个视频的字幕不是电视广播字幕（或者「处理 › 字幕」里没用视频里的字幕）。" : "正在检查视频里有没有电视广播字幕…"}</b>}</div>
      {doc.kind === "episode" && (
        <div className="row" style={{ marginBottom: 12 }}>
          <button className="btn" disabled={na || s.running || !!s.queued} onClick={() => s.exportVideo("broadcast")}>现在导出</button>
          <span className="dim">不用先跑完整个流程，只读视频里的广播字幕（几十秒到一两分钟）</span>
        </div>)}
      <div className="kv">
        <span className="lbl">文件名</span><span className="muted">{bc?.file ?? `${stem}.ja-broadcast.ass`}</span>
        <span className="lbl">字体</span>
        <div className="row"><input className="inp" list="out-fonts" placeholder="自动（圆体 > 等宽的日文字体）" value={r.broadcast_font} onChange={(e) => update((x) => ({ ...x, broadcast_font: e.target.value }))} /></div>
      </div>
      <datalist id="out-fonts">{FONTS.map((f) => <option key={f} value={f} />)}</datalist>
    </div>
  );
}

// ---------------- 视频 ----------------
function VideoEditor({ r, update, doc, mode, bc }: { r: R; update: Upd; doc: ConfigDoc; mode: "mux" | "burn"; bc: { file: string | null } | null }) {
  const s = useStore();
  const vc = r.video;
  const setV = (patch: Partial<Video>) => update((x) => ({ ...x, video: { ...x.video, ...patch } }));
  const hasBc = doc.kind !== "episode" || !!bc;
  const rows = [
    ...r.profiles.filter((p) => p.enabled).map((p) => ({ id: p.name, label: p.name, fmt: p.format.toUpperCase() })),
    ...(r.broadcast && hasBc ? [{ id: "broadcast", label: "广播字幕原样", fmt: "ASS" }] : []),
  ];
  const ids = rows.map((x) => x.id);
  const muxed = (vc.profiles.length ? vc.profiles : ids.filter((id) => id !== "broadcast" || vc.broadcast)).filter((id) => ids.includes(id));
  const setMux = (id: string, on: boolean) => { const base = vc.profiles.length ? vc.profiles : muxed; setV({ profiles: on ? [...base.filter((x) => x !== id), id] : base.filter((x) => x !== id) }); };
  const defId = muxed.includes(vc.default) ? vc.default : rows.find((x) => muxed.includes(x.id))?.id;
  const burnId = ids.includes(vc.burn) ? vc.burn : rows.find((x) => x.id !== "broadcast" && x.fmt === "ASS")?.id;
  const episode = doc.kind === "episode";
  const ready = episode && !!s.data?.cues.length && !s.running && !s.queued;
  const p = s.progress && s.progress.stage === mode ? s.progress : null;
  const done = s.summary?.videos?.[mode];
  const stem = (s.summary?.name ?? "视频名").replace(/\.[^.]+$/, "");
  const auto = vc.mode === mode;
  return (<>
    <div className="card">
      <div className="row" style={{ marginBottom: 12 }}>
        <h2 className="ed-title">{mode === "mux" ? "封装 MKV" : "压制硬字幕"}</h2><span className="sp" />
        {episode && <button className="btn" disabled={!ready || (mode === "burn" && !s.summary?.meta?.video)} title={!s.data?.cues.length ? "先运行出字幕" : ""}
                            onClick={() => s.exportVideo(mode)}>现在{mode === "mux" ? "封装" : "压制"}</button>}
      </div>
      <div className="kv">
        <span className="lbl">运行完自动</span>
        <div className="row"><Sw on={auto} onChange={(v) => setV({ mode: v ? mode : "off" })} />
          <span className="hint">{mode === "mux" ? "字幕轨 + 用到的字体放进 MKV，不重新编码，几秒完成" : "字幕画进画面，任何播放器都能看，要重新编码，比较慢"}
            {!auto && vc.mode !== "off" ? `（现在是运行完自动${vc.mode === "mux" ? "封装" : "压制"}，打开这个会换成这个）` : ""}</span></div>
        <span className="lbl">输出到</span><span className="muted">{stem}.{mode === "mux" ? "sub.mkv" : "hardsub.mp4"}{done ? <span className="chip ok" style={{ marginLeft: 8 }}>已输出</span> : null}</span>
      </div>
      {p && s.running && (
        <div className="row" style={{ marginTop: 10 }}>
          <div className="pbar" style={{ flex: 1 }}><div style={{ width: `${pct(p)}%` }} /></div>
          <span className="dim">{STAGE_LBL[p.stage] ?? p.stage} {pct(p)}%</span><button className="btn sm" onClick={s.cancel}>取消</button>
        </div>
      )}
    </div>
    <div className="card">
      <h3>{mode === "mux" ? "放进哪些字幕" : "压哪一个"}</h3>
      {rows.length === 0 ? <div className="dim">没有要输出的字幕文件：在左边打开一个字幕文件的开关。</div> : (
        <table className="tb"><thead><tr><th style={{ width: 80 }}>{mode === "mux" ? "放进 MKV" : ""}</th><th>字幕文件</th>{mode === "mux" && <th>默认轨</th>}</tr></thead><tbody>
          {rows.map((x) => (
            <tr key={x.id}>
              <td>{mode === "mux" ? <input type="checkbox" checked={muxed.includes(x.id)} onChange={(e) => setMux(x.id, e.target.checked)} />
                : <input type="radio" name="burn" checked={burnId === x.id} onChange={() => setV({ burn: x.id })} />}</td>
              <td>{x.label} <span className="dim">· {x.fmt}</span>{mode === "burn" && x.fmt === "SRT" && <span className="hint">（用默认版式第一个图层的样式）</span>}</td>
              {mode === "mux" && <td><input type="radio" name="vdefault" disabled={!muxed.includes(x.id)} checked={defId === x.id} onChange={() => setV({ default: x.id })} /></td>}
            </tr>
          ))}
        </tbody></table>)}
      <div className="hint" style={{ marginTop: 6 }}>只列出要输出的字幕文件；不输出的在左边打开开关后才会出现在这里。</div>
    </div>
    <div className="card">
      <h3>{mode === "mux" ? "封装选项" : "编码"}</h3>
      <div className="kv">
        {mode === "mux" ? (<>
          <span className="lbl">字体</span>
          <select className="inp" value={vc.fonts} onChange={(e) => setV({ fonts: e.target.value })}>{Object.entries(FONTS_LBL).map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
          <span className="lbl">原有字幕轨</span>
          <label className="row"><input type="checkbox" checked={vc.keep_subs} onChange={(e) => setV({ keep_subs: e.target.checked })} />保留原视频里的字幕轨</label>
        </>) : (<>
          <span className="lbl">编码</span>
          <select className="inp" value={vc.encoder} onChange={(e) => setV({ encoder: e.target.value })}>{ENCODERS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
          <span className="lbl">画质</span>
          <div className="row"><input type="range" min={14} max={32} step={1} value={vc.quality} onChange={(e) => setV({ quality: Number(e.target.value) })} />
            <span className="dim">{vc.quality} · 越小越清晰，常用 18~23</span></div>
          <span className="lbl">尺寸</span>
          <select className="inp" value={vc.height} onChange={(e) => setV({ height: Number(e.target.value) })}>
            {[[0, "原尺寸"], [2160, "2160p"], [1080, "1080p"], [720, "720p"], [480, "480p"]].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
          <span className="lbl">色深</span>
          <select className="inp" value={vc.bit_depth ?? "auto"} onChange={(e) => setV({ bit_depth: e.target.value as Video["bit_depth"] })}>
            <option value="auto">自动（默认 8-bit；H.265 转 709 时用 10-bit）</option>
            <option value="8">8-bit（yuv420p，兼容性最好）</option>
            <option value="10">10-bit（Main 10 / 减少断层）</option>
          </select>
          <span className="lbl">色彩空间</span>
          <select className="inp" value={vc.color_709 ?? "off"} onChange={(e) => setV({ color_709: e.target.value as Video["color_709"] })}>
            <option value="off">保持原样</option>
            <option value="auto">BT.2020 SDR 自动转 BT.709（zscale 线性光）</option>
            <option value="force">强制按 BT.2020 SDR 转 BT.709</option>
          </select>
          <span className="lbl">断点续传</span>
          <div>
            <label className="row">
              <input type="checkbox" checked={!!vc.resumable} onChange={(e) => setV({ resumable: e.target.checked })} />
              分段压制（每 5 分钟一段，中断重启可续压）
            </label>
            <div className="hint" style={{ marginTop: 4 }}>适合 4K / 长视频；压制期间会占用额外临时空间，完成后自动清理</div>
          </div>
          <span className="lbl">自定义参数</span>
          <div>
            <input className="inp" style={{ width: "100%" }} value={vc.extra_args ?? ""}
                   onChange={(e) => setV({ extra_args: e.target.value })}
                   placeholder="-preset p6 -b:v 25M -maxrate 50M -spatial-aq 1 -bf 3" />
            <div className="hint" style={{ marginTop: 4 }}>可选，附加给 FFmpeg；同名参数自动替换默认值</div>
          </div>
          <span className="lbl">附加滤镜</span>
          <input className="inp" value={vc.extra_vf ?? ""} onChange={(e) => setV({ extra_vf: e.target.value })}
                 placeholder="可选，例如 hqdn3d=1.5:1.5:6:6（拼在字幕滤镜前）" />
        </>)}
      </div>
    </div>
  </>);
}

// ---------------- 样式 ----------------
function StyleEditor({ r, update, setSel, doc, name }: { r: R; update: Upd; setSel: (s: string) => void; doc: ConfigDoc; name: string }) {
  const s = useStore();
  const st = r.styles[name];
  const [nm, setNm] = useState(name);
  const [del, setDel] = useState(false);
  useEffect(() => setNm(name), [name]);
  const used = styleUsedBy(r, name);
  const fb = name === r.fallback_style;
  const facKey = st.base && doc.factory[st.base] ? st.base : doc.factory[name] ? name : "";
  const fac = facKey ? doc.factory[facKey] : null;
  const upd = (patch: Partial<Style>) => update((x) => ({ ...x, styles: { ...x.styles, [name]: { ...x.styles[name], ...patch } } }));
  const unsaved = useUnsaved();
  const tplStyles = doc.template?.effective?.render?.styles as Record<string, Style> | undefined;
  const tplHas = !!tplStyles?.[name];
  const tplMod = doc.kind === "episode" && !!templateChange(doc, ["render", "styles", name]);
  const rename = () => {
    const n = nm.trim();
    if (n === name) return;
    if (!n || n.includes(",")) { s.toast("样式名不能是空的，也不能有逗号"); setNm(name); return; }
    if (r.styles[n]) { s.toast(`已经有叫「${n}」的样式了`); setNm(name); return; }
    update((x) => renameStyle(x, name, n));
    setSel(`s:${n}`);
  };
  return (<>
    <div className="card">
      <div className="row" style={{ marginBottom: 12 }}>
        <h2 className="ed-title">样式</h2>
        {fb && <span className="chip">兜底样式</span>}
        <span className="sp" />
        <button className="btn sm" onClick={() => { let n = 2; while (r.styles[`${name}${n}`]) n++; update((x) => ({ ...x, styles: { ...x.styles, [`${name}${n}`]: { ...st } } })); setSel(`s:${name}${n}`); }}>复制</button>
        <button className="btn sm ghost" disabled={fb} title={fb ? "图层找不到样式时用它。先把别的样式设成兜底，才能删这个" : ""} onClick={() => setDel(true)}>删除</button>
      </div>
      <div className="kv">
        <span className="lbl">名字</span>
        <div className="col" style={{ gap: 3 }}>
          <input className="inp" style={{ maxWidth: 220 }} value={nm} onChange={(e) => setNm(e.target.value)} onBlur={rename} onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
          <span className="hint">就是 ASS 里的样式名，可以用中文（不能有逗号）。改名时，用它的版式图层一起改。</span>
        </div>
        <span className="lbl">来自</span>
        <span className="muted">{fac ? `出厂样式「${facKey}」${FACTORY_STYLE_LBL[facKey] ? `（${FACTORY_STYLE_LBL[facKey]}）` : ""}` : "自己新建"}</span>
        <span className="lbl">字体</span>
        <input className="inp" list="out-fonts" value={st.font} onChange={(e) => upd({ font: e.target.value })} />
        <span className="lbl">字号</span>
        <div className="row"><input type="range" min={14} max={120} value={st.size} onChange={(e) => upd({ size: Number(e.target.value) })} /><span className="dim" style={{ width: 28 }}>{st.size}</span></div>
        <span className="lbl">文字</span>
        <div className="row"><input type="color" value={st.color} onChange={(e) => upd({ color: e.target.value })} />
          <label className="row dim"><input type="checkbox" checked={st.bold} onChange={(e) => upd({ bold: e.target.checked })} />粗</label>
          <label className="row dim"><input type="checkbox" checked={st.italic} onChange={(e) => upd({ italic: e.target.checked })} />斜</label></div>
        <span className="lbl">底色框</span>
        <div className="row wrap"><label className="row dim"><input type="checkbox" checked={!!st.box} onChange={(e) => upd({ box: e.target.checked })} />文字后面垫底色（没有描边）</label>
          {st.box && (<><input type="color" value={st.box_color ?? "#000000"} onChange={(e) => upd({ box_color: e.target.value })} />
            <span className="dim">不透明</span><input type="range" min={0.1} max={1} step={0.05} value={st.box_opacity ?? 0.6} onChange={(e) => upd({ box_opacity: Number(e.target.value) })} />
            <span className="dim">{Math.round((st.box_opacity ?? 0.6) * 100)}%</span></>)}</div>
        <span className="lbl">{st.box ? "框的留边" : "描边"}</span>
        <div className="row">{!st.box && <input type="color" value={st.outline_color} onChange={(e) => upd({ outline_color: e.target.value })} />}
          <input type="range" min={0} max={st.box ? 20 : 8} step={0.2} value={st.outline} onChange={(e) => upd({ outline: Number(e.target.value) })} /><span className="dim">{st.outline}</span></div>
        <span className="lbl">阴影</span>
        <div className="row"><input type="range" min={0} max={6} step={0.5} value={st.shadow} onChange={(e) => upd({ shadow: Number(e.target.value) })} /><span className="dim">{st.shadow}</span></div>
        <span className="lbl">字间距</span>
        <div className="row"><input type="range" min={-4} max={12} step={0.5} value={st.spacing ?? 0} onChange={(e) => upd({ spacing: Number(e.target.value) })} /><span className="dim">{st.spacing ?? 0}</span></div>
      </div>
      <div className="row wrap restore">
        <span className="dim">恢复：</span>
        {doc.kind === "episode" && doc.template?.kind && (
          <button className={`btn sm${tplMod ? " tplb" : ""}`} disabled={!tplHas || !tplMod || unsaved}
                  title={!tplHas ? "模板里没有这个样式" : !tplMod ? "和模板里一样" : "变回模板（作品默认设置 / 预设）里的样子"}
                  onClick={() => doc.applyTemplate?.([["render", "styles", name]], "episode")}>恢复成模板里的样子</button>)}
        <button className="btn sm" disabled={!fac} title={fac ? "变回软件自带的样子（名字不变）" : "自己新建的样式没有出厂值"}
                onClick={() => fac && upd({ ...fac, base: facKey === name ? undefined : facKey })}>恢复出厂{fac ? `（${facKey}）` : ""}</button>
        <span className="sp" />
        {!fb && <button className="btn sm ghost" onClick={() => update((x) => ({ ...x, fallback_style: name }))}>设为兜底样式</button>}
      </div>
    </div>
    <div className="card">
      <h3>用在 {used.length} 处 <span className="dim" style={{ fontWeight: 400 }}>改这里，这些版式一起变</span></h3>
      <div className="usedby">
        {used.map((u, k) => <div key={k}>{u.label}<span className="sp" /><span className="link" onClick={() => setSel(u.sel)}>去看 →</span></div>)}
        {fb && <div className="muted">兜底：图层用的样式不存在时用它</div>}
        {!used.length && !fb && <div className="dim">没有地方在用。可以删掉，以后要用再从出厂样式加回来。</div>}
      </div>
    </div>
    <datalist id="out-fonts">{FONTS.map((f) => <option key={f} value={f} />)}</datalist>
    {del && <DeleteStyle r={r} name={name} fac={facKey} onClose={() => setDel(false)} onDelete={(rep) => {
      update((x) => deleteStyle(x, name, rep));
      setDel(false);
      setSel(`s:${rep ?? r.fallback_style}`);
    }} />}
  </>);
}

function renameStyle(x: R, from: string, to: string): R {
  const styles = Object.fromEntries(Object.entries(x.styles).map(([k, v]) => (k === from ? [to, { ...v, base: v.base || (from in FACTORY_STYLE_LBL ? from : v.base) }] : [k, v])));
  return { ...x, styles, fallback_style: x.fallback_style === from ? to : x.fallback_style, layouts: replaceStyleRefs(x.layouts, from, to) };
}

function deleteStyle(x: R, name: string, rep: string | null): R {
  const styles = { ...x.styles };
  delete styles[name];
  return { ...x, styles, layouts: rep ? replaceStyleRefs(x.layouts, name, rep) : x.layouts };
}

function replaceStyleRefs(layouts: Record<string, Layout>, from: string, to: string): Record<string, Layout> {
  return Object.fromEntries(Object.entries(layouts).map(([k, ly]) => [k, { ...ly, layers: ly.layers.map((l) => (l.style === from ? { ...l, style: to } : l)) }]));
}

function DeleteStyle({ r, name, fac, onClose, onDelete }: { r: R; name: string; fac: string; onClose: () => void; onDelete: (rep: string | null) => void }) {
  const used = styleUsedBy(r, name);
  const others = Object.keys(r.styles).filter((k) => k !== name);
  const [rep, setRep] = useState(others.includes(r.fallback_style) ? r.fallback_style : others[0]);
  return <Modal onClose={onClose}>
    <h3>删除样式「{name}」</h3>
    {used.length ? (<>
      <div className="hint" style={{ marginBottom: 8 }}>还有 {used.length} 处在用：</div>
      <div className="usedby" style={{ marginBottom: 10 }}>{used.map((u, k) => <div key={k}>{u.label}</div>)}</div>
      <div className="kv"><span className="lbl">改用</span>
        <select className="inp" value={rep} onChange={(e) => setRep(e.target.value)}>{others.map((k) => <option key={k} value={k}>{k}</option>)}</select></div>
    </>) : <div className="hint">没有地方在用，可以直接删。</div>}
    <div className="hint" style={{ marginTop: 8 }}>{fac ? `删了以后要用，可以“＋ 新样式 › 从出厂样式添加”把「${fac}」加回来（是出厂的样子，不是现在改过的样子）。` : "这是自己新建的样式，删了就没有了。"}</div>
    <div className="row" style={{ marginTop: 12, justifyContent: "flex-end" }}>
      <button className="btn" onClick={onClose}>取消</button>
      <button className="btn pri" onClick={() => onDelete(used.length ? rep : null)}>{used.length ? "替换并删除" : "删除"}</button>
    </div>
  </Modal>;
}

function CleanEditor({ r, update }: { r: R; update: Upd }) {
  const [text, setText] = useState(r.strip_marks.join(" "));
  return (
    <div className="card">
      <h2 className="ed-title" style={{ marginBottom: 12 }}>文字清理</h2>
      <div className="kv">
        <span className="lbl">去掉的符号</span>
        <div className="col" style={{ gap: 3 }}>
          <input className="inp" value={text} placeholder="例如 ➡" onChange={(e) => { setText(e.target.value); update((x) => ({ ...x, strip_marks: e.target.value.split(/\s+/).filter(Boolean) })); }} />
          <span className="hint">原文、译文里出现这些符号时去掉，空格分隔；对所有字幕文件生效。默认去掉日文字幕行尾表示“接下一条”的 ➡。</span>
        </div>
      </div>
    </div>
  );
}

// ---------------- 预览 ----------------
function OutPreview({ profile, exportable, hl, hlLabel, onCollapse }: {
  profile?: string; exportable?: string; hl?: PreviewHl; hlLabel: string; onCollapse?: () => void;
}) {
  const s = useStore();
  const d = s.data;
  const preview = usePreview(profile);
  const player = useRef<PlayerHandle>(null);
  const [, setTime] = useState(0);
  const onTime = useCallback((t: number) => setTime(t), []);
  const firstT = d ? (d.cues[0]?.start ?? d.subs[0]?.start ?? d.ocr[0]?.start) : undefined;
  const jumped = useRef(false);
  useEffect(() => {
    if (jumped.current || firstT === undefined) return;
    jumped.current = true;
    if (s.pid && lastPos(s.pid) > 0.5) return;
    const t = setTimeout(() => player.current?.seek(firstT + 0.5), 400);
    return () => clearTimeout(t);
  }, [firstT]);
  // 输出页按空格同样支持播停预览画面（防焦点留在滑块/开关上误触）
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (document.querySelector(".modal") || e.defaultPrevented) return;
      const mod = e.ctrlKey || e.metaKey;
      const active = document.activeElement as HTMLElement | null;
      if (e.code === "Space" && !mod && !e.altKey && !isRealTextInput(active)) {
        e.preventDefault();
        if (active && active !== document.body) active.blur?.();
        player.current?.toggle();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);
  if (!d) return <div className="card dim">加载中…</div>;
  const pick = <T,>(xs: T[]) => xs.filter((_, i) => i % Math.max(1, Math.floor(xs.length / 6)) === 0).slice(0, 6);
  const samples = d.cues.length ? pick(d.cues).map((c) => ({ t: c.start + 0.3, label: c.orig.text.slice(0, 8) }))
    : pick(d.subs.length ? d.subs : d.ocr).map((c) => ({ t: c.start + 0.3, label: c.text.slice(0, 8) }));
  return (
    <div className="card outprev">
      <div className="row" style={{ marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>预览</h3>
        <span className="dim">{profile ?? ""}</span>
        {hlLabel && <span className="hint" title="画面上虚线框出来的是正在改的这一项">· 虚线框：{hlLabel}</span>}
        <span className="sp" />
        {onCollapse && <button type="button" className="btn sm ghost" title="收起右侧画面预览，加宽左侧配置区" onClick={onCollapse}>收起预览 ⇥</button>}
      </div>
      <Player ref={player} preview={preview} onTime={onTime} controls hl={hl} />
      {samples.length > 0 && (
        <div className="row wrap" style={{ marginTop: 8 }}>
          <span className="dim">跳到：</span>
          {samples.map((c, i) => <button type="button" key={i} className="btn sm" onClick={(e) => { e.currentTarget.blur(); player.current?.seek(c.t); }}>{fmt(c.t).slice(0, 5)}{c.label ? ` ${c.label}` : ""}</button>)}
        </div>
      )}
      <div className="row" style={{ marginTop: 10 }}>
        {exportable && <button type="button" className="btn sm" onClick={async (e) => {
          e.currentTarget.blur();
          if (!s.pid) return;
          try { const res = await api.export(s.pid, [exportable]); s.toast(`已导出：${res.files.join("、")}`); } catch (err) { s.setError((err as Error).message); }
        }}>仅导出此文件</button>}
        <span className="hint">预览和导出的 ASS 用同一套排版；按空格可播停。</span>
      </div>
    </div>
  );
}
