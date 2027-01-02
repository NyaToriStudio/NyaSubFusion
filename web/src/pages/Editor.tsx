import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, isCancelledError } from "../api";
import { Modal } from "../components/Modal";
import { SongLookupPanel } from "../components/SongLookupModal";
import { TimeJump } from "../components/TimeJump";
import { Player, type PlayerHandle } from "../components/Player";
import { DROP } from "../components/SubtitleOverlay";
import { Timeline } from "../components/Timeline";
import { usePeaks, usePreview } from "../hooks";
import { useStore } from "../store";
import type { AutoEdit, AvoidZone, Candidate, Cue, EditResult, FusedItem, Layout as SubLayout, Profile, SongIdentifyResult, SongItem, SongSheet, VoiceSummary, Word } from "../types";
import { AUTO_KIND, autoEditTip, FLAG_LBL, fmt, fmtHms, langName, openAutoEdits, shownFlags, spkColor, SRC_LBL, TYPE_LBL } from "../util";

type Filter = "all" | "todo" | "flag" | "asr" | "ocr";
const FILTERS: [Filter, string][] = [["all", "全部"], ["todo", "待审校"], ["flag", "已标记"], ["asr", "仅语音"], ["ocr", "含画面字"]];
const FILTER_TEST: Record<Filter, (c: Cue) => boolean> = {
  all: () => true, todo: (c) => c.review === "todo", flag: (c) => c.review === "flag",
  asr: (c) => c.flags.includes("asr_only"), ocr: (c) => c.sources.some((x) => x.startsWith("o")),
};
const REVIEW_LBL = { ok: "已审", todo: "待审校", flag: "已标记" };
// 播放看过自动标已审：连续播过一条字幕、又往后播了这么多秒还没被标记，就当看过没问题
const AUTO_KEY = "nyasub.autoReview";
const FOLLOW_KEY = "nyasub.followPlay";
const loadAuto = () => { try { return { on: true, sec: 3, ...JSON.parse(localStorage.getItem(AUTO_KEY) ?? "{}") }; } catch { return { on: true, sec: 3 }; } };

const RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];
// 画面九宫格停靠位置：[an, 按钮文字, 完整说明]（只管画面位置；块内文字对齐由 text_align 独立控制）
const ALIGN_PRESETS: [number, string, string][] = [
  [7, "↖ 左上", "画面左上角"],
  [8, "↑ 中上", "画面顶部正中"],
  [9, "↗ 右上", "画面右上角"],
  [4, "← 左中", "画面左侧居中"],
  [5, "· 正中", "画面正中央"],
  [6, "→ 右中", "画面右侧居中"],
  [1, "↙ 左下", "画面左下角"],
  [2, "↓ 中下", "画面底部正中"],
  [3, "↘ 右下", "画面右下角"],
];
const MINI_DOCK: [number, string, string][] = [
  [7, "↖", "画面左上角"], [8, "↑", "画面顶部正中"], [9, "↗", "画面右上角"],
  [4, "←", "画面左侧居中"], [5, "·", "画面正中央"], [6, "→", "画面右侧居中"],
  [1, "↙", "画面左下角"], [2, "↓", "画面底部正中"], [3, "↘", "画面右下角"],
];

type InspectorPanels = { styleOv: boolean; ruby: boolean; sources: boolean };
const PANELS_KEY = "nyasub.edPanels";
function loadPanels(): InspectorPanels {
  try {
    const p = JSON.parse(localStorage.getItem(PANELS_KEY) ?? "{}");
    return { styleOv: !!p.styleOv, ruby: !!p.ruby, sources: !!p.sources };
  } catch {
    return { styleOv: false, ruby: false, sources: false };
  }
}

/** 判断当前聚焦元素是否为真正需要输入文字/空格的编辑框（排除 checkbox/radio/range/color/select/button 及时间码框 .tm） */
export function isRealTextInput(el: Element | null): boolean {
  if (!el) return false;
  if (el.tagName === "TEXTAREA" || (el as HTMLElement).isContentEditable) return true;
  if (el.tagName === "INPUT") {
    const inp = el as HTMLInputElement;
    if (inp.classList.contains("tm")) return false;
    const t = (inp.type || "text").toLowerCase();
    return ["text", "search", "number", "password", "url", "email", "tel"].includes(t);
  }
  return false;
}

// 审校页布局：视频占多少（视频和字幕列表分剩下的高度，扣掉播放控制条、时间轴之后）、要不要显示参考轨，记在本机。
// 按剩下的高度分而不是按窗口高度：1080p 的窗口扣掉页头、时间轴只剩一半，按窗口算列表就只剩一两行
const LAYOUTS: [string, number, string][] = [["视频大", 0.7, "视频为主：画面大，列表少几行"], ["均衡", 0.5, "视频和列表差不多"], ["列表大", 0.3, "列表为主：一屏多看几条字幕"]];
const LAYOUT_KEY = "nyasub.edLayout";
const MIN_VIDEO = 120, MIN_LIST = 150;
type Layout = { vs: number; ref: boolean };
function loadLayout(): Layout {
  try {
    const l = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "{}");
    return { vs: typeof l.vs === "number" ? l.vs : 0.5, ref: l.ref ?? true };
  } catch { return { vs: 0.5, ref: true }; }
}
/** 视频的高度（像素）：room 是视频和列表一共能分的高度。 */
const videoHeight = (room: number, vs: number) => Math.round(Math.max(MIN_VIDEO, Math.min(room * vs, room - MIN_LIST)));

/** 读“时:分:秒.毫秒”，也接受“分:秒”或者直接写秒；格式不对返回 null。 */
function parseHms(v: string): number | null {
  const parts = v.trim().replace(/：/g, ":").replace(/[，,]/g, ".").split(":");
  if (!parts[0] || parts.length > 3 || parts.some((x) => !/^\d+(\.\d+)?$/.test(x))) return null;
  return parts.reduce((acc, x) => acc * 60 + Number(x), 0);
}

/** 时间输入框（时:分:秒.毫秒）：像剪辑软件一样是“覆盖输入”——光标点在哪一位，输入的数字就盖掉那一位，自动跳过“:”“.”；
 *  ↑ / ↓ 加减 0.1 秒（Shift 1 秒，Alt 0.01 秒）；回车或离开时保存，Esc 取消；也可以粘贴“分:秒”或秒数。
 *  now 给了就在旁边显示“取当前播放位置”的按钮。 */
function TimeInput({ value, onCommit, now }: { value: number; onCommit: (v: number) => void; now?: number }) {
  const [text, setText] = useState(() => fmtHms(value));
  const ref = useRef<HTMLInputElement>(null);
  const pending = useRef<number | null>(null);   // 改完文字后光标要放的位置（React 更新输入框时会把光标挪到最后）
  useEffect(() => { setText(fmtHms(value)); }, [value]);
  useLayoutEffect(() => {
    if (pending.current !== null && document.activeElement === ref.current) ref.current!.setSelectionRange(pending.current, pending.current);
    pending.current = null;
  });
  const SEP = new Set([2, 5, 8]);  // "00:00:00.000" 里分隔符的位置
  const caret = (p: number) => { pending.current = p; ref.current?.setSelectionRange(p, p); };
  const commit = (t: string) => {
    const v = parseHms(t);
    if (v === null) { setText(fmtHms(value)); return; }  // 格式不对：恢复原来的
    if (Math.abs(v - value) >= 0.0005) onCommit(v);
    else setText(fmtHms(value));
  };
  const nudge = (d: number) => {
    const v = parseHms(text);
    const t = fmtHms(Math.max(0, (v ?? value) + d));
    const p = ref.current?.selectionStart ?? 0;
    setText(t);
    caret(p);
  };
  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    const el = e.currentTarget;
    let p = el.selectionStart ?? 0;
    if (e.key === "Enter") { el.blur(); return; }
    if (e.key === "Escape") { setText(fmtHms(value)); requestAnimationFrame(() => el.blur()); return; }
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      nudge((e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 1 : e.altKey ? 0.01 : 0.1));
      return;
    }
    if (text.length !== 12) return;  // 粘贴了别的格式：按普通文本框编辑，离开时再解析
    if (/^\d$/.test(e.key)) {
      e.preventDefault();
      if (SEP.has(p)) p += 1;
      if (p >= 12) return;
      const t = text.slice(0, p) + e.key + text.slice(p + 1);
      setText(t);
      let q = p + 1;
      if (SEP.has(q)) q += 1;
      caret(q);
      return;
    }
    if (e.key === ":" || e.key === ".") {  // 跳到下一节
      e.preventDefault();
      const q = [3, 6, 9].find((x) => x > p);
      if (q !== undefined) caret(q);
      return;
    }
    if (e.key === "Backspace" || e.key === "Delete") {
      e.preventDefault();
      if (e.key === "Backspace") { p -= 1; if (SEP.has(p)) p -= 1; }
      if (p < 0 || p >= 12 || SEP.has(p)) return;
      setText(text.slice(0, p) + "0" + text.slice(p + 1));
      caret(e.key === "Backspace" ? p : p + 1);
      return;
    }
    if (e.code === "Space") return;  // 空格交给审校页全局播放/暂停处理
    if (e.key.length === 1 && !e.ctrlKey && !e.metaKey) e.preventDefault();  // 其它字符不让输入
  };
  return (
    <span className="tmwrap">
      <input ref={ref} className="inp tm" value={text} spellCheck={false}
             title="时:分:秒.毫秒。点到哪一位直接输入数字覆盖；↑↓ 加减 0.1 秒（Shift 1 秒，Alt 0.01 秒）；回车保存，Esc 取消"
             onChange={(e) => setText(e.target.value)} onKeyDown={onKeyDown} onBlur={() => commit(text)}
             onPaste={(e) => {
               const v = parseHms(e.clipboardData.getData("text"));
               if (v !== null) { e.preventDefault(); setText(fmtHms(v)); }
             }} />
      {now !== undefined && (
        <button className="iconbtn tmnow" title={`取当前播放位置（${fmtHms(now)}）`}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => { setText(fmtHms(now)); onCommit(Math.round(now * 1000) / 1000); }}>⌖</button>
      )}
    </span>
  );
}

export function EditorPage() {
  const s = useStore();
  const d = s.data;
  const [profile, setProfile] = useState<string | undefined>(() => localStorage.getItem("nyasub.edProfile") ?? undefined);
  const preview = usePreview(profile);
  const peaks = usePeaks();
  const player = useRef<PlayerHandle>(null);
  const [time, setTime] = useState(0);
  const [sel, setSel] = useState<string | null>(null);
  const [multiSel, setMultiSel] = useState<string[]>([]);   // Shift/Ctrl 多选：批量设停靠角 / 类型 / 整批重译 / 批量删除
  const multiSelRef = useRef(multiSel);
  multiSelRef.current = multiSel;
  const [batchBusy, setBatchBusy] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const deletingRef = useRef(false);
  const [droppedPreview, setDroppedPreview] = useState<Set<string>>(() => new Set());
  useEffect(() => { setDroppedPreview((prev) => (prev.size ? new Set() : prev)); }, [preview]);
  const shownPreview = useMemo(
    () => (preview && droppedPreview.size ? { ...preview, items: preview.items.filter((it) => !it.cue || !droppedPreview.has(it.cue)) } : preview),
    [preview, droppedPreview],
  );
  const [batchNoteOpen, setBatchNoteOpen] = useState(false);
  const [batchNote, setBatchNote] = useState("");
  const [songAlignOpen, setSongAlignOpen] = useState(false);
  const [speakerTarget, setSpeakerTarget] = useState<Cue | null>(null);
  const [songSheetCue, setSongSheetCue] = useState<Cue | null>(null);
  const [addingCount, setAddingCount] = useState(0);        // 正在通过时间轴新建/翻译中的条数（展示加载提示）
  const [filter, setFilter] = useState<Filter>("all");
  const [showBoxes, setShowBoxes] = useState(false);
  const [drawZone, setDrawZone] = useState(false);
  const [zoneMenu, setZoneMenu] = useState<{ x: number; y: number } | null>(null);
  useEffect(() => {
    if (!zoneMenu) return;
    const close = () => setZoneMenu(null);
    window.addEventListener("mousedown", close);
    window.addEventListener("keydown", close);
    return () => { window.removeEventListener("mousedown", close); window.removeEventListener("keydown", close); };
  }, [zoneMenu]);
  const [shiftOpen, setShiftOpen] = useState(false);
  const [shiftDelta, setShiftDelta] = useState("-0.18");
  const [shiftScope, setShiftScope] = useState<"subs_unmodified" | "selected">("subs_unmodified");
  const [shifting, setShifting] = useState(false);
  const [pps, setPps] = useState(26);
  const [panels, setPanels] = useState<InspectorPanels>(loadPanels);
  const togglePanel = useCallback((k: keyof InspectorPanels) => {
    setPanels((prev) => {
      const next = { ...prev, [k]: !prev[k] };
      try { localStorage.setItem(PANELS_KEY, JSON.stringify(next)); } catch { /* ignore */ }
      return next;
    });
  }, []);
  const [hkOpen, setHkOpen] = useState(false);
  const hkRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!hkOpen) return;
    const close = (e: MouseEvent) => { if (hkRef.current && !hkRef.current.contains(e.target as Node)) setHkOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [hkOpen]);
  const onTime = useCallback((t: number) => setTime(t), []);

  useEffect(() => { if (profile) localStorage.setItem("nyasub.edProfile", profile); }, [profile]);
  const cues = useMemo(() => d?.cues ?? [], [d]);
  const duration = d?.meta?.duration ?? 0;
  const target = d?.targets[0] ?? "zh-Hans";
  const indexMap = useMemo(() => new Map(cues.map((c, i) => [c.id, i + 1])), [cues]);
  const counts = useMemo(
    () => Object.fromEntries(FILTERS.map(([f]) => [f, cues.filter(FILTER_TEST[f]).length])) as Record<Filter, number>,
    [cues],
  );
  const visible = useMemo(() => cues.filter(FILTER_TEST[filter]), [cues, filter]);
  const visibleRef = useRef(visible);
  visibleRef.current = visible;
  const multiSet = useMemo(() => new Set(multiSel), [multiSel]);
  // 清理多选里已经不存在的字幕 ID（如删除、撤销插入或重新加载后）
  useEffect(() => {
    setMultiSel((prev) => {
      if (!prev.length) return prev;
      const next = prev.filter((id) => indexMap.has(id));
      return next.length === prev.length ? prev : next;
    });
  }, [indexMap]);

  const select = useCallback((id: string, seek = true) => {
    setSel(id);
    setMultiSel([]);
    const c = cues.find((x) => x.id === id);
    if (c && seek) player.current?.seek(c.start + Math.min(0.5, (c.end - c.start) / 3));
  }, [cues]);
  const clickRow = useCallback((id: string, e: React.MouseEvent, visible: Cue[]) => {
    if (e.shiftKey && sel) {
      const a = visible.findIndex((x) => x.id === sel);
      const b = visible.findIndex((x) => x.id === id);
      if (a >= 0 && b >= 0) {
        const [lo, hi] = a <= b ? [a, b] : [b, a];
        setMultiSel(visible.slice(lo, hi + 1).map((x) => x.id));
        return;
      }
    }
    if (e.ctrlKey || e.metaKey) {
      setMultiSel((prev) => {
        const base = prev.length ? prev : (sel ? [sel] : []);
        return base.includes(id) ? base.filter((x) => x !== id) : [...base, id];
      });
      setSel(id);
      return;
    }
    select(id);
  }, [sel, select]);
  const onRowClick = useCallback((id: string, e: React.MouseEvent) => clickRow(id, e, visibleRef.current), [clickRow]);
  // 结构修改（拆分 / 合并 / 插入 / 撤销 / 重做）：做完只换掉变了的条目（来源变了才整个重读），选中结果条目
  const edit = useCallback(async (fn: () => Promise<EditResult>, msg?: string): Promise<boolean> => {
    try {
      const r = await fn();
      await s.applyEdit(r);
      if (r.cue) setSel(r.cue.id);
      if (msg) s.toast(msg);
      return true;
    } catch (e) { if (!isCancelledError(e)) s.setError((e as Error).message); return false; }
  }, [s]);
  // 按 cue.id 缓存单条重译 / 重听的进行中状态与结果，避免切换字幕或开启「选中跟随播放」时状态丢失
  const [altsMap, setAltsMap] = useState<Record<string, { orig: string; tr: string }[] | "loading">>({});
  const [heardMap, setHeardMap] = useState<Record<string, { orig: string; tr: string; reason: string; lang: string } | "loading">>({});
  const selRef = useRef(sel);
  selRef.current = sel;
  const runRetranslate = useCallback(async (cue: Cue, idx: number, instruction: string) => {
    if (!s.pid) return;
    const cid = cue.id;
    setAltsMap((m) => ({ ...m, [cid]: "loading" }));
    setHeardMap((m) => { const n = { ...m }; delete n[cid]; return n; });
    try {
      const r = await s.runOp(`重译 #${idx + 1}`, (op) => api.retranslate(s.pid!, cid, { instruction }, op), { detail: "请求大模型生成译文候选…" });
      setAltsMap((m) => ({ ...m, [cid]: r.alts }));
      if (selRef.current !== cid) {
        s.toast(`#${idx + 1} 重译完成（${r.alts.length} 个候选）`, { label: `查看 #${idx + 1}`, run: () => select(cid) });
      }
    } catch (e) {
      setAltsMap((m) => { const n = { ...m }; delete n[cid]; return n; });
      if (!isCancelledError(e)) s.setError((e as Error).message);
    }
  }, [s, select]);
  const runRelisten = useCallback(async (cue: Cue, idx: number, instruction: string) => {
    if (!s.pid) return;
    const cid = cue.id;
    setAltsMap((m) => { const n = { ...m }; delete n[cid]; return n; });
    setHeardMap((m) => ({ ...m, [cid]: "loading" }));
    try {
      const r = await s.runOp(`重听 #${idx + 1}`, (op) => api.relisten(s.pid!, cid, { instruction }, op), { detail: "截取原声与画面…" });
      setHeardMap((m) => ({ ...m, [cid]: r }));
      if (selRef.current !== cid) {
        s.toast(`#${idx + 1} 精听完成`, { label: `查看 #${idx + 1}`, run: () => select(cid) });
      }
    } catch (e) {
      setHeardMap((m) => { const n = { ...m }; delete n[cid]; return n; });
      if (!isCancelledError(e)) s.setError((e as Error).message);
    }
  }, [s, select]);
  // 撤销 / 重做：跳到改动的那一条（闪一下），提示改了什么，提示里可以直接反悔
  const [flash, setFlash] = useState<string | null>(null);
  const undoRedo = useCallback(async (action: "undo" | "redo") => {
    if (!s.pid) return;
    try {
      const r = await api.undoRedo(s.pid, action);
      await s.applyEdit(r);
      const ch = r.changed;
      let where = "";
      if (r.cue) {
        setSel(r.cue.id);
        setFlash(r.cue.id);
        window.setTimeout(() => setFlash(null), 1600);
        player.current?.seek(r.cue.start + Math.min(0.5, (r.cue.end - r.cue.start) / 3));
        where = `${fmt(r.cue.start)}「${r.cue.orig.text.replace(/[｜\n]/g, " ").slice(0, 12)}」的`;
      } else if (ch?.at != null) {
        player.current?.seek(ch.at);
        where = `${fmt(ch.at)} 处的`;
      }
      const back = action === "undo" ? "redo" : "undo";
      s.toast(`${action === "undo" ? "已撤销" : "已重做"}：${where}${ch?.what ?? "修改"}`,
              { label: back === "redo" ? "重做 (Ctrl+Y)" : "撤销 (Ctrl+Z)", run: () => undoRedoRef.current(back) });
    } catch (e) { s.setError((e as Error).message); }
  }, [s]);
  const undoRedoRef = useRef(undoRedo);
  undoRedoRef.current = undoRedo;
  const undo = useCallback(() => undoRedo("undo"), [undoRedo]);
  const redo = useCallback(() => undoRedo("redo"), [undoRedo]);
  // 选中的那一条滚到列表里看得见的地方（撤销、上下条、点时间轴时）
  useEffect(() => {
    if (sel) document.querySelector(`.cuelist tr[data-id="${sel}"]`)?.scrollIntoView({ block: "nearest" });
  }, [sel]);
  // 重复句一致性检查：大模型要一两分钟，期间按钮不能再点
  const [unifying, setUnifying] = useState(false);
  const runUnify = useCallback(async () => {
    if (!s.pid || unifying) return;
    setUnifying(true);
    try {
      const r = await s.runOp("重复句一致性检查", (op) => api.unify(s.pid!, op), { detail: "扫描原文相同或相近的字幕分组…" });
      await s.reload();
      s.toast(!r.groups ? "没有找到译法不一致的字幕"
        : r.changed ? `重复句一致性检查：${r.groups} 组里 ${r.same} 组是同一回事，改了 ${r.changed} 条（已标待审校）`
          : `重复句一致性检查：${r.groups} 组都看过了，不用改`,
              r.changed ? { label: "撤销 (Ctrl+Z)", run: () => undoRedoRef.current("undo") } : undefined);
    } catch (e) { if (!isCancelledError(e)) s.setError((e as Error).message); } finally { setUnifying(false); }
  }, [s, unifying]);
  const insertAt = useCallback(() => {
    if (!s.pid) return;
    const r3 = (x: number) => Math.round(x * 1000) / 1000;
    const raw = player.current?.currentTime() ?? timeRef.current;
    // 播放头紧贴已有字幕结尾（±20ms 内）时对齐到该结尾，避免低精度舍入倒退嵌进前一条尾巴
    let snapEnd: number | null = null, best = 0.02;
    for (const c of cuesRef.current) {
      const d = Math.abs(c.end - raw);
      if (d <= best) { best = d; snapEnd = c.end; }
    }
    const start = r3(snapEnd ?? raw);
    const nextStart = cuesRef.current
      .filter((c) => c.start >= start + 0.4 && c.start < start + 2)
      .reduce((m, c) => Math.min(m, c.start), Infinity);
    const end = r3(Number.isFinite(nextStart) ? nextStart : start + 2);
    edit(() => api.insertCue(s.pid!, { start, end }), "已插入一条空字幕");
  }, [s.pid, edit]);

  // 上一条 / 下一条：在列表里现在显示的（筛选后的）那些里走；选中的不在里面（还没选、被筛掉了）就从播放位置往前 / 往后找
  const step = useCallback((dir: number) => {
    const shown = cues.filter(FILTER_TEST[filter]);
    const i = shown.findIndex((c) => c.id === sel);
    const t = player.current?.currentTime() ?? timeRef.current;
    const n = i >= 0 ? shown[Math.max(0, Math.min(shown.length - 1, i + dir))]
      : dir > 0 ? (shown.find((c) => c.end > t) ?? shown[shown.length - 1])
      : ([...shown].reverse().find((c) => c.start < t) ?? shown[0]);
    if (n) select(n.id);
  }, [cues, filter, sel, select]);

  // 播放倍速：记在本机，下次打开还是这个速度
  const [playing, setPlaying] = useState(false);
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const [layout, setLayoutState] = useState(loadLayout);
  const setLayout = useCallback((v: Layout | ((l: Layout) => Layout)) => {
    setLayoutState((l) => {
      const n = typeof v === "function" ? v(l) : v;
      try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(n)); } catch { /* 存不了就只在这次有效 */ }
      return n;
    });
  }, []);
  // 视频和列表能分的高度：编辑区的高度减去播放控制条、时间轴、分隔条和间距。窗口大小、参考轨开关一变就重算
  const [room, setRoom] = useState(0);
  const edObs = useRef<ResizeObserver | null>(null);
  const edRef = useCallback((ed: HTMLDivElement | null) => {
    edObs.current?.disconnect();
    edObs.current = null;
    if (!ed) return;
    const calc = () => {
      const cs = getComputedStyle(ed);
      const h = (q: string) => (ed.querySelector(q) as HTMLElement | null)?.offsetHeight ?? 0;
      const gap = parseFloat(cs.rowGap) || 0, inner = parseFloat(getComputedStyle(ed.querySelector(".player")!).rowGap) || 0;
      setRoom(ed.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom) - 3 * gap
        - h(".pctl") - inner - h(".timeline") - h(".splitter"));
    };
    const ro = new ResizeObserver(calc);
    ro.observe(ed);
    const tl = ed.querySelector(".timeline");
    if (tl) ro.observe(tl);
    edObs.current = ro;
    calc();
  }, []);
  const [rate, setRateState] = useState(() => { try { return Number(localStorage.getItem("nyasub.rate")) || 1; } catch { return 1; } });
  const setRate = useCallback((r: number) => {
    setRateState(r);
    try { localStorage.setItem("nyasub.rate", String(r)); } catch { /* 存不了就只在这次有效 */ }
  }, []);
  const shiftRate = useCallback((dir: number) => {
    const i = RATES.indexOf(rate);
    const n = RATES[Math.max(0, Math.min(RATES.length - 1, (i < 0 ? RATES.indexOf(1) : i) + dir))];
    setRate(n);
    s.toast(`播放速度 ${n}×`);
  }, [rate, setRate, s]);

  // 播放看过自动标已审：一段连续播放（中间没跳转）完整播过一条字幕、又往后播了 N 秒、没按 M 标记的，攒起来，
  // 暂停时或者攒了 20 秒一起保存（算一步撤销）
  const [auto, setAutoState] = useState(loadAuto);
  const setAuto = useCallback((v: { on: boolean; sec: number }) => {
    setAutoState(v);
    try { localStorage.setItem(AUTO_KEY, JSON.stringify(v)); } catch { /* 存不了就只在这次有效 */ }
  }, []);
  const cuesRef = useRef(cues);
  cuesRef.current = cues;
  const timeRef = useRef(time);
  timeRef.current = time;
  const run = useRef<{ from: number; last: number } | null>(null);  // 这一段连续播放从哪儿开始
  const seen = useRef<{ ids: Set<string>; since: number }>({ ids: new Set(), since: 0 });
  const flushSeen = useCallback(async () => {
    const ids = [...seen.current.ids].filter((id) => cuesRef.current.find((c) => c.id === id)?.review === "todo");
    seen.current = { ids: new Set(), since: 0 };
    if (!ids.length || !s.pid) return;
    try {
      const r = await api.setReview(s.pid, ids, "ok");
      await s.applyEdit(r);
      s.toast(`播放看过，${ids.length} 条已标成已审`, { label: "撤销 (Ctrl+Z)", run: () => undoRedoRef.current("undo") });
    } catch (e) { s.setError((e as Error).message); }
  }, [s]);
  useEffect(() => {
    if (!playing) {
      run.current = null;
      if (seen.current.ids.size) flushSeen();
      return;
    }
    let r = run.current;
    if (!r || time < r.last - 0.05 || time - r.last > 1.5 + rate) r = run.current = { from: time, last: time };  // 刚开始播、跳转过
    else r.last = time;
    if (!auto.on) return;
    const from = r.from;  // 点列表选中一条会跳到它开头往后一点再播，留 1 秒余量
    for (const c of cues) {
      if (c.review === "todo" && c.start >= from - 1 && time >= c.end + auto.sec && !seen.current.ids.has(c.id)) {
        if (!seen.current.ids.size) seen.current.since = time;
        seen.current.ids.add(c.id);
      }
    }
    if (seen.current.ids.size && time - seen.current.since > 20) flushSeen();
  }, [time, playing]);  // eslint-disable-line react-hooks/exhaustive-deps
  // 选中跟随播放：播到（或跳到）哪条字幕就选中它，↑↓ 从这儿接着走。选中的那条正在播（几条重叠时）就不换；
  // 字幕之间的空档保持原来的选中；正在右栏打字时不换（免得改到一半跳走）
  const [follow, setFollowState] = useState(() => { try { return localStorage.getItem(FOLLOW_KEY) !== "0"; } catch { return true; } });
  const setFollow = useCallback((v: boolean) => {
    setFollowState(v);
    try { localStorage.setItem(FOLLOW_KEY, v ? "1" : "0"); } catch { /* 存不了就只在这次有效 */ }
  }, []);
  const lastFollowTime = useRef<number | null>(null);
  useEffect(() => {
    if (!follow) { lastFollowTime.current = null; return; }
    // 仅在播放头时间真正变化时跟随：避免删除/编辑导致 cues 引用变化时误把选中抢回上一句
    if (lastFollowTime.current === time) return;
    lastFollowTime.current = time;
    if (multiSelRef.current.length > 1) return;
    const el = document.activeElement as HTMLElement | null;
    if (isRealTextInput(el) || el?.classList?.contains("tm")) return;
    // 播放头还在选中那条的时间里就不换：重叠的几条里点了短的那条，不被抢回到同时在播的长的那条
    // （选中的那条不在当前筛选里、或者跳过去落点早了一点点，以前都会被换掉）
    const curId = selRef.current;
    const cur = curId ? cues.find((c) => c.id === curId) : null;
    if (cur && time >= cur.start - 0.05 && time < cur.end) return;
    const here = cues.filter((c) => FILTER_TEST[filter](c) && time >= c.start && time < c.end);
    if (!here.length) return;
    setSel(here.reduce((a, b) => (b.start > a.start ? b : a)).id);
  }, [time, follow, filter, cues]);  // eslint-disable-line react-hooks/exhaustive-deps
  // M：标记正在播的这一条（有问题、回头再看）；刚播完的也算（反应慢了一点），都没有就标选中的那条
  const toggleFlag = useCallback(() => {
    const t = player.current?.currentTime() ?? timeRef.current, all = cuesRef.current;
    const here = all.filter((c) => t >= c.start && t < c.end).sort((a, b) => b.start - a.start)[0]
      ?? all.filter((c) => c.end <= t && t - c.end < 2).sort((a, b) => b.end - a.end)[0]
      ?? all.find((c) => c.id === sel);
    if (!here || !s.pid) return;
    const to = here.review === "flag" ? "todo" : "flag";
    seen.current.ids.delete(here.id);
    edit(() => api.setReview(s.pid!, [here.id], to),
         to === "flag" ? `已标记 #${all.indexOf(here) + 1}「${here.orig.text.replace(/[｜\n]/g, " ").slice(0, 12)}」（再按 M 取消）` : `已取消 #${all.indexOf(here) + 1} 的标记`);
  }, [s, sel, edit]);

  // 删除指定字幕（单条或批量，Ctrl+Z 一步撤销）：
  // 移到最后一条被删除字幕的后一句；没有下一句则取剩余列表的最后一句。暂停态同步 seek 到目标句，避免残留时间点误拉回。
  const deleteIds = useCallback(async (rawIds: string[]) => {
    if (!s.pid || deletingRef.current || batchBusy) return;
    const all = cuesRef.current;
    const byId = new Map(all.map((c) => [c.id, c]));
    const ids = [...new Set(rawIds.filter((id) => byId.has(id)))];
    if (!ids.length) return;
    const delSet = new Set(ids);
    const shown = all.filter((c) => FILTER_TEST[filter](c) || delSet.has(c.id));
    let lastDelIdx = -1;
    for (let i = 0; i < shown.length; i++) {
      if (delSet.has(shown[i].id)) lastDelIdx = i;
    }
    let next: Cue | undefined;
    if (lastDelIdx >= 0) {
      for (let i = lastDelIdx + 1; i < shown.length; i++) {
        if (!delSet.has(shown[i].id)) { next = shown[i]; break; }
      }
    }
    if (!next) {
      const remaining = shown.filter((c) => !delSet.has(c.id));
      next = remaining[remaining.length - 1];
    }
    const first = byId.get(ids[0])!;
    const msg = ids.length > 1
      ? `已删除 ${ids.length} 条字幕（Ctrl+Z 撤销）`
      : `已删除「${first.orig.text.replace(/[｜\n]/g, " ").slice(0, 12)}」（Ctrl+Z 撤销）`;
    deletingRef.current = true;
    setDeleting(true);
    try {
      const ok = await edit(
        () => (ids.length > 1
          ? api.batchEditCues(s.pid!, ids, { delete: true })
          : api.editCue(s.pid!, ids[0], { delete: true })),
        msg,
      );
      if (!ok) return;
      setDroppedPreview((prev) => new Set([...prev, ...ids]));
      setMultiSel([]);
      setBatchNoteOpen(false);
      setSongAlignOpen(false);
      const nextId = next ? next.id : null;
      selRef.current = nextId;
      setSel(nextId);
      if (next && !playingRef.current) {
        player.current?.seek(next.start + Math.min(0.5, (next.end - next.start) / 3));
      }
    } finally {
      deletingRef.current = false;
      setDeleting(false);
    }
  }, [s.pid, batchBusy, edit, filter]);
  // Delete / Cmd+Backspace：删掉多选或当前选中的字幕
  const deleteSel = useCallback(() => {
    const ids = multiSelRef.current.length > 1 ? multiSelRef.current : (selRef.current ? [selRef.current] : []);
    if (ids.length) void deleteIds(ids);
  }, [deleteIds]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (document.querySelector(".modal")) return;
      if (e.defaultPrevented) return;  // 画面上点选了一条字幕时，方向键是微调位置
      const mod = e.ctrlKey || e.metaKey;
      const active = document.activeElement as HTMLElement | null;
      const inText = isRealTextInput(active);
      const inTime = !!active?.classList?.contains("tm");

      // Alt/Option + 空格：即使光标在文字编辑框里也能播放/暂停
      if (e.code === "Space" && e.altKey && !mod && !e.shiftKey) {
        e.preventDefault();
        player.current?.toggle();
        return;
      }
      // 空格播放/暂停：只要不在真正的文字输入框里（即使焦点留在 checkbox/select/range/button/summary 或时间码框上），一律优先播停视频并防误触控件
      if (e.code === "Space" && !mod && !e.altKey && !inText) {
        e.preventDefault();
        if (active && active !== document.body) active.blur?.();
        player.current?.toggle();
        return;
      }
      if (inText || inTime) {
        // Esc（非输入法选词中）：退出输入框焦点，方便立刻用空格/方向键等快捷键
        if (e.key === "Escape" && !e.isComposing) {
          e.preventDefault();
          active?.blur?.();
        }
        return;
      }
      const blurControl = () => { if (active && active !== document.body) active.blur?.(); };
      // 画面上点选了一条字幕时，方向键让给 SubtitleOverlay 微调位置（两个监听都在捕获阶段，Editor 先注册，须显式让位）
      const subPicked = !!document.querySelector(".subs .drag.picked");
      // ↑↓ 上下条（不滚列表、不误改已失焦/残留焦点的 select 或 slider），←→ 后退 / 前进 2 秒（Shift 10 秒）
      if (!subPicked && (e.key === "ArrowUp" || e.key === "ArrowDown") && !mod && !e.altKey) {
        e.preventDefault();
        blurControl();
        step(e.key === "ArrowUp" ? -1 : 1);
      }
      if (!subPicked && (e.key === "ArrowLeft" || e.key === "ArrowRight") && !mod && !e.altKey) {
        e.preventDefault();
        blurControl();
        const curT = player.current?.currentTime() ?? timeRef.current;
        const to = curT + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 2);
        player.current?.seek(Math.max(0, duration ? Math.min(duration, to) : to));
      }
      if ((e.key === "m" || e.key === "M") && !mod && !e.altKey) { blurControl(); toggleFlag(); }
      if (e.key === "[") { blurControl(); shiftRate(-1); }
      if (e.key === "]") { blurControl(); shiftRate(1); }
      // Delete 或 Cmd/Ctrl+Backspace 删除选中的字幕（避免误触单键 Backspace）
      if (((e.key === "Delete" && !mod) || (e.key === "Backspace" && mod)) && !e.altKey && !e.shiftKey) { e.preventDefault(); blurControl(); deleteSel(); }
      if ((e.key === "j" || e.key === "J") && !mod && !e.altKey) { blurControl(); step(-1); }
      if ((e.key === "k" || e.key === "K") && !mod && !e.altKey) { blurControl(); step(1); }
      if (mod && !e.altKey && (e.key === "z" || e.key === "Z") && !e.shiftKey) { e.preventDefault(); undo(); }
      if (mod && !e.altKey && (e.key === "y" || e.key === "Y" || ((e.key === "z" || e.key === "Z") && e.shiftKey))) { e.preventDefault(); redo(); }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [step, undo, redo, shiftRate, toggleFlag, deleteSel, duration]);

  const setOcrAvoid = useCallback((oid: string, avoid: boolean | null) => {
    if (!s.pid) return;
    const msg = avoid === true ? `${oid} 已设成强制避让（Ctrl+Z 撤销）`
      : avoid === false ? `${oid} 已设成不避让（Ctrl+Z 撤销）`
      : `${oid} 已恢复自动避让`;
    edit(() => api.setOcrAvoid(s.pid!, oid, avoid), msg);
  }, [s.pid, edit]);

  const avoidZones = d?.edits?.avoid_zones ?? [];
  const addAvoidZone = useCallback((rect: [number, number, number, number]) => {
    if (!s.pid || !d) return;
    setDrawZone(false);
    // 默认时间优先匹配框内当前可见的画面字（如角落地图里的地名标），其次匹配当前播放的字幕，否则当前起 5 秒
    const insideOcr = d.ocr.filter((o) => {
      if (!o.rect || time < o.start || time >= o.end) return false;
      const cx = (o.rect[0] + o.rect[2]) / 2, cy = (o.rect[1] + o.rect[3]) / 2;
      return cx >= rect[0] && cx <= rect[2] && cy >= rect[1] && cy <= rect[3];
    });
    const activeCue = cues.find((c) => time >= c.start && time < c.end);
    let start = Math.max(0, Math.round(time * 10) / 10);
    let end = Math.min(duration || start + 5, start + 5);
    if (insideOcr.length) {
      start = Math.min(...insideOcr.map((o) => o.start));
      end = Math.max(...insideOcr.map((o) => o.end));
    } else if (activeCue) {
      start = activeCue.start;
      end = activeCue.end;
    }
    if (end <= start + 0.2) end = start + 2;
    edit(() => api.addAvoidZone(s.pid!, { start: Math.round(start * 1000) / 1000, end: Math.round(end * 1000) / 1000, rect }),
      `已添加避让区（${fmt(start).slice(0, 5)}–${fmt(end).slice(0, 5)}，点击画面上标签可调时间，Ctrl+Z 撤销）`);
  }, [s.pid, d, time, cues, duration, edit]);

  const updateAvoidZone = useCallback((zid: string, body: Partial<Pick<AvoidZone, "start" | "end" | "rect" | "label">>) => {
    if (!s.pid) return;
    edit(() => api.updateAvoidZone(s.pid!, zid, body), `避让区 ${zid} 已更新`);
  }, [s.pid, edit]);

  const deleteAvoidZone = useCallback((zid: string) => {
    if (!s.pid) return;
    edit(() => api.deleteAvoidZone(s.pid!, zid), `已删除避让区 ${zid}（Ctrl+Z 撤销）`);
  }, [s.pid, edit]);

  if (!d) return <div className="empty">加载中…</div>;
  if (!cues.length) return <div className="empty">还没有字幕。先在「处理」里运行一次（右上角 ▶ 运行）。</div>;

  const current = new Set(cues.filter((c) => time >= c.start && time < c.end).map((c) => c.id));
  const activeAutoEdits = cues
    .filter((c) => current.has(c.id))
    .flatMap((c) => openAutoEdits(c).map((ae) => ({ c, ae })));
  const selectedIdx = sel ? (indexMap.get(sel) ?? 0) - 1 : -1;
  const selected = selectedIdx >= 0 ? cues[selectedIdx] : null;

  return (
    <div className="editor" ref={edRef} style={{ "--pvh": `${room > 0 ? videoHeight(room, layout.vs) : 300}px` } as React.CSSProperties}>
      <div className="player" onMouseDownCapture={(e) => {
        if ((e.target as HTMLElement)?.closest?.("input,select,textarea,button")) return;
        const ae = document.activeElement as HTMLElement | null;
        if (ae && ae !== document.body) ae.blur?.();
      }}>
        <Player ref={player} preview={shownPreview} boxes={showBoxes ? d.ocr : undefined} onTime={onTime} rate={rate} onPlaying={setPlaying}
                onMoveSub={(cid, pos, isMoveOffset) => {
                  setSel(cid);
                  edit(
                    () => api.editCue(s.pid!, cid, isMoveOffset ? { move_offset: pos, pos: null } : { pos, move_offset: null }),
                    isMoveOffset ? "移动轨迹相对位置已保存（右栏可以恢复自动）" : "位置已保存（右栏可以恢复自动）",
                  );
                }}
                onPickSub={setSel} onOcrAvoid={setOcrAvoid}
                avoidZones={avoidZones} drawingZone={drawZone} onDrawZone={addAvoidZone}
                onCancelDrawZone={() => setDrawZone(false)} onUpdateZone={updateAvoidZone} onDeleteZone={deleteAvoidZone}
                overlay={activeAutoEdits.length > 0 ? (
                  <div className="sdiff-hud">
                    {activeAutoEdits.map(({ c, ae }) => {
                      const k = AUTO_KIND[ae.kind];
                      const isOcr = ae.kind === "ocr";
                      const stateTag = isOcr ? "" : (ae.applied ? "（已自动修改）" : ae.after ? "（建议）" : "（已复核）");
                      const title = ae.kind === "song" && c.song_ref?.title ? `♪ ${k?.title} · 《${c.song_ref.title}》`
                        : isOcr && ae.applied ? "画面字已校（与画面原字不同）"
                        : `${k?.title ?? ae.kind}${stateTag}`;
                      const sub = ae.applied && ae.before ? `${isOcr ? "画面原字" : "原"}：${ae.before}`
                        : !ae.applied && ae.after ? `${isOcr ? "另一读法" : "建议"}：${ae.after}`
                        : (ae.reason || "");
                      return (
                        <button key={`${c.id}-${ae.kind}-${ae.field}`} type="button" className="sdiff-hud-item" title="点击选中这条字幕"
                                onClick={(e) => { e.stopPropagation(); setSel(c.id); }}>
                          <div className="sdiff-hud-hd">{title}</div>
                          {sub && <div className="sdiff-hud-orig">{sub}</div>}
                        </button>
                      );
                    })}
                  </div>
                ) : undefined} />
        <div className="pctl">
          <button type="button" className="iconbtn" title="上一条（↑ 或 J）" onClick={(e) => { e.currentTarget.blur(); step(-1); }}>⏮</button>
          <button type="button" className="iconbtn big" title={playing ? "暂停（空格）" : "播放（空格）"} onClick={(e) => { e.currentTarget.blur(); player.current?.toggle(); }}>{playing ? "❚❚" : "▶"}</button>
          <button type="button" className="iconbtn" title="下一条（↓ 或 K）" onClick={(e) => { e.currentTarget.blur(); step(1); }}>⏭</button>
          <TimeJump time={time} duration={duration} onSeek={(t) => player.current?.seek(t)} hotkey />
          <select className="inp" style={{ width: "auto" }} value={rate} title="播放速度（[ 慢一档，] 快一档）。声音音调不变"
                  onChange={(e) => { setRate(Number(e.target.value)); e.currentTarget.blur(); }}>
            {RATES.map((r) => <option key={r} value={r}>{r}×</option>)}
          </select>
          <label className="row dim"><input type="checkbox" checked={showBoxes} onChange={(e) => { setShowBoxes(e.target.checked); e.currentTarget.blur(); }} />识别框</label>
          <button type="button" className={`btn sm${drawZone ? " pri" : ""}`}
                  title="在画面上拖动框选临时避让区（如角落地图、图例），字幕会自动让开该区域；Esc 取消"
                  onClick={(e) => { e.currentTarget.blur(); setDrawZone((v) => !v); }}>
            {drawZone ? "框选中…" : "+ 避让区"}
          </button>
          {avoidZones.length > 0 && (
            <button type="button" className="btn sm ghost" title="查看 / 跳转 / 删除本集手动避让区"
                    onClick={(e) => {
                      e.stopPropagation();
                      e.currentTarget.blur();
                      const r = e.currentTarget.getBoundingClientRect();
                      setZoneMenu((cur) => (cur ? null : { x: r.left, y: r.bottom + 4 }));
                    }}>
              避让区 ({avoidZones.length})
            </button>
          )}
          {zoneMenu && avoidZones.length > 0 && (
            <div className="tl-menu bx-menu"
                 style={{ left: Math.min(zoneMenu.x, window.innerWidth - 230), top: Math.min(zoneMenu.y, window.innerHeight - 220), minWidth: 210 }}
                 onMouseDown={(e) => e.stopPropagation()}>
              <div className="dim">手动避让区（点击跳转）</div>
              {avoidZones.map((z) => (
                <div key={z.id} className="row" style={{ gap: 4 }}>
                  <button type="button" style={{ flex: 1 }}
                          onClick={() => { player.current?.seek(z.start + 0.05); setZoneMenu(null); }}>
                    {z.id} · {fmt(z.start).slice(0, 5)}–{fmt(z.end).slice(0, 5)}
                  </button>
                  <button type="button" style={{ width: "auto", padding: "4px 6px", color: "#ff8c8c" }} title="删除此避让区"
                          onClick={() => { deleteAvoidZone(z.id); if (avoidZones.length <= 1) setZoneMenu(null); }}>×</button>
                </div>
              ))}
            </div>
          )}
          <label className="row dim" title="播到哪条字幕就选中哪条，↑↓ 从正在播的这条接着走（在右栏打字时不换）">
            <input type="checkbox" checked={follow} onChange={(e) => { setFollow(e.target.checked); e.currentTarget.blur(); }} />选中跟随播放
          </label>
          <label className="row dim" title="连续播过一条字幕、又往后播了这么多秒，没按 M 标记的，自动标成已审（暂停时一起保存，Ctrl+Z 可撤销）">
            <input type="checkbox" checked={auto.on} onChange={(e) => { setAuto({ ...auto, on: e.target.checked }); e.currentTarget.blur(); }} />看过自动审
            <select className="inp" style={{ width: "auto" }} value={auto.sec} disabled={!auto.on} onChange={(e) => { setAuto({ ...auto, sec: Number(e.target.value) }); e.currentTarget.blur(); }}>
              {[1, 2, 3, 5, 8].map((n) => <option key={n} value={n}>{n} 秒后</option>)}
            </select>
          </label>
          <span className="sp" />
          预览方案
          <select className="inp" style={{ width: "auto" }} value={preview?.profile ?? ""} onChange={(e) => { setProfile(e.target.value); e.currentTarget.blur(); }}>
            {(preview?.profiles ?? []).map((p) => <option key={p}>{p}</option>)}
          </select>
        </div>
      </div>
      <Timeline refLanes={layout.ref} onToggleRef={() => setLayout((l) => ({ ...l, ref: !l.ref }))} duration={duration} time={time} pps={pps} subs={d.subs} ocr={d.ocr} asr={d.asr} fused={d.fused.items} cues={cues}
                target={target} peaks={peaks} selected={sel} onSeek={(t) => player.current?.seek(t)} onSelect={(id, at) => { if (at === undefined) select(id); else { select(id, false); player.current?.seek(at); } }}
                onSegSwap={(id, a, b) => edit(() => api.cuePieces(s.pid!, id, { action: "swap", seg: a, with: b }), "已交换两段的顺序")}
                onSegSplit={(id, k) => edit(() => api.cuePieces(s.pid!, id, { action: "split", at: k }), "已拆成两条字幕")}
                onCueTime={async (id, t) => { await edit(() => api.editCue(s.pid!, id, t), "时间已保存"); }}
                onCueSplit={(id, at) => edit(() => api.splitCue(s.pid!, id, at), "已拆成两条")}
                onCueCut={(id, t) => edit(() => api.cuePieces(s.pid!, id, { action: "cut", t }), "已分成两段")}
                onSourceCue={(c: Candidate) => {
                  const got: { note?: string | null }[] = [];
                  setAddingCount((n) => n + 1);
                  edit(async () => {
                    const r = await s.runOp(`新建字幕 (${c.id})`, (op) => api.cueFromSource(s.pid!, c.id, op), { detail: "携带术语与前后文翻译中…" });
                    got.push(r);
                    return r;
                  }).then(() => {
                    if (!got[0]) return;
                    const note = got[0].note;
                    if (note && /失败|没有配置|没给出/.test(note)) {
                      s.setError(`已新建字幕（${c.id}），但${note}`);
                    } else {
                      s.toast(note ? `已新建字幕；${note}` : `已新建字幕并翻译：${c.text.replace(/\n/g, " ")}`);
                    }
                  }).finally(() => setAddingCount((n) => Math.max(0, n - 1)));
                }}
                onSourceAttach={(c: Candidate, id: string, replace?: boolean) => {
                  const got: { note?: string | null }[] = [];
                  const label = replace ? `替换 #${id} 原文 (${c.id})` : `并入 #${id} (${c.id})`;
                  edit(async () => {
                    const r = await s.runOp(label, (op) => api.attachSource(s.pid!, id, c.id, replace ? "replace" : undefined, op), { detail: "重新翻译并分段中…" });
                    got.push(r);
                    return r;
                  }).then(() => {
                    if (!got[0]) return;
                    const note = got[0].note;
                    if (note && /失败|没有配置|没给出/.test(note)) {
                      s.setError(`已${replace ? "替换" : "并入"} #${id}，但${note}`);
                    } else {
                      s.toast(note ? `已${replace ? "替换" : "并入"} #${id}；${note}`
                        : replace ? `已替换 #${id} 的原文并重新翻译（Ctrl+Z 撤销）` : `已并入 #${id} 并重新翻译，记得看一下分段`);
                    }
                  });
                }}
                onOcrAvoid={setOcrAvoid}
                onDropped={(c: Candidate) => {
                  player.current?.seek(c.start);
                  // 只有画面字能恢复（字幕、语音没用上的是融合时去掉的重复内容）
                  const restore = c.id.startsWith("o") ? {
                    label: "恢复成字幕",
                    run: () => {
                      const got: { note?: string | null }[] = [];  // 成功了才有（失败时 edit 自己报错）
                      edit(async () => {
                        const r = await s.runOp(`恢复画面字 (${c.id})`, (op) => api.restoreOcr(s.pid!, c.id, op), { detail: "翻译并写入字幕…" });
                        got.push(r);
                        return r;
                      }).then(() => {
                        if (!got[0]) return;
                        const note = got[0].note;
                        if (note && /失败|没有配置|没给出/.test(note)) {
                          s.setError(`已恢复画面字（${c.id}），但${note}`);
                        } else {
                          s.toast(note ? `已恢复成字幕；${note}` : `已恢复成字幕并翻译：${c.text.replace(/\n/g, " ")}`);
                        }
                      });
                    },
                  } : undefined;
                  s.toast(`${c.id}「${c.text}」${c.dropped ? `已丢弃（${DROP[c.dropped] ?? c.dropped}${c.ruby_of ? `，是 ${c.ruby_of} 上的注音` : ""}）` : c.dup_of ? "与字幕重复，已去掉" : "没有用到"}`, restore);
                }} />
      <div className="splitter" title="上下拖动：调整视频和字幕列表的大小" onMouseDown={(e) => {
        // 往下拖 = 视频变大
        e.preventDefault();
        const ae = document.activeElement as HTMLElement | null;
        if (ae && ae !== document.body) ae.blur?.();
        if (room <= 0) return;
        const y0 = e.clientY, h0 = videoHeight(room, layout.vs);
        const move = (ev: MouseEvent) => setLayout((l) => ({ ...l, vs: Math.min(0.9, Math.max(0.1, Math.round((h0 + ev.clientY - y0) / room * 100) / 100)) }));
        const up = () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); document.body.classList.remove("rowresize"); };
        window.addEventListener("mousemove", move);
        window.addEventListener("mouseup", up);
        document.body.classList.add("rowresize");
      }}>
        <div className="tl-zoom" onMouseDown={(e) => e.stopPropagation()}>
          <span className="dim">时间轴缩放</span>
          <input type="range" min={4} max={80} value={pps}
                 onChange={(e) => setPps(Number(e.target.value))}
                 onMouseUp={(e) => e.currentTarget.blur()} />
        </div>
        <span className="grip" />
        <div className="seg" onMouseDown={(e) => e.stopPropagation()}>
          {LAYOUTS.map(([l, v, tip]) => <button type="button" key={l} title={tip} className={layout.vs === v ? "on" : ""} onClick={(e) => { e.currentTarget.blur(); setLayout((lo) => ({ ...lo, vs: v })); }}>{l}</button>)}
        </div>
      </div>
      <div className="cuelist">
        {(d.orphans?.length ?? 0) > 0 && (
          <details className="orphans">
            <summary>重新翻译后，有 {d.orphans!.length} 处之前的手动修改对不上新的字幕，没有套用（点开看，需要的话重新改一下）</summary>
            {d.orphans!.map((o, i) => {
              const tr = (o.fields.tr ?? {}) as Record<string, string>;
              const detail = [o.fields.orig ? `原文改成「${o.fields.orig}」` : "", Object.values(tr)[0] ? `译文改成「${Object.values(tr)[0]}」` : "",
                o.fields.type ? `类型改成${TYPE_LBL[String(o.fields.type)] ?? o.fields.type}` : "", o.fields.delete ? "删除" : ""].filter(Boolean).join("，");
              return (
                <div key={i} className="row orphan">
                  <span className="chip">{o.what}</span>
                  <span>{o.where ? `「${o.where}」` : "（原来那句的文字没记下）"}</span>
                  <span className="dim">{detail}</span>
                  <span className="sp" />
                  {o.at != null && <button className="btn sm" onClick={() => player.current?.seek(o.at!)}>跳到 {fmt(o.at)}</button>}
                </div>
              );
            })}
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button className="btn sm" onClick={async () => { await api.clearOrphans(s.pid!); await s.reload(); s.toast("已清除"); }}>知道了，清除这个列表</button>
            </div>
          </details>
        )}
        <div className="hd">
          <b>字幕</b>
          <div className="seg">{FILTERS.map(([f, l]) =>
            <button type="button" key={f} className={filter === f ? "on" : ""} onClick={(e) => { e.currentTarget.blur(); setFilter(f); }}>{l} {counts[f]}</button>)}</div>
          <span className="sp" />
          <button type="button" className="btn sm" title="在播放头处插入一条 2 秒的空字幕" onClick={(e) => { e.currentTarget.blur(); insertAt(); }}>＋ 插入</button>
          <button type="button" className="btn sm" title="批量前移或后移广播/内封字幕时间（自动跳过已手动调过时间的条目，Ctrl+Z 可一步撤销）"
                  onClick={(e) => { e.currentTarget.blur(); setShiftScope(multiSel.length > 1 ? "selected" : "subs_unmodified"); setShiftOpen(true); }}>⏱ 平移时间</button>
          <button type="button" className="btn sm" disabled={unifying} onClick={(e) => { e.currentTarget.blur(); void runUnify(); }}
                  title="找出原文相同 / 相近、译法不一样的字幕（同一个标题、前后呼应的同一句话、短句重复），请大模型带着前后文和画面逐组判断：是同一回事的统一译法、标成待审校；场景不同的不动。手动改过或已保留的条目不动，Ctrl+Z 可整批撤销">
            {unifying ? "检查中…" : "⇄ 一致性检查"}</button>
          <button type="button" className="btn sm" title="撤销（Ctrl+Z）" disabled={!d.history?.undo} onClick={(e) => { e.currentTarget.blur(); undo(); }}>↶</button>
          <button type="button" className="btn sm" title="重做（Ctrl+Y）" disabled={!d.history?.redo} onClick={(e) => { e.currentTarget.blur(); redo(); }}>↷</button>
          {addingCount > 0 && <span className="chip acc">⏳ 新建翻译中 ({addingCount})…</span>}
          <div className="hk-wrap" ref={hkRef}>
            <button type="button" className="btn sm ghost" title="查看审校快捷键" onClick={(e) => { e.currentTarget.blur(); setHkOpen((v) => !v); }}>⌨ 快捷键</button>
            {hkOpen && (
              <div className="menu hk-menu">
                <div style={{ fontWeight: 600, marginBottom: 6 }}>审校快捷键</div>
                <div className="hk-row"><span>播放 / 暂停</span><code>空格（打字框内 Alt+空格）</code></div>
                <div className="hk-row"><span>上一条 / 下一条</span><code>↑ ↓ / J K</code></div>
                <div className="hk-row"><span>快退 / 快进 2s (Shift 10s)</span><code>← →</code></div>
                <div className="hk-row"><span>倍速慢一档 / 快一档</span><code>[  ]</code></div>
                <div className="hk-row"><span>标记 / 取消标记待查</span><code>M</code></div>
                <div className="hk-row"><span>区间多选 / 逐条多选（可一键合并整块）</span><code>Shift / Ctrl + 点击</code></div>
                <div className="hk-row"><span>删除选中字幕（支持多选）</span><code>Delete / Ctrl+Backspace</code></div>
                <div className="hk-row"><span>退出打字框焦点</span><code>Esc / 点画面或时间轴</code></div>
              </div>
            )}
          </div>
        </div>
        {multiSel.length > 1 && (
          <>
            <div className="batchbar">
              <b>已选 {multiSel.length} 条</b>
              <button type="button" className="btn sm" disabled={batchBusy || deleting}
                      title={`把选中的 ${multiSel.length} 条字幕合并成一条整块（无需相邻；画面字自动合并外框，Ctrl+Z 可撤销）`}
                      onClick={async (e) => {
                        e.currentTarget.blur();
                        const n = multiSel.length;
                        const ok = await edit(() => api.mergeCues(s.pid!, multiSel), `已将 ${n} 条字幕合并成一条（Ctrl+Z 可撤销）`);
                        if (ok) { setMultiSel([]); setBatchNoteOpen(false); }
                      }}>
                合并成一条
              </button>
              <select className="inp" style={{ width: "auto", padding: "2px 6px", fontSize: 12 }} value="" disabled={batchBusy}
                      title="把选中的所有字幕一键改成同一类型（如歌曲 / 旁白 / 台词）"
                      onChange={(e) => {
                        const t = e.target.value;
                        if (t) edit(() => api.batchEditCues(s.pid!, multiSel, { type: t }), `已将 ${multiSel.length} 条改为${TYPE_LBL[t] ?? t}`);
                      }}>
                <option value="">改类型为…</option>
                {Object.entries(TYPE_LBL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <button className={`btn sm${batchNoteOpen ? " pri" : ""}`} disabled={batchBusy}
                      title="按整部翻译的完整上下文（术语表、前后文、剧情概要、排版规则）把选中的多条作为一个整体通读重译；可附参考歌词或翻译要求"
                      onClick={() => setBatchNoteOpen((v) => !v)}>
                {batchBusy ? `⏳ 整批重译中 (${multiSel.length} 条)…` : "✨ 整批重译"}
              </button>
              <button className="btn sm" disabled={batchBusy}
                      title="把选中的多条作为歌曲对齐：查作品歌曲库 / 听音辨曲 / 四阶段搜官方词 → 替换标准原文 → 声学/LRC卡拍 → 补译并沉淀回作品歌曲库（Ctrl+Z 可撤销）"
                      onClick={() => setSongAlignOpen(true)}>
                🎵 对齐歌曲
              </button>
              <span className="dim">位置：</span>
              {ALIGN_PRESETS.map(([an, short, tip]) => (
                <button key={an} className="btn sm" disabled={batchBusy} title={`把选中的 ${multiSel.length} 条字幕全部放到${tip}`}
                        onClick={() => edit(() => api.batchEditCues(s.pid!, multiSel, { align: an, pos: null }), `已将 ${multiSel.length} 条放到${tip}`)}>{short}</button>
              ))}
              <button className="btn sm" disabled={batchBusy} title="恢复选中字幕为自动位置"
                      onClick={() => edit(() => api.batchEditCues(s.pid!, multiSel, { align: null, pos: null }), `已恢复 ${multiSel.length} 条为自动位置`)}>自动</button>
              <select className="inp" style={{ width: "auto", padding: "2px 6px", fontSize: 12 }} value="" disabled={batchBusy}
                      title="独立设置选中字幕的块内文字对齐（不影响画面位置）"
                      onChange={(e) => {
                        const v = e.target.value;
                        if (!v) return;
                        const ta = v === "auto" ? null : v;
                        const lbl = v === "auto" ? "默认对齐" : v === "start" ? "左对齐 / 竖排顶对齐" : v === "center" ? "居中对齐" : "右对齐 / 竖排底对齐";
                        edit(() => api.batchEditCues(s.pid!, multiSel, { text_align: ta }), `已将 ${multiSel.length} 条设为${lbl}`);
                      }}>
                <option value="">文字对齐…</option>
                <option value="auto">默认对齐</option>
                <option value="start">左对齐（竖排：顶对齐）</option>
                <option value="center">居中对齐</option>
                <option value="end">右对齐（竖排：底对齐）</option>
              </select>
              <span className="sp" />
              <button type="button" className="btn sm ghost dim-danger" disabled={batchBusy || deleting}
                      title="删除选中的多条字幕（快捷键 Delete 或 Ctrl/Cmd+Backspace，Ctrl+Z 可一步撤销）"
                      onClick={(e) => { e.currentTarget.blur(); void deleteSel(); }}>
                {deleting ? "删除中…" : `删除 (${multiSel.length})`}
              </button>
              <button className="btn sm ghost" disabled={batchBusy || deleting} onClick={() => { setMultiSel([]); setBatchNoteOpen(false); }}>取消多选</button>
            </div>
            {batchNoteOpen && (
              <div className="batchnote">
                <textarea className="inp" rows={2} disabled={batchBusy} value={batchNote} onChange={(e) => setBatchNote(e.target.value)}
                          placeholder="可选：补充说明、歌名或完整参考歌词（留空则直接携带本集术语表、剧情概要和前后文整体重译）" />
                <div className="row" style={{ gap: 6 }}>
                  <button className="btn sm pri" disabled={batchBusy} onClick={async () => {
                    if (!s.pid) return;
                    setBatchBusy(true);
                    try {
                      const r = await s.runOp(`整批重译（${multiSel.length} 条）`, (op) => api.retranslateBatch(s.pid!, multiSel, { instruction: batchNote.trim() || undefined }, op), { detail: "携带术语与前后文请求大模型…" });
                      await s.applyEdit(r);
                      setBatchNoteOpen(false);
                      setBatchNote("");
                      s.toast(`已完成 ${r.updated} 条整批重译（Ctrl+Z 可整批撤销）`);
                    } catch (e) { if (!isCancelledError(e)) s.setError((e as Error).message); }
                    finally { setBatchBusy(false); }
                  }}>{batchBusy ? `⏳ 正在重译 ${multiSel.length} 条…` : `开始整批重译 (${multiSel.length} 条)`}</button>
                  <button className="btn sm ghost" disabled={batchBusy} onClick={() => setBatchNoteOpen(false)}>收起</button>
                  {batchBusy && <span className="dim" style={{ fontSize: 12 }}>正在请求大模型并同步注音，通常需要 5–15 秒…</span>}
                </div>
              </div>
            )}
            {songAlignOpen && s.pid && (
              <AlignSongModal
                pid={s.pid}
                ids={multiSel}
                seriesName={String(s.config?.effective?.project?.series ?? "")}
                onClose={() => setSongAlignOpen(false)}
                onAligned={async (r) => {
                  await s.applyEdit(r);
                  setSongAlignOpen(false);
                  const parts = [`已对齐《${r.song.title}》${r.matched}/${r.total} 句`];
                  if (r.locked) parts.push(`复用锁译 ${r.locked} 句`);
                  if (r.translated) parts.push(`新译 ${r.translated} 句`);
                  if (r.saved_to_library) parts.push("已沉淀至作品歌曲库");
                  s.toast(`${parts.join(" · ")}（Ctrl+Z 可整步撤销）`);
                }}
              />
            )}
          </>
        )}
        <div className="bd" onMouseDownCapture={() => {
          const ae = document.activeElement as HTMLElement | null;
          if (ae && ae !== document.body) ae.blur?.();
        }}>
          <table className="tb"><thead><tr><th /><th>#</th><th>时间</th><th>类型</th><th>来源</th><th>原文</th><th>译文</th><th>问题</th></tr></thead>
            <tbody>
              {visible.map((c) => (
                <CueRow key={c.id} cue={c} num={indexMap.get(c.id) ?? 0} target={target}
                        isSel={c.id === sel} isMulti={multiSet.has(c.id)} isCur={current.has(c.id)}
                        isFlash={c.id === flash}
                        onClick={onRowClick} onEditSpeaker={setSpeakerTarget} />
              ))}
            </tbody></table>
        </div>
      </div>
      <aside className="inspector">
        {shiftOpen && (() => {
        const ecues = d.edits?.cues ?? {};
        const manualTime = new Set(
          Object.entries(ecues)
            .filter(([, f]) => f && ("start" in f || "end" in f || "parts" in f) && !f._bulk_shifted)
            .map(([id]) => id),
        );
        const subCues = cues.filter((c) => c.sources.some((x) => x.startsWith("c")) && !c.sources.some((x) => x.startsWith("o")));
        const eligibleSubs = subCues.filter((c) => !manualTime.has(c.id));
        const skippedSubs = subCues.length - eligibleSubs.length;
        const deltaNum = Number(shiftDelta);
        const validDelta = Number.isFinite(deltaNum) && Math.abs(deltaNum) >= 0.001 && Math.abs(deltaNum) <= 30;
        const targetCount = shiftScope === "selected" ? multiSel.length : eligibleSubs.length;
        const runShift = async () => {
          if (!s.pid || !validDelta || !targetCount || shifting) return;
          setShifting(true);
          try {
            const r = await api.shiftCues(s.pid, {
              delta: deltaNum,
              scope: shiftScope,
              ids: shiftScope === "selected" ? multiSel : undefined,
            });
            await s.applyEdit(r);
            setShiftOpen(false);
            s.toast(`已平移 ${r.shifted} 条字幕（${deltaNum > 0 ? "+" : ""}${deltaNum}s）${r.skipped ? `，跳过 ${r.skipped} 条已手调` : ""}（Ctrl+Z 撤销）`);
          } catch (e) {
            s.setError((e as Error).message);
          } finally {
            setShifting(false);
          }
        };
        return (
          <Modal onClose={() => { if (!shifting) setShiftOpen(false); }} width={520}>
            <div className="col" style={{ gap: 10 }}>
              <h3 style={{ margin: 0 }}>批量平移字幕时间</h3>
              <div className="dim" style={{ fontSize: 12.5 }}>
                负数 = 提前显示（如 <code>-0.18</code> 前移 180ms），正数 = 延后显示。整批算作 1 步，可随时 Ctrl+Z 撤销。
              </div>
              <div className="row" style={{ gap: 8 }}>
                <span className="lbl" style={{ minWidth: 64 }}>偏移（秒）</span>
                <input className="inp" type="number" step={0.05} min={-30} max={30} value={shiftDelta}
                       style={{ width: 110 }} onChange={(e) => setShiftDelta(e.target.value)} />
                <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                  {["-0.25", "-0.2", "-0.15", "-0.1", "+0.1", "+0.2"].map((p) => (
                    <button key={p} className="btn sm" onClick={() => setShiftDelta(p.replace("+", ""))}>{p}s</button>
                  ))}
                </div>
              </div>
              <div className="col" style={{ gap: 6, marginTop: 4 }}>
                <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                  <input type="radio" name="shiftScope" checked={shiftScope === "subs_unmodified"}
                         onChange={() => setShiftScope("subs_unmodified")} />
                  <span>仅广播 / 内封字幕轨（跳过已手动调过时间的）</span>
                  <span className="dim" style={{ fontSize: 12 }}>
                    将平移 {eligibleSubs.length} 条{skippedSubs > 0 ? `，跳过 ${skippedSubs} 条已手调` : ""}
                  </span>
                </label>
                <label className="row" style={{ gap: 6, cursor: multiSel.length > 0 ? "pointer" : "not-allowed", opacity: multiSel.length > 0 ? 1 : 0.5 }}>
                  <input type="radio" name="shiftScope" checked={shiftScope === "selected"} disabled={multiSel.length === 0}
                         onChange={() => setShiftScope("selected")} />
                  <span>当前多选的字幕（{multiSel.length} 条）</span>
                </label>
              </div>
              <div className="dim" style={{ fontSize: 11.5 }}>
                注：选择「广播/内封字幕轨」时，不会改动画面字与纯语音条目；支持连续多次微调，手动拖过时间的条目始终不会被覆盖。
              </div>
              <div className="row" style={{ justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
                <button className="btn" disabled={shifting} onClick={() => setShiftOpen(false)}>取消</button>
                <button className="btn pri" disabled={shifting || !validDelta || targetCount === 0} onClick={runShift}>
                  {shifting ? "平移中…" : `应用平移（${targetCount} 条）`}
                </button>
              </div>
            </div>
          </Modal>
        );
      })()}
      {speakerTarget && s.pid && (
        <SpeakerModal
          pid={s.pid}
          cue={speakerTarget}
          cues={cues}
          seriesName={String(s.config?.effective?.project?.series ?? "")}
          glossaryTerms={d.glossary?.terms ?? []}
          onClose={() => setSpeakerTarget(null)}
          onApplied={async (r, msg) => {
            await s.applyEdit(r);
            setSpeakerTarget(null);
            s.toast(msg);
          }}
        />
      )}
      {songSheetCue && songSheetCue.song_ref && s.pid && (
        <SongSheetModal
          pid={s.pid}
          seriesName={String(s.config?.effective?.project?.series ?? "")}
          cue={songSheetCue}
          target={target}
          playhead={time}
          indexMap={indexMap}
          onClose={() => setSongSheetCue(null)}
          onJumpCue={(cid) => {
            setSongSheetCue(null);
            select(cid, true);
          }}
          onApplied={async (r, firstId, msg) => {
            await s.applyEdit(r);
            setSongSheetCue(null);
            if (firstId) setSel(firstId);
            s.toast(msg);
          }}
        />
      )}
      {selected ? <Inspector key={selected.id + JSON.stringify([selected.tr, selected.orig.text, selected.start, selected.end, selected.parts, selected.parts_type, selected.parts_show, selected.parts_layout, selected.speaker ?? ""])} cue={selected} index={selectedIdx} onStep={step}
                               time={time} onJump={setSel} indexMap={indexMap}
                               panels={panels} onTogglePanel={togglePanel}
                               onEditSpeaker={() => setSpeakerTarget(selected)}
                               onOpenSongSheet={() => setSongSheetCue(selected)}
                               alts={altsMap[selected.id] ?? null}
                               heard={heardMap[selected.id] ?? null}
                               onClearAlts={() => setAltsMap((m) => { const n = { ...m }; delete n[selected.id]; return n; })}
                               onClearHeard={() => setHeardMap((m) => { const n = { ...m }; delete n[selected.id]; return n; })}
                               onRetranslate={(instr) => runRetranslate(selected, selectedIdx, instr)}
                               onRelisten={(instr) => runRelisten(selected, selectedIdx, instr)}
                               onSplit={() => edit(() => api.splitCue(s.pid!, selected.id, time), "已拆成两条")}
                               onPieces={(body) => edit(() => api.cuePieces(s.pid!, selected.id, body),
                                 body.action === "join" ? "已合成一段" : body.action === "cut" ? "已分成两段"
                                   : body.action === "swap" ? "已交换两段的顺序"
                                   : body.action === "show" ? "已更改这一段的原文显示"
                                   : body.action === "layout" ? "已更改这一段的版式"
                                   : body.action === "type" ? (["info", "name", "title"].includes(body.type ?? "") ? "这一段已拆成单独的说明" : "已更改这一段的类型")
                                   : body.at === "all" ? "已全部拆成单独的字幕" : "已拆成两条字幕")}
                               onDelete={() => void deleteIds([selected.id])} deleting={deleting} />
          : <div className="isec dim">点时间轴或列表里的一条字幕，在这里对照来源、修改原文 / 译文 / 读音。</div>}
      </aside>
    </div>
  );
}

const CueRow = memo(function CueRow({ cue: c, num, target, isSel, isMulti, isCur, isFlash, onClick, onEditSpeaker }: {
  cue: Cue; num: number; target: string;
  isSel: boolean; isMulti: boolean; isCur: boolean; isFlash: boolean;
  onClick: (id: string, e: React.MouseEvent) => void;
  onEditSpeaker: (c: Cue) => void;
}) {
  const edits = openAutoEdits(c);
  const flags = shownFlags(c, edits);
  const hasSongDiff = edits.some((e) => e.kind === "song");
  return (
    <tr data-id={c.id} className={`${isSel ? "sel" : ""} ${isMulti ? "multi" : ""} ${isCur ? "cur" : ""} ${isFlash ? "flash" : ""} ${edits.length ? "song-diff" : ""}`} onClick={(e) => onClick(c.id, e)}>
      <td><span className={`dot ${c.review}`} /></td><td className="dim">{num}</td>
      <td className="t">{fmt(c.start)} → {fmt(c.end)}</td><td className="typ">{TYPE_LBL[c.type] ?? c.type}</td>
      <td>
        {c.sources.map((x) => <span key={x} className={`badge b-${x[0]}`} style={{ marginRight: 3 }}>{SRC_LBL[x[0]]}</span>)}
        {edits.map((e) => (
          <span key={`${e.kind}-${e.field}`} className="badge b-sdiff" style={{ marginRight: 3 }} title={autoEditTip(e)}>
            {AUTO_KIND[e.kind]?.tag ?? e.kind}{e.applied ? "" : "?"}
          </span>
        ))}
        {!hasSongDiff && c.song_ref && (
          <span className="badge b-song" title={`已套用歌曲库《${c.song_ref.title}》`}>♪ 词库</span>
        )}
      </td>
      <td className="ja">{c.speaker && (
        <b className="spk-tag click" style={{ background: spkColor(c.speaker) }}
           title={`说话人「${c.speaker}」— 点击改名、批量合并或录入作品声纹库`}
           onClick={(e) => { e.stopPropagation(); onEditSpeaker(c); }}>{c.speaker}</b>
      )}<Pieces cue={c} text={c.orig.text} /></td><td><Pieces cue={c} text={c.tr[target]?.text ?? ""} /></td>
      <td className="fl">{flags.map((f) => FLAG_LBL[f] ?? f).join(" · ")}</td>
    </tr>
  );
});

/** 用“｜”分段的字幕：每段一行显示（输出时每段单独一屏）。 */
function Pieces({ cue, text }: { cue: Cue; text: string }) {
  const ps = text.split("｜").filter((p) => p.trim());
  if (!cue.parts || ps.length < 2) return <>{text.replace(/｜/g, "")}</>;
  return <>{ps.map((p, i) => <div key={i} className="piece">{p}</div>)}</>;
}

type PieceAction = { action: "split" | "join"; at: number | "all" } | { action: "cut"; t: number }
  | { action: "swap"; seg: number; with: number }
  | { action: "type"; seg: number; type: string | null } | { action: "show"; seg: number; show: "on" | "off" | null }
  | { action: "layout"; seg: number; layout: string | null };

const splitBars = (text: string) => text.split("｜").filter((p) => p.trim());

function Inspector({ cue, index, onStep, time, onJump, indexMap, panels, onTogglePanel, onEditSpeaker, onOpenSongSheet, alts, heard, onClearAlts, onClearHeard, onRetranslate, onRelisten, onSplit, onPieces, onDelete, deleting }: {
  cue: Cue; index: number; onStep: (d: number) => void; time: number;
  onJump: (id: string) => void; indexMap: Map<string, number>;
  panels: InspectorPanels; onTogglePanel: (k: keyof InspectorPanels) => void;
  onEditSpeaker: () => void; onOpenSongSheet: () => void;
  alts: { orig: string; tr: string }[] | "loading" | null;
  heard: { orig: string; tr: string; reason: string; lang: string } | "loading" | null;
  onClearAlts: () => void; onClearHeard: () => void;
  onRetranslate: (instruction: string) => void; onRelisten: (instruction: string) => void;
  onSplit: () => void; onPieces: (body: PieceAction) => void;
  onDelete: () => void; deleting: boolean;
}) {
  const canSplit = time > cue.start + 0.2 && time < cue.end - 0.2;
  const s = useStore();
  const d = s.data!;
  // “自动”只对设成“自动”的原文层生效；设成“开”的原文层画面上已有也照样显示（标签要说实话）
  const allLayouts = (s.config?.effective?.render?.layouts ?? {}) as Record<string, SubLayout>;
  const fbLayout = String(s.config?.effective?.render?.fallback_layout ?? "bilingual");
  const origModes = ((s.config?.effective?.render?.profiles ?? []) as Profile[]).filter((p) => p.enabled)
    .flatMap((p) => {
      const lname = (p.follow_cue_layout && cue.layout) || p.type_layouts?.[cue.type] || p.default_layout;
      if (lname === "off") return [];
      const ly = allLayouts[lname] ?? allLayouts[fbLayout];
      return (ly?.layers ?? []).filter((l) => l.role === "original").map((l) => ({ name: p.name, show: l.show }));
    });
  const alwaysOn = origModes.filter((m) => m.show === "on").map((m) => m.name);
  const autoHides = origModes.some((m) => m.show === "auto");
  const onscreenLbl = (where: string) => !alwaysOn.length ? `${where}画面上已有，不显示`
    : autoHides ? `${where}画面上已有，不显示；但「${alwaysOn.join("」「")}」的原文层设成“开”，照样显示`
    : `${where}画面上已有，但原文层设成“开”，照样显示`;
  // 每段：时间 + 原文 + 各译文。没分段的字幕就是一段
  const multi = !!cue.parts && cue.parts.length > 1;
  const segs: [number, number][] = multi ? cue.parts! : [[cue.start, cue.end]];
  const fields = ["orig", ...d.targets];
  const fullText = (f: string) => (f === "orig" ? cue.orig.text : cue.tr[f]?.text ?? "");
  const piecesOf = (f: string) => {
    if (!multi) return [fullText(f)];
    const ps = splitBars(fullText(f));
    return segs.map((_, i) => ps[i] ?? "");
  };
  const [texts, setTexts] = useState<Record<string, string[]>>(() => Object.fromEntries(fields.map((f) => [f, piecesOf(f)])));
  const [instr, setInstr] = useState("");
  const [busy, setBusy] = useState(false);
  const aiBusy = alts === "loading" || heard === "loading";
  const [scaleDraft, setScaleDraft] = useState<number | null>(null);
  useEffect(() => { setScaleDraft(null); }, [cue.id, cue.style_override?.size_scale]);
  const [maxRowsDraft, setMaxRowsDraft] = useState<string | null>(null);
  useEffect(() => { setMaxRowsDraft(null); }, [cue.id, cue.style_override?.max_rows]);
  const [outlineDraft, setOutlineDraft] = useState<string | null>(null);
  useEffect(() => { setOutlineDraft(null); }, [cue.id, cue.style_override?.outline]);
  const [pop, setPop] = useState<{ wi: number; si: number; x: number; y: number; value: string } | null>(null);
  const ocrSrc: FusedItem["src"] = ["info", "name", "title"].includes(cue.type) ? "info" : "telop";
  const items: Record<string, FusedItem> = useMemo(() => ({
    ...Object.fromEntries(d.subs.map((c) => [c.id, { ...c, src: "subs" as const }])),
    ...Object.fromEntries(d.ocr.map((c) => [c.id, { ...c, src: ocrSrc, ocr_score: c.score }])),
    ...Object.fromEntries(d.asr.map((c) => [c.id, { ...c, src: "asr" as const }])),
    ...Object.fromEntries(d.fused.items.map((it) => [it.id, it])),
  }), [d.subs, d.ocr, d.asr, d.fused.items, ocrSrc]);
  const words: Word[] = d.tokens[cue.id]?.orig ?? [];
  const curSeg = segs.findIndex(([a, b]) => time >= a && time < b);
  const canCut = curSeg >= 0 && time > segs[curSeg][0] + 0.2 && time < segs[curSeg][1] - 0.2;

  const patch = async (body: Record<string, unknown>, msg?: string) => {
    if (!s.pid) return;
    setBusy(true);
    try { await s.applyEdit(await api.editCue(s.pid, cue.id, body)); if (msg) s.toast(msg); }
    catch (e) { s.setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const saveText = (f: string) => {
    const joined = multi ? texts[f].map((p) => p.trim()).join("｜") : texts[f][0];
    if (joined === fullText(f)) return;
    patch(f === "orig" ? { orig: joined } : { tr: { [f]: joined } }, "已保存");
  };
  const setPiece = (f: string, i: number, v: string) => setTexts({ ...texts, [f]: texts[f].map((p, k) => (k === i ? v : p)) });
  // 改某段的开始 / 结束：相邻那段跟着动；第一段的开始、最后一段的结束就是整条字幕的起止
  const saveTime = (i: number, edge: 0 | 1, v: number) => {
    if (!Number.isFinite(v) || Math.abs(v - segs[i][edge]) < 0.0005) return;  // 没改（输入框精确到毫秒）
    const ps = segs.map(([a, b]) => [a, b] as [number, number]);
    ps[i][edge] = v;
    if (edge === 0 && i > 0) ps[i - 1][1] = v;
    if (edge === 1 && i < ps.length - 1) ps[i + 1][0] = v;
    if (ps.some(([a, b]) => b - a < 0.2)) { s.setError("每段至少要 0.2 秒，而且不能和相邻的段颠倒"); return; }
    const body: Record<string, unknown> = {};
    if (Math.abs(ps[0][0] - cue.start) >= 0.0005) body.start = ps[0][0];
    if (Math.abs(ps[ps.length - 1][1] - cue.end) >= 0.0005) body.end = ps[ps.length - 1][1];
    if (multi) body.parts = ps;
    patch(body, "时间已保存");
  };
  const retranslate = () => onRetranslate(instr);
  const relisten = () => onRelisten(instr);
  const saveReading = async () => {
    if (!pop || !s.pid) return;
    const w = words[pop.wi];
    // 读音词典按整词记：未改的段沿用原读音
    const reading = w.segs.map((sg, i) => (i === pop.si ? pop.value : sg[1] ?? sg[0])).join("");
    setPop(null);
    try { await api.addReading(s.pid, { lang: d.src, src: w.t, reading }); await s.reload(); s.toast(`已记入读音词典：${w.t} → ${reading}`); }
    catch (e) { s.setError((e as Error).message); }
  };

  const isInfo = ["info", "name", "title"].includes(cue.type);
  const layouts = (s.config?.effective?.render?.layouts ?? {}) as Record<string, { placement?: string; vertical?: string }>;
  const layoutNames = Object.keys(layouts);
  const profs = (s.config?.effective?.render?.profiles ?? []) as Profile[];
  const activeProf = profs.find((p) => p.enabled && p.format === "ass") ?? profs[0];
  const mappedLayout = activeProf?.type_layouts?.[cue.type];
  const autoLayoutLbl = mappedLayout === "off" ? "不输出" : (mappedLayout || activeProf?.default_layout || "bilingual");
  const effLayoutName = cue.layout || (mappedLayout && mappedLayout !== "off" ? mappedLayout : activeProf?.default_layout || "bilingual");
  const effLayoutCfg = layouts[effLayoutName];
  const isDockLayout = effLayoutCfg?.placement === "dock" && !Array.isArray(cue.near) && !cue.pos;
  const autoNearRect = useMemo(() => {
    if (isInfo || isDockLayout || !cue.onscreen || cue.near === "bottom" || Array.isArray(cue.near) || cue.pos || cue.align != null) return null;
    const cands = cue.sources
      .map((id) => items[id])
      .filter((it): it is NonNullable<typeof it> & { rect: [number, number, number, number] } =>
        !!it && Array.isArray(it.rect) && it.rect.length === 4 && it.rect[0] < it.rect[2] && it.rect[1] < it.rect[3]);
    if (!cands.length) return null;
    if (cands.length === 1) return cands[0].rect;
    const area = (r: [number, number, number, number]) => Math.max(1e-6, (r[2] - r[0]) * (r[3] - r[1]));
    const boxesNear = (r: [number, number, number, number], b: [number, number, number, number]) => {
      const gap = Math.max(b[3] - b[1], r[3] - r[1], 0.02) * 1.5;
      const sameRow = Math.min(r[3], b[3]) - Math.max(r[1], b[1]) >= 0.5 * Math.min(r[3] - r[1], b[3] - b[1]);
      if (sameRow && r[0] < b[2] + 0.12 && b[0] < r[2] + 0.12) return true;
      return r[0] < b[2] + gap && b[0] < r[2] + gap && r[1] < b[3] + gap && b[1] < r[3] + gap;
    };
    const best = cands.reduce((a, b) => ((b.ocr_score ?? 1) * area(b.rect) > (a.ocr_score ?? 1) * area(a.rect) ? b : a));
    const group: [number, number, number, number][] = [best.rect];
    let rest = cands.filter((x) => x !== best).map((x) => x.rect);
    while (rest.length) {
      const add = rest.filter((r) => group.some((g) => boxesNear(r, g)));
      if (!add.length) break;
      group.push(...add);
      rest = rest.filter((r) => !add.includes(r));
    }
    return [
      Math.min(...group.map((r) => r[0])), Math.min(...group.map((r) => r[1])),
      Math.max(...group.map((r) => r[2])), Math.max(...group.map((r) => r[3])),
    ] as [number, number, number, number];
  }, [isInfo, isDockLayout, cue.onscreen, cue.near, cue.pos, cue.align, cue.sources, items]);
  const refRect = isInfo ? cue.rect : (Array.isArray(cue.near) ? cue.near : autoNearRect);
  const autoV = !!refRect && (refRect[3] - refRect[1]) > (refRect[2] - refRect[0]) * (d.aspect || 16 / 9) * 1.5;
  const isVert = cue.vertical === true || (cue.vertical !== false && (effLayoutCfg?.vertical === "vertical" || (effLayoutCfg?.vertical !== "horizontal" && autoV)));
  const guessCount = words.filter((w) => w.guess && w.segs.some((sg) => sg.length > 1)).length;
  const edits = openAutoEdits(cue);
  const flags = shownFlags(cue, edits);
  const hasSongDiff = edits.some((e) => e.kind === "song");
  const settleAuto = (ae: AutoEdit, state: "kept" | "ignored", text?: string, msg?: string) => {
    const base: AutoEdit[] = [...(cue.auto_edits ?? [])];
    const idx = base.findIndex((x) => x.kind === ae.kind && x.field === ae.field);
    if (idx >= 0) base[idx] = { ...base[idx], state };
    else base.push({ ...ae, state });
    const body: Record<string, unknown> = { auto_edits: base };
    if (text !== undefined) {
      if (ae.field === "orig") body.orig = text;
      else if (ae.field.startsWith("tr.")) body.tr = { [ae.field.slice(3)]: text };
    }
    patch(body, msg);
  };

  return (
    <div className="insp-shell">
      {/* 固定顶栏：序号、状态/问题角标、已审/标记、上下切条 */}
      <div className="insp-head">
        <h3 style={{ margin: 0 }}>#{index + 1}</h3>
        <span className={`dot ${cue.review}`} />
        <span className="dim" style={{ fontSize: 12 }}>{REVIEW_LBL[cue.review]}</span>
        {cue.speaker ? (
          <b className="spk-tag click" style={{ background: spkColor(cue.speaker), fontSize: 11, padding: "1px 6px", lineHeight: "17px" }}
             title="点击修改说话人、批量合并同类标签或录入作品声纹库" onClick={onEditSpeaker}>{cue.speaker}</b>
        ) : (
          <button type="button" className="btn sm ghost" style={{ padding: "1px 6px", fontSize: 11.5 }}
                  title="为本条设置说话人标签" onClick={(e) => { e.currentTarget.blur(); onEditSpeaker(); }}>＋ 说话人</button>
        )}
        {flags.map((f) => <span key={f} className="chip mini warn">{FLAG_LBL[f] ?? f}</span>)}
        {cue.song_ref && (
          <button type="button" className="chip mini tpl" style={{ cursor: "pointer", border: "none" }}
                  title="已关联作品歌曲库 — 点击查看完整歌词清单、定位已对上的句子或一键补录漏听歌词"
                  onClick={(e) => { e.currentTarget.blur(); onOpenSongSheet(); }}>
            ♪ 《{cue.song_ref.title}》{hasSongDiff ? "" : " ▾"}
          </button>
        )}
        <span className="sp" />
        <button type="button" className={`btn sm${cue.review === "ok" ? " okb" : " pri"}`} disabled={busy}
                title={cue.review === "ok" ? "已审（点击改回待审校）" : "标记为已审"}
                onClick={(e) => { e.currentTarget.blur(); patch({ review: cue.review === "ok" ? "todo" : "ok" }, cue.review === "ok" ? "已改回待审校" : "已标记为已审"); }}>
          {cue.review === "ok" ? "✓ 已审" : "✓ 标已审"}
        </button>
        <button type="button" className={`btn sm${cue.review === "flag" ? " warn" : ""}`} disabled={busy}
                title="有问题、回头再看：在「已标记」里能找到（播放时按 M）"
                onClick={(e) => { e.currentTarget.blur(); patch({ review: cue.review === "flag" ? "todo" : "flag" }, cue.review === "flag" ? "已取消标记" : "已标记，回头在「已标记」里找"); }}>
          ⚑ {cue.review === "flag" ? "已标" : "标记"}
        </button>
        <div className="seg">
          <button type="button" title="上一条（↑ 或 J）" onClick={(e) => { e.currentTarget.blur(); onStep(-1); }}>↑</button>
          <button type="button" title="下一条（↓ 或 K）" onClick={(e) => { e.currentTarget.blur(); onStep(1); }}>↓</button>
        </div>
      </div>

      {/* 中间滚动区 */}
      <div className="insp-body">
        {/* 1. 核心文本与时间区（打开即见，抬手即改） */}
        <div className="isec">
          {edits.map((ae) => {
            const k = AUTO_KIND[ae.kind];
            const isOrig = ae.field === "orig";
            const isOcr = ae.kind === "ocr";
            const headState = isOcr ? "" : (ae.applied ? " · 已自动修改" : ae.after ? " · 建议（未修改）" : ` · 已复核（${isOrig ? "保持原文" : "保持原译"}）`);
            const head = ae.kind === "song" && cue.song_ref?.title ? `♪ ${k?.title}（《${cue.song_ref.title}》）`
              : isOcr && ae.applied ? "画面字已校 · 与画面原字不同"
              : `${k?.title ?? ae.kind}${headState}`;
            return (
              <div key={`${ae.kind}-${ae.field}`} className="sdiff-box">
                <div className="row" style={{ gap: 6 }}>
                  <b>{head}</b>
                  <span className="sp" />
                  {ae.applied ? (
                    <>
                      {ae.before && (
                        <button type="button" className="btn sm" disabled={busy}
                                onClick={(e) => { e.currentTarget.blur(); settleAuto(ae, "ignored", ae.before, isOrig ? "已恢复为画面原字" : "已恢复为原译文"); }}>
                          恢复
                        </button>
                      )}
                      {isOcr && cue.onscreen && cue.show_orig !== "on" && (
                        <button type="button" className="btn sm pri" disabled={busy}
                                title="确认原片画面硬字幕有错字：保留纠错后的原文并在双语版式下显示该条原文"
                                onClick={(e) => {
                                  e.currentTarget.blur();
                                  const base: AutoEdit[] = [...(cue.auto_edits ?? [])];
                                  const idx = base.findIndex((x) => x.kind === ae.kind && x.field === ae.field);
                                  if (idx >= 0) base[idx] = { ...base[idx], state: "kept" };
                                  else base.push({ ...ae, state: "kept" });
                                  patch({ auto_edits: base, show_orig: "on" }, "已保留纠错并设为显示原文");
                                }}>
                          保留并显示原文
                        </button>
                      )}
                      <button type="button" className="btn sm" disabled={busy}
                              onClick={(e) => { e.currentTarget.blur(); settleAuto(ae, "kept", undefined, "已保留当前文字"); }}>
                        保留
                      </button>
                    </>
                  ) : ae.after ? (
                    <>
                      <button type="button" className="btn sm pri" disabled={busy}
                              onClick={(e) => { e.currentTarget.blur(); settleAuto(ae, "kept", ae.after, isOcr ? "已采用另一读法" : "已采用建议"); }}>
                        {isOcr ? "改为另一读法" : `改为建议${isOrig ? "原文" : "译文"}`}
                      </button>
                      <button type="button" className="btn sm" disabled={busy}
                              onClick={(e) => { e.currentTarget.blur(); settleAuto(ae, "ignored", undefined, isOrig ? "已保持原文，下次不再提示" : "已保持原译，下次不再提示"); }}>
                        {`保持${isOrig ? "原文" : "原译"}`}
                      </button>
                    </>
                  ) : (
                    <button type="button" className="btn sm" disabled={busy}
                            onClick={(e) => { e.currentTarget.blur(); settleAuto(ae, "ignored", undefined, "已确认"); }}>
                      知道了
                    </button>
                  )}
                </div>
                {ae.reason && <div className="sdiff-box-reason">{ae.reason}</div>}
                {ae.applied && ae.before && <div className={`sdiff-box-orig${isOrig ? " ja" : ""}`}>{isOcr ? "画面原字：" : isOrig ? "原字幕：" : "原译文："}{ae.before}</div>}
                {!ae.applied && ae.after && <div className={`sdiff-box-orig${isOrig ? " ja" : ""}`}>{isOcr ? "另一读法：" : "建议："}{ae.after}</div>}
                {ae.refs && ae.refs.length > 0 && (
                  <div className="sdiff-box-refs">
                    <span className="dim" style={{ fontSize: 11 }}>参照：</span>
                    {ae.refs.slice(0, 8).map((rid) => {
                      const n = indexMap.get(rid);
                      return n ? (
                        <button key={rid} type="button" className="btn sm ghost" style={{ padding: "0 5px", fontSize: 11 }}
                                onClick={(e) => { e.currentTarget.blur(); onJump(rid); }}>#{n}</button>
                      ) : null;
                    })}
                  </div>
                )}
              </div>
            );
          })}
          {multi ? (
            <>
              <div className="row" style={{ marginBottom: 6 }}>
                <b style={{ fontSize: 12.5 }}>分 {segs.length} 段依次显示</b>
                <span className="dim" style={{ fontSize: 12 }}>{(cue.end - cue.start).toFixed(1)}s</span>
                <span className="sp" />
                <button type="button" className="btn sm" disabled={busy || !canCut}
                        title={canCut ? `在 ${fmt(time)} 处把第 ${curSeg + 1} 段分成两段` : "把播放头移到某一段中间"}
                        onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "cut", t: time }); }}>✂ 分段</button>
                <button type="button" className="btn sm" disabled={busy} title="每段拆成一条单独的字幕"
                        onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "split", at: "all" }); }}>全拆开</button>
              </div>
              {segs.map(([a, b], i) => (
                <div key={i}>
                  {i > 0 && (
                    <div className="piece-gap">
                      <button type="button" className="btn sm" disabled={busy} title={`从 ${fmt(a)} 处拆成两条单独的字幕`} onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "split", at: i }); }}>✂ 拆成两条</button>
                      <button type="button" className="btn sm" disabled={busy} title={`第 ${i} 段和第 ${i + 1} 段合成一段（一屏）`} onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "join", at: i }); }}>⤒ 合并上段</button>
                    </div>
                  )}
                  <div className={`piece-card ${i === curSeg ? "cur" : ""}`}>
                    <div className="row piece-time">
                      <b>第 {i + 1} 段</b>
                      <TimeInput value={a} now={time} onCommit={(v) => saveTime(i, 0, v)} />→
                      <TimeInput value={b} now={time} onCommit={(v) => saveTime(i, 1, v)} />
                      <span className="dim">{(b - a).toFixed(1)}s</span>
                      <span className="sp" />
                      <button type="button" className="iconbtn" disabled={busy || i === 0} title="和上一段交换内容"
                              onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "swap", seg: i, with: i - 1 }); }}>↑</button>
                      <button type="button" className="iconbtn" disabled={busy || i === segs.length - 1} title="和下一段交换内容"
                              onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "swap", seg: i, with: i + 1 }); }}>↓</button>
                    </div>
                    {(() => {
                      const ty = cue.parts_type?.[i] ?? "";
                      const sh = cue.parts_show?.[i] ?? "";
                      const pl = cue.parts_layout?.[i] ?? "";
                      const autoOn = cue.show_orig ? (cue.show_orig === "on" ? "显示" : "不显示")
                        : (cue.parts_onscreen?.[i] ? onscreenLbl("") : "显示");
                      return (
                        <div className="row wrap piece-opts">
                          <span className="lbl">类型</span>
                          <select className="inp" value={ty} onChange={(e) => { onPieces({ action: "type", seg: i, type: e.target.value || null }); e.currentTarget.blur(); }}>
                            <option value="">跟随整条（{TYPE_LBL[cue.type] ?? cue.type}）</option>
                            {["dialogue", "monologue", "narration", "song", "sfx"].map((k) => <option key={k} value={k}>{TYPE_LBL[k]}</option>)}
                            <option value="info">说明（拆成单独一条）</option>
                          </select>
                          <span className="lbl">版式</span>
                          <select className="inp" value={pl} onChange={(e) => { onPieces({ action: "layout", seg: i, layout: e.target.value || null }); e.currentTarget.blur(); }}>
                            <option value="">跟随整条{cue.layout ? `（${cue.layout}）` : ""}</option>
                            {pl && !layoutNames.includes(pl) && <option value={pl}>{pl}（已删除）</option>}
                            {layoutNames.map((n) => <option key={n} value={n}>{n}</option>)}
                          </select>
                          <span className="lbl">原文</span>
                          <select className="inp" value={sh} onChange={(e) => { onPieces({ action: "show", seg: i, show: (e.target.value || null) as "on" | "off" | null }); e.currentTarget.blur(); }}>
                            <option value="">跟随整条（{autoOn}）</option>
                            <option value="on">显示</option>
                            <option value="off">不显示</option>
                          </select>
                        </div>
                      );
                    })()}
                    <label className="lbl">原文</label>
                    <textarea className="inp ja" rows={2} value={texts.orig[i]} onChange={(e) => setPiece("orig", i, e.target.value)} onBlur={() => saveText("orig")} />
                    {d.targets.map((t) => (
                      <div key={t}>
                        <label className="lbl">{langName(t, s.langs)}</label>
                        <textarea className="inp" rows={2} style={{ fontSize: 14.5 }} value={texts[t][i]} onChange={(e) => setPiece(t, i, e.target.value)} onBlur={() => saveText(t)} />
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </>
          ) : (
            <div className="col" style={{ gap: 6 }}>
              <div className="row piece-time">
                <TimeInput value={segs[0][0]} now={time} onCommit={(v) => saveTime(0, 0, v)} />
                <span className="dim">→</span>
                <TimeInput value={segs[0][1]} now={time} onCommit={(v) => saveTime(0, 1, v)} />
                <span className="dim">{(segs[0][1] - segs[0][0]).toFixed(1)}s</span>
                <span className="sp" />
                <button type="button" className="btn sm" disabled={busy || !canCut}
                        title={canCut ? `在 ${fmt(time)} 处把这条字幕分成两段依次显示` : "把播放头移到这条字幕中间可分段"}
                        onClick={(e) => { e.currentTarget.blur(); onPieces({ action: "cut", t: time }); }}>✂ 分段</button>
              </div>
              <div>
                <div className="row" style={{ marginBottom: 2 }}>
                  <label className="lbl">原文</label>
                </div>
                <textarea className="inp ja" rows={2} value={texts.orig[0]} onChange={(e) => setPiece("orig", 0, e.target.value)} onBlur={() => saveText("orig")} />
              </div>
              {d.targets.map((t) => (
                <div key={t}>
                  <div className="row" style={{ marginBottom: 2 }}>
                    <label className="lbl">{langName(t, s.langs)}</label>
                  </div>
                  <textarea className="inp" rows={2} style={{ fontSize: 14.5 }} value={texts[t][0]} onChange={(e) => setPiece(t, 0, e.target.value)} onBlur={() => saveText(t)} />
                </div>
              ))}
            </div>
          )}

          <div className="row" style={{ marginTop: 8, gap: 6 }}>
            <button type="button" className="btn sm" disabled={busy || aiBusy} onClick={(e) => { e.currentTarget.blur(); retranslate(); }}
                    title={multi ? "整句一起重译，候选会按同样的段数分好" : "重新翻译这一句"}>
              {alts === "loading" ? "⏳ 重译中…" : "↻ 重译"}
            </button>
            <button type="button" className="btn sm" disabled={busy || aiBusy} onClick={(e) => { e.currentTarget.blur(); relisten(); }}
                    title="截取这句前后 3 秒原声 + 画面帧 + 本集术语表，请大模型重新精听并给出原文和译文建议">
              {heard === "loading" ? "⏳ 精听中…" : "🎧 精听"}
            </button>
            <input className="inp" style={{ flex: 1 }} placeholder="附加要求（如：更口语化）" value={instr} onChange={(e) => setInstr(e.target.value)} />
          </div>
          {heard && (
            <div className="alts">
              {heard === "loading" ? <div className="dim" style={{ marginTop: 8 }}>正在截取原声和画面精听（可在右下角查看实时阶段或取消）…</div> : (
                <button type="button" onClick={() => {
                  const body: Record<string, unknown> = { orig: heard.orig, parts: null };
                  if (heard.tr) body.tr = { [heard.lang || d.targets[0]]: heard.tr };
                  patch(body, "已按精听结果更新原文与译文（Ctrl+Z 可撤销）");
                  onClearHeard();
                }}>
                  <div className="dim" style={{ fontSize: 11 }}>精听建议{heard.reason ? ` · ${heard.reason}` : ""}（点此采纳）</div>
                  <div className="piece ja">{heard.orig}</div>
                  {heard.tr && <div className="piece">{heard.tr}</div>}
                </button>
              )}
            </div>
          )}
          {alts && (
            <div className="alts">
              {alts === "loading" ? <div className="dim" style={{ marginTop: 8 }}>正在请求大模型生成译文候选（可在右下角查看实时阶段或取消）…</div> : alts.map((alt) => {
                const resplit = alt.orig !== cue.orig.text;
                const op = splitBars(alt.orig), tp = splitBars(alt.tr);
                return (
                  <button type="button" key={alt.orig + alt.tr} onClick={() => {
                    patch({ tr: { [d.targets[0]]: alt.tr }, ...(resplit ? { orig: alt.orig, parts: null } : {}) }, resplit ? "已替换译文并重新分段" : "已替换译文");
                    onClearAlts();
                  }}>
                    <div className="dim" style={{ fontSize: 11 }}>{tp.length > 1 ? `分 ${tp.length} 段` : "不分段"}{resplit ? " · 分段有调整" : ""}</div>
                    {tp.map((p, i) => <div key={i} className="piece">{p}{resplit && op[i] && <div className="dim ja" style={{ fontSize: 11 }}>{op[i]}</div>}</div>)}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* 2. 紧凑直出高频属性区（类型、版式、原文显示、排布、迷你九宫格、对齐、跟随全部免展开直点） */}
        <div className="isec insp-props">
          {/* 第 1 行：类型 + 版式 双列 */}
          <div className="prop-grid2">
            <div className="prop-cell">
              <span className="lbl">类型</span>
              <select className="inp" value={cue.type} onChange={(e) => { patch({ type: e.target.value }); e.currentTarget.blur(); }}>
                {Object.entries(TYPE_LBL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </div>
            <div className="prop-cell">
              <span className="lbl">版式</span>
              <select className="inp" value={cue.layout ?? ""}
                      title="决定这条字幕的图层顺序、样式、画面位置与对齐（在「输出 › 版式」里自定义）"
                      onChange={(e) => { patch({ layout: e.target.value || null }, e.target.value ? `已设为版式「${e.target.value}」` : "已恢复按类型自动匹配版式"); e.currentTarget.blur(); }}>
                <option value="">自动 ({autoLayoutLbl})</option>
                {cue.layout && !layouts[cue.layout] && <option value={cue.layout}>{cue.layout}（已删除）</option>}
                {layoutNames.map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </div>
          </div>

          {/* 第 2 行：原文层显示 + 横竖排布（一键直点分段按钮） */}
          <div className={isInfo ? "row" : "prop-grid2"}>
            {!isInfo && (() => {
              const onSegs = (cue.parts_onscreen ?? []).flatMap((on, i) => (on ? [i + 1] : []));
              const autoTip = cue.onscreen ? `自动（${onscreenLbl("")}）`
                : onSegs.length ? `自动（${onscreenLbl(`第 ${onSegs.join("、")} 段`)}）` : "自动（显示）";
              const autoHideNow = (cue.onscreen || onSegs.length > 0) && !alwaysOn.length;
              const curShow = cue.show_orig ?? "auto";
              return (
                <div className="prop-cell">
                  <span className="lbl" title="输出的字幕里显示不显示原文（只影响有原文图层的方案）">原文</span>
                  <div className="seg prop-seg">
                    <button type="button" className={curShow === "auto" ? "on" : ""} title={autoTip}
                            onClick={(e) => { e.currentTarget.blur(); patch({ show_orig: null }, "原文显示已恢复自动"); }}>
                      {autoHideNow ? "自动(隐)" : "自动(显)"}
                    </button>
                    <button type="button" className={curShow === "on" ? "on" : ""} title="强制显示原文图层"
                            onClick={(e) => { e.currentTarget.blur(); patch({ show_orig: "on" }, "已设为显示原文"); }}>显</button>
                    <button type="button" className={curShow === "off" ? "on" : ""} title="强制隐藏原文图层"
                            onClick={(e) => { e.currentTarget.blur(); patch({ show_orig: "off" }, "已设为不显示原文"); }}>隐</button>
                  </div>
                </div>
              );
            })()}
            {(() => {
              const curV = cue.vertical === true ? "v" : cue.vertical === false ? "h" : "auto";
              return (
                <div className="prop-cell" style={isInfo ? { flex: 1 } : undefined}>
                  <span className="lbl">排布</span>
                  <div className="seg prop-seg" title="字幕横排还是竖排（自动：贴在竖排画面字旁边时竖排，其余横排）">
                    <button type="button" className={curV === "auto" ? "on" : ""}
                            onClick={(e) => { e.currentTarget.blur(); patch({ vertical: null }, "已恢复自动排布方向"); }}>
                      自动({autoV ? "竖" : "横"})
                    </button>
                    <button type="button" className={curV === "h" ? "on" : ""}
                            onClick={(e) => { e.currentTarget.blur(); patch({ vertical: false }, "已设为横排"); }}>横</button>
                    <button type="button" className={curV === "v" ? "on" : ""}
                            onClick={(e) => { e.currentTarget.blur(); patch({ vertical: true }, "已设为竖排"); }}>竖</button>
                  </div>
                </div>
              );
            })()}
          </div>

          {/* 第 3 行：左侧迷你 3×3 画面停靠盘 + 右侧文字对齐 & 跟随目标 */}
          <div className="dock-row">
            <div className="dock-left">
              <div className="minidock" title="画面九宫格停靠（也可直接在视频画面上拖动字幕定位）">
                {MINI_DOCK.map(([an, icon, tip]) => (
                  <button type="button" key={an} className={!cue.pos && !cue.move_offset && cue.align === an ? "on" : ""} title={tip}
                          onClick={(e) => { e.currentTarget.blur(); patch({ align: an, pos: null, move_offset: null }, `已放到${tip}`); }}>{icon}</button>
                ))}
              </div>
              {cue.pos || cue.move_offset ? (
                <button type="button" className="dock-rst active" title="已在画面手动拖动定位，点击恢复自动位置"
                        onClick={(e) => { e.currentTarget.blur(); patch({ pos: null, move_offset: null, align: null }, "已恢复自动位置"); }}>手拖 · ↺自动</button>
              ) : cue.align ? (
                <button type="button" className="dock-rst active" title="点击恢复自动位置"
                        onClick={(e) => { e.currentTarget.blur(); patch({ align: null, pos: null, move_offset: null }, "已恢复自动位置"); }}>↺ 恢复自动</button>
              ) : (
                <span className="dock-rst dim">自动位置</span>
              )}
            </div>

            <div className="dock-right">
              {(() => {
                const cur = cue.text_align ?? "auto";
                const opts: [string, string, string][] = isVert
                  ? [["auto", "默认", "默认对齐"], ["start", "顶", "顶对齐"], ["center", "中", "居中"], ["end", "底", "底对齐"]]
                  : [["auto", "默认", "默认对齐"], ["start", "左", "左对齐"], ["center", "中", "居中"], ["end", "右", "右对齐"]];
                return (
                  <div className="prop-cell">
                    <span className="lbl">对齐</span>
                    <div className="seg prop-seg" title={isVert ? "竖排多列的列内垂直对齐（不影响画面位置）" : "横排多行的文字对齐（不影响画面位置）"}>
                      {opts.map(([v, short, full]) => (
                        <button type="button" key={v} className={cur === v ? "on" : ""} title={full}
                                onClick={(e) => { e.currentTarget.blur(); patch({ text_align: v === "auto" ? null : v }, `已设为${full}`); }}>{short}</button>
                      ))}
                    </div>
                  </div>
                );
              })()}

              {!isInfo ? (() => {
                const srcs = cue.sources.map((id) => items[id]).filter((it) => it?.rect && (it.src === "ocr" || it.src === "telop" || it.src === "info"));
                if (!srcs.length && !cue.near) return <div className="dim" style={{ fontSize: 11.5 }}>可在视频画面上直接拖动微调位置</div>;
                const same = (a?: number[] | string | null, b?: number[]) => Array.isArray(a) && JSON.stringify(a) === JSON.stringify(b);
                const value = cue.near === "bottom" ? "bottom"
                  : Array.isArray(cue.near) ? srcs.find((it) => same(cue.near, it.rect))?.id ?? "kept"
                  : "auto";
                return (
                  <div className="prop-cell">
                    <span className="lbl">跟随</span>
                    <select className="inp" value={value} disabled={!!cue.pos}
                            title={cue.pos ? "已在画面手动拖动定位（恢复自动后才按这里）" : "自动跟随对应的画面字、指定某块画面字，或脱离画面字放到底部"}
                            onChange={(e) => {
                              const v = e.target.value;
                              e.currentTarget.blur();
                              if (v !== "kept") patch({ near: v === "auto" ? null : v === "bottom" ? "bottom" : items[v].rect }, "位置已更改");
                            }}>
                      <option value="auto">自动（跟随画面字）</option>
                      <option value="bottom">底部（脱离画面字）</option>
                      {srcs.map((it) => <option key={it.id} value={it.id}>跟着 {it.id}：{it.text.replace(/\n/g, " ").slice(0, 14)}</option>)}
                      {value === "kept" && <option value="kept">跟着画面字（来源已变）</option>}
                    </select>
                  </div>
                );
              })() : (() => {
                const TOP = [0.3, 0.01, 0.7, 0.05];
                const same = (a?: number[], b?: number[]) => JSON.stringify(a) === JSON.stringify(b);
                const srcs = cue.sources.map((id) => items[id]).filter((it) => it?.rect);
                const value = same(cue.rect, TOP) ? "top" : srcs.find((it) => same(it.rect, cue.rect))?.id ?? "auto";
                return (
                  <div className="prop-cell">
                    <span className="lbl">跟随</span>
                    <select className="inp" value={value} disabled={!!cue.pos}
                            title={cue.pos ? "已在画面手动拖动定位（恢复自动后才按这里）" : "输出时译文贴在这处画面字旁边"}
                            onChange={(e) => {
                              const v = e.target.value;
                              e.currentTarget.blur();
                              patch({ rect: v === "auto" ? null : v === "top" ? TOP : items[v].rect }, "位置已更改");
                            }}>
                      <option value="auto">自动（主要画面字）</option>
                      {srcs.map((it) => <option key={it.id} value={it.id}>跟着 {it.id}：{it.text.replace(/\n/g, " ").slice(0, 14)}</option>)}
                      <option value="top">画面顶部</option>
                    </select>
                  </div>
                );
              })()}
            </div>
          </div>
        </div>

        {/* 3. 折叠记忆抽屉 ①：单条样式与高度微调（跨条记忆展开/收起状态） */}
        {(() => {
          const ov = cue.style_override ?? {};
          const activeKeys = Object.entries(ov).filter(([, v]) => v !== null && v !== undefined && v !== "");
          const hasOv = activeKeys.length > 0;
          const allStyles = (s.config?.effective?.render?.styles ?? {}) as Record<string, { font?: string }>;
          const knownFonts = [...new Set(Object.values(allStyles).map((x) => x.font).filter((x): x is string => !!x))];
          const setOv = (next: Record<string, unknown>, msg = "已微调单条样式") => {
            const merged = { ...ov, ...next };
            const clean = Object.fromEntries(Object.entries(merged).filter(([, v]) => v !== null && v !== undefined && v !== ""));
            patch({ style_override: Object.keys(clean).length ? clean : null }, msg);
          };
          const scalePct = scaleDraft ?? Math.round(((ov.size_scale ?? 1) as number) * 100);
          const commitScale = (pct: number) => {
            const v = pct / 100;
            const cur = ov.size_scale ?? 1;
            setScaleDraft(null);
            if (Math.abs(v - cur) < 0.001) return;
            setOv({ size_scale: v === 1 ? null : v }, `字号已调为 ${pct}%`);
          };
          const commitMaxRows = (raw: string) => {
            const str = raw.trim();
            setMaxRowsDraft(null);
            if (!str) {
              if (ov.max_rows != null) setOv({ max_rows: null }, "列高已恢复自动");
              return;
            }
            const n = Number(str);
            if (!Number.isFinite(n)) return;
            const v = Math.max(1, Math.min(40, Math.round(n)));
            if (v === ov.max_rows) return;
            setOv({ max_rows: v }, `单列字数上限已设为 ${v}`);
          };
          const commitOutline = (raw: string) => {
            const str = raw.trim();
            setOutlineDraft(null);
            if (!str) {
              if (ov.outline != null) setOv({ outline: null }, "描边已恢复默认");
              return;
            }
            const n = Number(str);
            if (!Number.isFinite(n)) return;
            const v = Math.max(0, Math.min(10, Math.round(n * 2) / 2));
            if (v === ov.outline) return;
            setOv({ outline: v }, "描边已更改");
          };
          return (
            <div className={`insp-fold${panels.styleOv ? " open" : ""}`}>
              <div className="insp-fold-hd" onClick={() => onTogglePanel("styleOv")}>
                <span className="arr">{panels.styleOv ? "▾" : "▸"}</span>
                <b>单条样式与高度微调</b>
                {hasOv ? <span className="chip mini ok">已微调 {activeKeys.length} 项</span> : <span className="dim">字号 / 折行 / 颜色</span>}
                <span className="sp" />
                {hasOv && (
                  <button type="button" className="btn sm ghost" onClick={(e) => { e.stopPropagation(); e.currentTarget.blur(); patch({ style_override: null }, "已恢复版式默认样式"); }}>
                    重置
                  </button>
                )}
              </div>
              {panels.styleOv && (
                <div className="insp-fold-bd">
                  <div className="kv" style={{ gridTemplateColumns: "44px 1fr", gap: "6px 8px" }}>
                    <span className="lbl">字号</span>
                    <div className="row" style={{ gap: 6 }}>
                      <input type="range" min={70} max={140} step={5} value={scalePct} style={{ flex: 1 }}
                             onChange={(e) => setScaleDraft(Number(e.target.value))}
                             onMouseUp={(e) => { commitScale(Number((e.target as HTMLInputElement).value)); (e.target as HTMLInputElement).blur(); }}
                             onTouchEnd={(e) => commitScale(Number((e.target as HTMLInputElement).value))}
                             onKeyUp={(e) => commitScale(Number((e.target as HTMLInputElement).value))} />
                      <span className="dim" style={{ minWidth: 38, textAlign: "right" }}>{scalePct}%</span>
                    </div>
                    {isVert ? (<>
                      <span className="lbl">列高</span>
                      <input className="inp" type="number" min={3} max={40} placeholder="自动（按原竖条）"
                             value={maxRowsDraft ?? (ov.max_rows == null ? "" : String(ov.max_rows))}
                             title="竖排单列最多放几个字（调大可拉高单列，减少强行分列；回车或失焦生效）"
                             onChange={(e) => setMaxRowsDraft(e.target.value)}
                             onBlur={(e) => commitMaxRows(e.target.value)}
                             onKeyDown={(e) => {
                               if (e.key === "Enter") { commitMaxRows((e.target as HTMLInputElement).value); (e.target as HTMLInputElement).blur(); }
                               else if (e.key === "Escape") { setMaxRowsDraft(null); (e.target as HTMLInputElement).blur(); }
                             }} />
                    </>) : (<>
                      <span className="lbl">折行</span>
                      <label className="row dim" style={{ gap: 6, cursor: "pointer" }} title="勾选后不再按全局行宽自动折行，仅按你手动输入的换行断行">
                        <input type="checkbox" checked={!!ov.no_wrap}
                               onChange={(e) => { setOv({ no_wrap: e.target.checked ? true : null }, e.target.checked ? "已关闭自动折行" : "已恢复自动折行"); e.currentTarget.blur(); }} />
                        不自动折行（保持单行）
                      </label>
                    </>)}
                    <span className="lbl">标点</span>
                    <label className="row dim" style={{ gap: 6, cursor: "pointer" }} title="勾选后保留本条句中与句末的句号、逗号等标点（适合带句号的作品标题或引用），不自动去句号或转成空格">
                      <input type="checkbox" checked={!!ov.keep_punct}
                             onChange={(e) => { setOv({ keep_punct: e.target.checked ? true : null }, e.target.checked ? "已开启保留标点" : "已恢复默认标点规范"); e.currentTarget.blur(); }} />
                      保留句中/句末标点（不去句号、不转空格）
                    </label>
                    <span className="lbl">底框</span>
                    <div className="row" style={{ gap: 8 }}>
                      <div className="seg">
                        {([["auto", "默认"], ["on", "开启"], ["off", "关闭"]] as const).map(([v, lbl]) => {
                          const cur = ov.box === true ? "on" : ov.box === false ? "off" : "auto";
                          return <button type="button" key={v} className={cur === v ? "on" : ""}
                                         onClick={(e) => { e.currentTarget.blur(); setOv({ box: v === "auto" ? null : v === "on" }, `底色框：${lbl}`); }}>{lbl}</button>;
                        })}
                      </div>
                    </div>
                    <span className="lbl">颜色</span>
                    <div className="row" style={{ gap: 6 }}>
                      <input type="color" value={ov.color || "#ffffff"}
                             onChange={(e) => { setOv({ color: e.target.value }, "文字颜色已更改"); e.currentTarget.blur(); }} />
                      <span className="dim" style={{ fontSize: 11.5 }}>{ov.color || "跟随版式"}</span>
                      {ov.color && <button type="button" className="btn sm" onClick={(e) => { e.currentTarget.blur(); setOv({ color: null }, "文字颜色已恢复默认"); }}>清除</button>}
                      <span className="sp" />
                      <span className="lbl">描边</span>
                      <input className="inp" style={{ width: 68 }} type="number" min={0} max={8} step={0.5} placeholder="默认"
                             value={outlineDraft ?? (ov.outline == null ? "" : String(ov.outline))}
                             onChange={(e) => setOutlineDraft(e.target.value)}
                             onBlur={(e) => commitOutline(e.target.value)}
                             onKeyDown={(e) => {
                               if (e.key === "Enter") { commitOutline((e.target as HTMLInputElement).value); (e.target as HTMLInputElement).blur(); }
                               else if (e.key === "Escape") { setOutlineDraft(null); (e.target as HTMLInputElement).blur(); }
                             }} />
                    </div>
                    <span className="lbl">字体</span>
                    <select className="inp" value={ov.font ?? ""}
                            onChange={(e) => { setOv({ font: e.target.value || null }, e.target.value ? `字体已设为 ${e.target.value}` : "字体已恢复默认"); e.currentTarget.blur(); }}>
                      <option value="">默认（跟随版式）</option>
                      {knownFonts.map((f) => <option key={f} value={f}>{f}</option>)}
                    </select>
                  </div>
                </div>
              )}
            </div>
          );
        })()}

        {/* 4. 折叠记忆抽屉 ②：读音校对（默认收起，点开后切换上下条保持展开） */}
        {words.length > 0 && (
          <div className={`insp-fold${panels.ruby ? " open" : ""}`}>
            <div className="insp-fold-hd" onClick={() => onTogglePanel("ruby")}>
              <span className="arr">{panels.ruby ? "▾" : "▸"}</span>
              <b>读音校对</b>
              {guessCount > 0 ? <span className="chip mini warn">{guessCount} 处待确认</span> : <span className="dim">点汉字改读音</span>}
            </div>
            {panels.ruby && (
              <div className="insp-fold-bd">
                <div className="origedit">
                  {words.map((w, wi) => w.segs.map((sg, si) => (sg.length > 1
                    ? <ruby key={`${wi}-${si}`} className={w.guess ? "guess" : ""} title={w.guess ? "读音来自分词器，待确认" : ""}
                            onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); setPop({ wi, si, x: r.left, y: r.bottom + 6, value: sg[1]! }); }}>
                        {sg[0]}<rt>{sg[1]}</rt></ruby>
                    : <span key={`${wi}-${si}`}>{sg[0]}</span>)))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* 5. 折叠记忆抽屉 ③：来源对照（默认收起，标题行直显来源路数与徽标，跨条记忆状态） */}
        <div className={`insp-fold${panels.sources ? " open" : ""}`}>
          <div className="insp-fold-hd" onClick={() => onTogglePanel("sources")}>
            <span className="arr">{panels.sources ? "▾" : "▸"}</span>
            <b>来源对照</b>
            <span className="dim">{cue.sources.length} 路</span>
            <div className="row" style={{ gap: 3 }}>
              {cue.sources.slice(0, 4).map((id) => <span key={id} className={`badge b-${id[0]}`}>{SRC_LBL[id[0]]}</span>)}
              {cue.sources.length > 4 && <span className="dim">+{cue.sources.length - 4}</span>}
            </div>
          </div>
          {panels.sources && (
            <div className="insp-fold-bd">
              {cue.sources.map((id) => {
                const it = items[id];
                if (!it) return null;
                return (
                  <div key={id} className="srcitem">
                    <span className={`badge b-${id[0]}`}>{SRC_LBL[id[0]]}</span><div className="tx">{it.text}</div>
                    <div className="meta">{id} · {fmt(it.start)}–{fmt(it.end)}{it.ocr_score ? ` · 置信度 ${Math.round(it.ocr_score * 100)}%` : ""}</div>
                    {it.asr_hint && <div className="meta" style={{ color: "var(--warn)" }}>语音参考：{it.asr_hint}</div>}
                    {it.crop && s.pid && <img src={api.cropUrl(s.pid, it.crop)} alt={id} />}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* 固定底栏：拆分、删除（合并请用列表 Shift / Ctrl 多选） */}
      <div className="insp-foot">
        <button type="button" className="btn sm" disabled={busy || !canSplit} title={canSplit ? `在 ${fmt(time)} 处拆成两条字幕` : "把播放头移到这条字幕中间"}
                onClick={(e) => { e.currentTarget.blur(); onSplit(); }}>✂ 拆成两条</button>
        <span className="sp" />
        <button type="button" className="btn sm ghost dim-danger" disabled={busy || deleting}
                title="删掉这一条（快捷键 Delete 或 Cmd/Ctrl+Backspace，Cmd/Ctrl+Z 可撤销）"
                onClick={(e) => { e.currentTarget.blur(); onDelete(); }}>删除</button>
      </div>

      {pop && (
        <div className="pop" style={{ left: Math.min(window.innerWidth - 260, pop.x), top: pop.y }}>
          <div className="lbl" style={{ marginBottom: 6 }}>「{words[pop.wi].segs[pop.si][0]}」的读音（记入读音词典：{words[pop.wi].t}）</div>
          <input className="inp ja" autoFocus value={pop.value} onChange={(e) => setPop({ ...pop, value: e.target.value })}
                 onKeyDown={(e) => { if (e.key === "Enter") saveReading(); if (e.key === "Escape") setPop(null); }} />
          <div className="row" style={{ justifyContent: "flex-end", marginTop: 8 }}>
            <button type="button" className="btn sm" onClick={() => setPop(null)}>取消</button>
            <button type="button" className="btn sm pri" onClick={saveReading}>保存</button>
          </div>
        </div>
      )}
    </div>
  );
}

function AlignSongModal({ pid, ids, seriesName, onClose, onAligned }: {
  pid: string;
  ids: string[];
  seriesName: string;
  onClose: () => void;
  onAligned: (r: EditResult & { song: SongItem; matched: number; total: number; locked: number; translated: number; saved_to_library: boolean; saved_translations: number }) => void | Promise<void>;
}) {
  const s = useStore();
  const [libSongs, setLibSongs] = useState<SongItem[]>([]);
  const [identifying, setIdentifying] = useState(false);
  const [identRes, setIdentRes] = useState<SongIdentifyResult | null>(null);
  const [aligning, setAligning] = useState(false);
  const [translateMissing, setTranslateMissing] = useState(true);
  const [saveToLibrary, setSaveToLibrary] = useState(true);
  const [panelKey, setPanelKey] = useState(0);

  useEffect(() => {
    if (!seriesName) return;
    api.seriesSongs(seriesName).then((r) => setLibSongs(r.songs ?? [])).catch(() => {});
  }, [seriesName]);

  const runIdentify = async () => {
    setIdentifying(true);
    try {
      const r = await s.runOp(`辨曲查找（${ids.length} 条）`, (op) => api.identifySong(pid, ids, op), { detail: "匹配作品库 / 听音辨曲…" });
      setIdentRes(r);
      setPanelKey((k) => k + 1);
      if (r.matched_library_song) {
        s.toast(`匹配到作品歌曲库《${r.matched_library_song.title}》（${r.matched_count}/${r.total} 句），可直接一键对齐`);
      } else if (r.identified?.title) {
        s.toast(`听音辨认结果：《${r.identified.title}》，请从下方候选确认或重搜`);
      } else {
        s.toast("未能从音频自动辨认出歌名，请在下方直接输入歌名查找或粘贴歌词");
      }
    } catch (e) {
      if (!isCancelledError(e)) s.setError((e as Error).message);
    } finally {
      setIdentifying(false);
    }
  };

  const applySong = async (song: SongItem) => {
    setAligning(true);
    try {
      const r = await s.runOp(`对齐歌曲《${song.title}》`, (op) => api.alignSong(pid, {
        ids,
        song,
        translate_missing: translateMissing,
        save_to_library: saveToLibrary,
      }, op), { detail: "校准歌词时间与卡拍…" });
      await onAligned(r);
    } catch (e) {
      if (!isCancelledError(e)) s.setError((e as Error).message);
    } finally {
      setAligning(false);
    }
  };

  return (
    <Modal onClose={onClose} width={860}>
      <div className="row" style={{ marginBottom: 10 }}>
        <h3 style={{ margin: 0 }}>🎵 作为歌曲对齐（已选 {ids.length} 条）</h3>
        <span className="sp" />
        <button type="button" className="btn sm pri" disabled={identifying || aligning} onClick={() => void runIdentify()}>
          {identifying ? "🎧 辨曲查找中…" : "🎧 自动匹配作品库 / 听音辨曲"}
        </button>
        <button type="button" className="modal-x" disabled={aligning} title="关闭（Esc）" onClick={onClose}>✕</button>
      </div>

      <div className="row wrap" style={{ gap: 12, marginBottom: 10 }}>
        <label className="row" style={{ gap: 5, cursor: "pointer" }}>
          <input type="checkbox" checked={translateMissing} onChange={(e) => setTranslateMissing(e.target.checked)} />
          <span className="hint">缺失译文的句子自动补译（已有锁译文直接复用）</span>
        </label>
        {seriesName && (
          <label className="row" style={{ gap: 5, cursor: "pointer" }}>
            <input type="checkbox" checked={saveToLibrary} onChange={(e) => setSaveToLibrary(e.target.checked)} />
            <span className="hint">同步沉淀原文与译文到作品「{seriesName}」歌曲库</span>
          </label>
        )}
      </div>

      {identRes?.matched_library_song && (
        <div className="card" style={{ marginBottom: 10, borderColor: "var(--acc)" }}>
          <div className="row wrap" style={{ gap: 8 }}>
            <span className="chip acc">作品歌曲库命中</span>
            <b>《{identRes.matched_library_song.title}》</b>
            <span className="dim">{identRes.matched_library_song.artist || "未知歌手"}</span>
            <span className="hint">预计匹配 {identRes.matched_count}/{identRes.total} 句</span>
            <span className="sp" />
            <button className="btn sm pri" disabled={aligning} onClick={() => void applySong(identRes.matched_library_song!)}>
              {aligning ? "对齐中…" : "一键对齐此曲"}
            </button>
          </div>
        </div>
      )}

      {libSongs.length > 0 && (
        <div style={{ marginBottom: 10, padding: "8px 10px", border: "1px solid var(--bd)", borderRadius: 8, background: "var(--bg2)" }}>
          <div className="row wrap" style={{ gap: 6 }}>
            <span className="hint">直接从作品歌曲库选用：</span>
            {libSongs.map((sg) => (
              <button key={sg.id || sg.title} className="btn sm" disabled={aligning}
                      onClick={() => void applySong(sg)}>
                🎵 {sg.title}{sg.artist ? ` · ${sg.artist}` : ""}
              </button>
            ))}
          </div>
        </div>
      )}

      <div style={{ borderTop: "1px solid var(--bd)", paddingTop: 10 }}>
        <div className="hint" style={{ marginBottom: 6 }}>或输入歌名 + 歌手查新歌 / 粘贴歌词结构化，选定后立即对齐选中字幕：</div>
        <SongLookupPanel
          key={panelKey}
          seriesName={seriesName}
          initialTitle={identRes?.identified?.title ?? ""}
          initialArtist={identRes?.identified?.artist ?? ""}
          initialRole={identRes?.identified?.role ?? "insert"}
          initialLookup={identRes?.lookup ?? null}
          confirmLabel={aligning ? "正在对齐并卡拍…" : `确认并对齐选中的 ${ids.length} 条字幕`}
          busyConfirm={aligning}
          onConfirm={applySong}
          onCancel={onClose}
        />
      </div>
    </Modal>
  );
}

const ANON_SPK_RE = /^S\d+$/i;

function SpeakerModal({
  pid,
  cue,
  cues,
  seriesName,
  glossaryTerms,
  onClose,
  onApplied,
}: {
  pid: string;
  cue: Cue;
  cues: Cue[];
  seriesName: string;
  glossaryTerms: { src: string; tr?: string; type?: string }[];
  onClose: () => void;
  onApplied: (r: EditResult, msg: string) => Promise<void>;
}) {
  const s = useStore();
  const oldSpeaker = (cue.speaker ?? "").trim();
  const [name, setName] = useState(oldSpeaker);
  const [enrollAfter, setEnrollAfter] = useState(false);
  const [busy, setBusy] = useState(false);
  const [voices, setVoices] = useState<VoiceSummary[]>([]);

  useEffect(() => {
    if (!seriesName) return;
    api.seriesVoices(seriesName).then((r) => setVoices(r.voices ?? [])).catch(() => {});
  }, [seriesName]);

  const epSpeakers = useMemo(() => {
    const counts = new Map<string, number>();
    for (const c of cues) {
      const spk = (c.speaker ?? "").trim();
      if (spk) counts.set(spk, (counts.get(spk) ?? 0) + 1);
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [cues]);

  const sameCount = oldSpeaker ? cues.filter((c) => (c.speaker ?? "").trim() === oldSpeaker).length : 0;
  const trimmed = name.trim();
  const existingTarget = trimmed && trimmed !== oldSpeaker ? epSpeakers.find(([sp]) => sp === trimmed) : undefined;
  const voiceNames = useMemo(() => new Set(voices.map((v) => v.name)), [voices]);

  const charSuggestions = useMemo(() => {
    const seen = new Set(epSpeakers.map(([sp]) => sp));
    const out: { label: string; tag: string }[] = [];
    for (const v of voices) {
      if (!seen.has(v.name)) {
        seen.add(v.name);
        out.push({ label: v.name, tag: "声纹库" });
      }
    }
    for (const t of glossaryTerms) {
      if (t.type === "人名") {
        const nm = (t.tr || t.src || "").trim();
        if (nm && !seen.has(nm)) {
          seen.add(nm);
          out.push({ label: nm, tag: "术语表" });
        }
      }
    }
    return out.slice(0, 16);
  }, [epSpeakers, voices, glossaryTerms]);

  const runRename = async (scope: "single" | "all", nextVal: string | null) => {
    if (busy) return;
    const willEnroll = Boolean(enrollAfter && seriesName && nextVal && !ANON_SPK_RE.test(nextVal));
    setBusy(true);
    try {
      const r = await api.renameSpeaker(pid, {
        scope,
        cid: cue.id,
        old_speaker: oldSpeaker || undefined,
        new_speaker: nextVal,
        enroll_series: willEnroll,
      });
      const parts: string[] = [];
      if (!nextVal) {
        parts.push(scope === "all" ? `已清除 ${r.changed} 条「${oldSpeaker}」的说话人标签` : "已清除本条说话人标签");
      } else if (scope === "all") {
        parts.push(existingTarget
          ? `已合并 ${r.changed} 条「${oldSpeaker}」→「${nextVal}」`
          : `已将全部 ${r.changed} 条「${oldSpeaker}」改名为「${nextVal}」`);
      } else {
        parts.push(`已将本条说话人设为「${nextVal}」`);
      }
      if (r.enrolled) {
        parts.push(`声纹已录入作品「${r.enrolled.series}」（${r.enrolled.voice.samples} 句 / ${r.enrolled.voice.duration.toFixed(1)}s）`);
      } else if (r.enroll_error) {
        s.setError(`改名成功，但声纹录入失败：${r.enroll_error}`);
      }
      parts.push("Ctrl+Z 可撤销");
      await onApplied(r, parts.join(" · "));
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const runEnrollOnly = async () => {
    if (busy || !seriesName || !oldSpeaker) return;
    setBusy(true);
    try {
      const voiceName = trimmed || oldSpeaker;
      const r = await api.enrollSpeaker(pid, { speaker: oldSpeaker, voice_name: voiceName, mode: "merge" });
      setVoices(r.voices ?? []);
      s.toast(`已将「${voiceName}」声纹录入作品「${r.series}」（${r.voice.samples} 句 / ${r.voice.duration.toFixed(1)}s），后续剧集将自动认人`);
      onClose();
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal onClose={() => { if (!busy) onClose(); }} width={540}>
      <div className="col" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 8 }}>
          <h3 style={{ margin: 0 }}>编辑说话人</h3>
          {oldSpeaker && (
            <b className="spk-tag" style={{ background: spkColor(oldSpeaker), fontSize: 11, padding: "1px 6px", lineHeight: "17px" }}>{oldSpeaker}</b>
          )}
          {sameCount > 0 && <span className="dim" style={{ fontSize: 12 }}>本集共有 {sameCount} 条相同标签</span>}
        </div>

        <div className="row" style={{ gap: 8 }}>
          <span className="lbl" style={{ minWidth: 68 }}>角色 / 标签</span>
          <input className="inp" autoFocus style={{ flex: 1 }} placeholder="输入角色名（如：犬塚信乃）或选择下方已有标签"
                 value={name} disabled={busy} onChange={(e) => setName(e.target.value)}
                 onKeyDown={(e) => {
                   if (e.key === "Enter" && trimmed) {
                     void runRename(oldSpeaker && sameCount > 1 ? "all" : "single", trimmed);
                   }
                 }} />
        </div>

        {epSpeakers.length > 0 && (
          <div className="col" style={{ gap: 4 }}>
            <span className="dim" style={{ fontSize: 11.5 }}>本集已有说话人（点击可直接合并到此角色）：</span>
            <div className="row wrap" style={{ gap: 5 }}>
              {epSpeakers.map(([sp, cnt]) => (
                <button key={sp} type="button" className="btn sm" disabled={busy}
                        style={trimmed === sp ? { borderColor: "var(--acc)", background: "var(--bg3)" } : undefined}
                        onClick={() => setName(sp)}>
                  <b className="spk-tag" style={{ background: spkColor(sp), marginRight: 4 }}>{sp}</b>
                  <span className="dim">{cnt}</span>
                  {voiceNames.has(sp) && <span title="已在作品声纹库中" style={{ marginLeft: 3 }}>🎙</span>}
                </button>
              ))}
            </div>
          </div>
        )}

        {charSuggestions.length > 0 && (
          <div className="col" style={{ gap: 4 }}>
            <span className="dim" style={{ fontSize: 11.5 }}>作品声纹库 / 角色表候选：</span>
            <div className="row wrap" style={{ gap: 5 }}>
              {charSuggestions.map((it) => (
                <button key={it.label} type="button" className="btn sm ghost" disabled={busy}
                        onClick={() => setName(it.label)}>
                  {it.label} <span className="dim" style={{ fontSize: 10.5 }}>({it.tag})</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {seriesName ? (
          <label className="row" style={{ gap: 6, cursor: "pointer", padding: "6px 8px", borderRadius: 6, background: "var(--bg2)" }}>
            <input type="checkbox" checked={enrollAfter} disabled={busy || !trimmed || ANON_SPK_RE.test(trimmed)}
                   onChange={(e) => setEnrollAfter(e.target.checked)} />
            <span style={{ fontSize: 12.5 }}>
              改名后同时提取 CAM++ 声纹并录入作品「<b>{seriesName}</b>」声纹库（供后续剧集自动认人）
            </span>
          </label>
        ) : (
          <div className="dim" style={{ fontSize: 12 }}>
            提示：在「处理 › 语言与作品」中设置所属作品后，可将已确认角色一键录入作品声纹库，跨集自动认人。
          </div>
        )}

        <div className="row wrap" style={{ gap: 8, marginTop: 4 }}>
          {oldSpeaker && (
            <button type="button" className="btn sm ghost" disabled={busy}
                    onClick={() => void runRename("single", null)}>清除本条</button>
          )}
          {oldSpeaker && sameCount > 1 && (
            <button type="button" className="btn sm ghost" disabled={busy}
                    onClick={() => void runRename("all", null)}>清除全部 {sameCount} 条</button>
          )}
          {seriesName && oldSpeaker && trimmed && !ANON_SPK_RE.test(trimmed) && (trimmed === oldSpeaker) && (
            <button type="button" className="btn sm" disabled={busy}
                    title="不改字幕标签，直接提取本集该角色所有台词的 CAM++ 声纹存入作品声纹库"
                    onClick={() => void runEnrollOnly()}>
              {busy ? "提取声纹中…" : `🎙 仅录入作品声纹库（${sameCount} 句）`}
            </button>
          )}
          <span className="sp" />
          <button type="button" className="btn" disabled={busy} onClick={onClose}>取消</button>
          <button type="button" className="btn" disabled={busy || !trimmed}
                  onClick={() => void runRename("single", trimmed)}>
            {busy ? "保存中…" : "仅改本条"}
          </button>
          {oldSpeaker && sameCount > 0 && (
            <button type="button" className="btn pri" disabled={busy || !trimmed || trimmed === oldSpeaker}
                    onClick={() => void runRename("all", trimmed)}>
              {busy ? "处理中…" : existingTarget
                ? `合并全部 ${sameCount} 条 → 「${trimmed}」`
                : `全部「${oldSpeaker}」改为「${trimmed || "…"}」（${sameCount} 条）`}
            </button>
          )}
        </div>
      </div>
    </Modal>
  );
}

function SongSheetModal({ pid, seriesName, cue, target, playhead, indexMap, onClose, onJumpCue, onApplied }: {
  pid: string;
  seriesName: string;
  cue: Cue;
  target: string;
  playhead: number;
  indexMap: Map<string, number>;
  onClose: () => void;
  onJumpCue: (cid: string) => void;
  onApplied: (r: EditResult, firstId: string | null, msg: string) => Promise<void>;
}) {
  const s = useStore();
  const [sheet, setSheet] = useState<SongSheet | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [picked, setPicked] = useState<Set<number>>(() => new Set());
  const [translateMissing, setTranslateMissing] = useState(true);
  const [usePlayhead, setUsePlayhead] = useState(false);
  const [busy, setBusy] = useState(false);

  const songKey = cue.song_ref?.id || cue.song_ref?.title || "";

  const loadSheet = useCallback((resetPicked: boolean) => {
    setLoading(true);
    setErr(null);
    return api.songSheet(pid, songKey, cue.id)
      .then((res) => {
        setSheet(res);
        if (resetPicked) {
          const gapSet = new Set(res.lines.filter((l) => l.in_gap).map((l) => l.index));
          setPicked(gapSet);
        }
      })
      .catch((e) => {
        setErr((e as Error).message);
      })
      .finally(() => {
        setLoading(false);
      });
  }, [pid, songKey, cue.id]);

  useEffect(() => {
    void loadSheet(true);
  }, [loadSheet]);

  const toggleLine = (idx: number) => {
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const gapIndices = useMemo(() => (sheet?.lines ?? []).filter((l) => l.in_gap).map((l) => l.index), [sheet]);
  const unmatchedCount = useMemo(() => (sheet?.lines ?? []).filter((l) => l.matched_cues.length === 0).length, [sheet]);
  const missingTrCount = useMemo(
    () => (sheet?.lines ?? []).filter((l) => !(l.tr[target] ?? "").trim()).length,
    [sheet, target],
  );
  const matchedCount = (sheet?.lines.length ?? 0) - unmatchedCount;
  const activeSpan = cue.song_ref?.lines;
  const sortedPicked = useMemo(() => [...picked].sort((a, b) => a - b), [picked]);
  const pickedOrderMap = useMemo(() => new Map(sortedPicked.map((idx, order) => [idx, order])), [sortedPicked]);

  const resolveSpan = (lnIdx: number, orderInBatch: number): [number, number] => {
    const ln = sheet?.lines[lnIdx];
    const isMatched = (ln?.matched_cues.length ?? 0) > 0;
    if (!usePlayhead && !isMatched && ln && ln.est_start != null && ln.est_end != null) {
      return [ln.est_start, ln.est_end];
    }
    const base = Math.max(0, Math.round(playhead * 100) / 100) + orderInBatch * 3.0;
    return [Math.round(base * 1000) / 1000, Math.round((base + 2.8) * 1000) / 1000];
  };

  const runTranslateWholeSong = async () => {
    if (!sheet || !seriesName || busy) return;
    setBusy(true);
    try {
      const r = await s.runOp(
        `整首翻译《${sheet.song.title}》`,
        (op) => api.translateSeriesSong(seriesName, sheet.song.id, target, op),
        { detail: "正在连贯翻译词库未译行…" },
      );
      await loadSheet(false);
      s.toast(r.translated > 0 ? `已补齐《${sheet.song.title}》词库译文（${r.translated} 句）` : "词库所有行均已有译文");
    } catch (e) {
      if (!isCancelledError(e)) s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const runInsert = async () => {
    if (!sheet || sortedPicked.length === 0 || busy) return;
    const items = sortedPicked.map((line_index, idx) => {
      const [start, end] = resolveSpan(line_index, idx);
      return { line_index, start, end };
    });
    setBusy(true);
    try {
      const r = await s.runOp(
        `补录《${sheet.song.title}》歌词`,
        (op) => api.insertSongLines(pid, sheet.song.id, { items, translate_missing: translateMissing, anchor_cid: cue.id }, op),
        { detail: `正在补录 ${items.length} 句歌词…` },
      );
      const parts = [`已补录 ${r.inserted} 句《${sheet.song.title}》歌词`];
      if (r.locked > 0) parts.push(`复用词库译文 ${r.locked} 句`);
      if (r.translated > 0) parts.push(`整首补译入库 ${r.translated} 句`);
      parts.push("Ctrl+Z 可撤销");
      await onApplied(r, r.inserted_ids?.[0] ?? null, parts.join(" · "));
    } catch (e) {
      if (!isCancelledError(e)) s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal onClose={() => { if (!busy) onClose(); }} width={680}>
      <div className="col" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
          <h3 style={{ margin: 0 }}>♪ 《{sheet?.song.title ?? cue.song_ref?.title}》完整歌词与补漏</h3>
          {sheet?.song.artist && <span className="dim" style={{ fontSize: 12.5 }}>{sheet.song.artist}</span>}
          {sheet && sheet.occurrence_count > 1 && (
            <span className="chip mini">本集第 {sheet.occurrence_index + 1} / {sheet.occurrence_count} 段</span>
          )}
          {sheet && (
            <span className="dim" style={{ fontSize: 12 }}>
              本段已对上 {matchedCount} / {sheet.lines.length} 行
            </span>
          )}
          <span className="sp" />
          {sheet && seriesName && missingTrCount > 0 && (
            <button type="button" className="btn sm" disabled={busy}
                    title="一次性将这首歌在词库中的所有未译行整首连贯翻完（保留已锁译行、重复副歌强制同译）"
                    onClick={() => void runTranslateWholeSong()}>
              🌐 补齐词库整首译文（{missingTrCount}）
            </button>
          )}
        </div>

        {loading ? (
          <div className="dim" style={{ padding: "20px 0" }}>正在读取作品歌曲库与当前段落对齐明细…</div>
        ) : err ? (
          <div className="col" style={{ gap: 8 }}>
            <div style={{ color: "var(--err)", fontSize: 13 }}>{err}</div>
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button type="button" className="btn" onClick={onClose}>关闭</button>
            </div>
          </div>
        ) : sheet ? (
          <>
            <div className="row wrap" style={{ gap: 8, fontSize: 12 }}>
              <span className="dim">勾选要补录的歌词行（未用行按 LRC/相邻句预估时间插入；已用行若节目剪辑重复唱到，也可再次勾选插在当前播放头）：</span>
              <span className="sp" />
              {gapIndices.length > 0 && (
                <button type="button" className="btn sm" disabled={busy}
                        onClick={() => setPicked(new Set(gapIndices))}>
                  勾选段内漏句（{gapIndices.length}）
                </button>
              )}
              {picked.size > 0 && (
                <button type="button" className="btn sm ghost" disabled={busy}
                        onClick={() => setPicked(new Set())}>
                  清空勾选
                </button>
              )}
            </div>

            <div className="col" style={{ maxHeight: 380, overflowY: "auto", gap: 4, padding: "4px 2px", borderTop: "1px solid var(--bd)", borderBottom: "1px solid var(--bd)" }}>
              {sheet.lines.map((ln) => {
                const isMatched = ln.matched_cues.length > 0;
                const isChecked = picked.has(ln.index);
                const isCurrent = Array.isArray(activeSpan) && ln.index >= activeSpan[0] && ln.index < activeSpan[1];
                const trText = ln.tr[target] ?? "";
                const batchOrder = pickedOrderMap.get(ln.index) ?? 0;
                const [estS, estE] = resolveSpan(ln.index, batchOrder);
                return (
                  <div key={ln.index}
                       className="row"
                       style={{
                         gap: 8,
                         padding: "6px 8px",
                         borderRadius: 6,
                         alignItems: "flex-start",
                         background: isChecked ? "rgba(80, 160, 255, 0.14)" : isCurrent ? "var(--bg3)" : ln.in_gap ? "rgba(255, 180, 60, 0.08)" : "transparent",
                         border: isCurrent ? "1px solid var(--acc)" : "1px solid transparent",
                         opacity: isMatched && !isCurrent && !isChecked ? 0.85 : 1,
                       }}>
                    <div style={{ width: 22, paddingTop: 2, textAlign: "center" }}>
                      <input type="checkbox" checked={isChecked} disabled={busy}
                             title={isMatched ? "本段已使用过此句；勾选后可在当前播放头位置再次插入一句（应对剪辑重复）" : "勾选补录此句"}
                             onChange={() => toggleLine(ln.index)} />
                    </div>
                    <span className="dim" style={{ minWidth: 26, fontSize: 11.5, paddingTop: 2 }}>{ln.index + 1}.</span>
                    <div className="col" style={{ flex: 1, gap: 2, cursor: busy ? "default" : "pointer" }}
                         onClick={() => { if (!busy) toggleLine(ln.index); }}>
                      <div className="row wrap" style={{ gap: 6 }}>
                        <span className="ja" style={{ fontSize: 13 }}>{ln.orig}</span>
                        {isMatched && <span className="chip mini" style={{ opacity: 0.75 }}>已用</span>}
                        {ln.in_gap && <span className="chip mini warn">段内漏句</span>}
                        {!isMatched && trText && <span className="chip mini ok">词库已有译文</span>}
                      </div>
                      {trText ? (
                        <div className="dim" style={{ fontSize: 12 }}>{trText}</div>
                      ) : (
                        <div className="dim" style={{ fontSize: 11.5, fontStyle: "italic" }}>（词库暂无此句译文）</div>
                      )}
                    </div>
                    <div className="row wrap" style={{ gap: 4, flexShrink: 0, justifyContent: "flex-end", maxWidth: 220 }}>
                      {isMatched && isChecked && (
                        <span className="chip mini acc" title="再次补录时将插在当前播放头时间（插入后可在时间轴微调）">
                          + 播放头 {fmt(estS)}
                        </span>
                      )}
                      {isMatched ? (
                        ln.matched_cues.map((mc) => {
                          const num = indexMap.get(mc.id);
                          return (
                            <button key={mc.id} type="button" className="btn sm ghost" disabled={busy}
                                    title={`点击跳转到字幕 #${num ?? mc.id}（${fmt(mc.start)} → ${fmt(mc.end)}）`}
                                    onClick={(e) => { e.stopPropagation(); onJumpCue(mc.id); }}>
                              #{num ?? mc.id} · {fmt(mc.start)}
                            </button>
                          );
                        })
                      ) : (
                        <span className="dim" style={{ fontSize: 11.5, paddingTop: 3 }} title="补录时的预估起止时间（插入后仍可在时间轴微调）">
                          {!usePlayhead && ln.est_start != null ? `约 ${fmt(estS)}–${fmt(estE)}` : `播放头 ${fmt(estS)}`}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="row wrap" style={{ gap: 14, fontSize: 12.5 }}>
              <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={translateMissing} disabled={busy}
                       onChange={(e) => setTranslateMissing(e.target.checked)} />
                <span>词库有未译行时自动整首统一补译并存回歌曲库</span>
              </label>
              <label className="row" style={{ gap: 6, cursor: "pointer" }}
                     title="勾选后忽略 LRC/相邻句预估时间，所有勾选行统一从当前视频播放头位置开始顺序插入">
                <input type="checkbox" checked={usePlayhead} disabled={busy}
                       onChange={(e) => setUsePlayhead(e.target.checked)} />
                <span>全部插在当前播放头（{fmt(playhead)}）而非预估时间</span>
              </label>
            </div>

            <div className="row" style={{ justifyContent: "flex-end", gap: 8, marginTop: 2 }}>
              <button type="button" className="btn" disabled={busy} onClick={onClose}>关闭</button>
              <button type="button" className="btn pri" disabled={busy || picked.size === 0} onClick={() => void runInsert()}>
                {busy ? "补录中…" : `补录选中歌词（${picked.size} 句）`}
              </button>
            </div>
          </>
        ) : null}
      </div>
    </Modal>
  );
}
