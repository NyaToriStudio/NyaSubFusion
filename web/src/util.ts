import type { CSSProperties } from "react";
import type { AutoEdit, Cue, Style } from "./types";

export function fmt(t: number) {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}

/** 时:分:秒.毫秒，例如 00:22:08.810 */
export function fmtHms(t: number) {
  const ms = Math.max(0, Math.round(t * 1000));
  const p = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)}.${p(ms % 1000, 3)}`;
}

export const TYPE_LBL: Record<string, string> = {
  dialogue: "台词", monologue: "独白", narration: "旁白", info: "说明", name: "人名条", title: "标题", song: "歌词", sfx: "音效",
};
export const FLAG_LBL: Record<string, string> = {
  asr_only: "仅语音", ocr_low_conf: "OCR 低置信", conflict: "来源冲突", reading_guess: "读音待确认",
  cps_high: "语速过快", llm_fallback: "大模型漏译", unified: "已统一译法", song_sub_diff: "歌词与原字幕不同",
  unify_check: "译法待确认", term_fixed: "已按术语改", term_check: "术语待确认", leftover_fixed: "已改残留假名",
  ocr_check: "画面字待确认", ocr_fixed: "画面字已校",
};
export const SRC_LBL: Record<string, string> = { c: "字幕", o: "画面字", a: "语音" };
export const STAGE_LBL: Record<string, string> = {
  probe: "探测媒体", audio: "提取音频", subs: "读取字幕", asr: "语音识别", ocr: "画面字识别", ocr_refine: "画面字复核",
  align: "字幕对时", fuse: "合并来源", organize: "整理", translate: "翻译", annotate: "注音", render: "生成字幕文件",
  mux: "封装 MKV", burn: "压制硬字幕",
};

const SPK_COLORS = ["#1e4f7a", "#6e2c6b", "#1e664b", "#8a4b14", "#5c337a", "#1f5f6b", "#7a2c3b", "#4e5d1f"];
export function spkColor(name: string): string {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  return SPK_COLORS[h % SPK_COLORS.length];
}

/** 报错压成一句：我们写的中文说明 + 接口返回 JSON 里的 message（整串 JSON 放在悬停提示里） */
export function briefError(err: string | null | undefined) {
  if (!err) return "";
  const i = err.indexOf("{");
  const m = i < 0 ? null : err.slice(i).match(/"message"\s*:\s*"([^"]{1,200})/);
  if (!m) return err.length > 160 ? err.slice(0, 160) + "…" : err;
  return err.slice(0, i).replace(/[\s:：]+$/, "") + `：${m[1]}`;
}

export function pct(p: { done: number; total: number } | null | undefined) {
  return p && p.total > 0 ? Math.min(100, Math.round((p.done / p.total) * 100)) : 0;
}

export function langName(code: string, langs: { code: string; name: string }[]) {
  return langs.find((l) => l.code === code)?.name ?? code;
}

/** 字幕样式 → CSS。k = 画面高度 / 1080。描边用多重阴影模拟。 */
export function styleCss(st: Style, k: number): CSSProperties {
  const w = st.outline * k;
  const shadows: string[] = [];
  if (w > 0) {
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2;
      shadows.push(`${(Math.cos(a) * w).toFixed(2)}px ${(Math.sin(a) * w).toFixed(2)}px 0 ${st.outline_color}`);
    }
  }
  if (st.box) {  // 底色框：没有描边，outline 是框的留边
    const a = Math.round(Math.max(0, Math.min(1, st.box_opacity ?? 0.6)) * 255).toString(16).padStart(2, "0");
    return {
      fontFamily: `"${st.font}", "Microsoft YaHei", "Yu Gothic", "NyaSubAribGaiji", sans-serif`, fontSize: st.size * k * (st.em_scale ?? 1), color: st.color,
      fontWeight: st.bold ? 700 : 400, fontStyle: st.italic ? "italic" : "normal", letterSpacing: (st.spacing ?? 0) * k,
      background: `${st.box_color ?? "#000000"}${a}`, padding: `0 ${w}px`, boxDecorationBreak: "clone", WebkitBoxDecorationBreak: "clone",
    };
  }
  if (st.shadow > 0) shadows.push(`${st.shadow * k}px ${st.shadow * k}px ${st.shadow * k * 1.5}px #000a`);
  return {
    letterSpacing: (st.spacing ?? 0) * k,
    fontFamily: `"${st.font}", "Microsoft YaHei", "Yu Gothic", "NyaSubAribGaiji", sans-serif`,
    fontSize: st.size * k * (st.em_scale ?? 1),
    color: st.color,
    fontWeight: st.bold ? 700 : 400,
    fontStyle: st.italic ? "italic" : "normal",
    textShadow: shadows.join(","),
  };
}

export function deepGet(obj: Record<string, unknown> | undefined, path: string): unknown {
  return path.split(".").reduce<unknown>((o, k) => (o && typeof o === "object" ? (o as Record<string, unknown>)[k] : undefined), obj);
}

/** 不可变地设置嵌套键：setIn({}, "asr.model", "x") → {asr: {model: "x"}} */
export function setIn<T extends Record<string, unknown>>(obj: T, path: string, value: unknown): T {
  const [head, ...rest] = path.split(".");
  const cur = (obj?.[head] ?? {}) as Record<string, unknown>;
  return { ...obj, [head]: rest.length ? setIn(cur, rest.join("."), value) : value };
}

/** 机器改动的种类：标题、短标签（列表 / 时间轴）、对应的 flag */
export const AUTO_KIND: Record<string, { title: string; tag: string; flag: string; suggestFlag?: string }> = {
  song: { title: "歌词已由词库替换，与原字幕不同", tag: "♪ 改字", flag: "song_sub_diff" },
  unify: { title: "重复句一致性检查", tag: "⇄ 统一", flag: "unified", suggestFlag: "unify_check" },
  terms: { title: "术语核对", tag: "术语", flag: "term_fixed", suggestFlag: "term_check" },
  leftover: { title: "清残留假名 / 英文", tag: "残留", flag: "leftover_fixed" },
  ocr: { title: "画面字识别待确认", tag: "画面字", flag: "ocr_fixed", suggestFlag: "ocr_check" },
};

function fieldText(c: Cue, field: string): string {
  if (field === "orig") return c.orig.text;
  if (field.startsWith("tr.")) return c.tr[field.slice(3)]?.text ?? "";
  return "";
}

/** 还没处理的机器改动：已改的还没恢复、建议的还没采用，而且没点过“保留 / 不采纳”。
 *  兼容旧版歌词记录（只有 song_sub_diff + song_ref.orig_before）。 */
export function openAutoEdits(c: Cue): AutoEdit[] {
  const list: AutoEdit[] = [...(c.auto_edits ?? [])];
  if (c.flags.includes("song_sub_diff") && !list.some((e) => e.kind === "song")) {
    list.push({ kind: "song", field: "orig", before: c.song_ref?.orig_before ?? "", applied: true, state: "open",
                reason: c.song_ref?.title ? `《${c.song_ref.title}》` : "" });
  }
  return list.filter((e) => {
    if (e.state !== "open") return false;
    const cur = fieldText(c, e.field);
    if (e.applied) return !(e.before && cur === e.before);
    if (e.after) return cur !== e.after;
    return !(e.kind === "ocr" && e.before && cur !== e.before);
  });
}

/** 列表 / 面板上显示的 flag：对应的机器改动已经处理掉的不再显示；手动触发的机器改动也补上对应 flag */
export function shownFlags(c: Cue, open: AutoEdit[] = openAutoEdits(c)): string[] {
  const hide = new Set<string>();
  const add: string[] = [];
  for (const [kind, k] of Object.entries(AUTO_KIND)) {
    const hasApp = open.some((e) => e.kind === kind && e.applied);
    const hasSug = open.some((e) => e.kind === kind && !e.applied);
    if (!hasApp) hide.add(k.flag);
    else if (!c.flags.includes(k.flag)) add.push(k.flag);
    if (k.suggestFlag) {
      if (!hasSug) hide.add(k.suggestFlag);
      else if (!c.flags.includes(k.suggestFlag)) add.push(k.suggestFlag);
    }
  }
  return [...c.flags.filter((f) => !hide.has(f)), ...add];
}

/** 一条机器改动的简短说明（悬停提示用） */
export function autoEditTip(e: AutoEdit): string {
  const k = AUTO_KIND[e.kind];
  if (e.kind === "ocr") {
    const title = e.applied ? "画面字已校（与画面原字不同）" : (k?.title ?? "画面字识别待确认");
    return [title, e.reason, e.applied && e.before ? `画面原字：${e.before}` : "", !e.applied && e.after ? `另一读法：${e.after}` : ""]
      .filter(Boolean).join("\n");
  }
  const suffix = e.applied ? "（已自动修改）" : e.after ? "（建议，未修改）" : "（已复核，保持不变）";
  const head = `${k?.title ?? e.kind}${suffix}`;
  return [head, e.reason, e.applied && e.before ? `原：${e.before}` : "", !e.applied && e.after ? `建议：${e.after}` : ""]
    .filter(Boolean).join("\n");
}
