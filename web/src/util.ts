import type { CSSProperties } from "react";
import type { Cue, Style } from "./types";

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

/** 与后端 textutil.norm 对齐的归一化：NFKC、去标点空白音符、片假名转平假名、小写。 */
function normSongText(text: string): string {
  return (text || "")
    .normalize("NFKC")
    .replace(/[\s　、。，．,.!！?？・･「」『』（）()[\]【】〈〉《》≪≫<>"'“”‘’…‥~〜ー―\-:：;；/／♪♬→←↑↓＞＜]+/g, "")
    .replace(/[\u30a1-\u30f6]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0x60))
    .toLowerCase();
}

/** 若该条存在尚未恢复的「歌词库替换后与自带字幕不同」差异，返回替换前原文（无记录时返回 ""）；否则返回 null。 */
export function songSubDiffOrig(c: Cue): string | null {
  if (!c.flags.includes("song_sub_diff")) return null;
  const before = c.song_ref?.orig_before;
  if (!before) return "";
  return normSongText(c.orig.text) === normSongText(before) ? null : before;
}
