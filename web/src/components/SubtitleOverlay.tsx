// 把服务端排好的字幕（与导出的 ASS 同一套位置）叠在画面上。
// 传了 onMove 时（审校页），每条字幕都能在画面上直接拖：松手时把字幕块底边中点的位置（相对画面 0~1）交给 onMove 保存。
// 拖的时候靠近画面正中、四边的安全边会吸附（按住 Alt 不吸）；点一下选中后可以用方向键微调。
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type MouseEvent as ReactMouseEvent } from "react";
import type { AvoidZone, Candidate, Preview, PreviewHl, PreviewItem } from "../types";
import { fmt, styleCss } from "../util";

export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, size] as const;
}

const active = <T extends { start: number; end: number }>(xs: T[], t: number) => xs.filter((x) => t >= x.start && t < x.end);

export type OnMoveSub = (cueId: string, pos: [number, number], isMoveOffset?: boolean) => void;

type Guides = { x: number[]; y: number[] };  // 吸附到的参考线（相对画面的像素）
/** 拖动 / 微调要用的：保存、选中、画参考线。没传 onMove（只看不改的地方）就没有。 */
interface Ctl { k: number; onMove: OnMoveSub; picked: string | null; pick: (cue: string | null) => void; setGuides: (g: Guides | null) => void }

export function SubtitleOverlay({ preview, time, width, height, boxes, onMove, onPick, onOcrAvoid, avoidZones, drawingZone, onDrawZone, onCancelDrawZone, onUpdateZone, onDeleteZone, hl }: {
  preview: Preview | null; time: number; width: number; height: number; boxes?: Candidate[]; onMove?: OnMoveSub;
  onPick?: (cueId: string) => void;  // 在画面上点选了一条字幕（审校页跟着选中这一条）
  onOcrAvoid?: (oid: string, avoid: boolean | null) => void;  // 点击识别框标签：切换强制避让 / 不避让 / 自动
  avoidZones?: AvoidZone[];                                   // 手动避让区
  drawingZone?: boolean;                                      // 正在视频上框选避让区
  onDrawZone?: (rect: [number, number, number, number]) => void;
  onCancelDrawZone?: () => void;
  onUpdateZone?: (zid: string, body: Partial<Pick<AvoidZone, "start" | "end" | "rect" | "label">>) => void;
  onDeleteZone?: (zid: string) => void;
  hl?: PreviewHl;
}) {
  const [picked, setPicked] = useState<string | null>(null);
  const [guides, setGuides] = useState<Guides | null>(null);
  const [boxMenu, setBoxMenu] = useState<{ b: Candidate; x: number; y: number } | null>(null);
  const [zonePop, setZonePop] = useState<{ zid: string; x: number; y: number } | null>(null);
  const [zoneDrafts, setZoneDrafts] = useState<Record<string, [number, number, number, number]>>({});
  const [drawDraft, setDrawDraft] = useState<[number, number, number, number] | null>(null);
  const [timeDraft, setTimeDraft] = useState<{ start: string; end: string } | null>(null);
  useEffect(() => {
    if (!boxMenu) return;
    const close = () => setBoxMenu(null);
    window.addEventListener("mousedown", close);
    window.addEventListener("keydown", close);
    return () => { window.removeEventListener("mousedown", close); window.removeEventListener("keydown", close); };
  }, [boxMenu]);
  useEffect(() => {
    if (!zonePop) { setTimeDraft(null); return; }
    const z = (avoidZones ?? []).find((x) => x.id === zonePop.zid);
    if (!z) { setZonePop(null); return; }
    setTimeDraft({ start: z.start.toFixed(1), end: z.end.toFixed(1) });
  }, [zonePop?.zid, avoidZones]);
  useEffect(() => {
    if (!zonePop) return;
    const down = (e: MouseEvent) => { if (!(e.target as HTMLElement)?.closest?.(".azone-pop")) setZonePop(null); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") setZonePop(null); };
    window.addEventListener("mousedown", down);
    window.addEventListener("keydown", key);
    return () => { window.removeEventListener("mousedown", down); window.removeEventListener("keydown", key); };
  }, [zonePop]);
  useEffect(() => {
    if (!drawingZone) { setDrawDraft(null); return; }
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); onCancelDrawZone?.(); }
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [drawingZone, onCancelDrawZone]);
  useEffect(() => {  // 点到字幕以外的地方、按 Esc：取消选中
    if (!picked) return;
    const down = (e: MouseEvent) => { if (!(e.target as HTMLElement)?.closest?.(".subs .drag")) setPicked(null); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") setPicked(null); };
    window.addEventListener("mousedown", down);
    window.addEventListener("keydown", key);
    return () => { window.removeEventListener("mousedown", down); window.removeEventListener("keydown", key); };
  }, [picked]);
  if (!preview || !height) return null;
  const k = height / preview.py;
  // 视频画面按比例居中显示：字幕坐标系（px × py）映射到实际画面区域
  const vw = preview.px * k;
  const ox = (width - vw) / 2;
  const items = active(preview.items, time);
  const zones = avoidZones ? active(avoidZones, time) : [];
  const ctl: Ctl | undefined = onMove && !drawingZone ? {
    k, onMove, picked, setGuides, pick: (cue) => { setPicked(cue); if (cue) onPick?.(cue); },
  } : undefined;
  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const round4 = (v: number) => Math.round(clamp01(v) * 10000) / 10000;
  const startDrawZone = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !onDrawZone) return;
    e.preventDefault();
    e.stopPropagation();
    const box = e.currentTarget.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const sx = clamp01((e.clientX - box.left) / box.width);
    const sy = clamp01((e.clientY - box.top) / box.height);
    let last: [number, number, number, number] = [sx, sy, sx, sy];
    setDrawDraft(last);
    const move = (ev: MouseEvent) => {
      const cx = clamp01((ev.clientX - box.left) / box.width);
      const cy = clamp01((ev.clientY - box.top) / box.height);
      last = [Math.min(sx, cx), Math.min(sy, cy), Math.max(sx, cx), Math.max(sy, cy)];
      setDrawDraft(last);
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      setDrawDraft(null);
      if ((last[2] - last[0]) * box.width >= 12 && (last[3] - last[1]) * box.height >= 12) {
        onDrawZone([round4(last[0]), round4(last[1]), round4(last[2]), round4(last[3])]);
      }
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };
  const dragZone = (z: AvoidZone, mode: "move" | "resize", e: ReactMouseEvent<HTMLElement>) => {
    if (e.button !== 0 || !onUpdateZone) return;
    e.preventDefault();
    e.stopPropagation();
    const sub = e.currentTarget.closest(".subs") as HTMLElement | null;
    if (!sub) return;
    const sb = sub.getBoundingClientRect();
    if (!sb.width || !sb.height) return;
    const x0 = e.clientX, y0 = e.clientY;
    const r0 = zoneDrafts[z.id] ?? z.rect;
    let moved = false;
    let cur: [number, number, number, number] = r0;
    const move = (ev: MouseEvent) => {
      const dx = (ev.clientX - x0) / sb.width;
      const dy = (ev.clientY - y0) / sb.height;
      if (Math.abs(ev.clientX - x0) + Math.abs(ev.clientY - y0) > 3) moved = true;
      if (!moved) return;
      if (mode === "move") {
        const w = r0[2] - r0[0], h = r0[3] - r0[1];
        const nx0 = Math.max(0, Math.min(1 - w, r0[0] + dx));
        const ny0 = Math.max(0, Math.min(1 - h, r0[1] + dy));
        cur = [round4(nx0), round4(ny0), round4(nx0 + w), round4(ny0 + h)];
      } else {
        const nx1 = Math.max(r0[0] + 0.02, Math.min(1, r0[2] + dx));
        const ny1 = Math.max(r0[1] + 0.02, Math.min(1, r0[3] + dy));
        cur = [r0[0], r0[1], round4(nx1), round4(ny1)];
      }
      setZoneDrafts((prev) => ({ ...prev, [z.id]: cur }));
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      setZoneDrafts((prev) => { const n = { ...prev }; delete n[z.id]; return n; });
      if (moved) onUpdateZone(z.id, { rect: cur });
      else if (mode === "move") setZonePop({ zid: z.id, x: e.clientX, y: e.clientY });
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };
  const activePopZone = zonePop ? (avoidZones ?? []).find((z) => z.id === zonePop.zid) ?? null : null;
  const commitZoneTime = (z: AvoidZone, sStr: string, eStr: string) => {
    if (!onUpdateZone) return;
    const ns = Number(sStr), ne = Number(eStr);
    if (!Number.isFinite(ns) || !Number.isFinite(ne) || ne <= ns + 0.05) return;
    if (Math.abs(ns - z.start) < 0.01 && Math.abs(ne - z.end) < 0.01) return;
    onUpdateZone(z.id, { start: Math.max(0, Math.round(ns * 1000) / 1000), end: Math.round(ne * 1000) / 1000 });
  };
  return (
    <div className="subs" style={{ left: ox, width: vw }}>
      {boxes && active(boxes, time).filter((b) => b.rect).map((b) => {
        const [x0, y0, x1, y1] = b.rect!;
        const ov = b.avoid_override;
        const cls = `bx${b.dropped ? " drop" : ""}${ov === true ? " avoid-on" : ov === false ? " avoid-off" : ""}`;
        const tag = ov === true ? " · 强制避让" : ov === false ? " · 不避让" : b.avoiding ? " · 避让中" : "";
        return (
          <div key={b.id} className={cls}
               style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%` }}>
            <i className={onOcrAvoid ? "act" : undefined}
               title={onOcrAvoid ? "点击切换该画面字的字幕避让规则（自动 / 强制避让 / 不避让）" : undefined}
               onMouseDown={onOcrAvoid ? (e) => {
                 e.preventDefault();
                 e.stopPropagation();
                 setBoxMenu({ b, x: e.clientX, y: e.clientY });
               } : undefined}>
              {b.id} {b.dropped ? `丢弃：${DROP[b.dropped] ?? b.dropped}` : b.dup_of ? "与字幕重复" : `${Math.round((b.score ?? 1) * 100)}%`}{tag}
            </i>
          </div>
        );
      })}
      {boxMenu && onOcrAvoid && (() => {
        const b = boxMenu.b, ov = b.avoid_override;
        const pick = (v: boolean | null) => () => { onOcrAvoid(b.id, v); setBoxMenu(null); };
        return (
          <div className="tl-menu bx-menu"
               style={{ left: Math.min(boxMenu.x, window.innerWidth - 210), top: Math.min(boxMenu.y + 6, window.innerHeight - 160) }}
               onMouseDown={(e) => e.stopPropagation()}>
            <div className="dim">画面字 {b.id} · 字幕避让</div>
            <button className={ov === undefined ? "on" : ""} onClick={pick(null)}>
              {ov === undefined ? "✓ " : ""}自动（{b.avoiding && ov === undefined ? "当前避让" : "当前不避让"}）
            </button>
            <button className={ov === true ? "on" : ""} onClick={pick(true)}>
              {ov === true ? "✓ " : ""}强制避让（字幕让开此框）
            </button>
            <button className={ov === false ? "on" : ""} onClick={pick(false)}>
              {ov === false ? "✓ " : ""}不避让（允许字幕压过）
            </button>
          </div>
        );
      })()}
      {zones.map((z) => {
        const [x0, y0, x1, y1] = zoneDrafts[z.id] ?? z.rect;
        const isPop = zonePop?.zid === z.id;
        return (
          <div key={z.id} className={`azone${isPop ? " active" : ""}`}
               style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%` }}>
            <span className="azone-tag"
                  title="点击调整起止时间或删除；按住拖动可移动位置"
                  onMouseDown={(e) => dragZone(z, "move", e)}>
              避让区 {z.id} · {fmt(z.start).slice(0, 5)}–{fmt(z.end).slice(0, 5)}
            </span>
            {onUpdateZone && (
              <span className="azone-handle" title="拖动调整避让区大小" onMouseDown={(e) => dragZone(z, "resize", e)} />
            )}
          </div>
        );
      })}
      {activePopZone && zonePop && timeDraft && (
        <div className="tl-menu azone-pop"
             style={{ left: Math.min(zonePop.x, window.innerWidth - 270), top: Math.min(zonePop.y + 8, window.innerHeight - 175) }}
             onMouseDown={(e) => e.stopPropagation()}>
          <div className="row">
            <b style={{ fontSize: 12 }}>避让区 {activePopZone.id}</b>
            <span className="sp" />
            {onDeleteZone && (
              <button type="button" className="btn sm danger" style={{ padding: "1px 6px" }}
                      onClick={() => { onDeleteZone(activePopZone.id); setZonePop(null); }}>删除</button>
            )}
          </div>
          <div className="row">
            <span className="dim" style={{ fontSize: 11.5, width: 32 }}>开始</span>
            <input className="inp" type="number" step={0.1} min={0} value={timeDraft.start}
                   onChange={(e) => setTimeDraft({ ...timeDraft, start: e.target.value })}
                   onBlur={() => commitZoneTime(activePopZone, timeDraft.start, timeDraft.end)}
                   onKeyDown={(e) => { if (e.key === "Enter") { commitZoneTime(activePopZone, timeDraft.start, timeDraft.end); (e.target as HTMLInputElement).blur(); } }} />
            <button type="button" className="btn sm" title="设为当前播放时间"
                    onClick={() => {
                      const ns = Math.max(0, Math.round(time * 10) / 10);
                      const ne = Math.max(ns + 0.5, activePopZone.end);
                      setTimeDraft({ start: ns.toFixed(1), end: ne.toFixed(1) });
                      onUpdateZone?.(activePopZone.id, { start: ns, end: ne });
                    }}>当前</button>
          </div>
          <div className="row">
            <span className="dim" style={{ fontSize: 11.5, width: 32 }}>结束</span>
            <input className="inp" type="number" step={0.1} min={0.1} value={timeDraft.end}
                   onChange={(e) => setTimeDraft({ ...timeDraft, end: e.target.value })}
                   onBlur={() => commitZoneTime(activePopZone, timeDraft.start, timeDraft.end)}
                   onKeyDown={(e) => { if (e.key === "Enter") { commitZoneTime(activePopZone, timeDraft.start, timeDraft.end); (e.target as HTMLInputElement).blur(); } }} />
            <button type="button" className="btn sm" title="设为当前播放时间"
                    onClick={() => {
                      const ne = Math.max(0.5, Math.round(time * 10) / 10);
                      const ns = Math.min(activePopZone.start, Math.max(0, ne - 0.5));
                      setTimeDraft({ start: ns.toFixed(1), end: ne.toFixed(1) });
                      onUpdateZone?.(activePopZone.id, { start: ns, end: ne });
                    }}>当前</button>
          </div>
          <div className="dim" style={{ fontSize: 11 }}>拖标签移动位置，拖右下角缩放大小</div>
        </div>
      )}
      {drawingZone && (
        <div className="azone-draw" onMouseDown={startDrawZone}>
          <div className="azone-hint">在画面上拖动框选避让区域（Esc 取消）</div>
          {drawDraft && (
            <div className="azone-draft" style={{
              left: `${drawDraft[0] * 100}%`, top: `${drawDraft[1] * 100}%`,
              width: `${(drawDraft[2] - drawDraft[0]) * 100}%`, height: `${(drawDraft[3] - drawDraft[1]) * 100}%`,
            }} />
          )}
        </div>
      )}
      {items.map((it, i) => (
        <Main key={`${it.cue ?? i}-${it.start}`} it={it} preview={preview} k={k} time={time} ctl={ctl} hl={hl} />
      ))}
      {guides?.x.map((x) => <div key={`x${x}`} className="guide v" style={{ left: x }} />)}
      {guides?.y.map((y) => <div key={`y${y}`} className="guide h" style={{ top: y }} />)}
    </div>
  );
}

export const DROP: Record<string, string> = { logo: "台标", junk: "杂讯", scene: "实物上的字", ruby: "振假名", unverified: "没有来源作证", dup_vlm: "重复" };

const SNAP = 8;     // 离参考线这么近（屏幕像素）就吸过去
const MARGIN = 46;  // 四边的安全边（1080 画布上的像素，和自动排版时台词离底边的距离一样）

/** 字幕块里字实际占的范围（相对画面）：台词块本身是整行宽的，要看里面每一行。 */
function bounds(el: HTMLElement, sub: HTMLElement) {
  const s = sub.getBoundingClientRect();
  const rs = el.classList.contains("blk") && el.children.length
    ? [...el.children].map((c) => c.getBoundingClientRect()) : [el.getBoundingClientRect()];
  const l = Math.min(...rs.map((r) => r.left)) - s.left, t = Math.min(...rs.map((r) => r.top)) - s.top;
  const r = Math.max(...rs.map((x) => x.right)) - s.left, b = Math.max(...rs.map((x) => x.bottom)) - s.top;
  return { l, t, r, b, W: s.width, H: s.height };
}

/** 吸附：左右看块的中心 / 左边 / 右边对齐画面正中、左右安全边，上下看底边 / 上边 / 中心对齐底部、顶部安全边、画面正中。
 *  返回要再挪的距离和吸到的参考线。 */
function snap(b: ReturnType<typeof bounds>, m: number) {
  const pick = (pairs: [number, number][]) => {
    const best = pairs.map(([at, to]) => ({ d: to - at, to })).filter((p) => Math.abs(p.d) <= SNAP)
      .sort((a, c) => Math.abs(a.d) - Math.abs(c.d))[0];
    return best ?? { d: 0, to: null };
  };
  const x = pick([[(b.l + b.r) / 2, b.W / 2], [b.l, m], [b.r, b.W - m]]);
  const y = pick([[b.b, b.H - m], [b.t, m], [(b.t + b.b) / 2, b.H / 2]]);
  return { dx: x.d, dy: y.d, guides: { x: x.to == null ? [] : [x.to], y: y.to == null ? [] : [y.to] } };
}

/** 拖动字幕：拖的时候只是挪着看，松手才保存；保存后新位置回来了再去掉临时偏移，免得闪回原处。
 *  点一下（不拖）是选中：选中的可以用方向键微调（Shift 一次 10 像素），停手一会儿再保存。 */
function useDrag(it: PreviewItem, ctl?: Ctl) {
  const [off, setOffState] = useState<[number, number] | null>(null);
  const offRef = useRef(off);  // 连按方向键时不等重新渲染，每一下都在上一下的基础上挪
  const setOff = (o: [number, number] | null) => { offRef.current = o; setOffState(o); };
  const el = useRef<HTMLDivElement>(null);
  const ctlRef = useRef(ctl);
  ctlRef.current = ctl;
  const savedAt = useRef(0);
  // 位置从服务端回来了：刚保存过的，保持在画面上现在的位置（回来的可能是更早一次保存的结果，之后又拖过 / 微调过）；
  // 不是自己刚保存的（恢复自动、撤销），去掉临时偏移
  const base = `${it.x},${it.y},${it.margin_v},${it.an},${it.top},${it.move?.join(",") ?? ""}`;
  const seen = useRef<{ base: string; at: { c: number; b: number } | null }>({ base, at: null });
  useLayoutEffect(() => {
    const node = el.current, sub = node?.closest(".subs") as HTMLElement | null;
    const b = node && sub ? bounds(node, sub) : null;
    const cur = b && { c: (b.l + b.r) / 2, b: b.b };
    const prev = seen.current;
    if (prev.base !== base) {
      const o = offRef.current;
      if (o && prev.at && cur && Date.now() - savedAt.current < 5000) {
        const n: [number, number] = [o[0] + prev.at.c - cur.c, o[1] + prev.at.b - cur.b];
        setOff(Math.abs(n[0]) < 0.5 && Math.abs(n[1]) < 0.5 ? null : n);
        seen.current = { base, at: prev.at };
        return;
      }
      if (o) setOff(null);
    }
    seen.current = { base, at: cur };
  });
  const save = () => {
    const node = el.current, sub = node?.closest(".subs") as HTMLElement | null;
    if (!node || !sub || !ctlRef.current) return;
    const b = bounds(node, sub);
    if (!b.W || !b.H) return;
    if (it.move) {
      const o = offRef.current;
      if (!o || (Math.abs(o[0]) < 0.5 && Math.abs(o[1]) < 0.5)) return;
      const prev = it.move_offset ?? [0, 0];
      const roundRel = (v: number) => Math.max(-1, Math.min(1, Math.round(v * 10000) / 10000));
      savedAt.current = Date.now();
      ctlRef.current.onMove(it.cue!, [roundRel(prev[0] + o[0] / b.W), roundRel(prev[1] + o[1] / b.H)], true);
      return;
    }
    const clamp = (v: number) => Math.min(1, Math.max(0, Math.round(v * 1000) / 1000));
    // 后端还原 pos 时按 cue.align ?? 2（而非自动避让 / 竖排渲染用的 it.an），保存锚点必须与后端一致
    const an = it.align ?? 2;
    const ax = an % 3 === 1 ? b.l : an % 3 === 0 ? b.r : (b.l + b.r) / 2;
    const ay = an >= 7 ? b.t : an >= 4 ? (b.t + b.b) / 2 : b.b;
    savedAt.current = Date.now();
    ctlRef.current.onMove(it.cue!, [clamp(ax / b.W), clamp(ay / b.H)], false);
  };
  const picked = !!ctl && !!it.cue && ctl.picked === it.cue;
  useEffect(() => {
    if (!picked) return;
    let timer: number | undefined;
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest?.("input,textarea,select")) return;
      const dir = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, number[]>)[e.key];
      if (!dir) return;
      e.preventDefault();
      const n = e.shiftKey ? 10 : 1;
      const o = offRef.current ?? [0, 0];
      setOff([o[0] + dir[0] * n, o[1] + dir[1] * n]);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => { timer = undefined; save(); }, 600);
    };
    // 捕获阶段先拿到：审校页的方向键（上下条、快退快进）看到已经处理过了就不再动
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      if (timer !== undefined) { window.clearTimeout(timer); save(); }  // 取消选中时还没保存的微调马上保存
    };
  }, [picked]);
  if (!ctl || !it.cue) return { off, props: {} };
  const onMouseDown = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    // 防止点击画面字幕时焦点仍留在右栏输入框/下拉框上，导致紧接着按方向键微调位置被拦截
    const active = document.activeElement as HTMLElement | null;
    if (active && active !== document.body) active.blur?.();
    const node = e.currentTarget, sub = node.closest(".subs") as HTMLElement;
    const x0 = e.clientX, y0 = e.clientY;
    const start = offRef.current ?? [0, 0];
    const b0 = bounds(node, sub);
    const m = MARGIN * ctl.k;
    let moved = false;
    const move = (ev: MouseEvent) => {
      const dx = ev.clientX - x0, dy = ev.clientY - y0;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      if (!moved) return;
      const s = ev.altKey ? { dx: 0, dy: 0, guides: null }
        : snap({ ...b0, l: b0.l + dx, r: b0.r + dx, t: b0.t + dy, b: b0.b + dy }, m);
      setOff([start[0] + dx + s.dx, start[1] + dy + s.dy]);
      ctl.setGuides(s.guides && (s.guides.x.length || s.guides.y.length) ? s.guides : null);
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      ctl.setGuides(null);
      ctl.pick(it.cue!);
      if (moved) save();
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };
  const tip = "拖动改位置：靠近画面正中、四边会吸附（按住 Alt 不吸附）；点一下选中后可以用方向键微调（Shift 一次 10 像素）";
  return {
    off,
    props: { ref: el, onMouseDown, className: `drag${picked ? " picked" : ""}`, title: it.moved ? `${tip}。已手动放过，右栏可以恢复自动` : tip },
  };
}

const shift = (off: [number, number] | null) => (off ? ` translate(${off[0]}px, ${off[1]}px)` : "");

function Main({ it, preview, k, time, ctl, hl }: { it: PreviewItem; preview: Preview; k: number; time: number; ctl?: Ctl; hl?: PreviewHl }) {
  const { off, props } = useDrag(it, ctl);
  const vHl = !!((hl?.style && it.style === hl.style) || (hl?.layout && it.layout === hl.layout));
  if (it.vchars && it.vbox) {  // 竖排：每个字按导出的 ASS 一样的位置放
    const st = preview.styles[it.style!] ?? Object.values(preview.styles)[0];
    const css: CSSProperties = { ...styleCss(st, k) };
    const [bx, by, bw, bh] = it.vbox;
    return (
      <div {...props} className={`near ${props.className ?? ""}${vHl ? " hl" : ""}`}
           style={{ left: bx * k, top: by * k, width: bw * k, height: bh * k, transform: shift(off).trim() || undefined }}>
        {it.vchars.map(([x, y, ch], i) => (
          <span key={i} style={{ ...css, position: "absolute", left: (x - bx) * k, top: (y - by) * k, transform: "translate(-50%, -50%)" }}>{ch}</span>
        ))}
      </div>
    );
  }
  // 手动放过位置、贴原文旁、九宫格停靠或 ASS \move 同步滚动：按 an（默认 \an2 底边中点）对齐定位；否则居中，离底边 margin_v
  const an = it.an ?? 2;
  const tx = an % 3 === 1 ? "0" : an % 3 === 2 ? "-50%" : "-100%";
  const ty = an <= 3 ? "-100%" : an <= 6 ? "-50%" : "0";
  const alignItems = an % 3 === 1 ? "flex-start" : an % 3 === 0 ? "flex-end" : "center";
  const textAlign = an % 3 === 1 ? "left" : an % 3 === 0 ? "right" : "center";
  let effX = it.x;
  let effY = it.y;
  if (it.move) {
    const [x1, y1, x2, y2] = it.move;
    const u = Math.max(0, Math.min(1, (time - it.start) / Math.max(0.01, it.end - it.start)));
    effX = x1 + (x2 - x1) * u;
    effY = y1 + (y2 - y1) * u;
  }
  const at: CSSProperties = effX != null && effY != null
    ? { left: effX * k, top: effY * k, right: "auto", transform: `translate(${tx}, ${ty})${shift(off)}`, alignItems, textAlign }
    : { bottom: (it.margin_v ?? 46) * k, ...(off ? { transform: shift(off).trim() } : {}) };
  return (
    <div {...props} className={`blk ${props.className ?? ""}`} style={at}>
      {(it.rows ?? []).map((r, i) => {
        const st = preview.styles[r.style] ?? Object.values(preview.styles)[0];
        const css = styleCss(st, k);
        const rt: CSSProperties = { fontSize: `${r.rsize / st.size}em`, ...(r.rcolor ? { color: r.rcolor } : {}) };
        const layMatch = hl?.layout ? it.layout === hl.layout && (hl.layer == null || r.layer === hl.layer) : hl?.layer != null && r.layer === hl.layer;
        const rowHl = layMatch || (!!hl?.style && r.style === hl.style);
        return (
          <div key={i} className={`ly ${it.type === "song" ? "song" : ""}${rowHl ? " hl" : ""}`}
               style={{ ...css, height: r.height * k }}>
            {r.chunks.map(([t, ruby], j) => (ruby ? <ruby key={j}>{t}<rt style={rt}>{ruby}</rt></ruby> : <span key={j}>{t}</span>))}
          </div>
        );
      })}
    </div>
  );
}
