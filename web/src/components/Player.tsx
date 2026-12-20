// 视频播放 + 字幕叠加。浏览器不能直接播放的格式由内核转成 540p 的 HLS 分段：转出第一段就能开始播，边转边看。
import type Hls from "hls.js";
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { api, TOKEN } from "../api";
import { useStore } from "../store";
import type { AvoidZone, Candidate, MediaInfo, Preview, PreviewHl } from "../types";
import { fmt, pct } from "../util";
import { SubtitleOverlay, useSize, type OnMoveSub } from "./SubtitleOverlay";
import { TimeJump } from "./TimeJump";

export interface PlayerHandle { seek: (t: number) => void; toggle: () => void; playing: boolean; currentTime: () => number }

// 每一集播到哪：审校页、输出页共用，切到别的页面再回来、下次打开都从这里接着播
const POS = "nyasub.pos.";
const posMem = new Map<string, number>();
export function lastPos(pid: string): number {
  if (!posMem.has(pid)) {
    try { posMem.set(pid, Number(localStorage.getItem(POS + pid)) || 0); } catch { posMem.set(pid, 0); }
  }
  return posMem.get(pid) ?? 0;
}
function keepPos(pid: string, t: number, save = false) {
  posMem.set(pid, t);
  if (save) try { localStorage.setItem(POS + pid, t.toFixed(1)); } catch { /* 存不了就只记在内存里 */ }
}

export const Player = forwardRef<PlayerHandle, {
  preview: Preview | null; boxes?: Candidate[]; showSubs?: boolean; onTime: (t: number) => void; style?: React.CSSProperties;
  controls?: boolean;   // 在画面下方显示播放 / 进度条（审校页有自己的时间轴，不用）
  rate?: number;        // 播放倍速（声音保持原来的音调）
  onPlaying?: (playing: boolean) => void;   // 开始 / 暂停播放时通知（外面自己画的播放按钮用）
  onMoveSub?: OnMoveSub;                    // 传了就能在画面上拖字幕改位置（审校页）
  onPickSub?: (cueId: string) => void;      // 在画面上点选了一条字幕
  onOcrAvoid?: (oid: string, avoid: boolean | null) => void;  // 切换画面字避让覆写
  avoidZones?: AvoidZone[];                                   // 手动避让区（地图 / 角落图例等）
  drawingZone?: boolean;                                      // 是否处于框选避让区模式
  onDrawZone?: (rect: [number, number, number, number]) => void;
  onCancelDrawZone?: () => void;
  onUpdateZone?: (zid: string, body: Partial<Pick<AvoidZone, "start" | "end" | "rect" | "label">>) => void;
  onDeleteZone?: (zid: string) => void;
  hl?: PreviewHl;                           // 框出某个图层 / 某个样式（输出页：正在改的那一项）
  overlay?: React.ReactNode;                // 审校页右上角附加浮层（仅预览可见，不导出）
}>(function Player({ preview, boxes, showSubs = true, onTime, style, controls = false, rate = 1, onPlaying, onMoveSub, onPickSub, onOcrAvoid, avoidZones, drawingZone, onDrawZone, onCancelDrawZone, onUpdateZone, onDeleteZone, hl, overlay }, ref) {
  const s = useStore();
  const video = useRef<HTMLVideoElement>(null);
  const hls = useRef<Hls | null>(null);
  const [frame, size] = useSize<HTMLDivElement>();
  const [time, setTime] = useState(0);
  const timeRef = useRef(0);
  const lastEmit = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [src, setSrc] = useState<MediaInfo | null>(null);
  const [attached, setAttached] = useState(false);
  const [noHls, setNoHls] = useState(false);
  const duration = s.summary?.meta?.duration ?? 0;
  const restored = useRef(false);

  const seek = (t: number) => {
    const v = video.current;
    // 边转边看：还没转到的地方先跳到已转好的最后
    const limit = src?.kind === "hls" && !src.complete ? Math.max(0, (src.seconds ?? 0) - 1) : Infinity;
    const to = Math.max(0, Math.min(t, limit));
    if (v) v.currentTime = to;
    timeRef.current = to;
    setTime(to);
    lastEmit.current = performance.now();
    onTime(to);
    if (s.pid) keepPos(s.pid, to, true);
  };
  // 视频能播了：跳回上次播到的地方（只跳一次）
  const restore = () => {
    if (restored.current || !s.pid) return;
    restored.current = true;
    const t = lastPos(s.pid);
    if (t > 0.5) seek(t);
  };
  useEffect(() => { restored.current = false; }, [s.pid]);
  // 离开页面时记下播到哪
  useEffect(() => {
    const pid = s.pid;
    return () => { const v = video.current; if (pid && v && restored.current) keepPos(pid, v.currentTime, true); };
  }, [s.pid]);
  useImperativeHandle(ref, () => ({
    seek,
    toggle: () => { const v = video.current; if (v) (v.paused ? v.play() : v.pause()); },
    playing,
    currentTime: () => timeRef.current,
  }), [playing, onTime, src]);

  // 问内核怎么播放；预览还在转时每 2 秒更新一次进度
  useEffect(() => {
    if (!s.pid) return;
    let stop = false, timer = 0;
    setSrc(null);
    setAttached(false);
    const check = async () => {
      try {
        const r = await api.mediaSource(s.pid!);
        if (stop) return;
        setSrc(r);
        if (r.kind === "hls" && r.status === "building") timer = window.setTimeout(check, 2000);
      } catch (e) {
        if (!stop) setSrc({ kind: "none", status: "failed", error: (e as Error).message });
      }
    };
    check();
    return () => { stop = true; clearTimeout(timer); };
  }, [s.pid]);

  // HLS：有了第一段就接上 hls.js（event 类型的播放列表，hls.js 会自己刷新，转完自动变成可以随意拖动）
  const canAttach = src?.kind === "hls" && (src.segments ?? 0) > 0;
  useEffect(() => {
    if (!canAttach || attached || !video.current || !s.pid) return;
    setAttached(true);
    const pid = s.pid, el = video.current;
    import("hls.js").then(({ default: H }) => {  // 只有要转换的视频才用到，按需加载
      if (!H.isSupported()) { setNoHls(true); return; }
      const h = new H({
        xhrSetup: (xhr) => { if (TOKEN) xhr.setRequestHeader("x-nyasub-token", TOKEN); },
        liveDurationInfinity: false, startPosition: 0, lowLatencyMode: false,
      });
      h.loadSource(api.hlsUrl(pid));
      h.attachMedia(el);
      hls.current = h;
    });
  }, [canAttach, attached, s.pid]);
  useEffect(() => () => { hls.current?.destroy(); hls.current = null; }, [s.pid]);

  // 倍速：换了视频源（接上 HLS 等）时浏览器会重置，加载后再设一次
  const applyRate = () => { const v = video.current; if (v) { v.defaultPlaybackRate = rate; v.playbackRate = rate; } };
  useEffect(applyRate, [rate, src]);

  // 播放时优先用 requestVideoFrameCallback 拿到当前真正呈现在屏幕上的视频帧时间（mediaTime），
  // 消除连续播放时 video.currentTime 与画面合成帧的 1~3 帧偏差；不支持的环境回退到 requestAnimationFrame。
  useEffect(() => {
    const v = video.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: DOMHighResTimeStamp, meta: { mediaTime?: number }) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    }) | null;
    if (!playing || !v) return;
    let stop = false;
    // 画面字幕层（SubtitleOverlay）每帧由 requestVideoFrameCallback 零延迟驱动；
    // 发往外层页面（大字幕表 + 时间轴）的 onTime 在连续播放时适度节流（~50ms），避免 60fps 整页重渲拖慢切帧
    const sync = (t: number, now: number) => {
      timeRef.current = t;
      setTime(t);
      if (now - lastEmit.current >= 50) {
        lastEmit.current = now;
        onTime(t);
      }
      if (s.pid) keepPos(s.pid, t);
    };
    if (typeof v.requestVideoFrameCallback === "function") {
      let id = 0;
      const onFrame = (now: DOMHighResTimeStamp, meta: { mediaTime?: number }) => {
        if (stop) return;
        const t = typeof meta?.mediaTime === "number" && Number.isFinite(meta.mediaTime) ? meta.mediaTime : v.currentTime;
        sync(t, now);
        id = v.requestVideoFrameCallback!(onFrame);
      };
      id = v.requestVideoFrameCallback(onFrame);
      return () => { stop = true; v.cancelVideoFrameCallback?.(id); };
    }
    let raf = 0;
    const tick = (now: DOMHighResTimeStamp) => {
      if (stop) return;
      sync(v.currentTime, now);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => { stop = true; cancelAnimationFrame(raf); };
  }, [playing, onTime, s.pid]);

  const direct = src?.kind === "direct" || src?.kind === "mp4";
  const building = src?.kind === "hls" && src.status === "building";
  const failed = src?.status === "failed" || noHls;
  const ready = direct || canAttach;
  const prog = building && src.total ? { done: src.done ?? 0, total: src.total } : null;

  return (
    <>
      <div className="frame" ref={frame} style={style}>
        {s.pid && (direct || src?.kind === "hls") && (
          <video ref={video} src={direct ? api.videoUrl(s.pid) : undefined} preload="auto"
                 style={{ visibility: ready ? "visible" : "hidden" }}
                 onPlay={() => { setPlaying(true); onPlaying?.(true); }}
                 onPause={(e) => {
                   const t = e.currentTarget.currentTime;
                   timeRef.current = t;
                   setTime(t);
                   lastEmit.current = performance.now();
                   onTime(t);
                   setPlaying(false);
                   onPlaying?.(false);
                   if (s.pid) keepPos(s.pid, t, true);
                 }}
                 onLoadedMetadata={() => { applyRate(); restore(); }}
                 onSeeked={(e) => {
                   const t = e.currentTarget.currentTime;
                   timeRef.current = t;
                   setTime(t);
                   lastEmit.current = performance.now();
                   onTime(t);
                   if (s.pid && restored.current) keepPos(s.pid, t, true);
                 }} />
        )}
        {building && !canAttach && (
          <div className="wait">
            <div>正在转换预览视频（这个格式不能直接播放）{prog ? ` ${pct(prog)}%` : "…"}</div>
          </div>
        )}
        {((building && canAttach) || overlay) && (
          <div className="frame-top-r">
            {building && canAttach && (
              <div className="chip" style={{ background: "#000a" }}
                   title="预览视频还在转换：可以先看已经转好的部分">
                转换中 {pct(prog)}% · 可播放到 {fmt(src.seconds ?? 0).slice(0, 5)}
              </div>
            )}
            {overlay}
          </div>
        )}
        {failed && <div className="wait"><div>无法播放这个视频
          {src?.error && <div className="dim" style={{ fontSize: 11.5, marginTop: 6, maxWidth: 480, wordBreak: "break-all" }}>{src.error}</div>}</div></div>}
        {showSubs && (
          <SubtitleOverlay preview={preview} time={time} width={size.w} height={size.h} boxes={boxes}
                           onMove={onMoveSub} onPick={onPickSub} onOcrAvoid={onOcrAvoid}
                           avoidZones={avoidZones} drawingZone={drawingZone} onDrawZone={onDrawZone}
                           onCancelDrawZone={onCancelDrawZone} onUpdateZone={onUpdateZone} onDeleteZone={onDeleteZone}
                           hl={hl} />
        )}
      </div>
      {controls && (
        <div className="pctl" style={{ width: "100%" }}>
          <button className="iconbtn big" title="播放 / 暂停（空格）" disabled={!ready}
                  onClick={() => { const v = video.current; if (v) (v.paused ? v.play() : v.pause()); }}>{playing ? "❚❚" : "▶"}</button>
          <div className="seekbar">
            {building && duration > 0 && <div className="avail" style={{ width: `${Math.min(100, ((src.seconds ?? 0) / duration) * 100)}%` }} />}
            <input type="range" min={0} max={Math.max(1, duration)} step={0.1} value={time} disabled={!ready}
                   onChange={(e) => seek(Number(e.target.value))} />
          </div>
          <TimeJump time={time} duration={duration} onSeek={seek} />
        </div>
      )}
    </>
  );
});
