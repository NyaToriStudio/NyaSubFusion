// 内核接口客户端。开发时由 Vite 代理到本地服务，打包后同源访问。
import type { AvoidZone, MediaInfo, OpRequestOpts, Queued, UsageStats } from "./types";
import type { Cfg, CliModel, ConfigState, LocalModelsStatus, ModelListResult, OverwriteDir, PresetDoc, PresetInfo, SeriesDoc, SeriesInfo, SongIdentifyResult, SongItem, SongLookupResult, SongSheet, TemplateInfo, ComponentStatus, EditResult, Glossary, QueueOptions, QueueState, Reading, Settings, Term, LangInfo, LiveEvent, PlanItem, Preview, ProjectData, ProjectEntry, ProjectSummary, VoiceSummary } from "./types";

const params = new URLSearchParams(location.search);
// 桌面壳会注入 token；浏览器里调试时可以写在地址栏 ?token=
export const TOKEN: string = (window as unknown as { __NYASUB_TOKEN__?: string }).__NYASUB_TOKEN__ ?? params.get("token") ?? "";

export class OpCancelledError extends Error {
  constructor(msg = "已取消") { super(msg); this.name = "OpCancelledError"; }
}
export const isCancelledError = (e: unknown) =>
  e instanceof OpCancelledError || (e instanceof Error && (e.name === "AbortError" || e.message === "已取消"));

async function call<T>(path: string, init?: RequestInit, op?: OpRequestOpts): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      ...init,
      signal: op?.signal ?? init?.signal,
      headers: {
        "content-type": "application/json",
        ...(TOKEN ? { "x-nyasub-token": TOKEN } : {}),
        ...(op?.opId ? { "x-nyasub-op": op.opId } : {}),
        ...(init?.headers ?? {}),
      },
    });
  } catch (e) {
    if (e instanceof Error && e.name === "AbortError") throw new OpCancelledError();
    throw e;
  }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* 不是 JSON */ }
    const msg = typeof detail === "string" ? detail : JSON.stringify(detail);
    if (res.status === 499) throw new OpCancelledError(msg || "已取消");
    throw new Error(msg || `请求失败（HTTP ${res.status}）`);
  }
  return res.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });
const q = (path: string) => (TOKEN ? `${path}${path.includes("?") ? "&" : "?"}token=${encodeURIComponent(TOKEN)}` : path);

export const api = {
  health: () => call<{ ok: boolean; version: string }>("/api/health"),
  projects: () => call<ProjectEntry[]>("/api/projects"),
  forget: (pid: string) => call<ProjectEntry[]>(`/api/projects/${pid}`, { method: "DELETE" }),
  reveal: (pid: string) => call<{ ok: boolean }>(`/api/projects/${pid}/reveal`, { method: "POST" }),
  open: (path: string, op?: OpRequestOpts) => call<ProjectSummary>("/api/projects", json("POST", { path }), op),
  project: (pid: string) => call<ProjectSummary>(`/api/projects/${pid}`),
  plan: (pid: string) => call<PlanItem[]>(`/api/projects/${pid}/plan`),
  config: (pid: string) => call<ConfigState>(`/api/projects/${pid}/config`),
  // {project}：这一集的设置；{series}：所属作品的默认设置（两份各自独立）
  putConfig: (pid: string, body: { project?: Cfg; series?: Cfg }) =>
    call<{ config: ConfigState; plan: PlanItem[] }>(`/api/projects/${pid}/config`, json("PUT", body)),
  // 覆盖：to_episode 用作品设置覆盖这一集 / to_series 用这一集的设置覆盖作品。先看会变哪些项
  overwritePreview: (pid: string, direction: OverwriteDir) =>
    call<{ target: "project" | "series"; changes: { path: string; before: unknown; after: unknown }[] }>(
      `/api/projects/${pid}/series/overwrite?direction=${direction}`),
  overwrite: (pid: string, direction: OverwriteDir) =>
    call<{ config: ConfigState; plan: PlanItem[] }>(`/api/projects/${pid}/series/overwrite`, json("POST", { direction })),
  run: (pid: string, body: { until?: string; redo?: string[]; translate?: string }) =>
    call<{ started: boolean; queued: Queued | null }>(`/api/projects/${pid}/run`, json("POST", body)),
  log: (pid: string) => call<LiveEvent[]>(`/api/projects/${pid}/log`),
  stageLog: (pid: string, stage: string) => call<{ lines: string[] }>(`/api/projects/${pid}/stages/${stage}/log`),
  data: (pid: string) => call<ProjectData>(`/api/projects/${pid}/data`),
  preview: (pid: string, profile?: string, signal?: AbortSignal) =>
    call<Preview>(`/api/projects/${pid}/preview${profile ? `?profile=${encodeURIComponent(profile)}` : ""}`, signal ? { signal } : undefined),
  editCue: (pid: string, cid: string, body: Cfg) => call<EditResult>(`/api/projects/${pid}/cues/${cid}`, json("PATCH", body)),
  splitCue: (pid: string, cid: string, at: number) => call<EditResult>(`/api/projects/${pid}/cues/${cid}/split`, json("POST", { at })),
  cuePieces: (pid: string, cid: string, body: { action: "split" | "join"; at: number | "all" } | { action: "cut"; t: number }
    | { action: "type"; seg: number; type: string | null } | { action: "show"; seg: number; show: "on" | "off" | null }
    | { action: "layout"; seg: number; layout: string | null }
    | { action: "swap"; seg: number; with: number }) =>
    call<EditResult>(`/api/projects/${pid}/cues/${cid}/pieces`, json("POST", body)),
  mergeNext: (pid: string, cid: string) => call<EditResult>(`/api/projects/${pid}/cues/${cid}/merge`, { method: "POST" }),
  mergeCues: (pid: string, ids: string[]) => call<EditResult>(`/api/projects/${pid}/cues/merge`, json("POST", { ids })),
  insertCue: (pid: string, body: { start: number; end: number; orig?: string }) => call<EditResult>(`/api/projects/${pid}/cues`, json("POST", body)),
  // 被丢弃 / 没用上的画面字恢复成一条字幕（带位置；配了大模型会顺手翻译，note 是没翻成的原因）
  restoreOcr: (pid: string, oid: string, op?: OpRequestOpts) => call<EditResult & { note?: string | null }>(`/api/projects/${pid}/ocr/${oid}/restore`, json("POST", {}), op),
  setOcrAvoid: (pid: string, oid: string, avoid: boolean | null) =>
    call<EditResult>(`/api/projects/${pid}/ocr/${oid}/avoid`, json("PATCH", { avoid })),
  addAvoidZone: (pid: string, body: { start: number; end: number; rect: [number, number, number, number]; label?: string }) =>
    call<EditResult>(`/api/projects/${pid}/avoid-zones`, json("POST", body)),
  updateAvoidZone: (pid: string, zid: string, body: Partial<Pick<AvoidZone, "start" | "end" | "rect" | "label">>) =>
    call<EditResult>(`/api/projects/${pid}/avoid-zones/${zid}`, json("PATCH", body)),
  deleteAvoidZone: (pid: string, zid: string) =>
    call<EditResult>(`/api/projects/${pid}/avoid-zones/${zid}`, { method: "DELETE" }),
  // 时间轴右键：以一块来源（字幕 / 画面字 / 语音）新建关联的字幕；并入一条字幕
  cueFromSource: (pid: string, sid: string, op?: OpRequestOpts) => call<EditResult & { note?: string | null }>(`/api/projects/${pid}/sources/${sid}/cue`, json("POST", {}), op),
  attachSource: (pid: string, cid: string, sid: string, mode?: "replace", op?: OpRequestOpts) =>
    call<EditResult & { note?: string | null }>(`/api/projects/${pid}/cues/${cid}/attach`, json("POST", { source: sid, mode }), op),
  clearOrphans: (pid: string) => call<{ ok: boolean }>(`/api/projects/${pid}/edits/orphans`, { method: "DELETE" }),
  // 几条一起改审校状态（播放看过的一批自动标成已审），算一步撤销
  setReview: (pid: string, ids: string[], review: "ok" | "todo" | "flag") => call<EditResult>(`/api/projects/${pid}/review`, json("POST", { ids, review })),
  // 批量修改多条字幕的位置对齐 / 排布等属性，算一步撤销
  batchEditCues: (pid: string, ids: string[], fields: Record<string, unknown>) =>
    call<EditResult>(`/api/projects/${pid}/cues/batch`, json("POST", { ids, fields })),
  // 批量平移字幕时间（默认仅平移来自广播/内封字幕且未手动调过时间的条目），算一步撤销
  shiftCues: (pid: string, body: { delta: number; scope: "subs_unmodified" | "selected"; ids?: string[] }) =>
    call<EditResult & { shifted: number; skipped: number }>(`/api/projects/${pid}/cues/shift`, json("POST", body)),
  // 重复句一致性检查：原文相同 / 相近、译法不一样的字幕，大模型逐组判断要不要统一（改动算一步撤销，改过的标待审校）
  unify: (pid: string, op?: OpRequestOpts) => call<EditResult & { groups: number; same: number; changed: number }>(`/api/projects/${pid}/unify`, { method: "POST" }, op),
  undoRedo: (pid: string, action: "undo" | "redo") => call<EditResult>(`/api/projects/${pid}/edits/${action}`, { method: "POST" }),
  addReading: (pid: string, body: { lang: string; src: string; reading: string; scope?: string }) =>
    call<{ saved: string }>(`/api/projects/${pid}/readings`, json("POST", body)),
  retranslate: (pid: string, cid: string, body: { instruction?: string; lang?: string }, op?: OpRequestOpts) =>
    call<{ alts: { orig: string; tr: string }[]; lang: string }>(`/api/projects/${pid}/cues/${cid}/retranslate`, json("POST", body), op),
  relisten: (pid: string, cid: string, body: { instruction?: string; lang?: string } = {}, op?: OpRequestOpts) =>
    call<{ orig: string; tr: string; reason: string; lang: string }>(`/api/projects/${pid}/cues/${cid}/relisten`, json("POST", body), op),
  retranslateBatch: (pid: string, ids: string[], body: { instruction?: string; type?: string; lang?: string } = {}, op?: OpRequestOpts) =>
    call<EditResult & { updated: number }>(`/api/projects/${pid}/cues/retranslate_batch`, json("POST", { ids, ...body }), op),
  cancelOp: (opId: string) => call<{ ok: boolean; cancelled: boolean }>(`/api/ops/${encodeURIComponent(opId)}/cancel`, { method: "POST" }),
  clearUsage: (pid: string) => call<UsageStats>(`/api/projects/${pid}/usage`, { method: "DELETE" }),
  export: (pid: string, profiles?: string[]) => call<{ files: string[]; dir: string }>(`/api/projects/${pid}/export`, json("POST", { profiles })),
  exportBroadcast: (pid: string) =>
    call<{ started: boolean; file: string; queued: Queued | null }>(`/api/projects/${pid}/export_broadcast`, json("POST", {})),
  exportVideo: (pid: string, mode: "mux" | "burn", profiles?: string[]) =>
    call<{ started: boolean; file: string; queued: Queued | null }>(`/api/projects/${pid}/export_video`, json("POST", { mode, profiles })),
  cancel: (pid: string) => call<{ ok: boolean }>(`/api/projects/${pid}/cancel`, { method: "POST" }),
  langs: () => call<LangInfo[]>("/api/langs"),
  asrModels: () => call<{ id: string; label: string; desc: string }[]>("/api/asr_models"),
  queue: () => call<QueueState>("/api/queue"),
  enqueue: (paths: string[], options: QueueOptions) => call<QueueState & { added: number; skipped: number }>("/api/queue", json("POST", { paths, options })),
  queueAction: (id: string, action: "remove" | "up" | "down" | "retry" | "cancel") => call<QueueState>(`/api/queue/${id}/${action}`, { method: "POST" }),
  pauseQueue: (paused: boolean) => call<QueueState>("/api/queue/pause", json("POST", { paused })),
  clearQueue: () => call<QueueState>("/api/queue/clear", { method: "POST" }),
  settings: () => call<Settings>("/api/settings"),
  putSettings: (user_config: Cfg) => call<Settings>("/api/settings", json("PUT", { user_config })),
  putKey: (name: string, key: string) => call<{ ok: boolean }>(`/api/settings/keys/${encodeURIComponent(name)}`, json("PUT", { key })),
  deleteKey: (name: string) => call<{ ok: boolean }>(`/api/settings/keys/${encodeURIComponent(name)}`, { method: "DELETE" }),
  testProvider: (body: { name?: string; kind?: string; base_url?: string; command?: string; model?: string; key?: string }, op?: OpRequestOpts) =>
    call<{ ok: boolean; ms?: number; reply?: string; error?: string }>("/api/settings/test", json("POST", body), op),
  providerModels: (body: { name?: string; kind?: string; base_url?: string; command?: string; key?: string; api_key_env?: string }, op?: OpRequestOpts) =>
    call<ModelListResult>("/api/settings/models", json("POST", body), op),
  cliModels: (body: { kind: "agy" | "codex"; command?: string }, op?: OpRequestOpts) =>
    call<{ ok: boolean; installed: boolean; path: string; version: string; error: string; models: CliModel[] }>("/api/settings/cli/models", json("POST", body), op),
  presets: () => call<PresetInfo[]>("/api/presets"),
  preset: (id: string) => call<PresetDoc>(`/api/presets/${encodeURIComponent(id)}`),
  putPreset: (id: string, raw: Cfg) => call<PresetDoc>(`/api/presets/${encodeURIComponent(id)}`, json("PUT", { raw })),
  createPreset: (body: { name: string; from_pid?: string; from_preset?: string; include?: { process?: boolean; output?: boolean; langs?: boolean } }) =>
    call<{ id: string; list: PresetInfo[] }>("/api/presets", json("POST", body)),
  deletePreset: (id: string) => call<PresetInfo[]>(`/api/presets/${encodeURIComponent(id)}`, { method: "DELETE" }),
  defaultPreset: (id: string) => call<PresetInfo[]>(`/api/presets/${encodeURIComponent(id)}/default`, { method: "POST" }),
  // 这一集的模板（作品默认设置 / 建它时选的预设），以及和模板不一样的项
  template: (pid: string) => call<TemplateInfo>(`/api/projects/${pid}/template`),
  applyTemplate: (pid: string, keys: string[][], to: "episode" | "template") =>
    call<{ config: ConfigState; plan?: PlanItem[] }>(`/api/projects/${pid}/template/apply`, json("POST", { keys, to })),
  restoreLastRun: (pid: string) => call<{ config: ConfigState; plan: PlanItem[] }>(`/api/projects/${pid}/config/last_run`, { method: "POST" }),
  seriesDoc: (name: string) => call<SeriesDoc>(`/api/series/${encodeURIComponent(name)}`),
  putSeries: (name: string, raw: Cfg) => call<SeriesDoc>(`/api/series/${encodeURIComponent(name)}`, json("PUT", { raw })),
  seriesGlossary: (name: string) => call<Glossary>(`/api/series/${encodeURIComponent(name)}/glossary`),
  putSeriesGlossary: (name: string, terms: Term[]) => call<{ terms: Term[] }>(`/api/series/${encodeURIComponent(name)}/glossary`, json("PUT", { terms })),
  seriesReadings: (name: string) => call<Record<string, Reading[]>>(`/api/series/${encodeURIComponent(name)}/readings`),
  putSeriesReadings: (name: string, body: Record<string, Reading[]>) => call<Record<string, Reading[]>>(`/api/series/${encodeURIComponent(name)}/readings`, json("PUT", body)),
  renameSeries: (name: string, to: string) => call<SeriesDoc>(`/api/series/${encodeURIComponent(name)}/rename`, json("POST", { name: to })),
  exportSeriesUrl: (name: string) => q(`/api/series/${encodeURIComponent(name)}/export`),
  exportSeriesTo: (name: string, dir: string) =>
    call<{ path: string; files: string[] }>(`/api/series/${encodeURIComponent(name)}/export`, json("POST", { dir })),
  importSeries: (body: { data: string; name?: string; mode?: "merge" | "replace" }) =>
    call<{ name: string; mode: string; files: string[]; terms: number; readings: number; songs: number; voices?: number }>("/api/series/import", json("POST", body)),
  seriesValues: (name: string, keys: string[][]) =>
    call<{ pid: string; name: string; running: boolean; values: unknown[] }[]>(`/api/series/${encodeURIComponent(name)}/values`, json("POST", { keys })),
  seriesSync: (name: string, keys: string[][], pids: string[]) =>
    call<{ synced: string[]; skipped: string[] }>(`/api/series/${encodeURIComponent(name)}/sync`, json("POST", { keys, pids })),
  setup: (pid: string, body: { preset: string; source: string; targets: string[]; series?: string; context?: string; synopsis?: string }, op?: OpRequestOpts) =>
    call<unknown>(`/api/projects/${pid}/setup`, json("POST", body), op),
  adoptSeries: (pid: string, series?: string) =>
    call<{ pid: string; series: string }>(`/api/projects/${pid}/adopt_series`, json("POST", series ? { series } : {})),
  series: () => call<SeriesInfo[]>("/api/series"),
  glossary: (pid: string) => call<Glossary>(`/api/projects/${pid}/glossary`),
  putGlossary: (pid: string, terms: Term[]) => call<{ terms: Term[]; plan: PlanItem[] }>(`/api/projects/${pid}/glossary`, json("PUT", { terms })),
  readings: (pid: string) => call<Record<string, Reading[]>>(`/api/projects/${pid}/readings`),
  putReadings: (pid: string, body: Record<string, Reading[]>) => call<Record<string, Reading[]>>(`/api/projects/${pid}/readings`, json("PUT", body)),
  seriesSongs: (name: string) => call<{ series: string; songs: SongItem[] }>(`/api/series/${encodeURIComponent(name)}/songs`),
  putSeriesSongs: (name: string, songs: SongItem[]) => call<{ series: string; songs: SongItem[] }>(`/api/series/${encodeURIComponent(name)}/songs`, json("PUT", { songs })),
  upsertSeriesSong: (name: string, song: SongItem, translateMissing = true, op?: OpRequestOpts) =>
    call<{ series: string; song: SongItem; songs: SongItem[]; translated?: number }>(`/api/series/${encodeURIComponent(name)}/songs/upsert`, json("POST", { song, translate_missing: translateMissing }), op),
  translateSeriesSong: (name: string, songId: string, lang?: string, op?: OpRequestOpts) =>
    call<{ series: string; song: SongItem; songs: SongItem[]; translated: number }>(`/api/series/${encodeURIComponent(name)}/songs/${encodeURIComponent(songId)}/translate`, json("POST", lang ? { lang } : {}), op),
  seriesVoices: (name: string) => call<{ series: string; voices: VoiceSummary[] }>(`/api/series/${encodeURIComponent(name)}/voices`),
  renameSeriesVoice: (name: string, voiceName: string, newName: string) =>
    call<{ series: string; voices: VoiceSummary[] }>(`/api/series/${encodeURIComponent(name)}/voices/${encodeURIComponent(voiceName)}`, json("PATCH", { new_name: newName })),
  deleteSeriesVoice: (name: string, voiceName: string) =>
    call<{ series: string; voices: VoiceSummary[] }>(`/api/series/${encodeURIComponent(name)}/voices/${encodeURIComponent(voiceName)}`, { method: "DELETE" }),
  renameSpeaker: (pid: string, body: { scope: "single" | "all"; cid?: string; old_speaker?: string; new_speaker: string | null; enroll_series?: boolean }) =>
    call<EditResult & { changed: number; enrolled?: { series: string; voice: VoiceSummary; voices: VoiceSummary[] } | null; enroll_error?: string | null }>(`/api/projects/${pid}/speakers/rename`, json("POST", body)),
  enrollSpeaker: (pid: string, body: { speaker: string; voice_name?: string; mode?: "merge" | "replace" }) =>
    call<{ series: string; voice: VoiceSummary; voices: VoiceSummary[] }>(`/api/projects/${pid}/speakers/enroll`, json("POST", body)),
  lookupSongs: (body: { title?: string; artist?: string; series?: string; provider?: string; custom_query?: string }, op?: OpRequestOpts) =>
    call<SongLookupResult>("/api/songs/lookup", json("POST", body), op),
  fallbackSong: (body: { mode: "online" | "structure"; title?: string; artist?: string; series?: string; provider?: string; raw_text?: string; use_llm?: boolean; lang?: string }, op?: OpRequestOpts) =>
    call<{ song: SongItem }>("/api/songs/fallback", json("POST", body), op),
  identifySong: (pid: string, ids: string[], op?: OpRequestOpts) =>
    call<SongIdentifyResult>(`/api/projects/${pid}/cues/identify_song`, json("POST", { ids }), op),
  alignSong: (pid: string, body: { ids: string[]; song: SongItem; translate_missing?: boolean; save_to_library?: boolean }, op?: OpRequestOpts) =>
    call<EditResult & { song: SongItem; matched: number; total: number; locked: number; translated: number; saved_to_library: boolean; saved_translations: number }>(`/api/projects/${pid}/cues/align_song`, json("POST", body), op),
  songSheet: (pid: string, songId: string, anchorCid?: string) =>
    call<SongSheet>(`/api/projects/${pid}/songs/${encodeURIComponent(songId)}/sheet${anchorCid ? `?anchor_cid=${encodeURIComponent(anchorCid)}` : ""}`),
  insertSongLines: (pid: string, songId: string, body: { items: { line_index: number; start: number; end: number }[]; translate_missing?: boolean; anchor_cid?: string }, op?: OpRequestOpts) =>
    call<EditResult & { inserted_ids: string[]; inserted: number; locked: number; translated: number }>(`/api/projects/${pid}/songs/${encodeURIComponent(songId)}/insert_lines`, json("POST", body), op),
  researchSeries: (name: string, body: { query?: string; content_kind?: string; pasted_text?: string; provider?: string; online_fallback?: boolean } = {}, op?: OpRequestOpts) => call<{ context: string; terms: Term[]; songs: { title: string; artist?: string; role?: string }[]; sources: string[] }>(`/api/series/${encodeURIComponent(name)}/research`, json("POST", body), op),
  researchProject: (pid: string, body: { query?: string; episode?: string; pasted_text?: string; provider?: string; online_fallback?: boolean } = {}, op?: OpRequestOpts) => call<{ context: string; terms: Term[]; songs: { title: string; artist?: string; role?: string }[]; sources: string[] }>(`/api/projects/${pid}/research`, json("POST", body), op),
  components: () => call<ComponentStatus>("/api/components"),
  installComponent: (name: string, remove = false) => call<unknown>(`/api/components/${name}`, json("POST", { remove })),
  localModels: () => call<LocalModelsStatus>("/api/models/local"),
  downloadLocalModel: (id: string) => call<{ started: boolean }>(`/api/models/local/${encodeURIComponent(id)}/download`, json("POST", {})),
  deleteLocalModel: (id: string) => call<LocalModelsStatus>(`/api/models/local/${encodeURIComponent(id)}`, { method: "DELETE" }),
  peaks: (pid: string) => call<{ per_second: number; peaks: number[]; vocal_peaks?: number[] }>(`/api/projects/${pid}/media/peaks`),
  spectrogram: (pid: string) => call<{ per_second: number; bins: number; frames: number; source: string; data: string }>(`/api/projects/${pid}/media/spectrogram`),
  videoUrl: (pid: string) => q(`/api/projects/${pid}/media/video`),
  mediaSource: (pid: string) => call<MediaInfo>(`/api/projects/${pid}/media/source`),
  hlsUrl: (pid: string) => q(`/api/projects/${pid}/media/hls/index.m3u8`),
  cropUrl: (pid: string, crop: string) => q(`/api/projects/${pid}/${crop}`),
  frameUrl: (pid: string, t: number, h = 360) => q(`/api/projects/${pid}/media/frame?t=${t}&h=${h}`),
  aribGlyphsFontUrl: (pid: string, v = 0) => q(`/api/projects/${pid}/media/arib-glyphs.ttf?v=${v}`),
};

/** 订阅项目事件（步骤进度、日志），断线自动重连。返回取消函数。 */
export function subscribe(pid: string, onEvent: (e: LiveEvent) => void): () => void {
  let ws: WebSocket | null = null;
  let closed = false;
  let timer = 0;
  const open = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(q(`${proto}://${location.host}/ws/projects/${pid}`));
    ws.onmessage = (m) => onEvent(JSON.parse(m.data));
    ws.onclose = () => { if (!closed) timer = window.setTimeout(open, 1500); };
  };
  open();
  return () => { closed = true; clearTimeout(timer); ws?.close(); };
}
