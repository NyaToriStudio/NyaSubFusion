// 与内核接口对应的数据类型（只写界面用到的字段）

export type StageStatus = "pending" | "done" | "stale" | "missing" | "running" | "cached" | "failed" | "waiting" | "cancelled" | "off" | "empty";

export interface PlanItem { stage: string; status: StageStatus; seconds?: number | null; note?: string }

export interface Job { status: "running" | "done" | "failed" | "waiting" | "cancelled"; error?: string | null; started: number }

export interface UsageBucket {
  calls: number; cached: number; unreported?: number;
  input: number; output: number; total: number;
  images?: number; audio?: number;
}
export interface UsageModelBucket extends UsageBucket { kind: string; provider: string; model: string }
export interface UsageStats {
  total: UsageBucket;
  by_purpose: Record<string, UsageBucket>;
  by_model: Record<string, UsageModelBucket>;
  updated: number;
}

export interface ProjectSummary {
  id: string; video: string; name: string; workdir: string;
  meta: { duration: number; video?: { width: number; height: number; aspect: number; codec?: string } | null } | null;
  src: string | null; plan: PlanItem[]; job: Job | null; config_files: string[]; outputs: string[];
  usage?: UsageStats;
  videos?: { mux?: string; burn?: string };
  broadcast?: { source: "ttml" | "arib"; file: string | null } | null;   // 字幕来自广播：能输出“广播字幕原样”（没运行也预先判断）
  broadcast_check?: "checking" | "done";   // checking：还在后台看数据流里有没有 4K 广播字幕
  probe_check?: "checking" | "done";       // checking：还在后台扫描大体积 m2ts 里的延迟广播字幕
  queued?: Queued | null;   // 这一集还在任务队列里排队
  failed?: Failed | null;   // 这一集最近一次任务失败了（程序重启过也有）
  render?: { status: StageStatus; note?: string; files: string[] };   // 输出字幕文件这一步
  proxy: "direct" | "ready" | "building" | "failed" | "none";
  configured?: boolean;
  probe?: {
    error?: string; duration?: number; has_audio?: boolean; arib_ttml?: boolean; external_subs?: string | null;
    video?: { width: number; height: number; codec?: string } | null;
    subtitles?: { sub_index: number; codec: string; lang: string; title: string }[];
  };
}

export interface ProjectEntry {
  id: string; video: string; name: string; exists: boolean; opened: number;
  folder?: string; duration?: number | null; source?: string | null; targets?: string[] | null; series?: string;
  reached?: string | null; outputs?: string[]; running?: boolean; configured?: boolean; failed?: Failed | null;
}

export interface Candidate {
  id: string; start: number; end: number; text: string;
  rect?: [number, number, number, number]; score?: number; zone?: string; crop?: string;
  dropped?: string; dup_of?: string[];
  ruby_of?: string;   // 振假名：标在这条画面字上的注音
  avoiding?: boolean;       // 当前是否作为避让障碍物生效
  avoid_override?: boolean; // 人工覆写：true = 强制避让，false = 强制不避让，undefined = 自动
  speaker?: string;         // 说话人编号或推断出的角色名
}

export interface FusedItem extends Candidate { src: "subs" | "ocr" | "telop" | "info" | "asr"; asr_hint?: string; ocr_score?: number }

export interface StyleOverride {
  size_scale?: number | null;  // 字号缩放倍率（0.5 ~ 2.0）
  max_rows?: number | null;    // 竖排单列最大字数（调高可拉长单列避免分列）
  no_wrap?: boolean | null;    // 横排禁止自动折行（仅保留手动换行）
  keep_punct?: boolean | null; // 单条保留标点（不自动去句末标点或句中逗号转空格）
  color?: string | null;       // #RRGGBB
  outline?: number | null;     // 描边粗细
  shadow?: number | null;      // 阴影深度
  box?: boolean | null;        // 底色框开/关
  box_color?: string | null;
  box_opacity?: number | null;
  font?: string | null;        // 覆盖字体名
}

export interface SongRef {
  id: string; title: string; lines: [number, number];
  split?: string;
  line_orig?: string;
  line_tr?: Record<string, string>;
  orig_before?: string;  // 旧版记录：被歌词库替换前的原文（新版统一记在 auto_edits）
}

/** 机器改动记录：歌词库替换、重复句一致性检查、术语核对、清残留假名、画面字识别待确认…… */
export interface AutoEdit {
  kind: "song" | "unify" | "terms" | "leftover" | "ocr" | string;
  field: string;           // "orig" 或 "tr.<语言>"
  before: string;          // 改之前的文字
  after?: string;          // 改成 / 建议改成的文字
  applied: boolean;        // true = 已经改了；false = 只是建议
  reason?: string;
  refs?: string[];         // 参照条目 id
  state: "open" | "kept" | "ignored" | string;
}

export interface Cue {
  id: string; start: number; end: number; type: string; sources: string[]; onscreen: boolean;
  rect?: [number, number, number, number];
  orig: { lang: string; text: string };
  tr: Record<string, { text: string }>;
  flags: string[]; review: "ok" | "todo" | "flag";   // flag：人工标记，回头再看
  song_ref?: SongRef | null;
  song_locked?: boolean;
  auto_edits?: AutoEdit[];
  parts?: [number, number][];  // 用“｜”分段时每段的时间（输出时每段单独一屏）
  parts_onscreen?: boolean[];
  pos?: [number, number] | null;   // 手动拖过的位置：字幕块底边中点（相对画面 0~1）
  move_offset?: [number, number] | null;  // 移动字幕手动微调的 2D 相对位移 [dx, dy]（同时作用于轨迹起止点）
  show_orig?: "on" | "off" | null;  // 手动指定原文显示 / 不显示（null = 自动）
  near?: [number, number, number, number] | "bottom" | null;  // 台词 / 旁白跟着画面上哪块字显示；null=自动（有硬字幕时跟随），"bottom"=强制底部
  vertical?: boolean | null;                       // 手动指定竖排 / 横排（null = 自动）
  align?: number | null;                           // 画面停靠位置（九宫格 1-9；null = 自动）
  text_align?: "start" | "center" | "end" | null;  // 独立的文字对齐（横排：左/中/右，竖排：顶/中/底；null = 默认）
  layout?: string | null;                          // 手动指定的版式（null = 按类型映射）
  style_override?: StyleOverride | null;           // 单条轻量样式与高度微调（不污染全局样式表）
  parts_type?: (string | null)[] | null;        // 每段单独的类型（null = 跟随整条）
  parts_show?: ("on" | "off" | null)[] | null;  // 每段单独指定原文显示 / 不显示
  parts_layout?: (string | null)[] | null;      // 每段单独指定的版式（null = 跟随整条）
  speaker?: string;                             // 说话人编号或角色名
}

export type Seg = [string] | [string, string] | [string, string, string];
export interface Word { t: string; segs: Seg[]; pos: string; p: boolean; num: boolean; src: string; guess: boolean }
export interface Tokens { orig: Word[] | null; tr: Record<string, Word[]> }

export interface AvoidZone {
  id: string;
  start: number;
  end: number;
  rect: [number, number, number, number];
  label?: string;
}

export interface EditResult {
  cue: Cue | null; history: { undo: number; redo: number };
  zone?: AvoidZone | null;
  changed?: { id: string | null; at: number | null; what: string };   // 撤销 / 重做：改动的是哪一条、改了什么
  patch?: CuePatch;
}

/** 改完以后只更新变了的部分（整集数据几 MB，每改一处都整个重读会卡）。sources_changed：来源变了，要整个重读 */
export interface CuePatch {
  order: string[]; cues: Cue[]; tokens: Record<string, Tokens | null>;
  hardsub: ProjectData["hardsub"]; history: ProjectData["history"]; orphans: ProjectData["orphans"];
  sources_changed: boolean;
  ocr?: Candidate[];
  edits?: ProjectData["edits"];
}

export interface ProjectData {
  meta: ProjectSummary["meta"]; src: string; targets: string[]; aspect: number;
  hardsub: { start: number; end: number; rect: number[] }[];
  subs: Candidate[]; ocr: Candidate[]; asr: Candidate[];
  fused: { items: FusedItem[]; stats: Record<string, number> | null };
  cues: Cue[]; tokens: Record<string, Tokens>;
  glossary: { summary: string; terms: { src: string; reading?: string; tr: string; type?: string }[] } | null;
  edits?: { cues?: Record<string, Record<string, unknown>>; avoid_zones?: AvoidZone[] };
  history: { undo: number; redo: number };
  // 重新翻译后对不上新字幕、没有套用的手动修改：where = 原来改的是哪句，what = 改了什么
  orphans?: { where: string; what: string; fields: Record<string, unknown>; at: number | null }[];
}

export interface Style {
  font: string; size: number; color: string; outline_color: string; outline: number; shadow: number; bold: boolean; italic: boolean;
  spacing?: number;                                       // 字间距（1080p 像素）
  box?: boolean; box_color?: string; box_opacity?: number; // 底色框：outline 是框的留边
  base?: string;                                          // 从哪个出厂样式来的
  em_scale?: number;  // 预览用：ASS 字号是字体整体高度，浏览器字号是 em，乘上它两边才一样大
}

export interface PreviewRow { style: string; role: string; layer?: number; chunks: [string, string | null][]; rsize: number; rcolor: string; height: number }
export interface PreviewItem {
  kind: "main" | "info"; placement?: "bottom" | "near" | "dock"; layout?: string;
  start: number; end: number; sources: string[];
  margin_v?: number; rows?: PreviewRow[]; type?: string;
  style?: string; lines?: string[]; top?: boolean; an?: number; x?: number | null; y?: number | null;
  move?: [number, number, number, number];   // ASS \move(x1, y1, x2, y2) 同步滚动轨迹
  move_offset?: [number, number] | null;     // 当前已叠加在 move 上的 2D 相对偏移 [dx, dy]
  cue?: string; moved?: boolean; align?: number | null;   // 属于哪条字幕；是不是手动拖过位置；手动指定的对齐锚点
  vbox?: [number, number, number, number];   // 竖排：整块的左、上、宽、高
  vchars?: [number, number, string][];       // 竖排：每个字的中心和字
}
/** 预览里要框出来的：某个版式的某个图层，或者用某个样式的所有行 */
export interface PreviewHl { layout?: string; layer?: number; style?: string }
export interface Preview { profile: string | null; profiles: string[]; px: number; py: number; styles: Record<string, Style>; items: PreviewItem[] }

export interface LangInfo { code: string; name: string; annotations: string[]; translit: string | null; line_chars: number; word_based: boolean }

// 配置（只列界面编辑的部分；其余字段原样保留）
export interface Annotate {
  kind: "none" | "furigana" | "pinyin" | "zhuyin"; scope: "all" | "difficult" | "proper" | "first";
  easy_kanji: "grade1" | "grade2"; known_words: string[]; numbers: boolean;
  script: "hiragana" | "katakana" | "romaji"; tone: "mark" | "number" | "none"; size: number; color: string; srt: "paren" | "none";
}
export interface Layer {
  role: "original" | "translation" | "transliteration"; lang: string; of: string; show: "on" | "off" | "auto";
  style: string; max_chars: number; annotate: Annotate; tone: "mark" | "number" | "none";
}
export interface Layout {
  layers: Layer[];
  placement: "bottom" | "near" | "dock";
  align: number;
  text_align: "auto" | "start" | "center" | "end";
  vertical: "auto" | "horizontal" | "vertical";
  base?: string;
}
export interface Profile {
  name: string; enabled: boolean; format: "ass" | "srt"; filename: string;
  default_layout: string; type_layouts: Record<string, string>; follow_cue_layout: boolean;
  avoid_hardsub: boolean; max_lines: number; min_duration: number;
  simultaneous?: "stack" | "merge";   // 几乎同时开始的几条字幕：分开显示（上下错开）/ 合成一屏
  scroll_move?: boolean;              // ASS 滚动字幕：false 普通固定位置 / true 使用 \move 跟随原片方向与速度同步滚动
}
export type Cfg = Record<string, any>;

export interface LiveEvent {
  type: string; name?: string; status?: string; msg?: string; seconds?: number; error?: string; t?: number; job?: Job | null;
  stage?: string; done?: number; total?: number; label?: string;   // type = "progress"：某一步的进度；type = "log"：stage 是写日志的步骤
  id?: string; detail?: string; pid?: string;   // type = "op"：交互式耗时请求的实时阶段
  stages?: string[];   // type = "round"：这一轮运行会经过的步骤
  queued?: Queued | null;   // type = "queued"：这一集在任务队列里排在第几（null = 不排了：开始跑了或者取消了）
}
export interface OpRequestOpts { opId?: string; signal?: AbortSignal }
export interface OpItem {
  id: string; label: string; detail: string; startedAt: number;
  done?: number; total?: number; cancelable: boolean; cancelling?: boolean;
}
/** 还在任务队列里排队的那一项：ahead 前面还有几项（正在跑的也算） */
export interface Queued { item: string; kind: QueueKind; ahead: number }
/** 最近一次任务失败：在哪一步、为什么 */
export interface Failed { item: string; kind: QueueKind; stage: string | null; error: string | null; finished: number | null }
export type QueueKind = "run" | "mux" | "burn" | "broadcast";
export interface Progress { stage: string; done: number; total: number; label?: string }
export interface LogLine { msg: string; stage?: string }

export interface ComponentStatus {
  gpu: {
    platform?: string;
    cuda_devices: number;
    name: string | null;
    ort_cuda: boolean;
    ort_reason?: string;
    asr_cuda?: boolean;
    ort_coreml?: boolean;
    asr_mlx?: boolean;
    videotoolbox?: boolean;
  };
  components: {
    name: string; label: string; detail: string; installed: boolean;
    needs_update?: boolean; installed_ort?: string | null; current_ort?: string | null;
    files: number; size_mb: number | null;
  }[];
  job: Job | null;
}

// 桌面壳（Tauri）注入的全局对象；在浏览器里运行时不存在
export interface TauriGlobal {
  core?: { invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T> };
  dialog: { open: (o: { multiple?: boolean; directory?: boolean; filters?: { name: string; extensions: string[] }[] }) => Promise<string | string[] | null> };
  event: { listen: <T = { paths?: string[] }>(name: string, cb: (e: { payload: T }) => void) => Promise<() => void> };
}

export type UpdateChannel = "stable" | "beta";

export interface UpdatePrefsView {
  channel: UpdateChannel;
  autoCheck: boolean;
  current: string;
  canInstall: boolean;
  blocker: string;
}

export interface UpdateCheckResult {
  current: string;
  latest: string | null;
  notes: string;
  publishedAt: string;
  url: string;
  canInstall: boolean;
  reason: string;
  channel: UpdateChannel;
  assetName: string;
  assetSize: number;
  isPrerelease: boolean;
}

export interface UpdateProgressEvent {
  phase: "checking" | "downloading" | "verifying" | "installing" | string;
  downloaded: number;
  total: number | null;
  percent: number;
  message: string;
}

export interface Term {
  src: string; reading?: string; tr?: string; type?: string; note?: string; from?: string; edited?: boolean;
  aliases?: string[]; relations?: string; scope?: "series" | "episode";
}
export interface Glossary { series: string; context: string; summary: string; path: string; episode: string; terms: Term[] }
export interface Reading { lang: string; src: string; reading: string; proper?: boolean }

export interface VoiceSummary {
  name: string;
  samples: number;
  duration: number;
  source: string;
  updated: number;
  dim: number;
}

export interface LocalModelItem {
  id: string;
  name: string;
  category: string;
  desc: string;
  backend: string;
  expected_mb: number;
  installed: boolean;
  bundled: boolean;
  size_mb: number | null;
  path: string;
  removable: boolean;
}

export interface LocalModelsStatus {
  models: LocalModelItem[];
  job: Job | null;
}

export interface SongLine { orig: string; t?: number; tr?: Record<string, string> }
export interface SongItem {
  id?: string; title: string; artist?: string; role?: string; source?: string;
  lines: SongLine[];
}
export interface SongCandidate {
  title: string; artist: string; album: string; duration: number;
  has_lrc: boolean; line_count: number; preview: string[];
  lines: SongLine[]; source: string;
}
export interface SongLookupResult {
  stage: "lrclib_exact" | "lrclib_canonical" | "lrclib_fulltext" | "empty";
  canonical: { title: string; artist: string; source: string };
  searched_queries: string[];
  candidates: SongCandidate[];
}
export interface SongIdentifyResult {
  matched_library_song: SongItem | null;
  matched_count: number;
  total: number;
  score: number;
  identified: { title: string; artist: string; role: string } | null;
  lookup: SongLookupResult | null;
}

export interface SongSheetLine {
  index: number;
  orig: string;
  tr: Record<string, string>;
  lrc_t?: number | null;
  matched_cues: { id: string; start: number; end: number; split?: string | null }[];
  in_gap: boolean;
  est_start: number | null;
  est_end: number | null;
}

export interface SongSheet {
  song: { id: string; title: string; artist?: string; role?: string };
  occurrence_index: number;
  occurrence_count: number;
  matched_range: [number, number] | null;
  lines: SongSheetLine[];
}

export type ProviderKind = "openai" | "agy" | "codex";
export interface Provider {
  name: string; kind?: ProviderKind; base_url: string; command?: string;
  model: string; vision_model?: string; listen_model?: string; api_key_env?: string;
}
export interface CliStatus { installed: boolean; path: string; version: string; error: string }
export interface ModelOption {
  id: string; name: string; efforts?: string[]; default?: boolean;
  modalities?: string[]; context_length?: number; owned_by?: string;
}
export type CliModel = ModelOption;
export interface ModelListResult {
  ok: boolean; error: string; models: ModelOption[];
  installed?: boolean; path?: string; version?: string;
}
export interface EndpointSummary { name: string; kind?: ProviderKind; base_url: string; command?: string; model: string }
export interface Settings {
  user_config: Cfg; effective: Cfg; path: string; keyring: string;
  keys: Record<string, boolean>; env_keys: Record<string, boolean>;
  translate: EndpointSummary;
  organize?: EndpointSummary;
  vision?: EndpointSummary;
  cli?: Record<"agy" | "codex", CliStatus>;
}

export interface QueueOptions { preset?: string; source?: string; targets?: string[]; series?: string; context?: string; synopsis?: string; until?: string; video?: "" | "off" | "mux" | "burn" }
export interface QueueItem {
  id: string; pid: string; video: string; name: string; options: QueueOptions;
  kind?: QueueKind; manual?: boolean;   // 一集里点的（运行 / 封装 / 压制 / 导出广播字幕原样）；没有 kind 的是批量加入的运行
  status: "pending" | "running" | "done" | "failed" | "waiting" | "cancelled";
  stage: string | null; error: string | null; note: string | null; added: number; started: number | null; finished: number | null;
}
export interface QueueState { paused: boolean; items: QueueItem[]; running: string | null }

/** 界面怎么播放这个视频：direct 原视频 / mp4 旧版预览文件 / hls 边转边看 */
export interface MediaInfo {
  kind: "direct" | "mp4" | "hls" | "none";
  status?: "building" | "ready" | "failed"; error?: string;
  segments?: number; seconds?: number; complete?: boolean; done?: number; total?: number;
}

/** 项目的配置：这一集的、这一集合并后实际用的、所属作品的默认设置（两份各自独立；没有所属作品时 series 为 null） */
export interface ConfigState {
  project: Cfg; effective: Cfg; files?: string[];
  factory?: { styles: Record<string, Style>; layouts?: Record<string, Layout> };   // 出厂样式与版式（只读）
  series?: { name: string; raw: Cfg; effective: Cfg } | null;
}

export interface SeriesInfo { name: string; terms: number; episodes: number; settings?: boolean }

export type OverwriteDir = "to_episode" | "to_series";

/** 两份设置不一样的一项：keys 是逐级的键；before = 这一集，after = 模板 */
export interface Change { path: string; keys: string[]; before: unknown; after: unknown }
export interface TemplateInfo {
  kind: "series" | "preset" | null; id?: string; name?: string; editable?: boolean; last_run: boolean;
  effective?: Cfg; changes?: Change[];
}
export interface PresetInfo { id: string; name: string; desc: string; builtin: boolean; default: boolean }
export interface PresetDoc { id: string; name: string; builtin: boolean; raw: Cfg; effective: Cfg; factory: { styles: Record<string, Style>; layouts?: Record<string, Layout> } }
export interface SeriesDoc {
  name: string; has_settings: boolean; raw: Cfg; effective: Cfg; factory: { styles: Record<string, Style>; layouts?: Record<string, Layout> };
  episodes: { pid: string; name: string; video: string; exists: boolean; running: boolean; diff: number | null; failed?: Failed | null }[];
}   // 用作品设置覆盖这一集 / 用这一集的设置覆盖作品
