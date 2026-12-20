// 桌面版应用更新：封装 Tauri 更新命令与共享状态，供顶栏提示与设置页共同订阅。
import { useSyncExternalStore } from "react";
import type { TauriGlobal, UpdateChannel, UpdateCheckResult, UpdatePrefsView, UpdateProgressEvent } from "./types";

function getTauri(): TauriGlobal | undefined {
  return (window as unknown as { __TAURI__?: TauriGlobal }).__TAURI__;
}

export function isUpdaterSupported(): boolean {
  return typeof getTauri()?.core?.invoke === "function";
}

async function invoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const fn = getTauri()?.core?.invoke;
  if (!fn) throw new Error("当前不在桌面客户端内，无法使用应用内自动更新");
  return fn<T>(cmd, args);
}

export interface AppUpdateState {
  supported: boolean;
  prefs: UpdatePrefsView | null;
  checking: boolean;
  installing: boolean;
  result: UpdateCheckResult | null;
  progress: UpdateProgressEvent | null;
  error: string | null;
  checkedAt: number | null;
}

let state: AppUpdateState = {
  supported: isUpdaterSupported(),
  prefs: null,
  checking: false,
  installing: false,
  result: null,
  progress: null,
  error: null,
  checkedAt: null,
};

const listeners = new Set<() => void>();
function emit(patch: Partial<AppUpdateState>) {
  state = { ...state, ...patch };
  for (const fn of listeners) fn();
}

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

function getSnapshot(): AppUpdateState {
  return state;
}

export function useAppUpdate(): AppUpdateState {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

let initialized = false;
let unlistenProgress: (() => void) | null = null;

async function ensureProgressListener() {
  if (unlistenProgress) return;
  const listen = getTauri()?.event?.listen;
  if (!listen) return;
  try {
    unlistenProgress = await listen<UpdateProgressEvent>("nyasub-update-progress", (e) => {
      emit({ progress: e.payload });
    });
  } catch {
    // 旧版壳或权限未开启时忽略事件监听
  }
}

export async function loadUpdatePrefs(): Promise<UpdatePrefsView | null> {
  if (!isUpdaterSupported()) return null;
  try {
    const prefs = await invoke<UpdatePrefsView>("update_get_prefs");
    emit({ supported: true, prefs });
    return prefs;
  } catch {
    return null;
  }
}

export async function checkForUpdates(opts?: { silent?: boolean; channel?: UpdateChannel }): Promise<UpdateCheckResult | null> {
  if (!isUpdaterSupported()) return null;
  if (state.checking || state.installing) return state.result;
  emit({ checking: true, ...(opts?.silent ? {} : { error: null }) });
  try {
    const res = await invoke<UpdateCheckResult>("update_check", opts?.channel ? { channel: opts.channel } : {});
    emit({ checking: false, result: res, error: null, checkedAt: Date.now() });
    return res;
  } catch (e) {
    const msg = typeof e === "string" ? e : (e as Error)?.message || String(e);
    emit({ checking: false, ...(opts?.silent ? {} : { error: msg }) });
    return null;
  }
}

export function initAutoUpdateCheck() {
  if (initialized || !isUpdaterSupported()) return;
  initialized = true;
  void ensureProgressListener();
  void loadUpdatePrefs().then((prefs) => {
    if (!prefs?.autoCheck) return;
    window.setTimeout(() => {
      void checkForUpdates({ silent: true });
    }, 3500);
  });
}

export async function updatePrefs(patch: { channel?: UpdateChannel; autoCheck?: boolean }): Promise<void> {
  if (!isUpdaterSupported()) return;
  try {
    const prefs = await invoke<UpdatePrefsView>("update_set_prefs", {
      ...(patch.channel !== undefined ? { channel: patch.channel } : {}),
      ...(patch.autoCheck !== undefined ? { autoCheck: patch.autoCheck } : {}),
    });
    emit({ prefs, error: null });
    if (patch.channel !== undefined) {
      void checkForUpdates({ channel: prefs.channel });
    }
  } catch (e) {
    emit({ error: typeof e === "string" ? e : (e as Error)?.message || String(e) });
  }
}

export async function startAutoUpdate(): Promise<void> {
  if (!isUpdaterSupported() || state.installing) return;
  const target = state.result?.latest;
  if (!target) return;
  const channel = state.result?.channel ?? state.prefs?.channel;

  let force = false;
  try {
    const running = await invoke<number>("update_running_jobs");
    if (running > 0) {
      const ok = window.confirm(
        `当前有 ${running} 个正在进行的任务（例如压制、识别或翻译），自动更新将在下载完成后重启软件并中断这些任务。\n\n确定要继续更新吗？`,
      );
      if (!ok) return;
      force = true;
    }
  } catch {
    // 查询失败时不阻断，交由安装前二次校验
  }

  await ensureProgressListener();
  emit({
    installing: true,
    error: null,
    progress: { phase: "checking", downloaded: 0, total: null, percent: 0, message: "正在准备下载安装包…" },
  });

  const runInstall = async (forceNow: boolean) => {
    await invoke<void>("update_install", {
      version: target,
      ...(channel ? { channel } : {}),
      force: forceNow,
    });
  };

  try {
    await runInstall(force);
    // 主程序即将退出并交由独立更新器与悬浮进度窗接管
  } catch (e) {
    const msg = typeof e === "string" ? e : (e as Error)?.message || String(e);
    if (msg.startsWith("BUSY:")) {
      const n = msg.slice(5) || "1";
      const ok = window.confirm(
        `安装包已下载并校验完成，但当前有 ${n} 个正在进行的任务。立即安装并重启会中断这些任务。\n\n确定现在安装更新吗？`,
      );
      if (ok) {
        try {
          await runInstall(true);
          return;
        } catch (e2) {
          const msg2 = typeof e2 === "string" ? e2 : (e2 as Error)?.message || String(e2);
          emit({ installing: false, progress: null, error: msg2 });
          return;
        }
      }
      emit({ installing: false, progress: null, error: null });
      return;
    }
    emit({ installing: false, progress: null, error: msg === "已取消下载" ? null : msg });
  }
}

export async function cancelAutoUpdate(): Promise<void> {
  if (!isUpdaterSupported()) return;
  try {
    await invoke<void>("update_cancel");
  } catch {
    // 忽略
  }
}

export async function openReleasePage(url: string): Promise<void> {
  if (!url) return;
  if (isUpdaterSupported()) {
    try {
      await invoke<void>("update_open_url", { url });
      return;
    } catch {
      // 回退到 window.open
    }
  }
  window.open(url, "_blank", "noopener,noreferrer");
}
