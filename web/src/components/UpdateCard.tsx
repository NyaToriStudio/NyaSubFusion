// 设置页「软件更新」卡片：检查 GitHub Releases、切换更新通道、流式下载校验与无人值守自动更新。
import { useEffect } from "react";
import { useStore } from "../store";
import type { UpdateChannel } from "../types";
import {
  cancelAutoUpdate,
  checkForUpdates,
  loadUpdatePrefs,
  openReleasePage,
  startAutoUpdate,
  updatePrefs,
  useAppUpdate,
} from "../updater";

function fmtSize(bytes: number): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 ** 3)).toFixed(2)} GB`;
  return `${(bytes / (1024 ** 2)).toFixed(1)} MB`;
}

function fmtDate(iso: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString("zh-CN", { year: "numeric", month: "2-digit", day: "2-digit" });
}

export function UpdateCard() {
  const s = useStore();
  const up = useAppUpdate();

  useEffect(() => {
    if (up.supported && !up.prefs) {
      void loadUpdatePrefs();
    }
  }, [up.supported, up.prefs]);

  const currentVer = up.prefs?.current || up.result?.current || s.appVersion || "";
  const channel: UpdateChannel = up.prefs?.channel ?? up.result?.channel ?? "stable";
  const autoCheck = up.prefs?.autoCheck ?? true;
  const hasNew = Boolean(up.result?.latest);
  const busy = up.checking || up.installing;

  if (!up.supported) {
    return (
      <div className="card" id="app-update-card">
        <h3>软件更新</h3>
        <div className="dim">
          当前在浏览器中运行（版本 {currentVer ? `v${currentVer}` : "未知"}）；应用内自动更新仅在桌面客户端中可用。
        </div>
      </div>
    );
  }

  const prog = up.progress;
  const progText = prog
    ? prog.phase === "downloading" && prog.total
      ? `${prog.message} ${fmtSize(prog.downloaded)} / ${fmtSize(prog.total)}（${prog.percent}%）`
      : prog.phase === "downloading" && prog.downloaded > 0
        ? `${prog.message} ${fmtSize(prog.downloaded)}`
        : prog.message
    : "";

  return (
    <div className="card" id="app-update-card">
      <div className="row wrap" style={{ marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>软件更新</h3>
        {currentVer && <span className="chip">当前 v{currentVer}</span>}
        {hasNew && up.result?.latest && (
          <span className="chip acc">发现新版本 v{up.result.latest}</span>
        )}
        {!hasNew && up.result && !up.checking && (
          <span className="chip ok">已是最新版本</span>
        )}
        <span className="sp" />
        <button className="btn sm" disabled={busy} onClick={() => void checkForUpdates()}>
          {up.checking ? "检查中…" : "检查更新"}
        </button>
      </div>

      <div className="kv">
        <span className="lbl">更新通道</span>
        <div className="row wrap">
          <select
            className="inp"
            style={{ width: "auto" }}
            value={channel}
            disabled={busy}
            onChange={(e) => void updatePrefs({ channel: e.target.value as UpdateChannel })}
          >
            <option value="stable">正式版（Stable）</option>
            <option value="beta">测试版（Beta，含预发布与正式版）</option>
          </select>
          <label className="row" style={{ gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={autoCheck}
              disabled={up.installing}
              onChange={(e) => void updatePrefs({ autoCheck: e.target.checked })}
            />
            <span className="dim">启动时自动检查更新</span>
          </label>
        </div>
      </div>

      {hasNew && up.result && (
        <div className="upd-box">
          <div className="row wrap">
            <b>v{up.result.latest}</b>
            {up.result.isPrerelease && <span className="chip warn">预发布</span>}
            {up.result.assetSize > 0 && <span className="dim">{fmtSize(up.result.assetSize)}</span>}
            {up.result.publishedAt && <span className="dim">发布于 {fmtDate(up.result.publishedAt)}</span>}
            <span className="sp" />
            {up.result.url && (
              <button className="btn sm ghost" onClick={() => void openReleasePage(up.result!.url)}>
                查看发布页
              </button>
            )}
            {up.result.canInstall ? (
              <button className="btn sm pri" disabled={busy} onClick={() => void startAutoUpdate()}>
                {up.installing ? "正在更新…" : "下载并自动更新"}
              </button>
            ) : (
              up.result.url && (
                <button className="btn sm pri" onClick={() => void openReleasePage(up.result!.url)}>
                  前往发布页下载
                </button>
              )
            )}
          </div>

          {up.result.canInstall ? (
            <div className="dim" style={{ fontSize: 12, marginTop: 6 }}>
              下载并通过 SHA-256 校验后将自动静默安装并重启，全程无需手动点击安装包。
            </div>
          ) : up.result.reason ? (
            <div style={{ fontSize: 12, color: "var(--warn)", marginTop: 6 }}>
              {up.result.reason}
            </div>
          ) : null}

          {up.result.notes && (
            <details style={{ marginTop: 8 }}>
              <summary className="dim" style={{ cursor: "pointer", fontSize: 12 }}>查看更新说明</summary>
              <pre className="upd-notes selectable">{up.result.notes}</pre>
            </details>
          )}
        </div>
      )}

      {up.installing && prog && (
        <div style={{ marginTop: 10 }}>
          <div className="row" style={{ marginBottom: 6 }}>
            <span className="dim" style={{ fontSize: 12, flex: 1 }}>{progText}</span>
            {prog.phase === "downloading" && (
              <button className="btn sm ghost" onClick={() => void cancelAutoUpdate()}>取消</button>
            )}
          </div>
          <div className="pbar">
            <div style={{ width: `${Math.max(4, Math.min(100, prog.percent))}%` }} />
          </div>
        </div>
      )}

      {!hasNew && up.prefs && !up.prefs.canInstall && up.prefs.blocker && (
        <div className="dim" style={{ fontSize: 12, marginTop: 8 }}>
          提示：{up.prefs.blocker}
        </div>
      )}

      {up.error && (
        <div className="selectable" style={{ marginTop: 8, fontSize: 12, color: "var(--bad)", wordBreak: "break-word" }}>
          更新检查/安装失败：{up.error}
        </div>
      )}
    </div>
  );
}
