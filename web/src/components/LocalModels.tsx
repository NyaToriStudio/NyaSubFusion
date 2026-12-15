// 本地 AI 模型统一管理（纯 ONNX / Apple Silicon MLX，零 PyTorch）：只读检查状态、按需预下载、清理缓存。
import { useEffect, useState } from "react";
import { api, subscribe } from "../api";
import { useStore } from "../store";
import type { LocalModelsStatus } from "../types";

interface ModelProg {
  id: string;
  phase?: string;
  file?: string;
  index?: number;
  total_files?: number;
  done?: number;
  total?: number;
}

export function LocalModels() {
  const s = useStore();
  const [st, setSt] = useState<LocalModelsStatus | null>(null);
  const [prog, setProg] = useState<ModelProg | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const load = () => api.localModels().then(setSt).catch(() => setSt(null));

  useEffect(() => {
    load();
    return subscribe("_models", (e) => {
      const ev = e as unknown as {
        type: string; id?: string; phase?: string; file?: string;
        index?: number; total_files?: number; done?: number; total?: number;
        status?: string; error?: string;
      };
      if (ev.type === "local_model" && ev.id) {
        setProg({
          id: ev.id, phase: ev.phase, file: ev.file,
          index: ev.index, total_files: ev.total_files,
          done: ev.done, total: ev.total,
        });
      }
      if (ev.type === "job") {
        setProg(null);
        setBusyId(null);
        load();
        s.toast(ev.status === "done" ? "本地 AI 模型已下载就绪" : `模型下载失败${ev.error ? `：${ev.error}` : ""}`);
      }
    });
  }, []);  // eslint-disable-line react-hooks/exhaustive-deps

  if (!st) return null;

  const running = st.job?.status === "running" || !!prog || !!busyId;
  const readyCount = st.models.filter((m) => m.installed).length;
  const totalMb = st.models.reduce((acc, m) => acc + (m.size_mb ?? 0), 0);

  const startDownload = async (id: string) => {
    setBusyId(id);
    try {
      await api.downloadLocalModel(id);
      load();
    } catch (e) {
      setBusyId(null);
      s.setError((e as Error).message);
    }
  };

  const removeModel = async (id: string, name: string) => {
    if (!confirm(`确认清理「${name}」的本地缓存？下次使用该功能时会自动重新下载。`)) return;
    setBusyId(id);
    try {
      const next = await api.deleteLocalModel(id);
      setSt(next);
      s.toast(`已清理「${name}」缓存`);
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="card">
      <div className="row" style={{ marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>本地 AI 模型 <span className="dim" style={{ fontWeight: 400 }}>— 纯 ONNX / MLX（零 PyTorch），可提前预下载</span></h3>
        <span className="sp" />
        <span className="dim" style={{ fontSize: 12 }}>
          已就绪 {readyCount}/{st.models.length}{totalMb > 0 ? ` · 约 ${totalMb >= 1024 ? `${(totalMb / 1024).toFixed(2)} GB` : `${totalMb.toFixed(0)} MB`}` : ""}
        </span>
        <button className="btn sm ghost" disabled={running} onClick={load}>刷新状态</button>
      </div>
      <div className="hint" style={{ marginBottom: 8 }}>
        所有模型均在首次启用对应功能时自动按需下载；如需提前拉好（遵循下方「模型镜像」设置）或释放大体积缓存，可在此统一管理。
      </div>
      {st.models.map((m) => {
        const isThisProg = prog?.id === m.id;
        return (
          <div key={m.id} className="row" style={{ padding: "7px 0", borderTop: "1px solid #2a2a35", gap: 10 }}>
            <span className={`chip ${m.installed ? "ok" : ""}`} style={{ minWidth: 56, justifyContent: "center" }}>
              {m.bundled ? "已内置" : m.installed ? "已就绪" : isThisProg ? "下载中" : "未下载"}
            </span>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="row wrap" style={{ gap: 6 }}>
                <b>{m.name}</b>
                <span className="chip mini">{m.category}</span>
                <span className="chip mini">{m.backend}</span>
                <span className="dim" style={{ fontSize: 11.5 }}>
                  {m.installed && m.size_mb != null ? `${m.size_mb} MB` : `约 ${m.expected_mb} MB`}
                </span>
              </div>
              <div className="dim" style={{ fontSize: 12, marginTop: 2 }}>{m.desc}</div>
              {isThisProg && (
                <div style={{ fontSize: 11.5, color: "var(--acc)", marginTop: 3 }}>
                  {prog.done && prog.total
                    ? `正在下载 ${prog.file ?? ""}：${(prog.done / 2 ** 20).toFixed(0)} / ${(prog.total / 2 ** 20).toFixed(0)} MB`
                    : prog.total_files
                      ? `正在下载 (${prog.index}/${prog.total_files})：${prog.file ?? ""}…`
                      : "正在连接下载源…"}
                </div>
              )}
            </div>
            {m.installed ? (
              m.removable ? (
                <button className="btn sm ghost" disabled={running} onClick={() => void removeModel(m.id, m.name)}>清理缓存</button>
              ) : (
                <span className="dim" style={{ fontSize: 11.5, paddingRight: 4 }}>随包内置</span>
              )
            ) : (
              <button className="btn sm" disabled={running} onClick={() => void startDownload(m.id)}>
                {isThisProg || busyId === m.id ? "下载中…" : "预下载"}
              </button>
            )}
          </div>
        );
      })}
      {!prog && st.job?.status === "failed" && (
        <div style={{ marginTop: 8, fontSize: 12, color: "var(--bad)", wordBreak: "break-all" }}>
          上次下载失败：{st.job.error}
        </div>
      )}
    </div>
  );
}
