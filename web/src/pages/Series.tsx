// 作品页：一部作品的东西放一起——各集、默认设置（新建这部作品的集时复制一份）、各集共用的节目说明和术语。
import { useEffect, useState } from "react";
import { api, isCancelledError } from "../api";
import { Modal } from "../components/Modal";
import { SongLookupPanel } from "../components/SongLookupModal";
import { TemplateEditor } from "../components/TemplateEditor";
import { useStore } from "../store";
import type { SeriesDoc, SongItem, TauriGlobal, VoiceSummary } from "../types";
import { useOpenVideo } from "./Library";
import { SeriesNotes } from "./Notes";
import { briefError, spkColor, STAGE_LBL } from "../util";

export type SeriesTab = "eps" | "settings" | "notes" | "songs" | "voices";

function SeriesSongsPanel({ name }: { name: string }) {
  const s = useStore();
  const [songs, setSongs] = useState<SongItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [translatingId, setTranslatingId] = useState<string | null>(null);
  const [editing, setEditing] = useState<SongItem | null>(null);
  const [panelKey, setPanelKey] = useState(0);

  const load = () => {
    setLoading(true);
    api.seriesSongs(name).then((r) => setSongs(r.songs ?? [])).catch((e) => s.setError(e.message)).finally(() => setLoading(false));
  };
  useEffect(() => { load(); }, [name]); // eslint-disable-line react-hooks/exhaustive-deps

  const saveSong = async (song: SongItem) => {
    setSaving(true);
    try {
      const r = await s.runOp(
        `保存并整首翻译《${song.title}》`,
        (op) => api.upsertSeriesSong(name, song, true, op),
        { detail: "正在入库并统一补齐整首译文…" },
      );
      setSongs(r.songs ?? []);
      setEditing(null);
      setPanelKey((k) => k + 1);
      const trNote = r.translated && r.translated > 0 ? `，已统一翻译 ${r.translated} 句` : "";
      s.toast(`已保存《${r.song.title}》（${r.song.lines.length} 句${trNote}），后续各集将自动对齐复用`);
    } catch (e) {
      if (!isCancelledError(e)) s.setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const translateSong = async (sg: SongItem) => {
    const sid = sg.id || sg.title;
    if (!sid || translatingId) return;
    setTranslatingId(sid);
    try {
      const r = await s.runOp(
        `补齐《${sg.title}》整首译文`,
        (op) => api.translateSeriesSong(name, sid, undefined, op),
        { detail: "正在一次性连贯翻译未译歌词行…" },
      );
      setSongs(r.songs ?? []);
      if (editing && (editing.id === sg.id || editing.title === sg.title)) {
        setEditing(r.song);
        setPanelKey((k) => k + 1);
      }
      s.toast(r.translated > 0 ? `《${r.song.title}》已补齐 ${r.translated} 句标准译文` : `《${r.song.title}》所有行均已有译文`);
    } catch (e) {
      if (!isCancelledError(e)) s.setError((e as Error).message);
    } finally {
      setTranslatingId(null);
    }
  };

  const removeSong = async (id: string) => {
    const next = songs.filter((x) => x.id !== id);
    try {
      await api.putSeriesSongs(name, next);
      setSongs(next);
      if (editing?.id === id) setEditing(null);
      s.toast("已移除歌曲");
    } catch (e) { s.setError((e as Error).message); }
  };

  return (
    <div className="col" style={{ gap: 14 }}>
      <div className="card">
        <div className="row" style={{ marginBottom: 8 }}>
          <b>作品歌曲库（跨集复用 OP / ED / 插曲）</b>
          <span className="hint">入库即一次性整首连贯翻完（重复副歌强制同译），各集按实际唱到的片段自动模糊对齐并锁定译文</span>
        </div>
        {loading ? <div className="dim">加载中…</div> : songs.length === 0 ? (
          <div className="dim">还没有收录歌曲。在下方输入歌名（+ 歌手）即可自动搜词并结构化入库，运行翻译时也会自动辨曲入库。</div>
        ) : (
          <table className="tb">
            <thead><tr><th>歌名</th><th>歌手</th><th>类型</th><th>句数 / 译文</th><th>来源</th><th /></tr></thead>
            <tbody>
              {songs.map((sg) => {
                const totalLines = sg.lines?.length ?? 0;
                const trCount = (sg.lines ?? []).filter((ln) => Object.values(ln.tr ?? {}).some((v) => v?.trim())).length;
                const hasLrc = (sg.lines ?? []).some((ln) => ln.t !== undefined);
                const sid = sg.id || sg.title;
                const busyTr = translatingId === sid;
                return (
                  <tr key={sid}>
                    <td><b>{sg.title}</b>{hasLrc && <span className="chip ok mini" style={{ marginLeft: 6 }}>LRC</span>}</td>
                    <td>{sg.artist || "—"}</td>
                    <td><span className="chip mini">{sg.role || "song"}</span></td>
                    <td>{totalLines} 句{trCount > 0 ? <span className="dim">（已锁译 {trCount} 句）</span> : <span className="dim">（未译）</span>}</td>
                    <td><span className="dim">{sg.source || "manual"}</span></td>
                    <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                      {trCount < totalLines && (
                        <>
                          <button className="btn sm" disabled={!!translatingId || saving}
                                  title="调用大模型把这首歌未译的行一次性连贯补齐（保留已有译文行，重复副歌同译）"
                                  onClick={() => void translateSong(sg)}>
                            {busyTr ? "翻译中…" : `🌐 补齐译文（${totalLines - trCount}）`}
                          </button>{" "}
                        </>
                      )}
                      <button className="btn sm" disabled={!!translatingId} onClick={() => { setEditing(sg); setPanelKey((k) => k + 1); }}>查看/编辑</button>{" "}
                      <button className="btn sm ghost" disabled={!!translatingId} onClick={() => removeSong(sg.id || "")}>删除</button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      <div className="card">
        <div className="row" style={{ marginBottom: 8 }}>
          <b>{editing ? `编辑歌曲《${editing.title}》` : "智能查找并录入歌曲（输入歌名 + 歌手自动搜词，译文非必填）"}</b>
          <span className="sp" />
          {editing && <button className="btn sm ghost" onClick={() => { setEditing(null); setPanelKey((k) => k + 1); }}>取消编辑</button>}
        </div>
        <SongLookupPanel
          key={`${name}:${panelKey}`}
          seriesName={name}
          initialTitle={editing?.title ?? ""}
          initialArtist={editing?.artist ?? ""}
          initialRole={editing?.role ?? "OP"}
          initialDraft={editing}
          confirmLabel={editing ? "保存修改" : "保存到作品歌曲库"}
          busyConfirm={saving}
          onConfirm={saveSong}
          onCancel={editing ? () => { setEditing(null); setPanelKey((k) => k + 1); } : undefined}
        />
      </div>
    </div>
  );
}

function SeriesVoicesPanel({ name }: { name: string }) {
  const s = useStore();
  const [voices, setVoices] = useState<VoiceSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [editingName, setEditingName] = useState<string | null>(null);
  const [draftName, setDraftName] = useState("");
  const [busy, setBusy] = useState(false);

  const load = () => {
    setLoading(true);
    api.seriesVoices(name)
      .then((r) => setVoices(r.voices ?? []))
      .catch((e) => s.setError((e as Error).message))
      .finally(() => setLoading(false));
  };
  useEffect(() => { load(); }, [name]); // eslint-disable-line react-hooks/exhaustive-deps

  const commitRename = async (oldName: string) => {
    const next = draftName.trim();
    setEditingName(null);
    if (!next || next === oldName) return;
    setBusy(true);
    try {
      const existed = voices.some((v) => v.name === next);
      const r = await api.renameSeriesVoice(name, oldName, next);
      setVoices(r.voices ?? []);
      s.toast(existed ? `已将「${oldName}」声纹合并至「${next}」` : `已将声纹「${oldName}」改名为「${next}」`);
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (voiceName: string) => {
    if (!confirm(`确认从作品声纹库中移除「${voiceName}」？后续剧集将不再自动匹配此角色声纹。`)) return;
    setBusy(true);
    try {
      const r = await api.deleteSeriesVoice(name, voiceName);
      setVoices(r.voices ?? []);
      s.toast(`已移除角色声纹「${voiceName}」`);
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="card">
      <div className="row" style={{ marginBottom: 8 }}>
        <b>角色声纹库（跨集自动认人 · CAM++ 512 维声纹）</b>
        <span className="hint">开启声纹分离（CAM++）时，后续剧集会自动将说话人簇与此处已录入角色声纹匹配并直接标出角色名</span>
      </div>
      {loading ? <div className="dim">加载中…</div> : voices.length === 0 ? (
        <div className="dim" style={{ lineHeight: 1.7 }}>
          还没有录入角色声纹。<br />
          打开任意一集的「审校」页，点击字幕里的说话人标签（如 <code>S1</code>），改名为角色真名并勾选「同时录入作品声纹库」即可沉淀到这里；多次从不同剧集录入同一角色会自动按时长加权融合，越用越准。
        </div>
      ) : (
        <table className="tb">
          <thead><tr><th>角色</th><th>样本数</th><th>累计有效时长</th><th>来源剧集</th><th>更新时间</th><th /></tr></thead>
          <tbody>
            {voices.map((v) => (
              <tr key={v.name}>
                <td>
                  {editingName === v.name ? (
                    <div className="row" style={{ gap: 6 }}>
                      <input className="inp" autoFocus style={{ maxWidth: 180 }} value={draftName}
                             onChange={(e) => setDraftName(e.target.value)}
                             onKeyDown={(e) => { if (e.key === "Enter") void commitRename(v.name); if (e.key === "Escape") setEditingName(null); }} />
                      <button className="btn sm pri" disabled={busy || !draftName.trim()} onClick={() => void commitRename(v.name)}>保存</button>
                      <button className="btn sm ghost" onClick={() => setEditingName(null)}>取消</button>
                    </div>
                  ) : (
                    <span className="row" style={{ gap: 6 }}>
                      <b className="spk-tag" style={{ background: spkColor(v.name), fontSize: 11.5, padding: "1px 6px", lineHeight: "18px" }}>{v.name}</b>
                    </span>
                  )}
                </td>
                <td>{v.samples} 句</td>
                <td>{v.duration.toFixed(1)}s</td>
                <td><span className="dim">{v.source || "—"}</span></td>
                <td><span className="dim">{v.updated ? new Date(v.updated * 1000).toLocaleString() : "—"}</span></td>
                <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                  <button className="btn sm" disabled={busy} onClick={() => { setEditingName(v.name); setDraftName(v.name); }}>重命名 / 合并</button>{" "}
                  <button className="btn sm ghost" disabled={busy} onClick={() => void remove(v.name)}>删除</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

export function ImportSeriesModal({ defaultName = "", onClose, onDone }: {
  defaultName?: string; onClose: () => void; onDone: (name: string) => void;
}) {
  const s = useStore();
  const [file, setFile] = useState<File | null>(null);
  const [target, setTarget] = useState(defaultName);
  const [mode, setMode] = useState<"merge" | "replace">("merge");
  const [busy, setBusy] = useState(false);

  const onPick = (f: File | null) => {
    setFile(f);
    if (f && !target) setTarget(f.name.replace(/\.nyaseries\.zip$/i, "").replace(/\.zip$/i, ""));
  };

  const go = async () => {
    if (!file) return;
    setBusy(true);
    try {
      const buf = await file.arrayBuffer();
      let bin = "";
      const bytes = new Uint8Array(buf);
      for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
      const res = await api.importSeries({ data: btoa(bin), name: target.trim() || undefined, mode });
      s.toast(`已导入作品「${res.name}」（${res.files.join("、")}）`);
      onDone(res.name);
    } catch (e) {
      s.setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal onClose={onClose} width={520}>
      <h3>{defaultName ? `导入更新到「${defaultName}」` : "导入作品包"}</h3>
      <div className="kv" style={{ marginBottom: 10 }}>
        <span className="lbl">作品包</span>
        <input className="inp" type="file" accept=".zip" onChange={(e) => onPick(e.target.files?.[0] ?? null)} />
        <span className="lbl">作品名</span>
        <input className="inp" placeholder="留空则使用作品包里的原作品名" value={target} onChange={(e) => setTarget(e.target.value)} />
        <span className="lbl">同名处理</span>
        <div className="seg">
          <button className={mode === "merge" ? "on" : ""} onClick={() => setMode("merge")}>合并（推荐）</button>
          <button className={mode === "replace" ? "on" : ""} onClick={() => setMode("replace")}>完全覆盖</button>
        </div>
      </div>
      <div className="hint" style={{ marginBottom: 12 }}>
        {mode === "merge"
          ? "默认设置（含版式与样式）更新为作品包里的版本（旧配置自动备份），术语表、读音词典、歌曲库和角色声纹库与本机已有条目按项合并。"
          : "用作品包里的默认设置、术语表、读音词典、歌曲库和角色声纹库完全覆盖本机同名作品（旧配置仍会自动备份）。"}
      </div>
      <div className="row" style={{ justifyContent: "flex-end" }}>
        <button className="btn" onClick={onClose}>取消</button>
        <button className="btn pri" disabled={!file || busy} onClick={go}>{busy ? "导入中…" : "导入"}</button>
      </div>
    </Modal>
  );
}

export function SeriesPage({ name, tab, setTab, onOpened, onRenamed }: {
  name: string; tab: SeriesTab; setTab: (t: SeriesTab) => void; onOpened: () => void; onRenamed: (to: string) => void;
}) {
  const s = useStore();
  const [doc, setDoc] = useState<SeriesDoc | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const ov = useOpenVideo(onOpened);
  const load = () => api.seriesDoc(name).then(setDoc).catch((e) => s.setError(e.message));
  useEffect(() => { setDoc(null); load(); }, [name, tab]);  // eslint-disable-line react-hooks/exhaustive-deps
  const rename = async () => {
    const to = (renaming ?? "").trim();
    setRenaming(null);
    if (!to || to === name) return;
    try { await api.renameSeries(name, to); s.toast(`已改名为「${to}」，各集的所属作品一起改了`); onRenamed(to); if (s.pid) s.reload(); }
    catch (e) { s.setError((e as Error).message); }
  };
  const exportBundle = async () => {
    const tauri = (window as unknown as { __TAURI__?: TauriGlobal }).__TAURI__;
    try {
      if (tauri?.dialog) {
        const dir = await tauri.dialog.open({ directory: true, multiple: false });
        if (typeof dir !== "string" || !dir) return;
        const r = await api.exportSeriesTo(name, dir);
        s.toast(`已导出作品包：${r.path}`);
        return;
      }
      const res = await fetch(api.exportSeriesUrl(name));
      if (!res.ok) {
        let msg = res.statusText;
        try { msg = (await res.json()).detail ?? msg; } catch { /* ignore */ }
        throw new Error(msg);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${name}.nyaseries.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      s.toast(`已导出作品包：${name}.nyaseries.zip`);
    } catch (e) {
      s.setError((e as Error).message);
    }
  };
  const openEp = (pid: string, video: string) => { if (s.pid === pid) onOpened(); else ov.open(video); };
  return (
    <div className="page"><div className="wide">
      <div className="row" style={{ marginBottom: 12 }}>
        {renaming === null ? <h2 style={{ margin: 0 }}>{name}</h2>
          : <input className="inp title-inp" autoFocus value={renaming} onChange={(e) => setRenaming(e.target.value)} onBlur={rename}
                   onKeyDown={(e) => { if (e.key === "Enter") rename(); if (e.key === "Escape") setRenaming(null); }} />}
        {doc && <span className="chip">{doc.episodes.length} 集</span>}
        {doc && (doc.has_settings ? <span className="chip tpl">有默认设置</span> : <span className="chip">还没有默认设置</span>)}
        <span className="sp" />
        <button className="btn" title="打包导出默认设置（含样式/版式）、术语表、读音词典、歌曲库与角色声纹库，供其他电脑导入" onClick={exportBundle}>导出作品包</button>
        <button className="btn" title="从其他电脑导出的 .nyaseries.zip 合并或更新本作品" onClick={() => setImporting(true)}>导入更新…</button>
        <button className="btn" onClick={() => setRenaming(name)}>重命名</button>
        <button className="btn pri" disabled={ov.busy} onClick={() => ov.pick(name)}>＋ 加一集</button>
      </div>
      {importing && <ImportSeriesModal defaultName={name} onClose={() => setImporting(false)} onDone={(to) => {
        setImporting(false);
        if (to !== name) onRenamed(to);
        else load();
      }} />}
      <div className="tabs" style={{ marginBottom: 14 }}>
        <button className={tab === "eps" ? "on" : ""} onClick={() => setTab("eps")}>各集{doc ? <small>{doc.episodes.length}</small> : null}</button>
        <button className={tab === "settings" ? "on" : ""} onClick={() => setTab("settings")}>默认设置</button>
        <button className={tab === "notes" ? "on" : ""} onClick={() => setTab("notes")}>节目说明与术语</button>
        <button className={tab === "songs" ? "on" : ""} onClick={() => setTab("songs")}>歌曲库</button>
        <button className={tab === "voices" ? "on" : ""} onClick={() => setTab("voices")}>声纹库</button>
      </div>
      {tab === "eps" && (!doc ? <div className="empty">加载中…</div> : (
        <div className="card">
          {!doc.has_settings && (
            <div className="banner">这部作品还没有默认设置：新建的集会用预设。可以在「默认设置」里设，或者用某一集的设置当默认设置（下面每集右边）。</div>
          )}
          {doc.episodes.length === 0 ? <div className="dim">还没有集。点右上角“加一集”。</div> : (
            <table className="tb"><thead><tr><th>集</th><th>和默认设置相比</th><th /></tr></thead><tbody>
              {doc.episodes.map((e) => (
                <tr key={e.pid} className={e.exists ? "" : "off"}>
                  <td><b style={{ fontWeight: 500 }}>{e.name}</b>{e.running && <span className="chip acc mini">运行中</span>}{!e.running && e.failed && <span className="chip bad mini" title={briefError(e.failed.error)}>上次失败{e.failed.stage ? `（${STAGE_LBL[e.failed.stage] ?? e.failed.stage}）` : ""}</span>}{!e.exists && <span className="chip bad mini">文件不存在</span>}
                    <div className="hint" style={{ wordBreak: "break-all" }}>{e.video}</div></td>
                  <td>{!doc.has_settings ? <span className="dim">—</span> : e.diff == null ? <span className="dim">？</span>
                    : e.diff ? <span className="chip tpl click" title="打开这一集，在页头点“和模板不同”逐项看" onClick={() => openEp(e.pid, e.video)}>不同 {e.diff} 项</span>
                    : <span className="dim">相同</span>}</td>
                  <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                    {!doc.has_settings && e.exists && <button className="btn sm tplb" onClick={async () => {
                      try { await api.overwrite(e.pid, "to_series"); s.toast(`已用「${e.name}」的设置当作品默认设置`); load(); } catch (er) { s.setError((er as Error).message); }
                    }}>用这一集的设置当默认设置</button>}{" "}
                    <button className="btn sm" disabled={!e.exists} onClick={() => openEp(e.pid, e.video)}>打开</button>
                  </td>
                </tr>
              ))}
            </tbody></table>)}
          <div className="hint" style={{ marginTop: 8 }}>“不同”是这一集和作品默认设置有差异的项；打开那一集，在页头点开逐项决定用哪边的。改了默认设置想推给已有的集：在「默认设置」里点“同步给已有的集”。</div>
        </div>
      ))}
      {tab === "settings" && <TemplateEditor key={name} target={{ kind: "series", id: name }} embedded />}
      {tab === "notes" && <SeriesNotes name={name} />}
      {tab === "songs" && <SeriesSongsPanel name={name} />}
      {tab === "voices" && <SeriesVoicesPanel name={name} />}
      {ov.ui}
    </div></div>
  );
}
