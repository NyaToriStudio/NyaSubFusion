"""离线 ONNX 声纹说话人分离与跨块全局说话人统一（零 PyTorch）。

基于 Apache 2.0 协议的 WeSpeaker CAM++ LM（29.3 MB ONNX，512 维声纹向量）与纯 NumPy Kaldi-80 维 Fbank：
- 无外部 C++ / PyTorch 依赖，macOS Apple Silicon 与 Windows CUDA/CPU 均可直接运行（24 分钟剧集 CPU 约 4~5 秒）；
- 支持两种工作场景：
  1. 完整离线说话人分离（用于本机 Whisper / Gemini 等无说话人编号的引擎）：提取高可靠声纹种子 →
     纯 NumPy 平均链凝聚聚类（AHC）→ 质心合并与短句/孤立句回吸 → 按出场顺序输出全集统一 `S1, S2, ...`；
  2. 跨块全局说话人统一（用于 MAI-2.5 / Scribe / MOSS 等切片转写引擎）：保留同一局部时间窗内的云端换人约束
     （cannot-link），同时用声纹把跨 3~10 分钟切片重置的说话人编号统一成全集一致的 `S1, S2, ...`。
"""
from __future__ import annotations

import os
import threading
import wave
from pathlib import Path

import numpy as np

from ..env import check_cancel, log

DIARIZE_V = 2
CAMPP_REPO = "Wespeaker/wespeaker-voxceleb-campplus-LM"
CAMPP_FILE = "voxceleb_CAM++_LM.onnx"

_SR = 16000
_WIN_LEN = 400       # 25ms @ 16kHz
_HOP_LEN = 160       # 10ms @ 16kHz
_N_FFT = 512
_N_MELS = 80
_MAX_FRAMES = 500    # 单段最多取 5 秒声纹特征（避免超长段占内存）
_SEED_MIN_DUR = 0.75 # 用于凝聚聚类种子的最短语音时长（秒；避开 <0.75s 极短片段高噪声声纹）
_EMB_MIN_DUR = 0.28  # 提取声纹的最短语音时长（秒）
_SHORT_ASSIGN_SIM = 0.50       # <0.75s 极短段独立回吸的保守余弦门槛（拿不准宁可留空，不贴假说话人标签）
_SOLO_NEW_CLUSTER_MIN_DUR = 2.0  # 孤立单句新开独立说话人编号的最短时长（避免 1s 哭喊/感叹碎成几十人）

_MODEL_LOCK = threading.Lock()
_CACHED_SESS = None
_MEL_FB: np.ndarray | None = None
_POVEY_WIN: np.ndarray | None = None


def _kaldi_mel_filterbank() -> np.ndarray:
    """构造与 Kaldi / WeSpeaker 对齐的 80 维 HTK-Mel 三角滤波器组（20–7600 Hz）。"""
    global _MEL_FB, _POVEY_WIN
    if _MEL_FB is None:
        m_lo = 1127.0 * np.log(1.0 + 20.0 / 700.0)
        m_hi = 1127.0 * np.log(1.0 + 7600.0 / 700.0)
        m_pts = np.linspace(m_lo, m_hi, _N_MELS + 2)
        f_pts = 700.0 * (np.exp(m_pts / 1127.0) - 1.0)
        fft_freqs = np.linspace(0.0, _SR / 2.0, _N_FFT // 2 + 1)
        fb = np.zeros((_N_MELS, _N_FFT // 2 + 1), dtype=np.float32)
        for i in range(_N_MELS):
            lo, mid, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
            up = (fft_freqs - lo) / max(mid - lo, 1e-6)
            dn = (hi - fft_freqs) / max(hi - mid, 1e-6)
            fb[i] = np.maximum(0.0, np.minimum(up, dn))
        _MEL_FB = fb
        _POVEY_WIN = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_WIN_LEN) / (_WIN_LEN - 1)), 0.85).astype(np.float32)
    return _MEL_FB


def compute_kaldi_fbank(samples_16k: np.ndarray) -> np.ndarray:
    """纯 NumPy 计算 Kaldi 兼容 80 维对数梅尔 Fbank（含去直流、0.97 预加重、Povey 窗与逐句 CMN）。"""
    fb = _kaldi_mel_filterbank()
    win = _POVEY_WIN
    x = np.asarray(samples_16k, dtype=np.float32) * 32768.0
    if len(x) < _WIN_LEN:
        x = np.pad(x, (0, _WIN_LEN - len(x)))
    n_frames = 1 + (len(x) - _WIN_LEN) // _HOP_LEN
    idx = np.arange(_WIN_LEN)[None, :] + (np.arange(n_frames) * _HOP_LEN)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    pe = np.empty_like(frames)
    pe[:, 0] = frames[:, 0] * 0.03
    pe[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    spec = np.abs(np.fft.rfft(pe * win, n=_N_FFT, axis=1)) ** 2
    feat = np.log(np.maximum(spec @ fb.T, 1e-10)).astype(np.float32)
    feat -= feat.mean(axis=0, keepdims=True)
    return feat


def _read_mono_16k(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """读取 WAV 并返回 16kHz 单声道 float32 波形（若采样率非 16k 则做线性重采样）。"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2 or not raw:
        return np.zeros(0, dtype=np.float32), _SR
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != _SR and len(x) > 1:
        new_n = max(1, int(round(len(x) * _SR / sr)))
        x = np.interp(np.linspace(0.0, len(x) - 1, new_n), np.arange(len(x)), x).astype(np.float32)
    return x, _SR


def _load_session(c: dict | None = None):
    """按需下载并缓存 WeSpeaker CAM++ LM ONNX 会话（约 29.3 MB，Apache 2.0）。"""
    global _CACHED_SESS
    if _CACHED_SESS is not None:
        return _CACHED_SESS
    with _MODEL_LOCK:
        if _CACHED_SESS is not None:
            return _CACHED_SESS
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        c = c or {}
        if c.get("hf_endpoint"):
            os.environ["HF_ENDPOINT"] = str(c["hf_endpoint"]).strip()
        cache_dir = c.get("download_root") or None
        log(f"声纹分离（CAM++）：加载本机 ONNX 模型（{CAMPP_REPO}，约 29 MB）…")
        model_path = hf_hub_download(repo_id=CAMPP_REPO, filename=CAMPP_FILE, cache_dir=cache_dir)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        ncpu = os.cpu_count() or 4
        opts.intra_op_num_threads = min(8, max(2, ncpu - 2))
        from .. import gpu as gpu_mod

        avail = set(ort.get_available_providers())
        provs = []
        if gpu_mod.ocr_ready() and "CUDAExecutionProvider" in avail and str(c.get("device", "cuda")) != "cpu":
            provs.append("CUDAExecutionProvider")
        provs.append("CPUExecutionProvider")
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=provs)
        log(f"声纹分离（CAM++）：模型就绪（{sess.get_providers()[0]}）")
        _CACHED_SESS = sess
        return sess


def _extract_emb(sess, sig: np.ndarray) -> np.ndarray | None:
    """对单段 16kHz 音频提取 L2 归一化的 512 维声纹向量；超长段取多窗平均。"""
    feat = compute_kaldi_fbank(sig)
    if len(feat) < 20:
        return None
    inp_name = sess.get_inputs()[0].name
    if len(feat) <= _MAX_FRAMES:
        emb = sess.run(None, {inp_name: feat[None, :, :]})[0][0]
    else:
        # 超过 5 秒：均分 3 个窗口平均，覆盖更稳
        step = max(1, (len(feat) - _MAX_FRAMES) // 2)
        vecs = []
        for off in (0, step, len(feat) - _MAX_FRAMES):
            sub = feat[off:off + _MAX_FRAMES]
            v = sess.run(None, {inp_name: sub[None, :, :]})[0][0]
            v = v / (float(np.linalg.norm(v)) + 1e-9)
            vecs.append(v)
        emb = np.mean(vecs, axis=0)
    norm = float(np.linalg.norm(emb))
    if norm < 1e-8 or not np.isfinite(norm):
        return None
    return (emb / norm).astype(np.float32)


def _ahc_cosine(E: np.ndarray, min_sim: float = 0.43, penalty: np.ndarray | None = None) -> list[list[int]]:
    """纯 NumPy 平均链（UPGMA）余弦相似度凝聚聚类，可选局部 cannot-link 惩罚矩阵。"""
    n = len(E)
    if n == 0:
        return []
    if n == 1:
        return [[0]]
    S = (E @ E.T).astype(np.float32)
    if penalty is not None:
        S = S - penalty
    np.fill_diagonal(S, -9.0)
    clusters: list[list[int]] = [[i] for i in range(n)]
    sizes = np.ones(n, dtype=np.float32)
    alive = np.ones(n, dtype=bool)
    while True:
        idx = int(np.argmax(S))
        i, j = divmod(idx, n)
        best = float(S[i, j])
        if best < min_sim:
            break
        if i > j:
            i, j = j, i
        si, sj = sizes[i], sizes[j]
        new_row = (S[i] * si + S[j] * sj) / (si + sj)
        S[i] = new_row
        S[:, i] = new_row
        S[i, i] = -9.0
        S[j, :] = -9.0
        S[:, j] = -9.0
        alive[j] = False
        sizes[i] = si + sj
        clusters[i].extend(clusters[j])
        clusters[j] = []
    return [c for k, c in enumerate(clusters) if alive[k]]


def _cluster_embeddings(
    embs: dict[int, np.ndarray],
    segs: list[dict],
    *,
    min_sim: float = 0.43,
    centroid_merge_sim: float = 0.56,
    assign_sim: float = 0.34,
) -> dict[int, str]:
    """将各段声纹向量聚为全集统一说话人编号（S1, S2, ...，按首次出场先后编号）。
    若输入段本身已带局部云端说话人标签（如 MAI-2.5 / Scribe 切片输出），
    同 30 秒内不同云端标签之间施加温和 cannot-link 惩罚，既尊重云端局部换人又实现跨块全局统一。"""
    if not embs:
        return {}
    # 1) 挑选时长 >= _SEED_MIN_DUR 的高可靠段做种子聚类
    seed_idxs = [i for i in sorted(embs) if (float(segs[i]["end"]) - float(segs[i]["start"])) >= _SEED_MIN_DUR]
    if len(seed_idxs) < 2:
        seed_idxs = sorted(embs)
    if not seed_idxs:
        return {}

    E = np.stack([embs[i] for i in seed_idxs], axis=0)

    # 局部云端换人约束：30 秒内原标签不同（且均为云端匿名编号 S1/S2）时，降低误合概率
    n_seed = len(seed_idxs)
    penalty = np.zeros((n_seed, n_seed), dtype=np.float32)
    orig_spks = [(segs[i].get("speaker") or "").strip() for i in seed_idxs]
    starts = [float(segs[i]["start"]) for i in seed_idxs]
    for a in range(n_seed):
        sa = orig_spks[a]
        if not sa:
            continue
        for b in range(a + 1, n_seed):
            if starts[b] - starts[a] > 30.0:
                break
            sb = orig_spks[b]
            if sb and sb != sa:
                penalty[a, b] = 0.12
                penalty[b, a] = 0.12

    raw_clusters = _ahc_cosine(E, min_sim=min_sim, penalty=penalty)

    # 2) 区分常驻说话人（>=2 句）与孤立种子，合并过于相近的常驻质心
    main_cl = [c for c in raw_clusters if len(c) >= 2]
    solo_cl = [c for c in raw_clusters if len(c) < 2]
    if not main_cl:
        main_cl = raw_clusters
        solo_cl = []

    def centroid_of(members: list[int]) -> np.ndarray:
        v = np.mean([E[m] for m in members], axis=0)
        return (v / (float(np.linalg.norm(v)) + 1e-9)).astype(np.float32)

    merged_main = [list(c) for c in main_cl]
    while len(merged_main) >= 2:
        C = np.stack([centroid_of(c) for c in merged_main], axis=0)
        csim = C @ C.T
        np.fill_diagonal(csim, -2.0)
        idx = int(np.argmax(csim))
        ci, cj = divmod(idx, len(merged_main))
        if float(csim[ci, cj]) < centroid_merge_sim:
            break
        if ci > cj:
            ci, cj = cj, ci
        merged_main[ci].extend(merged_main[cj])
        merged_main.pop(cj)

    centroids = [centroid_of(c) for c in merged_main]
    # 每个 seed 对应的簇编号
    seg_cluster: dict[int, int] = {}
    for cid, members in enumerate(merged_main):
        for m in members:
            seg_cluster[seed_idxs[m]] = cid

    # 3) 孤立种子 & 短句回吸：优先归入余弦相似度 >= assign_sim 的最近常驻说话人
    extra_clusters: list[list[int]] = []
    for c in solo_cl:
        seg_i = seed_idxs[c[0]]
        vec = embs[seg_i]
        sims = [float(np.dot(vec, ctr)) for ctr in centroids]
        best_cid = int(np.argmax(sims))
        if sims[best_cid] >= assign_sim:
            seg_cluster[seg_i] = best_cid
        else:
            extra_clusters.append([seg_i])

    # 未进种子的极短句（0.28s–0.75s）：声纹信噪比低，宁缺毋滥——
    # 1) 余弦相似度达到高置信门槛（>= _SHORT_ASSIGN_SIM，默认 0.50）直接归入；
    # 2) 若紧挨前/后已标注句（<=0.35s）、云端原始标签无冲突，且与该邻居质心有中等匹配（>=0.36），则继承邻居；
    # 3) 其余拿不准的极短段留空，避免错标假说话人阻断下游语义合屏。
    for seg_i in sorted(embs):
        if seg_i in seg_cluster or any(seg_i in ec for ec in extra_clusters):
            continue
        vec = embs[seg_i]
        sims = [float(np.dot(vec, ctr)) for ctr in centroids]
        best_cid = int(np.argmax(sims))
        if sims[best_cid] >= _SHORT_ASSIGN_SIM:
            seg_cluster[seg_i] = best_cid
            continue
        cur_orig = (segs[seg_i].get("speaker") or "").strip()
        picked_nb: int | None = None
        picked_sim = 0.36
        for nb_i in (seg_i - 1, seg_i + 1):
            if not (0 <= nb_i < len(segs)) or nb_i not in seg_cluster:
                continue
            gap = (
                float(segs[seg_i]["start"]) - float(segs[nb_i]["end"])
                if nb_i < seg_i
                else float(segs[nb_i]["start"]) - float(segs[seg_i]["end"])
            )
            if gap > 0.35 or gap < -0.15:
                continue
            nb_orig = (segs[nb_i].get("speaker") or "").strip()
            if cur_orig and nb_orig and cur_orig != nb_orig:
                continue
            nb_cid = seg_cluster[nb_i]
            if nb_cid < len(centroids) and sims[nb_cid] >= picked_sim:
                picked_sim = sims[nb_cid]
                picked_nb = nb_cid
        if picked_nb is not None:
            seg_cluster[seg_i] = picked_nb

    # 给保留下来的独立孤立段分配新簇编号（仅限 >= _SOLO_NEW_CLUSTER_MIN_DUR 的长独白/客串，避免 1s 喊叫碎成几十人）
    next_cid = len(merged_main)
    for ec in extra_clusters:
        seg_i = ec[0]
        if float(segs[seg_i]["end"]) - float(segs[seg_i]["start"]) >= _SOLO_NEW_CLUSTER_MIN_DUR:
            seg_cluster[seg_i] = next_cid
            next_cid += 1

    # 4) 按首次出场时间顺序重排为 S1, S2, ...
    first_seen: dict[int, float] = {}
    for seg_i, cid in seg_cluster.items():
        t = float(segs[seg_i]["start"])
        if cid not in first_seen or t < first_seen[cid]:
            first_seen[cid] = t
    ordered = sorted(first_seen, key=lambda cid: first_seen[cid])
    cid_to_lbl = {cid: f"S{k}" for k, cid in enumerate(ordered, 1)}
    return {seg_i: cid_to_lbl[cid] for seg_i, cid in seg_cluster.items()}


def extract_speaker_centroid(
    wav_path: str | Path,
    segments: list[dict],
    speaker_label: str,
    *,
    c: dict | None = None,
    offset: float = 0.0,
    max_samples: int = 24,
) -> tuple[np.ndarray, int, float]:
    """从指定说话人的一批台词片段中提取 CAM++ 512 维单位化声纹质心。

    自动按时间均匀抽样最长/最清晰的片段（最多 max_samples 条），按片段时长加权求平均并做一次
    离群值剔除（余弦相似度 < 0.35 的串音/尖叫样本不污染质心）。
    返回 (centroid_512, used_samples, total_duration_s)。"""
    label = (speaker_label or "").strip()
    if not label:
        raise ValueError("说话人名称不能为空")
    if not wav_path or not Path(wav_path).exists():
        raise RuntimeError("找不到音频文件，无法提取声纹")

    audio, sr = _read_mono_16k(wav_path)
    if len(audio) < _WIN_LEN:
        raise RuntimeError("音频过短，无法提取声纹")

    mine: list[tuple[float, float, float]] = []
    for s in segments:
        if (s.get("speaker") or "").strip() != label:
            continue
        a_rel = max(0.0, float(s["start"]) - offset)
        b_rel = min(len(audio) / sr, max(a_rel, float(s["end"]) - offset))
        dur = b_rel - a_rel
        if dur >= _EMB_MIN_DUR:
            mine.append((a_rel, b_rel, dur))
    if not mine:
        raise ValueError(f"本集没有足够长（≥{_EMB_MIN_DUR:.2f}s）的「{label}」台词片段用于提取声纹")

    # 优先选 >= 0.6s 的清晰段，不足时补充短段；跨全片均匀抽样避免集中在同一场戏
    long_segs = [x for x in mine if x[2] >= _SEED_MIN_DUR]
    pool = long_segs if len(long_segs) >= 3 else mine
    if len(pool) > max_samples:
        # 先按时长优先保留前 2*max_samples 条，再按时间均匀抽样
        ranked = sorted(pool, key=lambda x: x[2], reverse=True)[: max_samples * 2]
        ranked.sort(key=lambda x: x[0])
        step = len(ranked) / max_samples
        pool = [ranked[min(len(ranked) - 1, int(i * step))] for i in range(max_samples)]

    sess = _load_session(c)
    vecs: list[np.ndarray] = []
    durs: list[float] = []
    for a_rel, b_rel, dur in pool:
        check_cancel()
        ia = max(0, int(a_rel * sr))
        ib = min(len(audio), int(b_rel * sr))
        if ib - ia < int(_EMB_MIN_DUR * sr):
            continue
        emb = _extract_emb(sess, audio[ia:ib])
        if emb is not None:
            vecs.append(emb)
            durs.append(min(dur, 8.0))  # 单条权重封顶 8s，避免一条超长段盖过其余段
    if not vecs:
        raise RuntimeError(f"未能从「{label}」的台词中提取到有效声纹")

    def _weighted_centroid(vs: list[np.ndarray], ws: list[float]) -> np.ndarray:
        w = np.asarray(ws, dtype=np.float32)[:, None]
        mat = np.stack(vs, axis=0)
        mean = (mat * w).sum(axis=0)
        return (mean / (float(np.linalg.norm(mean)) + 1e-9)).astype(np.float32)

    ctr = _weighted_centroid(vecs, durs)
    if len(vecs) >= 4:
        inliers = [(v, d) for v, d in zip(vecs, durs) if float(np.dot(v, ctr)) >= 0.35]
        if len(inliers) >= 2:
            vecs = [x[0] for x in inliers]
            durs = [x[1] for x in inliers]
            ctr = _weighted_centroid(vecs, durs)
    return ctr, len(vecs), round(sum(durs), 2)


def diarize_segments(
    segs: list[dict],
    wav_path: str | Path,
    *,
    c: dict | None = None,
    offset: float = 0.0,
    known_voices: list[dict] | None = None,
) -> list[dict]:
    """用本机 ONNX CAM++ 提取各段声纹并做全集说话人聚类（若已有云端说话人标签，则做跨块全局统一）。
    当传入作品声纹库 known_voices 时，将每个说话人簇质心与已知角色保守匹配，直接映射为角色真名。
    已有明确具名角色（非 S1/S2 编号，如多模态精校标出的角色名）保留原名不被覆盖。"""
    if not segs or not wav_path or not Path(wav_path).exists():
        return segs
    audio, sr = _read_mono_16k(wav_path)
    if len(audio) < _WIN_LEN:
        return segs

    try:
        sess = _load_session(c)
    except Exception as e:
        log(f"声纹分离（CAM++）不可用（{e}），已跳过")
        return segs

    embs: dict[int, np.ndarray] = {}
    for i, s in enumerate(segs):
        check_cancel()
        a_rel = max(0.0, float(s["start"]) - offset)
        b_rel = max(a_rel, float(s["end"]) - offset)
        if b_rel - a_rel < _EMB_MIN_DUR:
            continue
        ia = max(0, int(a_rel * sr))
        ib = min(len(audio), int(b_rel * sr))
        if ib - ia < int(_EMB_MIN_DUR * sr):
            continue
        emb = _extract_emb(sess, audio[ia:ib])
        if emb is not None:
            embs[i] = emb

    if not embs:
        return segs

    had_cloud = any((s.get("speaker") or "").strip() for s in segs)
    assigned = _cluster_embeddings(embs, segs)
    if not assigned:
        return segs

    # 可选：与作品级跨集声纹库保守比对，高置信度簇直接命名为角色真名
    voice_map: dict[str, tuple[str, float]] = {}
    if known_voices:
        from ..core import voices as voices_mod

        by_lbl: dict[str, list[tuple[np.ndarray, float]]] = {}
        for seg_i, lbl in assigned.items():
            if seg_i not in embs:
                continue
            dur = min(8.0, max(0.25, float(segs[seg_i]["end"]) - float(segs[seg_i]["start"])))
            by_lbl.setdefault(lbl, []).append((embs[seg_i], dur))
        centroids: dict[str, np.ndarray] = {}
        for lbl, pairs in by_lbl.items():
            mat = np.stack([p[0] for p in pairs], axis=0)
            w = np.asarray([p[1] for p in pairs], dtype=np.float32)[:, None]
            m = (mat * w).sum(axis=0)
            centroids[lbl] = (m / (float(np.linalg.norm(m)) + 1e-9)).astype(np.float32)
        voice_map = voices_mod.match_centroids(centroids, known_voices)

    out = [dict(s) for s in segs]
    named_re = lambda spk: bool(spk) and not (spk.startswith("S") and spk[1:].isdigit())
    for i, s in enumerate(out):
        cur_spk = (s.get("speaker") or "").strip()
        if named_re(cur_spk):
            # 已经由多模态精校/人工标出的具体角色名不被覆盖
            continue
        if i in assigned:
            lbl = assigned[i]
            s["speaker"] = voice_map[lbl][0] if lbl in voice_map else lbl
        elif cur_spk:
            # 未通过高置信度全局聚类的极短段/孤立段：清掉旧局部切片匿名编号 S*，避免与全局编号串台或误导下游合屏
            s.pop("speaker", None)

    n_spks = len(set(assigned.values()))
    mode_lbl = "跨块声纹统一" if had_cloud else "离线声纹分离"
    log(f"说话人{mode_lbl}（CAM++）：覆盖 {len(assigned)}/{len(out)} 段，识别出 {n_spks} 位说话人")
    if voice_map:
        pairs_s = "、".join(
            f"{lbl}→{name}({sim:.2f})"
            for lbl, (name, sim) in sorted(voice_map.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 999)
        )
        log(f"作品声纹库自动认人：匹配 {len(voice_map)}/{n_spks} 位角色（{pairs_s}）")
    return out
