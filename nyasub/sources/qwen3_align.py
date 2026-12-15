"""本机 Qwen3-ForcedAligner-0.6B 强制对齐引擎（零 PyTorch，纯 ONNX Runtime + tokenizers）。

定位：
- 相比旧版 MMS-300M（汉字 → 读音 → 罗马字 → 拉丁字母 CTC），直接吃原语言文字（含日语汉字+假名、中文、英文等 11 语种），
  通过 Qwen3 语音底座的非自回归（NAR）槽位预测一次前向输出每词/每字的起止时间概率分布；
- 使用单调有序 DP 解码（替代官方独立 argmax + LIS 修补），显著减少零时长词（start == end）与边界倒退；
- 高置信边界采用 3 格加权质心实现亚 80ms 精度，低置信边界采用单调区间内的后验期望平滑，减少喊叫/唱歌拖音大偏移；
- 对齐结果同时回填词级时间戳（words），供后续断行、对时、换人拆分使用。
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..env import check_cancel, log, progress

REPO = "flache/Qwen3-ForcedAligner-0.6B-ONNX-INT8"
MODEL_FILE = "forced_aligner.onnx"
DATA_FILE = "forced_aligner.onnx.data"
VOCAB_FILE = "vocab.json"
MERGES_FILE = "merges.txt"
CONFIG_FILE = "config.json"

TARGET_SR = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128

AUDIO_START_ID = 151669
AUDIO_PAD_ID = 151676
AUDIO_END_ID = 151670
TIMESTAMP_ID = 151705
SLOT_SEC = 0.08
MAX_SLOTS = 5000

# 单次前向推理的窗口上限（官方最大 300s；实测保持整块 150~180s 避免把漂移切片拦腰截断引入未转写语音）
MAX_WINDOW_S = 180.0
SUB_WINDOW_S = 140.0
MAX_UNITS_PER_PASS = 450

# 异常检测与两段式救场门槛（紧窗 Qwen3 二修 + auto 模式下低置信歌曲/哭喊段局部回退 MMS-CTC）
LOW_CONF_THR = 0.18
MAX_WORD_GAP_S = 1.5
MAX_WORD_DUR_S = 1.8
SEVERE_WORD_GAP_S = 2.2
SEVERE_WORD_DUR_S = 2.5
LOCAL_RETRY_MAX_S = 60.0

SUPPORTED_LANGS = frozenset({"zh", "yue", "en", "de", "es", "fr", "it", "pt", "ru", "ko", "ja"})

# Qwen2 标准预分词正则（与上游 tokenizer.json 一致）
_QWEN2_SPLIT_RE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_MUSIC_RE = re.compile(r"^[♪♬♫♩\s]+|[♪♬♫♩\s]+$")
_BRACKET_RE = re.compile(r"[（(【\[][^）)】\]]{1,12}[）)】\]]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_SESSION_CACHE: dict[tuple[str, str], tuple] = {}


def supports_language(language: str) -> bool:
    """Qwen3-ForcedAligner-0.6B 是否原生支持该语言（空语言视为未知，默认支持以交给模型判断）。"""
    code = (language or "").strip().lower().split("-")[0]
    if not code or code == "auto":
        return True
    return code in SUPPORTED_LANGS


# ---------------- Whisper 128-mel Log-Spectrogram（纯 NumPy） ----------------


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    if np.ndim(freq) == 0:
        f = float(freq)
        return (f - f_min) / f_sp if f < min_log_hz else min_log_mel + math.log(f / min_log_hz) / logstep
    arr = np.asarray(freq, dtype=np.float64)
    out = (arr - f_min) / f_sp
    mask = arr >= min_log_hz
    out[mask] = min_log_mel + np.log(arr[mask] / min_log_hz) / logstep
    return out


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(mels, dtype=np.float64)
    out = f_min + f_sp * arr
    mask = arr >= min_log_mel
    out[mask] = min_log_hz * np.exp(logstep * (arr[mask] - min_log_mel))
    return out


@lru_cache(maxsize=1)
def _mel_filters_128() -> np.ndarray:
    """与 HuggingFace WhisperFeatureExtractor(feature_size=128) 一致的 Slaney mel 滤波器组，shape [201, 128]。"""
    n_freqs = N_FFT // 2 + 1
    fft_freqs = np.linspace(0.0, TARGET_SR / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hz_to_mel_slaney(0.0)
    mel_max = _hz_to_mel_slaney(TARGET_SR / 2.0)
    mel_pts = np.linspace(mel_min, mel_max, N_MELS + 2, dtype=np.float64)
    filter_freqs = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(filter_freqs)
    ramps = filter_freqs[None, :] - fft_freqs[:, None]  # [201, 130]

    weights = np.zeros((n_freqs, N_MELS), dtype=np.float64)
    for i in range(N_MELS):
        lower = -ramps[:, i] / max(fdiff[i], 1e-12)
        upper = ramps[:, i + 2] / max(fdiff[i + 1], 1e-12)
        weights[:, i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(filter_freqs[2:N_MELS + 2] - filter_freqs[:N_MELS], 1e-12)
    weights *= enorm[None, :]
    return weights.astype(np.float32)


@lru_cache(maxsize=1)
def _hann_400() -> np.ndarray:
    n = np.arange(N_FFT, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / N_FFT)).astype(np.float32)


def extract_log_mel(samples: np.ndarray) -> np.ndarray:
    """16 kHz 单声道 float32 波形 → Whisper 128-mel log 频谱，shape [128, n_frames]（float32）。"""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(x) < HOP_LENGTH:
        x = np.pad(x, (0, HOP_LENGTH - len(x)))
    pad = N_FFT // 2
    mode = "reflect" if len(x) > pad else "edge"
    xp = np.pad(x, (pad, pad), mode=mode)
    n_frames_raw = (len(xp) - N_FFT) // HOP_LENGTH + 1
    if n_frames_raw <= 1:
        return np.zeros((N_MELS, 1), dtype=np.float32)
    idx = np.arange(n_frames_raw, dtype=np.int64)[:, None] * HOP_LENGTH + np.arange(N_FFT, dtype=np.int64)[None, :]
    frames = xp[idx] * _hann_400()
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    # 与 WhisperFeatureExtractor 一致：去掉最后 1 帧，使 n_frames = len(samples) // 160
    power = (spec.real * spec.real + spec.imag * spec.imag)[:-1].astype(np.float32)
    mel = np.maximum(power @ _mel_filters_128(), np.float32(1e-10))
    log_spec = np.log10(mel)
    log_spec = np.maximum(log_spec, log_spec.max() - np.float32(8.0))
    log_spec = (log_spec + np.float32(4.0)) / np.float32(4.0)
    return log_spec.T.astype(np.float32)


def feat_output_len(n_frames: int) -> int:
    """与 Qwen3ASRProcessor._get_feat_extract_output_lengths 一致：mel 帧数 → 音频编码器输出 token 数。"""
    if n_frames <= 0:
        return 0
    leave = n_frames % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2) // 2 + 1 + (n_frames // 100) * 13


# ---------------- 文本切词（保持与 Qwen3-ForcedAligner 训练粒度一致） ----------------


def is_kept_char(ch: str) -> bool:
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith(("L", "N"))


def _clean_token(tok: str) -> str:
    return "".join(ch for ch in tok if is_kept_char(ch))


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _split_cjk_latin(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []

    def flush():
        if buf:
            cleaned = _clean_token("".join(buf))
            if cleaned:
                out.append(cleaned)
            buf.clear()

    for ch in text:
        if _is_cjk_char(ch):
            flush()
            out.append(ch)
        elif is_kept_char(ch):
            buf.append(ch)
        else:
            flush()
    flush()
    return out


def _segment_japanese(text: str) -> list[str]:
    """日语按短词素切分（Sudachi SplitMode.A，粒度贴近上游 nagisa；无 sudachi 时退回假名/汉字逐字）。"""
    try:
        from sudachipy import SplitMode

        from ..lang import ja as ja_mod

        toks = ja_mod._tok().tokenize(text, SplitMode.A)
        out: list[str] = []
        for m in toks:
            cleaned = _clean_token(m.surface())
            if cleaned:
                out.append(cleaned)
        if out:
            return out
    except Exception:
        pass
    # 无 sudachi 兜底：每个假名/汉字单字成单元，连续拉丁字母/数字成词
    out = []
    buf: list[str] = []
    for ch in text:
        if _is_cjk_char(ch) or _KANA_RE.match(ch):
            if buf:
                out.append("".join(buf))
                buf.clear()
            out.append(ch)
        elif is_kept_char(ch):
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf.clear()
    if buf:
        out.append("".join(buf))
    return out


def segment_units(text: str, language: str = "") -> list[str]:
    """将一句文本切分为供 Qwen3-ForcedAligner 对齐的词/字单元列表。"""
    clean = _MUSIC_RE.sub("", (text or "").strip())
    if not clean:
        return []
    clean = _BRACKET_RE.sub(" ", clean).strip()
    if not clean:
        return []

    code = (language or "").strip().lower().split("-")[0]
    if code == "ja" or _KANA_RE.search(clean):
        return _segment_japanese(clean)
    if code in ("zh", "yue") or (_CJK_RE.search(clean) and not _KANA_RE.search(clean)):
        return _split_cjk_latin(clean)

    out: list[str] = []
    for seg in clean.split():
        cleaned = _clean_token(seg)
        if cleaned:
            out.extend(_split_cjk_latin(cleaned))
    return out


# ---------------- 单调有序 DP 解码 + 亚 80ms 精修 ----------------


def decode_ordered_timestamps(
    ts_logits: np.ndarray,
    audio_dur: float,
    slot_sec: float = SLOT_SEC,
    zero_penalty: float = 1.5,
    high_conf_thr: float = 0.6,
) -> list[tuple[float, float, float]]:
    """对 2*W 个 <timestamp> 位置的原始 logits 做全局最优单调有序 DP 解码与亚 80ms 精修。

    输入：
    - ts_logits: shape [2*W, V]，第 2*i 行是第 i 个单元起点槽位 logits，第 2*i+1 行是终点槽位 logits；
    - audio_dur: 本窗音频时长（秒）；
    - slot_sec: 每槽位步长（默认 0.08s = 80ms）；
    - zero_penalty: 同一单元允许 end == start 时的温和惩罚（防止无故坍缩为零时长，同时兼容超快短音节）；
    - high_conf_thr: 高置信峰值概率门槛（≥ 则用 3 格加权质心精修，< 则用单调区间后验期望平滑）。

    返回长度为 W 的列表：[(start_s, end_s, conf), ...]，时间均在 [0, audio_dur] 内且全局单调不倒退。
    """
    M = int(ts_logits.shape[0]) if ts_logits.ndim == 2 else 0
    if M == 0 or M % 2 != 0:
        return []
    W = M // 2
    V = int(ts_logits.shape[1])
    max_slot = max(0, min(V - 1, math.ceil(max(0.0, audio_dur) / slot_sec)))
    C = max_slot + 1

    logits = np.asarray(ts_logits[:, :C], dtype=np.float32)
    mx = logits.max(axis=-1, keepdims=True)
    shifted = logits - mx
    lse = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_probs = shifted - lse
    probs = np.exp(log_probs)

    dp = np.empty((M, C), dtype=np.float32)
    bp = np.zeros((M, C), dtype=np.int32)
    dp[0] = log_probs[0]

    neg_inf = np.float32(-1e9)
    zpen = np.float32(zero_penalty)
    cols = np.arange(C, dtype=np.int32)

    for m in range(1, M):
        prev = dp[m - 1]
        # 预计算前缀最大值及其 argmax：pref_max[c] = max_{k <= c} prev[k]
        pref_max = np.maximum.accumulate(prev)
        # 严格递增更新位置得到精确的 argmax 索引
        is_new = np.empty(C, dtype=bool)
        is_new[0] = True
        if C > 1:
            is_new[1:] = prev[1:] > pref_max[:-1]
        pref_arg = np.maximum.accumulate(np.where(is_new, cols, 0))

        if m % 2 == 1:
            # 同一单元的终点：优先 strict (end >= start + 1)，允许带惩罚的 end == start
            strict_val = np.empty(C, dtype=np.float32)
            strict_arg = np.empty(C, dtype=np.int32)
            strict_val[0] = neg_inf
            strict_arg[0] = 0
            if C > 1:
                strict_val[1:] = pref_max[:-1]
                strict_arg[1:] = pref_arg[:-1]
            eq_val = prev - zpen
            use_strict = strict_val >= eq_val
            best_prev = np.where(use_strict, strict_val, eq_val)
            best_src = np.where(use_strict, strict_arg, cols)
        else:
            # 下一单元起点：单调非降 (start_next >= end_prev)
            best_prev = pref_max
            best_src = pref_arg

        dp[m] = best_prev + log_probs[m]
        bp[m] = best_src

    # 回溯最优单调槽位序列
    slots = [0] * M
    c = int(np.argmax(dp[M - 1]))
    for m in range(M - 1, -1, -1):
        slots[m] = c
        c = int(bp[m, c])

    # 亚 80ms 精修 + 低置信后验期望平滑
    refined_s = [0.0] * M
    confs = [0.0] * M
    for m in range(M):
        sc = slots[m]
        p_row = probs[m]
        peak_p = float(p_row[sc])
        confs[m] = peak_p
        if peak_p >= high_conf_thr:
            lo = max(0, sc - 1)
            hi = min(C - 1, sc + 1)
            w_slice = p_row[lo:hi + 1]
            w_sum = float(w_slice.sum())
            if w_sum > 1e-8:
                pos = float(np.dot(np.arange(lo, hi + 1, dtype=np.float32), w_slice) / w_sum)
            else:
                pos = float(sc)
        else:
            prev_s = slots[m - 1] if m > 0 else 0
            next_s = slots[m + 1] if m + 1 < M else (C - 1)
            lo = max(prev_s, sc - 10)
            hi = min(next_s, sc + 10)
            if hi < lo:
                lo, hi = sc, sc
            w_slice = p_row[lo:hi + 1]
            # 过滤掉长静音上的均匀底噪尾，仅对有意义的局部概率峰求后验期望
            keep = w_slice >= (0.05 * peak_p)
            w_eff = np.where(keep, w_slice, np.float32(0.0))
            w_sum = float(w_eff.sum())
            if w_sum > 1e-8:
                pos = float(np.dot(np.arange(lo, hi + 1, dtype=np.float32), w_eff) / w_sum)
            else:
                pos = float(sc)
        refined_s[m] = max(0.0, min(audio_dur, pos * slot_sec))

    # 强制严格单调并避免可避免的零时长
    for m in range(1, M):
        refined_s[m] = max(refined_s[m], refined_s[m - 1])

    out: list[tuple[float, float, float]] = []
    for i in range(W):
        s_t = refined_s[2 * i]
        e_t = refined_s[2 * i + 1]
        if e_t <= s_t + 1e-4:
            nxt = refined_s[2 * i + 2] if (2 * i + 2) < M else audio_dur
            room = max(0.0, nxt - s_t)
            if room >= 0.02:
                e_t = min(nxt, s_t + min(0.04, room))
                refined_s[2 * i + 1] = e_t
        conf = round(0.5 * (confs[2 * i] + confs[2 * i + 1]), 4)
        out.append((round(s_t, 3), round(max(s_t, e_t), 3), conf))
    return out


# ---------------- ONNX Runtime + tokenizers 加载与推理 ----------------


def _build_tokenizer(vocab_path: str, merges_path: str):
    """纯 tokenizers 库构造 Qwen2 ByteLevel BPE 分词器（不依赖 transformers / PyTorch）。"""
    from tokenizers import Regex, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    tok = Tokenizer(BPE(vocab=str(vocab_path), merges=str(merges_path)))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(_QWEN2_SPLIT_RE), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def _load_model(c: dict | None = None):
    """下载并缓存 Qwen3-ForcedAligner-0.6B ONNX INT8（W8A32）模型与 BPE 分词器。"""
    c = c or {}
    endpoint = (c.get("hf_endpoint") or "").strip() or None
    download_root = (c.get("download_root") or "").strip() or None
    key = (endpoint or "", download_root or "")
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    from .. import gpu as gpu_mod

    kw = {}
    if endpoint:
        kw["endpoint"] = endpoint
    if download_root:
        kw["cache_dir"] = download_root

    log(f"强制对齐（Qwen3）：加载本机 ONNX 模型（{REPO}，约 913 MB）…")
    model_path = hf_hub_download(REPO, MODEL_FILE, **kw)
    hf_hub_download(REPO, DATA_FILE, **kw)
    vocab_path = hf_hub_download(REPO, VOCAB_FILE, **kw)
    merges_path = hf_hub_download(REPO, MERGES_FILE, **kw)
    cfg_path = hf_hub_download(REPO, CONFIG_FILE, **kw)

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    ts_id = int(cfg.get("timestamp_token_id", TIMESTAMP_ID))
    slot_sec = float(cfg.get("timestamp_segment_time", 80)) / 1000.0
    tokenizer = _build_tokenizer(vocab_path, merges_path)

    # 动态 shape + opset 21 W8A32：CUDA 优先；macOS 上 CoreML 对动态 shape 每变一次长度都会重编译，
    # 因此 macOS 直接走 CPU（Apple Silicon NEON/AMX 对 W8A32 更快且稳定）；CUDA 失败自动回退 CPU。
    avail = set(ort.get_available_providers())
    if gpu_mod.ocr_ready() and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if providers[0] == "CPUExecutionProvider":
        # 多核 CPU 上 ORT 默认常保守只开半数线程；留 2 核给系统/界面，其余尽量吃满（M4 10 核实测 8 线程提速 ~19%）
        ncpu = os.cpu_count() or 4
        opts.intra_op_num_threads = min(12, max(4, ncpu - 2)) if ncpu >= 8 else ncpu
        opts.inter_op_num_threads = 1
    try:
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception as e:
        if providers[0] == "CPUExecutionProvider":
            raise
        log(f"强制对齐（Qwen3）：GPU 加载失败（{e}），改用 CPU")
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    used = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    log(f"强制对齐（Qwen3）：模型就绪（{used}）")
    _SESSION_CACHE[key] = (sess, tokenizer, ts_id, slot_sec)
    return sess, tokenizer, ts_id, slot_sec


def build_input_ids(tokenizer, units: list[str], n_audio_tokens: int, ts_id: int = TIMESTAMP_ID) -> tuple[np.ndarray, list[int]]:
    """构造 Qwen3-ForcedAligner 的 input_ids 及 2*W 个 <timestamp> 所在位置索引。"""
    ids: list[int] = [AUDIO_START_ID] + [AUDIO_PAD_ID] * n_audio_tokens + [AUDIO_END_ID]
    ts_positions: list[int] = []
    for u in units:
        u_ids = tokenizer.encode(u, add_special_tokens=False).ids
        if not u_ids:
            continue
        ids.extend(u_ids)
        ts_positions.append(len(ids))
        ids.append(ts_id)
        ts_positions.append(len(ids))
        ids.append(ts_id)
    return np.array([ids], dtype=np.int64), ts_positions


def align_window_samples(
    samples: np.ndarray,
    units: list[str],
    sess,
    tokenizer,
    ts_id: int = TIMESTAMP_ID,
    slot_sec: float = SLOT_SEC,
) -> list[tuple[float, float, float]]:
    """对单段 16 kHz float32 音频和单元列表运行一次 Qwen3-ForcedAligner 前向推理与有序 DP 解码。"""
    if not units or len(samples) < TARGET_SR // 10:
        return []

    audio_dur = len(samples) / float(TARGET_SR)
    mel = extract_log_mel(samples)  # [128, n_frames]
    n_frames = int(mel.shape[1])
    n_audio_tokens = feat_output_len(n_frames)
    if n_audio_tokens <= 0:
        return []

    # 只保留 tokenizer 能编码出至少 1 个 token 的单元，记录回映射索引
    valid_indices: list[int] = []
    valid_units: list[str] = []
    for idx, u in enumerate(units):
        if tokenizer.encode(u, add_special_tokens=False).ids:
            valid_indices.append(idx)
            valid_units.append(u)
    if not valid_units:
        return []

    input_ids, ts_positions = build_input_ids(tokenizer, valid_units, n_audio_tokens, ts_id=ts_id)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)
    input_features = mel[None, :, :].astype(np.float32)  # [1, 128, n_frames]
    feat_mask_dtype = np.int32
    try:
        for inp in sess.get_inputs():
            if inp.name == "feature_attention_mask" and "int64" in str(inp.type):
                feat_mask_dtype = np.int64
    except Exception:
        pass
    feature_attention_mask = np.ones((1, n_frames), dtype=feat_mask_dtype)

    logits = sess.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_features": input_features,
            "feature_attention_mask": feature_attention_mask,
        },
    )[0][0]  # [seq_len, V]

    ts_logits = logits[np.array(ts_positions, dtype=np.int64)]  # [2 * len(valid_units), V]
    decoded = decode_ordered_timestamps(ts_logits, audio_dur=audio_dur, slot_sec=slot_sec)

    # 填回与原始 units 等长的列表（被跳过的空编码单元借相邻单元时间）
    if len(valid_indices) == len(units):
        return decoded
    full: list[tuple[float, float, float] | None] = [None] * len(units)
    for orig_idx, span in zip(valid_indices, decoded):
        full[orig_idx] = span
    out: list[tuple[float, float, float]] = []
    for k, item in enumerate(full):
        if item is not None:
            out.append(item)
        else:
            prev = next((full[j] for j in range(k - 1, -1, -1) if full[j] is not None), None)
            nxt = next((full[j] for j in range(k + 1, len(full)) if full[j] is not None), None)
            t = prev[1] if prev else (nxt[0] if nxt else 0.0)
            out.append((t, t, 0.0))
    return out


# ---------------- 异常检测、紧窗二修与低置信 CTC 兜底 ----------------


def _word_metrics(seg: dict) -> tuple[float, float, float, int]:
    """返回单句对齐结果的 (总时长, 句内最大词间距, 单词最大时长, 总字数)。"""
    ws = seg.get("words") or []
    dur = max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
    if not ws:
        return dur, 0.0, 0.0, 0
    max_gap = max((float(ws[k + 1]["s"]) - float(ws[k]["e"]) for k in range(len(ws) - 1)), default=0.0)
    max_wdur = max((float(w["e"]) - float(w["s"]) for w in ws), default=0.0)
    n_chars = sum(len(w.get("w") or "") for w in ws)
    return dur, max_gap, max_wdur, n_chars


def _is_anomalous_seg(seg: dict) -> bool:
    """判定 Qwen3 第一遍对齐结果是否存在低置信坍缩或跨长静音词粘连。"""
    if seg.get("timing") != "aligned":
        return True
    conf = float(seg.get("align_conf", 0.0))
    if conf < LOW_CONF_THR:
        return True
    dur, max_gap, max_wdur, n_chars = _word_metrics(seg)
    if max_gap >= MAX_WORD_GAP_S or max_wdur >= MAX_WORD_DUR_S:
        return True
    if n_chars > 0 and dur > max(4.5, n_chars * 0.48) and conf < 0.45:
        return True
    return False


def _needs_ctc_fallback(seg: dict) -> bool:
    """局部紧窗二修后仍低置信（如摇滚 OP、慢速清唱、剧烈哭喊）或严重拉长时，交由 MMS-CTC 兜底。"""
    if seg.get("timing") != "aligned":
        return True
    conf = float(seg.get("align_conf", 0.0))
    if conf < LOW_CONF_THR:
        return True
    dur, max_gap, max_wdur, n_chars = _word_metrics(seg)
    if max_gap >= SEVERE_WORD_GAP_S or max_wdur >= SEVERE_WORD_DUR_S:
        return True
    if n_chars > 0 and dur > max(5.5, n_chars * 0.55) and conf < 0.35:
        return True
    return False


def _anchor_tight_bounds(
    seg: dict,
    word_confs: list[float],
    sub_lo: float,
    sub_hi: float,
    offset: float,
) -> tuple[float, float] | None:
    """对单句长静音粘连（如句尾高置信而句首 1~2 词被拉到 20 秒前静音处），
    围绕句内高置信词簇收紧局部重对齐窗口，返回 (tight_lo, tight_hi)（相对音频起点）。"""
    ws = seg.get("words") or []
    if not ws or len(ws) != len(word_confs):
        return None
    hi_idxs = [k for k, c in enumerate(word_confs) if c >= 0.35 and (ws[k]["e"] - ws[k]["s"]) < MAX_WORD_DUR_S]
    if not hi_idxs:
        return None
    i0, i1 = hi_idxs[0], hi_idxs[-1]
    c_lo = float(ws[i0]["s"]) - offset
    c_hi = float(ws[i1]["e"]) - offset
    if c_hi <= c_lo:
        return None
    pre_chars = sum(len(ws[k].get("w") or "") for k in range(0, i0))
    post_chars = sum(len(ws[k].get("w") or "") for k in range(i1 + 1, len(ws)))
    margin_pre = max(6.0, pre_chars * 1.0 + 4.0)
    margin_post = max(4.0, post_chars * 1.0 + 3.0)
    t_lo = max(sub_lo, c_lo - margin_pre)
    t_hi = min(sub_hi, c_hi + margin_post)
    if t_hi - t_lo < 0.5 or (t_hi - t_lo) >= (sub_hi - sub_lo) - 4.0:
        return None
    return t_lo, t_hi


def _build_candidate_seg(
    orig: dict,
    seg_units: list[str],
    seg_spans: list[tuple[float, float, float]],
    actual_start: float,
    offset: float,
) -> tuple[dict | None, list[float]]:
    """根据局部窗口解码出的词槽位构造候选更新段落（不修改原对象）。"""
    if not seg_spans:
        return None, []
    ns_rel = actual_start + seg_spans[0][0]
    ne_rel = actual_start + seg_spans[-1][1]
    if ne_rel <= ns_rel + 0.03:
        return None, []
    cand = dict(orig)
    cand["start"] = round(ns_rel + offset, 3)
    cand["end"] = round(ne_rel + offset, 3)
    cand["words"] = [
        {
            "w": u,
            "s": round(actual_start + sp[0] + offset, 3),
            "e": round(actual_start + sp[1] + offset, 3),
        }
        for u, sp in zip(seg_units, seg_spans)
    ]
    cand["timing"] = "aligned"
    cand["align_conf"] = round(float(np.mean([sp[2] for sp in seg_spans])), 3)
    return cand, [float(sp[2]) for sp in seg_spans]


def _run_qwen3_local(
    out: list[dict],
    idxs: list[int],
    units_by_idx: dict[int, list[str]],
    lo: float,
    hi: float,
    wav_path: str | Path,
    sess,
    tokenizer,
    ts_id: int,
    slot_sec: float,
    offset: float,
) -> dict[int, tuple[dict, list[float]]]:
    """在 [lo, hi]（相对音频起点）对指定段落跑一次局部 Qwen3 对齐，返回 {idx: (cand_seg, word_confs)}。"""
    from . import forced_align

    if hi - lo < 0.25:
        return {}
    flat_units: list[str] = []
    ranges: list[tuple[int, int, int]] = []
    for idx in idxs:
        us = units_by_idx.get(idx) or []
        a_i = len(flat_units)
        flat_units.extend(us)
        ranges.append((idx, a_i, len(flat_units)))
    if not flat_units:
        return {}
    samples, _, actual_start = forced_align._read_wav_slice(wav_path, lo, hi)
    spans = align_window_samples(samples, flat_units, sess, tokenizer, ts_id=ts_id, slot_sec=slot_sec)
    if not spans or len(spans) != len(flat_units):
        return {}
    res: dict[int, tuple[dict, list[float]]] = {}
    for idx, a_i, b_i in ranges:
        if b_i <= a_i:
            continue
        cand, wcs = _build_candidate_seg(out[idx], flat_units[a_i:b_i], spans[a_i:b_i], actual_start, offset)
        if cand is not None:
            res[idx] = (cand, wcs)
    return res


def _is_run_improved(old_segs: list[dict], new_segs: list[dict]) -> bool:
    """判定局部重对齐后的整段 run 是否确实优于旧结果。"""
    if not new_segs or len(new_segs) != len(old_segs):
        return False
    old_ok = sum(1 for s in old_segs if not _is_anomalous_seg(s))
    new_ok = sum(1 for s in new_segs if not _is_anomalous_seg(s))
    old_sev = sum(1 for s in old_segs if _needs_ctc_fallback(s))
    new_sev = sum(1 for s in new_segs if _needs_ctc_fallback(s))
    old_conf = float(np.mean([float(s.get("align_conf", 0.0)) for s in old_segs]))
    new_conf = float(np.mean([float(s.get("align_conf", 0.0)) for s in new_segs]))
    if new_ok > old_ok and new_conf >= old_conf - 0.08:
        return True
    if new_sev < old_sev and new_conf >= old_conf - 0.05:
        return True
    if new_ok == old_ok and new_sev == old_sev and new_conf > old_conf + 0.03:
        return True
    return False


def _collect_runs(flags: list[bool], out: list[dict], absorb_borderline: bool = True) -> list[tuple[int, int]]:
    """将布尔异常标记合并成连续区间 [(a, b)]；可选吸收紧邻且置信偏低的受挤压邻居。"""
    n = len(flags)
    marked = list(flags)
    if absorb_borderline:
        for i in range(n):
            if not marked[i]:
                continue
            if i > 0 and not marked[i - 1]:
                prev = out[i - 1]
                if float(prev.get("align_conf", 1.0)) < 0.28 and abs(out[i]["start"] - prev["end"]) <= 0.6:
                    marked[i - 1] = True
            if i + 1 < n and not marked[i + 1]:
                nxt = out[i + 1]
                if float(nxt.get("align_conf", 1.0)) < 0.28 and abs(nxt["start"] - out[i]["end"]) <= 0.6:
                    marked[i + 1] = True
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not marked[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and marked[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def _repair_anomalous_runs(
    out: list[dict],
    units_by_idx: dict[int, list[str]],
    word_confs: dict[int, list[float]],
    win_bounds: dict[int, tuple[float, float]],
    wav_path: str | Path,
    language: str,
    sess,
    tokenizer,
    ts_id: int,
    slot_sec: float,
    total_dur: float,
    offset: float,
    c: dict | None,
    allow_ctc_fallback: bool,
) -> tuple[int, int]:
    """两段式异常救场：
    1) Pass 2A：对长静音粘连或低置信段，在相邻健康锚点紧缩的小窗内用 Qwen3 二次局部重对齐（保留逐词时间）；
    2) Pass 2B（仅 allow_ctc_fallback=True，即 auto 模式）：对二修后仍低置信（歌曲/慢清唱/剧烈哭喊）的局部片段，
       自动回退到 MMS-300M CTC 做帧级 Viterbi 卡拍。
    返回 (qwen3_fixed_segs, ctc_fixed_segs)。"""
    from . import forced_align

    n = len(out)
    if n == 0:
        return 0, 0

    def _run_bounds(a: int, b: int, flags: list[bool]) -> tuple[float, float]:
        has_prev = a > 0 and out[a - 1].get("timing") == "aligned" and not flags[a - 1]
        has_next = (b + 1) < n and out[b + 1].get("timing") == "aligned" and not flags[b + 1]
        lo = (float(out[a - 1]["end"]) - offset) if has_prev else win_bounds.get(a, (0.0, total_dur))[0]
        hi = (float(out[b + 1]["start"]) - offset) if has_next else win_bounds.get(b, (0.0, total_dur))[1]
        lo = max(0.0, min(total_dur, lo))
        hi = max(lo, min(total_dur, hi))
        return lo, hi

    # ---- Pass 2A：局部紧窗 Qwen3 二修 ----
    anom_flags = [_is_anomalous_seg(s) for s in out]
    qwen_fixed = 0
    if any(anom_flags):
        runs = _collect_runs(anom_flags, out, absorb_borderline=True)
        for a, b in runs:
            check_cancel()
            sub_lo, sub_hi = _run_bounds(a, b, anom_flags)
            if sub_hi - sub_lo < 0.35:
                continue
            orig_lo, orig_hi = win_bounds.get(a, (0.0, total_dur))
            orig_span = max(1.0, orig_hi - orig_lo)
            idxs = list(range(a, b + 1))

            # 单句跨长静音粘连：优先围绕高置信词簇切 10~20s 极紧窗秒修
            tried_tight = False
            if a == b and (sub_hi - sub_lo) > 10.0:
                tight = _anchor_tight_bounds(out[a], word_confs.get(a) or [], sub_lo, sub_hi, offset)
                if tight is not None:
                    tried_tight = True
                    cands = _run_qwen3_local(
                        out, [a], units_by_idx, tight[0], tight[1],
                        wav_path, sess, tokenizer, ts_id, slot_sec, offset,
                    )
                    if a in cands and _is_run_improved([out[a]], [cands[a][0]]):
                        out[a], word_confs[a] = cands[a]
                        qwen_fixed += 1
                        if not _is_anomalous_seg(out[a]):
                            continue

            # 若整段局部窗足够小且比第一遍窗口明显收紧，再做一次完整局部窗 Qwen3 重跑；
            # 若 auto 模式下连续 >=3 句全员极低置信坍缩（<0.06，典型为整段慢唱/哭喊/歌曲），直接交给 Pass 2B CTC 省去无效重跑
            win_dur = sub_hi - sub_lo
            collapsed_block = (
                allow_ctc_fallback
                and len(idxs) >= 3
                and win_dur >= 25.0
                and float(np.mean([float(out[k].get("align_conf", 0.0)) for k in idxs])) < 0.06
            )
            if not collapsed_block and win_dur <= LOCAL_RETRY_MAX_S and (win_dur < orig_span * 0.85 or win_dur <= 45.0 or not tried_tight):
                cands = _run_qwen3_local(
                    out, idxs, units_by_idx, sub_lo, sub_hi,
                    wav_path, sess, tokenizer, ts_id, slot_sec, offset,
                )
                if len(cands) == len(idxs):
                    new_list = [cands[k][0] for k in idxs]
                    if _is_run_improved([out[k] for k in idxs], new_list):
                        for k in idxs:
                            out[k], word_confs[k] = cands[k]
                        qwen_fixed += len(idxs)
            elif win_dur > LOCAL_RETRY_MAX_S and not allow_ctc_fallback and len(idxs) >= 2:
                # 纯 qwen3 模式下，对超长坍缩段（如 90s OP）按单元数等比切成 ~40s 子窗分段重试
                n_parts = max(2, math.ceil(win_dur / 40.0))
                total_u = max(1, sum(len(units_by_idx.get(k) or []) for k in idxs))
                target_u = total_u / n_parts
                parts: list[list[int]] = []
                cur: list[int] = []
                acc_u = 0
                for k in idxs:
                    u = len(units_by_idx.get(k) or [])
                    if cur and acc_u >= target_u and len(parts) + 1 < n_parts:
                        parts.append(cur)
                        cur = []
                        acc_u = 0
                    cur.append(k)
                    acc_u += u
                if cur:
                    parts.append(cur)
                if len(parts) >= 2:
                    all_cands: dict[int, tuple[dict, list[float]]] = {}
                    u_done = 0
                    prev_p_end = sub_lo
                    for pi, p_idxs in enumerate(parts):
                        p_u = sum(len(units_by_idx.get(k) or []) for k in p_idxs)
                        p_lo = sub_lo if pi == 0 else max(sub_lo, prev_p_end - 2.0)
                        frac_hi = (u_done + p_u) / total_u
                        p_hi = sub_hi if pi == len(parts) - 1 else min(sub_hi, sub_lo + win_dur * frac_hi + 6.0)
                        u_done += p_u
                        if p_hi - p_lo < 0.5:
                            continue
                        pc = _run_qwen3_local(
                            out, p_idxs, units_by_idx, p_lo, p_hi,
                            wav_path, sess, tokenizer, ts_id, slot_sec, offset,
                        )
                        all_cands.update(pc)
                        if pc:
                            prev_p_end = max(float(v[0]["end"]) - offset for v in pc.values())
                    if len(all_cands) == len(idxs):
                        new_list = [all_cands[k][0] for k in idxs]
                        if _is_run_improved([out[k] for k in idxs], new_list):
                            for k in idxs:
                                out[k], word_confs[k] = all_cands[k]
                            qwen_fixed += len(idxs)

    # ---- Pass 2B：auto 模式下低置信歌曲/哭喊段局部回退 MMS-300M CTC ----
    ctc_fixed = 0
    if allow_ctc_fallback:
        ctc_flags = [_needs_ctc_fallback(s) for s in out]
        if any(ctc_flags):
            runs = _collect_runs(ctc_flags, out, absorb_borderline=True)
            ctc_warned = False
            for a, b in runs:
                check_cancel()
                sub_lo, sub_hi = _run_bounds(a, b, ctc_flags)
                if sub_hi - sub_lo < 0.35:
                    continue
                sub = [dict(out[k]) for k in range(a, b + 1)]
                try:
                    got = forced_align._align_subset_mms(
                        sub, wav_path, language=language, c=c, offset=offset,
                        min_start_s=sub_lo + offset, max_end_s=sub_hi + offset,
                        strict_bounds=True, refine=False,
                    )
                except Exception as e:
                    if not ctc_warned:
                        log(f"强制对齐（Qwen3）：低置信段回退 MMS-CTC 跳过（{e}），保留 Qwen3 结果")
                        ctc_warned = True
                    break
                if got:
                    for off_k, item in enumerate(sub):
                        if item.get("timing") == "aligned":
                            idx = a + off_k
                            out[idx]["start"] = item["start"]
                            out[idx]["end"] = item["end"]
                            out[idx]["timing"] = "aligned"
                            out[idx]["words"] = []
                            out[idx].pop("align_conf", None)
                            ctc_fixed += 1

    return qwen_fixed, ctc_fixed


# ---------------- 窗口切分与对外接口 ----------------


def _split_large_window(
    lo: float,
    hi: float,
    seg_indices: list[int],
    segs: list[dict],
    unit_counts: dict[int, int],
    offset: float,
) -> list[tuple[float, float, list[int]]]:
    """若单个对齐窗超过 MAX_WINDOW_S 或 MAX_UNITS_PER_PASS，在段边界切成若干安全子窗。"""
    total_units = sum(unit_counts.get(i, 0) for i in seg_indices)
    if (hi - lo) <= MAX_WINDOW_S and total_units <= MAX_UNITS_PER_PASS:
        return [(lo, hi, seg_indices)]
    if len(seg_indices) <= 1:
        # 单条超长字幕按音频上限截窗
        return [(lo, min(hi, lo + MAX_WINDOW_S), seg_indices)]

    # 切子窗时优先挑中段附近最宽的自然停顿处断开，避免把紧凑对话拆在漂移区中间
    sub_groups: list[list[int]] = []
    cur: list[int] = []
    cur_u = 0
    for pos_i, idx in enumerate(seg_indices):
        u = unit_counts.get(idx, 0)
        if cur:
            span = (segs[idx]["end"] - offset) - (segs[cur[0]]["start"] - offset)
            if span > SUB_WINDOW_S or (cur_u + u) > MAX_UNITS_PER_PASS:
                # 若当前组内后半段存在明显自然停顿（>=1.5s），优先在最宽停顿处断开
                best_cut = None
                best_gap = 1.5
                half = max(1, len(cur) // 2)
                for k in range(half, len(cur)):
                    g_s = (segs[cur[k]]["start"] - offset) - (segs[cur[k - 1]]["end"] - offset)
                    if g_s > best_gap:
                        best_gap = g_s
                        best_cut = k
                if best_cut is not None:
                    sub_groups.append(cur[:best_cut])
                    cur = cur[best_cut:]
                    cur_u = sum(unit_counts.get(j, 0) for j in cur)
                else:
                    sub_groups.append(cur)
                    cur = []
                    cur_u = 0
        cur.append(idx)
        cur_u += u
    if cur:
        sub_groups.append(cur)

    if len(sub_groups) == 1:
        # 即使单组时间未超限（例如大块音频含很长前奏/静音），优先按最宽静音或对半切确保窗长 ≤ MAX_WINDOW_S
        n_s = len(seg_indices)
        lo_k = max(1, n_s // 3)
        hi_k = max(lo_k + 1, (2 * n_s) // 3 + 1)
        mid = max(
            range(lo_k, min(hi_k, n_s)),
            key=lambda k: (segs[seg_indices[k]]["start"] - segs[seg_indices[k - 1]]["end"]),
            default=n_s // 2,
        )
        sub_groups = [seg_indices[:mid], seg_indices[mid:]]

    # 给子窗首尾留足 ±14s 漂移护栏（后一子窗实际起点在 align_segments 中会被 prev_win_end 锚定，不会重算重叠语音）
    windows: list[tuple[float, float, list[int]]] = []
    for k, g in enumerate(sub_groups):
        g_lo = lo if k == 0 else max(lo, min(segs[i]["start"] for i in g) - offset - 14.0)
        g_hi = hi if k == len(sub_groups) - 1 else min(hi, max(segs[i]["end"] for i in g) - offset + 14.0)
        g_hi = min(hi, max(g_hi, g_lo + 1.0))
        if (g_hi - g_lo) > MAX_WINDOW_S + 20.0:
            # 仅当单子窗仍显著超限时再按中点收敛
            mid_t = 0.5 * (min(segs[i]["start"] for i in g) + max(segs[i]["end"] for i in g)) - offset
            g_lo = max(lo, mid_t - (MAX_WINDOW_S + 10.0) * 0.5)
            g_hi = min(hi, g_lo + MAX_WINDOW_S + 10.0)
        windows.append((g_lo, g_hi, g))
    return windows


def align_segments(
    segs: list[dict],
    wav_path: str | Path,
    language: str = "",
    c: dict | None = None,
    offset: float = 0.0,
    chunk_spans: list[tuple[float, float]] | None = None,
    allow_ctc_fallback: bool = False,
) -> list[dict]:
    """用 Qwen3-ForcedAligner-0.6B 对整集语音段做强制对齐，同时生成词级时间（words）与包络精修。
    对跨长静音粘连句自动做紧窗二次重对齐；allow_ctc_fallback=True（auto 模式）时对二修后仍低置信的歌曲/哭喊段局部回退 MMS-CTC。"""
    if not segs:
        return segs

    from . import forced_align
    from .asr_api import Wav

    sess, tokenizer, ts_id, slot_sec = _load_model(c)
    w = Wav(wav_path)
    total_dur = w.duration
    if total_dur < 0.25:
        return segs

    out = [dict(s) for s in segs]
    units_by_idx: dict[int, list[str]] = {
        i: segment_units(forced_align._get_text(s), language) for i, s in enumerate(out)
    }
    unit_counts = {i: len(u) for i, u in units_by_idx.items()}

    if chunk_spans:
        by_chunk: dict[int, list[int]] = {}
        for i, s in enumerate(out):
            ci = s.get("_chunk")
            if ci is None or not (0 <= ci < len(chunk_spans)):
                mid = (s["start"] + s["end"]) / 2.0 - offset
                ci = min(
                    range(len(chunk_spans)),
                    key=lambda k: 0.0 if chunk_spans[k][0] <= mid <= chunk_spans[k][1]
                    else min(abs(mid - chunk_spans[k][0]), abs(mid - chunk_spans[k][1])),
                )
            by_chunk.setdefault(ci, []).append(i)
        raw_windows = [(chunk_spans[ci][0], chunk_spans[ci][1], by_chunk[ci]) for ci in sorted(by_chunk)]
    else:
        groups = forced_align._group_windows(out, max_gap=6.0, max_span=SUB_WINDOW_S, max_count=45)
        raw_windows = []
        for gi, g in enumerate(groups):
            min_s = min(out[i]["start"] for i in g) - offset
            max_e = max(out[i]["end"] for i in g) - offset
            lo = max(0.0, min_s - 12.0)
            hi = min(total_dur, max(max_e + 12.0, lo + 1.0))
            if gi + 1 < len(groups):
                next_min_s = min(out[i]["start"] for i in groups[gi + 1]) - offset
                if next_min_s > max_e + 1.0:
                    hi = min(hi, next_min_s)
            raw_windows.append((lo, hi, g))

    windows: list[tuple[float, float, list[int]]] = []
    for lo_r, hi_r, g in raw_windows:
        windows.extend(_split_large_window(lo_r, hi_r, g, out, unit_counts, offset))

    word_confs: dict[int, list[float]] = {}
    win_bounds: dict[int, tuple[float, float]] = {}
    prev_win_end = 0.0
    progress(0, max(1, len(windows)), "强制对齐（Qwen3）")
    for wi, (lo_raw, hi_raw, g) in enumerate(windows):
        check_cancel()
        lo = max(0.0, prev_win_end, lo_raw)
        hi = min(total_dur, max(hi_raw, lo + 0.5))
        for idx in g:
            win_bounds[idx] = (lo, hi)
        if hi - lo < 0.25:
            progress(wi + 1, len(windows), "强制对齐（Qwen3）")
            continue

        flat_units: list[str] = []
        ranges: list[tuple[int, int, int]] = []
        for idx in g:
            us = units_by_idx.get(idx) or []
            a_i = len(flat_units)
            flat_units.extend(us)
            ranges.append((idx, a_i, len(flat_units)))

        if not flat_units:
            progress(wi + 1, len(windows), "强制对齐（Qwen3）")
            continue

        samples, _, actual_start = forced_align._read_wav_slice(wav_path, lo, hi)
        spans = align_window_samples(samples, flat_units, sess, tokenizer, ts_id=ts_id, slot_sec=slot_sec)
        if not spans or len(spans) != len(flat_units):
            progress(wi + 1, len(windows), "强制对齐（Qwen3）")
            continue

        win_last_end = prev_win_end
        for idx, a_i, b_i in ranges:
            if b_i <= a_i:
                continue
            cand, wcs = _build_candidate_seg(out[idx], flat_units[a_i:b_i], spans[a_i:b_i], actual_start, offset)
            if cand is not None:
                out[idx] = cand
                word_confs[idx] = wcs
                win_last_end = max(win_last_end, actual_start + spans[b_i - 1][1])
        prev_win_end = win_last_end
        progress(wi + 1, len(windows), "强制对齐（Qwen3）")

    qwen_fixed, ctc_fixed = _repair_anomalous_runs(
        out, units_by_idx, word_confs, win_bounds, wav_path, language,
        sess, tokenizer, ts_id, slot_sec, total_dur, offset, c, allow_ctc_fallback,
    )

    for s in out:
        s.pop("_chunk", None)
    if hasattr(forced_align, "_repair_unaligned_segments"):
        out = forced_align._repair_unaligned_segments(out, w, offset=offset)
    out = forced_align.refine_with_vocal_envelope(out, w, offset=offset)
    aligned_n = sum(1 for s in out if s.get("timing") == "aligned")
    notes: list[str] = []
    if qwen_fixed:
        notes.append(f"紧窗二修 {qwen_fixed} 段")
    if ctc_fixed:
        notes.append(f"低置信段回退 MMS-CTC 兜底 {ctc_fixed} 段")
    note_s = f"（{'，'.join(notes)}）" if notes else ""
    log(f"强制对齐（Qwen3）完成：{aligned_n}/{len(out)} 段已卡准物理声学时间并补全逐词时间{note_s}")
    return out


def align_subset(
    items: list[dict],
    wav_path: str | Path,
    language: str = "",
    c: dict | None = None,
    offset: float = 0.0,
    min_start_s: float | None = None,
    max_end_s: float | None = None,
    strict_bounds: bool = False,
    allow_ctc_fallback: bool = False,
) -> int:
    """用 Qwen3-ForcedAligner-0.6B 对一小段字幕（如歌曲官方歌词、转写漏句）做局部精准强制对齐。
    strict_bounds=True 时直接以 [min_start_s, max_end_s] 作为物理音频搜索区间（忽略 items 原先可能已漂移的估时）。"""
    if not items or not wav_path or not Path(wav_path).exists():
        return 0

    from . import forced_align
    from .asr_api import Wav

    sess, tokenizer, ts_id, slot_sec = _load_model(c)
    w = Wav(wav_path)
    total_dur = w.duration
    if total_dur < 0.25:
        return 0

    if strict_bounds and min_start_s is not None and max_end_s is not None:
        min_s = max(0.0, min_start_s - offset)
        max_e = min(total_dur, max(min_s + 0.3, max_end_s - offset))
    else:
        min_s = max(0.0, min(it["start"] for it in items) - offset - 3.5)
        if min_start_s is not None:
            min_s = max(min_s, min_start_s - offset)
        max_e = min(total_dur, max(it["end"] for it in items) - offset + 3.5)
        if max_end_s is not None:
            hi_lim = min(total_dur, max_end_s - offset)
            if min_s > hi_lim - 0.3:
                min_s = max(0.0, (min_start_s - offset) if min_start_s is not None else (hi_lim - 4.0))
            max_e = min(max_e, max(min_s + 0.3, hi_lim))
    if max_e - min_s < 0.25:
        return 0

    units_by_idx = {i: segment_units(forced_align._get_text(it), language) for i, it in enumerate(items)}
    unit_counts = {i: len(u) for i, u in units_by_idx.items()}
    sub_windows = _split_large_window(min_s, max_e, list(range(len(items))), items, unit_counts, offset)

    word_confs: dict[int, list[float]] = {}
    win_bounds: dict[int, tuple[float, float]] = {}
    prev_end = min_s
    for lo_raw, hi_raw, g in sub_windows:
        check_cancel()
        lo = max(min_s, prev_end, lo_raw)
        hi = min(max_e, max(hi_raw, lo + 0.5))
        for idx in g:
            win_bounds[idx] = (lo, hi)
        flat_units: list[str] = []
        ranges: list[tuple[int, int, int]] = []
        for idx in g:
            us = units_by_idx.get(idx) or []
            a_i = len(flat_units)
            flat_units.extend(us)
            ranges.append((idx, a_i, len(flat_units)))
        if not flat_units:
            continue
        samples, _, actual_start = forced_align._read_wav_slice(wav_path, lo, hi)
        spans = align_window_samples(samples, flat_units, sess, tokenizer, ts_id=ts_id, slot_sec=slot_sec)
        if not spans or len(spans) != len(flat_units):
            continue
        win_last = prev_end
        for idx, a_i, b_i in ranges:
            if b_i <= a_i:
                continue
            cand, wcs = _build_candidate_seg(items[idx], flat_units[a_i:b_i], spans[a_i:b_i], actual_start, offset)
            if cand is not None:
                items[idx].update(cand)
                word_confs[idx] = wcs
                win_last = max(win_last, actual_start + spans[b_i - 1][1])
        prev_end = win_last

    _repair_anomalous_runs(
        items, units_by_idx, word_confs, win_bounds, wav_path, language,
        sess, tokenizer, ts_id, slot_sec, total_dur, offset, c, allow_ctc_fallback,
    )

    aligned_n = sum(1 for it in items if it.get("timing") == "aligned")
    if aligned_n:
        refined = forced_align.refine_with_vocal_envelope(items, w, offset=offset)
        for it, ref in zip(items, refined):
            it["start"] = ref["start"]
            it["end"] = ref["end"]
        if max_end_s is not None and items[-1]["end"] > max_end_s:
            items[-1]["end"] = round(max(items[-1]["start"] + 0.2, max_end_s), 3)
    return aligned_n
