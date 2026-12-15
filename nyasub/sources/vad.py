"""轻量纯 ONNX Silero VAD（约 1.2 MB，零 PyTorch）：用于人声空窗漏句召回的二次门控。

定位：
- STFT 语音带能量检测（180–4000 Hz）能过滤低频鼓点与高频镲片，但对落入语音带内的纯器乐独奏
  （小提琴、木吉他、萨克斯等）仍可能误触发空窗召回；
- 叠加 Silero VAD ONNX 逐帧（32ms）人声概率门控后，纯器乐独奏通常 < 0.06，而真实对白、低语、
  哭喊、歌声通常 > 0.20；对极强人声能量的歌唱/嘶吼保留适度宽容阈值，避免误杀真漏句；
- 优先直接复用 faster-whisper 已随包携带的 silero_vad_v6.onnx（1.24 MB，无需额外下载、离线可用）；
  若未安装 faster-whisper，则按需从 Hugging Face / 镜像下载兼容 ONNX 模型（支持 v5/v6 双签名）。
"""
from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np

from ..env import log

TARGET_SR = 16000
FRAME_SAMPLES = 512      # 32 ms @ 16 kHz
CONTEXT_SAMPLES = 64     # Silero VAD v5/v6 帧前上下文长度
HOP_SEC = FRAME_SAMPLES / TARGET_SR

HF_REPO = "onnx-community/silero-vad"
HF_FILE = "onnx/model.onnx"
MIRROR_ENDPOINT = "https://hf-mirror.com"

_SESSION_CACHE: dict[str, tuple] = {}


def bundled_model_path() -> Path | None:
    """若环境已安装 faster_whisper 且携带 silero_vad_v6.onnx，返回其路径。"""
    try:
        import faster_whisper

        p = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
        if p.is_file() and p.stat().st_size > 100_000:
            return p
    except Exception:
        pass
    return None


def model_info(download_root: str = "") -> dict:
    """无网络检查本地 Silero VAD 模型状态（供本地模型管理页使用）。"""
    bp = bundled_model_path()
    if bp is not None:
        return {
            "installed": True,
            "bundled": True,
            "path": str(bp),
            "size_bytes": bp.stat().st_size,
        }
    try:
        from huggingface_hub import try_to_load_from_cache

        kw = {"cache_dir": download_root} if download_root else {}
        cached = try_to_load_from_cache(HF_REPO, HF_FILE, **kw)
        if isinstance(cached, str) and Path(cached).is_file():
            p = Path(cached)
            return {
                "installed": True,
                "bundled": False,
                "path": str(p),
                "size_bytes": p.stat().st_size,
            }
    except Exception:
        pass
    return {"installed": False, "bundled": False, "path": "", "size_bytes": 0}


def ensure_model(hf_endpoint: str = "", download_root: str = "") -> Path:
    """优先返回内置模型路径；缺失时自动从 Hugging Face / 镜像下载。"""
    bp = bundled_model_path()
    if bp is not None:
        return bp

    from huggingface_hub import hf_hub_download

    endpoints: list[str | None] = []
    ep = (hf_endpoint or "").strip().rstrip("/")
    if ep:
        endpoints.append(ep)
    endpoints.append(None)
    if MIRROR_ENDPOINT not in endpoints:
        endpoints.append(MIRROR_ENDPOINT)

    last_err: Exception | None = None
    for cand in endpoints:
        kw: dict = {}
        if cand:
            kw["endpoint"] = cand
        if download_root:
            kw["cache_dir"] = download_root
        try:
            return Path(hf_hub_download(HF_REPO, HF_FILE, **kw))
        except Exception as e:
            last_err = e
    raise RuntimeError(f"下载 Silero VAD ONNX 模型失败：{last_err}") from last_err


def _load_session(c: dict | None = None):
    c = c or {}
    endpoint = (c.get("hf_endpoint") or "").strip()
    download_root = (c.get("download_root") or "").strip()
    path = ensure_model(hf_endpoint=endpoint, download_root=download_root)
    key = str(path)
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = min(2, os.cpu_count() or 1)
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    sess = ort.InferenceSession(key, providers=["CPUExecutionProvider"], sess_options=opts)
    in_names = {i.name for i in sess.get_inputs()}
    if "h" in in_names and "c" in in_names:
        mode = "v6_batched"
    elif "state" in in_names:
        mode = "v5_state"
    else:
        raise RuntimeError(f"不支持的 Silero VAD ONNX 输入签名：{sorted(in_names)}")
    _SESSION_CACHE[key] = (sess, mode)
    return sess, mode


def _read_mono_16k(wav_path) -> np.ndarray:
    """读取 16-bit PCM WAV 为单声道 16kHz float32 数组（纯 NumPy）。"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2 or n == 0:
        return np.zeros(0, dtype=np.float32)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != TARGET_SR and len(x) > 1:
        new_len = max(1, int(round(len(x) * TARGET_SR / sr)))
        xp = np.linspace(0.0, 1.0, len(x), endpoint=False, dtype=np.float64)
        xq = np.linspace(0.0, 1.0, new_len, endpoint=False, dtype=np.float64)
        x = np.interp(xq, xp, x).astype(np.float32)
    return x


def speech_probs(audio_16k: np.ndarray, *, c: dict | None = None) -> np.ndarray:
    """对 16kHz 单声道 float32 音频计算每 32ms（512 采样点）的 Silero VAD 人声概率序列。"""
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32)
    rem = len(x) % FRAME_SAMPLES
    if rem:
        x = np.pad(x, (0, FRAME_SAMPLES - rem))

    sess, mode = _load_session(c)
    if mode == "v6_batched":
        batched = x.reshape(-1, FRAME_SAMPLES)
        context = batched[:, -CONTEXT_SAMPLES:].copy()
        context[-1] = 0.0
        context = np.roll(context, 1, axis=0)
        inp = np.concatenate([context, batched], axis=1).astype(np.float32)
        h = np.zeros((1, 1, 128), dtype=np.float32)
        cs = np.zeros((1, 1, 128), dtype=np.float32)
        outs: list[np.ndarray] = []
        batch_sz = 10000
        for i in range(0, len(inp), batch_sz):
            out, h, cs = sess.run(None, {"input": inp[i:i + batch_sz], "h": h, "c": cs})
            outs.append(np.asarray(out, dtype=np.float32).reshape(-1))
        return np.concatenate(outs, axis=0) if outs else np.zeros(0, dtype=np.float32)

    # v5_state：逐帧递推（兼容 onnx-community/silero-vad）
    frames = x.reshape(-1, FRAME_SAMPLES)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_arr = np.array(TARGET_SR, dtype=np.int64)
    ctx = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
    probs = np.empty(len(frames), dtype=np.float32)
    for i, fr in enumerate(frames):
        chunk = np.concatenate([ctx, fr[None, :]], axis=1).astype(np.float32)
        out, state = sess.run(None, {"input": chunk, "state": state, "sr": sr_arr})
        probs[i] = float(np.asarray(out).reshape(-1)[0])
        ctx = fr[None, -CONTEXT_SAMPLES:]
    return probs


def speech_probs_wav(wav_path, *, c: dict | None = None) -> tuple[np.ndarray, float]:
    """读取 WAV 并返回 (每帧人声概率, 帧步长秒数 0.032)。"""
    x = _read_mono_16k(wav_path)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32), HOP_SEC
    try:
        return speech_probs(x, c=c), HOP_SEC
    except Exception as e:
        log(f"Silero VAD 运行失败，回退纯频谱检测：{e}")
        return np.zeros(0, dtype=np.float32), HOP_SEC


def window_speech_score(probs: np.ndarray, hop_s: float, t0: float, t1: float, pad_s: float = 0.064) -> tuple[float, float]:
    """统计 [t0 - pad_s, t1 + pad_s] 区间内 Silero VAD 概率的 (持续峰值, 90 分位值)。
    持续峰值在窗内 >=4 帧（>=128ms）时取第 2 高帧（>=64ms 活跃），避免单帧 32ms 器乐拨弦/起音瞬态误触发。"""
    if len(probs) == 0 or hop_s <= 0:
        return 0.0, 0.0
    i0 = max(0, int((t0 - pad_s) / hop_s))
    i1 = min(len(probs), int((t1 + pad_s) / hop_s) + 1)
    if i1 <= i0:
        return 0.0, 0.0
    sl = probs[i0:i1]
    peak = float(np.partition(sl, -2)[-2]) if len(sl) >= 4 else float(sl.max())
    return peak, float(np.percentile(sl, 90))
