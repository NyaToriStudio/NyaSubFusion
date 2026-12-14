"""本机强制对齐引擎统一入口（支持 Qwen3-ForcedAligner-0.6B 与 MMS-300M 1130 语种 CTC）。

定位：
- 解决多模态大模型（如 Gemini）听字极准、但时间轴是估算（常整体漂移或差 0.5~5 秒）的问题，
  以及云端转写漏句/官方歌曲歌词二次卡拍的问题；
- 默认（auto）对 Qwen3 原生支持的 11 种主流语言（日/中/粤/英/韩/法/德/西/意/葡/俄）优先使用
  Qwen3-ForcedAligner-0.6B ONNX（直接吃原文字、无需汉字→罗马字转换，单调有序 DP 解码，同时产出逐词时间）；
- 其余小语种或显式选 mms 时使用 MMS-300M 1130 语种 CTC Forced Aligner（拉丁音素 Viterbi 对齐）；
- 结合人声 50ms 音量包络修正两类物理边界特性：
  1) 句尾长音/拖音（如唱歌长音）：沿连续人声能量延伸到真正唱完；
  2) 句首串尾 / 句尾吸噪：切掉跨越长静音的孤立杂音峰。
- 严格只输出真实物理发声起止时间，不在此层人为加阅读缓冲（阅读缓冲统一由 render/layout.py 负责）。
"""
import json
import re
import unicodedata
import wave
from pathlib import Path

import numpy as np

from .. import lang
from ..env import check_cancel, log, progress

REPO = "onnx-community/mms-300m-1130-forced-aligner-ONNX"
MODEL_FILE = "onnx/model_int8.onnx"
VOCAB_FILE = "vocab.json"
TARGET_SR = 16000
CHUNK_SECONDS = 30
FORCED_ALIGN_V = 6  # v6：新增 Qwen3-ForcedAligner-0.6B ONNX（有序 DP + 紧窗二修 + 逐词时间），保留 MMS-300M（含静音门控/软时间带/未对齐人声孤岛吸附）可切换对照

ALIGN_ENGINES = {
    "auto": {"label": "自动（Qwen3 为主，低置信/小语种回退 MMS）", "desc": "中日英韩欧等 11 语种优先 Qwen3-ForcedAligner-0.6B（含紧窗二修与歌曲/哭喊局部 MMS-CTC 兜底），其余语种回退 MMS-300M"},
    "qwen3": {"label": "Qwen3-ForcedAligner 0.6B（纯 Qwen3）", "desc": "新一代非自回归对齐（约 913 MB），直接吃原文不转罗马字，支持 11 语种并输出逐词时间"},
    "mms": {"label": "MMS-300M CTC（轻量旧版）", "desc": "轻量拉丁音素 CTC 对齐（约 300 MB），支持 1130 语种，便于与 Qwen3 同片对照"},
}


def resolve_engine(c: dict | None = None, language: str = "") -> str:
    """根据配置与语言确定实际使用的强制对齐引擎：'qwen3' 或 'mms'。"""
    from . import qwen3_align

    req = ((c or {}).get("align_engine") or "auto").strip().lower()
    if req == "mms":
        return "mms"
    if req == "qwen3":
        return "qwen3"
    return "qwen3" if qwen3_align.supports_language(language) else "mms"

_SESSION_CACHE: dict[tuple[str, str], tuple] = {}
_MUSIC_RE = re.compile(r"^[♪♬♫♩\s]+|[♪♬♫♩\s]+$")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _load_model(c: dict | None = None):
    """下载并缓存 MMS-300M INT8 ONNX 模型与词表，返回 (InferenceSession, vocab, blank_id)。"""
    c = c or {}
    endpoint = (c.get("hf_endpoint") or "").strip() or None
    download_root = (c.get("download_root") or "").strip() or None
    key = (endpoint or "", download_root or "")
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    kw = {}
    if endpoint:
        kw["endpoint"] = endpoint
    if download_root:
        kw["cache_dir"] = download_root

    log(f"强制对齐：加载本机 ONNX 模型（{REPO}）…")
    vocab_path = hf_hub_download(REPO, VOCAB_FILE, **kw)
    model_path = hf_hub_download(REPO, MODEL_FILE, **kw)

    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    blank_id = int(vocab.get("<blank>", vocab.get("<pad>", 0)))

    from .. import gpu as gpu_mod

    # 动态长度 INT8 wav2vec2：Windows/Linux NVIDIA 走 CUDA；macOS 上 CoreML 对变长短切片每变一次长度都会
    # 重编译整张计算图（单次卡 10~60 秒），而 Apple Silicon CPU 实测 22x~30x 实时（2s 切片 0.07s），直接走 CPU。
    avail = set(ort.get_available_providers())
    if gpu_mod.ocr_ready() and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # 仅输出错误，避免无 CUDA DLL 时刷屏警告
    try:
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception as e:
        if providers[0] == "CPUExecutionProvider":
            raise
        log(f"强制对齐：GPU 加载失败（{e}），改用 CPU")
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    used = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    log(f"强制对齐：模型就绪（{used}）")
    _SESSION_CACHE[key] = (sess, vocab, blank_id)
    return sess, vocab, blank_id


def text_to_tokens(text: str, language: str, vocab: dict[str, int]) -> list[int]:
    """将任意语言的句子转为 MMS 词表对应的字符 token id 序列（拉丁字母表示）。"""
    clean = _MUSIC_RE.sub("", (text or "").strip())
    if not clean:
        return []
    # 去掉常见括注（如 [笑い] / （笑））但保留正文
    clean = re.sub(r"[（(【\[][^）)】\]]{1,12}[）)】\]]", " ", clean).strip()
    if not clean:
        return []

    code = (language or "").lower().split("-")[0]
    rom = ""
    if code == "ja" or _KANA_RE.search(clean):
        try:
            ja = lang.get("ja")
            words = ja.annotate(clean)
            rom = ja.transliterate(words)
        except Exception:
            rom = ""
    elif code == "zh" or (_CJK_RE.search(clean) and not _KANA_RE.search(clean)):
        try:
            from pypinyin import lazy_pinyin

            rom = " ".join(lazy_pinyin(clean, errors="default"))
        except Exception:
            rom = ""

    if not rom:
        rom = clean

    # NFKD 分解并去除重音变音符（兼容法/德/西/葡等拉丁语系）
    normed = "".join(
        ch for ch in unicodedata.normalize("NFKD", rom.lower())
        if not unicodedata.combining(ch)
    )
    ids: list[int] = []
    for ch in normed:
        if ch.isspace():
            continue
        if ch in vocab:
            ids.append(vocab[ch])
    # 日语单字感叹（如「ん？」「あっ」）若转写后无有效拉丁字符，兜底映射基本假名音素
    if not ids and code == "ja":
        if "ん" in clean or "ン" in clean:
            if "n" in vocab:
                ids.append(vocab["n"])
    return ids


def ctc_viterbi_align(
    log_probs: np.ndarray,
    tokens: list[int],
    blank: int = 0,
    token_bounds: list[tuple[int, int]] | None = None,
    frame_dur: float = 0.02,
    band_margin_s: float = 3.0,
    band_slope: float = 0.4,
    band_cap: float = 2.5,
    intra_blank_penalty: float = 0.0,
    seg_boundaries: set[int] | None = None,
) -> list[tuple[int, int, float]]:
    """标准 / 软时间带 CTC Viterbi 强制对齐。

    输入：
    - log_probs: shape [T, V] 的逐帧 log-softmax 声学概率；
    - tokens: 长度为 L 的字符 token id 序列；
    - blank: CTC blank token id；
    - token_bounds（可选）: 长度为 L 的列表，每项为该字符所属句子的粗估帧区间 (lo_frame, hi_frame)；
      在 [lo - band_margin, hi + band_margin] 软时间带内 0 惩罚（纯声学精卡），
      超出时间带按超出秒数施加温和线性先验惩罚（仅作用于非 blank 字符态），防止多句多米诺串位。

    返回长度为 L 的列表，每项为 (start_frame, end_frame_exclusive, avg_log_prob)。
    若帧数不足或输入为空返回空列表。
    """
    T = int(log_probs.shape[0]) if log_probs.ndim == 2 else 0
    L = len(tokens)
    if L == 0 or T == 0 or T < L:
        return []

    S = 2 * L + 1
    ext = [blank if i % 2 == 0 else tokens[i // 2] for i in range(S)]
    ext_arr = np.array(ext, dtype=np.int32)

    # 预计算软时间带边界（仅非 blank 态 1, 3, 5... 生效）
    use_band = token_bounds is not None and len(token_bounds) == L and band_slope > 0
    if use_band:
        margin_f = band_margin_s / max(1e-4, frame_dur)
        lo_arr = np.full(S, -1e9, dtype=np.float32)
        hi_arr = np.full(S, 1e9, dtype=np.float32)
        for k, (lf, hf) in enumerate(token_bounds):
            st = 2 * k + 1
            lo_arr[st] = lf - margin_f
            hi_arr[st] = hf + margin_f
        scale = np.float32(band_slope * frame_dur)
        cap = np.float32(band_cap)

    neg_inf = np.float32(-1e9)
    dp = np.full((T, S), neg_inf, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = log_probs[0, blank]
    if S > 1:
        e0 = log_probs[0, ext[1]]
        if use_band:
            over0 = max(0.0, float(lo_arr[1])) + max(0.0, float(-hi_arr[1]))
            e0 = e0 - min(float(cap), float(scale) * over0)
        dp[0, 1] = e0

    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext[s] != blank and ext[s] != ext[s - 2]:
            can_skip[s] = True

    # 可选句内空白惩罚：仅对句内 blank 态（2*k, 0 < k < L 且 k 不在句界 seg_boundaries）扣分，
    # 句与句之间的 blank 零惩罚。用于第二遍局部异常重对齐，防止单句跨数秒杂音拉长并顶飞后句。
    state_pen = None
    if intra_blank_penalty > 0.0:
        bset = seg_boundaries or set()
        state_pen = np.zeros(S, dtype=np.float32)
        for k in range(1, L):
            if k not in bset:
                state_pen[2 * k] = np.float32(intra_blank_penalty)

    idx_arr = np.arange(S, dtype=np.int32)
    for t in range(1, T):
        emit = log_probs[t, ext_arr]
        if state_pen is not None:
            emit = emit - state_pen
        if use_band:
            tf = np.float32(t)
            over = np.maximum(np.float32(0.0), lo_arr - tf) + np.maximum(np.float32(0.0), tf - hi_arr)
            emit = emit - np.minimum(cap, scale * over)
        prev = dp[t - 1]

        best = prev.copy()
        src = idx_arr.copy()

        cand1 = np.empty_like(prev)
        cand1[0] = neg_inf
        cand1[1:] = prev[:-1]
        m1 = cand1 > best
        best[m1] = cand1[m1]
        src[m1] = idx_arr[m1] - 1

        cand2 = np.full_like(prev, neg_inf)
        cand2[2:] = np.where(can_skip[2:], prev[:-2], neg_inf)
        m2 = cand2 > best
        best[m2] = cand2[m2]
        src[m2] = idx_arr[m2] - 2

        dp[t] = best + emit
        bp[t] = src

    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = int(bp[t, s])

    spans: list[tuple[int, int, float]] = []
    # 单遍扫描 path 收集每个 token 对应的帧范围（O(T + L)）
    first_f = [-1] * L
    last_f = [-1] * L
    sum_lp = [0.0] * L
    cnt_f = [0] * L
    for t, ps in enumerate(path):
        if ps % 2 == 1:
            k = ps // 2
            if first_f[k] < 0:
                first_f[k] = t
            last_f[k] = t + 1
            sum_lp[k] += float(log_probs[t, tokens[k]])
            cnt_f[k] += 1

    for k in range(L):
        if cnt_f[k] > 0:
            spans.append((first_f[k], last_f[k], sum_lp[k] / cnt_f[k]))
        else:
            spans.append((-1, -1, -99.0))
    return spans


def _read_wav_slice(wav_path: str | Path, start_s: float = 0.0, end_s: float | None = None) -> tuple[np.ndarray, int, float]:
    """读取单声道 16-bit WAV 的 [start_s, end_s] 区间并转为 float32 [-1, 1]。"""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n_channels = w.getnchannels()
        n_frames = w.getnframes()
        f0 = max(0, min(n_frames, int(round(start_s * sr))))
        f1 = n_frames if end_s is None else max(f0, min(n_frames, int(round(end_s * sr))))
        w.setpos(f0)
        raw = np.frombuffer(w.readframes(f1 - f0), dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1 and len(raw) >= n_channels:
            raw = raw.reshape(-1, n_channels).mean(axis=1)
        if sr != TARGET_SR and len(raw) > 1:
            new_len = int(round(len(raw) * TARGET_SR / sr))
            raw = np.interp(np.linspace(0, len(raw) - 1, new_len), np.arange(len(raw)), raw).astype(np.float32)
            sr = TARGET_SR
        return raw, sr, f0 / max(1, w.getframerate()) if n_frames else 0.0


def compute_emissions(
    wav_path: str | Path,
    c: dict | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    report_progress: bool = True,
) -> tuple[np.ndarray, float, float, float, dict[str, int], int]:
    """对 wav_path 的 [start_s, end_s] 做 30s 分块 ONNX 推理，返回 (log_probs, frame_dur, actual_start, dur, vocab, blank_id)。"""
    sess, vocab, blank_id = _load_model(c)
    inp_name = sess.get_inputs()[0].name
    samples, sr, actual_start = _read_wav_slice(wav_path, start_s, end_s)
    total_samples = len(samples)
    if total_samples < sr // 4:
        return np.zeros((0, len(vocab)), dtype=np.float32), 0.02, actual_start, 0.0, vocab, blank_id

    chunk_samples = sr * CHUNK_SECONDS
    emits = []
    done = 0
    if report_progress:
        progress(0, total_samples / sr, "强制对齐")
    for s0 in range(0, total_samples, chunk_samples):
        check_cancel()
        seg = samples[s0: s0 + chunk_samples]
        if len(seg) < sr // 4:
            # 末尾不足 0.25s 时右补零，避免 Conv1D 报错
            seg = np.pad(seg, (0, sr // 4 - len(seg)))
        seg = (seg - seg.mean()) / (seg.std() + np.float32(1e-7))
        logits = sess.run(None, {inp_name: seg[None, :].astype(np.float32)})[0][0]  # [T, V]
        mx = logits.max(axis=-1, keepdims=True)
        lsm = logits - mx - np.log(np.exp(logits - mx).sum(axis=-1, keepdims=True))
        emits.append(lsm.astype(np.float32))
        done = min(total_samples, s0 + chunk_samples)
        if report_progress:
            progress(done / sr, total_samples / sr, "强制对齐")

    log_probs = np.concatenate(emits, axis=0)
    dur = total_samples / sr
    frame_dur = dur / max(1, len(log_probs))
    return log_probs, frame_dur, actual_start, dur, vocab, blank_id


def refine_with_vocal_envelope(segs: list[dict], w, offset: float = 0.0) -> list[dict]:
    """用人声轨 50ms 能量包络修正 CTC 的三类物理边界问题（100% 忠实于真实声音，不加阅读缓冲）：
    1. 句首串尾裁剪：若句内前 <0.5s 有一小段声音，紧接着 >=0.55s 纯静音，后面才是主体声音 → 把起点移到静音后真正开口处；
    2. 句尾吸噪截断：若主体声音（>=0.25s）之后出现 >=0.65s 纯静音，末尾仅剩 <0.45s 孤立杂音峰 → 截断在静音前真正说完处；
    3. 长音/拖音延伸：若 CTC 给出的句尾时刻人声能量仍在持续（常见于唱歌长音/拖尾元音），沿连续人声能量向后延伸到声音真正落下（不越过下一句 - 0.05s）。
    """
    from .asr_api import HOP

    if not segs or len(w.db) < 4:
        return segs

    base_thr = max(-45.0, w.floor + 11.0)
    n_frames = len(w.db)
    out = [dict(s) for s in segs]

    for idx, s in enumerate(out):
        a_rel = max(0.0, s["start"] - offset)
        b_rel = max(a_rel, s["end"] - offset)
        if b_rel - a_rel < 0.08:
            continue
        i0, j0 = w._range(a_rel, b_rel)
        if j0 <= i0:
            continue
        seg_db = w.db[i0:j0]
        peak_db = float(np.percentile(seg_db, 90))
        seg_thr = max(base_thr, peak_db - 18.0)
        # 长音延伸阈值取 peak - 17dB（兼顾唱歌长音尾音衰减与屏蔽 -22dB 级背景混响）
        tail_thr = max(max(-42.0, w.floor + 13.0), peak_db - 17.0)

        # 找出段内连续的活跃人声区间 [(f_start, f_end)]（相对 i0）
        active = seg_db > seg_thr
        runs: list[tuple[int, int]] = []
        r_start = None
        for k, flag in enumerate(active):
            if flag and r_start is None:
                r_start = k
            elif not flag and r_start is not None:
                runs.append((r_start, k))
                r_start = None
        if r_start is not None:
            runs.append((r_start, len(active)))

        na, nb = a_rel, b_rel
        if len(runs) >= 2:
            # 1) 句首串尾裁剪：第一段很短（<0.5s），紧跟着 >=0.55s 静音，且后面主体 >=0.25s
            first_dur = (runs[0][1] - runs[0][0]) * HOP
            gap_after_first = (runs[1][0] - runs[0][1]) * HOP
            rest_active = sum((r[1] - r[0]) * HOP for r in runs[1:])
            if first_dur < 0.5 and gap_after_first >= 0.55 and rest_active >= 0.25:
                na = round((i0 + runs[1][0]) * HOP, 3)
                runs = runs[1:]

        if len(runs) >= 2:
            # 2) 句尾吸噪截断：仅截断“极短（<0.25s）且响度明显弱于主声（< peak - 12dB）”的真正尾噪；
            # 避免误伤停顿后清晰说出的短词（如「浜路…荘介…よしろ」里停顿 1.5s 后清晰说出的 0.4s「よしろ」）
            last_dur = (runs[-1][1] - runs[-1][0]) * HOP
            gap_before_last = (runs[-1][0] - runs[-2][1]) * HOP
            prev_active = sum((r[1] - r[0]) * HOP for r in runs[:-1])
            last_peak = float(np.max(seg_db[runs[-1][0]: runs[-1][1]]))
            if last_dur < 0.25 and last_peak < peak_db - 12.0 and gap_before_last >= 0.65 and prev_active >= 0.25:
                nb = round((i0 + runs[-2][1]) * HOP, 3)
                runs = runs[:-1]

        # 3) 句尾长音/拖音延伸：仅当没有刚截断过句尾噪点，且当前 nb 处人声能量仍在持续
        if nb == b_rel and runs:
            end_f = min(n_frames - 1, int(round(nb / HOP)))
            # 检查 nb 附近（前后 1 帧）是否仍有高于 tail_thr 的人声能量
            local_end_db = float(np.max(w.db[max(0, end_f - 1): min(n_frames, end_f + 2)]))
            if local_end_db > tail_thr:
                next_start_rel = (out[idx + 1]["start"] - offset - 0.05) if idx + 1 < len(out) else (n_frames * HOP)
                max_end_f = min(n_frames, int(round(min(next_start_rel, nb + 3.5) / HOP)))
                quiet_streak = 0
                last_loud_f = end_f
                for f in range(end_f, max_end_f):
                    if w.db[f] > tail_thr:
                        last_loud_f = f + 1
                        quiet_streak = 0
                    else:
                        quiet_streak += 1
                        if quiet_streak >= 2:  # 连续 >= 100ms 低于主声阈值则认为真正唱/说完
                            break
                ext_b = round(last_loud_f * HOP, 3)
                if ext_b > nb + 0.05:
                    nb = min(ext_b, round(next_start_rel, 3)) if idx + 1 < len(out) else ext_b

        if nb > na + 0.08:
            s["start"] = round(na + offset, 3)
            s["end"] = round(nb + offset, 3)

    # 保证单调不重叠：仅当后一句确实在当前句之后开始（> start + 0.15s）才裁剪，防止乱序/同时说话条目把前一句压扁成 0.08s
    for i in range(len(out) - 1):
        if out[i + 1]["start"] > out[i]["start"] + 0.15 and out[i]["end"] > out[i + 1]["start"]:
            mid = round(max(out[i]["start"] + 0.15, out[i + 1]["start"] - 0.02), 3)
            out[i]["end"] = mid
    return out


def _trim_outlier_spans(valid: list[tuple[int, int, float]], frame_dur: float, max_gap_s: float = 1.5) -> list[tuple[int, int, float]]:
    """剔除单句内跨越超长静音的孤立句首/句尾离群音素（常为边缘少量音素吸到几秒外的底噪/前奏/水声）。
    - 1.5~2.5s 空档：仅当边缘离群音素 <= 2 个且占比 <= 20% 时裁剪；
    - > 2.5s 巨大空档：允许裁剪占比 <= 25% 的边缘离群音素簇（如句首 3~5 字符吸到 8 秒前环境声）。
    这样既彻底消灭跨静音吸噪，又绝不误伤句中正常多词停顿（每段占比通常 > 30%）。"""
    if len(valid) < 4:
        return valid
    lo, hi = 0, len(valid)
    max_small = min(2, max(1, len(valid) // 5))
    max_large = max(max_small, len(valid) // 4)
    # 句首离群音素检查
    for k in range(1, max_large + 1):
        if lo + k < hi:
            gap_s = (valid[lo + k][0] - valid[lo + k - 1][1]) * frame_dur
            if (k <= max_small and gap_s > max_gap_s) or gap_s > 2.5:
                lo = lo + k
                break
    # 句尾离群音素检查
    for k in range(1, max_large + 1):
        if hi - k > lo:
            gap_s = (valid[hi - k][0] - valid[hi - k - 1][1]) * frame_dur
            if (k <= max_small and gap_s > max_gap_s) or gap_s > 2.5:
                hi = hi - k
                break
    return valid[lo:hi] if hi > lo else valid


def _span_stats(valid: list[tuple[int, int, float]], frame_dur: float) -> tuple[float, float, float]:
    """返回单个语音段的 (总时长秒, 句内最大空洞秒, 平均音素 log_prob)。"""
    if not valid:
        return 0.0, 0.0, -99.0
    dur = (valid[-1][1] - valid[0][0]) * frame_dur
    max_gap = max(((valid[k][0] - valid[k - 1][1]) * frame_dur for k in range(1, len(valid))), default=0.0)
    avg_lp = sum(sp[2] for sp in valid) / len(valid)
    return dur, max_gap, avg_lp


def _silence_threshold(w) -> float:
    p98 = float(np.percentile(w.db, 98))
    return min(max(-46.0, float(w.floor) + 9.0), p98 - 18.0)


def _apply_silence_gate(
    log_probs: np.ndarray,
    w,
    actual_start: float,
    frame_dur: float,
    blank_id: int,
    penalty: float = 3.5,
) -> np.ndarray:
    """在 CTC Viterbi 解码前，对明显无人声的静音/纯底噪帧给非 blank 字符态施加温和惩罚。
    每帧取前后 ±100ms 局部最大分贝（保护词首/词尾轻辅音与弱气声），仅对深处静音/纯音乐/环境噪区的帧生效，
    有真实人声的帧 0 惩罚，彻底杜绝 CTC 把台词瞬移停靠在无人声段。"""
    from .asr_api import HOP

    if penalty <= 0 or len(log_probs) == 0 or w is None or len(w.db) < 4:
        return log_probs
    sil_thr = _silence_threshold(w)
    T = len(log_probs)
    times = actual_start + (np.arange(T, dtype=np.float32) + np.float32(0.5)) * np.float32(frame_dur)
    hop_idx = np.clip(np.rint(times / np.float32(HOP)).astype(np.int32), 0, len(w.db) - 1)
    # ±2 hop (±100ms) 局部最大 dB，避免误伤句首/句尾轻音
    n_db = len(w.db)
    local_max = w.db[hop_idx].copy()
    for d in (-2, -1, 1, 2):
        idx = np.clip(hop_idx + d, 0, n_db - 1)
        np.maximum(local_max, w.db[idx], out=local_max)
    silent = local_max < sil_thr
    if not np.any(silent):
        return log_probs
    gated = log_probs.copy()
    pen = np.float32(penalty)
    gated[silent, :] -= pen
    gated[silent, blank_id] += pen
    return gated


def _is_stretched_seg(valid: list[tuple[int, int, float]], frame_dur: float) -> bool:
    """判断单句是否发生异常拉长（多人重叠/杂音把句尾或句首音素拽到几秒外，正常慢语速/带停顿句子不会触发）。"""
    if len(valid) < 4:
        return False
    dur, max_gap, _ = _span_stats(valid, frame_dur)
    n = len(valid)
    return (max_gap >= 2.0 and dur > max(3.0, n * 0.20)) or dur > max(6.0, n * 0.30)


def _is_crushed_seg(valid: list[tuple[int, int, float]], frame_dur: float) -> bool:
    """判断单句是否被前序串位多米诺压扁（例如 8+ 音素被挤进极短时间里，物理上不可能这么快说出）。"""
    if len(valid) < 8:
        return False
    dur, _, avg_lp = _span_stats(valid, frame_dur)
    return dur < len(valid) * 0.025 or (dur < len(valid) * 0.035 and avg_lp < -4.0)


def _is_bad_alignment(
    valid: list[tuple[int, int, float]],
    ns_rel: float,
    ne_rel: float,
    orig_s_rel: float,
    orig_e_rel: float,
    frame_dur: float,
    w=None,
) -> bool:
    """单句对齐质量拒收兜底：高置信对齐一律采纳；仅在声学得分极差且落进纯静音 / 仍严重压扁 / 跨 20 秒大跳时拒收，
    回退保留大模型原时间（避免幻觉句或强噪声段把时间轴写坏）。"""
    if not valid:
        return True
    _, _, avg_lp = _span_stats(valid, frame_dur)
    if avg_lp >= -3.5:
        return False
    if _is_crushed_seg(valid, frame_dur):
        return True
    if orig_e_rel > orig_s_rel and abs(ns_rel - orig_s_rel) > 20.0 and avg_lp < -4.0:
        return True
    if w is not None and len(w.db) >= 4:
        i0, j0 = w._range(ns_rel, ne_rel)
        if j0 > i0 and float(np.percentile(w.db[i0:j0], 90)) < _silence_threshold(w):
            return True
    return False


def _refine_anomalous_runs(
    log_probs: np.ndarray,
    f0: int,
    f1: int,
    flat_tokens: list[int],
    ranges: list[tuple[int, int, int]],
    spans: list[tuple[int, int, float]],
    blank_id: int,
    frame_dur: float,
    intra_blank_penalty: float = 0.03,
    token_bounds: list[tuple[int, int]] | None = None,
) -> tuple[list[list[tuple[int, int, float]]], int]:
    """两遍式异常隔离重对齐：
    - 第一遍正常对齐的 98%+ 句子完全不动；
    - 仅对触发异常拉长（及其紧随其后被多米诺顶挤的 1~5 句）的局部小窗口，以前后健康锚点为界，
      复用内存里的 log_probs 带句内空白惩罚重跑一次局部 Viterbi；仅当确实消除异常拉长时采纳。"""
    trimmed: list[list[tuple[int, int, float]]] = []
    for _, a_i, b_i in ranges:
        if b_i <= a_i:
            trimmed.append([])
        else:
            v = [sp for sp in spans[a_i:b_i] if sp[0] >= 0]
            trimmed.append(_trim_outlier_spans(v, frame_dur) if v else [])

    stretched = [_is_stretched_seg(v, frame_dur) or _is_crushed_seg(v, frame_dur) for v in trimmed]
    if not any(stretched):
        return trimmed, 0

    fixed_runs = 0
    m = 0
    M = len(ranges)
    while m < M:
        if not stretched[m]:
            m += 1
            continue
        a = m
        b = m
        # 向后纳入紧挨着被多米诺顶挤的后续句（最多 5 句），遇到明显隔开且健康的锚点即停
        while b + 1 < M and (b - a) < 5:
            nxt_v = trimmed[b + 1]
            cur_v = trimmed[b]
            if stretched[b + 1]:
                b += 1
                continue
            if not nxt_v or not cur_v:
                break
            gap_s = (nxt_v[0][0] - cur_v[-1][1]) * frame_dur
            nxt_dur, _, nxt_lp = _span_stats(nxt_v, frame_dur)
            crushed = nxt_dur < max(0.6, len(nxt_v) * 0.06) or nxt_lp < -4.5
            if gap_s <= 1.5 and (crushed or (b - a) < 2):
                b += 1
            else:
                break

        sub_f0 = (f0 + trimmed[a - 1][-1][1]) if (a > 0 and trimmed[a - 1]) else f0
        sub_f1 = (f0 + trimmed[b + 1][0][0]) if (b + 1 < M and trimmed[b + 1]) else f1
        df = sub_f0 - f0
        sub_len = sub_f1 - sub_f0
        sub_tokens: list[int] = []
        sub_ranges: list[tuple[int, int]] = []
        sub_bounds: set[int] = set()
        sub_tok_bounds: list[tuple[int, int]] | None = [] if token_bounds is not None else None
        for k in range(a, b + 1):
            _, a_i, b_i = ranges[k]
            s_a = len(sub_tokens)
            sub_tokens.extend(flat_tokens[a_i:b_i])
            if sub_tok_bounds is not None and token_bounds is not None:
                for lf, hf in token_bounds[a_i:b_i]:
                    nlf = max(0, min(sub_len - 1, lf - df))
                    nhf = max(nlf, min(sub_len - 1, hf - df))
                    sub_tok_bounds.append((nlf, nhf))
            s_b = len(sub_tokens)
            sub_ranges.append((s_a, s_b))
            if s_b > s_a:
                sub_bounds.add(s_b)

        if sub_tokens and sub_len >= len(sub_tokens):
            sub_spans = ctc_viterbi_align(
                log_probs[sub_f0:sub_f1],
                sub_tokens,
                blank=blank_id,
                token_bounds=sub_tok_bounds,
                frame_dur=frame_dur,
                band_margin_s=12.0,
                band_slope=0.25,
                band_cap=2.0,
                intra_blank_penalty=intra_blank_penalty,
                seg_boundaries=sub_bounds,
            )
            if sub_spans:
                cand: list[list[tuple[int, int, float]]] = []
                for s_a, s_b in sub_ranges:
                    if s_b <= s_a:
                        cand.append([])
                    else:
                        v = [(sp[0] + df, sp[1] + df, sp[2]) for sp in sub_spans[s_a:s_b] if sp[0] >= 0]
                        cand.append(_trim_outlier_spans(v, frame_dur) if v else [])
                before_durs = [_span_stats(trimmed[k], frame_dur)[0] for k in range(a, b + 1)]
                before_gaps = [_span_stats(trimmed[k], frame_dur)[1] for k in range(a, b + 1)]
                after_durs = [_span_stats(v, frame_dur)[0] for v in cand]
                after_gaps = [_span_stats(v, frame_dur)[1] for v in cand]
                before_crushed = sum(1 for k in range(a, b + 1) if _is_crushed_seg(trimmed[k], frame_dur))
                after_crushed = sum(1 for v in cand if _is_crushed_seg(v, frame_dur))
                un_crushed = after_crushed < before_crushed and not any(_is_stretched_seg(v, frame_dur) for v in cand)
                if (max(after_durs, default=0.0) < max(before_durs, default=0.0) * 0.85
                        or max(after_gaps, default=0.0) < max(before_gaps, default=0.0) - 1.0
                        or un_crushed):
                    for off_k, v in enumerate(cand):
                        if v:
                            trimmed[a + off_k] = v
                    fixed_runs += 1
        m = b + 1
    return trimmed, fixed_runs


def _group_windows(segs: list[dict], max_gap: float = 6.0, max_span: float = 120.0, max_count: int = 35) -> list[list[int]]:
    """把语音段按自然停顿与时长上限切分为对齐窗口（返回索引列表）。"""
    groups: list[list[int]] = []
    cur: list[int] = []
    for i, s in enumerate(segs):
        if cur:
            prev = segs[cur[-1]]
            first = segs[cur[0]]
            if (s["start"] - prev["end"] > max_gap
                    or s["end"] - first["start"] > max_span
                    or len(cur) >= max_count):
                groups.append(cur)
                cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def _get_text(item: dict) -> str:
    if "text" in item:
        return item["text"] or ""
    return ((item.get("orig") or {}).get("text")) or ""


def _find_vocal_islands(w, lo: float, hi: float, thr: float, min_dur: float = 0.15, merge_gap: float = 0.35) -> list[tuple[float, float]]:
    """在人声轨 [lo, hi] 区间内找出高于 thr 分贝的连续人声岛（合并 <= merge_gap 的短停顿）。"""
    from .asr_api import HOP

    i0, j0 = w._range(lo, hi)
    if j0 <= i0:
        return []
    active = w.db[i0:j0] > thr
    runs: list[tuple[int, int]] = []
    rs = None
    for k, flag in enumerate(active):
        if flag and rs is None:
            rs = k
        elif not flag and rs is not None:
            runs.append((rs, k))
            rs = None
    if rs is not None:
        runs.append((rs, len(active)))
    merged: list[tuple[float, float]] = []
    for a, b in runs:
        t0, t1 = (i0 + a) * HOP, (i0 + b) * HOP
        if merged and t0 - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], t1)
        else:
            merged.append((t0, t1))
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= min_dur]


def _repair_unaligned_segments(segs: list[dict], w, offset: float = 0.0) -> list[dict]:
    """修复被低置信拒收、回退成大模型粗估时间（timing != 'aligned'）的段落：
    1) 若与前后已对齐邻居顺序倒挂，或当前区间落在纯无人声静音区，则在前后已对齐邻居的合法空档内查找人声岛并吸附；
    2) 多岛时对长句优先挑时长足够的岛（避免吸到 0.2s 呼吸杂音）；
    3) 若整个合法空档内完全无人声且当前处于死静音，标记为 no_speech 供融合层过滤静音幻觉。"""
    if not segs or w is None or len(w.db) < 4:
        return segs
    sil_thr = _silence_threshold(w)
    voice_thr = max(-42.0, float(w.floor) + 14.0)
    out = [dict(s) for s in segs]
    n = len(out)
    for i, s in enumerate(out):
        if s.get("timing") == "aligned":
            continue
        prev_end = next((out[k]["end"] - offset for k in range(i - 1, -1, -1) if out[k].get("timing") == "aligned"), 0.0)
        next_start = next((out[k]["start"] - offset for k in range(i + 1, n) if out[k].get("timing") == "aligned"), w.duration)
        if next_start <= prev_end + 0.15:
            continue
        a_rel, b_rel = s["start"] - offset, s["end"] - offset
        out_of_order = (a_rel < prev_end - 0.2) or (b_rel > next_start + 0.2)
        i0, j0 = w._range(a_rel, b_rel)
        p90 = float(np.percentile(w.db[i0:j0], 90)) if j0 > i0 else -99.0
        in_silence = p90 < sil_thr
        if not (out_of_order or in_silence):
            continue
        lo = prev_end if out_of_order else max(prev_end, a_rel - 12.0)
        hi = next_start if out_of_order else min(next_start, b_rel + 12.0)
        islands = _find_vocal_islands(w, lo, hi, voice_thr)
        if islands:
            txt_len = len(_get_text(s).strip())
            cands = [iv for iv in islands if iv[1] - iv[0] >= 0.45] if txt_len >= 6 else []
            pool = cands or islands
            target_mid = (lo + hi) / 2.0 if out_of_order else (a_rel + b_rel) / 2.0
            best_a, best_b = min(pool, key=lambda iv: abs((iv[0] + iv[1]) / 2.0 - target_mid))
            s["start"] = round(best_a + offset, 3)
            s["end"] = round(best_b + offset, 3)
        elif out_of_order:
            dur = min(max(0.3, b_rel - a_rel), next_start - prev_end)
            mid = (prev_end + next_start) / 2.0
            na = max(prev_end, mid - dur / 2.0)
            s["start"] = round(na + offset, 3)
            s["end"] = round(min(next_start, na + dur) + offset, 3)
            if in_silence:
                s["no_speech"] = 1.0
                s["logprob"] = -5.0
        elif in_silence:
            s["no_speech"] = 1.0
            s["logprob"] = -5.0
    return out


def align_segments(
    segs: list[dict],
    wav_path: str | Path,
    language: str = "",
    c: dict | None = None,
    offset: float = 0.0,
    chunk_spans: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """对整集 ASR 段落做本机 ONNX 强制对齐（按 align_engine 分派 Qwen3-ForcedAligner-0.6B 或 MMS-300M）+ 人声包络精修。"""
    if not segs:
        return segs

    req = ((c or {}).get("align_engine") or "auto").strip().lower()
    engine = resolve_engine(c, language)
    if engine == "qwen3":
        from . import qwen3_align

        try:
            return qwen3_align.align_segments(
                segs, wav_path, language=language, c=c, offset=offset,
                chunk_spans=chunk_spans, allow_ctc_fallback=(req == "auto"),
            )
        except Exception as e:
            if req == "qwen3":
                raise
            log(f"强制对齐（Qwen3）不可用（{e}），自动回退到 MMS-300M CTC 对齐")

    return _align_segments_mms(segs, wav_path, language=language, c=c, offset=offset, chunk_spans=chunk_spans)


def _align_segments_mms(
    segs: list[dict],
    wav_path: str | Path,
    language: str = "",
    c: dict | None = None,
    offset: float = 0.0,
    chunk_spans: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """MMS-300M ONNX CTC 强制对齐 + 离群音素剔除 + 人声能量包络精修。"""
    if not segs:
        return segs

    from .asr_api import Wav

    log_probs, frame_dur, actual_start, total_dur, vocab, blank_id = compute_emissions(
        wav_path, c=c, report_progress=True
    )
    if len(log_probs) == 0:
        return segs

    w = Wav(wav_path)
    log_probs = _apply_silence_gate(log_probs, w, actual_start, frame_dur, blank_id)

    out = [dict(s) for s in segs]
    aligned_n = 0

    if chunk_spans:
        # 按上传给大模型的真实音频块 [a, b] 分组（每条 seg 带 _chunk 索引，或按中点落入对应块）
        by_chunk: dict[int, list[int]] = {}
        for i, s in enumerate(out):
            ci = s.get("_chunk")
            if ci is None or not (0 <= ci < len(chunk_spans)):
                mid = (s["start"] + s["end"]) / 2.0 - offset
                ci = min(range(len(chunk_spans)), key=lambda k: 0.0 if chunk_spans[k][0] <= mid <= chunk_spans[k][1]
                         else min(abs(mid - chunk_spans[k][0]), abs(mid - chunk_spans[k][1])))
            by_chunk.setdefault(ci, []).append(i)
        windows = [(chunk_spans[ci][0], chunk_spans[ci][1], by_chunk[ci]) for ci in sorted(by_chunk)]
    else:
        groups = _group_windows(out)
        windows = []
        for gi, g in enumerate(groups):
            min_s = min(out[i]["start"] for i in g) - offset
            max_e = max(out[i]["end"] for i in g) - offset
            lo = max(actual_start, min_s - 16.0)
            hi = min(actual_start + total_dur, max(max_e + 16.0, lo + 1.0))
            if gi + 1 < len(groups):
                next_min_s = min(out[i]["start"] for i in groups[gi + 1]) - offset
                if next_min_s > max_e + 1.0:
                    hi = min(hi, next_min_s)
            windows.append((lo, hi, g))

    prev_win_end = actual_start
    for lo_raw, hi_raw, g in windows:
        check_cancel()
        lo = max(actual_start, prev_win_end, lo_raw)
        hi = min(actual_start + total_dur, max(hi_raw, lo + 1.0))
        f0 = max(0, int((lo - actual_start) / frame_dur))
        f1 = min(len(log_probs), int((hi - actual_start) / frame_dur))
        if f1 <= f0:
            continue

        flat_tokens: list[int] = []
        ranges: list[tuple[int, int, int]] = []
        token_bounds: list[tuple[int, int]] = []
        win_len = f1 - f0
        bounds_ok = True
        for idx in g:
            toks = text_to_tokens(_get_text(out[idx]), language, vocab)
            a_i = len(flat_tokens)
            flat_tokens.extend(toks)
            ranges.append((idx, a_i, len(flat_tokens)))
            s_rel = out[idx]["start"] - offset
            e_rel = out[idx]["end"] - offset
            if e_rel <= s_rel or e_rel < lo - 30.0 or s_rel > hi + 30.0:
                bounds_ok = False
            lf = max(0, min(win_len - 1, int((s_rel - lo) / frame_dur)))
            hf = max(lf, min(win_len - 1, int((e_rel - lo) / frame_dur)))
            token_bounds.extend([(lf, hf)] * len(toks))

        if not flat_tokens or win_len < len(flat_tokens):
            continue

        active_bounds = token_bounds if bounds_ok else None
        spans = ctc_viterbi_align(
            log_probs[f0:f1],
            flat_tokens,
            blank=blank_id,
            token_bounds=active_bounds,
            frame_dur=frame_dur,
            band_margin_s=12.0,
            band_slope=0.25,
            band_cap=2.0,
        )
        if not spans:
            continue

        trimmed_list, _ = _refine_anomalous_runs(
            log_probs, f0, f1, flat_tokens, ranges, spans, blank_id, frame_dur, token_bounds=active_bounds
        )
        win_last_end = prev_win_end
        for (idx, a_i, b_i), valid in zip(ranges, trimmed_list):
            if b_i <= a_i or not valid:
                continue
            ns_rel = actual_start + (f0 + valid[0][0]) * frame_dur
            ne_rel = actual_start + (f0 + valid[-1][1]) * frame_dur
            if ne_rel <= ns_rel + 0.05:
                continue
            orig_s_rel = out[idx]["start"] - offset
            orig_e_rel = out[idx]["end"] - offset
            if _is_bad_alignment(valid, ns_rel, ne_rel, orig_s_rel, orig_e_rel, frame_dur, w=w):
                continue
            out[idx]["start"] = round(ns_rel + offset, 3)
            out[idx]["end"] = round(ne_rel + offset, 3)
            out[idx]["timing"] = "aligned"
            aligned_n += 1
            win_last_end = max(win_last_end, ne_rel)
        prev_win_end = win_last_end

    for s in out:
        s.pop("_chunk", None)
    out = _repair_unaligned_segments(out, w, offset=offset)
    out = refine_with_vocal_envelope(out, w, offset=offset)
    log(f"强制对齐完成：{aligned_n}/{len(out)} 段已卡准物理声学时间")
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
) -> int:
    """对一小段（如歌曲官方歌词、转写漏句）就地做二次声学强制对齐（自动分派 Qwen3 或 MMS）。"""
    if not items or not wav_path or not Path(wav_path).exists():
        return 0

    req = ((c or {}).get("align_engine") or "auto").strip().lower()
    engine = resolve_engine(c, language)
    if engine == "qwen3":
        from . import qwen3_align

        try:
            return qwen3_align.align_subset(
                items, wav_path, language=language, c=c, offset=offset,
                min_start_s=min_start_s, max_end_s=max_end_s, strict_bounds=strict_bounds,
                allow_ctc_fallback=(req == "auto"),
            )
        except Exception as e:
            if req == "qwen3":
                raise
            log(f"局部强制对齐（Qwen3）不可用（{e}），自动回退到 MMS-300M CTC")

    return _align_subset_mms(
        items, wav_path, language=language, c=c, offset=offset,
        min_start_s=min_start_s, max_end_s=max_end_s, strict_bounds=strict_bounds,
    )


def _align_subset_mms(
    items: list[dict],
    wav_path: str | Path,
    language: str = "",
    c: dict | None = None,
    offset: float = 0.0,
    min_start_s: float | None = None,
    max_end_s: float | None = None,
    strict_bounds: bool = False,
    refine: bool = True,
) -> int:
    """MMS-300M CTC 局部二次声学强制对齐。"""
    if not items or not wav_path or not Path(wav_path).exists():
        return 0

    from .asr_api import Wav

    if strict_bounds and min_start_s is not None and max_end_s is not None:
        min_s = max(0.0, min_start_s - offset)
        max_e = max(min_s + 0.5, max_end_s - offset)
    else:
        min_s = max(0.0, min(it["start"] for it in items) - offset - 4.0)
        if min_start_s is not None:
            min_s = max(min_s, min_start_s - offset)
        max_e = max(it["end"] for it in items) - offset + 4.0
        if max_end_s is not None:
            hi_lim = max_end_s - offset
            if min_s > hi_lim - 0.5:
                min_s = max(0.0, (min_start_s - offset) if min_start_s is not None else (hi_lim - 4.0))
            max_e = min(max_e, max(min_s + 0.5, hi_lim))
    log_probs, frame_dur, actual_start, total_dur, vocab, blank_id = compute_emissions(
        wav_path, c=c, start_s=min_s, end_s=max_e, report_progress=False
    )
    if len(log_probs) == 0:
        return 0

    flat_tokens: list[int] = []
    ranges: list[tuple[int, int, int]] = []
    for idx, it in enumerate(items):
        toks = text_to_tokens(_get_text(it), language, vocab)
        a_i = len(flat_tokens)
        flat_tokens.extend(toks)
        ranges.append((idx, a_i, len(flat_tokens)))

    if not flat_tokens or len(log_probs) < len(flat_tokens):
        return 0

    spans = ctc_viterbi_align(log_probs, flat_tokens, blank=blank_id)
    if not spans:
        return 0

    trimmed_list, _ = _refine_anomalous_runs(
        log_probs, 0, len(log_probs), flat_tokens, ranges, spans, blank_id, frame_dur
    )

    aligned_n = 0
    for (idx, a_i, b_i), valid in zip(ranges, trimmed_list):
        if b_i <= a_i or not valid:
            continue
        ns = actual_start + valid[0][0] * frame_dur + offset
        ne = actual_start + valid[-1][1] * frame_dur + offset
        min_dur = 0.015 if len(valid) <= 2 else 0.05
        if ne > ns + min_dur:
            items[idx]["start"] = round(ns, 3)
            items[idx]["end"] = round(max(ne, ns + 0.08), 3)
            items[idx]["timing"] = "aligned"
            aligned_n += 1

    if aligned_n and refine:
        w = Wav(wav_path)
        refined = refine_with_vocal_envelope(items, w, offset=offset)
        for it, ref in zip(items, refined):
            it["start"] = ref["start"]
            it["end"] = ref["end"]
        if max_end_s is not None and items[-1]["end"] > max_end_s:
            items[-1]["end"] = round(max(items[-1]["start"] + 0.2, max_end_s), 3)
    return aligned_n
