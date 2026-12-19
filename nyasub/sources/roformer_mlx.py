"""Apple Silicon 原生 MLX Metal GPU 加速的 Mel-Band RoFormer 人声分离引擎（零 PyTorch）。

定位：
- 与 Windows/Linux NVIDIA 侧的 ONNX（nyatori/mel-band-roformer-vocals-onnx，融合注意力混合精度 FP16，472 MB）同源，
  权重来自同一个 KimberleyJSN/melbandroformer（Kim Vocal 2，MIT 协议）的官方 MLX bfloat16 转换
  （mlx-community/mel-roformer-kim-vocal-2-mlx，约 456 MB）；
- 纯 mlx.core + mlx.nn + NumPy 实现，不引入额外重依赖（直接复用 [mlx] 可选组已装好的 mlx）；
- 使用 mx.fast.rms_norm + mx.fast.scaled_dot_product_attention + 预计算 RoPE + mx.compile，
  实测与 ONNX FP32 波形一致度 > 50 dB SDR（相关系数 0.99999+），在 Apple Silicon 上达到近 10x 实时、
  峰值显存仅 ~1.2 GB（相比 ONNX CPU 提速约 30x，且彻底规避 CoreML 155 子图 OOM 崩溃）。
"""
from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

from ..env import log

REPO = "mlx-community/mel-roformer-kim-vocal-2-mlx"
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
MIRROR_ENDPOINT = "https://hf-mirror.com"


def available() -> bool:
    """当前环境是否为 Apple Silicon macOS 且已安装 mlx。"""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401
        import mlx.nn  # noqa: F401
        return True
    except Exception:
        return False


# ---------------- 纯 NumPy Slaney Mel 频带划分（与 bs_roformer 0.3.10 一致） ----------------


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(freq, dtype=np.float64)
    return np.where(
        arr >= min_log_hz,
        min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep,
        arr / f_sp,
    )


def _mel_to_hz_slaney(mel: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(mel, dtype=np.float64)
    return np.where(
        arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (arr - min_log_mel)),
        f_sp * arr,
    )


def mel_band_ranges(
    sample_rate: int = 44100,
    n_fft: int = 2048,
    num_bands: int = 60,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """生成每个 Mel 频带覆盖的连续 FFT 频点切片 [(f0, f1), ...] 与每个频点被覆盖次数 [n_freqs]。"""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(
        float(_hz_to_mel_slaney(0.0)),
        float(_hz_to_mel_slaney(sample_rate / 2.0)),
        num_bands + 2,
    )
    f_pts = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(f_pts)
    ramps = f_pts[:, None] - fft_freqs[None, :]
    weights = np.zeros((num_bands, n_freqs), dtype=np.float64)
    for i in range(num_bands):
        weights[i] = np.maximum(0.0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    # 与 lucidrains MelBandRoformer 一致：固定首尾覆盖 DC 与 Nyquist，确保 0..n_freqs-1 无遗漏
    weights[0, 0] = 1.0
    weights[-1, -1] = 1.0
    mask = weights > 0

    ranges: list[tuple[int, int]] = []
    for i in range(num_bands):
        idxs = np.nonzero(mask[i])[0]
        ranges.append((int(idxs[0]), int(idxs[-1]) + 1))
    counts = np.maximum(mask.sum(axis=0).astype(np.float32), 1.0)
    return ranges, counts


# ---------------- 模型下载 ----------------


def ensure_files(hf_endpoint: str = "") -> tuple[Path, Path]:
    """下载并缓存 MLX Mel-Band RoFormer 配置文件与 bfloat16 权重（约 456 MB）。"""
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
        kw = {"endpoint": cand} if cand else {}
        try:
            cfg_p = Path(hf_hub_download(REPO, CONFIG_FILE, **kw))
            w_p = Path(hf_hub_download(REPO, WEIGHTS_FILE, **kw))
            return cfg_p, w_p
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"下载 Mel-Band RoFormer（MLX）权重失败：{last_err}") from last_err


# ---------------- 纯 MLX Mel-Band RoFormer 推理器 ----------------


class RoFormerMlx:
    """与 vocals._RoFormer 保持完全一致接口的 MLX Metal GPU 分离器。"""

    def __init__(
        self,
        spec: dict | None = None,
        hf_endpoint: str = "",
        cfg_path: str | Path | None = None,
        weights_path: str | Path | None = None,
    ):
        import mlx.core as mx
        import mlx.nn as nn

        self._mx = mx
        self._nn = nn
        spec = spec or {}
        if cfg_path is None or weights_path is None:
            log(f"人声分离（Mel_Band_RoFormer，MLX）：加载本机权重（{REPO}，约 456 MB）…")
            cfg_path, weights_path = ensure_files(hf_endpoint=hf_endpoint)

        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        self.depth = int(cfg.get("depth", 6))
        self.heads = int(cfg.get("heads", 8))
        self.dim_head = int(cfg.get("dim_head", 64))
        self.num_bands = int(cfg.get("num_bands", 60))
        self.n_fft = int(cfg.get("n_fft", 2048))
        self.stft_hop = int(cfg.get("hop_length", 441))
        self.sample_rate = int(cfg.get("sample_rate", 44100))
        self.chunk = int(spec.get("chunk") or cfg.get("chunk_size", 352800))
        self.fade = int(spec.get("fade") or (self.chunk // 4))
        self.hop = self.chunk - self.fade
        self.n_freqs = self.n_fft // 2 + 1
        self.pad = self.n_fft // 2
        self.n_frames = (self.chunk + 2 * self.pad - self.n_fft) // self.stft_hop + 1
        self.on_gpu = True
        self.backend = "MLX"

        # 升余弦平顶窗分量：重叠区 cos^2 + sin^2 ≡ 1（COLA 无缝重建）
        t = np.linspace(0.0, 0.5 * np.pi, self.fade, endpoint=False, dtype=np.float32)
        self.fade_in = np.sin(t) ** 2
        self.fade_out = np.cos(t) ** 2

        # 周期 Hann 窗与 STFT 帧索引 / iSTFT 窗平方归一化因子
        n = np.arange(self.n_fft, dtype=np.float64)
        self._hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.n_fft)).astype(np.float32)
        self._stft_idx = np.arange(self.n_frames, dtype=np.int64)[:, None] * self.stft_hop + np.arange(self.n_fft, dtype=np.int64)[None, :]
        out_len = (self.n_frames - 1) * self.stft_hop + self.n_fft
        wsq = np.zeros(out_len, dtype=np.float32)
        hann_sq = self._hann * self._hann
        for ti in range(self.n_frames):
            s0 = ti * self.stft_hop
            wsq[s0:s0 + self.n_fft] += hann_sq
        self._istft_wsq = np.maximum(wsq, 1e-8)

        self._band_ranges, counts_np = mel_band_ranges(self.sample_rate, self.n_fft, self.num_bands)
        self._num_bands_per_freq = mx.array(counts_np)

        # 加载 bfloat16 权重并预转置所有 2D 线性权重 + 预计算 Time/Freq 旋转位置编码
        raw_w = mx.load(str(weights_path))
        self._w = {k: (v.T if k.endswith(".weight") and v.ndim == 2 else v) for k, v in raw_w.items()}
        self._dtype = self._w["band_split.to_features.0.1.weight"].dtype
        self._rope: dict[tuple[int, int], tuple] = {}
        for d in range(self.depth):
            for sub, seq_len in ((0, self.n_frames), (1, self.num_bands)):
                freqs = raw_w[f"layers.{d}.{sub}.layers.0.0.rotary_embed.freqs"].astype(mx.float32)
                ang = mx.arange(seq_len, dtype=mx.float32)[:, None] * freqs[None, :]
                cos = mx.cos(ang).astype(self._dtype)[None, None, :, :]
                sin = mx.sin(ang).astype(self._dtype)[None, None, :, :]
                self._rope[(d, sub)] = (cos, sin)
        mx.eval(self._w, self._rope, self._num_bands_per_freq)

        self._forward = self._build_forward()
        self._calls = 0

    def _build_forward(self):
        mx = self._mx
        nn = self._nn
        w = self._w
        rope = self._rope
        band_ranges = self._band_ranges
        num_bands_per_freq = self._num_bands_per_freq
        depth = self.depth
        heads = self.heads
        dim_head = self.dim_head
        inner_dim = heads * dim_head
        scale = float(dim_head) ** -0.5
        n_freqs = self.n_freqs

        def _apply_rotary(x, cos, sin):
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            return mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).reshape(x.shape)

        def _forward_core(feat):
            # feat: [T, n_freqs, 4] (bfloat16)
            T = feat.shape[0]
            bands = []
            for i, (f0, f1) in enumerate(band_ranges):
                sub = feat[:, f0:f1, :].reshape(T, -1)
                h = mx.fast.rms_norm(sub, w[f"band_split.to_features.{i}.0.gamma"], 1e-12)
                h = h @ w[f"band_split.to_features.{i}.1.weight"] + w[f"band_split.to_features.{i}.1.bias"]
                bands.append(h)
            x = mx.stack(bands, axis=1)  # [T, num_bands, dim]

            for d in range(depth):
                for sub, is_time in ((0, True), (1, False)):
                    if is_time:
                        x = x.transpose(1, 0, 2)  # [num_bands, T, dim]
                    ap = f"layers.{d}.{sub}.layers.0.0"
                    h = mx.fast.rms_norm(x, w[f"{ap}.norm.gamma"], 1e-12)
                    B, L, _ = h.shape
                    q = (h @ w[f"{ap}.to_q.weight"]).reshape(B, L, heads, dim_head).transpose(0, 2, 1, 3)
                    k = (h @ w[f"{ap}.to_k.weight"]).reshape(B, L, heads, dim_head).transpose(0, 2, 1, 3)
                    v = (h @ w[f"{ap}.to_v.weight"]).reshape(B, L, heads, dim_head).transpose(0, 2, 1, 3)
                    cos, sin = rope[(d, sub)]
                    q = _apply_rotary(q, cos, sin)
                    k = _apply_rotary(k, cos, sin)
                    attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                    gates = mx.sigmoid(h @ w[f"{ap}.to_gates.weight"] + w[f"{ap}.to_gates.bias"])
                    attn = (attn.transpose(0, 2, 1, 3) * gates[..., None]).reshape(B, L, inner_dim)
                    x = x + (attn @ w[f"{ap}.to_out.0.weight"])

                    fp = f"layers.{d}.{sub}.layers.0.1"
                    h = mx.fast.rms_norm(x, w[f"{fp}.net.0.gamma"], 1e-12)
                    h = nn.gelu(h @ w[f"{fp}.net.1.weight"] + w[f"{fp}.net.1.bias"])
                    h = h @ w[f"{fp}.net.4.weight"] + w[f"{fp}.net.4.bias"]
                    x = mx.fast.rms_norm(x + h, w[f"layers.{d}.{sub}.norm.gamma"], 1e-12)
                    if is_time:
                        x = x.transpose(1, 0, 2)

            acc = mx.zeros((T, n_freqs, 4), dtype=mx.float32)
            for i, (f0, f1) in enumerate(band_ranges):
                h = x[:, i, :]
                p = f"mask_estimators.0.to_freqs.{i}.0"
                h = mx.tanh(h @ w[f"{p}.0.weight"] + w[f"{p}.0.bias"])
                h = mx.tanh(h @ w[f"{p}.2.weight"] + w[f"{p}.2.bias"])
                h = h @ w[f"{p}.4.weight"] + w[f"{p}.4.bias"]
                a, b = mx.split(h, 2, axis=-1)
                m_i = (a * mx.sigmoid(b)).astype(mx.float32).reshape(T, f1 - f0, 4)
                acc = acc.at[:, f0:f1, :].add(m_i)
            return acc / num_bands_per_freq[None, :, None]

        try:
            return mx.compile(_forward_core)
        except Exception:
            return _forward_core

    def window(self, is_first: bool, is_last: bool) -> np.ndarray:
        win = np.ones(self.chunk, dtype=np.float32)
        if not is_first:
            win[:self.fade] = self.fade_in
        if not is_last:
            win[self.chunk - self.fade:] = self.fade_out
        return win

    def run(self, x: np.ndarray) -> np.ndarray:
        """x：[2, chunk] float32 混音 → [2, chunk] float32 人声。"""
        mx = self._mx
        xp = np.pad(x.astype(np.float32, copy=False), ((0, 0), (self.pad, self.pad)), mode="reflect")
        frames = xp[:, self._stft_idx] * self._hann  # [2, T, n_fft]
        spec = np.fft.rfft(frames, axis=-1).transpose(0, 2, 1)  # [2, n_freqs, T] complex

        feat_np = np.stack(
            [spec[0].real, spec[0].imag, spec[1].real, spec[1].imag], axis=-1
        ).transpose(1, 0, 2).astype(np.float32)  # [T, n_freqs, 4]
        feat_mx = mx.array(feat_np).astype(self._dtype)
        mask_mx = self._forward(feat_mx)
        mx.eval(mask_mx)
        m_np = np.array(mask_mx, dtype=np.float32)

        m_c0 = m_np[:, :, 0].T + 1j * m_np[:, :, 1].T
        m_c1 = m_np[:, :, 2].T + 1j * m_np[:, :, 3].T
        out_spec = np.stack([spec[0] * m_c0, spec[1] * m_c1], axis=0)  # [2, n_freqs, T]

        frames_out = np.fft.irfft(out_spec.transpose(0, 2, 1), n=self.n_fft, axis=-1) * self._hann
        out_len = (self.n_frames - 1) * self.stft_hop + self.n_fft
        y = np.zeros((2, out_len), dtype=np.float32)
        for ti in range(self.n_frames):
            s0 = ti * self.stft_hop
            y[:, s0:s0 + self.n_fft] += frames_out[:, ti]
        y /= self._istft_wsq

        self._calls += 1
        if self._calls % 24 == 0:
            try:
                mx.clear_cache()
            except Exception:
                pass
        return y[:, self.pad:self.pad + self.chunk]
