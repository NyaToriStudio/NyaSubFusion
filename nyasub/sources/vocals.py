"""人声分离（支持 MDX-Net Kim_Vocal_2 与高精 Mel-Band RoFormer，均为纯 ONNX）：把背景音乐、音效去掉，只留人声。

动画、综艺这类背景音乐很响的节目，直接识别时人声检测会把音乐当成说话、或者漏掉压在音乐下的台词，
时间也会被拉到音乐开头；片头片尾曲基本识别不出来。分离后这些都会好很多。

可选模型：
- kim_vocal_2（默认，MDX-Net，约 64 MB）：轻量快速，常规对话分离足够；
- mel_band_roformer（高精，KimberleyJSN Mel-Band RoFormer ONNX 融合注意力 + 混合精度 FP16，约 472 MB，MIT）：
  MUSDB18HQ SDR 10.98 级别，对重交响/摇滚/鼓点/OP·ED 歌曲和激烈哭喊的剥离更干净、误削更少。

- 模型首次用时下载到 <用户数据目录>/models/；有 CUDA（Windows/Linux）或 CoreML（macOS）自动硬件加速，否则用 CPU。
- 边解码边分离边写出（ffmpeg 管道进、管道出），一小时的节目内存也不会涨。
"""
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from .. import env
from ..env import check_cancel, log, progress

MODELS = {
    "kim_vocal_2": {
        "id": "kim_vocal_2",
        "name": "Kim_Vocal_2",
        "label": "Kim_Vocal_2（轻量快速 · 64 MB）",
        "desc": "MDX-Net 轻量人声分离，速度快，适合常规节目",
        "kind": "mdx",
        "size": 66759214,
        "urls": [
            "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
            "https://hf-mirror.com/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx",
            "https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx",
        ],
        "n_fft": 7680,
        "hop": 1024,
        "dim_f": 3072,
        "dim_t": 256,
        "compensate": 1.009,
    },
    "mel_band_roformer": {
        "id": "mel_band_roformer",
        "name": "Mel_Band_RoFormer",
        "label": "Mel-Band RoFormer（高精 · CUDA / MLX）",
        "desc": "新一代高精人声分离（MIT），重背景音乐、歌曲与哭喊剥离极干净（macOS 自动走 MLX Metal ~456 MB，Windows/Linux 走融合注意力 FP16 ONNX ~472 MB）",
        "kind": "roformer",
        "size": 494813618,
        "hf_repo": "nyatori/mel-band-roformer-vocals-onnx",
        "hf_file": "melband_roformer_vocals_fp16_fused.onnx",
        "urls": [
            "https://hf-mirror.com/nyatori/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals_fp16_fused.onnx",
            "https://huggingface.co/nyatori/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals_fp16_fused.onnx",
            "https://github.com/NyaToriStudio/NyaSubFusion/releases/download/models-v1/melband_roformer_vocals_fp16_fused.onnx",
        ],
        "chunk": 352800,   # 8.0s @ 44100 Hz（固定静态输入形状，CoreML / CUDA 编译一次复用）
        "fade": 88200,     # 2.0s 升余弦交叉淡化（COLA 完美重建，步长 6.0s）
    },
}

# 兼容既有代码与单测对 vocals.MODEL 的直接引用（默认 Kim_Vocal_2）
MODEL = MODELS["kim_vocal_2"]
RATE = 44100


def model_spec(model_id: str | None = None) -> dict:
    """按模型 id 或显示名解析人声分离模型规格，未知时回退 Kim_Vocal_2。"""
    key = (model_id or "kim_vocal_2").strip().lower()
    if key in MODELS:
        return MODELS[key]
    for spec in MODELS.values():
        if spec["name"].lower() == key:
            return spec
    return MODELS["kim_vocal_2"]


def model_path(model_id: str | None = None) -> Path:
    spec = model_spec(model_id)
    return env.home() / "models" / f"{spec['name']}.onnx"


def _candidate_urls(spec: dict, hf_endpoint: str = "") -> list[str]:
    urls = list(spec["urls"])
    ep = (hf_endpoint or "").strip().rstrip("/")
    if ep and spec.get("hf_repo") and spec.get("hf_file"):
        custom = f"{ep}/{spec['hf_repo']}/resolve/main/{spec['hf_file']}"
        if custom not in urls:
            urls.insert(0, custom)
    return urls


def ensure_model(model_id: str | None = None, hf_endpoint: str = "") -> Path:
    """模型不在就下载（依次试配置镜像、GitHub 与 Hugging Face）。"""
    spec = model_spec(model_id)
    path = model_path(spec["id"])
    expected_size = spec["size"]
    if path.exists() and path.stat().st_size == expected_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    err = None
    mb_total = max(1, expected_size >> 20)
    for url in _candidate_urls(spec, hf_endpoint):
        try:
            log(f"首次使用人声分离（{spec['name']}），正在下载模型（约 {mb_total} MB）：{url.split('/')[2]}")
            req = urllib.request.Request(url, headers={"User-Agent": "nyasub"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                done, step = 0, 0
                while True:
                    check_cancel()
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
                    done += len(buf)
                    if mb_total >= 200 and (done // (100 << 20)) > step:
                        step = done // (100 << 20)
                        log(f"  下载 {done >> 20} / {mb_total} MB")
            if tmp.stat().st_size != expected_size:
                raise RuntimeError(f"文件大小不对（{tmp.stat().st_size} != {expected_size}）")
            tmp.replace(path)
            return path
        except env.Cancelled:
            tmp.unlink(missing_ok=True)
            raise
        except Exception as e:
            err = e
            log(f"  下载失败（{str(e)[:80]}），换下一个地址")
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"下载人声分离模型（{spec['name']}）失败：{err}")


def _make_ort_session(path, gpu: bool = False, allow_coreml: bool = True, enable_mem_pattern: bool = True):
    import onnxruntime as ort

    from .. import gpu as gpu_mod

    providers = gpu_mod.ort_providers(gpu)
    if not allow_coreml:
        providers = [p for p in providers if p != "CoreMLExecutionProvider"] or ["CPUExecutionProvider"]
    if providers and providers[0] == "CUDAExecutionProvider":
        providers = [("CUDAExecutionProvider", dict(gpu_mod.CUDA_EP_OPTIONS)), *providers[1:]]
    elif providers and providers[0] == "CoreMLExecutionProvider":
        cache_dir = env.home() / "cache" / "coreml"
        cache_dir.mkdir(parents=True, exist_ok=True)
        providers = [("CoreMLExecutionProvider", {"ModelCacheDirectory": str(cache_dir)}), *providers[1:]]
    kwargs = {}
    if not enable_mem_pattern:
        # 大激活模型（如 Mel-Band RoFormer 含 1.23 GB 未融合注意力矩阵）开启 mem_pattern 时，
        # Run 0 在 BFC arena 分配 ~10 GB 后，Run 1 会再叠加申请一整块静态 pattern 缓冲，
        # 导致 16 GB 显卡溢出到 Windows WDDM 共享内存（PCIe 换页），耗时暴涨 ~17x；
        # 关闭 mem_pattern 仍保留 enable_mem_reuse 与 arena 块复用，数值与原版完全等价。
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        kwargs["sess_options"] = so
    try:
        sess = ort.InferenceSession(str(path), providers=providers, **kwargs)
    except Exception as e:
        if not gpu:
            raise
        log(f"人声分离硬件加速加载失败（{e}），改用 CPU")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"], **kwargs)
    active = sess.get_providers()
    if "CUDAExecutionProvider" in active:
        backend = "CUDA"
    elif "CoreMLExecutionProvider" in active:
        backend = "CoreML"
    else:
        backend = "CPU"
    return sess, backend


class _Mdx:
    def __init__(self, path, gpu=False):
        self.sess, self.backend = _make_ort_session(path, gpu)
        self.on_gpu = self.backend != "CPU"
        m = MODEL
        self.n_fft, self.hop, self.dim_f, self.dim_t = m["n_fft"], m["hop"], m["dim_f"], m["dim_t"]
        self.chunk = self.hop * (self.dim_t - 1)          # 每块输入的采样数
        self.trim = self.n_fft // 2                        # 两边各裁掉这么多
        self.gen = self.chunk - 2 * self.trim              # 每块实际产出的采样数
        n = np.arange(self.n_fft)
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * n / self.n_fft)).astype(np.float32)  # periodic hann
        self.idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(self.dim_t)[:, None]
        wsq = np.zeros(self.n_fft + self.hop * (self.dim_t - 1), np.float32)
        for t in range(self.dim_t):
            wsq[t * self.hop: t * self.hop + self.n_fft] += self.window ** 2
        self.wsq = np.maximum(wsq, 1e-8)

    def _stft(self, x):  # [2, chunk] → [2, F, T] complex（与 torch.stft center=True 一致）
        p = self.n_fft // 2
        xp = np.pad(x, ((0, 0), (p, p)), mode="reflect")
        frames = xp[:, self.idx] * self.window              # [2, T, n_fft]
        return np.fft.rfft(frames, axis=-1).transpose(0, 2, 1)

    def _istft(self, spec):  # [2, F, T] → [2, chunk]
        frames = np.fft.irfft(spec.transpose(0, 2, 1), n=self.n_fft, axis=-1) * self.window  # [2, T, n_fft]
        out = np.zeros((2, self.n_fft + self.hop * (self.dim_t - 1)), np.float32)
        for t in range(self.dim_t):
            out[:, t * self.hop: t * self.hop + self.n_fft] += frames[:, t]
        out /= self.wsq
        p = self.n_fft // 2
        return out[:, p: p + self.chunk]

    def run(self, x):
        """x：[2, chunk] 混音 → [2, gen] 人声（已裁掉两边）。"""
        spec = self._stft(x)[:, :self.dim_f]                                     # [2, dim_f, T]
        inp = np.stack([spec.real, spec.imag], axis=1).reshape(1, 4, self.dim_f, self.dim_t).astype(np.float32)
        out = self.sess.run(None, {"input": inp})[0].reshape(2, 2, self.dim_f, self.dim_t)
        full = np.zeros((2, self.n_fft // 2 + 1, self.dim_t), np.complex64)
        full[:, :self.dim_f] = out[:, 0] + 1j * out[:, 1]
        return self._istft(full)[:, self.trim: self.trim + self.gen] * MODEL["compensate"]


class _RoFormer:
    """Mel-Band RoFormer ONNX 流式分块重叠相加分离器（输入 [1, 2, 352800] → 输出人声 [2, 352800]）。"""

    def __init__(self, path, gpu=False, spec: dict | None = None):
        spec = spec or MODELS["mel_band_roformer"]
        # Mel-Band RoFormer 含 0 维空切片导致 CoreML 拆成 155 个子图并触发 macOS OOM 崩溃；
        # Windows/Linux 走 CUDA（关闭 mem_pattern 防 Run 1 显存翻倍溢出到共享内存），macOS 直接走 CPU。
        self.sess, self.backend = _make_ort_session(path, gpu, allow_coreml=False, enable_mem_pattern=False)
        self.on_gpu = self.backend != "CPU"
        self.chunk = int(spec["chunk"])
        self.fade = int(spec["fade"])
        self.hop = self.chunk - self.fade
        # 升余弦平顶窗分量：重叠区 cos^2 + sin^2 ≡ 1（COLA 无缝重建）
        t = np.linspace(0.0, 0.5 * np.pi, self.fade, endpoint=False, dtype=np.float32)
        self.fade_in = np.sin(t) ** 2
        self.fade_out = np.cos(t) ** 2
        try:
            self.inp_name = self.sess.get_inputs()[0].name
        except Exception:
            self.inp_name = "mix"

    def window(self, is_first: bool, is_last: bool) -> np.ndarray:
        win = np.ones(self.chunk, dtype=np.float32)
        if not is_first:
            win[:self.fade] = self.fade_in
        if not is_last:
            win[self.chunk - self.fade:] = self.fade_out
        return win

    def run(self, x: np.ndarray) -> np.ndarray:
        """x：[2, chunk] 混音 → [2, chunk] 人声。"""
        inp = x[None, :, :].astype(np.float32)
        out = self.sess.run(None, {self.inp_name: inp})[0]
        if out.ndim == 4:
            # [1, 2(sources), 2(ch), chunk]，source 0 为 vocals
            return out[0, 0].astype(np.float32, copy=False)
        if out.ndim == 3:
            return out[0].astype(np.float32, copy=False)
        return out.astype(np.float32, copy=False)


def _stream_mdx(mdx: _Mdx, src, dst, total: int):
    buf = np.zeros((2, mdx.trim), np.float32)  # 开头补 trim 个 0
    done, eof = 0, False
    while True:
        check_cancel()
        while buf.shape[1] < mdx.chunk and not eof:
            raw = src.stdout.read(mdx.gen * 8)
            if not raw:
                eof = True
                break
            a = np.frombuffer(raw[: len(raw) // 8 * 8], np.float32).reshape(-1, 2).T
            buf = np.concatenate([buf, a], axis=1)
        if eof and buf.shape[1] <= mdx.trim:
            break
        real = buf.shape[1] - mdx.trim
        block = buf[:, :mdx.chunk]
        if block.shape[1] < mdx.chunk:
            block = np.pad(block, ((0, 0), (0, mdx.chunk - block.shape[1])))
        out = mdx.run(block)
        n = min(mdx.gen, real if eof else mdx.gen)
        dst.stdin.write(np.ascontiguousarray(out[:, :n].T).astype(np.float32).tobytes())
        done += n
        buf = buf[:, mdx.gen:]
        if total:
            progress(min(done, total), total, "人声分离")
        if eof and buf.shape[1] <= mdx.trim:
            break


def _stream_roformer(rf: _RoFormer, src, dst, total: int):
    """常驻内存的升余弦重叠相加流式管道：按 hop=6s 递进，首尾不衰减、中间 COLA 恒为 1。"""
    buf = np.zeros((2, 0), np.float32)
    acc = np.zeros((2, rf.chunk), np.float32)
    wacc = np.zeros(rf.chunk, np.float32)
    done, eof, is_first = 0, False, True

    while True:
        check_cancel()
        while buf.shape[1] < rf.chunk and not eof:
            raw = src.stdout.read(rf.hop * 8)
            if not raw:
                eof = True
                break
            a = np.frombuffer(raw[: len(raw) // 8 * 8], np.float32).reshape(-1, 2).T
            buf = np.concatenate([buf, a], axis=1)
        if buf.shape[1] == 0:
            break

        real = buf.shape[1]
        is_last = eof and real <= rf.chunk
        if real < rf.chunk:
            block = np.pad(buf, ((0, 0), (0, rf.chunk - real)))
        else:
            block = buf[:, :rf.chunk]
        voc = rf.run(block)
        win = rf.window(is_first=is_first, is_last=is_last)
        acc += voc * win[None, :]
        wacc += win
        is_first = False

        if not is_last:
            emit_n = rf.hop
            out = acc[:, :emit_n] / np.maximum(wacc[:emit_n], 1e-8)[None, :]
            dst.stdin.write(np.ascontiguousarray(out.T).astype(np.float32).tobytes())
            done += emit_n
            if total:
                progress(min(done, total), total, "人声分离")
            acc[:, :rf.fade] = acc[:, rf.hop:]
            acc[:, rf.fade:] = 0.0
            wacc[:rf.fade] = wacc[rf.hop:]
            wacc[rf.fade:] = 0.0
            buf = buf[:, rf.hop:]
        else:
            emit_n = min(real, rf.chunk)
            out = acc[:, :emit_n] / np.maximum(wacc[:emit_n], 1e-8)[None, :]
            dst.stdin.write(np.ascontiguousarray(out.T).astype(np.float32).tobytes())
            done += emit_n
            if total:
                progress(min(done, total), total, "人声分离")
            break


def separate(video, out_wav, duration=0.0, gpu=False, model_id: str | None = None, hf_endpoint: str = ""):
    """从视频里分离出人声，写成 16 kHz 单声道 wav（语音识别用）。返回 (是否用了硬件加速, 用时秒)。"""
    spec = model_spec(model_id)
    runner = None
    if spec["kind"] == "roformer" and gpu:
        from . import roformer_mlx

        if roformer_mlx.available():
            try:
                runner = roformer_mlx.RoFormerMlx(spec=spec, hf_endpoint=hf_endpoint)
            except Exception as e:
                log(f"人声分离（{spec['name']}，MLX）加载失败（{e}），改用 ONNX")
    if runner is None:
        path = ensure_model() if spec["id"] == "kim_vocal_2" and not hf_endpoint else ensure_model(spec["id"], hf_endpoint=hf_endpoint)
        if spec["kind"] == "roformer":
            runner = _RoFormer(path, gpu=gpu, spec=spec)
        else:
            runner = _Mdx(path, gpu=gpu)
    reason = ""
    if not runner.on_gpu:
        from .. import gpu as gpu_mod

        diag = gpu_mod.ocr_diagnostic()
        reason = f"：{diag}，CPU 上会慢一些" if diag else "：CPU 上会慢一些"
    log(f"人声分离（{spec['name']}，{runner.backend}）{reason}")
    t0 = time.time()
    src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(RATE),
                            "-f", "f32le", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    tmp = Path(out_wav).with_suffix(".part.wav")
    dst = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-",
                            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)], stdin=subprocess.PIPE)
    try:
        total = int(duration * RATE)
        if spec["kind"] == "roformer":
            _stream_roformer(runner, src, dst, total)
        else:
            _stream_mdx(runner, src, dst, total)
        dst.stdin.close()
        if dst.wait() != 0:
            raise RuntimeError("写出人声音频失败")
        tmp.replace(out_wav)
    finally:
        for p in (src, dst):
            if p.poll() is None:
                p.kill()
                p.wait()
        tmp.unlink(missing_ok=True)
    return runner.on_gpu, time.time() - t0
