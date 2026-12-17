"""GPU / 硬件加速是否真的能用：
- Windows：实际尝试加载 CUDA DLL（CTranslate2 / onnxruntime 自己报告的“CUDA 可用”只说明编译时带了 CUDA，缺运行库时会在运行途中崩溃）。
- macOS（Apple Silicon）：检测 VideoToolbox（视频编解码）、CoreML（ONNX Runtime 人声分离）和可选的 mlx-whisper（语音识别）。
"""
import ctypes
import importlib.util
import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ASR_DLLS = ("cublas64_12.dll", "cudnn64_9.dll")      # CTranslate2 4.x（CUDA 12）
OCR_DLLS = ("cudart64_13.dll", "cublas64_13.dll", "cudnn64_9.dll")  # onnxruntime-gpu >=1.24（CUDA 13）
OCR_DLLS_CU12 = ("cudart64_12.dll", "cublas64_12.dll", "cudnn64_9.dll")  # onnxruntime-gpu 1.20–1.23（CUDA 12）
# ORT CUDA EP 稳健默认项：避开 EXHAUSTIVE 算法穷举在 cuDNN 9 上引发的首帧长卡顿/CUDNN_FE 报错，以及 kNextPowerOfTwo 显存翻倍扩张
CUDA_EP_OPTIONS = {
    "cudnn_conv_algo_search": "HEURISTIC",
    "arena_extend_strategy": "kSameAsRequested",
}


def is_macos() -> bool:
    return sys.platform == "darwin"


def is_apple_silicon() -> bool:
    return is_macos() and platform.machine().lower() in ("arm64", "aarch64")


@lru_cache(maxsize=1)
def apple_chip_name() -> str | None:
    if not is_macos():
        return None
    try:
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "Apple Silicon" if is_apple_silicon() else "macOS"


def _is_windows() -> bool:
    return os.name == "nt"


def _missing_dlls(names) -> list[str]:
    if not _is_windows():
        return []
    miss = []
    for n in names:
        try:
            ctypes.WinDLL(n)
        except OSError:
            miss.append(n)
    return miss


def _loadable(names):
    return not _missing_dlls(names)


def _ort_required_dlls(ort_ver: str | None) -> tuple[str, ...]:
    """按 onnxruntime 版本确定 CUDA 运行库主版本：1.24+ 为 CUDA 13，1.20–1.23 为 CUDA 12。"""
    if ort_ver:
        parts = ort_ver.split(".")
        try:
            if (int(parts[0]), int(parts[1])) < (1, 24):
                return OCR_DLLS_CU12
        except (ValueError, IndexError):
            pass
    return OCR_DLLS


def reset_cache():
    """安装或移除 GPU 组件后清空缓存，便于下次状态查询反映最新 DLL。"""
    asr_ready.cache_clear()
    ocr_ready.cache_clear()


@lru_cache(maxsize=1)
def asr_ready() -> bool:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            return False
    except Exception:
        return False
    return _loadable(ASR_DLLS)


def _frozen_cuda_mismatch(ort_ver: str | None) -> tuple[bool, str | None]:
    """Windows 打包版下校验 cuda-ocr 组件记录的 ort_version 与当前 onnxruntime 是否一致，防旧插件跨版本闪退。"""
    if not (_is_windows() and getattr(sys, "frozen", False)):
        return False, None
    try:
        from . import components as comp_mod

        return comp_mod.cuda_plugin_mismatch(ort_ver)
    except Exception:
        return False, None


def ocr_diagnostic() -> str:
    """返回 ONNX CUDA 不可用的具体原因（可用时返回空字符串），用于日志排障与设置页提示。"""
    if is_macos():
        return ""
    try:
        import onnxruntime

        avail = onnxruntime.get_available_providers()
    except Exception as e:
        return f"onnxruntime 不可用（{e}）"
    ort_ver = getattr(onnxruntime, "__version__", None)
    if "CUDAExecutionProvider" not in avail:
        return f"当前 onnxruntime {ort_ver or '?'} 为纯 CPU 构建（不含 CUDAExecutionProvider）"
    mismatch, rec_ort = _frozen_cuda_mismatch(ort_ver)
    if mismatch:
        return f"ONNX GPU 插件版本不匹配（已装 {rec_ort or '旧版/未知'}，当前 onnxruntime {ort_ver or '?'}），请在「设置 › GPU 加速组件」点击更新安装后重启"
    ort_file = getattr(onnxruntime, "__file__", None)
    if _is_windows() and ort_file:
        capi = Path(ort_file).parent / "capi"
        if not (capi / "onnxruntime_providers_cuda.dll").exists():
            return "缺少 onnxruntime_providers_cuda.dll（请在「设置 › GPU 加速组件」安装或更新 ONNX GPU 加速）"
    dlls = _ort_required_dlls(ort_ver)
    miss = _missing_dlls(dlls)
    if miss:
        return f"缺少 CUDA 运行库（{', '.join(miss)}；请在「设置 › GPU 加速组件」安装或更新 ONNX GPU 加速）"
    return ""


@lru_cache(maxsize=1)
def ocr_ready() -> bool:
    try:
        import onnxruntime

        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            return False
        ort_ver = getattr(onnxruntime, "__version__", None)
        mismatch, _ = _frozen_cuda_mismatch(ort_ver)
        if mismatch:
            return False
        capi = Path(onnxruntime.__file__).parent / "capi"
        if _is_windows() and not (capi / "onnxruntime_providers_cuda.dll").exists():
            return False
        dlls = _ort_required_dlls(ort_ver)
    except Exception:
        return False
    return _loadable(dlls)


@lru_cache(maxsize=1)
def ort_coreml_ready() -> bool:
    if not is_macos():
        return False
    try:
        import onnxruntime

        return "CoreMLExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        return False


@lru_cache(maxsize=1)
def mlx_ready() -> bool:
    if not is_apple_silicon():
        return False
    return importlib.util.find_spec("mlx") is not None


def vocals_ready() -> bool:
    """人声分离能否用硬件加速（Windows/Linux CUDA，或 macOS CoreML / MLX）。"""
    return ocr_ready() or ort_coreml_ready() or mlx_ready()


def ort_providers(use_gpu: bool) -> list[str]:
    """按平台返回 ONNX Runtime 推理后端列表。"""
    if not use_gpu:
        return ["CPUExecutionProvider"]
    if ocr_ready():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if ort_coreml_ready():
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


@lru_cache(maxsize=1)
def mlx_whisper_ready() -> bool:
    if not is_apple_silicon():
        return False
    return importlib.util.find_spec("mlx_whisper") is not None


@lru_cache(maxsize=1)
def videotoolbox_ready() -> bool:
    if not is_macos():
        return False
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and "h264_videotoolbox" in r.stdout
    except Exception:
        return False
