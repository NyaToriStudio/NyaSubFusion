# PyInstaller 配置：把内核打成 onedir 的 nyasub-core（给 Tauri 桌面壳当后台程序）。
# 用 packaging/build_core.py 调用，不要直接运行。
#
# 基础包只带 CPU 能力：CUDA 运行库、onnxruntime 的 CUDA / TensorRT 插件都不打进去，
# 由“GPU 加速组件”按需下载（见 nyasub/components.py）。
import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 （PyInstaller 注入）
WEB_DIST = ROOT / "web" / "dist"
if not (WEB_DIST / "index.html").exists():
    raise SystemExit("先构建界面：cd web && pnpm build")

datas = [(str(WEB_DIST), "web")]
for pkg in ("sudachipy", "sudachidict_core", "pypinyin", "jieba", "faster_whisper", "rapidocr"):
    datas += collect_data_files(pkg)
# OCR 模型：medium（有 GPU 时）和 small（只有 CPU 时）都带上，离线也能用
# keyring 通过包元数据里的入口点找凭据库后端；onnxruntime 元数据用于启动前校验 CUDA 插件版本，不触发提前导入
datas += copy_metadata("keyring")
for _ort_pkg in ("onnxruntime-gpu", "onnxruntime"):
    try:
        datas += copy_metadata(_ort_pkg)
    except Exception:
        pass

binaries = collect_dynamic_libs("ctranslate2") + collect_dynamic_libs("av")

hiddenimports = (collect_submodules("uvicorn") + collect_submodules("nyasub") + collect_submodules("keyring")
                 + collect_submodules("tokenizers")
                 + ["sudachipy", "sudachidict_core", "pypinyin", "jieba", "tomli_w", "websockets", "httptools", "watchfiles"])

# Apple Silicon macOS：若安装了 mlx-whisper，一并打包 Metal 库与词表资产（剔除头文件）
if sys.platform == "darwin" and importlib.util.find_spec("mlx_whisper") is not None:
    datas += collect_data_files("mlx_whisper")
    datas += [(src, dst) for src, dst in collect_data_files("mlx") if src.endswith(".metallib")]
    binaries += collect_dynamic_libs("mlx")
    hiddenimports += collect_submodules("mlx_whisper") + ["mlx", "mlx.core", "mlx.nn", "mlx.utils", "tiktoken", "tiktoken_ext", "tiktoken_ext.openai_public"]

EXCLUDE_DLLS = ("onnxruntime_providers_cuda", "onnxruntime_providers_tensorrt", "cublas", "cudnn", "cudart",
                "cufft", "curand", "nvrtc", "nvjitlink", "nvblas")

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "core_entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "nvidia", "torch", "PyInstaller"],
    noarchive=False,
)
# 去掉 CUDA 相关的库（它们来自 nvidia-* 包或 onnxruntime-gpu），留给 GPU 组件
a.binaries = [b for b in a.binaries if not any(x in os.path.basename(b[0]).lower() for x in EXCLUDE_DLLS)]
a.datas = [d for d in a.datas if not d[0].replace("\\", "/").startswith("nvidia/")]

pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz, a.scripts, [], exclude_binaries=True, name="nyasub-core", console=True, upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="nyasub-core", upx=False)  # noqa: F821
