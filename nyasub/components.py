"""可选组件（GPU 加速）：按需下载，不放进安装包。

组件来自 NVIDIA / onnxruntime 发布在 PyPI 上的 wheel，只解出里面的 DLL：
- cuda-asr：语音识别用（faster-whisper / CTranslate2 需要 CUDA 12 的 cuBLAS、cuDNN 9），约 1.3 GB
- cuda-ocr：画面字识别用（onnxruntime 的 CUDA 插件 + 它需要的 CUDA 13 运行库），约 1.2 GB

装在 <用户数据目录>/components/<名称>/，env.setup() 启动时把这些目录加进 DLL 搜索路径。
onnxruntime 的 CUDA 插件必须和 onnxruntime 本体放在一起，所以 cuda-ocr 会把插件复制到 onnxruntime/capi/
（安装包默认装在用户目录，可写）。
"""
import filecmp
import fnmatch
import html.parser
import importlib.metadata
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import env
from .core.store import load_json, save_json

DEFAULT_INDEX = "https://pypi.org/simple"
MIRRORS = ["https://pypi.tuna.tsinghua.edu.cn/simple", "https://mirrors.aliyun.com/pypi/simple"]


def _ort_version():
    """读取当前 onnxruntime 版本；尽量不触发 import onnxruntime（避免 ORT 1.32+ 在导入时就加载残留旧版 CUDA 插件）。"""
    mod = sys.modules.get("onnxruntime")
    if mod is not None:
        v = getattr(mod, "__version__", None)
        if v:
            return v
    for pkg in ("onnxruntime-gpu", "onnxruntime"):
        try:
            v = importlib.metadata.version(pkg)
            if v:
                return v
        except Exception:
            pass
    try:
        spec = importlib.util.find_spec("onnxruntime")
        if spec and spec.origin and Path(spec.origin).is_file():
            m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', Path(spec.origin).read_text(encoding="utf-8", errors="ignore"), re.M)
            if m:
                return m.group(1)
    except Exception:
        pass
    try:
        import onnxruntime

        return getattr(onnxruntime, "__version__", None)
    except Exception:
        return None


def manifest():
    if sys.platform == "darwin":
        return {}  # macOS 使用 VideoToolbox / CoreML / 可选 MLX，无需下载 NVIDIA CUDA 运行库
    ort = _ort_version()
    return {
        "cuda-asr": {
            "label": "语音识别 GPU 加速",
            "detail": "CUDA 12 cuBLAS + cuDNN 9（faster-whisper 用），约 1.3 GB",
            "packages": [("nvidia-cublas-cu12", ""), ("nvidia-cudnn-cu12", ">=9,<10")],
        },
        "cuda-ocr": {
            "label": "ONNX GPU 加速（人声分离 / 画面字 / 声纹）",
            "detail": f"onnxruntime {ort or '?'} CUDA 插件 + CUDA 13 运行库（用于 Mel-Band RoFormer / Kim_Vocal_2 / RapidOCR / CAM++），约 1.2 GB",
            "packages": [("nvidia-cuda-runtime", "~=13.0"), ("nvidia-cublas", ">=13,<14"), ("nvidia-cudnn-cu13", "~=9.0"),
                         ("nvidia-cufft", "~=12.0"), ("nvidia-curand", "~=10.0"), ("nvidia-nvjitlink", ">=13,<14"),
                         ("nvidia-cuda-nvrtc", "~=13.0")]
                        + ([("onnxruntime-gpu", f"=={ort}", ["onnxruntime/capi/onnxruntime_providers_cuda.dll",
                                                              "onnxruntime/capi/onnxruntime_providers_shared.dll"])] if ort else []),
        },
    }


def root():
    return env.home() / "components"


def _is_windows() -> bool:
    return os.name == "nt"


def _ort_capi() -> Path | None:
    """定位 onnxruntime/capi 目录；优先不触发 import onnxruntime。"""
    mod = sys.modules.get("onnxruntime")
    if mod is not None and getattr(mod, "__file__", None):
        return Path(mod.__file__).parent / "capi"
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = Path(meipass) / "onnxruntime" / "capi"
            if cand.is_dir():
                return cand
    try:
        spec = importlib.util.find_spec("onnxruntime")
        if spec and spec.origin:
            cand = Path(spec.origin).parent / "capi"
            if cand.is_dir():
                return cand
    except Exception:
        pass
    try:
        import onnxruntime

        if getattr(onnxruntime, "__file__", None):
            return Path(onnxruntime.__file__).parent / "capi"
    except Exception:
        pass
    return None


def cuda_plugin_mismatch(ort_ver: str | None = None) -> tuple[bool, str | None]:
    """检查已安装的 cuda-ocr 组件是否与当前 onnxruntime 版本不匹配（含旧版未记录 ort_version 的情况）。
    返回 (是否不匹配, 已记录的 ort_version 或 None)。未安装 cuda-ocr 组件时返回 (False, None)。"""
    rec = load_json(root() / "cuda-ocr" / "component.json")
    if not rec:
        return False, None
    cur = ort_ver or _ort_version()
    if not cur:
        return False, rec.get("ort_version")
    rec_ort = rec.get("ort_version")
    return (rec_ort != cur), rec_ort


def sync_ort_plugin() -> bool:
    """Windows 启动自愈与防跨版本崩溃护栏（须在 import onnxruntime 之前调用）：
    1) 同版本覆盖升级后若 capi/onnxruntime_providers_cuda.dll 缺失，自动从组件目录补拷恢复；
    2) 打包版升级到新版 onnxruntime 后，若安装目录残留旧版/未知版本的 onnxruntime_providers_cuda.dll，
       立刻清理避免新 ORT 加载旧 ABI 插件引发 0xC0000409 原生闪退。"""
    if not _is_windows():
        return False
    ort_ver = _ort_version()
    capi = _ort_capi()
    if not ort_ver or not capi:
        return False
    comp = root() / "cuda-ocr"
    rec = load_json(comp / "component.json")
    dst = capi / "onnxruntime_providers_cuda.dll"

    if rec and rec.get("ort_version") == ort_ver:
        src = comp / "onnxruntime_providers_cuda.dll"
        if not src.exists():
            return False
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            return False
        try:
            shutil.copy2(src, dst)
            return True
        except OSError:
            return False

    # 打包版中 onnxruntime 版本已变更（或旧组件未记 ort_version）：清理 capi/ 残留的旧 CUDA 插件防止启动崩
    if getattr(sys, "frozen", False) and dst.exists():
        try:
            dst.unlink()
        except OSError:
            pass
    return False


def status():
    """[{name, label, detail, installed, needs_update, files, size_mb}] + 显卡信息。"""
    ort_ver = _ort_version()
    capi = _ort_capi() if _is_windows() else None
    out = []
    for name, m in manifest().items():
        rec = load_json(root() / name / "component.json")
        installed = bool(rec)
        needs_update = False
        if installed and name == "cuda-ocr" and ort_ver:
            rec_ort = rec.get("ort_version")
            dll_missing = bool(_is_windows() and capi and not (capi / "onnxruntime_providers_cuda.dll").exists())
            if rec_ort != ort_ver:
                installed = False
                needs_update = True
            elif dll_missing:
                installed = False
                needs_update = True
        out.append({
            "name": name, "label": m["label"], "detail": m["detail"],
            "installed": installed, "needs_update": needs_update,
            "installed_ort": rec.get("ort_version") if rec else None,
            "current_ort": ort_ver if name == "cuda-ocr" else None,
            "files": len(rec["files"]) if rec else 0,
            "size_mb": rec.get("size_mb") if rec else None,
        })
    return {"gpu": gpu_info(), "components": out}


def gpu_info():
    from . import gpu

    info = {
        "platform": sys.platform,
        "cuda_devices": 0,
        "name": None,
        "ort_cuda": gpu.ocr_ready(),
        "ort_reason": gpu.ocr_diagnostic(),
        "asr_cuda": gpu.asr_ready(),
        "ort_coreml": gpu.ort_coreml_ready(),
        "asr_mlx": gpu.mlx_whisper_ready(),
        "videotoolbox": gpu.videotoolbox_ready(),
    }
    if gpu.is_macos():
        info["name"] = gpu.apple_chip_name()
        return info
    try:
        import ctranslate2

        info["cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception:
        pass
    try:
        import subprocess

        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            info["name"] = r.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return info


# ---------------- 下载 ----------------


class _Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def _pick_wheel(index, package, spec):
    """从 simple 索引里挑出满足版本要求、能在 Windows x64 上用的最新 wheel。返回 (版本, 地址)。"""
    from packaging.specifiers import SpecifierSet
    from packaging.utils import parse_wheel_filename

    url = f"{index.rstrip('/')}/{package}/"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nyasub"}), timeout=30) as r:
        p = _Links()
        p.feed(r.read().decode("utf-8", "replace"))
    best = None
    specs = SpecifierSet(spec) if spec else SpecifierSet()
    for href in p.links:
        fname = urllib.parse.unquote(href.split("#")[0].rsplit("/", 1)[-1])
        if not fname.endswith(".whl"):
            continue
        try:
            _, ver, _, tags = parse_wheel_filename(fname)
        except Exception:
            continue
        if ver.is_prerelease or ver not in specs:
            continue
        plats = {t.platform for t in tags}
        if not (plats & {"win_amd64", "any"}):
            continue
        cur_cp = f"cp{sys.version_info.major}{sys.version_info.minor}"
        ok_cp = {cur_cp, "cp312", "cp311", "cp3", "py3"}
        if any(t.interpreter.startswith("cp") and t.interpreter not in ok_cp for t in tags) and \
                not any(t.interpreter in ok_cp or t.abi == "abi3" for t in tags):
            continue
        # 同版本有多个 Python ABI wheel（如 cp311 与 cp312）时，必须优先选与当前 Python 完全匹配的 wheel：
        # 否则 onnxruntime_providers_shared.dll 的 PE 编译时间戳不同，filecmp 判异后尝试覆盖正在使用的 DLL 会报 PermissionError
        cp_rank = 2 if any(t.interpreter == cur_cp for t in tags) else (
            1 if any(t.interpreter in ("py3", "cp3") or t.abi == "abi3" for t in tags) else 0
        )
        key = (ver, cp_rank)
        if best is None or key > best[0]:
            best = (key, urllib.parse.urljoin(url, href.split("#")[0]))
    if not best:
        raise RuntimeError(f"索引里找不到 {package}{spec} 的 Windows 版本")
    return str(best[0][0]), best[1]


def _download(url, dest, progress):
    req = urllib.request.Request(url, headers={"User-Agent": "nyasub"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if time.time() - last > 0.5:
                last = time.time()
                progress(done, total)
        progress(done, total)


IN_USE = "文件正在被程序使用（{}），请重启程序后再安装"


def _place(src, target):
    """把下载好的文件放到位。目标已经是同样的文件就不动（它可能正被加载着，Windows 不让覆盖）。
    Windows 上若目标 DLL 正被进程占用无法覆盖，先将其原子重命名为 *.old.* 挪开再放入新文件（下次启动自动清理）。"""
    src, target = Path(src), Path(target)
    if target.exists() and target.stat().st_size == src.stat().st_size and filecmp.cmp(src, target, shallow=False):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    move_fn = os.replace if src.drive == target.drive else shutil.copy2
    try:
        move_fn(src, target)
        return True
    except PermissionError:
        if target.exists():
            backup = target.with_name(f"{target.name}.old.{int(time.time())}")
            try:
                os.rename(target, backup)
            except OSError:
                raise RuntimeError(IN_USE.format(target.name)) from None
            try:
                move_fn(src, target)
                return True
            except PermissionError:
                try:
                    os.rename(backup, target)
                except OSError:
                    pass
                raise RuntimeError(IN_USE.format(target.name)) from None
        raise RuntimeError(IN_USE.format(target.name)) from None


def install(name, index=None):
    """下载并安装组件。index 为空时依次尝试官方源和国内镜像。"""
    m = manifest().get(name)
    if not m:
        raise ValueError(f"没有这个组件：{name}")
    indexes = [index] if index else [DEFAULT_INDEX] + MIRRORS
    dest = root() / name
    staging = Path(tempfile.mkdtemp(prefix=f"nyasub-{name}-"))
    files, total_size = [], 0
    try:
        for pkg in m["packages"]:
            package, spec = pkg[0], pkg[1]
            patterns = pkg[2] if len(pkg) > 2 else ["nvidia/*.dll", "nvidia/**/*.dll"]
            ver, url, err = None, None, None
            for idx in indexes:
                try:
                    ver, url = _pick_wheel(idx, package, spec)
                    break
                except Exception as e:
                    err = e
                    env.log(f"  {idx} 不可用（{str(e)[:80]}），换下一个源")
            if not url:
                raise RuntimeError(f"下载 {package} 失败：{err}")
            env.log(f"下载 {package} {ver}")
            whl = staging / url.rsplit("/", 1)[-1]

            def progress(done, total, package=package):
                env.emit({"type": "component", "name": name, "package": package, "done": done, "total": total})
            _download(url, whl, progress)
            with zipfile.ZipFile(whl) as z:
                for info in z.infolist():
                    if any(fnmatch.fnmatch(info.filename, p) for p in patterns):
                        target = staging / "out" / Path(info.filename).name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(info) as src, open(target, "wb") as out:
                            shutil.copyfileobj(src, out)
                        files.append(target.name)
                        total_size += info.file_size
            whl.unlink()
        env.emit({"type": "component", "name": name, "phase": "install"})
        # onnxruntime 的插件要和本体放在一起（providers_shared.dll 本体自带、正被加载着：内容相同就跳过）
        ort_files = [f for f in files if f.startswith("onnxruntime_providers_")]
        if ort_files:
            import onnxruntime

            capi = Path(onnxruntime.__file__).parent / "capi"
            for f in ort_files:
                tmp = staging / "ort" / f
                tmp.parent.mkdir(exist_ok=True)
                shutil.copy2(staging / "out" / f, tmp)
                _place(tmp, capi / f)
        # 逐个文件放进组件目录（不整个删掉重来：上次装到一半的 DLL 可能已经被显卡检测加载了）
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            _place(staging / "out" / f, dest / f)
        for old in dest.iterdir():  # 旧版本留下的多余文件
            if old.name not in files and old.name != "component.json":
                try:
                    old.unlink()
                except OSError:
                    pass
        meta = {"name": name, "files": files, "size_mb": round(total_size / 2**20), "installed": int(time.time())}
        if name == "cuda-ocr" and _ort_version():
            meta["ort_version"] = _ort_version()
        save_json(dest / "component.json", meta)
        from . import gpu as gpu_mod

        gpu_mod.reset_cache()
        env.log(f"组件「{m['label']}」已安装：{len(files)} 个文件，{total_size / 2**30:.2f} GB。重启后生效")
        return status()
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def remove(name):
    dest = root() / name
    rec = load_json(dest / "component.json")
    if rec:
        try:
            import onnxruntime

            capi = Path(onnxruntime.__file__).parent / "capi"
            for f in rec["files"]:
                if f == "onnxruntime_providers_cuda.dll" and (capi / f).exists() and getattr(sys, "frozen", False):
                    try:
                        (capi / f).unlink()  # 只删按需装进去的 CUDA 插件（providers_shared 属于基础包本体，不删）
                    except OSError:
                        pass
        except Exception:
            pass
    shutil.rmtree(dest, ignore_errors=True)
    from . import gpu as gpu_mod

    gpu_mod.reset_cache()
    return status()
