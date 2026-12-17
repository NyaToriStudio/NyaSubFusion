"""可选组件安装（不联网：用本地伪造的 wheel）。"""
import zipfile
from pathlib import Path

from nyasub import components, gpu


def test_install_extracts_only_dlls(tmp_path, monkeypatch, isolated_home):
    whl = tmp_path / "nvidia_cublas_cu12-12.9.0-py3-none-win_amd64.whl"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("nvidia/cublas/bin/cublas64_12.dll", b"x" * 10)
        z.writestr("nvidia/cublas/include/cublas.h", b"header")
        z.writestr("nvidia_cublas_cu12-12.9.0.dist-info/METADATA", b"meta")

    monkeypatch.setattr(components, "manifest", lambda: {"t": {"label": "测试", "detail": "", "packages": [("nvidia-cublas-cu12", "")]}})
    monkeypatch.setattr(components, "_pick_wheel", lambda idx, pkg, spec: ("12.9.0", f"file://{whl}"))
    monkeypatch.setattr(components, "_download", lambda url, dest, progress: (dest.write_bytes(whl.read_bytes()), progress(1, 1)))

    st = components.install("t", index="https://example.invalid/simple")
    comp = isolated_home / "components" / "t"
    assert (comp / "cublas64_12.dll").exists() and not (comp / "cublas.h").exists()
    assert st["components"][0]["installed"] and st["components"][0]["files"] == 1
    components.remove("t")
    assert not comp.exists()


def _ort_setup(tmp_path, monkeypatch, shared_bytes):
    """伪造 onnxruntime-gpu 的 wheel 和一个“正在运行”的 onnxruntime：capi 里的 providers_shared.dll 被锁住，不能覆盖。"""
    import sys
    import types

    whl = tmp_path / "onnxruntime_gpu-1.0.0-cp311-cp311-win_amd64.whl"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("onnxruntime/capi/onnxruntime_providers_cuda.dll", b"cuda" * 10)
        z.writestr("onnxruntime/capi/onnxruntime_providers_shared.dll", b"shared")
    capi = tmp_path / "ort" / "capi"
    capi.mkdir(parents=True)
    (capi / "onnxruntime_providers_shared.dll").write_bytes(shared_bytes)
    fake = types.ModuleType("onnxruntime")
    fake.__file__ = str(tmp_path / "ort" / "__init__.py")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setattr(gpu, "is_macos", lambda: False)
    pats = ["onnxruntime/capi/onnxruntime_providers_cuda.dll", "onnxruntime/capi/onnxruntime_providers_shared.dll"]
    monkeypatch.setattr(components, "manifest", lambda: {"o": {"label": "测试", "detail": "", "packages": [("onnxruntime-gpu", "", pats)]}})
    monkeypatch.setattr(components, "_pick_wheel", lambda idx, pkg, spec: ("1.0.0", "x"))
    monkeypatch.setattr(components, "_download", lambda url, dest, progress: dest.write_bytes(whl.read_bytes()))
    real_replace, real_copy = components.os.replace, components.shutil.copy2

    def locked(fn):
        def wrap(src, dst, *a, **k):
            if Path(dst).parent.name == "capi" and Path(dst).name == "onnxruntime_providers_shared.dll":
                raise PermissionError(32, "in use")
            return fn(src, dst, *a, **k)
        return wrap
    monkeypatch.setattr(components.os, "replace", locked(real_replace))
    monkeypatch.setattr(components.shutil, "copy2", locked(real_copy))
    return capi


def test_install_skips_identical_file_in_use(tmp_path, monkeypatch, isolated_home):
    capi = _ort_setup(tmp_path, monkeypatch, b"shared")
    # 上次装到一半：组件目录里已经有一个同样的文件
    comp = isolated_home / "components" / "o"
    comp.mkdir(parents=True)
    (comp / "onnxruntime_providers_shared.dll").write_bytes(b"shared")
    (comp / "stale.dll").write_bytes(b"old")
    st = components.install("o", index="x")
    assert st["components"][0]["installed"]
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda" * 10
    assert not (comp / "stale.dll").exists()


def test_install_reports_file_in_use(tmp_path, monkeypatch, isolated_home):
    import pytest

    _ort_setup(tmp_path, monkeypatch, b"different")
    with pytest.raises(RuntimeError, match="重启程序后再安装"):
        components.install("o", index="x")
    assert not components.status()["components"][0]["installed"]


def test_sync_ort_plugin_autoheals_and_detects_ort_upgrade(tmp_path, monkeypatch, isolated_home):
    """Windows 覆盖升级自愈与 ORT 版本变更检测：
    1) 同版本 onnxruntime 下 capi/onnxruntime_providers_cuda.dll 被覆盖清除时，sync_ort_plugin 自动补拷恢复；
    2) 新版本 onnxruntime 升级导致不匹配时，不误拷贝且 status() 标出 needs_update=True（不再假报已安装）。"""
    import sys
    import types

    from nyasub import gpu
    from nyasub.core.store import save_json

    capi = tmp_path / "ort" / "capi"
    capi.mkdir(parents=True)
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.__file__ = str(tmp_path / "ort" / "__init__.py")
    fake_ort.__version__ = "1.32.0"
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(components, "_is_windows", lambda: True)
    monkeypatch.setattr(components.sys, "platform", "win32")
    monkeypatch.setattr(gpu, "is_macos", lambda: False)

    comp_dir = isolated_home / "components" / "cuda-ocr"
    comp_dir.mkdir(parents=True)
    (comp_dir / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda132")
    save_json(comp_dir / "component.json", {"name": "cuda-ocr", "files": ["onnxruntime_providers_cuda.dll"], "size_mb": 100, "ort_version": "1.32.0"})

    # 1) 同版本升级后 capi 缺失：自动恢复
    assert not (capi / "onnxruntime_providers_cuda.dll").exists()
    assert components.sync_ort_plugin() is True
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda132"
    st_ok = next(x for x in components.status()["components"] if x["name"] == "cuda-ocr")
    assert st_ok["installed"] is True and st_ok["needs_update"] is False

    # 2) ORT 升级到 1.33.0：旧 DLL 不自动拷贝，且 status 标为 needs_update
    (capi / "onnxruntime_providers_cuda.dll").unlink()
    fake_ort.__version__ = "1.33.0"
    assert components.sync_ort_plugin() is False
    assert not (capi / "onnxruntime_providers_cuda.dll").exists()
    st_upd = next(x for x in components.status()["components"] if x["name"] == "cuda-ocr")
    assert st_upd["installed"] is False and st_upd["needs_update"] is True and st_upd["current_ort"] == "1.33.0"

    # 3) gpu.ocr_diagnostic 给出明确排障原因（纯 CPU ORT / 缺 CUDA DLL）
    monkeypatch.setattr(gpu, "is_macos", lambda: False)
    monkeypatch.setattr(gpu, "_is_windows", lambda: True)
    assert "onnxruntime_providers_cuda.dll" in gpu.ocr_diagnostic()
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    assert "纯 CPU 构建" in gpu.ocr_diagnostic()
    assert gpu._ort_required_dlls("1.32.0") == gpu.OCR_DLLS
    assert gpu._ort_required_dlls("1.22.0") == gpu.OCR_DLLS_CU12


def test_legacy_cuda_ocr_without_ort_version_quarantines_stale_dll(tmp_path, monkeypatch, isolated_home):
    """复现并回归验证 0xC0000409 根因：
    旧版（未记录 ort_version）安装的 cuda-ocr 在覆盖升级到新版 ORT 1.32.0 后，
    若 capi/ 残留旧 onnxruntime_providers_cuda.dll：
    1) sync_ort_plugin() 在打包版下自动清理残留旧 DLL，阻止跨版本 ABI 崩溃；
    2) status() 标出 installed=False, needs_update=True（不再假报已安装）；
    3) gpu.ocr_ready() 在打包版下即使 DLL 仍在也返回 False 并给出明确更新提示。"""
    import sys
    import types

    from nyasub.core.store import save_json

    capi = tmp_path / "ort" / "capi"
    capi.mkdir(parents=True)
    stale_dll = capi / "onnxruntime_providers_cuda.dll"
    stale_dll.write_bytes(b"stale_old_ort_abi")

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.__file__ = str(tmp_path / "ort" / "__init__.py")
    fake_ort.__version__ = "1.32.0"
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(components, "_is_windows", lambda: True)
    monkeypatch.setattr(components.sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(gpu, "is_macos", lambda: False)
    monkeypatch.setattr(gpu, "_is_windows", lambda: True)
    monkeypatch.setattr(gpu, "_missing_dlls", lambda names: [])
    gpu.reset_cache()

    comp_dir = isolated_home / "components" / "cuda-ocr"
    comp_dir.mkdir(parents=True)
    (comp_dir / "onnxruntime_providers_cuda.dll").write_bytes(b"stale_old_ort_abi")
    # 旧版 component.json：不含 ort_version 字段
    save_json(comp_dir / "component.json", {"name": "cuda-ocr", "files": ["onnxruntime_providers_cuda.dll"], "size_mb": 1787, "installed": 1792259652})

    # 即使旧 DLL 尚未删除，打包版 gpu.ocr_ready() 也必须拒用并给出明确诊断
    assert gpu.ocr_ready() is False
    assert "插件版本不匹配" in gpu.ocr_diagnostic()

    # sync_ort_plugin() 应主动删掉 capi/ 里的残留旧 DLL
    assert components.sync_ort_plugin() is False
    assert not stale_dll.exists()

    # status() 必须明确标出 needs_update=True
    st = next(x for x in components.status()["components"] if x["name"] == "cuda-ocr")
    assert st["installed"] is False and st["needs_update"] is True and st["installed_ort"] is None and st["current_ort"] == "1.32.0"


def test_pick_wheel_prefers_current_python_abi(monkeypatch):
    """同版本同时提供 cp311 与 cp312 wheel 时，在 Python 3.12 上必须优先选 cp312（避免拉到 cp311 触发 providers_shared.dll 时间戳冲突）。"""
    import io

    html = (
        '<a href="onnxruntime_gpu-1.32.0-cp311-cp311-win_amd64.whl">cp311</a>'
        '<a href="onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl">cp312</a>'
        '<a href="onnxruntime_gpu-1.32.0-cp313-cp313-win_amd64.whl">cp313</a>'
    ).encode()

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(components.urllib.request, "urlopen", lambda req, timeout=30: FakeResp(html))
    ver, url = components._pick_wheel("https://example.invalid/simple", "onnxruntime-gpu", "==1.32.0")
    cur_cp = f"cp{components.sys.version_info.major}{components.sys.version_info.minor}"
    assert ver == "1.32.0" and cur_cp in url


def test_place_renames_locked_dll_aside_and_succeeds(tmp_path, monkeypatch):
    """Windows 上目标 DLL 被进程占用导致 os.replace 抛 PermissionError 时，
    _place 先将旧文件重命名为 *.old.* 再放入新文件（下次启动清理），不再阻塞安装。"""
    src = tmp_path / "new.dll"
    dst = tmp_path / "cudart64_13.dll"
    src.write_bytes(b"new_cuda_135")
    dst.write_bytes(b"old_cuda_134_locked")

    real_replace = components.os.replace

    def locked_if_exists(a, b):
        if Path(b) == dst and dst.exists():
            raise PermissionError(32, "in use")
        return real_replace(a, b)

    monkeypatch.setattr(components.os, "replace", locked_if_exists)
    assert components._place(src, dst) is True
    assert dst.read_bytes() == b"new_cuda_135"
    olds = list(tmp_path.glob("cudart64_13.dll.old.*"))
    assert len(olds) == 1 and olds[0].read_bytes() == b"old_cuda_134_locked"


def test_preload_cuda_ocr_dlls_loads_cudnn_cnn_and_runtime_helpers(tmp_path, monkeypatch):
    """Windows 启动预加载 cuda-ocr 时必须按绝对路径把 cudnn_cnn64_9.dll 与 nvJitLink/nvrtc 一并预加载，
    避免 ORT preload_dlls 遗漏 cudnn_cnn64_9.dll 导致与 cuda-asr（CUDA 12 版 cuDNN 9）混载触发 CUDNN_FE failure 11。"""
    import ctypes
    from nyasub import env as env_mod

    for name in (
        "cudart64_13.dll",
        "nvJitLink_130_0.dll",
        "nvrtc64_130_0.dll",
        "cudnn_ops64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn64_9.dll",
    ):
        (tmp_path / name).write_bytes(b"dll")

    loaded = []
    monkeypatch.setattr(ctypes, "CDLL", lambda p: loaded.append(Path(p)))

    env_mod._preload_cuda_ocr_dlls(tmp_path, pre=True)
    pre_names = [p.name for p in loaded]
    assert "cudart64_13.dll" in pre_names
    assert "nvJitLink_130_0.dll" in pre_names
    assert "nvrtc64_130_0.dll" in pre_names
    assert all(p.parent == tmp_path for p in loaded)

    loaded.clear()
    env_mod._preload_cuda_ocr_dlls(tmp_path, pre=False)
    post_names = [p.name for p in loaded]
    assert "cudnn_cnn64_9.dll" in post_names
    assert "cudnn_ops64_9.dll" in post_names
    assert "cudnn_graph64_9.dll" in post_names
    assert "cudnn64_9.dll" in post_names
    assert all(p.parent == tmp_path for p in loaded)
