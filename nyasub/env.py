"""运行环境：控制台 UTF-8、CUDA DLL 路径、日志、用户数据目录。"""
import contextvars
import glob
import os
import sys
import threading
from pathlib import Path

_done = False


def _preload_cuda_ocr_dlls(cuda_ocr_dir: Path, pre: bool = False):
    """按绝对路径预加载 cuda-ocr 目录内的 CUDA 13 / cuDNN 9 附属 DLL。

    onnxruntime.preload_dlls() 在 Windows 上遗漏了 cudnn_cnn64_9.dll 以及 nvJitLink / nvrtc：
    当同时装有 cuda-asr（CUDA 12 版 cuDNN 9）时，AddDllDirectory 搜索顺序未定义，
    Conv 运行期动态加载 cudnn_cnn64_9.dll 可能误加载到 cuda-asr 的不同版本，触发 CUDNN_FE failure 11。
    """
    import ctypes

    if pre:
        patterns = ("cudart64_*.dll", "nvJitLink_*.dll", "nvrtc-builtins64_*.dll", "nvrtc64_*.dll", "curand64_*.dll")
    else:
        patterns = ("cudnn_ops64_9.dll", "cudnn_graph64_9.dll", "cudnn_cnn64_9.dll", "cudnn*.dll")
    loaded = set()
    for pat in patterns:
        for p in sorted(cuda_ocr_dir.glob(pat)):
            key = p.name.lower()
            if key in loaded or not p.is_file():
                continue
            loaded.add(key)
            try:
                ctypes.CDLL(str(p))
            except OSError:
                pass


def setup():
    global _done
    if _done:
        return
    _done = True
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")  # 屏蔽 onnxruntime 的噪声日志
    if getattr(sys, "frozen", False):  # 打包后：随程序附带的 ffmpeg
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        if (base / "ffmpeg").is_dir():
            os.environ["PATH"] = str(base / "ffmpeg") + os.pathsep + os.environ.get("PATH", "")
    if sys.platform == "darwin":
        # macOS 桌面应用（.app）启动时 PATH 只有 /usr/bin:/bin，补上常见工具目录（Homebrew / ~/.local/bin）
        cur_parts = os.environ.get("PATH", "").split(os.pathsep)
        extra = [str(p) for p in (Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path.home() / ".local" / "bin")
                 if p.is_dir() and str(p) not in cur_parts]
        if extra:
            os.environ["PATH"] = os.pathsep.join(cur_parts + extra)
    sp_dirs = set()
    comp_dirs = set()
    cuda_ocr_dir = None
    ort_mismatch = False
    if os.name == "nt":
        from . import components as _comp

        # 1) 启动前清理：无 component.json 的半移除残留目录（上次点“移除”时 DLL 被占用未删净）及 *.old.* 备份
        comp = home() / "components"
        if comp.is_dir():
            for sub in list(comp.iterdir()):
                if not sub.is_dir():
                    continue
                if not (sub / "component.json").is_file():
                    import shutil

                    shutil.rmtree(sub, ignore_errors=True)
                    continue
                for stale in sub.glob("*.old.*"):
                    try:
                        stale.unlink()
                    except OSError:
                        pass

        # 2) 必须在 import onnxruntime 之前完成插件自愈与过期插件清理（ORT 1.32+ 导入即尝试加载 capi 插件）
        _comp.sync_ort_plugin()
        ort_mismatch, _ = _comp.cuda_plugin_mismatch()

        # 3) 仅加载有效且版本匹配的组件 DLL 目录（版本不匹配时不加载 cuda-ocr，避免锁住旧 DLL 阻碍用户点“更新安装”）
        roots = [p for p in sys.path if p.endswith("site-packages")]
        for sp in roots:
            sp_dirs |= {os.path.dirname(p) for p in glob.glob(os.path.join(sp, "nvidia", "**", "*.dll"), recursive=True)}
        if comp.is_dir():
            for sub in comp.iterdir():
                if not sub.is_dir() or not (sub / "component.json").is_file():
                    continue
                if sub.name == "cuda-ocr" and ort_mismatch:
                    continue
                if sub.name == "cuda-ocr":
                    cuda_ocr_dir = sub
                comp_dirs |= {os.path.dirname(p) for p in glob.glob(str(sub / "**" / "*.dll"), recursive=True)}
        # cuda-ocr（CUDA 13 + cuDNN 9-cu13）放到最后 prepend，使其在 PATH 中优先于 cuda-asr（CUDA 12 cuDNN 9-cu12）
        ordered = sorted(sp_dirs | comp_dirs, key=lambda p: (1 if cuda_ocr_dir and Path(p) == cuda_ocr_dir else 0, p))
        for d in ordered:
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    try:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        # 仅在装有版本匹配的 cuda-ocr（按绝对路径加载避免与 cuda-asr 的 CUDA 12 cudnn64_9.dll 冲突）
        # 或开发环境 site-packages/nvidia 存在时才预加载 CUDA/cuDNN DLL
        if hasattr(ort, "preload_dlls") and os.name == "nt" and not ort_mismatch:
            if cuda_ocr_dir is not None:
                _preload_cuda_ocr_dlls(cuda_ocr_dir, pre=True)
                ort.preload_dlls(directory=str(cuda_ocr_dir))
                _preload_cuda_ocr_dlls(cuda_ocr_dir, pre=False)
            elif sp_dirs:
                ort.preload_dlls(directory="")
    except Exception:
        pass


def home() -> Path:
    """用户数据目录：全局配置、作品（series）、GPU 组件。可用 NYASUB_HOME 覆盖。"""
    if os.environ.get("NYASUB_HOME"):
        return Path(os.environ["NYASUB_HOME"])
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "NyaSubFusion"
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "NyaSubFusion"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "nyasub"


_listeners = []


def on_event(fn):
    """订阅事件（服务层用来推送到界面）。fn(event: dict) 会在发出事件的线程里调用。"""
    _listeners.append(fn)


def off_event(fn):
    if fn in _listeners:
        _listeners.remove(fn)


def emit(event: dict):
    for fn in list(_listeners):
        try:
            fn(event)
        except Exception:
            pass


def log(*args):
    msg = " ".join(str(a) for a in args)
    try:
        print("[nyasub]", msg, flush=True)
    except (OSError, ValueError):
        pass  # 标准输出已经关了（比如桌面壳退出了），不影响运行
    stage = current_stage()
    lines = getattr(_local, "stage_lines", None)
    if lines is not None:
        lines.append(msg)
    emit({"type": "log", "msg": msg, **({"stage": stage} if stage else {})})


def set_stage(name):
    """流水线开始 / 结束一个步骤时调用：之后的日志带上这个步骤名，并记下来（存成这一步的日志）。"""
    _local.stage = name
    _local.stage_lines = [] if name else None


def current_stage():
    return getattr(_local, "stage", None)


def stage_lines():
    return list(getattr(_local, "stage_lines", None) or [])


_last_progress = {}


def progress(done, total, label="", stage=None, every=1.0):
    """长步骤的进度（界面的步骤图上显示百分比）。every 秒内只发一次，最后一次（done >= total）一定发。"""
    import time

    stage = stage or current_stage()
    key = (stage, label)
    now = time.time()
    if total and 0 < done < total and now - _last_progress.get(key, 0) < every:
        return
    _last_progress[key] = now
    emit({"type": "progress", "stage": stage, "label": label, "done": round(float(done), 1), "total": round(float(total), 1)})


_job = None


_children_lock = threading.Lock()
_children = set()
_posix_cleanup_installed = False


def register_child(proc):
    """登记由内核启动的外部子进程（如 ffmpeg），退出时统一回收。"""
    if proc is None:
        return
    with _children_lock:
        _children.add(proc)


def unregister_child(proc):
    if proc is None:
        return
    with _children_lock:
        _children.discard(proc)


def terminate_children():
    """结束所有已登记且仍在运行的子进程，避免内核退出后留下孤儿 ffmpeg。"""
    with _children_lock:
        procs = list(_children)
        _children.clear()
    for p in procs:
        try:
            if p.poll() is None:
                p.kill()
        except Exception:
            pass
    for p in procs:
        try:
            p.wait(timeout=2)
        except Exception:
            pass


def kill_children_on_exit():
    """Windows：把自己放进一个“关闭即结束”的作业对象；macOS/Linux：注册退出与信号钩子清理子进程。
    内核退出（包括被桌面壳强行结束、崩溃）时，它启动的 ffmpeg 之类的子进程也一起结束，不会留在后台继续转码。"""
    global _job, _posix_cleanup_installed
    if os.name != "nt":
        if not _posix_cleanup_installed:
            import atexit
            import signal

            _posix_cleanup_installed = True
            atexit.register(terminate_children)
            for sig in (signal.SIGTERM, signal.SIGINT):
                prev = signal.getsignal(sig)

                def _handler(signum, frame, _prev=prev):
                    terminate_children()
                    if callable(_prev):
                        _prev(signum, frame)
                    elif _prev == signal.SIG_DFL:
                        signal.signal(signum, signal.SIG_DFL)
                        os.kill(os.getpid(), signum)

                try:
                    signal.signal(sig, _handler)
                except ValueError:
                    pass  # 非主线程时跳过
        return
    if _job is not None:
        return
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Io(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("Read", "Write", "Other", "ReadBytes", "WriteBytes", "OtherBytes")]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", Io), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        info = Extended()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) \
                and k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            _job = job  # 句柄一直开着；进程结束时系统关闭它，作业里的进程随之结束
    except Exception:
        pass


# ---------------- 取消 ----------------
class Cancelled(Exception):
    """用户取消（停止按钮、队列里取消）。"""


_local = threading.local()
_op_ctx: contextvars.ContextVar[dict | None] = contextvars.ContextVar("nyasub_op", default=None)


def push_op(op_id: str, cancel: threading.Event | None = None, pid: str | None = None):
    """在当前请求上下文里绑定一个交互任务（跨 async middleware → 线程池自动透传）。返回 reset token。"""
    return _op_ctx.set({"id": op_id, "cancel": cancel, "pid": pid})


def pop_op(token):
    _op_ctx.reset(token)


def current_op() -> dict | None:
    return _op_ctx.get()


def op_stage(detail: str, done: float | None = None, total: float | None = None):
    """向界面推送交互式耗时请求的当前阶段（仅当请求绑定了 op_id 时生效）。"""
    op = _op_ctx.get()
    if not op:
        return
    ev: dict = {"type": "op", "id": op["id"], "detail": detail}
    if op.get("pid"):
        ev["pid"] = op["pid"]
    if done is not None:
        ev["done"] = round(float(done), 1)
    if total is not None:
        ev["total"] = round(float(total), 1)
    emit(ev)


def set_cancel(event):
    """给当前线程设置取消标志（threading.Event 或 None）。流水线开始时设置。"""
    _local.cancel = event


def cancel_event():
    """当前线程的取消标志（交给工作线程用：在工作线程里 set_cancel(它)，check_cancel 就也能停下）。"""
    ev = getattr(_local, "cancel", None)
    if ev is not None:
        return ev
    op = _op_ctx.get()
    return op.get("cancel") if op else None


def set_fresh(on):
    """当前线程这一步不读以前的请求缓存（True=全部重请求；时间戳=只复用该时刻之后新写入的缓存）。"""
    if isinstance(on, (int, float)) and not isinstance(on, bool) and on > 0:
        _local.fresh = float(on)
    else:
        _local.fresh = bool(on)


def fresh():
    return getattr(_local, "fresh", False)


def cache_valid(path) -> bool:
    """缓存文件存在且在当前重做策略下可用（时间戳模式下，重做开始之后新写入的缓存可复用）。"""
    p = Path(path)
    if not p.exists():
        return False
    f = fresh()
    if not f:
        return True
    if f is True:
        return False
    return p.stat().st_mtime > f


def check_cancel():
    """长循环里调用：当前线程或交互任务的取消标志已设置就抛 Cancelled。语音识别每段、画面字每帧、大模型每次请求前都会检查。"""
    ev = cancel_event()
    if ev is not None and ev.is_set():
        raise Cancelled()
