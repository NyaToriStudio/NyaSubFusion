"""本地服务：界面通过 HTTP / WebSocket 调内核。

- 只监听 127.0.0.1；设置了 token 时，/api 和 /ws 都要带 token（桌面壳启动内核时传入）。
- 运行流水线放在后台线程里，事件（步骤开始/完成、日志）通过 WebSocket 推给界面。
- 编辑字幕、改读音、改样式这类操作只重做注音 / 输出，几百毫秒内返回。
"""
import asyncio
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import tomllib
from contextlib import asynccontextmanager
from glob import escape as glob_escape
from pathlib import Path

import tomli_w
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import __version__, env, lang
from ..core import config as config_mod
from ..core import pipeline
from ..core import rebase
from ..core.edits import Store as EditStore
from ..core.store import ProjectDir, load_json, save_json

def _web_dist() -> Path:
    """界面文件：NYASUB_WEB_DIST > 打包后的 web/ > 源码里的 web/dist。"""
    if os.environ.get("NYASUB_WEB_DIST"):
        return Path(os.environ["NYASUB_WEB_DIST"])
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "web"
    return Path(__file__).resolve().parents[2] / "web" / "dist"


WEB_DIST = _web_dist()


def _extract_model_modalities(item: dict) -> list[str]:
    """从上游 /models 条目中提取输入模态（如 text / image / audio / video）。"""
    mods: list[str] = []
    arch = item.get("architecture")
    sources: list[object] = [item.get("input_modalities"), item.get("modalities")]
    if isinstance(arch, dict):
        sources.insert(0, arch.get("input_modalities"))
        mod_str = arch.get("modality")
        if isinstance(mod_str, str) and mod_str:
            lhs = mod_str.split("->", 1)[0]
            sources.append([p.strip() for p in lhs.split("+")])
    for src in sources:
        if isinstance(src, str):
            parts = [p.strip().lower() for p in src.split("+") if p.strip()]
        elif isinstance(src, list):
            parts = [str(p).strip().lower() for p in src if isinstance(p, str) and p.strip()]
        else:
            continue
        for p in parts:
            if p and p not in mods:
                mods.append(p)
    return mods


def _parse_openai_models(payload: object) -> list[dict]:
    """解析 OpenAI / OpenRouter / 中转站返回的 /models JSON。"""
    if isinstance(payload, dict):
        raw = payload.get("data")
        if not isinstance(raw, list):
            raw = payload.get("models")
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = None
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    models: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or item.get("name") or "").strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        name = str(item.get("name") or "").strip() or mid
        entry: dict = {"id": mid, "name": name}
        mods = _extract_model_modalities(item)
        if mods:
            entry["modalities"] = mods
        ctx = item.get("context_length") or item.get("context_window")
        if not ctx and isinstance(item.get("top_provider"), dict):
            ctx = item["top_provider"].get("context_length")
        if isinstance(ctx, int) and ctx > 0:
            entry["context_length"] = ctx
        owned = item.get("owned_by")
        if isinstance(owned, str) and owned.strip():
            entry["owned_by"] = owned.strip()
        models.append(entry)
    models.sort(key=lambda m: m["id"].lower())
    return models


def _fetch_openai_models(base_url: str, key: str) -> dict:
    """请求 OpenAI 兼容接口的 GET /models 并归一化模型列表。"""
    import httpx

    clean_base = base_url.strip().rstrip("/")
    if not clean_base:
        return {"ok": False, "error": "请先填写接口地址", "models": []}
    url = clean_base if clean_base.endswith("/models") else f"{clean_base}/models"
    headers = {"User-Agent": f"NyaSubFusion/{__version__}", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        for attempt in range(4):
            try:
                with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                    resp = client.get(url, headers=headers)
                break
            except httpx.TransportError:
                # 代理或 TUN 在 TLS 握手阶段偶发 EOF 断连，仅对传输层错误做短退避重试
                if attempt < 3:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise
        if resp.status_code >= 400:
            msg = ""
            try:
                err_body = resp.json()
                if isinstance(err_body, dict):
                    err_obj = err_body.get("error")
                    if isinstance(err_obj, dict):
                        msg = str(err_obj.get("message") or "")
                    elif isinstance(err_obj, str):
                        msg = err_obj
                    msg = msg or str(err_body.get("message") or err_body.get("detail") or "")
            except Exception:
                pass
            detail = (msg or resp.text or resp.reason_phrase or "请求失败").strip()[:200]
            return {"ok": False, "error": f"HTTP {resp.status_code}：{detail}", "models": []}
        data = resp.json()
        models = _parse_openai_models(data)
        if not models:
            return {"ok": False, "error": "接口未返回可用模型列表", "models": []}
        return {"ok": True, "models": models, "error": ""}
    except Exception as e:
        return {"ok": False, "error": str(e)[:300], "models": []}


# ---------------- 项目登记 ----------------


def _registry_path():
    return env.home() / "projects.json"


def _pid(video):
    return hashlib.sha1(str(Path(video).resolve()).lower().encode("utf-8")).hexdigest()[:12]


class Projects:
    def __init__(self):
        self.lock = threading.Lock()

    def all(self):
        return load_json(_registry_path(), {"projects": []})["projects"]

    def get(self, pid):
        p = next((x for x in self.all() if x["id"] == pid), None)
        if not p:
            raise HTTPException(404, "没有这个项目")
        return p

    def add(self, video, workdir=None):
        video = str(Path(video).resolve())
        if not os.path.isfile(video):
            raise HTTPException(400, f"找不到文件：{video}")
        pid = _pid(video)
        with self.lock:
            old = next((x for x in self.all() if x["id"] == pid), {})
            items = [x for x in self.all() if x["id"] != pid]
            # 从“最近项目”再打开不带项目目录：沿用上次的，不然自定义的项目目录会悄悄变回视频旁边的默认目录
            entry = {"id": pid, "video": video, "workdir": workdir or old.get("workdir"), "opened": int(time.time())}
            items.insert(0, entry)
            save_json(_registry_path(), {"projects": items[:50]})
        return entry

    def remove(self, pid):
        """只从“最近项目”里去掉，不删任何文件。"""
        with self.lock:
            items = [x for x in self.all() if x["id"] != pid]
            save_json(_registry_path(), {"projects": items})


# ---------------- 后台任务与事件 ----------------


class Job:
    def __init__(self, pid):
        self.pid = pid
        self.status = "running"   # running / done / failed / waiting / cancelled
        self.error = None
        self.started = time.time()
        self.thread = None
        self.cancel = None        # threading.Event：取消（长步骤在循环里检查，几秒内停下）


class Hub:
    """把内核线程里发出的事件转给订阅了这个项目的 WebSocket。"""

    def __init__(self):
        self.loop = None
        self.subs: dict[str, set] = {}
        self.jobs: dict[str, Job] = {}
        self.backlog: dict[str, list] = {}
        self.rounds: dict[str, dict] = {}  # 每个项目这一轮的步骤（日志多了 backlog 会截掉开头，单独留一份）
        self.threads: dict[int, str] = {}  # 线程 → 项目
        self.ops: dict[str, threading.Event] = {}  # 交互式耗时请求 op_id → 取消标志
        self._ops_lock = threading.Lock()
        env.on_event(self._on_event)

    def register_op(self, op_id: str) -> threading.Event:
        ev = threading.Event()
        with self._ops_lock:
            self.ops[op_id] = ev
        return ev

    def unregister_op(self, op_id: str):
        with self._ops_lock:
            self.ops.pop(op_id, None)

    def cancel_op(self, op_id: str) -> bool:
        with self._ops_lock:
            ev = self.ops.get(op_id)
        if ev is not None:
            ev.set()
            return True
        return False

    def _on_event(self, ev):
        if ev.get("type") == "op":
            self.publish("_ops", ev)
            return
        pid = self.threads.get(threading.get_ident())
        if pid:
            self.publish(pid, ev)

    def publish(self, pid, ev):
        ev = dict(ev, t=round(time.time(), 3))
        log = self.backlog.setdefault(pid, [])
        log.append(ev)
        if ev.get("type") == "round":
            self.rounds[pid] = ev
        del log[:-2000]
        if self.loop:
            for q in list(self.subs.get(pid, ())):
                self.loop.call_soon_threadsafe(q.put_nowait, ev)

    def start(self, pid, fn, cancel=None):
        job = self.jobs.get(pid)
        if job and job.status == "running":
            raise HTTPException(409, "这个项目正在运行")
        job = Job(pid)
        job.cancel = cancel
        self.jobs[pid] = job
        self.backlog[pid] = []
        self.rounds.pop(pid, None)

        def run():
            self.threads[threading.get_ident()] = pid
            try:
                result = fn()
                job.status = "waiting" if getattr(result, "waiting", False) else "done"
            except pipeline.Cancelled:
                job.status = "cancelled"
                env.log("已取消")
            except Exception as e:
                job.status, job.error = "failed", str(e)
                env.log(f"运行失败：{e}")
            finally:
                self.publish(pid, {"type": "job", "status": job.status, "error": job.error})
                self.threads.pop(threading.get_ident(), None)

        job.thread = threading.Thread(target=run, daemon=True, name=f"nyasub-{pid}")
        job.thread.start()
        return job

    def status(self, pid):
        job = self.jobs.get(pid)
        return {"status": job.status, "error": job.error, "started": job.started} if job else None


# ---------------- 应用 ----------------


def create_app(token: str | None = None) -> FastAPI:
    projects = Projects()
    hub = Hub()
    proxy_jobs: dict[str, dict] = {}  # 项目 → {"status": building / failed, "done", "total", "error"}
    bc_peeks: set[str] = set()        # 正在后台看数据流里有没有 4K 广播字幕的项目

    def peek_broadcast(pid, run, meta):
        if pid in bc_peeks:
            return
        bc_peeks.add(pid)

        def go():
            try:
                run.peek_ttml(meta)
            except Exception as e:
                env.log(f"检查广播字幕失败：{e}")
            finally:
                bc_peeks.discard(pid)
        threading.Thread(target=go, daemon=True, name=f"nyasub-bcpeek-{pid}").start()

    @asynccontextmanager
    async def lifespan(_app):
        hub.loop = asyncio.get_running_loop()

        def quiet(loop, ctx):
            # 浏览器拖动视频时会中断分段请求，Windows 上会报 ConnectionResetError，属于正常现象
            if isinstance(ctx.get("exception"), ConnectionResetError):
                return
            loop.default_exception_handler(ctx)
        hub.loop.set_exception_handler(quiet)
        yield
        env.off_event(hub._on_event)

    app = FastAPI(title="NyaSubFusion", version=__version__, lifespan=lifespan)

    @app.exception_handler(env.Cancelled)
    async def _on_cancelled(_request: Request, _exc: env.Cancelled):
        return JSONResponse({"detail": "已取消"}, status_code=499)

    @app.exception_handler(TimeoutError)
    async def _on_timeout(_request: Request, exc: TimeoutError):
        return JSONResponse({"detail": f"请求超时：{exc}"}, status_code=504)

    @app.exception_handler(RuntimeError)
    async def _on_runtime_error(_request: Request, exc: RuntimeError):
        return JSONResponse({"detail": str(exc) or "操作失败"}, status_code=400)

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        if token and request.url.path.startswith("/api") and \
                request.headers.get("x-nyasub-token") != token and request.query_params.get("token") != token:
            return JSONResponse({"detail": "token 不对"}, status_code=401)
        op_id = (request.headers.get("x-nyasub-op") or "").strip()
        if not op_id:
            return await call_next(request)
        m = re.match(r"^/api/projects/([^/]+)/", request.url.path)
        pid = m.group(1) if m else None
        cancel_ev = hub.register_op(op_id)
        tok = env.push_op(op_id, cancel=cancel_ev, pid=pid)
        try:
            return await call_next(request)
        finally:
            env.pop_op(tok)
            hub.unregister_op(op_id)

    @app.post("/api/ops/{op_id}/cancel")
    def cancel_op(op_id: str):
        """取消正在进行的交互式耗时请求（新建翻译、重译、重听、重复句一致性检查等）。"""
        hit = hub.cancel_op(op_id)
        if hit:
            hub.publish("_ops", {"type": "op", "id": op_id, "detail": "正在取消…"})
        return {"ok": True, "cancelled": hit}

    # ---------- 工具 ----------
    def project_paths(pid):
        p = projects.get(pid)
        proj = ProjectDir(p["video"], p.get("workdir"))
        return p, proj

    def load_cfg(proj):
        return config_mod.load(None, proj / "project.toml")

    def make_run(pid, until="render", redo=(), translate=None):
        p, proj = project_paths(pid)
        cfg, files = load_cfg(proj)
        opts = pipeline.Options(until=until, redo=set(redo), translate=translate, workdir=p.get("workdir"))
        return pipeline.Run(p["video"], cfg, opts, files)

    _probe_locks_guard = threading.Lock()
    _probe_locks: dict[str, threading.Lock] = {}
    _deep_probes: set[str] = set()

    def _start_deep_probe(lock_key: str, cache_file: Path, sig: str, video: str):
        with _probe_locks_guard:
            if lock_key in _deep_probes:
                return
            _deep_probes.add(lock_key)

        def go():
            from ..sources import media

            try:
                info = media.probe(video, deep_subs=True)
                if sig and isinstance(info, dict):
                    save_json(cache_file, {"key": sig, "meta": info, "complete": True})
            except Exception as e:
                env.log(f"后台探测延迟广播字幕失败：{e}")
            finally:
                with _probe_locks_guard:
                    _deep_probes.discard(lock_key)

        threading.Thread(target=go, daemon=True, name="nyasub-deep-probe").start()

    def _probe_cached(proj: ProjectDir, video: str):
        """未运行项目前的快速媒体探测 + 磁盘缓存：
        - 首次打开只做基础 ffprobe（~0.3s），立即返回画面/时长/音轨信息，不卡界面；
        - 若存在可能是延迟广播字幕的 data_streams，转入后台线程深度扫描并更新 media/probe_cache.json；
        - 再次打开直接命中缓存（<1ms）。"""
        from ..sources import media

        vp = Path(video)
        try:
            st = vp.stat()
            sig = f"{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            sig = ""
        cache_file = proj.media("probe_cache.json")
        lock_key = os.path.normcase(os.path.abspath(str(cache_file)))
        if sig:
            rec = load_json(cache_file)
            if isinstance(rec, dict) and rec.get("key") == sig and isinstance(rec.get("meta"), dict):
                meta = rec["meta"]
                if not rec.get("complete", True) and meta.get("delayed_subs_pending"):
                    _start_deep_probe(lock_key, cache_file, sig, video)
                return meta
        with _probe_locks_guard:
            lk = _probe_locks.setdefault(lock_key, threading.Lock())
        with lk:
            if sig:
                rec = load_json(cache_file)
                if isinstance(rec, dict) and rec.get("key") == sig and isinstance(rec.get("meta"), dict):
                    meta = rec["meta"]
                    if not rec.get("complete", True) and meta.get("delayed_subs_pending"):
                        _start_deep_probe(lock_key, cache_file, sig, video)
                    return meta
            info = media.probe(video, deep_subs=False)
            pending = bool(isinstance(info, dict) and info.get("delayed_subs_pending"))
            if sig and isinstance(info, dict):
                try:
                    save_json(cache_file, {"key": sig, "meta": info, "complete": not pending})
                except OSError:
                    pass
            if pending:
                _start_deep_probe(lock_key, cache_file, sig, video)
            return info

    def summary(pid):
        p, proj = project_paths(pid)
        run = make_run(pid)
        run.load_state()
        from ..sources import media

        meta = run.results.get("probe")
        if not meta:  # 还没运行过：快速探测一次并缓存，延迟广播字幕扫描放后台
            try:
                meta = _probe_cached(proj, p["video"])
            except Exception:
                meta = None
        probe_check = "checking" if isinstance(meta, dict) and meta.get("delayed_subs_pending") else "done"
        playable = media.browser_playable(p["video"], meta) if meta else None
        # 字幕来自广播：能输出“广播字幕原样”。还没读字幕时也预先判断（2K 看字幕轨，4K 在后台看一眼数据流）
        bs = run._broadcast_source(meta, guess=True) if meta else None
        bc_check = "done"
        if bs and bs[0] == "peek":
            bs, bc_check = None, "checking"
            peek_broadcast(pid, run, meta)
        from ..core import usage as usage_mod

        return {
            "id": pid, "video": p["video"], "name": Path(p["video"]).name, "workdir": str(proj.root),
            "meta": meta, "src": run.src, "plan": (plan := run.plan()), "render": run.render_status(plan), "job": hub.status(pid),
            "usage": usage_mod.load(proj.root),
            "config_files": run.config_files, "outputs": run.output_names(),
            "videos": {m: n for m, n in run.video_names().items() if Path(p["video"]).with_name(n).exists()},
            # source：ttml / arib；file：已经输出了的文件名；broadcast_check：checking = 还在看数据流
            "broadcast": ({"source": bs[0], "file": run.broadcast_name() if Path(p["video"]).with_name(run.broadcast_name()).exists() else None}
                          if bs else None),
            "broadcast_check": bc_check,
            "probe_check": probe_check,
            "queued": queue.waiting(pid),  # 还在任务队列里排队：{"item", "kind", "ahead"}
            "failed": queue.last_failed(pid),  # 最近一次任务失败了（程序重启过也有）：页头运行条直接显示原因
            "proxy": "direct" if playable else ("ready" if proj.media(media.PROXY_NAME).exists()
                                                or media.hls_state(proj.media(media.HLS_DIR), float((meta or {}).get("duration") or 0))["complete"]
                                                else proxy_jobs.get(pid, {}).get("status", "none")),
        }

    @app.get("/api/projects/{pid}/usage")
    def get_usage(pid: str):
        from ..core import usage as usage_mod

        return usage_mod.load(make_run(pid).proj.root)

    @app.delete("/api/projects/{pid}/usage")
    def clear_usage(pid: str):
        from ..core import usage as usage_mod

        return usage_mod.reset(make_run(pid).proj.root)

    # ---------- 基本 ----------
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__,
                "running": [pid for pid, j in hub.jobs.items() if j.status == "running"]}

    @app.post("/api/shutdown")
    def shutdown():
        """桌面壳关闭前调用：优雅退出。"""
        server = getattr(app.state, "server", None)
        running = [pid for pid, j in hub.jobs.items() if j.status == "running"]
        if hub.loop:  # 先让所有 WebSocket 正常断开，免得关闭时被强制取消
            for qs in hub.subs.values():
                for q in list(qs):
                    hub.loop.call_soon_threadsafe(q.put_nowait, None)
        from ..llm import cli_backend

        cli_backend.close_all()
        env.terminate_children()
        if server:
            server.should_exit = True
        return {"ok": True, "running": running}

    # ---------- 全局设置（用户配置 + 凭据库） ----------
    def _user_cfg_path():
        return env.home() / "config.toml"

    def _ep_summary(eff, purpose="translate"):
        ep = eff.endpoint(purpose)
        return {**{k: v for k, v in ep.items() if k != "key"}, "kind": ep.get("kind", "openai")}

    @app.get("/api/settings")
    def get_settings():
        from .. import secrets
        from ..llm import cli_backend

        path = _user_cfg_path()
        raw = config_mod.read_toml(path) if path.exists() else {}
        eff, _ = config_mod.load(None)
        return {"user_config": raw, "effective": eff.model_dump(mode="json"), "path": str(path),
                "keys": {p.name: bool(secrets.get(p.name)) for p in eff.llm.providers},
                "env_keys": {p.name: bool(p.api_key_env and os.environ.get(p.api_key_env)) for p in eff.llm.providers},
                "keyring": secrets.available(),
                "translate": _ep_summary(eff, "translate"),
                "organize": _ep_summary(eff, "organize"),
                "vision": _ep_summary(eff, "vision"),
                "cli": {k: cli_backend.detect_cli(k, check_version=False) for k in ("agy", "codex")}}

    @app.put("/api/settings")
    def put_settings(body: dict = Body(...)):
        raw = _clean(body.get("user_config") or {})
        for p in raw.get("llm", {}).get("providers", []):
            p.pop("api_key", None)  # Key 只进凭据库，不写进配置文件
        try:
            config_mod.Config.model_validate(raw)
        except Exception as e:
            raise HTTPException(400, f"设置不合法：{e}")
        path = _user_cfg_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tomli_w.dumps(raw), encoding="utf-8")
        return get_settings()

    @app.put("/api/settings/keys/{name}")
    def put_key(name: str, body: dict = Body(...)):
        from .. import secrets

        key = (body.get("key") or "").strip()
        if not key:
            raise HTTPException(400, "Key 是空的")
        secrets.set(name, key)
        return {"ok": True}

    @app.delete("/api/settings/keys/{name}")
    def delete_key(name: str):
        from .. import secrets

        secrets.delete(name)
        return {"ok": True}

    @app.post("/api/settings/models")
    def provider_models(body: dict = Body(...)):
        """统一获取接口可用模型：支持 OpenAI 兼容 /models 与本机 CLI（agy / codex）。"""
        from .. import secrets
        from ..llm import cli_backend

        eff, _ = config_mod.load(None)
        p = next((x for x in eff.llm.providers if x.name == body.get("name")), None)
        kind = (body.get("kind") or (p.kind if p else "openai")).strip()
        if kind in ("agy", "codex"):
            command = body.get("command") if "command" in body else (p.command if p else "")
            return cli_backend.list_cli_models(kind, command or "")
        if kind != "openai":
            raise HTTPException(400, f"不支持的接口类型：{kind}")

        base_url = str(body.get("base_url") or (p.base_url if p else "")).strip()
        env_name = str(body.get("api_key_env") or (p.api_key_env if p else "")).strip()
        key = str(
            body.get("key")
            or (secrets.get(p.name) if p else "")
            or (os.environ.get(env_name, "") if env_name else "")
        ).strip()
        return _fetch_openai_models(base_url, key)

    @app.post("/api/settings/cli/models")
    def cli_models(body: dict = Body(...)):
        """探测本机 CLI 路径、版本和当前登录账号可用的模型列表。"""
        from ..llm import cli_backend

        kind = (body.get("kind") or "").strip()
        if kind not in ("agy", "codex"):
            raise HTTPException(400, f"不支持的本机 CLI 类型：{kind}")
        return cli_backend.list_cli_models(kind, body.get("command") or "")

    @app.post("/api/settings/test")
    def test_provider(body: dict = Body(...)):
        """测试接口：{"name"} 用已保存的接口，或直接给 {"kind"?, "base_url"?, "command"?, "model", "key"?, "name"?}。"""
        import time as _t

        from .. import secrets
        from ..llm import cli_backend

        eff, _ = config_mod.load(None)
        p = next((x for x in eff.llm.providers if x.name == body.get("name")), None)
        kind = body.get("kind") or (p.kind if p else "openai")
        model = body.get("model") or (p.model if p else "")
        if kind in ("agy", "codex"):
            command = body.get("command") if "command" in body else (p.command if p else "")
            return cli_backend.test_cli_provider(kind, model, command)

        from openai import OpenAI

        base_url = body.get("base_url") or (p.base_url if p else "")
        key = body.get("key") or (secrets.get(p.name) if p else "") or \
            (os.environ.get(p.api_key_env, "") if p and p.api_key_env else "")
        if not (base_url and model and key):
            return {"ok": False, "error": "缺少接口地址、模型或 API Key"}
        t0 = _t.time()
        try:
            client = OpenAI(base_url=base_url, api_key=key, timeout=30, max_retries=0)
            r = client.chat.completions.create(model=model, max_tokens=8,
                                               messages=[{"role": "user", "content": "回复“好”一个字"}])
            return {"ok": True, "ms": int((_t.time() - t0) * 1000), "reply": (r.choices[0].message.content or "")[:40]}
        except Exception as e:
            return {"ok": False, "ms": int((_t.time() - t0) * 1000), "error": str(e)[:300]}

    @app.get("/api/components")
    def get_components():
        from .. import components

        return dict(components.status(), job=hub.status("_components"))

    @app.post("/api/components/{name}")
    def install_component(name: str, body: dict = Body(default={})):
        """后台下载安装；进度通过 /ws/projects/_components 推送。"""
        from .. import components

        if name not in components.manifest():
            raise HTTPException(404, "没有这个组件")
        if body.get("remove"):
            return components.remove(name)
        hub.start("_components", lambda: components.install(name, body.get("index")))
        return {"started": True}

    @app.get("/api/models/local")
    def get_local_models():
        """检查全部本机 ONNX / MLX AI 模型的缓存状态与磁盘占用（零网络请求）。"""
        from .. import local_models

        eff, _ = config_mod.load(None)
        return {"models": local_models.status(download_root=eff.asr.download_root), "job": hub.status("_models")}

    @app.post("/api/models/local/{model_id}/download")
    def download_local_model(model_id: str):
        """后台预下载指定本机 AI 模型；进度通过 /ws/projects/_models 推送。"""
        from .. import local_models

        try:
            local_models._find_spec(model_id)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e
        eff, _ = config_mod.load(None)
        hub.start(
            "_models",
            lambda: local_models.download_model(
                model_id, hf_endpoint=eff.asr.hf_endpoint, download_root=eff.asr.download_root,
            ),
        )
        return {"started": True}

    @app.delete("/api/models/local/{model_id}")
    def delete_local_model(model_id: str):
        from .. import local_models

        eff, _ = config_mod.load(None)
        try:
            models_list = local_models.remove_model(model_id, download_root=eff.asr.download_root)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"models": models_list, "job": hub.status("_models")}

    @app.get("/api/asr_models")
    def asr_models():
        from ..sources.asr_models import catalog

        return catalog()

    @app.get("/api/langs")
    def langs():
        return [{"code": p.code, "name": p.name, "annotations": list(p.annotations), "translit": p.translit_name,
                 "line_chars": p.line_chars, "word_based": p.word_based} for p in lang.available()]

    @app.get("/api/schema/config")
    def schema():
        return config_mod.Config.model_json_schema()

    # ---------- 项目 ----------
    def _brief(p):
        """最近项目列表里一行要显示的：所在文件夹、时长、语言、做到哪一步、输出了几个字幕文件。只读小文件，很快。"""
        import tomllib

        video = Path(p["video"])
        proj_root = Path(p["workdir"]) if p.get("workdir") else video.with_name(video.stem + ".nyasub")
        info = load_json(proj_root / "stages" / "probe.json") or {}
        cfg = {}
        try:
            cfg = tomllib.loads((proj_root / "project.toml").read_text(encoding="utf-8")).get("project", {})
        except Exception:
            pass
        reached = next((n for n in reversed(pipeline.STAGES) if (proj_root / "stages" / f"{n}.json").exists()), None)
        outs = [f.name for f in video.parent.glob(glob_escape(video.stem) + ".*") if f.suffix.lower() in (".ass", ".srt")
                and "-merged." not in f.name] if video.parent.is_dir() else []
        job = hub.status(p["id"])
        return dict(p, name=video.name, folder=video.parent.name, exists=video.is_file(),
                    duration=info.get("duration"), source=cfg.get("source"), targets=cfg.get("targets"),
                    series=cfg.get("series") or "", reached=reached, outputs=outs,
                    running=bool(job and job["status"] == "running"), configured=(proj_root / "project.toml").exists(),
                    failed=queue.last_failed(p["id"]))  # 最近一次任务失败了：库里直接标出来

    @app.get("/api/projects")
    def list_projects():
        return [_brief(p) for p in projects.all()]

    @app.delete("/api/projects/{pid}")
    def forget_project(pid: str):
        projects.remove(pid)
        return list_projects()

    @app.post("/api/projects/{pid}/reveal")
    def reveal_project(pid: str):
        """在资源管理器里打开视频所在的文件夹（选中这个视频）。"""
        import subprocess

        video = Path(projects.get(pid)["video"])
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(video)] if video.exists() else ["explorer", str(video.parent)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(video)])
        else:
            subprocess.Popen(["xdg-open", str(video.parent)])
        return {"ok": True}

    @app.post("/api/projects")
    def open_project(body: dict = Body(...)):
        """打开项目。还没配置过（没有 project.toml）时额外返回探测结果，界面据此显示新建向导。"""
        from ..sources import media

        entry = projects.add(body["path"], body.get("workdir"))
        env.op_stage("探测视频轨、音轨与字幕…")
        out = summary(entry["id"])
        _, proj = project_paths(entry["id"])
        out["configured"] = (proj / "project.toml").exists()
        if not out["configured"]:
            try:
                info = _probe_cached(ProjectDir(entry["video"], entry.get("workdir")), entry["video"])
                out["probe"] = {"duration": info["duration"], "video": info.get("video"), "has_audio": info.get("has_audio"),
                                "subtitles": info.get("subtitles"), "arib_ttml": bool(info.get("data_streams")),
                                "external_subs": make_run(entry["id"]).external_subs()}  # 跳过本工具以前的输出
            except Exception as e:
                out["probe"] = {"error": str(e)}
        return out

    # ---------- 预设（内置的只读；自己的存在用户目录/presets） ----------
    @app.get("/api/presets")
    def get_presets():
        from .. import presets

        return presets.listing()

    def _preset_doc(preset_id):
        from .. import presets

        raw = presets.get_raw(preset_id)
        if raw is None:
            raise HTTPException(404, "没有这个预设")
        eff = config_mod.load(None, None, raw, upgrade=False)[0]
        builtin = not preset_id.startswith(presets.USER)
        return {"id": preset_id, "name": presets.name_of(preset_id), "builtin": builtin,
                "raw": config_mod.with_own_styles(raw, eff) if builtin else raw, "effective": eff.model_dump(mode="json"),
                "factory": {"styles": {k: v.model_dump() for k, v in config_mod.DEFAULT_STYLES.items()},
                            "layouts": {k: v.model_dump() for k, v in config_mod.DEFAULT_LAYOUTS.items()}}}

    def _user_preset(preset_id):
        from .. import presets

        if not preset_id.startswith(presets.USER):
            raise HTTPException(400, "内置预设不能改：先复制成自己的")
        return preset_id[len(presets.USER):]

    @app.get("/api/presets/{preset_id}")
    def get_preset(preset_id: str):
        return _preset_doc(preset_id)

    @app.put("/api/presets/{preset_id}")
    def put_preset(preset_id: str, body: dict = Body(...)):
        from .. import presets

        name = _user_preset(preset_id)
        if not presets.user_file(name).is_file():
            raise HTTPException(404, "没有这个预设")
        _checked(_owned(body.get("raw") or {}), presets.user_file(name))
        presets.save_user(name, body.get("raw") or {})
        return _preset_doc(preset_id)

    @app.post("/api/presets")
    def create_preset(body: dict = Body(...)):
        """新建自己的预设：{"name", "from_pid"（从一集存）| "from_preset"（复制别的预设）, "include": {"process", "output", "langs"}}"""
        from .. import presets

        try:
            name = presets.check_name(body.get("name"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if presets.user_file(name).is_file():
            raise HTTPException(400, f"已经有叫「{name}」的预设了")
        inc = {"process": True, "output": True, "langs": False, **(body.get("include") or {})}
        if body.get("from_pid"):
            _, proj = project_paths(body["from_pid"])
            load_cfg(proj)  # 旧格式先升级
            pf = proj / "project.toml"
            raw = config_mod.read_toml(pf) if pf.exists() else {}
            desc = f"从「{Path(projects.get(body['from_pid'])['video']).stem}」存的"
        elif body.get("from_preset"):
            raw = presets.get_raw(body["from_preset"]) or {}
            desc = f"复制自「{presets.name_of(body['from_preset'])}」"
        else:
            raw, desc = {}, ""
        raw = presets.strip_episode(raw, langs=inc["langs"])
        if not inc["output"]:
            raw.pop("render", None)
        if not inc["process"]:
            raw = {k: v for k, v in raw.items() if k in ("render", "project", "version")}
        _owned(raw)  # 校验
        presets.save_user(name, raw, body.get("desc") if body.get("desc") is not None else desc)
        return {"id": presets.USER + name, "list": presets.listing()}

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: str):
        from .. import presets

        presets.delete_user(_user_preset(preset_id))
        return presets.listing()

    @app.post("/api/presets/{preset_id}/default")
    def default_preset(preset_id: str):
        from .. import presets

        if presets.get_raw(preset_id) is None:
            raise HTTPException(404, "没有这个预设")
        presets.set_default(preset_id)
        return presets.listing()

    @app.post("/api/projects/{pid}/setup")
    def setup_project(pid: str, body: dict = Body(...)):
        """新建向导：{"preset", "source", "targets", "series", "context", "synopsis"} → 写 project.toml。
        一切项目必属作品：若未显式传入 series，自动用视频文件名建同名独立作品。"""
        from .. import presets

        p, _ = project_paths(pid)
        series_name = str(body.get("series") or "").strip() or Path(p["video"]).stem
        cfg = presets.build(body.get("preset") or "custom", body.get("source") or "auto", body.get("targets"),
                            series_name, body.get("context") or "", body.get("synopsis") or "")
        return put_config(pid, {"project": cfg})

    @app.post("/api/projects/{pid}/adopt_series")
    def adopt_series(pid: str, body: dict = Body(default={})):
        """将历史遗留的无所属作品项目一键迁入同名（或指定名）独立作品，无损迁移节目说明与术语表。"""
        from ..core import glossary as gl_mod

        p, proj = project_paths(pid)
        name = str(body.get("series") or "").strip() or Path(p["video"]).stem
        if any(c in name for c in '\\/:*?"<>|'):
            raise HTTPException(400, "作品名不能有 \\ / : * ? \" < > |")
        pf = proj / "project.toml"
        raw = config_mod.read_toml(pf) if pf.exists() else {}
        old_ctx = str((raw.get("project") or {}).get("context") or "").strip()
        raw.setdefault("project", {})["series"] = name
        if pf.exists():
            config_mod.write_backup(pf, "before-adopt-series")
        put_config(pid, {"project": raw})

        # 迁移原有节目说明到作品级 series.toml（仅当作品说明为空时）
        if old_ctx:
            sraw = config_mod.read_series(name)
            if not str((sraw.get("project") or {}).get("context") or "").strip():
                sraw.setdefault("project", {})["context"] = old_ctx
                _write_series(name, sraw)

        # 迁移原有单集术语表到作品级 glossary.json（不覆盖作品已有条目）
        ep_gl = proj / "glossary.json"
        if ep_gl.exists():
            ep_terms = gl_mod.load_series_terms(ep_gl)
            if ep_terms:
                sf = config_mod.series_dir(name) / "glossary.json"
                s_terms = gl_mod.load_series_terms(sf)
                merged = gl_mod.merge_terms(s_terms, ep_terms)
                save_json(sf, {"version": gl_mod.SCHEMA_VERSION, "terms": merged})

        return {"pid": pid, "series": name}

    @app.get("/api/projects/{pid}")
    def get_project(pid: str):
        return summary(pid)

    @app.get("/api/projects/{pid}/plan")
    def get_plan(pid: str):
        run = make_run(pid)
        return run.plan()

    # ---------- 配置 ----------
    @app.get("/api/projects/{pid}/config")
    def get_config(pid: str):
        """project：这一集的设置（project.toml）；effective：这一集合并后实际用的（全局 + 这一集）；
        series：所属作品的默认设置 {"name", "raw"（series.toml）, "effective"（全局 + 作品设置）}，没有所属作品时为 null。
        作品设置只在新建一集时复制过去，和这一集各自独立。"""
        _, proj = project_paths(pid)
        cfg, files = load_cfg(proj)
        pf = proj / "project.toml"
        raw = config_mod.read_toml(pf) if pf.exists() else {}
        name = cfg.project.series
        series = ({"name": name, "raw": config_mod.read_series(name),
                   "effective": config_mod.series_effective(name).model_dump(mode="json")} if name else None)
        return {"project": raw, "effective": cfg.model_dump(mode="json"), "files": files, "series": series,
                "factory": {"styles": {k: v.model_dump() for k, v in config_mod.DEFAULT_STYLES.items()},
                            "layouts": {k: v.model_dump() for k, v in config_mod.DEFAULT_LAYOUTS.items()}}}

    def _owned(raw):
        """存之前写上整套样式和格式版本（没写样式时用现在合并出来的那套）。"""
        raw = _clean(raw or {})
        try:
            eff = config_mod.load(None, None, raw, upgrade=False)[0]
        except Exception as e:
            raise HTTPException(400, f"配置不合法：{e}")
        return config_mod.with_own_styles(raw, eff)

    def _checked(raw, path):
        """先写到临时文件里校验（全局 + 这一份合起来要合法），再写成 path。"""
        tmp = Path(str(path) + ".check")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_text(tomli_w.dumps(_clean(raw)), encoding="utf-8")
            config_mod.load(str(tmp))
        except Exception as e:
            raise HTTPException(400, f"配置不合法：{e}")
        finally:
            if tmp.exists():
                tmp.unlink()
        return tomli_w.dumps(_clean(raw))

    def _series_name(proj, raw=None):
        pf = proj / "project.toml"
        raw = raw if raw is not None else (config_mod.read_toml(pf) if pf.exists() else {})
        return ((raw.get("project") or {}).get("series") or "").strip()

    @app.put("/api/projects/{pid}/config")
    def put_config(pid: str, body: dict = Body(...)):
        """{"project": 这一集的设置}、{"series": 所属作品的默认设置}，给哪个存哪个（两份各自独立）。"""
        _, proj = project_paths(pid)
        out = []
        if "project" in body:
            out.append((proj / "project.toml", _checked(_owned(body["project"]), proj / "project.toml")))
        if "series" in body:
            name = _series_name(proj, body.get("project"))
            if not name:
                raise HTTPException(400, "这一集没有所属作品，不能保存作品设置")
            sf = config_mod.series_file(name)
            out.append((sf, _checked(_owned(body["series"]), sf)))
        for path, text in out:  # 两份都校验过了再写
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return {"config": get_config(pid), "plan": get_plan(pid)}

    def _overwrite(proj, direction):
        """覆盖后的 (这一集的设置, 作品的设置, 会变的那一份是哪个, 变化列表)。"""
        pf = proj / "project.toml"
        raw = config_mod.read_toml(pf) if pf.exists() else {}
        name = _series_name(proj, raw)
        if not name:
            raise HTTPException(400, "这一集没有所属作品")
        series_raw = config_mod.read_series(name)
        if direction == "to_episode":
            if not config_mod.has_series_settings(name):
                raise HTTPException(400, f"「{name}」还没有作品设置")
            new = config_mod.episode_from_series(raw, series_raw)
            before = load_cfg(proj)[0]
            after = config_mod.load(None, None, new)[0]
            return new, series_raw, "project", before, after
        if direction == "to_series":
            new = config_mod.series_from_episode(raw)
            before = config_mod.series_effective(name)
            after = config_mod.load(None, None, new)[0]
            return raw, new, "series", before, after
        raise HTTPException(400, "direction 只能是 to_episode / to_series")

    @app.get("/api/projects/{pid}/series/overwrite")
    def overwrite_preview(pid: str, direction: str):
        """覆盖之前看看会变哪些项：direction = to_episode（用作品设置覆盖这一集）/ to_series（用这一集的设置覆盖作品）。"""
        _, proj = project_paths(pid)
        _, _, which, before, after = _overwrite(proj, direction)
        b, a = before.model_dump(mode="json"), after.model_dump(mode="json")
        for d in (b, a):  # 只属于这一集的项不比
            d["project"].pop("series", None)
            d["subs"].pop("path", None)
            d["subs"].pop("track", None)
        return {"target": which, "changes": config_mod.diff_settings(b, a)}

    @app.post("/api/projects/{pid}/series/overwrite")
    def overwrite(pid: str, body: dict = Body(...)):
        """用作品设置覆盖这一集 / 用这一集的设置覆盖作品。被覆盖的那份先备份（项目或作品文件夹里的 backup/）。"""
        _, proj = project_paths(pid)
        project_raw, series_raw, which, _, _ = _overwrite(proj, body.get("direction"))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if which == "project":
            src, dst = proj / "project.toml", proj / "backup" / f"project-{stamp}.toml"
        else:
            src = config_mod.series_file(_series_name(proj))
            dst = src.parent / "backup" / f"series-{stamp}.toml"
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        return put_config(pid, {"project": project_raw} if which == "project" else {"series": series_raw})

    # ---------- 模板：作品默认设置，或者建这一集时选的预设 ----------
    def _template(pid):
        """(这一集合并后的配置, 模板)。模板：{"kind": "series" | "preset", "id", "name", "editable", "raw", "cfg", "langs"}"""
        from .. import presets

        _, proj = project_paths(pid)
        cfg, _ = load_cfg(proj)
        series = cfg.project.series
        if series and config_mod.has_series_settings(series):
            raw = config_mod.read_series(series)
            t = {"kind": "series", "id": series, "name": series, "editable": True, "raw": raw, "langs": True}
        elif cfg.project.preset and (raw := presets.get_raw(cfg.project.preset)) is not None:
            pr = raw.get("project") or {}
            t = {"kind": "preset", "id": cfg.project.preset, "name": presets.name_of(cfg.project.preset),
                 "editable": cfg.project.preset.startswith(presets.USER), "raw": raw, "langs": "source" in pr or "targets" in pr}
        else:
            return cfg, None
        t["cfg"] = config_mod.load(None, None, t["raw"], upgrade=False)[0]
        return cfg, t

    @app.get("/api/projects/{pid}/template")
    def get_template(pid: str):
        """这一集的模板，以及和模板不一样的项（before = 这一集，after = 模板）。"""
        cfg, t = _template(pid)
        _, proj = project_paths(pid)
        last = (proj / "backup" / "last-run.toml").exists()
        if not t:
            return {"kind": None, "last_run": last}
        return {"kind": t["kind"], "id": t["id"], "name": t["name"], "editable": t["editable"], "last_run": last,
                "effective": t["cfg"].model_dump(mode="json"), "changes": config_mod.template_diff(cfg, t["cfg"], t["langs"])}

    @app.post("/api/projects/{pid}/template/apply")
    def apply_template(pid: str, body: dict = Body(...)):
        """{"keys": [[逐级的键], …], "to": "episode"（这几项恢复成模板的）| "template"（这几项存到模板）}。被改的那份先备份。"""
        from .. import presets

        cfg, t = _template(pid)
        if not t:
            raise HTTPException(400, "这一集没有模板（不属于有默认设置的作品，也不是用预设建的）")
        keys = [list(k) for k in body.get("keys") or [] if k]
        _, proj = project_paths(pid)
        if body.get("to") == "episode":
            pf = proj / "project.toml"
            raw = config_mod.read_toml(pf) if pf.exists() else {}
            src = t["cfg"].model_dump(mode="json")
            for ks in keys:
                config_mod.set_keys(raw, ks, config_mod.get_keys(src, ks))
            if pf.exists():
                config_mod.write_backup(pf, "before-template")
            return put_config(pid, {"project": raw})
        if body.get("to") == "template":
            if not t["editable"]:
                raise HTTPException(400, "内置预设不能改：先在「设置 › 预设」里复制成自己的")
            raw = copy.deepcopy(t["raw"])
            src = cfg.model_dump(mode="json")
            for ks in keys:
                config_mod.set_keys(raw, ks, config_mod.get_keys(src, ks))
            if t["kind"] == "series":
                _write_series(t["id"], raw)
            else:
                _owned(raw)
                presets.save_user(t["name"], raw)
            return {"config": get_config(pid)}
        raise HTTPException(400, "to 只能是 episode / template")

    @app.post("/api/projects/{pid}/config/last_run")
    def restore_last_run(pid: str):
        """回到上次运行时的设置（运行开始时存的那份）。现在的先备份。"""
        _, proj = project_paths(pid)
        last = proj / "backup" / "last-run.toml"
        if not last.exists():
            raise HTTPException(400, "还没有运行过，没有上次运行时的设置")
        pf = proj / "project.toml"
        if pf.exists():
            config_mod.write_backup(pf, "before-last-run")
        return put_config(pid, {"project": config_mod.read_toml(last)})

    # ---------- 作品 ----------
    def _write_series(name, raw):
        sf = config_mod.series_file(name)
        text = _checked(_owned(raw), sf)
        if sf.exists():
            config_mod.write_backup(sf, "old", every=600)
        sf.parent.mkdir(parents=True, exist_ok=True)
        sf.write_text(text, encoding="utf-8")

    def _episodes_of(name):
        """登记过的项目里属于这部作品的（只读 project.toml 的 project.series，很快）。"""
        import tomllib

        for p in projects.all():
            video = Path(p["video"])
            root = Path(p["workdir"]) if p.get("workdir") else video.with_name(video.stem + ".nyasub")
            try:
                series = tomllib.loads((root / "project.toml").read_text(encoding="utf-8")).get("project", {}).get("series", "")
            except Exception:
                continue
            if series == name:
                yield p

    @app.get("/api/series/{name}")
    def get_series(name: str):
        """作品的默认设置，以及各集和它不一样的项数。"""
        if not config_mod.series_dir(name).is_dir() and not any(_episodes_of(name)):
            raise HTTPException(404, "没有这部作品")
        raw = config_mod.read_series(name)
        scfg = config_mod.series_effective(name)
        eps = []
        for p in _episodes_of(name):
            video = Path(p["video"])
            item = {"pid": p["id"], "name": video.name, "video": str(video), "exists": video.is_file(),
                    "running": bool((j := hub.status(p["id"])) and j["status"] == "running"), "diff": None,
                    "failed": queue.last_failed(p["id"])}
            if raw and video.is_file():
                try:
                    item["diff"] = len(config_mod.template_diff(load_cfg(project_paths(p["id"])[1])[0], scfg))
                except Exception:
                    pass
            eps.append(item)
        return {"name": name, "has_settings": bool(raw), "raw": raw, "effective": scfg.model_dump(mode="json"), "episodes": eps,
                "factory": {"styles": {k: v.model_dump() for k, v in config_mod.DEFAULT_STYLES.items()},
                            "layouts": {k: v.model_dump() for k, v in config_mod.DEFAULT_LAYOUTS.items()}}}

    @app.put("/api/series/{name}")
    def put_series(name: str, body: dict = Body(...)):
        """{"raw": 作品的默认设置}。只影响以后新建的集；已有的集要同步的话另外调 sync。"""
        _write_series(name, config_mod.series_from_episode(body.get("raw") or {}))
        return get_series(name)

    @app.get("/api/series/{name}/glossary")
    def series_glossary(name: str):
        """作品共用的术语表（自动迁移旧版多集膨胀表）。"""
        from ..core import glossary as gl_mod

        f = config_mod.series_dir(name) / "glossary.json"
        terms = gl_mod.load_series_terms(f)
        return {"series": name, "context": (config_mod.read_series(name).get("project") or {}).get("context", ""),
                "summary": "", "path": str(f), "episode": "", "terms": terms}

    @app.put("/api/series/{name}/glossary")
    def put_series_glossary(name: str, body: dict = Body(...)):
        from ..core import glossary as gl_mod

        terms = gl_mod.merge_terms([c for t in body.get("terms") or [] if (c := gl_mod.clean_term(t, default_from="manual"))])
        save_json(config_mod.series_dir(name) / "glossary.json", {"version": gl_mod.SCHEMA_VERSION, "terms": terms})
        return {"terms": terms}

    @app.get("/api/series/{name}/songs")
    def series_songs(name: str):
        """作品级歌曲库（跨集复用的 OP/ED/插曲标准歌词与译文）。"""
        from ..core import songs as songs_mod

        return {"series": name, "songs": songs_mod.load_songs(config_mod.series_dir(name))}

    @app.put("/api/series/{name}/songs")
    def put_series_songs(name: str, body: dict = Body(...)):
        from ..core import songs as songs_mod

        items = [c for s in (body.get("songs") or []) if (c := songs_mod.normalize_song(s))]
        songs_mod.save_songs(config_mod.series_dir(name), items)
        return {"series": name, "songs": items}

    def _series_cfg_and_targets(series_name: str):
        sdir = config_mod.series_dir(series_name)
        st = sdir / "series.toml"
        cfg, _ = config_mod.load(st if st.is_file() else None)
        if not cfg.project.series:
            cfg.project.series = series_name
        targets = [lang.canonical(t) for t in (cfg.project.targets or ["zh-Hans"]) if t] or ["zh-Hans"]
        return sdir, cfg, targets

    @app.post("/api/series/{name}/songs/upsert")
    def upsert_series_song(name: str, body: dict = Body(...)):
        """新增或更新单首歌曲到作品歌曲库（自动保留相同原文行的既有译文；默认一次性整首补齐未译行）。"""
        from ..core import songs as songs_mod

        song_in = body.get("song") if isinstance(body.get("song"), dict) else body
        translate_missing = bool(body.get("translate_missing", True)) if isinstance(body, dict) else True
        sdir, cfg, targets = _series_cfg_and_targets(name)
        try:
            saved = songs_mod.upsert_song(sdir, song_in)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        translated = 0
        if translate_missing and cfg.llm_mode() == "api":
            env.op_stage(f"统一翻译《{saved['title']}》整首歌词…")
            translated = songs_mod.translate_whole_song(saved, cfg, targets)
            if translated > 0:
                saved = songs_mod.upsert_song(sdir, saved)
        return {"series": name, "song": saved, "songs": songs_mod.load_songs(sdir), "translated": translated}

    @app.post("/api/series/{name}/songs/{song_id}/translate")
    def translate_series_song(name: str, song_id: str, body: dict = Body(default={})):
        """作品歌曲库中对已有歌曲一键补齐/整首统一翻译未译行（保留已锁译行，重复副歌强制同译）。"""
        from ..core import songs as songs_mod

        sdir, cfg, targets = _series_cfg_and_targets(name)
        if body.get("lang"):
            targets = [lang.canonical(str(body["lang"]))]
        songs = songs_mod.load_songs(sdir)
        target_song = (
            next((s for s in songs if s.get("id") == song_id), None)
            or next((s for s in songs if s.get("title") == song_id), None)
        )
        if not target_song:
            raise HTTPException(404, "作品歌曲库中未找到这首歌")
        synced = songs_mod.sync_identical_line_translations(target_song)
        need_any = any(not str((ln.get("tr") or {}).get(t) or "").strip() for ln in (target_song.get("lines") or []) for t in targets)
        if need_any and cfg.llm_mode() != "api":
            raise HTTPException(400, "未配置大模型 API 接口，无法自动翻译歌词")
        env.op_stage(f"统一翻译《{target_song['title']}》整首歌词…")
        translated = synced + (songs_mod.translate_whole_song(target_song, cfg, targets) if need_any else 0)
        if translated > 0:
            target_song = songs_mod.upsert_song(sdir, target_song)
            songs = songs_mod.load_songs(sdir)
        return {"series": name, "song": target_song, "songs": songs, "translated": translated}

    @app.get("/api/series/{name}/voices")
    def get_series_voices(name: str):
        from ..core import voices as voices_mod

        vs = voices_mod.load_voices(config_mod.series_dir(name))
        return {"series": name, "voices": voices_mod.summarize_voices(vs)}

    @app.patch("/api/series/{name}/voices/{voice_name}")
    def rename_series_voice(name: str, voice_name: str, body: dict = Body(...)):
        """重命名作品声纹库里的角色（目标名已存在时自动加权合并两条声纹）。"""
        from ..core import voices as voices_mod

        new_name = str(body.get("new_name") or "").strip()
        if not new_name:
            raise HTTPException(400, "新角色名不能为空")
        try:
            vs = voices_mod.rename_voice(config_mod.series_dir(name), voice_name, new_name)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"series": name, "voices": voices_mod.summarize_voices(vs)}

    @app.delete("/api/series/{name}/voices/{voice_name}")
    def delete_series_voice(name: str, voice_name: str):
        from ..core import voices as voices_mod

        vs = voices_mod.delete_voice(config_mod.series_dir(name), voice_name)
        return {"series": name, "voices": voices_mod.summarize_voices(vs)}

    @app.post("/api/songs/lookup")
    def lookup_songs(body: dict = Body(default={})):
        """统一查词原语（阶段 1~3，支持 custom_query 二次全文搜）：返回候选列表供用户点选，不落盘。"""
        from ..llm import research

        title = str(body.get("title") or "").strip()
        artist = str(body.get("artist") or "").strip()
        series = str(body.get("series") or "").strip()
        provider = str(body.get("provider") or "").strip()
        custom_query = str(body.get("custom_query") or "").strip()
        if not title and not custom_query:
            raise HTTPException(400, "请输入歌名或搜索关键词")
        cfg, _ = config_mod.load(None)
        return research.lookup_song_candidates(
            title=title, artist=artist, series=series, cfg=cfg, provider=provider, custom_query=custom_query,
        )

    @app.post("/api/songs/fallback")
    def fallback_song(body: dict = Body(...)):
        """阶段 4 兜底（由用户显式触发）：
        - mode == "online"：联网查官方歌词原文（带所属作品消歧）；
        - mode == "structure"：将用户粘贴的任意文本结构化为标准歌曲草稿。"""
        from ..llm import research

        mode = str(body.get("mode") or "").strip()
        title = str(body.get("title") or "").strip()
        artist = str(body.get("artist") or "").strip()
        series = str(body.get("series") or "").strip()
        provider = str(body.get("provider") or "").strip()
        tgt_code = lang.canonical(str(body.get("lang") or "zh-Hans"))
        cfg, _ = config_mod.load(None)

        if mode == "online":
            if not title:
                raise HTTPException(400, "联网查词需要先填写歌名")
            draft = research.fetch_lyrics_online_draft(
                title=title, artist=artist, series=series, cfg=cfg, provider=provider,
            )
            if not draft:
                raise HTTPException(404, "未查到官方歌词（请确认所选接口支持联网，或改用粘贴文本结构化）")
            return {"song": draft}
        if mode == "structure":
            raw_text = str(body.get("raw_text") or "")
            use_llm = bool(body.get("use_llm", True))
            if not raw_text.strip():
                raise HTTPException(400, "请先粘贴歌词文本")
            draft = research.structure_lyrics_text(
                raw_text=raw_text, title=title, artist=artist, tgt_code=tgt_code,
                cfg=cfg, provider=provider, use_llm=use_llm,
            )
            if not draft.get("lines"):
                raise HTTPException(400, "未能从粘贴文本中解析出有效歌词行")
            return {"song": draft}
        raise HTTPException(400, "mode 只能是 online 或 structure")

    @app.post("/api/series/{name}/research")
    def research_series(name: str, body: dict = Body(default={})):
        """三层联网检索（或整理用户粘贴的文本）生成作品背景、结构化人物卡与已知 OP/ED 草稿。"""
        from ..llm import research

        raw = config_mod.read_series(name)
        kind = str(body.get("content_kind") or (raw.get("project") or {}).get("content_kind") or "auto")
        query = str(body.get("query") or name).strip()
        pasted = str(body.get("pasted_text") or "")
        provider = str(body.get("provider") or "")
        online_fallback = bool(body.get("online_fallback", True))
        cfg, _ = config_mod.load(None)
        return research.research_work(query, content_kind=kind, cfg=cfg, pasted_text=pasted,
                                      provider=provider, online_fallback=online_fallback)

    @app.post("/api/projects/{pid}/research")
    def research_project(pid: str, body: dict = Body(default={})):
        """三层联网检索（或整理用户粘贴的文本）生成单集/作品背景与专有名词草稿。"""
        from ..llm import research

        run = make_run(pid)
        query = str(body.get("query") or run.cfg.project.series or run.proj.stem).strip()
        ep = str(body.get("episode") or run.proj.stem).strip()
        pasted = str(body.get("pasted_text") or "")
        provider = str(body.get("provider") or "")
        online_fallback = bool(body.get("online_fallback", True))
        return research.research_work(query, content_kind=run.cfg.project.content_kind, cfg=run.cfg,
                                      cache_dir=run.proj / "llm_cache",
                                      episode_title=ep if run.cfg.project.series else "",
                                      pasted_text=pasted, provider=provider, online_fallback=online_fallback)

    def _series_reading_files(name):
        return {"global": env.home() / "readings.json", "series": config_mod.series_dir(name) / "readings.json"}

    @app.get("/api/series/{name}/readings")
    def series_readings(name: str):
        return {k: load_json(f, {"entries": []})["entries"] for k, f in _series_reading_files(name).items()}

    @app.put("/api/series/{name}/readings")
    def put_series_readings(name: str, body: dict = Body(...)):
        """{"global": [...], "series": [...]}：整表替换。各集下次打开 / 运行时重新注音。"""
        for k, f in _series_reading_files(name).items():
            if k in body:
                save_json(f, {"entries": [{kk: vv for kk, vv in e.items() if kk in ("lang", "src", "reading", "proper")}
                                          for e in body[k] if (e.get("src") or "").strip() and (e.get("reading") or "").strip()]})
        return series_readings(name)

    _SERIES_BUNDLE_FILES = ("series.toml", "glossary.json", "readings.json", "songs.json", "voices.json")

    def _build_series_zip(name: str) -> tuple[bytes, str, list[str]]:
        import io
        import zipfile

        sdir = config_mod.series_dir(name)
        if not sdir.is_dir():
            raise HTTPException(404, f"没有找到作品「{name}」")
        buf = io.BytesIO()
        included = []
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname in _SERIES_BUNDLE_FILES:
                f = sdir / fname
                if f.is_file():
                    if fname == "series.toml":
                        config_mod.upgrade_file(f)
                    zf.write(f, arcname=fname)
                    included.append(fname)
            manifest = {"format": "nyasub-series", "version": 1, "name": name, "files": included, "exported_at": round(time.time(), 3)}
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        safe = re.sub(r'[\\/:*?"<>|]+', "_", name).strip() or "series"
        return buf.getvalue(), f"{safe}.nyaseries.zip", included

    @app.get("/api/series/{name}/export")
    def export_series_bundle(name: str):
        """导出作品包（.zip）：打包 series.toml / glossary.json / readings.json / songs.json（不含 backup 与 API Key）。"""
        from urllib.parse import quote

        data, fname, _ = _build_series_zip(name)
        fname_hdr = f"attachment; filename=\"series.nyaseries.zip\"; filename*=UTF-8''{quote(fname)}"
        return Response(content=data, media_type="application/zip", headers={"Content-Disposition": fname_hdr})

    @app.post("/api/series/{name}/export")
    def export_series_bundle_to_dir(name: str, body: dict = Body(...)):
        """桌面端导出作品包到指定文件夹（避免 WebView2 拦截 <a> download）。"""
        dest_dir = Path((body.get("dir") or "").strip())
        if not dest_dir.is_dir():
            raise HTTPException(400, f"导出目录不存在：{dest_dir}")
        data, fname, included = _build_series_zip(name)
        out = dest_dir / fname
        out.write_bytes(data)
        return {"path": str(out), "files": included}

    @app.post("/api/series/import")
    def import_series_bundle(body: dict = Body(...)):
        """导入作品包（base64 .zip）：{"data": "<base64>", "name"?: "目标作品名", "mode": "merge" | "replace"}。"""
        import base64
        import io
        import zipfile

        raw_b64 = (body.get("data") or "").strip()
        if not raw_b64:
            raise HTTPException(400, "缺少作品包数据")
        mode = body.get("mode") if body.get("mode") in ("merge", "replace") else "merge"
        try:
            zbytes = base64.b64decode(raw_b64)
            zf = zipfile.ZipFile(io.BytesIO(zbytes), "r")
        except Exception as e:
            raise HTTPException(400, f"不是有效的 zip 作品包：{e}") from e

        with zf:
            names = set(zf.namelist())
            manifest = {}
            if "manifest.json" in names:
                try:
                    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                except Exception:
                    manifest = {}
            target = (body.get("name") or manifest.get("name") or "").strip()
            if not target or any(c in target for c in '\\/:*?"<>|') or target.startswith("."):
                raise HTTPException(400, "作品名不能是空的，也不能有 \\ / : * ? \" < > |")
            found = [f for f in _SERIES_BUNDLE_FILES if f in names]
            if not found:
                raise HTTPException(400, "压缩包里没有找到作品文件（series.toml / glossary.json / readings.json / songs.json）")

            sdir = config_mod.series_dir(target)
            sdir.mkdir(parents=True, exist_ok=True)
            stats = {"name": target, "mode": mode, "files": [], "terms": 0, "readings": 0, "songs": 0, "voices": 0}

            if "series.toml" in names:
                toml_bytes = zf.read("series.toml")
                try:
                    parsed_toml = tomllib.loads(toml_bytes.decode("utf-8"))
                    config_mod.Config.model_validate(config_mod.merge_layers([parsed_toml]))
                except Exception as e:
                    raise HTTPException(400, f"series.toml 校验失败：{e}") from e
                sf = sdir / "series.toml"
                if sf.is_file():
                    config_mod.write_backup(sf, "before-import")
                sf.write_bytes(toml_bytes)
                config_mod.upgrade_file(sf)
                stats["files"].append("series.toml")

            if "glossary.json" in names:
                from ..core import glossary as gl_mod

                gf = sdir / "glossary.json"
                inc = json.loads(zf.read("glossary.json").decode("utf-8"))
                if mode == "merge" and gf.is_file():
                    cur = load_json(gf, {})
                    if not isinstance(cur, dict):
                        cur = {}
                    by_src: dict[str, dict] = {}
                    for t in (cur.get("terms") or []):
                        if isinstance(t, dict) and (k := gl_mod.term_key(t.get("src"))):
                            by_src[k] = dict(t)
                    for t in (inc.get("terms") or []):
                        if isinstance(t, dict) and (k := gl_mod.term_key(t.get("src"))):
                            prev = by_src.get(k)
                            item = dict(t)
                            if prev and not item.get("reading") and prev.get("reading"):
                                item["reading"] = prev["reading"]
                            by_src[k] = item
                    merged = {**cur, **{k: v for k, v in inc.items() if k != "terms" and v}, "terms": list(by_src.values())}
                    save_json(gf, merged)
                    stats["terms"] = len(merged["terms"])
                else:
                    save_json(gf, inc)
                    stats["terms"] = len(inc.get("terms") or [])
                stats["files"].append("glossary.json")

            if "readings.json" in names:
                rf = sdir / "readings.json"
                inc = json.loads(zf.read("readings.json").decode("utf-8"))
                inc_entries = [e for e in (inc.get("entries") or []) if isinstance(e, dict) and (e.get("src") or "").strip()]
                if mode == "merge" and rf.is_file():
                    cur = load_json(rf, {"entries": []})
                    by_k = {((e.get("lang") or ""), (e.get("src") or "").strip()): dict(e)
                            for e in (cur.get("entries") or []) if isinstance(e, dict) and (e.get("src") or "").strip()}
                    for e in inc_entries:
                        by_k[((e.get("lang") or ""), (e.get("src") or "").strip())] = dict(e)
                    merged_r = list(by_k.values())
                    save_json(rf, {"entries": merged_r})
                    stats["readings"] = len(merged_r)
                else:
                    save_json(rf, {"entries": inc_entries})
                    stats["readings"] = len(inc_entries)
                stats["files"].append("readings.json")

            if "songs.json" in names:
                sf_s = sdir / "songs.json"
                inc = json.loads(zf.read("songs.json").decode("utf-8"))
                inc_songs = inc if isinstance(inc, list) else (inc.get("songs") or [])
                if mode == "merge" and sf_s.is_file():
                    cur = load_json(sf_s, [])
                    cur_songs = cur if isinstance(cur, list) else (cur.get("songs") or [])
                    by_id = {(x.get("id") or x.get("title") or ""): dict(x) for x in cur_songs if isinstance(x, dict) and (x.get("id") or x.get("title"))}
                    for x in inc_songs:
                        if isinstance(x, dict) and (x.get("id") or x.get("title")):
                            by_id[(x.get("id") or x.get("title"))] = dict(x)
                    merged_s = list(by_id.values())
                    save_json(sf_s, {"songs": merged_s} if isinstance(inc, dict) else merged_s)
                    stats["songs"] = len(merged_s)
                else:
                    save_json(sf_s, inc)
                    stats["songs"] = len(inc_songs)
                stats["files"].append("songs.json")

            if "voices.json" in names:
                from ..core import voices as voices_mod

                vf = sdir / "voices.json"
                inc = json.loads(zf.read("voices.json").decode("utf-8"))
                inc_voices = inc.get("voices") if isinstance(inc, dict) else (inc if isinstance(inc, list) else [])
                if mode == "merge" and vf.is_file():
                    cur_v = {v["name"]: v for v in voices_mod.load_voices(sdir)}
                    for item in inc_voices or []:
                        if isinstance(item, dict) and (item.get("name") or "").strip():
                            cur_v[str(item["name"]).strip()] = item
                    saved_v = voices_mod.save_voices(sdir, list(cur_v.values()))
                else:
                    saved_v = voices_mod.save_voices(sdir, list(inc_voices or []))
                stats["voices"] = len(saved_v)
                stats["files"].append("voices.json")

        return stats

    @app.post("/api/series/{name}/rename")
    def rename_series(name: str, body: dict = Body(...)):
        """作品改名：作品目录改名，各集的所属作品一起改（每集先备份）。"""
        new = (body.get("name") or "").strip()
        if not new or any(c in new for c in '\\/:*?"<>|'):
            raise HTTPException(400, "作品名不能是空的，也不能有 \\ / : * ? \" < > |")
        if new == name:
            return get_series(name)
        if config_mod.series_dir(new).exists() or any(_episodes_of(new)):
            raise HTTPException(400, f"已经有叫「{new}」的作品了")
        if any((j := hub.status(p["id"])) and j["status"] == "running" for p in _episodes_of(name)):
            raise HTTPException(409, "这部作品有一集正在运行，等它跑完再改名")
        eps = list(_episodes_of(name))
        if config_mod.series_dir(name).is_dir():
            config_mod.series_dir(name).rename(config_mod.series_dir(new))
        for p in eps:
            _, proj = project_paths(p["id"])
            pf = proj / "project.toml"
            raw = config_mod.read_toml(pf)
            raw.setdefault("project", {})["series"] = new
            config_mod.write_backup(pf, "before-rename")
            pf.write_text(tomli_w.dumps(_clean(raw)), encoding="utf-8")
        return get_series(new)

    @app.post("/api/series/{name}/values")
    def series_values(name: str, body: dict = Body(...)):
        """各集在这几项上现在是什么值：{"keys": [[…]]} → [{"pid", "name", "running", "values": […]}]"""
        keys = [list(k) for k in body.get("keys") or []]
        out = []
        for p in _episodes_of(name):
            try:
                eff = load_cfg(project_paths(p["id"])[1])[0].model_dump(mode="json")
            except Exception:
                continue
            out.append({"pid": p["id"], "name": Path(p["video"]).name, "running": bool((j := hub.status(p["id"])) and j["status"] == "running"),
                        "values": [config_mod.get_keys(eff, ks) for ks in keys]})
        return out

    @app.post("/api/series/{name}/sync")
    def series_sync(name: str, body: dict = Body(...)):
        """作品默认设置里的这几项同步给这几集：{"keys": [[…]], "pids": […]}。每集先备份；正在运行的跳过。"""
        keys = [list(k) for k in body.get("keys") or []]
        src = config_mod.series_effective(name).model_dump(mode="json")
        done, skipped = [], []
        for pid in body.get("pids") or []:
            job = hub.status(pid)
            if job and job["status"] == "running":
                skipped.append(pid)
                continue
            _, proj = project_paths(pid)
            pf = proj / "project.toml"
            raw = config_mod.read_toml(pf) if pf.exists() else {}
            for ks in keys:
                config_mod.set_keys(raw, ks, config_mod.get_keys(src, ks))
            if pf.exists():
                config_mod.write_backup(pf, "before-sync")
            put_config(pid, {"project": raw})
            done.append(pid)
        return {"synced": done, "skipped": skipped}

    # ---------- 运行 ----------
    def _submit(pid, kind, options):
        """一集里点的任务都排进任务队列（一次只做一件，不同的集同时跑会抢显卡）。返回排在第几。"""
        p, _ = project_paths(pid)
        queue.submit(pid, p["video"], kind, options)
        return {"started": True, "queued": queue.waiting(pid)}  # queued：还在排队（前面有别的任务）；None = 马上开始

    @app.post("/api/projects/{pid}/run")
    def run_project(pid: str, body: dict = Body(default={})):
        return _submit(pid, "run", {"until": body.get("until") or "render", "redo": body.get("redo") or [],
                                    "translate": body.get("translate")})

    @app.post("/api/projects/{pid}/cancel")
    def cancel_project(pid: str):
        job = hub.jobs.get(pid)
        if not job or job.status != "running":
            if queue.unqueue(pid):  # 还在排队：不排了
                return {"ok": True}
            raise HTTPException(409, "没有在运行")
        if job.cancel is None:
            raise HTTPException(400, "这个任务不能取消")
        job.cancel.set()
        env.log("正在停止…")
        return {"ok": True}

    @app.get("/api/projects/{pid}/stages/{name}/log")
    def get_stage_log(pid: str, name: str):
        """某一步上次运行的日志（存在 stages/<步骤>.log）。"""
        if name not in pipeline.DEFS:
            raise HTTPException(404, "没有这一步")
        return {"lines": make_run(pid).stage_log(name)}

    @app.get("/api/projects/{pid}/log")
    def get_log(pid: str):
        """这一轮的事件（日志、步骤状态、进度）。开头被截掉时补上这一轮的步骤列表。"""
        evs = hub.backlog.get(pid, [])
        r = hub.rounds.get(pid)
        return ([r] if r and evs and r not in evs and r["t"] <= evs[0]["t"] else []) + evs

    @app.websocket("/ws/projects/{pid}")
    async def ws(socket: WebSocket, pid: str):
        if token and socket.query_params.get("token") != token:
            await socket.close(code=4401)
            return
        await socket.accept()
        q: asyncio.Queue = asyncio.Queue()
        hub.subs.setdefault(pid, set()).add(q)
        try:
            await socket.send_json({"type": "hello", "job": hub.status(pid)})
            while True:
                ev = await q.get()
                if ev is None:  # 服务要关闭了
                    await socket.close()
                    break
                await socket.send_json(ev)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.subs.get(pid, set()).discard(q)

    def _build_ocr(res, cues, boxes, edits):
        """拼装前端展示用的画面字列表（附带丢弃/重复/避让覆写标记）。"""
        fused = res.get("fuse") or {}
        marks = fused.get("ocr_marks", {})
        ann_rects = (res.get("annotate") or {}).get("rects") or {}
        used = {s for c in cues for s in c.get("sources", [])}  # 手动恢复了的不再标成丢弃
        avoid_ov = (edits or {}).get("ocr_avoid") or {}
        avoiding = {b["id"] for b in boxes if b.get("id")}
        # 振假名（并到了下面那条画面字上）与融合阶段并入主卡的子行：与 _hardsub_boxes 保持一致（主卡使用合并后 card_rect，子行不重复画框）
        ocr = []
        has_fuse = bool(fused)
        for e in res.get("ocr_refine") or []:
            oid = e["id"]
            mk = marks.get(oid) or {}
            if mk.get("merged_into") and oid not in used and oid not in avoid_ov:
                continue
            base = {k: v for k, v in e.items() if k != "dropped"} if (oid in used or has_fuse) else dict(e)
            item = dict(
                base,
                **({} if oid in used else {**mk, **({"dropped": "ruby"} if e.get("ruby_of") else {})}),
                avoiding=oid in avoiding,
                **({"avoid_override": avoid_ov[oid]} if oid in avoid_ov else {}),
            )
            eff_rect = (mk.get("caption") or {}).get("rect") or ann_rects.get(oid) or mk.get("card_rect")
            if eff_rect:
                item["rect"] = eff_rect
            if mk.get("card_span"):
                item["start"], item["end"] = mk["card_span"][0], mk["card_span"][1]
            ocr.append(item)
        return ocr

    # ---------- 数据 ----------
    @app.get("/api/projects/{pid}/data")
    def get_data(pid: str):
        run = make_run(pid)
        res = run.load_state()
        cues, tokens, aspect, boxes = run.render_context()
        fused = res.get("fuse") or {}
        edits = EditStore(run.proj).load()
        ocr = _build_ocr(res, cues, boxes, edits)
        return {
            "meta": res.get("probe"), "src": run.src, "targets": [lang.canonical(t) for t in run.cfg.project.targets],
            "aspect": aspect, "hardsub": boxes,
            "subs": (res.get("align") or {}).get("subs", res.get("subs") or []),
            "ocr": ocr, "asr": (run._asr_fixed(res.get("asr")) or {}).get("segments", []),
            "fused": {"items": fused.get("items", []), "stats": fused.get("stats")},
            "cues": cues, "tokens": tokens, "glossary": (res.get("translate") or {}).get("glossary"),
            "edits": edits, "history": EditStore(run.proj).depth(),
            # 重新翻译后对不上、没有套用的手动修改（审校页列出来让用户重做）
            "orphans": [rebase.describe(o) for o in edits.get("orphans", [])],
        }

    @app.get("/api/projects/{pid}/preview")
    def preview(pid: str, profile: str | None = None):
        """按输出方案排好的字幕（和导出的 ASS 同一套位置），界面直接叠在视频上。"""
        from ..render import ass, fonts, layout

        run = make_run(pid)
        run.load_state()
        cues, tokens, aspect, boxes = run.render_context()
        profs = run.cfg.render.profiles
        prof = next((p for p in profs if p.name == profile), None) or (profs[0] if profs else None)
        if not prof or not run.src:
            return {"profile": None, "items": []}
        ocr_rects = {b["id"]: b for b in boxes if b.get("id")}
        items = layout.build(cues, prof, run.cfg, run.src, tokens, ocr_rects=ocr_rects)
        px, py, used, placed = ass.place(items, prof, run.cfg.render.styles, aspect, boxes, fallback=run.cfg.render.fallback_style)
        out = []
        for p in placed:
            it = p["item"]
            base = {"kind": p["kind"], "placement": p.get("placement", "bottom"), "layout": it.get("layout"),
                    "start": it["start"], "end": it["end"], "sources": it.get("sources", []),
                    "cue": it.get("cue"), "moved": bool(it.get("pos") or it.get("move_offset")), "align": it.get("align"),
                    **({"move_offset": it["move_offset"]} if it.get("move_offset") else {})}
            if p.get("vchars"):
                base.update(style=p.get("style") or it["layers"][0][0].style, type=it.get("type"),
                            x=p.get("x"), y=p.get("y"), vbox=p["vbox"], vchars=p["vchars"])
            else:
                base.update(margin_v=p["margin_v"], type=it.get("type"), an=p.get("an"), x=p.get("x"), y=p.get("y"),
                            **({"move": p["move"]} if p.get("move") else {}),
                            rows=[
                    {"style": r["ly"].style, "role": r["ly"].role, "layer": r["layer_idx"],
                     "chunks": [[t, rt] for t, rt, _, _ in r["chunks"]],
                     "rsize": r["rsize"], "rcolor": r["ly"].annotate.color, "height": r["height"]} for r in p["rows"]])
            out.append(base)
        return {"profile": prof.name, "profiles": [x.name for x in profs], "px": px, "py": py,
                "styles": {k: {**v.model_dump(), "em_scale": fonts.metrics(v.font).em_scale} for k, v in used.items()},
                "items": out}

    _edit_locks_guard = threading.Lock()
    _edit_locks: dict[str, threading.RLock] = {}

    def _edit_lock(pid: str) -> threading.RLock:
        """按项目串行化审校写操作与 reannotate，避免快速连续点击/拖动滑块时多线程并发写同一 annotate.json 触发 Windows PermissionError。"""
        with _edit_locks_guard:
            lk = _edit_locks.get(pid)
            if lk is None:
                lk = _edit_locks[pid] = threading.RLock()
            return lk

    def _reannotate(pid):
        with _edit_lock(pid):
            run = make_run(pid)
            try:
                run.reannotate()  # 里面先读了各步结果，注音结果也换成了新的：不用再读一遍
            except RuntimeError as e:
                raise HTTPException(400, str(e))
            return run

    def _edit_result(pid, cid=None, fast=None, include_edits=False, force_ocr=False):
        with _edit_lock(pid):
            run = make_run(pid)
            before = None
            used_fast = False
            if fast is not None:
                cids, body = fast
                before = run.reannotate_fast(cids, body)
                used_fast = before is not None
            if used_fast:
                ann = run.results["annotate"]
                cues, tokens = ann["cues"], ann["tokens"]
                fused = run.results.get("fuse")
                boxes = run._hardsub_boxes(run.results.get("ocr_refine") or [], fused, ann.get("rects"), cues)
            else:
                run.load_state()
                before = run.results.get("annotate") or {}
                try:
                    run.reannotate(loaded=True)
                except RuntimeError as e:
                    raise HTTPException(400, str(e))
                cues, tokens, _, boxes = run.render_context()
            cue = next((c for c in cues if c["id"] == cid), None) if cid else None
            return {"cue": cue, "tokens": tokens.get(cid) if cid else None, "history": EditStore(run.proj).depth(),
                    "patch": _cue_patch(before, cues, tokens, boxes, run, include_edits=include_edits, force_ocr=force_ocr)}

    def _cue_patch(before, cues, tokens, boxes, run, include_edits=False, force_ocr=False):
        """改完以后界面要更新的部分：只给变了的字幕和注音，加上顺序（整集的数据几 MB，每改一处都整个重读会卡）。
        画面字来源或避让变化时直接附带更新后的 ocr 列表，避免前端触发整集 reload()。"""
        old = {c["id"]: c for c in before.get("cues", [])}
        old_tok = before.get("tokens") or {}
        used = lambda cs: {s for c in cs for s in c.get("sources", [])}
        changed_sources = used(old.values()) ^ used(cues)
        ocr_changed = force_ocr or any(str(s).startswith("o") for s in changed_sources)
        store = EditStore(run.proj)
        edits = store.load()
        patch = {
            "order": [c["id"] for c in cues],
            "cues": [c for c in cues if old.get(c["id"]) != c],
            "tokens": {c["id"]: tokens.get(c["id"]) for c in cues
                       if c["id"] not in old or tokens.get(c["id"]) != old_tok.get(c["id"])},
            "hardsub": boxes,
            "history": store.depth(),
            "orphans": [rebase.describe(o) for o in edits.get("orphans", [])],
            "sources_changed": False,
        }
        if ocr_changed:
            patch["ocr"] = _build_ocr(run.results, cues, boxes, edits)
        if include_edits:
            patch["edits"] = edits
        return patch

    @app.patch("/api/projects/{pid}/cues/{cid}")
    def edit_cue(pid: str, cid: str, body: dict = Body(...)):
        """改字幕：{"orig": "...", "tr": {"zh-Hans": "..."}, "start", "end", "type", "review", "delete"}"""
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            EditStore(proj).set_fields(cid, body)
            return _edit_result(pid, cid, fast=([cid], body))

    @app.post("/api/projects/{pid}/review")
    def set_review(pid: str, body: dict = Body(...)):
        """几条一起改审校状态：{"ids": [...], "review": "ok" | "todo" | "flag"}（播放看过的一批自动标成已审）。算一步撤销。"""
        if body.get("review") not in ("ok", "todo", "flag") or not body.get("ids"):
            raise HTTPException(400, "要给 ids 和 review（ok / todo / flag）")
        ids = list(body["ids"])
        fields = {"review": body["review"]}
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            EditStore(proj).set_many(ids, fields)
            return _edit_result(pid, fast=(ids, fields))

    @app.post("/api/projects/{pid}/cues/batch")
    def batch_edit_cues(pid: str, body: dict = Body(...)):
        """批量修改多条字幕的排版/属性（位置对齐、排布方向、类型、说话人等）或批量删除，算一步撤销。"""
        ids = list(body.get("ids") or [])
        raw = body.get("fields") or {}
        allowed = {k: v for k, v in raw.items() if k in ("align", "text_align", "pos", "move_offset", "vertical", "type", "show_orig", "review", "speaker", "delete")}
        if not ids or not allowed:
            raise HTTPException(400, "要给 ids 和 fields")
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            EditStore(proj).set_many(ids, allowed)
            return _edit_result(pid, fast=(ids, allowed))

    def _enroll_speaker_from_project(run, cues, speaker_label: str, voice_name: str = "", mode: str = "merge") -> dict:
        """从当前集台词中提取指定说话人的 CAM++ 声纹并写入所属作品声纹库。"""
        from ..core import voices as voices_mod
        from ..sources import diarize as diarize_mod

        series_name = (run.cfg.project.series or "").strip()
        if not series_name:
            raise HTTPException(400, "当前剧集未归属任何作品，无法保存到作品声纹库（请先在「处理 › 语言与作品」设置所属作品）")
        target_voice = (voice_name or speaker_label or "").strip()
        if not target_voice:
            raise HTTPException(400, "角色名不能为空")
        vocals_p = run.proj.media("vocals.wav")
        audio_p = run.proj.media("audio.wav")
        wav_path = vocals_p if vocals_p.exists() else audio_p
        if not wav_path.exists():
            raise HTTPException(400, "找不到本集音频文件（media/audio.wav），请先运行音频提取")
        info = run.results.get("probe") or load_json(run.proj.stage("probe.json"), {}) or {}
        offset = float(info.get("audio_offset") or 0.0)
        try:
            ctr, samples, dur = diarize_mod.extract_speaker_centroid(
                wav_path, cues, speaker_label, c=run.cfg.asr.model_dump(), offset=offset,
            )
            sdir = config_mod.series_dir(series_name)
            saved = voices_mod.upsert_voice(
                sdir, target_voice, ctr,
                samples=samples, duration=dur, source=run.proj.stem, mode=mode,
            )
            all_vs = voices_mod.load_voices(sdir)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e)) from e
        return {
            "series": series_name,
            "voice": voices_mod.summarize_voices([saved])[0],
            "voices": voices_mod.summarize_voices(all_vs),
        }

    @app.post("/api/projects/{pid}/speakers/rename")
    def rename_project_speaker(pid: str, body: dict = Body(...)):
        """修改单条或批量重命名/合并同类说话人标签（算一步撤销），并可选同步录入所属作品声纹库。"""
        scope = body.get("scope") if body.get("scope") in ("single", "all") else "all"
        cid = str(body.get("cid") or "").strip()
        old_spk = str(body.get("old_speaker") or "").strip()
        new_raw = body.get("new_speaker")
        new_spk = str(new_raw).strip()[:32] if new_raw is not None else ""
        enroll = bool(body.get("enroll_series", False))

        _, proj = project_paths(pid)
        with _edit_lock(pid):
            run, cues = _current_cues(pid)
            if scope == "single":
                if not cid:
                    raise HTTPException(400, "单条修改需要提供 cid")
                target_ids = [cid]
            else:
                if not old_spk:
                    raise HTTPException(400, "批量重命名需要提供原说话人标签 old_speaker")
                target_ids = [c["id"] for c in cues if (c.get("speaker") or "").strip() == old_spk]
                if not target_ids:
                    raise HTTPException(400, f"本集没有标为「{old_spk}」的字幕")
            EditStore(proj).set_many(target_ids, {"speaker": new_spk or None})
            res = _edit_result(pid, cid if scope == "single" else None)

            enrolled = None
            enroll_error = None
            if enroll and new_spk:
                try:
                    run2, cues2 = _current_cues(pid)
                    enrolled = _enroll_speaker_from_project(run2, cues2, new_spk, voice_name=new_spk, mode="merge")
                except HTTPException as e:
                    enroll_error = str(e.detail)
                except Exception as e:
                    enroll_error = str(e)
            return {**res, "changed": len(target_ids), "enrolled": enrolled, "enroll_error": enroll_error}

    @app.post("/api/projects/{pid}/speakers/enroll")
    def enroll_project_speaker(pid: str, body: dict = Body(...)):
        """将当前集某个已确认说话人的 CAM++ 声纹录入所属作品声纹库（供后续剧集自动认人）。"""
        speaker = str(body.get("speaker") or "").strip()
        voice_name = str(body.get("voice_name") or speaker).strip()
        mode = body.get("mode") if body.get("mode") in ("merge", "replace") else "merge"
        if not speaker:
            raise HTTPException(400, "请指定要录入的说话人标签")
        with _edit_lock(pid):
            run, cues = _current_cues(pid)
            return _enroll_speaker_from_project(run, cues, speaker, voice_name=voice_name, mode=mode)

    @app.post("/api/projects/{pid}/cues/shift")
    def shift_cues(pid: str, body: dict = Body(...)):
        """批量平移字幕时间（秒，负数前移 / 正数后移），算一步撤销。
        scope:
          - "subs_unmodified"（默认）：仅平移来自内封/广播字幕轨（sources 含 c* 且不含画面字 o*）
            且未被用户手动调整过时间的条目（支持连续多次微调，已手调时间的条目始终跳过）；
          - "selected"：平移指定 ids 的条目。"""
        try:
            delta = float(body.get("delta"))
        except (TypeError, ValueError):
            raise HTTPException(400, "delta 必须是数字（秒）")
        if abs(delta) < 0.001 or abs(delta) > 30.0:
            raise HTTPException(400, "平移范围需在 ±0.001 ~ ±30 秒之间")
        scope = body.get("scope") or "subs_unmodified"
        sel_ids = set(body.get("ids") or [])
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            _, cues = _current_cues(pid)
            store = EditStore(proj)
            edits = store.load()
            ecues = edits.get("cues") or {}
            # 已手动改过时间的条目（排除了仅由批量平移写入 _bulk_shifted 的条目）
            manual_time = {
                cid for cid, f in ecues.items()
                if isinstance(f, dict) and any(k in f for k in ("start", "end", "parts")) and not f.get("_bulk_shifted")
            }
            bodies = {}
            skipped = 0
            for c in cues:
                cid = c["id"]
                if scope == "selected":
                    if cid not in sel_ids:
                        continue
                elif scope == "subs_unmodified":
                    srcs = c.get("sources") or []
                    is_sub = any(str(s).startswith("c") for s in srcs) and not any(str(s).startswith("o") for s in srcs)
                    if not is_sub:
                        continue
                    if cid in manual_time:
                        skipped += 1
                        continue
                else:
                    raise HTTPException(400, f"不支持的 scope: {scope}")
                ns = round(max(0.0, float(c["start"]) + delta), 3)
                ne = round(max(ns + 0.1, float(c["end"]) + delta), 3)
                upd = {"start": ns, "end": ne}
                if c.get("parts"):
                    nparts = []
                    for a, b in c["parts"]:
                        na = round(max(0.0, float(a) + delta), 3)
                        nb = round(max(na + 0.05, float(b) + delta), 3)
                        nparts.append([na, nb])
                    upd["parts"] = nparts
                if scope == "subs_unmodified":
                    upd["_bulk_shifted"] = True
                bodies[cid] = upd
            if not bodies:
                raise HTTPException(400, "没有符合条件的字幕可平移")
            store.set_each(bodies)
            res = _edit_result(pid, include_edits=True)  # 同步刷新前端 d.edits 统计，无需全量 reload
            return {**res, "shifted": len(bodies), "skipped": skipped}

    @app.post("/api/projects/{pid}/unify")
    def unify_translations(pid: str):
        """重复句一致性检查（已经翻好的项目也能用）：找出原文相同 / 相近、译法不一样的字幕，大模型带着前后文和画面逐组判断要不要统一。
        改动算一步撤销，改过的标成待审校、记进机器改动记录（可一键恢复）；手动改过译文的、看过点了保留 / 不采纳的条目不动。"""
        import copy

        from ..llm.client import LLM
        from ..llm.consistency import similar_groups, unify

        # 先按现在的翻译结果和手动修改重新整理一遍，保证改的条目编号和保存修改时对得上
        run = _reannotate(pid)
        cues = run.render_context()[0]
        if run.cfg.llm_mode() != "api":
            raise HTTPException(400, "没有配置大模型接口，不能做重复句一致性检查")
        fields = EditStore(run.proj).load()["cues"]
        work = copy.deepcopy(cues)
        for c in work:
            c["flags"] = []
        glossary = (run.results.get("translate") or {}).get("glossary") or {}
        terms = glossary.get("terms") or []
        summary = (glossary.get("summary") or run.cfg.project.context or "").strip()
        llm = LLM(run.cfg, cache_dir=run.proj / "llm_cache")
        bodies, groups, same = {}, 0, 0
        for code in (lang.canonical(t) for t in run.cfg.project.targets):
            found = similar_groups(work, code)
            frames = None
            fused = run.results.get("fuse") or {}
            if found and fused.get("items") and run._use_frames("api"):
                need = {s for g in found for i in g for s in work[i].get("sources") or []}
                try:  # 只截候选条目的画面（截过的直接用缓存）
                    frames = run._frames([it for it in fused["items"] if it["id"] in need])
                except Exception as e:  # 截不了图就不带画面
                    env.log(f"  截取画面失败，不带画面判断：{e}")
            report = unify(llm, work, lang.get(run.src), lang.get(code), code, terms=terms, summary=summary,
                           frames=frames, groups=found)
            groups += len(report)
            same += sum(1 for r in report if r["same"])
        before = {c["id"]: c for c in cues}
        for c in work:
            old = before.get(c["id"]) or {}
            if c.get("auto_edits") == old.get("auto_edits"):
                continue
            manual = set(fields.get(c["id"], {}).get("tr") or {})
            tr_new = {code: v.get("text", "") for code, v in (c.get("tr") or {}).items() if v != (old.get("tr") or {}).get(code)}
            if manual & set(tr_new):
                continue  # 手动改过译文的以手动改的为准
            b = {"auto_edits": c.get("auto_edits") or [], "review": "todo"}
            if tr_new:
                b["tr"] = tr_new
            bodies[c["id"]] = b
        if bodies:
            EditStore(run.proj).set_each(bodies)
        changed = sum(1 for b in bodies.values() if b.get("tr"))
        return {**_edit_result(pid), "groups": groups, "same": same, "changed": changed}

    def _current_cues(pid):
        run = make_run(pid)
        run.load_state()
        return run, run.render_context()[0]

    @app.post("/api/projects/{pid}/cues/{cid}/split")
    def split_cue(pid: str, cid: str, body: dict = Body(...)):
        """在 {"at": 秒} 处拆成两条，文字按时间比例切开（之后可以再改）。"""
        from ..core.edits import split_op

        run, cues = _current_cues(pid)
        cue = next((c for c in cues if c["id"] == cid), None)
        if not cue:
            raise HTTPException(404, "没有这条字幕")
        at = float(body["at"])
        if not (cue["start"] + 0.2 < at < cue["end"] - 0.2):
            raise HTTPException(400, "拆分点要在这条字幕中间（离两端至少 0.2 秒）")
        EditStore(run.proj).add_op(split_op(cue, at))
        return _edit_result(pid, cid + "a")

    @app.post("/api/projects/{pid}/cues/{cid}/pieces")
    def cue_pieces(pid: str, cid: str, body: dict = Body(...)):
        """“｜”分段的操作：{"action": "split", "at": k 或 "all"} 在第 k 个分界处拆成单独的字幕；
        {"action": "join", "at": k} 把第 k 个分界前后两段合成一段；
        {"action": "cut", "t": 秒} 在 t 秒处把所在的那一段分成两段（还是同一条字幕）；
        {"action": "type", "seg": i, "type": 类型} / {"action": "show", "seg": i, "show": "on" | "off" | null}
        单独设第 i 段（从 0 起）的类型 / 原文显不显示；设成说明类的，那一段拆出来单独成一条（说明要单独定位置）。"""
        from ..core import segments
        from ..core.edits import piece_cut_fields, piece_isolate_ops, piece_join_fields, piece_split_ops, piece_swap_fields

        run, cues = _current_cues(pid)
        cue = next((c for c in cues if c["id"] == cid), None)
        if not cue:
            raise HTTPException(404, "没有这条字幕")
        if body.get("action") == "swap":  # {"action": "swap", "seg": i, "with": j}：两段互换内容（改顺序）
            fields = piece_swap_fields(cue, int(body.get("seg", -1)), int(body.get("with", -1)))
            if not fields:
                raise HTTPException(400, "这条字幕没有这两段")
            EditStore(run.proj).set_fields(cid, fields)
            return _edit_result(pid, cid)
        if body.get("action") in ("type", "show", "layout"):
            n = len(segments.pieces(cue["orig"]["text"]))
            seg = int(body.get("seg", -1))
            if n < 2 or not 0 <= seg < n:
                raise HTTPException(400, "这条字幕没有这一段")
            store = EditStore(run.proj)
            if body["action"] == "type" and body.get("type") in ("info", "name", "title"):
                ops, nid = piece_isolate_ops(cue, seg)
                e = store.load()
                e["ops"] += ops
                e["cues"][nid] = {**e["cues"].get(nid, {}), "type": body["type"]}
                store.save(e)  # 拆出来 + 改类型算一次修改
                return _edit_result(pid, nid)
            act = body["action"]
            key, val = ("parts_type", body.get("type")) if act == "type" else (("parts_show", body.get("show")) if act == "show" else ("parts_layout", body.get("layout")))
            lst = list(cue.get(key) or [None] * n)
            lst[seg] = val or None
            store.set_fields(cid, {key: lst if any(x is not None for x in lst) else None})
            return _edit_result(pid, cid)
        if body.get("action") == "cut":
            fields = piece_cut_fields(cue, float(body["t"]))
            if not fields:
                raise HTTPException(400, "播放头要在某一段中间（离两端至少 0.2 秒），而且原文、译文的段数要对得上")
            EditStore(run.proj).set_fields(cid, fields)
            return _edit_result(pid, cid)
        n = len(segments.pieces(cue["orig"]["text"]))
        at = body.get("at")
        ks = list(range(1, n)) if at == "all" else [int(at)]
        if n < 2 or any(not 0 < k < n for k in ks):
            raise HTTPException(400, "这条字幕没有这个分段")
        store = EditStore(run.proj)
        if body.get("action") == "join":
            store.set_fields(cid, piece_join_fields(cue, ks[0]))
            return _edit_result(pid, cid)
        ops, first = piece_split_ops(cue, ks)
        e = store.load()
        e["ops"] += ops
        store.save(e)  # 几步拆分算一次修改，撤销一次就回来
        return _edit_result(pid, first)

    @app.post("/api/projects/{pid}/cues/merge")
    def merge_cues_batch(pid: str, body: dict = Body(...)):
        """把多选的 2 条及以上字幕（不必相邻）合并成一条整块。"""
        ids = body.get("ids") if isinstance(body, dict) else None
        if not isinstance(ids, list) or len(ids) < 2:
            raise HTTPException(400, "至少需要选择 2 条字幕才能合并")
        with _edit_lock(pid):
            run, cues = _current_cues(pid)
            try:
                head_id = EditStore(run.proj).add_merge_op(cues, ids)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return _edit_result(pid, head_id)

    @app.post("/api/projects/{pid}/cues/{cid}/merge")
    def merge_cue(pid: str, cid: str):
        """和下一条合并。"""
        with _edit_lock(pid):
            run, cues = _current_cues(pid)
            i = next((k for k, c in enumerate(cues) if c["id"] == cid), None)
            if i is None or i + 1 >= len(cues):
                raise HTTPException(400, "后面没有字幕可以合并")
            head_id = EditStore(run.proj).add_merge_op(cues, [cid, cues[i + 1]["id"]])
            return _edit_result(pid, head_id)

    @app.post("/api/projects/{pid}/cues")
    def insert_cue(pid: str, body: dict = Body(...)):
        """插入一条：{"start", "end", "orig"?, "tr"?, "type"?}"""
        run, _ = _current_cues(pid)
        store = EditStore(run.proj)
        nid = store.add_insert_op({"start": float(body["start"]), "end": float(body["end"]),
                                   "type": body.get("type", "dialogue"), "orig": body.get("orig", ""),
                                   "tr": body.get("tr") or {}})
        return _edit_result(pid, nid)

    def _source_item(run, sid):
        """时间轴上任意一块来源：字幕（c…）、画面字（o…）、语音（a…，也认融合时切开的 a33-2）。
        返回 {id, src: subs / ocr / asr, start, end, text}，画面字另带 rect 和原来的条目（event）；没有返回 None。"""
        for s in (run.results.get("align") or {}).get("subs", run.results.get("subs") or []):
            if s["id"] == sid:
                return {"id": sid, "src": "subs", "start": s["start"], "end": s["end"], "text": s["text"]}
        for e in run.results.get("ocr_refine") or []:
            if e["id"] == sid:
                return {"id": sid, "src": "ocr", "start": e["start"], "end": e["end"], "text": e["text"],
                        "rect": e["rect"], "event": e}
        for s in (run._asr_fixed(run.results.get("asr")) or {}).get("segments", []):
            if s["id"] == sid:
                return {"id": sid, "src": "asr", "start": s["start"], "end": s["end"], "text": s["text"],
                        **({"speaker": s["speaker"]} if s.get("speaker") else {})}
        for it in (run.results.get("fuse") or {}).get("items", []):
            if it["id"] == sid and it["src"] == "asr":
                return {"id": sid, "src": "asr", "start": it["start"], "end": it["end"], "text": it["text"],
                        **({"speaker": it["speaker"]} if it.get("speaker") else {})}
        return None

    def _source_hint(src_kind: str, cue_type: str = "dialogue") -> str:
        """新建 / 并入来源时给大模型的客观来源说明（区分画面说明牌 info 与画面说话台词硬字幕 dialogue）。"""
        if src_kind == "ocr":
            if cue_type in ("info", "name", "title"):
                return "这是画面上的说明/标题类文字：结合画面与前后文译成简洁准确的说明字幕，不要加原文里没有的内容"
            return "这是画面上打出的说话台词硬字幕：结合画面、说话人与前后紧邻对话语境译成自然连贯的台词（紧邻句若有同词附和或呼应须保持译法统一）"
        if src_kind == "asr":
            return "原文来自语音识别，可能有听错的字：结合前后文与画面理解，译成自然的台词字幕"
        return ""

    def _merged_glossary_meta(run):
        """读取最新术语表（作品表 + 单集人工表 + 翻译阶段沉淀表）以及本集概要与语体基调，供单条新建翻译/重译对齐整集上下文。"""
        from ..core import glossary as gl_mod

        sp = run.series_glossary_path()
        series_terms = gl_mod.load_series_terms(sp) if sp else []
        ep_terms = gl_mod.load_episode_terms(run.episode_glossary_path())
        saved = gl_mod.merge_terms(series_terms, ep_terms)
        tr_gl = (run.results.get("translate") or {}).get("glossary") or {}
        org_gl = (run.results.get("organize") or {}).get("glossary") or {}
        terms = gl_mod.merge_terms(saved, [dict(t, **{"from": run.proj.stem}) for t in tr_gl.get("terms", [])])
        summary = (tr_gl.get("summary") or org_gl.get("summary") or "").strip()
        style_profile = (tr_gl.get("style_profile") or org_gl.get("style_profile") or "").strip()
        return terms, summary, style_profile

    def _single_cue_image(run, cue, sources=()):
        """获取单条字幕所在时刻的参考画面截图（优先取原视频中间帧并缓存于 media/frames，无视频时回退来源特写）。"""
        if not run.cfg.llm.frames:
            return None
        has_vid = bool((run.results.get("probe") or {}).get("video") and run.proj.video and Path(run.proj.video).is_file())
        if has_vid:
            from ..sources import media

            mid_t = (float(cue.get("start", 0.0)) + float(cue.get("end", 0.0))) * 0.5
            try:
                got = media.grab_frames(str(run.proj.video), [mid_t], run.proj.media("frames"))
                p = got.get(round(mid_t * 2) / 2) or (next(iter(got.values())) if got else None)
                if p and Path(p).is_file():
                    return p
            except Exception:
                pass
        for s in sources or ():
            cp = s.get("crop")
            if cp and (run.proj / cp).is_file():
                return run.proj / cp
        return None

    def _source_text(run, src):
        """来源的文字当字幕原文：画面字的几行接成一句（画面上的换行只是排版），字幕 / 语音保留原来的换行。"""
        from ..core import segments

        lines = [l.strip() for l in (src["text"] or "").split("\n") if l.strip()]
        return (segments.joiner(run.src) if src["src"] == "ocr" else "\n").join(lines)

    def _source_for_llm(src, typ):
        """给大模型看的来源条目（带时间与可选声纹说话人）。"""
        if src["src"] == "ocr":
            return dict(src["event"], src="ocr")
        out = {k: src[k] for k in ("id", "src", "start", "end", "text")}
        if src.get("speaker"):
            out["speaker"] = src["speaker"]
        return out

    def _translate_one(run, cues, cue, hint, sources, edited=False):
        """新建 / 改了原文的一条字幕，配了大模型就按整集流水线上下文规格连贯翻译。返回 ({语言: {"orig", "tr"}}, 提示)。"""
        from ..llm.translate import translate_one_cue

        if run.cfg.llm_mode() != "api":
            return {}, "没有配置大模型接口，译文要自己填"
        ctx = sorted([c for c in cues if c["id"] != cue["id"]] + [cue], key=lambda c: (c["start"], c["end"]))
        i = ctx.index(cue)
        terms, summary, style_profile = _merged_glossary_meta(run)
        img_path = _single_cue_image(run, cue, sources)
        out, note = {}, None
        for tgt in (lang.canonical(t) for t in run.cfg.project.targets):
            try:
                got = translate_one_cue(
                    run.cfg, run.proj / "llm_cache", cue, ctx[max(0, i - 6): i + 7],
                    run.src, tgt, terms, hint, sources, orig_edited=edited,
                    summary=summary, style_profile=style_profile, all_cues=cues, image_path=img_path,
                )
                if got and got.get("tr"):
                    out[tgt] = got
            except env.Cancelled:
                raise
            except Exception as e:  # 翻译失败也照样保存，译文自己填
                note = f"翻译失败（{e}），译文要自己填"
        if not out and note is None:
            note = "大模型没给出译文，译文要自己填"
        return out, note

    def _cue_from_source(pid, sid, refuse_used=False):
        from ..core import segments
        from ..fusion.fuse import _bottom_center

        run, cues = _current_cues(pid)
        src = _source_item(run, sid)
        if src is None:
            raise HTTPException(404, "没有这一块来源")
        users = [c["id"] for c in cues if sid in c.get("sources", [])]
        if users and refuse_used:
            raise HTTPException(400, "这条画面字已经用在字幕里了")
        orig = _source_text(run, src)
        ocr = src["src"] == "ocr"
        # 画面字：底部正中的当台词（叠加的采访台词），其他位置的当说明（译文放在原文旁边）
        typ = "info" if ocr and not _bottom_center(src["event"]) else "dialogue"
        s_ins, e_ins = float(src["start"]), float(src["end"])
        if src["src"] == "asr":
            # 从 ASR 语音轨补建字幕时，与自动流水线一致施加温和阅读缓冲（避免物理发声起止掐头去尾），且不侵入前后已有主字幕
            lead_in, lead_out, min_gap = 0.08, 0.35, 0.05
            main_cues = [c for c in cues if not c.get("onscreen") and c.get("type") not in ("info", "name", "title")]
            if not any(c["start"] <= s_ins < c["end"] for c in main_cues):
                prev_end = max((c["end"] for c in main_cues if c["end"] <= s_ins), default=None)
                pad_in = lead_in if prev_end is None else min(lead_in, max(0.0, s_ins - prev_end - min_gap))
                if pad_in > 0.005:
                    s_ins = round(max(0.0, s_ins - pad_in), 3)
            if not any(c["start"] < e_ins <= c["end"] for c in main_cues):
                next_start = min((c["start"] for c in main_cues if c["start"] >= e_ins), default=None)
                pad_out = lead_out if next_start is None else min(lead_out, max(0.0, next_start - e_ins - min_gap))
                if pad_out > 0.005:
                    e_ins = round(e_ins + pad_out, 3)
        store = EditStore(run.proj)
        op = {"start": s_ins, "end": e_ins, "type": typ, "orig": orig, "tr": {}, "sources": [sid]}
        if ocr:
            op.update(rect=src["rect"], onscreen=True)
        if users:  # 来源已经用在别的字幕里，用户特意另建一条：重新翻译后也照样保留
            op["keep"] = True
        # 若由融合层或同期语音对齐了说话人，一并继承到新建字幕上，方便单条上下文翻译识别对话轮次
        fused_spk = next((it.get("speaker") for it in (run.results.get("fuse") or {}).get("items", [])
                          if it.get("id") == sid and it.get("speaker")), None) or src.get("speaker")
        if fused_spk:
            op["speaker"] = fused_spk
        cue = {"id": "__pending__", "start": s_ins, "end": e_ins, "type": typ, "sources": [sid],
               "orig": {"lang": run.src, "text": orig}, "tr": {},
               **({"speaker": fused_spk} if fused_spk else {})}
        alts, note = _translate_one(run, cues, cue, _source_hint(src["src"], typ), [_source_for_llm(src, typ)])
        op["tr"] = {k: segments.unbar(a["tr"], k) for k, a in alts.items()}
        nid = store.add_insert_op(op)
        if users:
            dup = "这一块已经用在 " + "、".join(f"#{u}" for u in users) + " 里了，两条会同时显示，记得删掉重复的部分"
            note = f"{dup}；{note}" if note else dup
        env.op_stage("写入字幕并重新注音…")
        return {**_edit_result(pid, nid), "note": note}

    @app.post("/api/projects/{pid}/sources/{sid}/cue")
    def cue_from_source(pid: str, sid: str):
        """时间轴上的一块字幕 / 画面字 / 语音新建成一条关联的字幕：时间用它的，原文用它的文字，配了大模型就顺手翻译。
        已经用在别的字幕里的也可以（补漏、另起一条），会提示重复。"""
        return _cue_from_source(pid, sid)

    @app.post("/api/projects/{pid}/ocr/{oid}/restore")
    def restore_ocr(pid: str, oid: str):
        """被丢弃 / 没用上的画面字恢复成一条字幕（已经用在字幕里的不行）。"""
        return _cue_from_source(pid, oid, refuse_used=True)

    @app.patch("/api/projects/{pid}/ocr/{oid}/avoid")
    def set_ocr_avoid(pid: str, oid: str, body: dict = Body(...)):
        """手动设置单个画面字的避让策略：{"avoid": true（强制避让）| false（强制不避让）| null（自动）}。"""
        avoid = body.get("avoid")
        if avoid is not None and not isinstance(avoid, bool):
            raise HTTPException(400, "avoid 必须是 true / false / null")
        _, proj = project_paths(pid)
        store = EditStore(proj)
        edits = store.set_ocr_avoid(oid, avoid)
        run = make_run(pid)
        run.load_state()
        cues, _, _, boxes = run.render_context()
        return {"cue": None, "tokens": None, "history": store.depth(),
                "patch": {"order": [c["id"] for c in cues], "cues": [], "tokens": {},
                          "hardsub": boxes, "history": store.depth(),
                          "orphans": [rebase.describe(o) for o in edits.get("orphans", [])],
                          "sources_changed": True}}

    def _zone_result(pid: str, edits: dict, zone=None):
        run = make_run(pid)
        run.load_state()
        cues, _, _, boxes = run.render_context()
        store = EditStore(run.proj)
        return {"cue": None, "tokens": None, "zone": zone, "history": store.depth(),
                "patch": {"order": [c["id"] for c in cues], "cues": [], "tokens": {},
                          "hardsub": boxes, "history": store.depth(),
                          "orphans": [rebase.describe(o) for o in edits.get("orphans", [])],
                          "edits": edits, "sources_changed": False}}

    @app.post("/api/projects/{pid}/avoid-zones")
    def add_avoid_zone(pid: str, body: dict = Body(...)):
        """新增手动避让区：{"start", "end", "rect": [x0,y0,x1,y1], "label"?: "..."}。"""
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            try:
                zone, edits = EditStore(proj).add_avoid_zone(
                    body.get("start"), body.get("end"), body.get("rect"), body.get("label", "")
                )
            except (TypeError, ValueError) as e:
                raise HTTPException(400, str(e))
            return _zone_result(pid, edits, zone=zone)

    @app.patch("/api/projects/{pid}/avoid-zones/{zid}")
    def update_avoid_zone(pid: str, zid: str, body: dict = Body(...)):
        """修改手动避让区的时间、位置或备注。"""
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            try:
                zone, edits = EditStore(proj).update_avoid_zone(zid, body)
            except (TypeError, ValueError) as e:
                raise HTTPException(400, str(e))
            if zone is None:
                raise HTTPException(404, f"找不到避让区 {zid}")
            return _zone_result(pid, edits, zone=zone)

    @app.delete("/api/projects/{pid}/avoid-zones/{zid}")
    def delete_avoid_zone(pid: str, zid: str):
        """删除手动避让区。"""
        _, proj = project_paths(pid)
        with _edit_lock(pid):
            deleted, edits = EditStore(proj).delete_avoid_zone(zid)
            if not deleted:
                raise HTTPException(404, f"找不到避让区 {zid}")
            return _zone_result(pid, edits)

    @app.post("/api/projects/{pid}/cues/{cid}/attach")
    def attach_source(pid: str, cid: str, body: dict = Body(...)):
        """把时间轴上的一块来源并入这条字幕（{"source": id}）：原文按时间先后接上它的文字（另起一屏），
        时间放宽到包住它，来源里加上它；配了大模型就按新的原文整句重译、重新分段。算一步撤销，标成待审校。
        {"mode": "replace"}：原文换成它的文字（画面字省掉了半句、语音才完整这类），时间不变（语音段的结尾常常拖到后面的静音里）。"""
        from ..core import segments
        from ..textutil import norm

        run, cues = _current_cues(pid)
        cue = next((c for c in cues if c["id"] == cid), None)
        if not cue:
            raise HTTPException(404, "没有这条字幕")
        sid = body.get("source") or ""
        replace = body.get("mode") == "replace"
        src = _source_item(run, sid)
        if src is None:
            raise HTTPException(404, "没有这一块来源")
        if sid in cue.get("sources", []) and not replace:
            raise HTTPException(400, "这一块已经关联在这条字幕上了")
        text = _source_text(run, src)
        old = cue["orig"]["text"]
        if replace:
            if not norm(text):
                raise HTTPException(400, "这一块没有文字")
            orig = text
        elif not norm(text) or norm(text) in norm(old):  # 文字已经在原文里（只是没记成来源）：只补关联和时间
            orig = old
        else:  # 按时间插到对应的位置：分了段、每段有时间的看每段的开头，否则看整条的开头
            spans = cue.get("parts") or [[cue["start"], cue["end"]]]
            ps = segments.pieces(old)
            if len(ps) != len(spans):
                ps, spans = [old], [[cue["start"], cue["end"]]]
            k = sum(1 for a, _ in spans if a <= src["start"])
            orig = "｜".join(p for p in ps[:k] + [text] + ps[k:] if p.strip())
        start, end = (cue["start"], cue["end"]) if replace else (min(cue["start"], src["start"]), max(cue["end"], src["end"]))
        sources = list(cue.get("sources", [])) + ([] if sid in cue.get("sources", []) else [sid])
        body = {"orig": orig, "start": start, "end": end, "sources": sources, "review": "todo", "parts": None}
        note = None
        if orig != old:
            items = run._items(cues)
            new = {k: v for k, v in cue.items() if k != "parts"}
            new.update(orig={**cue["orig"], "text": orig}, start=start, end=end, sources=body["sources"])
            alts, note = _translate_one(run, cues, new, _source_hint(src["src"], cue.get("type", "dialogue")),
                                        [items[x] for x in cue.get("sources", []) if x in items and x != sid]
                                        + [_source_for_llm(src, cue.get("type"))], edited=True)
            tr = {}
            for code, a in alts.items():
                same = norm(a.get("orig", "").replace("｜", "")) == norm(orig.replace("｜", ""))
                if same and len(segments.pieces(a["orig"])) == len(segments.pieces(a["tr"])):
                    body["orig"] = a["orig"]  # 大模型调整了分段（文字不变）
                    tr[code] = a["tr"]
                else:
                    tr[code] = segments.unbar(a["tr"], code)
            if tr:
                body["tr"] = tr
            elif note:
                note = note.replace("译文要自己填", "新加的部分要自己补进译文")
        EditStore(run.proj).set_fields(cid, body)
        env.op_stage("写入字幕并重新注音…")
        return {**_edit_result(pid, cid), "note": note}

    @app.delete("/api/projects/{pid}/edits/orphans")
    def clear_orphans(pid: str):
        """用户看过了：清掉对不上的修改列表。"""
        _, proj = project_paths(pid)
        store = EditStore(proj)
        e = store.load()
        e.pop("orphans", None)
        store.write_quiet(e)
        return {"ok": True}

    @app.post("/api/projects/{pid}/edits/{action}")
    def undo_redo(pid: str, action: str):
        if action not in ("undo", "redo"):
            raise HTTPException(404)
        from ..core.edits import describe_change

        _, proj = project_paths(pid)
        store = EditStore(proj)
        before = store.load()
        if (store.undo() if action == "undo" else store.redo()) is None:
            raise HTTPException(400, "没有可以撤销的修改" if action == "undo" else "没有可以重做的修改")
        after = store.load()
        change = describe_change(before, after, undone=action == "undo")
        ocr_avoid_changed = before.get("ocr_avoid") != after.get("ocr_avoid")
        avoid_zones_changed = before.get("avoid_zones") != after.get("avoid_zones")
        res = _edit_result(pid, change["id"], include_edits=avoid_zones_changed, force_ocr=ocr_avoid_changed)
        if ocr_avoid_changed:
            oid = change.pop("oid", None)
            if oid and change.get("at") is None:
                run = make_run(pid)
                run.load_stages(["probe", "ocr_refine"])
                ev = next((e for e in (run.results.get("ocr_refine") or []) if e["id"] == oid), None)
                if ev:
                    change["at"] = ev["start"]
        if change["id"] and res["cue"] is None:  # 那一条已经不在了（被拆分 / 合并掉）：只跳时间
            change["id"] = None
        return {**res, "changed": change}

    # ---------- 术语与读音词典 ----------
    @app.get("/api/series")
    def list_series():
        """所有作品：有作品目录的，加上登记过的项目里写了所属作品的。episodes = 登记过的集数。"""
        root = env.home() / "series"
        counts: dict[str, int] = {}
        for p in projects.all():
            sname = _brief_series(p)
            if sname:
                counts[sname] = counts.get(sname, 0) + 1
        names = {d.name for d in root.iterdir() if d.is_dir()} if root.is_dir() else set()
        out = []
        for name in sorted(names | set(counts)):
            d = root / name
            terms = load_json(d / "glossary.json", {"terms": []})["terms"]
            out.append({"name": name, "terms": len(terms), "episodes": counts.get(name, 0),
                        "settings": (d / "series.toml").is_file()})  # 有默认设置：新建这部作品的集时复制一份
        return out

    def _brief_series(p):
        import tomllib

        video = Path(p["video"])
        root = Path(p["workdir"]) if p.get("workdir") else video.with_name(video.stem + ".nyasub")
        try:
            return tomllib.loads((root / "project.toml").read_text(encoding="utf-8")).get("project", {}).get("series", "")
        except Exception:
            return ""

    @app.get("/api/projects/{pid}/glossary")
    def get_glossary(pid: str):
        from ..core import glossary as gl_mod

        run = make_run(pid)
        run.load_state()
        sp = run.series_glossary_path()
        series_terms = gl_mod.load_series_terms(sp) if sp else []
        ep_terms = gl_mod.load_episode_terms(run.episode_glossary_path())
        saved = gl_mod.merge_terms(series_terms, ep_terms)
        gl = (run.results.get("translate") or {}).get("glossary") or {}
        saved = gl_mod.merge_terms(saved, [dict(t, **{"from": run.proj.stem}) for t in gl.get("terms", [])])
        return {"series": run.cfg.project.series, "context": run.cfg.project.context, "summary": gl.get("summary", ""),
                "path": str(run.glossary_path()), "episode": run.proj.stem, "terms": saved}

    @app.put("/api/projects/{pid}/glossary")
    def put_glossary(pid: str, body: dict = Body(...)):
        """整表替换：{"terms": [{"src", "reading", "tr", "type", "note", "from", "aliases", "relations", "scope"}]}。改了要重新翻译才生效。"""
        from ..core import glossary as gl_mod

        run = make_run(pid)
        terms = gl_mod.merge_terms([c for t in body.get("terms") or [] if (c := gl_mod.clean_term(t, default_from="manual"))])
        sp = run.series_glossary_path()
        if sp and not gl_mod.should_sync_to_series(run.cfg):
            # 纪录片 / 仅单集同步模式：明确属于作品级或人工编辑的共享条目写作品表，单集自动条目写单集表
            ep_only = [t for t in terms if t.get("from") == run.proj.stem and not t.get("edited") and t.get("scope") != "series"]
            shared = [t for t in terms if t not in ep_only]
            save_json(sp, {"version": gl_mod.SCHEMA_VERSION, "terms": shared})
            save_json(run.episode_glossary_path(), {"version": gl_mod.SCHEMA_VERSION, "terms": ep_only})
        else:
            save_json(run.glossary_path(), {"version": gl_mod.SCHEMA_VERSION, "terms": terms})
        return {"terms": terms, "plan": run.plan()}

    def _reading_files(run):
        files = {"global": env.home() / "readings.json"}
        if run.cfg.project.series:
            files["series"] = config_mod.series_dir(run.cfg.project.series) / "readings.json"
        return files

    @app.get("/api/projects/{pid}/readings")
    def get_readings(pid: str):
        run = make_run(pid)
        return {k: load_json(f, {"entries": []})["entries"] for k, f in _reading_files(run).items()}

    @app.put("/api/projects/{pid}/readings")
    def put_readings(pid: str, body: dict = Body(...)):
        """{"global": [...], "series": [...]}：整表替换，然后重新注音。"""
        run = make_run(pid)
        for k, f in _reading_files(run).items():
            if k in body:
                entries = [{kk: vv for kk, vv in e.items() if kk in ("lang", "src", "reading", "proper")}
                           for e in body[k] if (e.get("src") or "").strip() and (e.get("reading") or "").strip()]
                save_json(f, {"entries": entries})
        _reannotate(pid)
        return get_readings(pid)

    @app.post("/api/projects/{pid}/readings")
    def add_reading(pid: str, body: dict = Body(...)):
        """{"lang": "ja", "src": "積丹", "reading": "しゃこたん", "scope": "series" | "global"}"""
        run = make_run(pid)
        series = run.cfg.project.series
        scope = body.get("scope") or ("series" if series else "global")
        path = (config_mod.series_dir(series) if scope == "series" and series else env.home()) / "readings.json"
        data = load_json(path, {"entries": []})
        entry = {k: body[k] for k in ("lang", "src", "reading") if body.get(k)}
        if "proper" in body:
            entry["proper"] = bool(body["proper"])
        data["entries"] = [e for e in data["entries"] if not (e.get("src") == entry["src"] and e.get("lang") == entry.get("lang"))]
        data["entries"].insert(0, entry)
        save_json(path, data)
        _reannotate(pid)
        return {"saved": str(path), "entries": len(data["entries"])}

    @app.post("/api/projects/{pid}/cues/{cid}/retranslate")
    def retranslate(pid: str, cid: str, body: dict = Body(default={})):
        from ..llm.translate import retranslate as do

        run = make_run(pid)
        run.load_state()
        if run.cfg.llm_mode() != "api":
            raise HTTPException(400, "没有配置大模型接口，不能单条重译")
        cues, _, _, _ = run.render_context()
        i = next((k for k, c in enumerate(cues) if c["id"] == cid), None)
        if i is None:
            raise HTTPException(404, "没有这条字幕")
        tgt = lang.canonical(body.get("lang") or run.cfg.project.targets[0])
        terms, summary, style_profile = _merged_glossary_meta(run)
        items = run._items(cues)
        # 用户手动改过原文（这一条，或者拆分前的那一条）：重译以改后的原文为准，来源只看时间和语境
        fields = EditStore(run.proj).load()["cues"]
        base = rebase.split_id(cid)[0]
        edited = "orig" in fields.get(cid, {}) or (base is not None and "orig" in fields.get(base, {}))
        cue_srcs = [items[x] for x in cues[i].get("sources", []) if x in items]
        img_path = _single_cue_image(run, cues[i], cue_srcs)
        alts = do(run.cfg, run.proj / "llm_cache", cues[i], cues[max(0, i - 4): i + 5], run.src, tgt, terms,
                  body.get("instruction", ""), cue_srcs, orig_edited=edited,
                  summary=summary, style_profile=style_profile, image_path=img_path)
        return {"alts": alts, "lang": tgt}

    @app.post("/api/projects/{pid}/cues/{cid}/relisten")
    def relisten_cue(pid: str, cid: str, body: dict = Body(default={})):
        """审校页单条精听：截取该句前后 ±3 秒原声 + 关键帧 + 术语表发给多模态大模型，返回建议原文与译文。"""
        from ..llm.listen import relisten_one

        run = make_run(pid)
        run.load_state()
        cues, _, _, _ = run.render_context()
        i = next((k for k, c in enumerate(cues) if c["id"] == cid), None)
        if i is None:
            raise HTTPException(404, "没有这条字幕")
        tgt = lang.canonical(body.get("lang") or run.cfg.project.targets[0])
        tr_stage = run.results.get("translate") or {}
        gl_file = load_json(run.proj / "glossary.json")
        terms = (gl_file or tr_stage.get("glossary") or {}).get("terms", [])
        audio_rel = (run.results.get("audio") or {}).get("wav")
        wav_path = (run.proj / audio_rel) if audio_rel else (run.proj / "media" / "audio.wav")
        vocals_cand = run.proj.media("vocals.wav")
        vocals_wav = vocals_cand if vocals_cand.exists() else None
        audio_offset = float((run.results.get("probe") or {}).get("audio_offset") or 0.0)
        try:
            got = relisten_one(
                cues[i], cues[max(0, i - 3): i + 4], run.cfg, run.proj / "llm_cache",
                wav_path, run.proj.video, run.proj / "media" / "relisten",
                lang.get(run.src), lang.get(tgt), terms=terms,
                instruction=body.get("instruction", ""), audio_offset=audio_offset,
                vocals_wav=vocals_wav,
            )
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {**got, "lang": tgt}

    @app.post("/api/projects/{pid}/cues/retranslate_batch")
    def retranslate_batch_cues(pid: str, body: dict = Body(default={})):
        """整批重译多条字幕（复用整部翻译的节目信息、术语表、前后文和排版规则），算一步撤销。"""
        from ..llm.translate import retranslate_batch as do_batch

        ids = list(body.get("ids") or [])
        if not ids:
            raise HTTPException(400, "要先选中要重译的字幕")
        run = make_run(pid)
        run.load_state()
        if run.cfg.llm_mode() != "api":
            raise HTTPException(400, "没有配置大模型接口，不能整批重译")
        cues, _, _, _ = run.render_context()
        new_type = body.get("type") or None
        if new_type:
            want = set(ids)
            cues = [{**c, "type": new_type} if c["id"] in want else c for c in cues]
        tr_stage = run.results.get("translate") or {}
        gl_file = load_json(run.proj / "glossary.json")
        terms = (gl_file or tr_stage.get("glossary") or {}).get("terms", [])
        summary = tr_stage.get("summary") or ""
        instruction = body.get("instruction") or ""
        targets = [lang.canonical(body["lang"])] if body.get("lang") else [lang.canonical(t) for t in run.cfg.project.targets]
        updates = {}
        for tgt in targets:
            got = do_batch(run.cfg, run.proj / "llm_cache", cues, ids, run.src, tgt, terms,
                           summary=summary, instruction=instruction)
            for cid, tr_text in got.items():
                cur = updates.setdefault(cid, {"tr": {}})
                cur["tr"][tgt] = tr_text
                if new_type:
                    cur["type"] = new_type
        if not updates:
            raise HTTPException(500, "大模型没有返回有效译文，请重试")
        EditStore(run.proj).set_each(updates)
        env.op_stage("写入译文并重新注音…")
        return {**_edit_result(pid), "updated": len(updates)}

    @app.post("/api/projects/{pid}/cues/identify_song")
    def identify_selected_song(pid: str, body: dict = Body(default={})):
        """审校页多选字幕辨曲/查库：先匹配作品歌曲库；未命中则切选中区间原声辨曲 + 阶段 1~3 查词。
        仅返回识别结果与候选列表供用户确认，绝不自动盲改字幕。"""
        from ..core import songs as songs_mod
        from ..llm import research

        ids = list(body.get("ids") or [])
        if not ids:
            raise HTTPException(400, "要先选中字幕")
        run = make_run(pid)
        run.load_state()
        cues, _, _, _ = run.render_context()
        want = set(ids)
        block = [c for c in cues if c["id"] in want]
        if not block:
            raise HTTPException(404, "未找到选中的字幕")

        series_name = run.cfg.project.series or ""
        sdir = config_mod.series_dir(series_name) if series_name else None
        env.op_stage("匹配作品歌曲库…")
        lib_songs = songs_mod.load_songs(sdir)
        matched_song, mapping, score = songs_mod.match_song_library(block, lib_songs)
        if matched_song and mapping:
            return {
                "matched_library_song": matched_song,
                "matched_count": len(mapping),
                "total": len(block),
                "score": round(score, 1),
                "identified": None,
                "lookup": None,
            }

        orig_wav_rel = (run.results.get("audio") or {}).get("wav")
        orig_wav = (run.proj / orig_wav_rel) if orig_wav_rel else None
        env.op_stage("切取选中区间原声辨认歌曲…")
        ident = songs_mod.identify_song_from_audio(
            orig_wav, block[0]["start"], block[-1]["end"], block, run.cfg, cache_dir=run.proj / "llm_cache",
        )
        lookup = None
        if ident and ident.get("title"):
            env.op_stage(f"检索《{ident['title']}》官方歌词候选…")
            lookup = research.lookup_song_candidates(
                title=ident["title"], artist=ident.get("artist", ""), series=series_name,
                cfg=run.cfg, cache_dir=run.proj / "llm_cache",
            )
        return {
            "matched_library_song": None,
            "matched_count": 0,
            "total": len(block),
            "score": 0.0,
            "identified": ident,
            "lookup": lookup,
        }

    @app.post("/api/projects/{pid}/cues/align_song")
    def align_selected_song(pid: str, body: dict = Body(...)):
        """审校页多选「对齐歌曲」闭环：
        1. 若勾选入库且有所属作品，先 upsert 到作品歌曲库；
        2. 标为 type=song、替换官方标准原文、二次声学卡拍或 LRC 时间校准、填入已有锁译文；
        3. 若勾选补译且有未锁译文，调用整批重译补齐并沉淀回作品歌曲库；
        4. 通过 EditStore.set_each 一次性写入，算一步撤销（Ctrl+Z 可整步回滚）。"""
        from ..core import songs as songs_mod
        from ..llm.translate import retranslate_batch as do_batch

        ids = list(body.get("ids") or [])
        song_in = body.get("song")
        if not ids or not isinstance(song_in, dict):
            raise HTTPException(400, "需要选中字幕并提供确认好的歌曲")
        translate_missing = bool(body.get("translate_missing", True))
        save_to_library = bool(body.get("save_to_library", True))

        run = make_run(pid)
        run.load_state()
        cues, _, _, _ = run.render_context()
        series_name = run.cfg.project.series or ""
        sdir = config_mod.series_dir(series_name) if series_name else None

        try:
            song = songs_mod.upsert_song(sdir, song_in) if (save_to_library and sdir) else songs_mod.normalize_song(song_in)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if not song:
            raise HTTPException(400, "无效的歌曲数据（缺少歌名或歌词）")

        targets = [lang.canonical(t) for t in run.cfg.project.targets]
        primary_tgt = targets[0] if targets else "zh-Hans"
        orig_wav_rel = (run.results.get("audio") or {}).get("wav")
        orig_wav = (run.proj / orig_wav_rel) if orig_wav_rel else None
        vocals_wav = run.proj.media("vocals.wav") if run.proj.media("vocals.wav").exists() else None

        pre_locked_lines = {
            idx for idx, ln in enumerate(song.get("lines") or [])
            if str((ln.get("tr") or {}).get(primary_tgt) or "").strip()
        }
        whole_translated = 0
        if translate_missing and run.cfg.llm_mode() == "api":
            env.op_stage(f"统一翻译《{song['title']}》整首歌词…")
            whole_translated = songs_mod.translate_whole_song(
                song, run.cfg, targets, cache_dir=run.proj / "llm_cache", src_code=run.src,
            )
            if whole_translated > 0 and save_to_library and sdir:
                song = songs_mod.upsert_song(sdir, song)

        env.op_stage(f"对齐《{song['title']}》原文并校准时间…")
        res = songs_mod.align_selected_cues_with_song(
            cues, ids, song, run.cfg, orig_wav=orig_wav, vocals_wav=vocals_wav, tgt_code=primary_tgt,
        )
        updates = res["updates"]
        need_tr = res["need_translate_ids"]
        pre_locked_cues = 0
        newly_tr_cues = 0
        for ac in res["aligned_cues"]:
            if ac.get("song_locked") and primary_tgt in (ac.get("tr") or {}):
                sp = (ac.get("song_ref") or {}).get("lines")
                if isinstance(sp, list) and len(sp) == 2 and all(j in pre_locked_lines for j in range(int(sp[0]), int(sp[1]))):
                    pre_locked_cues += 1
                else:
                    newly_tr_cues += 1
        translated_count = newly_tr_cues
        saved_tr_count = whole_translated

        if translate_missing and need_tr and run.cfg.llm_mode() == "api":
            env.op_stage(f"补齐缺失歌词译文（{len(need_tr)} 句）…")
            tr_stage = run.results.get("translate") or {}
            gl_file = load_json(run.proj / "glossary.json")
            terms = (gl_file or tr_stage.get("glossary") or {}).get("terms", [])
            ep_summary = tr_stage.get("summary") or ""
            song_hint = f"本段为歌曲《{song['title']}》（{song.get('artist') or '未知歌手'}），请按歌词风格准确优美翻译，保持韵律与连贯。"
            work_cues = res["work_cues"]
            by_id = {c["id"]: c for c in res["aligned_cues"]}
            for tgt in targets:
                got = do_batch(
                    run.cfg, run.proj / "llm_cache", work_cues, need_tr, run.src, tgt, terms,
                    summary=ep_summary, instruction=song_hint,
                )
                for cid, tr_text in got.items():
                    upd = updates.setdefault(cid, {"type": "song"})
                    upd.setdefault("tr", {})[tgt] = tr_text
                    if cid in by_id:
                        by_id[cid].setdefault("tr", {})[tgt] = {"text": tr_text}
                    if tgt == primary_tgt:
                        translated_count += 1
            if save_to_library and sdir:
                for tgt in targets:
                    saved_tr_count += songs_mod.save_translated_songs(res["aligned_cues"], sdir, tgt)

        if updates:
            EditStore(run.proj).set_each(updates)
        return {
            **_edit_result(pid),
            "song": song,
            "matched": res["matched"],
            "total": res["total"],
            "locked": pre_locked_cues,
            "translated": translated_count,
            "saved_to_library": bool(save_to_library and sdir),
            "saved_translations": saved_tr_count,
        }

    def _find_project_song(run, song_id: str, anchor_cue: dict | None = None):
        from ..core import songs as songs_mod

        series_name = run.cfg.project.series or ""
        sdir = config_mod.series_dir(series_name) if series_name else None
        lib_songs = songs_mod.load_songs(sdir)
        ref_title = ((anchor_cue or {}).get("song_ref") or {}).get("title") or ""
        song = (
            next((s for s in lib_songs if s.get("id") == song_id), None)
            or next((s for s in lib_songs if s.get("title") == song_id), None)
            or (next((s for s in lib_songs if s.get("title") == ref_title), None) if ref_title else None)
        )
        return song, sdir

    def _song_occurrence_blocks(cues: list[dict], song: dict) -> list[list[dict]]:
        sid, stitle = song.get("id"), song.get("title")
        matched = [
            c for c in cues
            if (c.get("song_ref") or {}).get("id") == sid
            or (stitle and (c.get("song_ref") or {}).get("title") == stitle)
        ]
        matched.sort(key=lambda c: (c["start"], c["end"]))
        blocks: list[list[dict]] = []
        for c in matched:
            if blocks and c["start"] - blocks[-1][-1]["end"] <= 45.0:
                blocks[-1].append(c)
            else:
                blocks.append([c])
        return blocks

    @app.get("/api/projects/{pid}/songs/{song_id}/sheet")
    def get_project_song_sheet(pid: str, song_id: str, anchor_cid: str = ""):
        """查看当前歌曲的完整歌词清单、当前段落已命中条目与漏句预估时间（供审校页一键跳转或补录漏听歌词）。"""
        run, cues = _current_cues(pid)
        anchor_cue = next((c for c in cues if c["id"] == anchor_cid), None) if anchor_cid else None
        song, sdir = _find_project_song(run, song_id, anchor_cue=anchor_cue)
        if not song:
            raise HTTPException(404, "作品歌曲库中未找到这首歌（可在「设置 › 作品 › 歌曲库」中检查）")
        if songs_mod_sync := getattr(__import__("nyasub.core.songs", fromlist=["sync_identical_line_translations"]), "sync_identical_line_translations", None):
            if songs_mod_sync(song) > 0 and sdir:
                from ..core import songs as songs_mod

                song = songs_mod.upsert_song(sdir, song)

        blocks = _song_occurrence_blocks(cues, song)
        active_block: list[dict] = []
        block_idx = 0
        if blocks:
            if anchor_cid:
                hit_b = next((bi for bi, b in enumerate(blocks) if any(c["id"] == anchor_cid for c in b)), None)
                if hit_b is not None:
                    block_idx = hit_b
                elif anchor_cue:
                    at = 0.5 * (anchor_cue["start"] + anchor_cue["end"])
                    block_idx = min(range(len(blocks)), key=lambda bi: min(abs(0.5 * (c["start"] + c["end"]) - at) for c in blocks[bi]))
            active_block = blocks[block_idx]

        lines = song.get("lines") or []
        n_lines = len(lines)
        by_line: dict[int, list[dict]] = {j: [] for j in range(n_lines)}
        anchors: list[tuple[int, float, float, float | None]] = []
        for c in active_block:
            ref = c.get("song_ref") or {}
            span = ref.get("lines")
            if isinstance(span, list) and len(span) == 2:
                j0, j1 = int(span[0]), int(span[1])
            elif isinstance(ref.get("line"), int):
                j0, j1 = int(ref["line"]), int(ref["line"]) + 1
            else:
                continue
            for j in range(max(0, j0), min(n_lines, j1)):
                by_line[j].append({"id": c["id"], "start": c["start"], "end": c["end"], "split": ref.get("split")})
            if 0 <= j0 < n_lines and ref.get("split") != "second":
                lt = lines[j0].get("t")
                anchors.append((j0, float(c["start"]), float(c["end"]), float(lt) if lt is not None else None))
        anchors.sort(key=lambda x: (x[0], x[1]))

        def _est_lrc_start(j: int) -> float | None:
            lt = lines[j].get("t")
            if lt is None:
                return None
            t_j = float(lt)
            lrc_anc = [a for a in anchors if a[3] is not None]
            if not lrc_anc:
                return None
            prev_a = max((a for a in lrc_anc if a[0] <= j), key=lambda a: (a[0], a[1]), default=None)
            next_a = min((a for a in lrc_anc if a[0] >= j), key=lambda a: (a[0], a[1]), default=None)
            # 真实录音速率恒为 1.0x（±6% 以内代表无剪辑连续播放）；超出该范围说明两锚点之间节目裁掉了间奏或做了剪辑拼接，
            # 此时按 LRC 时间戳距离 |a_lrc_t - t_j| 取同一剪辑段内的最近锚点按 1.0x 推算，避免跨间奏均摊剪辑差值。
            if prev_a and next_a and prev_a[0] < j < next_a[0] and next_a[3] - prev_a[3] > 0.2:
                rate = (next_a[1] - prev_a[1]) / (next_a[3] - prev_a[3])
                if 0.94 <= rate <= 1.06:
                    return max(0.0, prev_a[1] + (t_j - prev_a[3]) * rate)
            near_a = min(lrc_anc, key=lambda a: (abs(a[3] - t_j), abs(a[0] - j)))
            est = max(0.0, near_a[1] + (t_j - near_a[3]))
            if prev_a and next_a and prev_a[0] < j < next_a[0] and next_a[1] > prev_a[2] + 0.8:
                est = min(max(est, prev_a[2] + 0.06), next_a[1] - 0.4)
            return est

        matched_js = [j for j, cs in by_line.items() if cs]
        min_j = min(matched_js) if matched_js else -1
        max_j = max(matched_js) if matched_js else -1

        rows = []
        for j, ln in enumerate(lines):
            mcs = by_line[j]
            est_s: float | None = None
            est_e: float | None = None
            if not mcs and anchors:
                est_s = _est_lrc_start(j)
                if est_s is not None:
                    nxt_s = _est_lrc_start(j + 1) if j + 1 < n_lines else None
                    if nxt_s is not None and nxt_s > est_s + 0.5:
                        est_e = min(est_s + 6.0, max(est_s + 1.4, nxt_s - 0.08))
                    else:
                        est_e = est_s + 3.2
                else:
                    prev_a = max((a for a in anchors if a[0] < j), key=lambda a: a[0], default=None)
                    next_a = min((a for a in anchors if a[0] > j), key=lambda a: a[0], default=None)
                    if prev_a and next_a and next_a[1] > prev_a[2] + 0.3:
                        slots = max(1, next_a[0] - prev_a[0] - 1)
                        k_slot = j - prev_a[0] - 1
                        win_s, win_e = prev_a[2] + 0.06, next_a[1] - 0.06
                        step_d = max(0.5, (win_e - win_s) / slots)
                        est_s = win_s + k_slot * step_d
                        est_e = min(win_e, est_s + max(0.45, step_d - 0.05))
                    elif prev_a:
                        k_after = j - prev_a[0]
                        est_s = prev_a[2] + 0.15 + (k_after - 1) * 3.2
                        est_e = est_s + 3.0
                    elif next_a:
                        k_before = next_a[0] - j
                        est_e = max(0.5, next_a[1] - 0.15 - (k_before - 1) * 3.2)
                        est_s = max(0.0, est_e - 3.0)
                if est_s is not None and est_e is not None:
                    next_a = min((a for a in anchors if a[0] > j and a[1] > est_s + 0.35), key=lambda a: a[1], default=None)
                    if next_a and est_e > next_a[1] - 0.05:
                        est_e = max(est_s + 0.35, next_a[1] - 0.05)
                    est_s, est_e = round(est_s, 3), round(max(est_s + 0.35, est_e), 3)

            rows.append({
                "index": j,
                "orig": ln.get("orig", ""),
                "tr": ln.get("tr") or {},
                "lrc_t": ln.get("t"),
                "matched_cues": mcs,
                "in_gap": bool(not mcs and min_j >= 0 and min_j < j < max_j),
                "est_start": est_s,
                "est_end": est_e,
            })

        return {
            "song": {"id": song["id"], "title": song["title"], "artist": song.get("artist", ""), "role": song.get("role", "")},
            "occurrence_index": block_idx,
            "occurrence_count": len(blocks),
            "matched_range": [min_j, max_j] if min_j >= 0 else None,
            "lines": rows,
        }

    @app.post("/api/projects/{pid}/songs/{song_id}/insert_lines")
    def insert_project_song_lines(pid: str, song_id: str, body: dict = Body(...)):
        """从作品歌曲库一键补录漏听的歌词行（复用已有锁译文，缺失译文可选自动补译并沉淀回歌曲库，整批算一步撤销）。"""
        from ..core import songs as songs_mod
        from ..llm.translate import retranslate_batch as do_batch

        items_in = list(body.get("items") or [])
        if not items_in:
            raise HTTPException(400, "请先勾选要补录的歌词行")
        translate_missing = bool(body.get("translate_missing", True))
        anchor_cid = str(body.get("anchor_cid") or "")

        with _edit_lock(pid):
            run, cues = _current_cues(pid)
            anchor_cue = next((c for c in cues if c["id"] == anchor_cid), None) if anchor_cid else None
            song, sdir = _find_project_song(run, song_id, anchor_cue=anchor_cue)
            if not song:
                raise HTTPException(404, "作品歌曲库中未找到这首歌")

            targets = [lang.canonical(t) for t in run.cfg.project.targets]
            primary_tgt = targets[0] if targets else "zh-Hans"
            songs_mod.sync_identical_line_translations(song)
            whole_translated = 0
            if translate_missing and run.cfg.llm_mode() == "api":
                need_song_tr = any(
                    not str((ln.get("tr") or {}).get(t) or "").strip()
                    for ln in (song.get("lines") or [])
                    for t in targets
                )
                if need_song_tr:
                    env.op_stage(f"统一补齐《{song['title']}》整首歌词库译文…")
                    whole_translated = songs_mod.translate_whole_song(
                        song, run.cfg, targets, cache_dir=run.proj / "llm_cache", src_code=run.src,
                    )
                    if whole_translated > 0 and sdir:
                        song = songs_mod.upsert_song(sdir, song)

            song_lines = song.get("lines") or []
            # 若当前段落已对齐的歌词带 ♪ 前缀，则补录行自动沿用同样的 ♪ 风格；若不带（如独立 OP/ED 版式），保持纯文本一致
            peer_blocks = _song_occurrence_blocks(cues, song)
            peer_cues = (
                next((b for b in peer_blocks if anchor_cid and any(c["id"] == anchor_cid for c in b)), None)
                or ([anchor_cue] if anchor_cue else (peer_blocks[0] if peer_blocks else []))
            )
            use_note_prefix = any(
                ((c.get("orig") or {}).get("text") or "").lstrip().startswith(("♪", "♬"))
                for c in peer_cues if c
            )

            def _fmt_note(txt: str) -> str:
                t_clean = (txt or "").strip()
                if use_note_prefix and t_clean and not t_clean.startswith(("♪", "♬")):
                    return "♪ " + t_clean
                return t_clean

            ops: list[dict] = []
            temp_cues: list[dict] = []
            locked_count = 0
            for idx_item, it in enumerate(items_in):
                try:
                    j = int(it["line_index"])
                    s_t = round(max(0.0, float(it["start"])), 3)
                    e_t = round(max(s_t + 0.3, float(it["end"])), 3)
                except (KeyError, TypeError, ValueError) as exc:
                    raise HTTPException(400, "补录歌词参数无效（缺少行号或起止时间）") from exc
                if not (0 <= j < len(song_lines)):
                    raise HTTPException(400, f"歌词行号超出范围：{j}")
                ln = song_lines[j]
                ln_tr = ln.get("tr") if isinstance(ln.get("tr"), dict) else {}
                tr_existing = {tgt: _fmt_note(str(ln_tr[tgt])) for tgt in targets if str(ln_tr.get(tgt) or "").strip()}
                is_locked = bool(tr_existing.get(primary_tgt))
                if is_locked:
                    locked_count += 1
                sref = {"id": song["id"], "title": song["title"], "lines": [j, j + 1]}
                tmp_id = f"__song_ins_{idx_item}__"
                orig_val = _fmt_note(ln.get("orig", ""))
                op = {
                    "start": s_t,
                    "end": e_t,
                    "type": "song",
                    "orig": orig_val,
                    "tr": dict(tr_existing),
                    "song_ref": sref,
                    "song_locked": is_locked,
                }
                ops.append(op)
                temp_cues.append({
                    "id": tmp_id,
                    "start": s_t,
                    "end": e_t,
                    "type": "song",
                    "sources": [],
                    "onscreen": False,
                    "orig": {"lang": run.src, "text": orig_val},
                    "tr": {k: {"text": v} for k, v in tr_existing.items()},
                    "song_ref": sref,
                    "song_locked": is_locked,
                })

            translated_count = whole_translated
            if translate_missing and run.cfg.llm_mode() == "api":
                need_any = any(tgt not in op["tr"] for op in ops for tgt in targets)
                if need_any:
                    tr_stage = run.results.get("translate") or {}
                    gl_file = load_json(run.proj / "glossary.json")
                    terms = (gl_file or tr_stage.get("glossary") or {}).get("terms", [])
                    ep_summary = tr_stage.get("summary") or ""
                    song_hint = f"本段为歌曲《{song['title']}》（{song.get('artist') or '未知歌手'}），请按歌词风格准确优美翻译，保持韵律与连贯。"
                    work_cues = sorted(list(cues) + temp_cues, key=lambda c: (c["start"], c["end"]))
                    for tgt in targets:
                        need_ids = [tc["id"] for tc, op in zip(temp_cues, ops) if tgt not in op["tr"]]
                        if not need_ids:
                            continue
                        env.op_stage(f"翻译补录歌词（{len(need_ids)} 句）…")
                        try:
                            got = do_batch(
                                run.cfg, run.proj / "llm_cache", work_cues, need_ids, run.src, tgt, terms,
                                summary=ep_summary, instruction=song_hint,
                            )
                        except env.Cancelled:
                            raise
                        except Exception as exc:
                            env.log(f"  补录歌词自动翻译失败（{exc}），译文留空供手填")
                            got = {}
                        for tc, op in zip(temp_cues, ops):
                            tr_text = (got.get(tc["id"]) or "").strip()
                            if tr_text:
                                op["tr"][tgt] = tr_text
                                tc["tr"][tgt] = {"text": tr_text}
                                if tgt == primary_tgt:
                                    translated_count += 1
                    if sdir:
                        for tgt in targets:
                            songs_mod.save_translated_songs(temp_cues, sdir, tgt)

            nids = EditStore(run.proj).add_insert_ops(ops)
            env.op_stage("写入字幕并重新注音…")
            return {
                **_edit_result(pid, nids[0]),
                "inserted_ids": nids,
                "inserted": len(nids),
                "locked": locked_count,
                "translated": translated_count,
            }

    @app.post("/api/projects/{pid}/export")
    def export(pid: str, body: dict = Body(default={})):
        run = make_run(pid)
        names = run.export(body.get("profiles"))
        return {"files": names, "dir": str(Path(run.proj.video).parent)}

    @app.post("/api/projects/{pid}/export_broadcast")
    def export_broadcast(pid: str):
        """只输出广播字幕原样，不用先跑完整个流程（排进任务队列：要把视频读一遍，几十秒到一两分钟）。"""
        return {**_submit(pid, "broadcast", {}), "file": make_run(pid).broadcast_name()}

    @app.post("/api/projects/{pid}/export_video")
    def export_video(pid: str, body: dict = Body(...)):
        """{"mode": "mux" | "burn", "profiles": [方案名]（可选）}：排进任务队列输出视频，进度推到项目频道。"""
        mode = body.get("mode")
        if mode not in pipeline.VIDEO_STAGES:
            raise HTTPException(400, "mode 只能是 mux / burn")
        return {**_submit(pid, mode, {"profiles": body.get("profiles") or None}), "file": make_run(pid).video_names()[mode]}

    # ---------- 媒体 ----------
    def _media_info(pid):
        from ..sources import media

        p, proj = project_paths(pid)
        info = load_json(proj.stage("probe.json"))
        if info is None:
            info = _probe_cached(proj, p["video"])
        return p, proj, info

    @app.get("/api/projects/{pid}/media/video")
    def video(pid: str):
        """能直接播放的原视频，或者旧版生成的 proxy2.mp4。其他情况走 /media/source + HLS。"""
        from ..sources import media

        p, proj, info = _media_info(pid)
        if media.browser_playable(p["video"], info):
            return FileResponse(p["video"])
        if proj.media(media.PROXY_NAME).exists():
            return FileResponse(proj.media(media.PROXY_NAME), media_type="video/mp4")
        raise HTTPException(404, "这个视频要先转预览：见 /media/source")

    @app.get("/api/projects/{pid}/media/source")
    def media_source(pid: str):
        """界面怎么播放：direct 原视频 / mp4 旧版预览文件 / hls 边转边看的分段（没转过就开始转）。"""
        from ..sources import media

        p, proj, info = _media_info(pid)
        if media.browser_playable(p["video"], info):
            return {"kind": "direct"}
        if proj.media(media.PROXY_NAME).exists():
            return {"kind": "mp4"}
        if not info.get("video"):
            return {"kind": "none", "status": "failed", "error": "没有视频画面"}
        out = proj.media(media.HLS_DIR)
        total = float(info.get("duration") or 0)
        st = media.hls_state(out, total)
        if st["complete"]:
            return {"kind": "hls", "status": "ready", **st, "done": total, "total": total}
        job = proxy_jobs.get(pid)
        if job and job["status"] == "failed":
            proxy_jobs.pop(pid, None)  # 报一次错；下次打开再试
            return {"kind": "hls", "status": "failed", "error": job["error"], **st}
        if not job:  # 没在转（第一次打开，或者上次没转完程序就关了）：从头转
            job = proxy_jobs[pid] = {"status": "building", "done": 0.0, "total": total, "error": None}

            def build():
                for old in ("proxy.mp4", "proxy.tmp.mp4", "proxy2.tmp.mp4"):  # 旧版留下的
                    proj.media(old).unlink(missing_ok=True)
                try:
                    def prog(done, total):
                        job["done"] = round(done, 1)
                    how = media.make_hls(p["video"], out, info.get("video"), total, prog, log=env.log)
                    env.log(f"预览视频已生成（{how}）")
                    proxy_jobs.pop(pid, None)
                except Exception as e:
                    job.update(status="failed", error=str(e)[-400:])
                    env.log(f"生成预览视频失败：{e}")
            threading.Thread(target=build, daemon=True, name=f"nyasub-proxy-{pid}").start()
            st = {"segments": 0, "seconds": 0.0, "complete": False}
        return {"kind": "hls", "status": "building", **st, "done": job["done"], "total": job["total"]}

    @app.get("/api/projects/{pid}/media/hls/{name}")
    def media_hls(pid: str, name: str):
        import re

        from ..sources import media

        if not re.fullmatch(r"index\.m3u8|seg_\d{5}\.ts", name):
            raise HTTPException(404)
        f = project_paths(pid)[1].media(media.HLS_DIR) / name
        if not f.exists():
            raise HTTPException(404)
        if name.endswith(".m3u8"):  # 转换中会一直变：不缓存
            return FileResponse(f, media_type="application/vnd.apple.mpegurl", headers={"Cache-Control": "no-store"})
        return FileResponse(f, media_type="video/mp2t")

    @app.get("/api/projects/{pid}/media/frame")
    def frame(pid: str, t: float = 0.0, h: int = 360):
        """某一时刻的画面（JPEG），框选识别区域用。"""
        import subprocess

        from fastapi.responses import Response

        p, _ = project_paths(pid)
        from ..sources.media import seek_input

        cmd = ["ffmpeg", "-v", "error", *seek_input(p["video"], t), "-frames:v", "1",
               "-vf", f"scale=-2:{max(90, min(h, 1080))}", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-"]
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        if r.returncode != 0 or not r.stdout:
            raise HTTPException(500, f"取画面失败：{r.stderr.decode('utf-8', 'replace')[-200:]}")
        return Response(r.stdout, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/projects/{pid}/media/peaks")
    def peaks(pid: str):
        from ..sources import media

        _, proj = project_paths(pid)
        cache, wav, voc = proj.media("peaks.json"), proj.media("audio.wav"), proj.media("vocals.wav")
        if not wav.exists():
            return {"per_second": 50, "peaks": []}
        wav_sz = wav.stat().st_size
        voc_sz = voc.stat().st_size if voc.exists() else 0
        data = load_json(cache)
        if not data or data.get("size") != wav_sz or data.get("vocal_size", 0) != voc_sz:
            data = dict(media.waveform_peaks(wav), size=wav_sz, vocal_size=voc_sz)
            if voc_sz:
                data["vocal_peaks"] = media.waveform_peaks(voc, per_second=round(data["per_second"]))["peaks"]
            save_json(cache, data)
        return data

    @app.get("/api/projects/{pid}/media/spectrogram")
    def spectrogram(pid: str):
        from ..sources import media

        _, proj = project_paths(pid)
        voc, wav = proj.media("vocals.wav"), proj.media("audio.wav")
        src_path = voc if voc.exists() else wav
        if not src_path.exists():
            return {"per_second": 20, "bins": 36, "frames": 0, "source": "", "data": ""}
        src_kind = "vocals" if src_path == voc else "audio"
        src_sz = src_path.stat().st_size
        cache = proj.media("spec.json")
        data = load_json(cache)
        if not data or data.get("size") != src_sz or data.get("source") != src_kind:
            data = dict(media.mel_spectrogram(src_path), source=src_kind, size=src_sz)
            save_json(cache, data)
        return data

    @app.get("/api/projects/{pid}/media/arib-glyphs.ttf")
    def arib_glyphs_font(pid: str):
        """把 4K ARIB-TTML 字幕流里内嵌的 SVG 外字打包成 TrueType 字体，供前端 @font-face 原样渲染私有区外字。"""
        from ..sources import subtitle

        _, proj = project_paths(pid)
        bins = sorted(proj.root.glob("media/arib_ttml_*.bin"))
        if not bins:
            return Response(status_code=204)
        cache = proj.media("arib_glyphs.ttf")
        newest = max(b.stat().st_mtime for b in bins)
        if not cache.exists() or cache.stat().st_mtime < newest:
            glyphs = {}
            for b in bins:
                glyphs.update(subtitle.extract_arib_ttml_glyphs(b))
            ttf = subtitle.build_arib_gaiji_ttf(glyphs)
            if not ttf:
                return Response(status_code=204)
            cache.write_bytes(ttf)
        return Response(cache.read_bytes(), media_type="font/ttf", headers={"Cache-Control": "no-cache"})

    @app.get("/api/projects/{pid}/crops/{name}")
    def crop(pid: str, name: str):
        _, proj = project_paths(pid)
        path = (proj / "crops" / name).resolve()
        if path.parent != (proj / "crops").resolve() or not path.exists():
            raise HTTPException(404)
        return FileResponse(path)

    # ---------- 批量队列 ----------
    from .queue import Queue

    def _setup_from_options(pid, opts):
        from .. import presets

        cfg = presets.build(opts.get("preset") or "documentary", opts.get("source") or "auto", opts.get("targets"),
                            opts.get("series") or "", opts.get("context") or "", opts.get("synopsis") or "")
        put_config(pid, {"project": cfg})

    def _keep_last_run(pid):
        """留一份这次运行时的设置（“回到上次运行时的设置”用）。"""
        _, proj = project_paths(pid)
        pf = proj / "project.toml"
        if pf.exists():
            (proj / "backup").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pf, proj / "backup" / "last-run.toml")

    queue = Queue(hub, projects, make_run, _setup_from_options,
                  lambda pid: (project_paths(pid)[1] / "project.toml").exists(), before_run=_keep_last_run)
    app.state.queue = queue

    @app.get("/api/queue")
    def get_queue():
        return queue.state()

    @app.post("/api/queue")
    def add_to_queue(body: dict = Body(...)):
        """{"paths": [文件或文件夹], "options": {"preset", "source", "targets", "series", "until", "translate"}}"""
        videos = pipeline.collect_inputs(body.get("paths") or [])
        if not videos:
            raise HTTPException(400, "没有找到视频 / 音频文件")
        added = queue.add(videos, body.get("options") or {})
        return {"added": len(added), "skipped": len(videos) - len(added), **queue.state()}

    @app.post("/api/queue/pause")
    def pause_queue(body: dict = Body(...)):
        queue.set_paused(body.get("paused", True))
        return queue.state()

    @app.post("/api/queue/clear")
    def clear_queue():
        queue.clear_finished()
        return queue.state()

    @app.post("/api/queue/{item_id}/{action}")
    def queue_item(item_id: str, action: str):
        try:
            if action == "remove":
                queue.remove(item_id)
            elif action in ("up", "down"):
                queue.move(item_id, -1 if action == "up" else 1)
            elif action == "retry":
                queue.retry(item_id)
            elif action == "cancel":
                queue.cancel(item_id)
            else:
                raise HTTPException(404)
        except KeyError:
            raise HTTPException(404, "队列里没有这一项")
        except ValueError as e:
            raise HTTPException(400, str(e))
        return queue.state()

    # ---------- 界面 ----------
    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    app.state.hub = hub
    return app


def _clean(d):
    """tomli_w 不接受 None：去掉值为 None 的键。"""
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items() if v is not None}
    if isinstance(d, list):
        return [_clean(v) for v in d]
    return copy.deepcopy(d)
