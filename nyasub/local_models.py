"""本机非 Whisper AI 模型统一管理（纯 ONNX + Apple Silicon MLX，零 PyTorch）：
只读检查本地缓存状态与磁盘占用、按需预下载（推送实时进度）、以及清理大体积缓存。

涵盖模型：
- qwen3_align：Qwen3-ForcedAligner 0.6B（INT8 ONNX，~913 MB）
- mms_align：MMS-300M 1130 语种强制对齐（INT8 ONNX，~300 MB）
- mel_band_roformer：Mel-Band RoFormer 高精人声分离（macOS MLX ~456 MB / 其余融合注意力 FP16 ONNX ~472 MB）
- kim_vocal_2：Kim_Vocal_2 轻量人声分离（ONNX，~64 MB）
- sat_segment：SaT-3L-SM + XLM-R 神经断句（ONNX，~152 MB）
- campp_diarize：WeSpeaker CAM++ LM 声纹分离（ONNX，~29 MB）
- silero_vad：Silero VAD v6 空窗人声门控（ONNX，~1.2 MB，faster-whisper 已随包内置）
"""
from __future__ import annotations

import shutil
import time
import urllib.request
from pathlib import Path

from . import env
from .env import check_cancel, log

MIRROR_ENDPOINT = "https://hf-mirror.com"


def _use_roformer_mlx() -> bool:
    try:
        from .sources import roformer_mlx

        return roformer_mlx.available()
    except Exception:
        return False


def _hf_cache_file(repo: str, filename: str, download_root: str = "") -> Path | None:
    """只读检查 Hugging Face 本地缓存中是否已有指定文件（零网络请求）。"""
    try:
        from huggingface_hub import try_to_load_from_cache

        kw = {"cache_dir": download_root} if download_root else {}
        res = try_to_load_from_cache(repo, filename, **kw)
        if isinstance(res, str):
            p = Path(res)
            if p.is_file():
                return p
    except Exception:
        pass
    return None


def _hf_download_file(repo: str, filename: str, hf_endpoint: str = "", download_root: str = "") -> Path:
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
            return Path(hf_hub_download(repo, filename, **kw))
        except Exception as e:
            last_err = e
    raise RuntimeError(f"下载 {repo}/{filename} 失败：{last_err}") from last_err


def _hf_repo_cache_dir(repo: str, download_root: str = "") -> Path | None:
    """定位 Hugging Face cache 中某个 repo 对应的 models--org--name 目录（用于安全清理）。"""
    folder = "models--" + repo.replace("/", "--")
    if download_root:
        cand = Path(download_root) / folder
        return cand if cand.exists() else None
    try:
        from huggingface_hub import constants as hf_const

        cand = Path(hf_const.HF_HUB_CACHE) / folder
        return cand if cand.exists() else None
    except Exception:
        return None


def catalog() -> list[dict]:
    """返回当前平台对应的本地 AI 模型清单定义。"""
    from .sources import diarize, forced_align, qwen3_align, roformer_mlx, segment, vocals

    mlx_rf = _use_roformer_mlx()
    rf_entry = (
        {
            "id": "mel_band_roformer",
            "name": "Mel-Band RoFormer（高精人声分离）",
            "category": "人声分离",
            "desc": "重交响/摇滚/歌曲与激烈哭喊剥离极干净（Apple Silicon 原生 MLX Metal 加速）",
            "backend": "MLX Metal",
            "expected_mb": 456,
            "kind": "hf",
            "files": [
                (roformer_mlx.REPO, roformer_mlx.CONFIG_FILE),
                (roformer_mlx.REPO, roformer_mlx.WEIGHTS_FILE),
            ],
        }
        if mlx_rf
        else {
            "id": "mel_band_roformer",
            "name": "Mel-Band RoFormer（高精人声分离）",
            "category": "人声分离",
            "desc": "新一代高精人声分离（MIT），重背景音乐、OP/ED 歌曲与哭喊剥离极干净",
            "backend": "ONNX",
            "expected_mb": round(vocals.MODELS["mel_band_roformer"]["size"] / 2**20),
            "kind": "vocals",
            "vocals_id": "mel_band_roformer",
        }
    )

    return [
        {
            "id": "qwen3_align",
            "name": "Qwen3-ForcedAligner 0.6B（主力强制对齐）",
            "category": "强制对齐",
            "desc": "支持日/中/粤/英/韩/欧等 11 语种，直接吃原文精准卡拍并产出逐词时间",
            "backend": "ONNX INT8",
            "expected_mb": 913,
            "kind": "hf",
            "files": [
                (qwen3_align.REPO, qwen3_align.CONFIG_FILE),
                (qwen3_align.REPO, qwen3_align.VOCAB_FILE),
                (qwen3_align.REPO, qwen3_align.MERGES_FILE),
                (qwen3_align.REPO, qwen3_align.MODEL_FILE),
                (qwen3_align.REPO, qwen3_align.DATA_FILE),
            ],
        },
        {
            "id": "mms_align",
            "name": "MMS-300M Forced Aligner（1130 语种对齐）",
            "category": "强制对齐",
            "desc": "小语种强制对齐主力，以及 Qwen3 在极低置信歌曲/哭喊段时的自动回退兜底",
            "backend": "ONNX INT8",
            "expected_mb": 300,
            "kind": "hf",
            "files": [
                (forced_align.REPO, forced_align.VOCAB_FILE),
                (forced_align.REPO, forced_align.MODEL_FILE),
            ],
        },
        rf_entry,
        {
            "id": "kim_vocal_2",
            "name": "Kim_Vocal_2（轻量人声分离）",
            "category": "人声分离",
            "desc": "MDX-Net 轻量快速去伴奏，适合常规对话与高速转写预设",
            "backend": "ONNX",
            "expected_mb": round(vocals.MODELS["kim_vocal_2"]["size"] / 2**20),
            "kind": "vocals",
            "vocals_id": "kim_vocal_2",
        },
        {
            "id": "sat_segment",
            "name": "SaT-3L-SM（85+ 语种神经断句）",
            "category": "智能断句",
            "desc": "3 层 XLM-RoBERTa 句界概率 + 日/中文节保护全局 DP，切出自然影视字幕行",
            "backend": "ONNX INT4",
            "expected_mb": 152,
            "kind": "hf",
            "files": [
                (segment.SBD_TOK_REPO, segment.SBD_TOK_FILE),
                (segment.SBD_REPO, segment.SBD_MODEL_FILE),
            ],
        },
        {
            "id": "campp_diarize",
            "name": "WeSpeaker CAM++ LM（声纹说话人分离）",
            "category": "说话人分离",
            "desc": "提取 512 维声纹用于全集离线分离、云端切片跨块统一与作品跨集自动认人",
            "backend": "ONNX",
            "expected_mb": 29,
            "kind": "hf",
            "files": [
                (diarize.CAMPP_REPO, diarize.CAMPP_FILE),
            ],
        },
        {
            "id": "silero_vad",
            "name": "Silero VAD v6（空窗召回人声门控）",
            "category": "漏句召回",
            "desc": "叠加在频谱扫描上的 32ms 人声概率门控，过滤纯小提琴/吉他等器乐独奏误报",
            "backend": "ONNX",
            "expected_mb": 1,
            "kind": "vad",
        },
    ]


def _find_spec(model_id: str) -> dict:
    for item in catalog():
        if item["id"] == model_id:
            return item
    raise ValueError(f"未知的本地模型：{model_id}")


def status(download_root: str = "") -> list[dict]:
    """无网络只读扫描全部本地 AI 模型状态。"""
    from .sources import vad as vad_mod
    from .sources import vocals

    out: list[dict] = []
    for item in catalog():
        kind = item["kind"]
        installed = False
        bundled = False
        size_bytes = 0
        path_str = ""
        removable = True

        if kind == "vad":
            info = vad_mod.model_info(download_root=download_root)
            installed = bool(info["installed"])
            bundled = bool(info["bundled"])
            size_bytes = int(info["size_bytes"])
            path_str = str(info["path"])
            removable = installed and not bundled
        elif kind == "vocals":
            spec = vocals.model_spec(item["vocals_id"])
            p = vocals.model_path(spec["id"])
            if p.is_file() and p.stat().st_size == spec["size"]:
                installed = True
                size_bytes = p.stat().st_size
                path_str = str(p)
            removable = installed
        elif kind == "hf":
            paths: list[Path] = []
            all_ok = True
            for repo, fname in item["files"]:
                p = _hf_cache_file(repo, fname, download_root=download_root)
                if p is None:
                    all_ok = False
                else:
                    paths.append(p)
                    size_bytes += p.stat().st_size
            installed = all_ok and len(paths) == len(item["files"])
            if paths:
                path_str = str(paths[-1].parent)
            removable = installed

        size_mb = round(size_bytes / 2**20, 1) if size_bytes > 0 else None
        out.append({
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "desc": item["desc"],
            "backend": item["backend"],
            "expected_mb": item["expected_mb"],
            "installed": installed,
            "bundled": bundled,
            "size_mb": size_mb,
            "path": path_str,
            "removable": removable,
        })
    return out


def _download_vocals_with_events(model_id: str, vocals_id: str, hf_endpoint: str = "") -> Path:
    """下载人声分离直链 ONNX 模型并实时推送进度事件。"""
    from .sources import vocals

    spec = vocals.model_spec(vocals_id)
    path = vocals.model_path(spec["id"])
    expected_size = spec["size"]
    if path.is_file() and path.stat().st_size == expected_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    err = None
    for url in vocals._candidate_urls(spec, hf_endpoint):
        try:
            log(f"预下载模型「{spec['name']}」：{url.split('/')[2]}")
            req = urllib.request.Request(url, headers={"User-Agent": "nyasub"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or expected_size)
                done, last = 0, 0.0
                while True:
                    check_cancel()
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
                    done += len(buf)
                    now = time.time()
                    if now - last > 0.4:
                        last = now
                        env.emit({
                            "type": "local_model", "id": model_id, "phase": "downloading",
                            "file": f"{spec['name']}.onnx", "done": done, "total": total,
                        })
            if tmp.stat().st_size != expected_size:
                raise RuntimeError(f"文件大小不对（{tmp.stat().st_size} != {expected_size}）")
            tmp.replace(path)
            env.emit({
                "type": "local_model", "id": model_id, "phase": "done",
                "file": f"{spec['name']}.onnx", "done": expected_size, "total": expected_size,
            })
            return path
        except Exception as e:
            err = e
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"下载 {spec['name']} 失败：{err}")


def download_model(model_id: str, *, hf_endpoint: str = "", download_root: str = "") -> list[dict]:
    """预下载指定本地模型（可运行在后台线程，向 _models 频道推送进度）。"""
    item = _find_spec(model_id)
    kind = item["kind"]
    env.emit({"type": "local_model", "id": model_id, "phase": "start", "name": item["name"]})

    if kind == "vad":
        from .sources import vad as vad_mod

        vad_mod.ensure_model(hf_endpoint=hf_endpoint, download_root=download_root)
    elif kind == "vocals":
        _download_vocals_with_events(model_id, item["vocals_id"], hf_endpoint=hf_endpoint)
    elif kind == "hf":
        files = item["files"]
        total_n = len(files)
        for idx, (repo, fname) in enumerate(files, 1):
            check_cancel()
            env.emit({
                "type": "local_model", "id": model_id, "phase": "downloading",
                "file": fname, "index": idx, "total_files": total_n,
            })
            log(f"预下载模型「{item['name']}」({idx}/{total_n})：{repo}/{fname}")
            _hf_download_file(repo, fname, hf_endpoint=hf_endpoint, download_root=download_root)

    env.emit({"type": "local_model", "id": model_id, "phase": "done", "name": item["name"]})
    log(f"本地模型「{item['name']}」已就绪")
    return status(download_root=download_root)


def _clear_runtime_cache(model_id: str) -> None:
    try:
        if model_id == "qwen3_align":
            from .sources import qwen3_align
            qwen3_align._SESSION_CACHE.clear()
        elif model_id == "mms_align":
            from .sources import forced_align
            forced_align._SESSION_CACHE.clear()
        elif model_id == "sat_segment":
            from .sources import segment
            segment._SBD_CACHE.clear()
        elif model_id == "campp_diarize":
            from .sources import diarize
            diarize._CACHED_SESS = None
        elif model_id == "silero_vad":
            from .sources import vad
            vad._SESSION_CACHE.clear()
    except Exception:
        pass


def remove_model(model_id: str, *, download_root: str = "") -> list[dict]:
    """清理指定本地模型的磁盘缓存（随包内置的模型不删）。"""
    item = _find_spec(model_id)
    kind = item["kind"]
    _clear_runtime_cache(model_id)

    if kind == "vad":
        from .sources import vad as vad_mod

        info = vad_mod.model_info(download_root=download_root)
        if info["bundled"]:
            raise ValueError("Silero VAD 已随程序内置，无需也不可移除")
        d = _hf_repo_cache_dir(vad_mod.HF_REPO, download_root=download_root)
        if d:
            shutil.rmtree(d, ignore_errors=True)
    elif kind == "vocals":
        from .sources import vocals

        p = vocals.model_path(item["vocals_id"])
        p.unlink(missing_ok=True)
        p.with_suffix(".part").unlink(missing_ok=True)
    elif kind == "hf":
        seen_repos: set[str] = set()
        for repo, _ in item["files"]:
            if repo in seen_repos:
                continue
            seen_repos.add(repo)
            d = _hf_repo_cache_dir(repo, download_root=download_root)
            if d:
                shutil.rmtree(d, ignore_errors=True)

    return status(download_root=download_root)
