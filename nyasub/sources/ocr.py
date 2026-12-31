"""画面字识别：全片按帧率扫描 → 逐帧 OCR → 跨帧跟踪 → 合并成多行字幕事件。

整片都扫，不只扫字幕的空档：一句话可能半句在字幕、半句在画面字上。
识别区域可以有多个识别区和排除区（台标、固定角标）。
"""
import gc
import math
import os
import queue
import shutil
import statistics
import threading
import time
import weakref
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

import cv2
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from ..env import Cancelled, cancel_event, check_cancel, log, progress
from ..textutil import norm
from . import media


def _imwrite(path, img):
    """cv2.imwrite 在 Windows 上写不了含中日文的路径（而且不报错），先编码再自己写文件。"""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(path)
    return ok


def _imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def resolve(c):
    """确定实际用 GPU 还是 CPU、用哪种模型（det_model / rec_model 为 auto 时按有没有 GPU 选）。"""
    from .. import gpu

    cuda = bool(c.get("use_cuda")) and gpu.ocr_ready()
    size = "medium" if cuda else "small"
    return dict(c, use_cuda=cuda, det_model=size if c["det_model"] == "auto" else c["det_model"],
                rec_model=size if c["rec_model"] == "auto" else c["rec_model"])


def resolve_workers(c):
    """确定并行线程数与每个 ONNX Runtime 实例的算子内线程数（intra_op_num_threads）。
    返回 (workers, intra_threads)；intra_threads = -1 表示沿用 ONNX Runtime 默认值。"""
    use_cuda = resolve(c)["use_cuda"]
    req = int(c.get("workers", 0) or 0)
    req_intra = int(c.get("intra_threads", 0) or 0)
    ncpu = os.cpu_count() or 4
    if use_cuda:
        # 单卡 CUDA 默认 1 路串行：避免多路并发创建/执行 CUDA 会话争抢 cuDNN Frontend 与显存，
        # 触发 CUDNN_FE failure 11 或首帧死锁卡死（单路已能充分吃满显卡；用户仍可在设置里手动调高）
        w = 1 if req <= 0 else max(1, req)
        return w, -1
    w = min(4, max(1, ncpu // 2)) if req <= 0 else max(1, req)
    if req_intra > 0:
        intra = min(req_intra, ncpu)
    else:
        intra = max(1, min(2, ncpu // w)) if w > 1 else -1
    return w, intra


def make_engine(c, ocr_lang="japan", threads=-1, quiet=False, cuda_algo="HEURISTIC"):
    from rapidocr import LangRec, ModelType, RapidOCR

    if not quiet and c.get("use_cuda") and not resolve(c)["use_cuda"]:
        from .. import gpu

        if not gpu.is_macos():
            log("没有可用的 CUDA（缺显卡或“画面字识别 GPU 加速”组件），画面字识别用 CPU（会慢很多，建议安装 GPU 加速组件）")
    c = resolve(c)
    params = {
        "Global.log_level": "error",
        "Global.text_score": float(c["min_score"]),
        "Det.model_type": ModelType(c["det_model"]),
        "Rec.model_type": ModelType(c["rec_model"]),
        "Rec.lang_type": LangRec(ocr_lang),
    }
    if c.get("use_cuda"):
        params["EngineConfig.onnxruntime.use_cuda"] = True
        # RapidOCR 默认 cudnn_conv_algo_search="EXHAUSTIVE" + arena_extend_strategy="kNextPowerOfTwo"，
        # 在 cuDNN 9 / ORT 1.24+ 上容易触发 CUDNN_FE failure 11，且动态宽度识别或重试时易首帧卡死
        params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = cuda_algo
        params["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] = "kSameAsRequested"
    elif threads and threads > 0:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = int(threads)
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
    eng = RapidOCR(params=params)
    _keep_raw(eng)
    return eng


def _keep_raw(eng):
    """rapidocr 把认不出字的检测框直接丢掉（书法片名常常只认出一个字，其余整块没了）。
    在它整理结果之前把检测框和识别结果留一份（eng.raw），用来找“找到位置但认不出字”的地方。
    使用 weakref 避免闭包形成 eng -> build -> eng 引用环，确保失败/结束时立即释放 CUDA 会话与显存。"""
    try:
        from rapidocr.utils.process_img import map_boxes_to_original
    except ImportError:
        return
    cls_build = getattr(type(eng), "build_final_output", None)
    if callable(cls_build):
        ref = weakref.ref(eng)

        def build(ori_img, det_res, cls_res, rec_res, cropped, op_record):
            e = ref()
            if e is None:
                return None
            e.raw = []
            raw = None
            if det_res.boxes is not None and rec_res.txts is not None and len(det_res.boxes) == len(rec_res.txts):
                raw = (np.array(det_res.boxes, dtype=np.float32), list(rec_res.txts), list(rec_res.scores))
            out = cls_build(e, ori_img, det_res, cls_res, rec_res, cropped, op_record)
            if raw is not None:
                h, w = ori_img.shape[:2]
                e.raw = list(zip(map_boxes_to_original(raw[0], op_record, h, w), raw[1], raw[2]))
            return out
    else:
        orig = eng.build_final_output

        def build(ori_img, det_res, cls_res, rec_res, cropped, op_record):
            eng.raw = []
            raw = None
            if det_res.boxes is not None and rec_res.txts is not None and len(det_res.boxes) == len(rec_res.txts):
                raw = (np.array(det_res.boxes, dtype=np.float32), list(rec_res.txts), list(rec_res.scores))
            out = orig(ori_img, det_res, cls_res, rec_res, cropped, op_record)
            if raw is not None:
                h, w = ori_img.shape[:2]
                eng.raw = list(zip(map_boxes_to_original(raw[0], op_record, h, w), raw[1], raw[2]))
            return out

    eng.raw = []
    eng.build_final_output = build


def _is_cuda_runtime_error(exc: BaseException) -> bool:
    """判断异常是否来自 ONNX Runtime CUDA / cuDNN 运行期故障（如 CUDNN_FE failure 11）。"""
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(k in msg for k in (
        "cudnn_fe", "cudnn_", "cuda_error", "cudaexecutionprovider",
        "providers\\cuda", "providers/cuda", "onnxruntimeerror", "onnxruntime_pybind11_state",
    ))


def _brief_err(exc: BaseException) -> str:
    lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
    return (lines[-1] if lines else str(exc))[:180]


def _probe_image(w: int, h: int) -> np.ndarray:
    """构造与实际扫描 ROI 同尺寸（上限 1280x720）的测试图，用于顺序预热 det/cls/rec 并验证 CUDA 推理。"""
    pw = max(64, min(int(w) or 320, 1280))
    ph = max(64, min(int(h) or 180, 720))
    img = np.full((ph, pw, 3), 255, dtype=np.uint8)
    cv2.putText(img, "TEST 123", (16, min(ph - 12, max(40, ph // 2))), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    return img


def _preload_engine_models(eng):
    """顺序触发 RapidOCR 懒加载的 det / cls / rec 会话，避免多线程首帧竞态下载或并发初始化 CUDA/cuDNN。"""
    for name in ("_load_det_model", "_load_cls_model", "_load_rec_model"):
        fn = getattr(eng, name, None)
        if callable(fn):
            fn()


def _active_providers(eng) -> list[str]:
    """读取 RapidOCR 底层 ONNX Runtime 实际激活的 ExecutionProvider 列表（用于识别静默退回 CPU）。"""
    for attr in ("text_det", "text_rec"):
        sub = getattr(eng, attr, None)
        wrapper = getattr(sub, "session", None)
        sess = getattr(wrapper, "session", None)
        fn = getattr(sess, "get_providers", None)
        if callable(fn):
            try:
                provs = list(fn())
                if provs:
                    return provs
            except Exception:
                pass
    return []


def _warmup_cuda_engine(eng, roi_w: int, roi_h: int):
    """仅对真实可调用 RapidOCR 引擎执行一次首帧推理验证（同时完成 det/cls/rec 顺序初始化）。"""
    if not (callable(eng) and hasattr(eng, "cfg")):
        return
    _detect(eng, _probe_image(roi_w, roi_h), 0.5)
    _preload_engine_models(eng)


def _init_scan_engines(c, ocr_lang, roi_w, roi_h):
    """初始化扫描用 OCR 引擎：CUDA 模式按 HEURISTIC → DEFAULT → CPU 顺序自检回退，多路时顺序预热避免并发初始化死锁。
    返回 (c_eff, r, workers, intra, cuda_algo, engines)。"""
    c_eff = dict(c)
    r = resolve(c_eff)
    workers, intra = resolve_workers(c_eff)
    if r["use_cuda"]:
        for algo in ("HEURISTIC", "DEFAULT"):
            eng0 = None
            engines = []
            try:
                eng0 = make_engine(c_eff, ocr_lang, threads=intra, quiet=(algo != "HEURISTIC"), cuda_algo=algo)
                _warmup_cuda_engine(eng0, roi_w, roi_h)
                provs = _active_providers(eng0)
                if provs and "CUDAExecutionProvider" not in provs:
                    log(f"CUDA 会话未能启用（当前后端：{', '.join(provs)}），自动改用 CPU 轻量模型与多线程继续")
                    eng0 = None
                    gc.collect()
                    break
                engines = [eng0]
                for _ in range(1, workers):
                    e = make_engine(c_eff, ocr_lang, threads=intra, quiet=True, cuda_algo=algo)
                    _warmup_cuda_engine(e, roi_w, roi_h)
                    engines.append(e)
                return c_eff, r, workers, intra, algo, engines
            except Exception as e:
                if not _is_cuda_runtime_error(e):
                    raise
                eng0 = None
                engines.clear()
                gc.collect()
                if algo == "HEURISTIC":
                    log(f"CUDA 画面字初始化推理失败（{_brief_err(e)}），改用 cuDNN DEFAULT 算法重试")
                else:
                    log(f"CUDA 画面字推理不可用（{_brief_err(e)}），自动改用 CPU 模式继续（如显卡驱动较旧建议更新 NVIDIA 驱动）")
        c_eff = dict(c, use_cuda=False)
        r = resolve(c_eff)
        workers, intra = resolve_workers(c_eff)
    engines = [make_engine(c_eff, ocr_lang, threads=intra, quiet=(i > 0)) for i in range(workers)]
    if workers > 1:
        for e in engines:
            _preload_engine_models(e)
    return c_eff, r, workers, intra, "CPU", engines


LOW_TEXT_SCORE = 0.45  # 本地已认出字迹但分数未达直出线（单字 0.45~0.90、多字 0.45~min_score）的下限


def _detect(eng, img, min_score):
    eng.raw = []
    eng.unread = []
    eng.unread_low = []
    eng.raw_rects = []
    r = eng(img)
    if r is None or r.boxes is None or r.txts is None:
        return []
    out = []
    for box, txt, score in zip(r.boxes, r.txts, r.scores):
        txt = (txt or "").strip()
        score = float(score)
        n = norm(txt)
        if score < min_score or not n:
            continue
        xs, ys = box[:, 0], box[:, 1]
        rect = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        if w < 4 or h < 4:
            continue
        # 单个字符太容易是噪点，要求高置信度
        if len(n) == 1 and score < 0.9:
            continue
        out.append({"rect": rect, "text": txt, "score": score, "vertical": h > w * 1.5 and len(txt) > 1})
    raw = getattr(eng, "raw", [])
    W, H = img.shape[1], img.shape[0]
    eng.unread = _unread(raw, out, W, H)
    eng.unread_low = _unread_low_text(raw, out, W, H)
    eng.raw_rects = _all_raw_rects(raw, out)
    return out


UNREAD_MIN = 0.04  # 认不出字的框，长边不到画面的这么多不算（小块的多半是树叶、纹理）


def _all_raw_rects(raw, dets):
    """当前帧底层检测器看到的全部文字轮廓框（含低分或小尺寸单字），用于判断转场后原位置是否已彻底无字。"""
    out = [d["rect"] for d in dets]
    for box, _, _ in raw:
        xs, ys = box[:, 0], box[:, 1]
        rect = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        if rect[2] - rect[0] >= 4 and rect[3] - rect[1] >= 4:
            out.append(rect)
    return out


def _unread(raw, dets, W, H):
    """找到位置、但没认出字（或认出的分数太低）的检测框。"""
    out = []
    for box, txt, score in raw:
        xs, ys = box[:, 0], box[:, 1]
        rect = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        if any(max(abs(a - b) for a, b in zip(rect, d["rect"])) < 1.5 for d in dets):
            continue
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        if w < 8 or h < 8 or max(w / W, h / H) < UNREAD_MIN:
            continue
        out.append(rect)
    return out


def _unread_low_text(raw, dets, W, H, min_low=LOW_TEXT_SCORE):
    """_unread 中本地已实际认出字迹、只是置信度未过直出门槛（单字 0.45~0.90、多字 0.45~min_score）的候选框。"""
    out = []
    for box, txt, score in raw:
        if not norm((txt or "").strip()) or float(score) < min_low:
            continue
        xs, ys = box[:, 0], box[:, 1]
        rect = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        if any(max(abs(a - b) for a, b in zip(rect, d["rect"])) < 1.5 for d in dets):
            continue
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        if w < 8 or h < 8 or max(w / W, h / H) < UNREAD_MIN:
            continue
        out.append(rect)
    return out


def _track_unread(regions, rects, t, max_gap, low_rects=()):
    """把每帧认不出字（或低分未直出）的框按位置连起来（同一处、中间断开不超过 max_gap 秒算一处）。"""
    low_set = set(low_rects) if low_rects else ()
    for r in rects:
        is_low = 1 if (low_set and r in low_set) else 0
        hit = next((g for g in regions if t - g["last"] <= max_gap and _overlap(g["rect"], r) >= 0.5), None)
        if hit is None:
            regions.append({"rect": r, "start": t, "last": t, "best_t": t, "low_n": is_low})
            continue
        hit["last"] = t
        hit["low_n"] = hit.get("low_n", 0) + is_low
        if _area(r) > _area(hit["rect"]):  # 用框得最全的一帧（字逐渐浮现的标题，后面的帧框得大）
            hit["rect"], hit["best_t"] = r, t


def _fold_dropped_tracks_into_unread(regions, tracks, c, fps, W, H, max_gap):
    """把因单帧孤立（len<2）或不足最短时长被 _build_events 丢弃的 dets 轨迹帧并回 unread_regions 并桥接相邻段，
    防止像片头『愛』那样偶尔 1 帧冲过 0.9 进入 dets 后又因单帧被删，把同一块字的连续时长从中间或首尾掐断。"""
    half = 0.5 / fps if fps > 0 else 0.0
    min_dur = float(c["min_duration"])
    added = False
    for tr in tracks:
        start, end = tr.first - half, tr.last + half
        if len(tr.obs) >= 2 and (end - start >= min_dur - 1e-6 or _clean_short(tr, fps)):
            continue
        for t, r, (txt, sc) in zip(tr.times, tr.rects, tr.obs):
            w, h = r[2] - r[0], r[3] - r[1]
            if w < 8 or h < 8 or max(w / W, h / H) < UNREAD_MIN:
                continue
            is_low = 1 if (norm(txt or "") and float(sc) >= LOW_TEXT_SCORE) else 0
            regions.append({"rect": r, "start": t, "last": t, "best_t": t, "low_n": is_low})
            added = True
    if not added or len(regions) < 2:
        return
    regions.sort(key=lambda g: g["start"])
    merged = []
    for g in regions:
        hit = next(
            (m for m in reversed(merged)
             if g["start"] <= m["last"] + max_gap and m["start"] <= g["last"] + max_gap
             and _overlap(m["rect"], g["rect"]) >= 0.5),
            None,
        )
        if hit is None:
            merged.append(g)
            continue
        if _area(g["rect"]) > _area(hit["rect"]):
            hit["rect"], hit["best_t"] = g["rect"], g["best_t"]
        hit["start"] = min(hit["start"], g["start"])
        hit["last"] = max(hit["last"], g["last"])
        hit["low_n"] = hit.get("low_n", 0) + g.get("low_n", 0)
    regions[:] = merged


def _area(r):
    return max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))


def _overlap(a, b):
    """两个框重叠部分占小的那个的比例。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / min(_area(a), _area(b))


def _unread_hints(regions, events, W, H, min_dur, low_min_dur=None, fps=0.0):
    """停留够久、本地也没有别的字盖住的“认不出字 / 低分未直出”的地方，交给视觉复核看那一帧。
    方案 1：本地已认出低分字迹（>=2 帧 score>=0.45）的稳定区域满 low_min_dur（默认 1.0s）即交模型；
    纯 0 分无字框维持 min_dur（1.5s）过滤树叶、衣服褶子与纹理。"""
    half = (0.5 / fps) if fps > 0 else 0.0
    out = []
    for g in regions:
        has_low_text = low_min_dur is not None and g.get("low_n", 0) >= 2
        span = (g["last"] - g["start"]) + (2 * half if has_low_text else 0.0)
        need = low_min_dur if has_low_text else min_dur
        if span < need - 1e-6:
            continue
        r = g["rect"]
        rect = [round(r[0] / W, 4), round(r[1] / H, 4), round(r[2] / W, 4), round(r[3] / H, 4)]
        s0 = round(max(0.0, g["start"] - half), 3) if half else round(g["start"], 3)
        e0 = round(g["last"] + half, 3) if half else round(g["last"], 3)
        covered = False
        for e in events:
            if e["start"] > e0 or e["end"] < s0:
                continue
            b = e.get("crop_rect") or e["rect"]
            ix = max(0.0, min(b[2], rect[2]) - max(b[0], rect[0]))
            iy = max(0.0, min(b[3], rect[3]) - max(b[1], rect[1]))
            if ix * iy >= 0.6 * _area(rect):
                covered = True
                break
        if not covered:
            out.append({"start": s0, "end": e0, "t": round(g["best_t"], 3), "rect": rect})
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua


def _shift(a, b):
    """文字从框 a 到框 b 移了多少像素。进出画面时贴着边的那一侧被截掉、不动，取动得多的那一侧边沿。"""
    dx0, dx1, dy0, dy1 = b[0] - a[0], b[2] - a[2], b[1] - a[1], b[3] - a[3]
    return (dx0 if abs(dx0) >= abs(dx1) else dx1), (dy0 if abs(dy0) >= abs(dy1) else dy1)


class Track:
    __slots__ = ("id", "first", "last", "rects", "times", "obs", "vertical", "snapshot", "rect", "snap_len",
                 "snap_rect", "snap_t", "snaps", "v", "chg", "p_snap", "p_snaps", "parent", "chg_exact", "exact_split",
                 "last_thumb")

    def __init__(self, tid, t, d):
        self.id = tid
        self.first = self.last = t
        self.rects = [d["rect"]]
        self.times = [t]
        self.rect = d["rect"]
        self.obs = [(d["text"], d["score"])]
        self.vertical = d["vertical"]
        self.snapshot = None
        self.snap_len = 0
        self.snap_rect = None  # 截图那一帧里文字的框（滚动字幕 / 渐显字幕使用）
        self.snap_t = None
        self.snaps = []        # [(path, n, rect, t, text, score)] 候选截图，轨迹收敛后按最终文本择优
        self.v = (0.0, 0.0)    # 移动速度（像素/秒），滚动字幕用来预测下一帧的位置
        # 同一处的字换成了另一句（见 _other_line）：从第几次识别起换的；还说不准是换了一句还是认错了几帧时
        # 先记着，这期间截图记在 p_snap（(路径, 字数, 框, 时间)），换成另一句、稳定下来了再拆成两条（split）
        self.chg = None
        self.p_snap = None
        self.p_snaps = []
        self.parent = None  # 从哪条轨迹拆出来的（拆完两条最后认定的字一样，说明是认错了一阵，再并回去）
        self.chg_exact = False
        self.exact_split = False
        self.last_thumb = None

    def add(self, t, d):
        prev_v = self.v
        dt = t - self.last
        if dt > 0:
            dx, dy = _shift(self.rect, d["rect"])
            v = (dx / dt, dy / dt)
            self.v = v if len(self.rects) == 1 else ((self.v[0] + v[0]) / 2, (self.v[1] + v[1]) / 2)
        self.last = t
        self.rects.append(d["rect"])
        self.times.append(t)
        self.rect = d["rect"]
        self.obs.append((d["text"], d["score"]))
        self._watch_change(prev_v)

    def _is_static_step(self, pr, cr, prev_v):
        """切换前为静止轨迹且字高未缩放（排除滚动字幕与缩放动画标题）。"""
        ph = (pr[2] - pr[0]) if self.vertical else (pr[3] - pr[1])
        ch = (cr[2] - cr[0]) if self.vertical else (cr[3] - cr[1])
        if ph <= 0 or abs(ch - ph) > 0.25 * ph:
            return False
        return math.hypot(prev_v[0], prev_v[1]) < 0.8 * ph

    def _watch_change(self, prev_v=(0.0, 0.0)):
        cur_raw = self.obs[-1][0]
        txt = norm(cur_raw)
        if self.chg is None:
            if len(self.obs) >= 2:
                prev_raw = self.obs[-2][0]
                prev = norm(prev_raw)
                pr, cr = self.rects[-2], self.rects[-1]
                # 前面多出了字（「寒いです」→「めちゃめちゃ寒いです」）：原来那句已经稳定显示了一阵才算换了一句，
                # 只认了一两帧的多半是开头几个字没认出来
                if _other_line(prev, txt) or (_grew_in_front(prev, txt) and self._held(len(self.obs) - 2) >= CHANGE_SECONDS):
                    self.chg, self.p_snap, self.p_snaps, self.chg_exact = len(self.obs) - 1, None, [], False
                else:
                    # 静态轨道上原句已稳定显示 ≥ CHANGE_SECONDS 后出现高置信的文字或句末标点变化（如「大丈夫か？」→「大丈夫」、
                    # 「本当？」→「本当」、「7月15日」→「7月16日」）：忠实按换句观察；仅豁免左边缘锚定的正向逐字渐显
                    # （新句以原句为前缀变长、起始边沿未逆向回退且句末标点未变，如「追憶の」→「追憶のアジサイ」）。
                    punct_chg = _end_punct(prev_raw) != _end_punct(cur_raw)
                    if (prev and txt and (prev != txt or punct_chg)
                            and self.obs[-1][1] >= SHORT_SCORE
                            and self._held_exact(len(self.obs) - 2) >= CHANGE_SECONDS
                            and self._is_static_step(pr, cr, prev_v)):
                        ph = (pr[2] - pr[0]) if self.vertical else (pr[3] - pr[1])
                        back_shift = (cr[1] < pr[1] - 0.4 * ph) if self.vertical else (cr[0] < pr[0] - 0.4 * ph)
                        is_typewriter_growth = (
                            len(txt) > len(prev) and txt.startswith(prev) and not back_shift and not punct_chg
                        )
                        if not is_typewriter_growth:
                            self.chg, self.p_snap, self.p_snaps, self.chg_exact = len(self.obs) - 1, None, [], True
            return
        if self.chg_exact:
            chg_raw = self.obs[self.chg][0]
            pre_raw = self.obs[self.chg - 1][0]
            if (txt == norm(chg_raw) and _end_punct(cur_raw) == _end_punct(chg_raw)
                    and self.obs[-1][1] >= SHORT_SCORE):
                return
            if txt == norm(pre_raw) and _end_punct(cur_raw) == _end_punct(pre_raw):
                if self.p_snap and self.p_snap[1] > self.snap_len:
                    self.snapshot, self.snap_len, self.snap_rect, self.snap_t = self.p_snap
                self.snaps.extend(self.p_snaps)
            self.chg, self.p_snap, self.p_snaps, self.chg_exact = None, None, [], False
            return
        if not _changed(norm(self.obs[self.chg][0]), txt):
            return  # 还是换上来的那一句
        if not _changed(norm(self.obs[self.chg - 1][0]), txt):
            # 又回到原来那句：刚才是认错 / 闪了一下，不拆；那几帧里更完整的截图照样能用
            if self.p_snap and self.p_snap[1] > self.snap_len:
                self.snapshot, self.snap_len, self.snap_rect, self.snap_t = self.p_snap
            self.snaps.extend(self.p_snaps)
            self.chg, self.p_snap, self.p_snaps, self.chg_exact = None, None, [], False
        else:  # 又换成了第三句：从这里重新算
            self.chg, self.p_snap, self.p_snaps, self.chg_exact = len(self.obs) - 1, None, [], False

    def _held(self, i):
        """第 i 次认出的那句（认错一个字的也算）已经连着显示了多久。"""
        a, j = norm(self.obs[i][0]), i
        while j > 0 and Levenshtein.distance(norm(self.obs[j - 1][0]), a) <= 1:
            j -= 1
        return self.times[i] - self.times[j]

    def _held_exact(self, i):
        """第 i 次认出的那句（规范化文字与句末语气标点均一致才算）已经连着显示了多久。"""
        a, ap, j = norm(self.obs[i][0]), _end_punct(self.obs[i][0]), i
        while j > 0 and norm(self.obs[j - 1][0]) == a and _end_punct(self.obs[j - 1][0]) == ap:
            j -= 1
        return self.times[i] - self.times[j]

    def wants_snapshot(self, n, score):
        """这一帧要不要截图：用文字最完整的一帧（字幕常有逐字出现的渐入动画，最早的几帧只有半截）。
        字可能换成了另一句时，截图先给换上来的那一句记着，不动原来那句的截图。"""
        if self.chg is not None:
            cur = self.p_snap[1] if self.p_snap else None
        else:
            cur = self.snap_len if self.snapshot else None
        return cur is None or (n > cur and score >= 0.8)

    def set_snapshot(self, path, n, rect, t, txt=None, score=None):
        obs_txt = self.obs[-1][0] if txt is None else txt
        obs_sc = self.obs[-1][1] if score is None else score
        rec = (path, n, rect, t, obs_txt, obs_sc)
        if self.chg is not None:
            self.p_snap = (path, n, rect, t)
            self.p_snaps.append(rec)
        else:
            self.snapshot, self.snap_len, self.snap_rect, self.snap_t = path, n, rect, t
            self.snaps.append(rec)

    def split(self, need, tid):
        """换上来的另一句已经稳定出现了 need 次：从换的地方拆成两条，返回新的那条（后一句）；还不到时返回 None。"""
        if self.chg is None or len(self.obs) - self.chg < need:
            return None
        k = self.chg
        new = Track(tid, self.times[k], {"rect": self.rects[k], "text": self.obs[k][0], "score": self.obs[k][1],
                                          "vertical": self.vertical})
        new.times, new.rects, new.obs = self.times[k:], self.rects[k:], self.obs[k:]
        new.last, new.rect, new.v = new.times[-1], new.rects[-1], self.v
        if self.p_snap:
            new.snapshot, new.snap_len, new.snap_rect, new.snap_t = self.p_snap
        new.snaps = list(self.p_snaps)
        new.parent = self
        new.exact_split = self.chg_exact
        self.times, self.rects, self.obs = self.times[:k], self.rects[:k], self.obs[:k]
        self.last, self.rect = self.times[-1], self.rects[-1]
        self.chg, self.p_snap, self.p_snaps, self.chg_exact = None, None, [], False
        return new

    def predict(self, t):
        dt = t - self.last
        r = self.rect
        return (r[0] + self.v[0] * dt, r[1] + self.v[1] * dt, r[2] + self.v[0] * dt, r[3] + self.v[1] * dt)

    def rect_at(self, t):
        if t > self.last:
            return self.predict(t)
        return self.rects[min(range(len(self.times)), key=lambda i: abs(self.times[i] - t))]

    def absorb(self, o):
        """把同一段文字断开的另一条轨迹并进来（滚动字幕识别框时整时断，会断成几条）。"""
        seq = sorted(zip(self.times + o.times, self.rects + o.rects, self.obs + o.obs), key=lambda x: x[0])
        self.times, self.rects, self.obs = [x[0] for x in seq], [x[1] for x in seq], [x[2] for x in seq]
        self.first, self.last = self.times[0], self.times[-1]
        self.rect = self.rects[-1]
        if o.v != (0.0, 0.0) and (self.v == (0.0, 0.0) or o.last > self.last):
            self.v = o.v
        if o.snapshot and (self.snapshot is None or o.snap_len > self.snap_len):
            self.snapshot, self.snap_len, self.snap_rect, self.snap_t = o.snapshot, o.snap_len, o.snap_rect, o.snap_t
        self.snaps.extend(o.snaps)

    def best_text(self):
        # 同一文字出现越多、越长、置信度越高越优先；若存在持续稳定的更长超串（同行渐显完整句），优先采用完整句，
        # 但淘汰仅闪现 1~2 帧的单帧背景噪点拼接
        weight = defaultdict(float)
        stats = {}  # norm_txt -> [count, sum_score, first_t, last_t, best_raw_weight, best_raw]
        for (txt, s), t in zip(self.obs, self.times):
            nt = norm(txt)
            w = s * max(1, len(nt))
            weight[txt] += w
            st = stats.get(nt)
            if st is None:
                stats[nt] = [1, s, t, t, weight[txt], txt]
            else:
                st[0] += 1
                st[1] += s
                if t < st[2]:
                    st[2] = t
                if t > st[3]:
                    st[3] = t
                if weight[txt] >= st[4]:
                    st[4], st[5] = weight[txt], txt
        winner = max(weight.items(), key=lambda kv: kv[1])[0]
        nw = norm(winner)
        if not nw:
            return winner
        # 渐显完整形态：包含投票冠军、严格更长、至少连续/累计出现 3 帧、跨度 >= 0.4s、均分 >= 0.85
        supers = [
            (len(nt), st[4], st[5]) for nt, st in stats.items()
            if len(nt) > len(nw) and nw in nt and st[0] >= 3 and (st[3] - st[2]) >= 0.4 - 1e-6 and (st[1] / st[0]) >= 0.85
        ]
        if supers:
            return max(supers, key=lambda x: (x[0], x[1]))[2]
        return winner

    def median_rect(self, text=None):
        """按收敛后的最终文本筛出对应帧段求中位数框，避免渐显前半段或单帧背景噪点拉偏几何框。"""
        rects = self.rects
        if len(rects) >= 3 and len(self.obs) == len(rects):
            target = norm(self.best_text() if text is None else text)
            if target:
                matched = [r for r, (txt, _) in zip(rects, self.obs) if fuzz.ratio(norm(txt), target) >= 85]
                if len(matched) >= 2:
                    rects = matched
        return tuple(statistics.median(r[i] for r in rects) for i in range(4))

    def converged_snapshot(self, text, mr):
        """为静态轨迹挑选与最终文本一致、且字高未发生单帧畸变的代表截图；返回 (path, snap_rect, snap_t)。
        静态轨迹的采样时刻 snap_t 优先取最终文本稳定帧段的中段，避开首帧刚淡入/叠化时的半透明残影。"""
        target = norm(text)
        mr_h = (mr[2] - mr[0]) if self.vertical else (mr[3] - mr[1])
        hit_t = ([t for t, (txt, _) in zip(self.times, self.obs) if fuzz.ratio(norm(txt), target) >= 85]
                 if (target and len(self.obs) == len(self.times)) else [])
        mid_t = hit_t[len(hit_t) // 2] if len(hit_t) >= 3 else None
        cands = []
        for path, n, r, t, txt, sc in self.snaps:
            if not path:
                continue
            rh = (r[2] - r[0]) if self.vertical else (r[3] - r[1])
            if mr_h > 0 and rh > 1.35 * mr_h:
                continue
            cands.append((fuzz.ratio(norm(txt), target) if target else 100.0, sc, n, t, path, r))
        good = [c for c in cands if c[0] >= 85]
        if good:
            best = max(good, key=lambda x: (x[0], x[2], x[1], -abs(x[3] - mid_t) if mid_t is not None else x[3]))
            chosen_t = mid_t if (mid_t is not None and best[3] < hit_t[0] + min(0.6, (hit_t[-1] - hit_t[0]) * 0.35)) else best[3]
            return best[4], best[5], chosen_t
        # 没有匹配的干净截图时，保留原截图路径但几何框以多帧中位数为准，snap_t 落在最终文本帧段中点
        t_fallback = mid_t if mid_t is not None else self.snap_t
        if hit_t and (t_fallback is None or t_fallback < hit_t[0] - 0.1 or t_fallback > hit_t[-1] + 0.1):
            t_fallback = hit_t[len(hit_t) // 2]
        return self.snapshot, mr, t_fallback

    def score(self):
        return sum(s for _, s in self.obs) / len(self.obs)


def _end_punct(s):
    s = (s or "").strip()
    return s[-1] if s and s[-1] in "?？!！" else ""


def _other_line(a, b):
    """同一处前后两次认出的字是不是换成了另一句（a、b 已经 norm 过）：渐入时的半截（一方包含另一方）、
    认错一两个字都不算；两句只是结尾一样（「即いいって言ってくれたんで」→「応援するって言ってくれたんで」）算。"""
    if not a or not b or a in b or b in a:
        return False
    return Levenshtein.distance(a, b) >= 2 and fuzz.ratio(a, b) < 85


def _grew_in_front(a, b):
    """b 是在 a 的前面多出了字（「寒いです」→「めちゃめちゃ寒いです」）。逐字淡入是从前往后出字，半截总是开头那部分，
    前面多出字的不是淡入；但开头几个字偶尔没认出来时也是这样，所以要配合“原来那句稳定显示了一阵”一起用。"""
    return len(a) >= 2 and a in b and not b.startswith(a)


def _changed(a, b):
    """已经认定换了一句以后，判断某次认出的字属于哪一句：换成了另一句，或者前面多出了字，都算不同的两句。"""
    return _other_line(a, b) or _grew_in_front(a, b) or _grew_in_front(b, a)


def _near(a, b):
    """两个框在同一行（或同一列）上，相隔不到三个字。"""
    h = min(a[3] - a[1], b[3] - b[1])
    w = min(a[2] - a[0], b[2] - b[0])
    size = min(h, w)
    if min(a[3], b[3]) - max(a[1], b[1]) >= 0.6 * h:
        return max(a[0], b[0]) - min(a[2], b[2]) <= 3 * size
    if min(a[2], b[2]) - max(a[0], b[0]) >= 0.6 * w:
        return max(a[1], b[1]) - min(a[3], b[3]) <= 3 * size
    return False


def _match(tracks, dets, t=0.0):
    """贪心匹配：位置重叠 + 文字相似。返回 [(det, track or None)]。"""
    pairs = []
    for di, d in enumerate(dets):
        nd = norm(d["text"])
        for ti, tr in enumerate(tracks):
            # 滚动的字按速度预测这一帧在哪（帧间移动的距离和字差不多宽时，跟上一帧的框几乎不重叠）
            iou = _iou(d["rect"], tr.rect)
            if tr.v != (0.0, 0.0):
                iou = max(iou, _iou(d["rect"], tr.predict(t)))
            nt = norm(tr.obs[-1][0])
            s = fuzz.ratio(nd, nt)
            if s < 60 and not (nd in nt or nt in nd):
                continue
            if iou >= 0.3:
                pairs.append((iou + s / 100, di, ti))
            elif tr.v == (0.0, 0.0) and (s >= 80 or nd in nt or nt in nd) and _near(d["rect"], tr.rect):
                # 刚出现的滚动字还不知道速度，滚得快时两帧的框不重叠：同一行 / 同一列上挨着、文字一样也算
                pairs.append((0.1 + s / 100, di, ti))
    pairs.sort(reverse=True)
    used_d, used_t, res = set(), set(), {}
    for _, di, ti in pairs:
        if di in used_d or ti in used_t:
            continue
        used_d.add(di)
        used_t.add(ti)
        res[di] = tracks[ti]
    return [(d, res.get(i)) for i, d in enumerate(dets)]


def _in_regions(rect, W, H, include, exclude):
    """检测框中心落在某个识别区里、且不在任何排除区里。"""
    cx, cy = (rect[0] + rect[2]) / 2 / W, (rect[1] + rect[3]) / 2 / H
    inside = lambda r: r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
    return any(inside(r) for r in include) and not any(inside(r) for r in exclude)


CHANGE_SECONDS = 0.5   # 同一处的字换成另一句、稳定显示这么久才算真换了一句（短的多是认错 / 闪一下）
BOX_CHANGE = 6.0       # 画面整体没变（跳过不识别）时，上一次认出字的框里平均亮度差到这么多，也重新识别（小字在不动的画面上消失）
BOX_CHANGE_P95 = 16.0  # 细笔画字在静止画面淡出尾帧时笔画仅占框面积 15% 左右，均值会被背景稀释，95 分位数捕捉笔画残影消失
SHORT_MIN = 0.3        # 比 min_duration 短、但认得干净（每帧都认出、置信度高、字数够）的字：至少这么长也留下（只闪半秒的采访字幕）
SHORT_SCORE = 0.9
SHORT_CHARS = 3


def _rejoin(tracks):
    """拆开的两条其实是同一句（动画标题认错了一阵、半秒以上都认成别的字）：并回一条。"""
    out, kept = [], set()
    for tr in sorted(tracks, key=lambda x: x.first):
        p = tr.parent
        while p is not None and id(p) not in kept:  # 父轨迹自己也可能已经并进了更早的那条
            p = p.parent
        # 拆出来以后原来那条又接着认出了原来的字（夹在中间的一段认错了）：也并回去；精确切换拆出来的只有文字与句末标点均一致或时间回退才并
        if p is not None:
            pt, ct = p.best_text(), tr.best_text()
            same = (norm(pt) == norm(ct) and _end_punct(pt) == _end_punct(ct)) if tr.exact_split else (
                not _changed(norm(pt), norm(ct)))
            if p.last > tr.last or same:
                p.absorb(tr)
                continue
        out.append(tr)
        kept.add(id(tr))
    return out


def _boxes_changed(gray, prev, dets, roi):
    """上一次认出字的那几个框里变了没有：缩略图看整体，小字（资料来源、角落的说明）在不动的画面上淡出时
    整体几乎没变，按缩略图会一直沿用上一次的结果，字没了还算在（一直算到换镜头）。"""
    if prev is None or prev.shape != gray.shape:
        return True
    for d in dets:
        x0, y0, x1, y1 = (int(v) for v in d["rect"])
        x0, x1 = max(0, x0 - roi[0]), min(gray.shape[1], x1 - roi[0])
        y0, y1 = max(0, y0 - roi[1]), min(gray.shape[0], y1 - roi[1])
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        diff = cv2.absdiff(gray[y0:y1, x0:x1], prev[y0:y1, x0:x1])
        if diff.mean() >= BOX_CHANGE or np.percentile(diff, 95) >= BOX_CHANGE_P95:
            return True
    return False


def _step(active, dets, t, next_id, need, snap):
    """一帧的识别结果接到已有的轨迹上（没接上的开新轨迹）；字换成了另一句、稳定下来了就拆成两条。
    snap() 存这一帧的截图并返回路径。返回下一个轨迹编号。"""
    for d, tr in _match(active, dets, t):
        if tr is None:
            tr = Track(next_id, t, d)
            next_id += 1
            active.append(tr)
            continue
        tr.add(t, d)
        n = len(norm(d["text"]))
        if tr.wants_snapshot(n, d["score"]):
            tr.set_snapshot(snap(), n, d["rect"], t)
        new = tr.split(need, next_id)
        if new is not None:
            next_id += 1
            active.append(new)
            if new.snapshot is None:  # 后一句一直没截到：用这一帧
                new.snapshot, new.snap_len, new.snap_rect, new.snap_t = snap(), n, d["rect"], t
    return next_id


def scan(video, info, c, workdir, ocr_lang="japan", unread=None, group_static=True):
    """c 是 OcrCfg 的 dict。返回画面字事件列表。
    unread 给一个列表的话，往里放“找到位置但认不出字”、停留够久的地方（书法片名、花字），交给视觉复核去看。"""
    fps = float(c["fps"])
    vinfo = info["video"]
    W, H = media.frame_size(vinfo, c["height"])
    include = [tuple(g["rect"]) for g in c["regions"] if not g.get("exclude")] or [(0.0, 0.0, 1.0, 1.0)]
    exclude = [tuple(g["rect"]) for g in c["regions"] if g.get("exclude")]
    # 只把识别区的外接框送去 OCR，省时间
    bx0, by0 = min(r[0] for r in include), min(r[1] for r in include)
    bx1, by1 = max(r[2] for r in include), max(r[3] for r in include)
    roi = (int(bx0 * W), int(by0 * H), int(bx1 * W), int(by1 * H))
    full_roi = roi == (0, 0, W, H)
    filter_regions = len(include) > 1 or bool(exclude)

    frames_dir = os.path.join(workdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    roi_w, roi_h = max(1, roi[2] - roi[0]), max(1, roi[3] - roi[1])
    c_eff, r, workers, intra, cuda_algo, engines = _init_scan_engines(c, ocr_lang, roi_w, roi_h)
    w_note = f"（{workers} 线程）" if workers > 1 else ""
    log(f"扫描画面字：{fps} 帧/秒，分辨率 {W}x{H}，识别模型 {ocr_lang} / {r['det_model']}，{'GPU' if r['use_cuda'] else 'CPU'}{w_note}")

    active, closed = [], []
    next_id = 1
    prev_thumb, prev_gray, prev_dets, prev_blank, prev_low, prev_raw = None, None, [], [], [], []
    unread_regions = []
    n_frames = n_ocr = 0
    t0 = time.time()
    last_report = 0.0
    duration = info["duration"] or 1
    max_gap = float(c["max_gap"])
    # 静止字未检出容忍间隔按帧率自适应（容忍偶发漏认 2~3 帧，避免 10fps 下连续消失 6~7 帧跨转场误粘连）；滚动字仍用 max_gap
    static_gap = min(max_gap, max(0.35, 2.25 / max(fps, 0.5)))
    cut_min_dt = min(0.20, 1.5 / max(fps, 1.0))
    min_score = float(c["min_score"])
    change_frames = max(2, math.ceil(CHANGE_SECONDS * fps))  # 同一处换成另一句、稳定这么多帧才拆开
    cancel_ev = cancel_event()
    fallback_lock = threading.Lock()
    fallback_state = {"cpu_logged": False}

    eng_pool = queue.Queue()
    for e in engines:
        eng_pool.put([e, bool(r["use_cuda"]), cuda_algo])

    def _run_ocr(img_buf):
        if cancel_ev is not None and cancel_ev.is_set():
            raise Cancelled()
        slot = eng_pool.get()
        try:
            while True:
                eng, slot_cuda, slot_algo = slot
                try:
                    dets = _detect(eng, img_buf, min_score)
                    blank = list(getattr(eng, "unread", []))
                    low_blank = list(getattr(eng, "unread_low", []))
                    raw_rects = list(getattr(eng, "raw_rects", [])) or [d["rect"] for d in dets]
                    break
                except Exception as e:
                    if not slot_cuda or not _is_cuda_runtime_error(e):
                        raise
                    with fallback_lock:
                        slot[0] = None
                        del eng
                        gc.collect()
                        if slot_algo != "DEFAULT":
                            log(f"画面字识别 CUDA 推理出错（{_brief_err(e)}），切换 cuDNN DEFAULT 算法重试")
                            next_eng = make_engine(c_eff, ocr_lang, threads=intra, quiet=True, cuda_algo="DEFAULT")
                            slot[:] = [next_eng, True, "DEFAULT"]
                        else:
                            if not fallback_state["cpu_logged"]:
                                fallback_state["cpu_logged"] = True
                                log(f"画面字识别 CUDA 推理失败（{_brief_err(e)}），自动改用 CPU 继续（如显卡驱动较旧建议更新 NVIDIA 驱动）")
                            cpu_cfg = dict(c_eff, use_cuda=False)
                            _, cpu_intra = resolve_workers(cpu_cfg)
                            next_eng = make_engine(cpu_cfg, ocr_lang, threads=cpu_intra, quiet=True)
                            slot[:] = [next_eng, False, "CPU"]
        finally:
            eng_pool.put(slot)
        if not full_roi:
            for d in dets:
                rc = d["rect"]
                d["rect"] = (rc[0] + roi[0], rc[1] + roi[1], rc[2] + roi[0], rc[3] + roi[1])
            blank = [(rc[0] + roi[0], rc[1] + roi[1], rc[2] + roi[0], rc[3] + roi[1]) for rc in blank]
            low_blank = [(rc[0] + roi[0], rc[1] + roi[1], rc[2] + roi[0], rc[3] + roi[1]) for rc in low_blank]
            raw_rects = [(rc[0] + roi[0], rc[1] + roi[1], rc[2] + roi[0], rc[3] + roi[1]) for rc in raw_rects]
        if filter_regions:
            dets = [d for d in dets if _in_regions(d["rect"], W, H, include, exclude)]
            blank = [rc for rc in blank if _in_regions(rc, W, H, include, exclude)]
            low_blank = [rc for rc in low_blank if _in_regions(rc, W, H, include, exclude)]
            raw_rects = [rc for rc in raw_rects if _in_regions(rc, W, H, include, exclude)]
        return dets, blank, low_blank, raw_rects

    def _track_expired(tr, t, thumb, raw_rects):
        dt = t - tr.last
        if dt <= 0:
            tr.last_thumb = thumb
            return False
        ph = min(tr.rect[2] - tr.rect[0], tr.rect[3] - tr.rect[1])
        is_moving = len(tr.rects) >= 2 and ph > 0 and math.hypot(tr.v[0], tr.v[1]) >= 0.8 * ph
        if is_moving:
            return dt > max_gap
        if dt > static_gap:
            return True
        # 跨空镜头断轨：画面已发生切镜/划像转场，且原框位置连底层未识字文字轮廓都彻底消失，立即结清旧镜头静止轨迹
        if (dt >= cut_min_dt and tr.last_thumb is not None
                and float(np.abs(thumb - tr.last_thumb).mean()) > 25.0
                and not any(_overlap(tr.rect, rc) >= 0.25 for rc in raw_rects)):
            return True
        return False

    def _consume(idx, t, frame, gray, thumb, dets, blank, low_blank, raw_rects, was_ocr):
        nonlocal active, closed, next_id, prev_thumb, prev_gray, prev_dets, prev_blank, prev_low, prev_raw, n_ocr, last_report
        if was_ocr:
            prev_thumb, prev_gray, prev_dets, prev_blank, prev_low, prev_raw = thumb, gray, dets, blank, low_blank, raw_rects
            n_ocr += 1
        _track_unread(unread_regions, blank, t, static_gap, low_rects=low_blank)

        snap_path = None

        def snap():  # 这一帧存一张截图（同一帧只存一次）
            nonlocal snap_path
            if snap_path is None:
                snap_path = os.path.join(frames_dir, f"f{idx:06d}.jpg")
                _imwrite(snap_path, frame)
            return snap_path

        next_id = _step(active, dets, t, next_id, change_frames, snap)
        still = []
        for tr in active:
            (closed if _track_expired(tr, t, thumb, raw_rects) else still).append(tr)
        active = still

        progress(t, duration, "扫描")
        if t - last_report >= 600:  # 日志里每 10 分钟记一笔，细的进度在步骤图上
            last_report = t
            el = time.time() - t0
            log(f"  画面字扫描到 {t / 60:.0f} 分钟，已用 {el:.0f}s，预计还要 {el / max(t, 1) * (duration - t):.0f}s")

    frame_iter = media.iter_frames(video, vinfo, fps, c["height"], info["start_time"], c.get("hwaccel", False))
    try:
        if workers <= 1:
            for t, frame in frame_iter:
                check_cancel()
                n_frames += 1
                img = frame if full_roi else frame[roi[1]:roi[3], roi[0]:roi[2]]
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA).astype(np.int16)
                if (c["skip_static"] and prev_thumb is not None and np.percentile(np.abs(thumb - prev_thumb), 99.5) < 8
                        and not _boxes_changed(gray, prev_gray, prev_dets, roi)):
                    _consume(n_frames, t, frame, gray, thumb, prev_dets, prev_blank, prev_low, prev_raw, False)
                else:
                    dets, blank, low_blank, raw_rects = _run_ocr(np.ascontiguousarray(img))
                    _consume(n_frames, t, frame, gray, thumb, dets, blank, low_blank, raw_rects, True)
        else:
            max_inflight = workers * 2
            pending = deque()
            last_sub_thumb = None
            ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nyasub-ocr")

            def _drain_one():
                idx, t, frame, img, gray, thumb, fut = pending.popleft()
                check_cancel()
                if fut is not None:
                    dets, blank, low_blank, raw_rects = fut.result()
                    _consume(idx, t, frame, gray, thumb, dets, blank, low_blank, raw_rects, True)
                elif prev_gray is not None and not _boxes_changed(gray, prev_gray, prev_dets, roi):
                    _consume(idx, t, frame, gray, thumb, prev_dets, prev_blank, prev_low, prev_raw, False)
                else:
                    dets, blank, low_blank, raw_rects = _run_ocr(np.ascontiguousarray(img))
                    _consume(idx, t, frame, gray, thumb, dets, blank, low_blank, raw_rects, True)

            try:
                for t, frame in frame_iter:
                    check_cancel()
                    n_frames += 1
                    img = frame if full_roi else frame[roi[1]:roi[3], roi[0]:roi[2]]
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    thumb = cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA).astype(np.int16)
                    coarse_static = bool(
                        c["skip_static"] and last_sub_thumb is not None
                        and np.percentile(np.abs(thumb - last_sub_thumb), 99.5) < 8
                    )
                    if coarse_static:
                        pending.append((n_frames, t, frame, img, gray, thumb, None))
                    else:
                        fut = ex.submit(_run_ocr, np.ascontiguousarray(img))
                        last_sub_thumb = thumb
                        pending.append((n_frames, t, frame, img, gray, thumb, fut))
                    while len(pending) >= max_inflight:
                        _drain_one()
                while pending:
                    _drain_one()
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
    finally:
        if hasattr(frame_iter, "close"):
            try:
                frame_iter.close()
            except Exception:
                pass
        engines.clear()
        while True:
            try:
                slot = eng_pool.get_nowait()
                slot.clear()
            except queue.Empty:
                break
        gc.collect()
    closed = _rejoin(closed + active)
    log(f"  共 {n_frames} 帧，实际 OCR {n_ocr} 帧，跟踪到 {len(closed)} 条文字轨迹")

    events = _build_events(closed, c, fps, W, H, duration, roi, group_static=group_static)
    crops_dir = os.path.join(workdir, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    for ev in events:
        snap = ev.pop("_snapshot")
        if not snap or not os.path.exists(snap):
            continue
        path = os.path.join(crops_dir, f"{ev['id']}.jpg")
        save_crop(_imread(snap), ev, path)
        ev["crop"] = os.path.relpath(path, workdir).replace("\\", "/")
    if unread is not None:
        _fold_dropped_tracks_into_unread(unread_regions, closed, c, fps, W, H, static_gap)
        unread += _unread_hints(
            unread_regions, events, W, H,
            min_dur=max(1.5, float(c["min_duration"])),
            low_min_dur=max(1.0, float(c["min_duration"])),
            fps=fps,
        )
    if not c.get("keep_frames"):
        shutil.rmtree(frames_dir, ignore_errors=True)
    return events


def save_crop(img, ev, path):
    """从整帧里截出这条画面字（四周多留点背景，方便判断是叠加字幕还是实物上的字）。
    大字号、长时间停留但本地 OCR 只框出 1~2 个字的（常见于毛笔书法/艺术体大标题），
    适当放大纵横留白，让视觉复核模型能一眼看全整块标题，避免只剩单字被误丢。"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = ev.get("crop_rect") or ev["rect"]
    lh = (y1 - y0) * H / max(1, ev["lines"]) if not ev["vertical"] else (x1 - x0) * W / max(1, ev["lines"])
    pad = max(10, int(lh * 0.8))
    compact = "".join((ev.get("text") or "").split())
    dur = float(ev.get("end") or 0) - float(ev.get("start") or 0)
    if 1 <= len(compact) <= 2 and lh >= H * 0.07 and dur >= 2.5:
        pad_x = max(pad, int(lh * 1.5))
        pad_y_up = max(pad, int(lh * 1.5))
        pad_y_dn = max(pad, int(lh * 3.5))
    else:
        pad_x = pad_y_up = pad_y_dn = pad
    X0, Y0 = max(0, int(x0 * W) - pad_x), max(0, int(y0 * H) - pad_y_up)
    X1, Y1 = min(W, int(x1 * W) + pad_x), min(H, int(y1 * H) + pad_y_dn)
    return _imwrite(path, img[Y0:Y1, X0:X1])


def crop_at(video, ev, t, path, height=720):
    """从视频 t 秒处重新截一张这条画面字的图（复核时发现截图只有半截时用）。"""
    import subprocess

    full = path + ".frame.jpg"
    try:
        subprocess.run(["ffmpeg", "-v", "quiet", "-y", *media.seek_input(video, t), "-frames:v", "1",
                        "-vf", f"scale=-2:{height}", "-q:v", "2", full], check=True, stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=60)
        img = _imread(full)
        return img is not None and save_crop(img, ev, path)
    except Exception:
        return False
    finally:
        if os.path.exists(full):
            os.remove(full)


def track_region(video, t, rect, aspect=16 / 9, window=15.0, fps=5.0, height=720):
    """视觉复核时模型在 t 秒的画面上读到、本地 OCR 漏掉的字（花字标题、手写招牌）：前后找它在画面上待了多久。
    本地识别认不出这种字，改比笔画边缘：t 那一刻框里的边缘，别的帧上还剩多少（字不动、背景在变也认得出）。
    碎石、草丛这种满是边缘的背景，字的边缘只比碰巧重合的多一点，门槛按 t 附近的得分定；连着三帧（0.6 秒，压缩画质偶尔掉一两帧）不够就算字没了。
    不跨镜头切换（字淡出后背景不动时，背景的边缘还在，光看边缘会一直算下去）。
    返回 (start, end)；读不出画面时返回 t 前后各 1 秒。"""
    import subprocess

    W = int(round(height * aspect / 2)) * 2
    x0, y0 = max(0, int(rect[0] * W) - 2), max(0, int(rect[1] * height) - 2)
    x1, y1 = min(W, int(rect[2] * W) + 2), min(height, int(rect[3] * height) + 2)
    t0 = max(0.0, t - window)
    fallback = (round(max(0.0, t - 1), 3), round(t + 1, 3))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return fallback
    cmd = ["ffmpeg", "-v", "quiet", *media.seek_input(video, t0), "-t", f"{t + window - t0:.3f}",
           "-vf", f"fps={fps},scale={W}:{height},format=gray", "-f", "rawvideo", "-"]
    crops, thumbs = [], []
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        size = W * height
        while True:
            check_cancel()
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            img = np.frombuffer(buf, np.uint8).reshape(height, W)
            crops.append(img[y0:y1, x0:x1].copy())
            thumbs.append(cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16))
        proc.stdout.close()
        proc.wait()
    except OSError:
        return fallback
    if not crops:
        return fallback
    def cut(a, b):
        return np.abs(thumbs[a] - thumbs[b]).mean() > 25

    i0 = min(len(crops) - 1, max(0, round((t - t0) * fps)))
    # 若采样时刻 t 恰好落在淡入/淡出半途（半透明残影帧），在同一镜头 ±0.6s 内推进到线性渐变收敛后的稳定帧做参考模板；
    # 要求 i0 像素在变化区域严格满足渐变前帧与收敛帧的凸组合关系，绝不越过换句劫持相邻短字幕。
    i_ref = i0
    step_prev = np.abs(crops[i0].astype(np.int16) - crops[i0 - 1].astype(np.int16)).mean() if i0 > 0 and not cut(i0, i0 - 1) else 0.0
    step_next = np.abs(crops[i0 + 1].astype(np.int16) - crops[i0].astype(np.int16)).mean() if i0 + 1 < len(crops) and not cut(i0, i0 + 1) else 0.0
    if max(step_prev, step_next) >= 6.0:
        c0 = crops[i0].astype(np.int16)
        for direction in (1, -1):
            ia = i0 - direction
            if not (0 <= ia < len(crops)) or cut(i0, ia):
                continue
            ca = crops[ia].astype(np.int16)
            done_ramp = False
            for dist in (2, 3):
                ib = i0 + direction * dist
                ib_next = ib + direction
                if not (0 <= ib < len(crops) and 0 <= ib_next < len(crops)):
                    continue
                if any(cut(k, k + direction) for k in range(i0, ib_next, direction)):
                    break
                if np.abs(crops[ib_next].astype(np.int16) - crops[ib].astype(np.int16)).mean() >= 4.5:
                    continue
                cb = crops[ib].astype(np.int16)
                changed = np.abs(cb - ca) >= 25
                if int(changed.sum()) < 50:
                    continue
                lo, hi = np.minimum(ca, cb) - 8, np.maximum(ca, cb) + 8
                between = float(((c0[changed] >= lo[changed]) & (c0[changed] <= hi[changed])).mean())
                if between >= 0.85:
                    i_ref = ib
                    done_ramp = True
                    break
            if done_ramp:
                break
    edges = [cv2.Canny(c, 60, 160) > 0 for c in crops]
    ref = edges[i_ref]
    n = int(ref.sum())
    if n < 30:
        return fallback
    kernel = np.ones((3, 3), np.uint8)

    def score(i):
        # 扣掉碰巧重合的：泥土、草丛这种满是边缘的画面，随便哪块都能和字的边缘重合一大半
        near = cv2.dilate(edges[i].astype(np.uint8), kernel) > 0
        chance = near.mean()
        return ((ref & near).sum() / n - chance) / max(1e-6, 1 - chance)

    # 门槛按这块字自己定：参考帧前后 1 秒内得分的中位数（字在的时候）的一半。碎石背景上字只有 0.25 左右，
    # 草地上 0.5 左右；字没了、只剩不动的背景时只有这个的一半不到
    scores = {i: score(i) for i in range(len(crops))}
    near_t = [scores[i] for i in range(max(0, i_ref - int(fps)), min(len(crops), i_ref + int(fps) + 1)) if i != i_ref]
    th = max(0.08, 0.5 * float(np.median(near_t))) if near_t else 0.08

    def present(i):
        return scores[i] >= th

    def walk(step):
        i, last, miss = i_ref, i_ref, 0
        while 0 <= i + step < len(crops):
            if cut(i, i + step):
                break
            i += step
            if present(i):
                last, miss = i, 0
            else:
                miss += 1
                if miss >= 3:
                    break
        return last

    half = 0.5 / fps
    s_idx = min(i0, walk(-1))
    e_idx = max(i0, walk(1))
    return round(max(0.0, t0 + s_idx / fps - half), 3), round(t0 + e_idx / fps + half, 3)


def _zone(rect, vertical):
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if vertical:
        return "right" if cx > 0.5 else "left"
    if cy > 0.62:
        return "bottom"
    if cy < 0.25:
        return "top"
    return "middle"


def _motion(tr, bounds):
    """滚动字幕（片尾字幕、跑马灯）：整段时间里文字持续、单向移动。返回 (vx, vy) 像素/秒，不动返回 None。
    进出画面时一侧贴着画面边被截掉、不动，这时只看另一侧。
    注：只比首尾两帧会把淡入/滑入/退场时局部残缺的静止字幕误判为滚动，
    观测帧 >= 5 时要求中段（20% → 50% → 80%）也保持同向持续位移。"""
    dt = tr.last - tr.first
    n = len(tr.rects)
    if dt <= 0 or n < 2:
        return None
    a, b = tr.rects[0], tr.rects[-1]
    size = statistics.median(min(r[2] - r[0], r[3] - r[1]) for r in tr.rects)  # 字的大小
    r20 = tr.rects[n // 5] if n >= 5 else None
    r50 = tr.rects[n // 2] if n >= 5 else None
    r80 = tr.rects[n - 1 - n // 5] if n >= 5 else None

    def _mid_sustained(i, sign, edge_only=None):
        """检查 20%→50%→80% 稳定中段是否同向持续移动（静止淡入/淡出字中段位移接近 0）。"""
        if r20 is None:
            return True
        if edge_only is not None:
            d1 = r50[edge_only] - r20[edge_only]
            d2 = r80[edge_only] - r50[edge_only]
            return d1 * sign > 0.15 * size and d2 * sign > 0.15 * size and (d1 + d2) * sign > 1.0 * size
        c20 = (r20[i] + r20[i + 2]) / 2
        c50 = (r50[i] + r50[i + 2]) / 2
        c80 = (r80[i] + r80[i + 2]) / 2
        d1, d2 = c50 - c20, c80 - c50
        return d1 * sign > 0.1 * size and d2 * sign > 0.1 * size and (d1 + d2) * sign > 0.6 * size

    def axis(i, lo, hi):
        d0, d1 = b[i] - a[i], b[i + 2] - a[i + 2]
        if d0 * d1 > 0 and min(abs(d0), abs(d1)) > 1.5 * size:
            disp = (d0 + d1) / 2
            return disp if _mid_sustained(i, 1 if disp > 0 else -1) else 0.0
        if a[i + 2] >= hi - 3 and b[i + 2] >= hi - 3 and abs(d0) > 3 * size:
            return d0 if _mid_sustained(i, 1 if d0 > 0 else -1, edge_only=i) else 0.0
        if a[i] <= lo + 3 and b[i] <= lo + 3 and abs(d1) > 3 * size:
            return d1 if _mid_sustained(i, 1 if d1 > 0 else -1, edge_only=i + 2) else 0.0
        return 0.0

    vx, vy = axis(0, bounds[0], bounds[2]), axis(1, bounds[1], bounds[3])
    return (vx / dt, vy / dt) if vx or vy else None


def _stitch(tracks, max_gap, bounds):
    """滚动的字识别框时整时断（整行 / 拆成两段），同一段文字会断成前后几条轨迹：按位置和文字接回去。
    只接真的在动的（不动的字抖一两个像素也会算出一点速度，不能算）。"""
    out = []
    for tr in sorted(tracks, key=lambda tr: tr.first):
        nt = norm(tr.best_text())
        r = tr.rects[0]
        pad = max(8.0, min(r[2] - r[0], r[3] - r[1]))
        host = None
        for o in reversed(out):
            if not (o.first < tr.first <= o.last + max_gap) or o.vertical != tr.vertical:
                continue
            if _motion(o, bounds) is None and _motion(tr, bounds) is None:
                continue
            no = norm(o.best_text())
            if fuzz.ratio(nt, no) < 70 and not (nt in no or no in nt):
                continue
            p = o.rect_at(tr.first)
            if _iou((p[0] - pad, p[1] - pad, p[2] + pad, p[3] + pad), r) > 0:
                host = o
                break
        if host:
            host.absorb(tr)
        else:
            out.append(tr)
    return out


def _clean_short(tr, fps):
    """比 min_duration 短的字，认得干净的也留下：采访字幕「すごくありがたい」只出现 0.6 秒（10 帧/秒扫到 6 帧，
    算出来 0.5999…），以前当成闪一下的杂字丢了。杂字多是一两个字、置信度低、时有时无。"""
    frames = round((tr.last - tr.first) * fps) + 1  # 首尾之间扫过的帧数
    return (frames / fps >= SHORT_MIN - 1e-6 and len(tr.obs) >= max(3, frames - 1)  # 中间最多漏一帧
            and min(sc for _, sc in tr.obs) >= SHORT_SCORE and len(norm(tr.best_text())) >= SHORT_CHARS)


def _build_events(tracks, c, fps, W, H, duration, roi=None, group_static=True):
    half = 0.5 / fps
    bounds = roi or (0, 0, W, H)
    # 单轨几何重算 vertical：淡入第一帧只检出 1~2 字时首帧可能是方框（vertical=False），
    # 轨迹收敛后用中位数框重新校准单轨方向（必须在多列合并之前，否则多列竖排大框宽于高会被误翻）
    for tr in tracks:
        if len(tr.rects) >= 2:
            mr = tr.median_rect()
            tr.vertical = (mr[3] - mr[1]) > (mr[2] - mr[0]) * 1.5 and len(norm(tr.best_text())) > 1
    items = []
    for tr in _stitch(tracks, float(c["max_gap"]), bounds):
        if len(tr.rects) >= 2:
            mr = tr.median_rect()
            tr.vertical = (mr[3] - mr[1]) > (mr[2] - mr[0]) * 1.5 and len(norm(tr.best_text())) > 1
        start, end = tr.first - half, tr.last + half
        if len(tr.obs) < 2 or (end - start < float(c["min_duration"]) - 1e-6 and not _clean_short(tr, fps)):
            continue
        motion = _motion(tr, bounds)
        moving = motion is not None
        # 滚动的字没有固定位置，取字最完整那一帧的框（译文显示、截图复核都用它）
        rect = tr.snap_rect if moving and tr.snap_rect else tr.median_rect()
        items.append({"tr": tr, "start": max(0.0, start), "end": end, "rect": rect,
                      "text": tr.best_text(), "vertical": tr.vertical, "moving": moving, "motion": motion})
    # 台标/角标：持续过长，或同一位置同一文字反复出现、累计时长占比很高（滚动的字不会是台标）
    acc = defaultdict(float)
    for it in items:
        r = it["rect"]
        key = (norm(it["text"]), round((r[0] + r[2]) / W * 10), round((r[1] + r[3]) / H * 10))
        it["_key"] = key
        acc[key] += it["end"] - it["start"]
    max_len = min(float(c["persistent_seconds"]), duration * 0.6)
    items = [it for it in items
             if it["moving"] or (it["end"] - it["start"] <= max_len
                                 and acc[it["_key"]] <= duration * 0.25 and acc[it["_key"]] <= max(60.0, duration * 0.1))]

    # 并查集：滚动字始终按同速合并；静态字在 group_static=True（无视觉复核 / 降级）时才按空间相邻合并，
    # 走整帧视觉复核时保留单行原子轨迹，由大模型按语义决定哪些合并、哪些分开。
    parent = list(range(len(items)))
    g_smin = [it["start"] for it in items]
    g_smax = [it["start"] for it in items]
    g_emin = [it["end"] for it in items]
    g_emax = [it["end"] for it in items]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(items)), key=lambda i: items[i]["start"])
    for ai_pos, ai in enumerate(order):
        a = items[ai]
        for bi in order[ai_pos + 1:]:
            b = items[bi]
            if b["start"] >= a["end"]:
                break
            if not group_static and not (a.get("moving") and b.get("moving")):
                continue
            if not _same_group(a, b):
                continue
            ra, rb = find(ai), find(bi)
            if ra == rb:
                continue
            if not a.get("moving") and not b.get("moving"):
                smin = min(g_smin[ra], g_smin[rb])
                smax = max(g_smax[ra], g_smax[rb])
                emin = min(g_emin[ra], g_emin[rb])
                emax = max(g_emax[ra], g_emax[rb])
                if emin - smax < 0.6 * (emax - smin):
                    continue
                g_smin[rb], g_smax[rb], g_emin[rb], g_emax[rb] = smin, smax, emin, emax
            parent[ra] = rb
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(items[i])

    events = []
    for members in groups.values():
        events.append(drop_offscreen(_compose(members, W, H)))
    events.sort(key=lambda e: (e["start"], e["rect"][1]))
    for i, ev in enumerate(events):
        ev["id"] = f"o{i + 1}"
    return events


def compose_text(items, vertical=False):
    """把属于同一块的若干段字按阅读顺序拼成文字（横排同行横拼、异行换行；竖排从右往左每列一行）。
    items：含 rect 与 text 字段的字典列表。返回 (text, n_lines, deduped_items)。"""
    members = _dedupe_pieces(list(items))
    if not vertical:
        members.sort(key=lambda m: (m["rect"][1] + m["rect"][3]) / 2)
        lines, cur = [], [members[0]]
        for m in members[1:]:
            prev = cur[-1]["rect"]
            h = prev[3] - prev[1]
            if abs((m["rect"][1] + m["rect"][3]) / 2 - (prev[1] + prev[3]) / 2) < 0.5 * h:
                cur.append(m)
            else:
                lines.append(cur)
                cur = [m]
        lines.append(cur)
        text = "\n".join(_join([m["text"] for m in sorted(line, key=lambda m: m["rect"][0])]) for line in lines)
        return text, len(lines), members
    members.sort(key=lambda m: -m["rect"][0])  # 竖排：从右往左
    return "\n".join(m["text"] for m in members), len(members), members


def group_static(events, aspect=16 / 9):
    """对尚未做静态合并的事件（已归一到 0~1 坐标）按空间相邻 + 共同在屏窗口合并成块。
    用于未开启视觉复核、按裁剪图复核、或视觉复核降级时的兜底。移动的字保持原样不动。"""
    if len(events) < 2:
        return [dict(e) for e in events]
    # _same_group 里横排比较 h_gap 与字高 h，需要等比例坐标系（x 乘 aspect）
    scaled = [dict(e, rect=(e["rect"][0] * aspect, e["rect"][1], e["rect"][2] * aspect, e["rect"][3]))
              for e in events]
    parent = list(range(len(events)))
    g_smin = [e["start"] for e in events]
    g_smax = [e["start"] for e in events]
    g_emin = [e["end"] for e in events]
    g_emax = [e["end"] for e in events]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(events)), key=lambda i: events[i]["start"])
    for ai_pos, ai in enumerate(order):
        a = scaled[ai]
        if a.get("moving"):
            continue
        for bi in order[ai_pos + 1:]:
            b = scaled[bi]
            if b["start"] >= a["end"]:
                break
            if b.get("moving") or not _same_group(a, b):
                continue
            ra, rb = find(ai), find(bi)
            if ra == rb:
                continue
            smin = min(g_smin[ra], g_smin[rb])
            smax = max(g_smax[ra], g_smax[rb])
            emin = min(g_emin[ra], g_emin[rb])
            emax = max(g_emax[ra], g_emax[rb])
            if emin - smax < 0.6 * (emax - smin):
                continue
            g_smin[rb], g_smax[rb], g_emin[rb], g_emax[rb] = smin, smax, emin, emax
            parent[ra] = rb

    groups = defaultdict(list)
    for i in range(len(events)):
        groups[find(i)].append(events[i])

    out = []
    for members in groups.values():
        if len(members) == 1:
            out.append(dict(members[0]))
            continue
        vertical = bool(members[0].get("vertical"))
        text, n_lines, kept = compose_text(members, vertical=vertical)
        smax = max(m["start"] for m in kept)
        emin = min(m["end"] for m in kept)
        in_common = [m for m in kept if m.get("snap_t") is not None and smax <= m["snap_t"] <= emin]
        latest = max(in_common or kept, key=lambda m: m["start"])
        rect = [round(min(m["rect"][0] for m in kept), 4), round(min(m["rect"][1] for m in kept), 4),
                round(max(m["rect"][2] for m in kept), 4), round(max(m["rect"][3] for m in kept), 4)]
        crops = [m.get("crop_rect") or m["rect"] for m in kept]
        crop_rect = [round(min(r[0] for r in crops), 4), round(min(r[1] for r in crops), 4),
                     round(max(r[2] for r in crops), 4), round(max(r[3] for r in crops), 4)]
        ref_t = latest.get("snap_t")
        snaps = [m.get("snap_rect") or m["rect"] if m.get("snap_t") == ref_t else m["rect"] for m in kept]
        snap_rect = [round(min(r[0] for r in snaps), 4), round(min(r[1] for r in snaps), 4),
                     round(max(r[2] for r in snaps), 4), round(max(r[3] for r in snaps), 4)]
        pieces = [p for m in kept for p in (m.get("pieces") or [[*m["rect"], m["text"]]])]
        merged = {
            "start": round(min(m["start"] for m in kept), 3),
            "end": round(max(m["end"] for m in kept), 3),
            "text": text,
            "rect": rect,
            "vertical": vertical,
            "lines": n_lines,
            "zone": _zone(rect, vertical),
            "score": round(sum(m.get("score", 0.0) for m in kept) / len(kept), 3),
            "crop_rect": crop_rect,
            "snap_t": ref_t,
            "snap_rect": snap_rect,
            "pieces": pieces,
            **({"crop": latest["crop"]} if latest.get("crop") else {}),
        }
        out.append(merged)
    out.sort(key=lambda e: (e["start"], e["rect"][1]))
    for i, ev in enumerate(out):
        ev["id"] = f"o{i + 1}"
    return out


def _moving_pair(a, b):
    """两段字一起移动、同一时刻紧挨着：往上滚的片尾字幕「职务　姓名」被拆成两个框，
    或者镜头横移时招牌 / 字幕的上下几行。只拼和移动方向垂直的方向：顺着移动方向的前后两段
    （跑马灯、横着走的片尾字幕）是一条接一条的，间隔也就一两个字，拼起来会把整段连成一大条。"""
    va, vb = a["motion"], b["motion"]
    if math.hypot(va[0] - vb[0], va[1] - vb[1]) > 0.15 * max(math.hypot(*va), math.hypot(*vb)) + 10:
        return False
    # 字的走向：横排 x、竖排 y。字往垂直于走向的方向移动（横排往上滚）时拼同一行的几段，顺着走向移动时拼上下行
    i = 1 if a["vertical"] else 0
    if abs(va[i]) < 0.5 * abs(va[1 - i]):
        pass
    elif abs(va[1 - i]) < 0.5 * abs(va[i]):
        i = 1 - i
    else:
        return False
    common = set(a["tr"].times) & set(b["tr"].times)
    if not common:
        return False
    mid = (max(a["start"], b["start"]) + min(a["end"], b["end"])) / 2
    t = min(common, key=lambda x: abs(x - mid))
    ra, rb = a["tr"].rect_at(t), b["tr"].rect_at(t)
    j = 1 if a["vertical"] else 0
    size = max(ra[3 - j] - ra[1 - j], rb[3 - j] - rb[1 - j])  # 字的大小（横排是字高）
    across = min(ra[3 - i], rb[3 - i]) - max(ra[1 - i], rb[1 - i])
    gap = max(ra[i], rb[i]) - min(ra[i + 2], rb[i + 2])
    if i == j:  # 同一行的几段
        return across >= 0.5 * size and gap <= 1.2 * size
    shorter = min(ra[3 - i] - ra[1 - i], rb[3 - i] - rb[1 - i])  # 上下行：要对得齐、行距不大
    return across >= 0.5 * shorter and -0.3 * size <= gap <= 0.8 * size


def _same_group(a, b):
    ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
    if ov < 0.5 * min(a["end"] - a["start"], b["end"] - b["start"]):
        return False
    # 滚动的字位置一直在变，按框拼行会把整段片尾字幕连同背景里的字拼成一大条：只拼一起移动、同一行紧挨着的
    if a.get("moving") or b.get("moving"):
        return bool(a.get("moving") and b.get("moving")) and a["vertical"] == b["vertical"] and _moving_pair(a, b)
    span = max(a["end"], b["end"]) - min(a["start"], b["start"])
    if ov < 0.6 * span:
        return False
    if a["vertical"] != b["vertical"]:
        return False
    ra, rb = a["rect"], b["rect"]
    if not a["vertical"]:
        ha, hb = ra[3] - ra[1], rb[3] - rb[1]
        h = max(ha, hb)
        if abs(ha - hb) > 0.35 * h:
            return False
        v_ov = min(ra[3], rb[3]) - max(ra[1], rb[1])
        h_gap = max(ra[0], rb[0]) - min(ra[2], rb[2])
        if v_ov >= 0.5 * min(ha, hb) and h_gap <= 1.5 * h:
            return True  # 同一行被拆成几段
        h_ov = min(ra[2], rb[2]) - max(ra[0], rb[0])
        v_gap = max(ra[1], rb[1]) - min(ra[3], rb[3])
        return h_ov > 0.2 * min(ra[2] - ra[0], rb[2] - rb[0]) and -0.3 * h <= v_gap <= 0.8 * h
    wa, wb = ra[2] - ra[0], rb[2] - rb[0]
    w = max(wa, wb)
    if abs(wa - wb) > 0.4 * w:
        return False
    h_gap = max(ra[0], rb[0]) - min(ra[2], rb[2])
    v_ov = min(ra[3], rb[3]) - max(ra[1], rb[1])
    return h_gap <= 1.0 * w and v_ov >= 0.3 * min(ra[3] - ra[1], rb[3] - rb[1])


def _join(pieces):
    out = ""
    for p in pieces:
        if out and out[-1].isascii() and out[-1].isalnum() and p[:1].isascii() and p[:1].isalnum():
            out += " "
        out += p
    return out


def _dedupe_pieces(members):
    """同一行有时整行识别一次、又拆成半行再识别一次：去掉被包含的那段。"""
    def same_place(a, b):
        ra, rb = a["rect"], b["rect"]
        if a["vertical"]:
            return min(ra[2], rb[2]) - max(ra[0], rb[0]) > 0.5 * min(ra[2] - ra[0], rb[2] - rb[0])
        return min(ra[3], rb[3]) - max(ra[1], rb[1]) > 0.5 * min(ra[3] - ra[1], rb[3] - rb[1]) and \
            min(ra[2], rb[2]) - max(ra[0], rb[0]) > 0

    keep = []
    for m in sorted(members, key=lambda m: -len(norm(m["text"]))):
        nm = norm(m["text"])
        if any(same_place(m, k) and (nm in norm(k["text"]) or fuzz.partial_ratio(nm, norm(k["text"])) >= 90)
               for k in keep):
            continue
        keep.append(m)
    return keep


def drop_offscreen(e):
    """移动的字（滚动字幕、镜头扫过的招牌）按截图那一刻的位置拼框：那一刻已经移出画面的块，位置被夹在画面边上、
    宽或高是 0（「神開」在 [0, 1, 0, 1]），算进框会把框撑到画面边上。框只算那一刻还在画面上的块；字照旧都留着。
    就地改 e 并返回它。老的扫描结果在视觉复核那一步再过一遍。"""
    pieces = e.get("pieces") or []
    keep = [p for p in pieces if p[2] > p[0] and p[3] > p[1]]
    if not e.get("moving") or not keep or len(keep) == len(pieces):
        return e
    rect = [min(p[0] for p in keep), min(p[1] for p in keep), max(p[2] for p in keep), max(p[3] for p in keep)]
    e.update(rect=rect, crop_rect=list(rect), snap_rect=list(rect), pieces=keep, zone=_zone(rect, e.get("vertical")))
    return e


def _scroll_meta(members, W, H, rect):
    """从轴向匀速移动轨迹提取归一化滚动几何元数据，供 ASS \\move 同步滚动渲染使用；斜向/抖动镜头移动返回 None。"""
    motions = [m["motion"] for m in members if m.get("motion")]
    if not motions:
        return None
    vx = sum(v[0] for v in motions) / len(motions) / max(1, W)
    vy = sum(v[1] for v in motions) / len(motions) / max(1, H)
    if abs(vx) >= abs(vy) * 3.0 and abs(vx) >= 0.04:
        all_y0 = min(min(r[1] for r in m["tr"].rects) for m in members) / max(1, H)
        all_y1 = max(max(r[3] for r in m["tr"].rects) for m in members) / max(1, H)
        return {
            "axis": "x",
            "dir": -1 if vx < 0 else 1,
            "band": [round(max(0.0, all_y0), 4), round(min(1.0, all_y1), 4)],
            "w_norm": round(max(0.04, rect[2] - rect[0]), 4),
        }
    if abs(vy) >= abs(vx) * 3.0 and abs(vy) >= 0.04:
        all_x0 = min(min(r[0] for r in m["tr"].rects) for m in members) / max(1, W)
        all_x1 = max(max(r[2] for r in m["tr"].rects) for m in members) / max(1, W)
        return {
            "axis": "y",
            "dir": -1 if vy < 0 else 1,
            "band": [round(max(0.0, all_x0), 4), round(min(1.0, all_x1), 4)],
            "h_norm": round(max(0.03, rect[3] - rect[1]), 4),
        }
    return None


def _compose(members, W, H):
    moving = any(m.get("moving") for m in members)
    if moving:
        # 滚动的字：各段换成同一时刻（最后一段字最完整的那一帧）的位置再拼，截图也用这一帧
        latest = max(members, key=lambda m: m["tr"].snap_t if m["tr"].snap_t is not None else m["tr"].last)
        ref = latest["tr"].snap_t if latest["tr"].snap_t is not None else latest["tr"].last
        clip = lambda r: (min(max(r[0], 0.0), W), min(max(r[1], 0.0), H), min(max(r[2], 0.0), W), min(max(r[3], 0.0), H))
        members = [dict(m, rect=clip(m["tr"].rect_at(ref))) for m in members]
        snap_path = latest["tr"].snapshot
        snap_t = latest["tr"].snap_t
    else:
        conv = [m["tr"].converged_snapshot(m["text"], m["rect"]) for m in members]
        for m, (sp, sr, st) in zip(members, conv):
            m["_conv_snap"] = (sp, sr, st)
        smax = max(m["start"] for m in members)
        emin = min(m["end"] for m in members)
        in_common = [m for m in members if m["_conv_snap"][2] is not None and smax <= m["_conv_snap"][2] <= emin]
        latest = max(in_common or members, key=lambda m: m["start"])
        snap_path, _, snap_t = latest["_conv_snap"]
    vertical = members[0]["vertical"]
    text, n_lines, members = compose_text(members, vertical=vertical)
    x0 = min(m["rect"][0] for m in members) / W
    y0 = min(m["rect"][1] for m in members) / H
    x1 = max(m["rect"][2] for m in members) / W
    y1 = max(m["rect"][3] for m in members) / H
    rect = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
    # 静态轨迹的 rect 已按收敛文本帧段求中位数，不再把单帧背景噪点撑大的 snap_rect 混进 crop_rect
    crop_rect = list(rect)
    snap_rect = list(rect)
    scroll = _scroll_meta(members, W, H, rect) if moving else None
    return {
        "start": round(min(m["start"] for m in members), 3),
        "end": round(max(m["end"] for m in members), 3),
        "text": text,
        "rect": rect,
        "vertical": vertical,
        "lines": n_lines,
        "zone": _zone(rect, vertical),
        "score": round(sum(m["tr"].score() for m in members) / len(members), 3),
        "_snapshot": snap_path,
        "crop_rect": crop_rect,
        "snap_t": snap_t,
        "snap_rect": snap_rect,
        # 并进来的每块字各自的框和文字：旁边招牌上的字被并进来、后来清理掉时，框只算留下的那几块
        "pieces": [[round(m["rect"][0] / W, 4), round(m["rect"][1] / H, 4), round(m["rect"][2] / W, 4),
                    round(m["rect"][3] / H, 4), m["text"]] for m in members],
        **({"moving": True} if moving else {}),
        **({"scroll": scroll} if scroll else {}),
    }


def find_pieces(video, events, c, ocr_lang, cache_file, width=1280):
    """扫描时没记下每块字框的（旧版本扫描的）：在截图那一帧重新检测这条画面字，补出每块字的框和文字。
    只认中心落在原来框里的；结果存进 cache_file，下次直接用。返回 {画面字 id: pieces}。"""
    from ..core.store import load_json, save_json

    cache = load_json(cache_file, {})
    out, todo = {}, []
    for e in events:
        t = e.get("snap_t") if e.get("snap_t") is not None else (e["start"] + e["end"]) / 2
        key = [round(t, 3), e["rect"]]
        hit = cache.get(e["id"])
        if hit and hit["key"] == key:
            out[e["id"]] = hit["pieces"]
        else:
            todo.append((e, t, key))
    if not todo:
        return out
    t0 = time.time()
    tmp = os.path.join(os.path.dirname(cache_file), "piece_frames")
    frames = media.grab_frames(video, [t for _, t, _ in todo], tmp, width=width, exact=True)
    _, _, _, _, _, _engines = _init_scan_engines(dict(c, workers=1), ocr_lang, width, int(width * 9 / 16))
    eng = _engines[0]
    try:
        for n, (e, t, key) in enumerate(todo, 1):
            check_cancel()
            progress(n, len(todo), "重新量画面字的位置")
            img = _imread(str(frames[round(t, 3)])) if round(t, 3) in frames else None
            if img is None:
                continue
            H, W = img.shape[:2]
            x0, y0, x1, y1 = e["rect"]
            pad = 0.02
            X0, Y0 = max(0, int((x0 - pad) * W)), max(0, int((y0 - pad) * H))
            X1, Y1 = min(W, int((x1 + pad) * W)), min(H, int((y1 + pad) * H))
            pieces = []
            for d in _detect(eng, np.ascontiguousarray(img[Y0:Y1, X0:X1]), float(c["min_score"])):
                r = d["rect"]
                bx0, by0, bx1, by1 = (r[0] + X0) / W, (r[1] + Y0) / H, (r[2] + X0) / W, (r[3] + Y0) / H
                if x0 <= (bx0 + bx1) / 2 <= x1 and y0 <= (by0 + by1) / 2 <= y1:
                    pieces.append([round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4), d["text"]])
            out[e["id"]] = pieces
            cache[e["id"]] = {"key": key, "pieces": pieces}
    finally:
        eng = None
        _engines.clear()
        gc.collect()
        save_json(cache_file, cache)
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"重新量了 {len(todo)} 条画面字的位置（用时 {time.time() - t0:.0f}s）")
    return out


def _same_block(p, keep):
    """没进原文的这块字是不是和留下的字幕同一块：注音小字（紧贴在某行上面、左右不出那一行），
    或者大小差不多、上下紧挨着、左 / 中 / 右对齐的另一行（大模型漏翻的一行，画面上照样有）。
    旁边招牌上的字对不齐，不算。"""
    h = p[3] - p[1]
    for k in keep:
        kh = k[3] - k[1]
        gap = max(k[1] - p[3], p[1] - k[3])
        if h < 0.65 * kh and gap < 0.5 * kh and p[0] >= k[0] - 0.01 and p[2] <= k[2] + 0.01:
            return True
        aligned = min(abs(p[0] - k[0]), abs(p[2] - k[2]), abs((p[0] + p[2]) / 2 - (k[0] + k[2]) / 2)) < 0.03
        if 0.7 * kh < h < 1.4 * kh and gap < 0.6 * kh and aligned:
            return True
    return False


def tight_rect(pieces, text, final):
    """这条画面字（识别出的文字 text）里只留最终原文 final 里有的那几块字（再加上和它们同一块的注音、漏翻的行），
    返回外接框。长的先认领原文里的字，短的（招牌上的“わに”）不能再认领已经被认领的。
    留下的字凑不齐这条画面字用进原文的字（重新检测时漏了真字幕的一行）就返回 None，照旧用整个框。"""
    left, keep, got = norm(final), [], 0
    for p in sorted(pieces, key=lambda p: -len(norm(p[4]))):
        a = norm(p[4])
        if not a:
            continue
        blocks = [b for b in SequenceMatcher(None, a, left, autojunk=False).get_matching_blocks() if b.size >= min(2, len(a))]
        n = sum(b.size for b in blocks)
        if n >= 0.6 * len(a):
            keep.append(p)
            got += n
            for b in blocks:
                left = left[:b.b] + "\0" * b.size + left[b.b + b.size:]
    want = sum(b.size for b in SequenceMatcher(None, norm(text), norm(final), autojunk=False).get_matching_blocks()
               if b.size >= 2)
    if not keep or got < 0.85 * want:
        return None
    rest = [p for p in pieces if p not in keep]
    while True:
        add = [p for p in rest if _same_block(p, keep)]
        if not add:
            break
        keep += add
        rest = [p for p in rest if p not in add]
    return [min(p[0] for p in keep), min(p[1] for p in keep), max(p[2] for p in keep), max(p[3] for p in keep)]


# ---------------- 振假名 ----------------


def _lines_of(e):
    """一条画面字每一行的框和文字（横排从上到下，竖排从右到左）。字是按行均分框估的（旧结果没有每行的框）。"""
    lines = [l for l in (e.get("text_local") or e["text"]).split("\n") if l.strip()] or [e["text"]]
    x0, y0, x1, y1 = e["rect"]
    n = len(lines)
    if e.get("vertical"):
        w = (x1 - x0) / n
        return [((x1 - (i + 1) * w, y0, x1 - i * w, y1), t) for i, t in enumerate(lines)]
    h = (y1 - y0) / n
    return [((x0, y0 + i * h, x1, y0 + (i + 1) * h), t) for i, t in enumerate(lines)]


def _ruby_line(r, line, vertical, aspect):
    """注音 r（框）在不在这一行（框 line）的汉字上方（竖排是右边）：字高是这一行的 1/4～2/3，紧贴着，左右不出这一行。
    是的话返回离这一行的距离（越小越像），否则 None。"""
    i = 0 if vertical else 1                     # 字高的方向：横排 y，竖排 x
    j = 1 - i                                    # 沿着行的方向
    rh, lh = r[i + 2] - r[i], line[i + 2] - line[i]
    if not (0.25 * lh <= rh <= 0.7 * lh):
        return None
    gap = (r[0] - line[2]) if vertical else (line[1] - r[3])  # 竖排：注音在这一列右边
    r_mid = (r[0] + r[2]) / 2 if vertical else (r[1] + r[3]) / 2
    on_side = (r_mid > line[2]) if vertical else (r_mid < line[1])
    if not (-0.6 * rh <= gap <= 0.8 * rh and (gap >= -0.4 * rh or on_side)):
        return None
    # 沿着行的方向：注音的中心在这一行里，两头最多出去大约一个字
    lw = lh * (aspect if vertical else 1 / aspect)  # 一个字的宽度换成沿行方向的坐标
    c = (r[j] + r[j + 2]) / 2
    if not (line[j] <= c <= line[j + 2] and r[j] >= line[j] - lw and r[j + 2] <= line[j + 2] + lw):
        return None
    return abs(gap)


def _ruby_base(r, line, text, vertical, aspect):
    """注音下面是这一行的哪几个汉字：按字宽估注音中心落在第几个字（行可能左对齐、居中或右对齐，几种估法要指向同一串汉字），
    返回 (开始, 结束)（这一行文字里的位置）或 None（估不准）。"""
    from ..lang import ruby as kana

    j = 1 if vertical else 0
    lh = line[3 - j] - line[1 - j]
    cw = lh * (aspect if vertical else 1 / aspect)
    n = len(text)
    c = (r[j] + r[j + 2]) / 2
    span = line[j + 2] - line[j]
    used = min(span, n * cw)
    starts = {line[j], line[j] + (span - used) / 2, line[j + 2] - used}  # 左对齐 / 居中 / 右对齐
    runs = set()
    for s in starts:
        k = int((c - s) / max(1e-6, used / n))
        for x in (k, k - 1, k + 1):
            if 0 <= x < n and kana.is_kanji(text[x]):
                a = b = x
                while a > 0 and kana.is_kanji(text[a - 1]):
                    a -= 1
                while b + 1 < n and kana.is_kanji(text[b + 1]):
                    b += 1
                runs.add((a, b + 1))
                break
    return runs.pop() if len(runs) == 1 else None


def attach_ruby(events, pack, aspect=16 / 9):
    """振假名：汉字上方（竖排是右边）注音的小字。识别时它和下面的字高差太多，没并在一起，成了单独一条画面字；
    视觉复核看截图时又常把它当成单独一行写进下面那条（「わらづと / 藁苞」，还因此漏掉一行）。
    找出来以后：注音那条标上 ruby_of（下面那条的 id；融合时丢掉，不送去复核）；下面那条去掉复核写进来的注音行
    （去掉后比本地识别少了一截的，换回本地识别的字），框包住注音，记下读音 ruby：[{"base", "reading", "hint"}]，
    hint 是读音词典里没有、要告诉注音的读音（{"src", "reading"}），分词本来就读对了的为 None。
    只认语言包认可的注音（日语：全是假名）。返回新的列表，不改传进来的；对同样的输入结果一样。"""
    from ..lang import ruby as kana
    from ..llm.refine import truncated

    out = [dict(e) for e in events]
    for e in out:
        e.pop("ruby_of", None)
        e.pop("ruby", None)
    if not pack.is_furigana("あ"):
        return out
    by_start = sorted(out, key=lambda e: e["start"])
    for r in out:
        if r.get("moving") or not pack.is_furigana(r["text"].replace("\n", "")):
            continue
        best = None
        for b in by_start:
            if b["start"] >= r["end"]:
                break
            if b is r or b.get("moving") or bool(b.get("vertical")) != bool(r.get("vertical")) or b.get("ruby_of"):
                continue
            ov = min(r["end"], b["end"]) - max(r["start"], b["start"])
            if ov < 0.5 * (r["end"] - r["start"]) or pack.is_furigana(b["text"].replace("\n", "")):
                continue
            for li, (rect, text) in enumerate(_lines_of(b)):
                if not any(kana.is_kanji(ch) for ch in text):
                    continue
                d = _ruby_line(r["rect"], rect, r.get("vertical"), aspect)
                # 注音正下方得是汉字（招牌、手写字旁边的假名不算）
                at = _ruby_base(r["rect"], rect, text, r.get("vertical"), aspect) if d is not None else None
                if at and (best is None or d < best[0]):
                    best = (d, b, text, at)
        if best is None:
            continue
        _, b, text, at = best
        r["ruby_of"] = b["id"]
        reading = kana.to_hira(norm(r["text"]))
        b.setdefault("ruby", []).append({"base": text[at[0]:at[1]], "reading": reading,
                                         "hint": pack.furigana_hint(text, at[0], at[1], reading)})
        b["rect"] = [min(b["rect"][0], r["rect"][0]), min(b["rect"][1], r["rect"][1]),
                     max(b["rect"][2], r["rect"][2]), max(b["rect"][3], r["rect"][3])]
        # 复核写进来的注音行：本地识别没有这一行、文字就是这条注音
        local = {norm(l) for l in (b.get("text_local") or "").split("\n")}
        lines = b["text"].split("\n")
        keep = [l for l in lines if not (norm(l) == norm(r["text"]) and norm(l) not in local)]
        if len(keep) < len(lines):
            b["text"] = "\n".join(keep)
            if b.get("text_local") and truncated(b["text"], b["text_local"]):
                b["text"] = b["text_local"]
            b["lines"] = len([l for l in b["text"].split("\n") if l.strip()])
    return out
