"""连续滚动画面字（片尾横滚跑马灯 / 竖滚演职员表）专用视觉复核：
- filmstrip（方式 2B：连续抽帧时间序列）：按约 58% 画面重叠步长抽取原生帧序列供 VLM 结合运动去重转写，适应缓入缓出或变速滚动；
- slit（方式 3：Slit-scan 全景长条拼接）：自动测速校验匀速性后用原帧中心整块切片无缝拼成全景图，并在文字空白间隙智能折行/分页，
  单次请求完整读出全部署名并由像素坐标精确反推入画/出画时间（非匀速或镜头摇移街招自动回退常规单帧复核）。
"""
import os
import subprocess
import cv2
import numpy as np

from ..env import Cancelled, check_cancel, log
from ..textutil import norm


SLIT_X_SYSTEM = """你是影视节目片尾横向滚动字幕（跑马灯/演职员表）的校对员。这张图是将画面从右往左（或从左往右）匀速滚动的字幕条带无缝拼接后，在文字之间的空白间隙处折成从上到下若干条横带（Band 1, Band 2...）的全景图（每条上方的浅蓝色英文标尺不是字幕，请忽略）。
请按从上到下各 Band、每条 Band 内按滚动出场顺序，把每一组独立的职务/署名或信息块逐字忠实转写出来：
1. 分组：每一个独立职务组（一个职务及其对应的一到多位人名/机构名，如「声 松たか子」、「テーマ音楽… / 唄… 編曲…」、「資料提供 …」、「撮影 …」等）单独输出一条 item；同一组内上下多行用 " / " 分隔。
2. 逐字忠实：严格按原画面笔画转写（尤其注意人名形近字如「作/介」「澪/澄」「彰/章」「齋/斎」及浊点），保留职务与姓名间的空格，振假名不转写。
3. kind：判断是节目后期叠加的滚动字幕 "caption"，还是镜头摇过拍到的街边招牌等实物文字 "scene"。
4. bbox：该组文字在整张拼图上的外接框 [x0, y0, x1, y1]（0~1000 归一化，只包住该组文字本身，不含上方标尺）。
输出 JSON：{"items": [{"text": "...", "kind": "caption", "bbox": [x0, y0, x1, y1]}, ...]}"""

SLIT_Y_SYSTEM = """你是影视节目竖向滚动字幕（片尾演职员表）的校对员。给你将画面上下匀速滚动的字幕无缝拼接后、在行间空白处切分成的若干页全景竖图（按 Page 1, Page 2... 顺序阅读）。
请按页序及每页从上到下的出场顺序，把每一组独立的职务/署名块逐字忠实转写出来：
1. 分组：每一行或上下紧邻同属一个职务的署名组单独输出一条 item（同组多行用 " / " 分隔），不要把整页所有职务合成一条。
2. 逐字忠实：严格按原画面笔画转写人名与机构名，保留空格，振假名不转写。
3. kind：节目后期叠加字幕填 "caption"，实拍物体上的字填 "scene"。
4. page 与 bbox：page 填所在页号（从 1 开始），bbox 填在该页图上的外接框 [x0, y0, x1, y1]（0~1000 归一化）。
输出 JSON：{"items": [{"page": 1, "text": "...", "kind": "caption", "bbox": [x0, y0, x1, y1]}, ...]}"""

FILMSTRIP_X_SYSTEM = """你是影视节目横向滚动字幕（演职员表/跑马灯）的校对员。这张图是按固定时间步长连续抽取的滚动条带时间序列（Frame #01, Frame #02...，每条上方绿色小字标着帧号，同一组滚动文字会在相邻 2~3 帧中依次平移出现）。
请结合连续帧的运动平移过程去重，把整段出现过的每一组职务/署名或字幕块按出场顺序完整、不重复地转写出来：
1. 去重与完整性：同一组文字在相邻多帧重复出现时只输出 1 次，以它在画面中央显示最完整（左右均未被画面边缘截断）的那一帧为准；同组上下多行用 " / " 分隔。
2. 逐字忠实：严格照真实笔画转写人名与用字，振假名不转写。
3. kind：后期叠加在画面上的滚动字幕填 "caption"；镜头摇移拍到的招牌/包装等实物文字填 "scene"。
4. first_frame / last_frame：该组文字在序列中可见的最早与最晚 Frame 编号（从 1 开始的整数）。
输出 JSON：{"items": [{"text": "...", "kind": "caption", "first_frame": 1, "last_frame": 3}, ...]}"""

FILMSTRIP_Y_SYSTEM = """你是影视节目竖向滚动字幕（演职员表）的校对员。给你按固定时间步长连续抽取的若干帧画面（Frame #1, Frame #2...，同一组滚动文字会在相邻 2~3 帧中依次上下平移出现）。
请结合连续帧平移过程去重，把整段出现过的每一组职务/署名块按出场顺序完整、不重复地转写出来：
1. 同一组文字在相邻几帧重复出现时只输出 1 次，以未贴近上下边缘、显示最完整的那一帧为准；同组多行用 " / " 分隔。
2. 逐字忠实转写，振假名不转写。
3. kind：后期叠加滚动字幕填 "caption"，实拍物体文字填 "scene"。
4. first_frame / last_frame：该组文字可见的最早与最晚 Frame 编号（从 1 开始）。
输出 JSON：{"items": [{"text": "...", "kind": "caption", "first_frame": 1, "last_frame": 3}, ...]}"""


def _event_axis(e):
    sc = e.get("scroll")
    if isinstance(sc, dict) and sc.get("axis") in ("x", "y"):
        return sc["axis"]
    r = e["rect"]
    h = r[3] - r[1]
    if h <= 0.24 and (r[1] >= 0.70 or r[3] <= 0.28):
        return "x"
    return "y"


def find_scroll_clusters(events):
    """从 moving 事件中找出疑似连续滚动演职员表/跑马灯的聚类段：[(axis, band_01, t_start, t_end, [events])]。
    零星 1~2 条镜头晃动字不触发，至少 >=3 条连续同带移动且总跨度 >=4.5s 才送入测速校验。"""
    cands = [e for e in events if e.get("moving") and not e.get("prefiltered") and e.get("dropped") != "logo"]
    if len(cands) < 3:
        return []
    out = []
    for axis in ("x", "y"):
        ax_evs = sorted([e for e in cands if _event_axis(e) == axis], key=lambda e: e["start"])
        if len(ax_evs) < 3:
            continue
        used = [False] * len(ax_evs)
        for i, seed in enumerate(ax_evs):
            if used[i]:
                continue
            grp = [seed]
            used[i] = True
            b0 = seed["rect"][1] if axis == "x" else seed["rect"][0]
            b1 = seed["rect"][3] if axis == "x" else seed["rect"][2]
            t_end = seed["end"]
            for j in range(i + 1, len(ax_evs)):
                if used[j]:
                    continue
                o = ax_evs[j]
                if o["start"] > t_end + 2.8:
                    break
                ob0 = o["rect"][1] if axis == "x" else o["rect"][0]
                ob1 = o["rect"][3] if axis == "x" else o["rect"][2]
                nb0, nb1 = min(b0, ob0), max(b1, ob1)
                max_span = 0.26 if axis == "x" else 0.88
                ov = min(b1, ob1) - max(b0, ob0)
                min_s = max(1e-4, min(b1 - b0, ob1 - ob0))
                if (nb1 - nb0) <= max_span and ov >= (-0.35 * min_s if axis == "x" else 0.20 * min_s):
                    grp.append(o)
                    used[j] = True
                    b0, b1 = nb0, nb1
                    t_end = max(t_end, o["end"])
            min_cnt = 3 if axis == "x" else 4
            min_dur = 4.5 if axis == "x" else 5.5
            if len(grp) >= min_cnt and (t_end - grp[0]["start"]) >= min_dur:
                pad = 0.025 if axis == "x" else 0.04
                band = [round(max(0.0, b0 - pad), 4), round(min(1.0, b1 + pad), 4)]
                out.append((axis, band, grp[0]["start"], t_end, grp))
    out.sort(key=lambda c: c[2])
    return out


def _video_fps(video):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()
    return fps if 10.0 <= fps <= 120.0 else 0.0


def _decode_band(video, t0, dur, size, axis, band, frame_width, regions=()):
    """按原生帧率解码滚动条带 [t0, t0+dur]，返回 (frames_ndarray, fps_eff, scale_W, scale_H, crop_xywh)。"""
    W, H = size
    if axis == "x":
        sw = min(W, max(1920, min(2560, int(round(frame_width * 1.25)))))
    else:
        sw = min(W, max(1280, min(1920, int(frame_width))))
    sw -= sw % 2
    sh = int(round(sw * H / max(1, W)))
    sh -= sh % 2
    if axis == "x":
        cx0, cx1 = 0, sw
        cy0 = max(0, int(np.floor(band[0] * sh)) & ~1)
        cy1 = min(sh, int(np.ceil(band[1] * sh)) + (int(np.ceil(band[1] * sh)) % 2))
    else:
        cy0, cy1 = 0, sh
        cx0 = max(0, int(np.floor(band[0] * sw)) & ~1)
        cx1 = min(sw, int(np.ceil(band[1] * sw)) + (int(np.ceil(band[1] * sw)) % 2))
    cw, ch = max(16, cx1 - cx0), max(16, cy1 - cy0)
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{dur:.3f}", "-i", str(video),
        "-an", "-sn", "-vf", f"scale={sw}:{sh}:flags=bicubic,crop={cw}:{ch}:{cx0}:{cy0}",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = cw * ch * 3
    nf = len(raw) // frame_bytes
    if nf < 8:
        return None, 0.0, sw, sh, (cx0, cy0, cw, ch)
    frames = np.frombuffer(raw[:nf * frame_bytes], np.uint8).reshape(nf, ch, cw, 3).copy()
    # 涂黑排除区（台标/水印），防止静止台标干扰滚动测速或被拼成横线
    for g in regions or ():
        if not g.get("exclude"):
            continue
        r = g["rect"]
        gx0, gy0 = max(cx0, int(r[0] * sw)) - cx0, max(cy0, int(r[1] * sh)) - cy0
        gx1, gy1 = min(cx0 + cw, int(r[2] * sw)) - cx0, min(cy0 + ch, int(r[3] * sh)) - cy0
        if gx1 > gx0 and gy1 > gy0:
            frames[:, gy0:gy1, gx0:gx1] = 0
    native_fps = _video_fps(video)
    est_fps = nf / max(0.1, dur)
    fps_eff = native_fps if (native_fps > 0 and abs(native_fps - est_fps) / native_fps <= 0.08) else est_fps
    return frames, fps_eff, sw, sh, (cx0, cy0, cw, ch)


def estimate_velocity(frames, axis):
    """用形态学 Top-hat 提取亮笔画边缘并做相位相关测速。
    返回 (step_px_per_frame, direction_sign[-1|+1], rel_std, n_valid)；无稳定轴向运动返回 (0.0, -1, 1.0, 0)。"""
    nf, ch, cw, _ = frames.shape
    mx = min(60, cw // 8) if axis == "x" else min(20, cw // 10)
    my = min(10, ch // 10) if axis == "x" else min(50, ch // 8)
    ih, iw = ch - 2 * my, cw - 2 * mx
    if ih < 12 or iw < 32:
        return 0.0, -1, 1.0, 0
    hann = cv2.createHanningWindow((iw, ih), cv2.CV_32F)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    steps = []
    feature_pairs = []
    prev_f = None
    min_ink = max(120, int(ih * iw * 0.002))
    for i in range(nf):
        gray = cv2.cvtColor(frames[i, my:ch - my, mx:cw - mx], cv2.COLOR_BGR2GRAY)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        _, bw = cv2.threshold(tophat, 32, 255, cv2.THRESH_TOZERO)
        # 兼容深色字浅底背景：若亮笔画不足，尝试黑帽提取暗笔画
        if (bw > 0).sum() < min_ink:
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
            _, bw2 = cv2.threshold(blackhat, 32, 255, cv2.THRESH_TOZERO)
            if (bw2 > 0).sum() > (bw > 0).sum():
                bw = bw2
        cur_f = bw.astype(np.float32)
        if prev_f is not None and (cur_f > 0).sum() >= min_ink and (prev_f > 0).sum() >= min_ink:
            (dx, dy), resp = cv2.phaseCorrelate(prev_f, cur_f, hann)
            dom, orth = (abs(dx), abs(dy)) if axis == "x" else (abs(dy), abs(dx))
            if resp >= 0.12 and 0.8 <= dom <= 45.0 and orth <= max(2.5, 0.22 * dom):
                steps.append(dom)
                if len(feature_pairs) < 12:
                    feature_pairs.append((prev_f, cur_f))
        prev_f = cur_f
    if len(steps) < 8:
        return 0.0, -1, 1.0, len(steps)
    arr = np.array(steps, dtype=np.float64)
    med = float(np.median(arr))
    # 去极值算稳健标准差（容忍个别切镜帧噪点）
    inliers = arr[np.abs(arr - med) <= max(1.5, 0.30 * med)]
    if len(inliers) < max(6, int(0.6 * len(arr))):
        return med, -1, 1.0, len(steps)
    step = float(np.median(inliers))
    rel_std = float(np.std(inliers) / max(1e-6, step))
    # 用直接平移互相关零歧义判定滚动正负方向（-1 = 右→左 或 下→上；+1 = 左→右 或 上→下）
    s_px = max(1, int(round(step)))
    neg_score = pos_score = 0.0
    for pf, cf in feature_pairs:
        if axis == "x" and s_px < pf.shape[1]:
            neg_score += float((pf[:, s_px:] * cf[:, :-s_px]).sum())
            pos_score += float((pf[:, :-s_px] * cf[:, s_px:]).sum())
        elif axis == "y" and s_px < pf.shape[0]:
            neg_score += float((pf[s_px:, :] * cf[:-s_px, :]).sum())
            pos_score += float((pf[:-s_px, :] * cf[s_px:, :]).sum())
    direction = -1 if neg_score >= pos_score else 1
    return step, direction, rel_std, len(inliers)


def _ink_profile(pano, axis):
    """提取全景图沿滚动轴的文字笔画投影密度，用于在空白间隙处无损切分。"""
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, bw = cv2.threshold(tophat, 40, 255, cv2.THRESH_BINARY)
    if (bw > 0).sum() < 200:
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, bw = cv2.threshold(blackhat, 40, 255, cv2.THRESH_BINARY)
    if axis == "x":
        my = min(12, pano.shape[0] // 8)
        return (bw[my:pano.shape[0] - my, :] > 0).sum(axis=0)
    mx = min(20, pano.shape[1] // 10)
    return (bw[:, mx:pano.shape[1] - mx] > 0).sum(axis=1)


def _smart_cuts(ink, total_len, max_seg=2400, min_seg=950):
    nz = np.where(ink >= 3)[0]
    if len(nz) == 0:
        return [0, total_len]
    first = max(0, int(nz[0]) - 80)
    last = min(total_len, int(nz[-1]) + 80)
    cuts = [first]
    cur = first
    while cur + max_seg < last:
        best_pos, best_run, run_end = None, 0, None
        hi = min(last - 1, cur + max_seg)
        lo = min(hi - 1, cur + min_seg)
        for pos in range(hi, lo, -1):
            if ink[pos] == 0:
                if run_end is None:
                    run_end = pos
                rl = run_end - pos + 1
                if rl > best_run:
                    best_run, best_pos = rl, (pos + run_end) // 2
                if rl >= 90:
                    break
            else:
                run_end = None
        nxt = best_pos if (best_pos is not None and best_run >= 20) else (cur + max_seg)
        cuts.append(nxt)
        cur = nxt
    cuts.append(last)
    return cuts


def _stitch_slit_panorama(frames, axis, step, direction):
    """用原帧中心整像素切片（不做双线性插值模糊，保留原生笔画锐度）拼接全景图。
    若 direction == +1（左→右 或 上→下），先将时间轴反转按标准负向拼接，阅读顺序与物理排版保持一致。"""
    seq = frames if direction < 0 else frames[::-1]
    nf, ch, cw, _ = seq.shape
    if axis == "x":
        cx = cw // 2
        total_w = int(round(cx + (nf - 1) * step + (cw - cx)))
        pano = np.zeros((ch, total_w, 3), dtype=np.uint8)
        pano[:, :cx] = seq[0, :, :cx]
        end_c = total_w - (cw - cx)
        for col in range(cx, end_c):
            pos = (col - cx) / step
            fi = max(0, min(nf - 1, int(round(pos))))
            src_x = max(0, min(cw - 1, int(round(cx - (fi - pos) * step))))
            pano[:, col] = seq[fi, :, src_x]
        pano[:, end_c:] = seq[-1, :, cx:]
        return pano
    cy = ch // 2
    total_h = int(round(cy + (nf - 1) * step + (ch - cy)))
    pano = np.zeros((total_h, cw, 3), dtype=np.uint8)
    pano[:cy, :] = seq[0, :cy, :]
    end_r = total_h - (ch - cy)
    for row in range(cy, end_r):
        pos = (row - cy) / step
        fi = max(0, min(nf - 1, int(round(pos))))
        src_y = max(0, min(ch - 1, int(round(cy - (fi - pos) * step))))
        pano[row, :] = seq[fi, src_y, :]
    pano[end_r:, :] = seq[-1, cy:, :]
    return pano


def _pano_span_to_times(p0, p1, viewport_span, nf, step, direction, t0, fps_eff):
    """将全景图坐标区间 [p0, p1] 精确反推回视频画面上的 [入画时刻, 出画时刻]。"""
    if direction < 0:
        # 负向滚动（右→左 或 下→上）：左/上边缘 p0 进入画面右/下边界 (viewport_span - 1) 时入画，右/下边缘 p1 离开 0 时出画
        f_enter = (p0 - (viewport_span - 1)) / step
        f_exit = p1 / step
    else:
        # 正向滚动（左→右 或 上→下）：在反转帧序列 seq = frames[::-1] 中，右/下边缘 p1 先入画（对应 seq 较晚帧 -> 原序列较早帧）
        f_rev_exit = p1 / step
        f_rev_enter = (p0 - (viewport_span - 1)) / step
        f_enter = (nf - 1) - f_rev_exit
        f_exit = (nf - 1) - f_rev_enter
    t_in = round(max(0.0, t0 + f_enter / fps_eff), 3)
    t_out = round(max(t_in + 0.8, t0 + f_exit / fps_eff), 3)
    return t_in, t_out


def _run_slit_cluster(llm, frames, fps_eff, t0, axis, band, step, direction, out_dir, tag, workdir, base_id,
                      sw, sh, crop_xywh):
    from ..sources.ocr import _imwrite, _zone

    nf, ch, cw, _ = frames.shape
    pano = _stitch_slit_panorama(frames, axis, step, direction)
    ink = _ink_profile(pano, axis)
    total_len = pano.shape[1] if axis == "x" else pano.shape[0]
    cuts = _smart_cuts(ink, total_len, max_seg=(2400 if axis == "x" else 1800), min_seg=(950 if axis == "x" else 750))
    segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if (ink[cuts[i]:cuts[i + 1]] > 0).sum() >= 35]
    if not segs:
        return None

    events_out = []
    cx0, cy0, _, _ = crop_xywh
    if axis == "x":
        sheet_w = max(b - a for a, b in segs)
        banner_h = 32
        rows = []
        for idx, (a, b) in enumerate(segs):
            chunk = pano[:, a:b]
            if chunk.shape[1] < sheet_w:
                chunk = np.hstack([chunk, np.zeros((ch, sheet_w - chunk.shape[1], 3), dtype=np.uint8)])
            banner = np.full((banner_h, sheet_w, 3), 24, dtype=np.uint8)
            cv2.putText(banner, f"Band {idx + 1}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 230, 255), 1, cv2.LINE_AA)
            rows.extend([banner, chunk])
        sheet = np.vstack(rows)
        sheet_path = os.path.join(out_dir, f"slit_{tag}.jpg")
        if not _imwrite(sheet_path, sheet):
            return None
        SH, SW = sheet.shape[:2]
        band_total_h = banner_h + ch
        res = llm.chat_json(SLIT_X_SYSTEM, "请逐组转写这张横向滚动字幕全景图。",
                            images=[{"path": sheet_path, "label": "滚动字幕全景拼图", "detail": "high"}])
        raw_items = res.get("items") or []
        for it in raw_items:
            if not isinstance(it, dict) or it.get("kind") == "scene":
                continue
            txt = (it.get("text") or "").strip().replace(" / ", "\n")
            bb = it.get("bbox")
            if not norm(txt) or not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            bx0, by0, bx1, by1 = (max(0.0, min(1000.0, float(v))) for v in bb)
            if bx1 - bx0 < 3:
                continue
            ymid = ((by0 + by1) / 2.0 / 1000.0) * SH
            bi = max(0, min(len(segs) - 1, int(ymid // band_total_h)))
            seg_a, seg_b = segs[bi]
            px0 = max(seg_a, min(seg_b, seg_a + (bx0 / 1000.0) * SW))
            px1 = max(px0 + 8.0, min(seg_b, seg_a + (bx1 / 1000.0) * SW))
            t_in, t_out = _pano_span_to_times(px0, px1, cw, nf, step, direction, t0, fps_eff)
            # 在该组滚到画面正中时的归一化快照框，同时保存精确滚动元数据供 ASS \move 使用
            w_norm = round(min(0.96, max(0.06, (px1 - px0) / max(1, sw))), 4)
            ry0 = round(max(0.0, (cy0 + max(0.0, (ymid % band_total_h) - banner_h - ch * 0.35)) / max(1, sh)), 4)
            ry1 = round(min(1.0, max(ry0 + 0.04, band[1])), 4)
            rx0 = round(max(0.02, 0.5 - w_norm / 2), 4)
            rx1 = round(min(0.98, 0.5 + w_norm / 2), 4)
            rect = [rx0, band[0], rx1, band[1]]
            eid = f"{base_id}_s{len(events_out) + 1}"
            thumb = pano[:, max(0, int(px0) - 20):min(pano.shape[1], int(px1) + 20)]
            crop_rel = None
            if thumb.size > 0 and workdir:
                dst = os.path.join(workdir, "crops", f"{eid}.jpg")
                if _imwrite(dst, thumb):
                    crop_rel = os.path.relpath(dst, workdir).replace("\\", "/")
            events_out.append({
                "id": eid, "start": t_in, "end": t_out, "text": txt, "text_local": txt,
                "rect": rect, "crop_rect": list(rect), "snap_rect": list(rect), "snap_t": round((t_in + t_out) / 2, 3),
                "vertical": False, "lines": len([ln for ln in txt.split("\n") if ln.strip()]) or 1,
                "zone": _zone(rect, False), "score": 1.0, "kind": "caption", "moving": True,
                "pieces": [[*rect, txt]],
                "scroll": {"axis": "x", "dir": direction, "band": list(band), "w_norm": w_norm},
                **({"crop": crop_rel} if crop_rel else {}),
            })
        return events_out or None

    # 竖向滚动（axis == "y"）：按行间空白切成若干正立页图，逐页定位
    page_paths = []
    page_sizes = []
    for idx, (a, b) in enumerate(segs):
        page = pano[a:b, :]
        pp = os.path.join(out_dir, f"slit_{tag}_p{idx + 1}.jpg")
        if _imwrite(pp, page):
            page_paths.append({"path": pp, "label": f"Page {idx + 1}", "detail": "high"})
            page_sizes.append((a, b, page.shape[1], page.shape[0]))
    if not page_paths:
        return None
    res = llm.chat_json(SLIT_Y_SYSTEM, f"共 {len(page_paths)} 页竖向滚动字幕全景图，请按顺序逐组转写。", images=page_paths)
    for it in res.get("items") or []:
        if not isinstance(it, dict) or it.get("kind") == "scene":
            continue
        txt = (it.get("text") or "").strip().replace(" / ", "\n")
        bb = it.get("bbox")
        if not norm(txt) or not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        pno = max(1, min(len(page_sizes), int(it.get("page") or 1))) - 1
        seg_a, seg_b, pw, ph = page_sizes[pno]
        bx0, by0, bx1, by1 = (max(0.0, min(1000.0, float(v))) for v in bb)
        if by1 - by0 < 3:
            continue
        py0 = max(seg_a, min(seg_b, seg_a + (by0 / 1000.0) * ph))
        py1 = max(py0 + 8.0, min(seg_b, seg_a + (by1 / 1000.0) * ph))
        t_in, t_out = _pano_span_to_times(py0, py1, ch, nf, step, direction, t0, fps_eff)
        h_norm = round(min(0.85, max(0.04, (py1 - py0) / max(1, sh))), 4)
        rx0 = round(max(0.0, (cx0 + (bx0 / 1000.0) * pw) / max(1, sw)), 4)
        rx1 = round(min(1.0, (cx0 + (bx1 / 1000.0) * pw) / max(1, sw)), 4)
        ry0 = round(max(0.02, 0.5 - h_norm / 2), 4)
        ry1 = round(min(0.98, 0.5 + h_norm / 2), 4)
        rect = [rx0, ry0, max(rx0 + 0.04, rx1), ry1]
        eid = f"{base_id}_s{len(events_out) + 1}"
        thumb = pano[max(0, int(py0) - 16):min(pano.shape[0], int(py1) + 16), :]
        crop_rel = None
        if thumb.size > 0 and workdir:
            dst = os.path.join(workdir, "crops", f"{eid}.jpg")
            if _imwrite(dst, thumb):
                crop_rel = os.path.relpath(dst, workdir).replace("\\", "/")
        events_out.append({
            "id": eid, "start": t_in, "end": t_out, "text": txt, "text_local": txt,
            "rect": rect, "crop_rect": list(rect), "snap_rect": list(rect), "snap_t": round((t_in + t_out) / 2, 3),
            "vertical": False, "lines": len([ln for ln in txt.split("\n") if ln.strip()]) or 1,
            "zone": _zone(rect, False), "score": 1.0, "kind": "caption", "moving": True,
            "pieces": [[*rect, txt]],
            "scroll": {"axis": "y", "dir": direction, "band": [rx0, max(rx0 + 0.04, rx1)], "h_norm": h_norm},
            **({"crop": crop_rel} if crop_rel else {}),
        })
    return events_out or None


def _run_filmstrip_cluster(llm, frames, fps_eff, t0, axis, band, step, direction, out_dir, tag, workdir, base_id,
                           cluster_evs):
    """方式 2B：连续抽帧时间序列复核（原生帧无拼接，适应变速滚动）。"""
    from ..sources.ocr import _imwrite, _zone
    from ..textutil import sim

    nf, ch, cw, _ = frames.shape
    viewport_span = cw if axis == "x" else ch
    v_px_s = max(60.0, step * fps_eff) if step > 0 else viewport_span / 4.5
    step_s = max(0.8, min(2.4, 0.42 * viewport_span / v_px_s))
    step_f = max(1, int(round(step_s * fps_eff)))
    idxs = list(range(0, nf, step_f))
    if idxs[-1] < nf - 1 and (nf - 1 - idxs[-1]) > step_f // 3:
        idxs.append(nf - 1)
    if len(idxs) < 2:
        return None

    # 分批（横带最多 14 帧一张序列图；竖向全屏最多 8 帧一组多图）防止超长片尾单图过高
    chunk_sz = 14 if axis == "x" else 8
    raw_collected = []
    for ci in range(0, len(idxs), chunk_sz - 1):
        sub_idxs = idxs[ci:ci + chunk_sz]
        if len(sub_idxs) < 2 and ci > 0:
            break
        if axis == "x":
            rows = []
            for k, fi in enumerate(sub_idxs):
                fno = ci + k + 1
                banner = np.full((28, cw, 3), 28, dtype=np.uint8)
                cv2.putText(banner, f"Frame #{fno:02d}", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 255, 200), 1, cv2.LINE_AA)
                rows.extend([banner, frames[fi]])
            sheet = np.vstack(rows)
            sp = os.path.join(out_dir, f"film_{tag}_{ci}.jpg")
            if not _imwrite(sp, sheet):
                continue
            res = llm.chat_json(
                FILMSTRIP_X_SYSTEM,
                f"本图包含 Frame #{ci + 1:02d} ~ Frame #{ci + len(sub_idxs):02d}，请结合平移去重并完整转写。",
                images=[{"path": sp, "label": "连续抽帧序列", "detail": "high"}],
            )
        else:
            ims = []
            for k, fi in enumerate(sub_idxs):
                fno = ci + k + 1
                fp = os.path.join(out_dir, f"film_{tag}_f{fno}.jpg")
                if _imwrite(fp, frames[fi]):
                    ims.append({"path": fp, "label": f"Frame #{fno}", "detail": "high"})
            if not ims:
                continue
            res = llm.chat_json(
                FILMSTRIP_Y_SYSTEM,
                f"共 {len(ims)} 帧连续画面（Frame #{ci + 1} ~ Frame #{ci + len(sub_idxs)}），请结合平移去重并完整转写。",
                images=ims,
            )
        for it in res.get("items") or []:
            if isinstance(it, dict) and it.get("kind") != "scene" and norm(it.get("text") or ""):
                raw_collected.append(it)

    if not raw_collected:
        return None

    # 跨分批接缝去重，并结合本地轨迹锚定更准的起止时间
    deduped = []
    for it in raw_collected:
        txt = (it.get("text") or "").strip().replace(" / ", "\n")
        f0 = max(1, min(len(idxs), int(it.get("first_frame") or 1)))
        f1 = max(f0, min(len(idxs), int(it.get("last_frame") or f0)))
        if deduped and norm(deduped[-1][0]) == norm(txt) and f0 <= deduped[-1][2] + 1:
            deduped[-1] = (deduped[-1][0], min(deduped[-1][1], f0), max(deduped[-1][2], f1))
        else:
            deduped.append((txt, f0, f1))

    cross_dur = round(viewport_span / max(60.0, v_px_s), 2)
    events_out = []
    for txt, f0, f1 in deduped:
        t_s = t0 + idxs[f0 - 1] / fps_eff
        t_e = t0 + idxs[f1 - 1] / fps_eff
        # 优先与本地已追踪到的对应文字轨迹对齐精确入画/出画时间，否则按跨屏速度补齐首尾余量
        matched_local = [
            e for e in cluster_evs
            if e["end"] >= t_s - step_s and e["start"] <= t_e + step_s and sim(txt, e.get("text") or "") >= 72
        ]
        if matched_local:
            t_in = round(min(e["start"] for e in matched_local), 3)
            t_out = round(max(t_in + max(1.5, cross_dur * 0.8), max(e["end"] for e in matched_local)), 3)
        else:
            t_in = round(max(0.0, t_s - 0.35 * step_s), 3)
            t_out = round(max(t_in + cross_dur, t_e + 0.35 * step_s), 3)
        rect = [0.20, band[0], 0.80, band[1]] if axis == "x" else [band[0], 0.35, band[1], 0.65]
        eid = f"{base_id}_s{len(events_out) + 1}"
        mid_fi = idxs[(f0 - 1 + f1 - 1) // 2]
        crop_rel = None
        if workdir:
            dst = os.path.join(workdir, "crops", f"{eid}.jpg")
            if _imwrite(dst, frames[mid_fi]):
                crop_rel = os.path.relpath(dst, workdir).replace("\\", "/")
        scroll_meta = (
            {"axis": "x", "dir": direction, "band": list(band), "w_norm": 0.28}
            if axis == "x"
            else {"axis": "y", "dir": direction, "band": list(band), "h_norm": 0.12}
        )
        events_out.append({
            "id": eid, "start": t_in, "end": t_out, "text": txt, "text_local": txt,
            "rect": rect, "crop_rect": list(rect), "snap_rect": list(rect), "snap_t": round((t_in + t_out) / 2, 3),
            "vertical": False, "lines": len([ln for ln in txt.split("\n") if ln.strip()]) or 1,
            "zone": _zone(rect, False), "score": 1.0, "kind": "caption", "moving": True,
            "pieces": [[*rect, txt]], "scroll": scroll_meta,
            **({"crop": crop_rel} if crop_rel else {}),
        })
    return events_out or None


def refine_scrolling_clusters(llm, events, todo, cfg, workdir, video, size, read_dir):
    """在常规单帧整帧复核前，对检出的连续滚动字幕段按 cfg.ocr.refine_scroll（filmstrip / slit）做专项复核。
    成功复核的滚动段直接替换为干净去重后的滚动事件列表，返回 (已接管的原事件 id 集合, 新生成的滚动事件列表)。"""
    from .client import FatalLLMError

    mode = getattr(cfg.ocr, "refine_scroll", "single")
    if mode not in ("filmstrip", "slit"):
        return set(), []
    clusters = find_scroll_clusters(todo)
    if not clusters:
        return set(), []

    regions = [g.model_dump() for g in cfg.ocr.regions]
    frame_width = cfg.ocr.refine_frame_width if cfg.ocr.refine_frame_width >= 1024 else 1920
    taken_ids, new_events = set(), []

    for ci, (axis, band, t_c0, t_c1, grp) in enumerate(clusters):
        check_cancel()
        t0 = max(0.0, t_c0 - 0.8)
        dur = min(180.0, (t_c1 - t0) + 1.0)
        try:
            frames, fps_eff, sw, sh, crop_xywh = _decode_band(video, t0, dur, size, axis, band, frame_width, regions=regions)
        except Exception as ex:
            log(f"  滚动字幕段 {t_c0:.1f}–{t_c1:.1f}s 解码失败（{ex}），回退常规单帧复核")
            continue
        if frames is None:
            continue
        step, direction, rel_std, n_valid = estimate_velocity(frames, axis)
        if mode == "slit":
            if n_valid < 10 or step < 0.9 or rel_std > 0.18:
                log(f"  移动文字段 {t_c0:.1f}–{t_c1:.1f}s 非匀速滚动（有效样本 {n_valid}，速度抖动 {rel_std:.2f}），跳过全景拼接并保持常规复核")
                continue
        else:
            if n_valid < 6 or step < 0.7:
                continue

        mode_lbl = "全景长条拼接" if mode == "slit" else "连续抽帧序列"
        dir_lbl = ("右→左" if direction < 0 else "左→右") if axis == "x" else ("下→上" if direction < 0 else "上→下")
        log(f"  检测到连续滚动字幕段（{t_c0:.1f}–{t_c1:.1f}s，{dir_lbl}，{step * fps_eff:.0f}px/s，原本地 {len(grp)} 条）→ 采用{mode_lbl}复核")
        try:
            if mode == "slit":
                got = _run_slit_cluster(
                    llm, frames, fps_eff, t0, axis, band, step, direction,
                    read_dir, f"c{ci}", workdir, grp[0]["id"], sw, sh, crop_xywh,
                )
            else:
                got = _run_filmstrip_cluster(
                    llm, frames, fps_eff, t0, axis, band, step, direction,
                    read_dir, f"c{ci}", workdir, grp[0]["id"], grp,
                )
        except (Cancelled, FatalLLMError):
            raise
        except Exception as ex:
            log(f"  滚动字幕段 {t_c0:.1f}–{t_c1:.1f}s {mode_lbl}复核失败（{ex}），回退常规单帧复核")
            continue

        if got:
            taken_ids.update(e["id"] for e in grp)
            new_events.extend(got)
            log(f"  滚动字幕段复核完成：{len(grp)} 条碎片整理为 {len(got)} 组完整滚动字幕")

    return taken_ids, new_events
