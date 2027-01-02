"""输出 ASS。

- 图层按方案顺序从上到下叠在一条字幕里（整块底边对齐），每层用自己的样式。
- 带注音的字幕逐块定位（libass 不支持 ruby）：底字和注音用同一个中心 x，注音一定在底字正上方。
- 台词只在真的会撞上原画面硬字幕（或已放好的说明译文）时才往上让。
- 说明类画面字的译文贴在原文旁边；原文竖排、译文是中文 / 日文的也竖排（一个字一个事件，各自定位）。
"""
import hashlib
import json
import re

from . import fonts


def ts(t):
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


_PUA = re.compile(r"[\uE000-\uF8FF]+")
GAIJI_FONT = "NyaSubAribGaiji"


def esc(text, gaiji=None, restore_font=""):
    raw = text or ""
    if not gaiji:
        clean = _PUA.sub("", raw)
        return clean.replace("{", "｛").replace("}", "｝").replace("\r", "").replace("\\N", "\n").replace("\n", "\\N")
    out, buf = [], []
    for ch in raw:
        cp = ord(ch)
        if 0xE000 <= cp <= 0xF8FF:
            if cp in gaiji:
                buf.append(ch)
            continue
        if buf:
            out.append(f"{{\\fn{GAIJI_FONT}}}{''.join(buf)}{{\\fn{restore_font}}}")
            buf.clear()
        out.append(ch.replace("{", "｛").replace("}", "｝"))
    if buf:
        out.append(f"{{\\fn{GAIJI_FONT}}}{''.join(buf)}{{\\fn{restore_font}}}")
    return "".join(out).replace("\r", "").replace("\\N", "\n").replace("\n", "\\N")


def color(hex_rgb, alpha=0):
    """#RRGGBB → ASS 的 &HAABBGGRR。"""
    h = hex_rgb.lstrip("#")
    if len(h) != 6:
        return hex_rgb  # 已经是 ASS 格式
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def style_line(name, st, align=2, margin_v=46):
    # 底色框：BorderStyle 3，框的颜色用 OutlineColour，Outline 是框的留边（这时没有描边）
    box = getattr(st, "box", False)
    edge = color(st.box_color, round((1 - max(0.0, min(1.0, st.box_opacity))) * 255)) if box else color(st.outline_color)
    return (f"Style: {name},{st.font},{st.size:g},{color(st.color)},&H000000FF,{edge},&H80000000,"
            f"{-1 if st.bold else 0},{-1 if st.italic else 0},0,0,100,100,{getattr(st, 'spacing', 0):g},0,"
            f"{3 if box else 1},{st.outline:g},{st.shadow:g},{align},40,40,{margin_v},1")


def header(play_x, play_y, styles: dict, info_styles=()):
    lines = ["[Script Info]", "; 由 NyaSubFusion 生成", "ScriptType: v4.00+", f"PlayResX: {play_x}",
             f"PlayResY: {play_y}", "WrapStyle: 2", "ScaledBorderAndShadow: yes", "YCbCr Matrix: TV.709", "",
             "[V4+ Styles]",
             "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
             "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
             "Alignment, MarginL, MarginR, MarginV, Encoding"]
    for name, st in styles.items():
        lines.append(style_line(name, st, align=8 if name in info_styles else 2))
    lines += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    return "\n".join(lines)


def is_vertical(rect, aspect):
    return (rect[3] - rect[1]) > (rect[2] - rect[0]) * aspect * 1.5


def info_pos(rect, vertical, px, py):
    """说明文字的译文放在原文旁边，不盖住原文。返回 (an, x, y)。"""
    x0, y0, x1, y1 = rect
    gap = 10
    if vertical:  # 竖排的人名条一般打在人旁边的空处，人在里侧（靠画面中间）：译文放外侧（靠画面边），外侧太窄才放里侧
        right = (7, int(x1 * px) + gap, int(y0 * py))
        left = (9, int(x0 * px) - gap, int(y0 * py))
        if (x0 + x1) / 2 > 0.5:
            return right if 1 - x1 > 0.18 else left
        return left if x0 > 0.18 else right
    cx = (x0 + x1) / 2
    below = (y0 + y1) / 2 < 0.5
    if cx < 0.33:
        an, x = (7 if below else 1), int(x0 * px)
    elif cx > 0.67:
        an, x = (9 if below else 3), int(x1 * px)
    else:
        an, x = (8 if below else 2), int(cx * px)
    y = int(y1 * py) + gap if below else int(y0 * py) - gap
    return an, x, y


def _info_spot(it, vertical, w, h, px, py, boxes):
    """说明译文放哪：先试贴着原文（near），再试原文的另一侧，最后放画面顶部 / 底部正中。
    选第一个不出画面、也不压住同一时间其他画面字（含已经放好的说明译文）的位置。
    标题卡这种大字常常只识别出一部分框，只看自己的框会压到没识别全的字上。返回 (an, x, y, 左, 上)。
    竖排的：外侧（靠画面边）> 竖条下面 > 里侧（靠画面中间，多半是人）。"""
    x0, y0, x1, y1 = it["rect"]
    first = info_pos(it["rect"], vertical, px, py)
    if vertical:
        # 围绕原竖条中心垂直对称居中（无论译文略矮还是略高于原竖条，视觉中心均与原竖条对齐），
        # 超出上下画布安全区时再顺势回退钳制，避免底部越界被迫飞到画面顶部正中
        ref_y0, ref_h = y0 * py, (y1 - y0) * py
        by = int(max(12.0, min(py - h - 12.0, ref_y0 + (ref_h - h) / 2)))
        # 方向一致性优先（与横排规则对称）：贴边竖排（外侧空余 <= 18%）统一优先放里侧，避免同组 1 列/2 列左右来回跳；
        # 偏中竖排（外侧空余 > 18%）统一优先放外侧（避开画面中间人物）；默认侧撞到其他框时再退选另一侧。
        left_c = (9, int(x0 * px) - 10, by)
        right_c = (7, int(x1 * px) + 10, by)
        on_right = (x0 + x1) / 2 > 0.5
        outer_tight = ((1 - x1) <= 0.18) if on_right else (x0 <= 0.18)
        if on_right:
            first, second = (left_c, right_c) if outer_tight else (right_c, left_c)
        else:
            first, second = (right_c, left_c) if outer_tight else (left_c, right_c)
        # 同侧被同时间、同高度的另一条说明译文占住时（如并排的「作词 / 作曲」两列），沿该侧顺延排在它旁边，不飞到画面顶部正中
        same_band = [b for b in boxes
                     if _overlaps_t(it, b)
                     and b["top"] < by + h and b["bottom"] > by]
        left_slides, right_slides = [], []
        lx = int(x0 * px) - 10
        for _ in range(4):
            hit = [b for b in same_band if b["x1"] > lx - w and b["x0"] < lx]
            if not hit:
                break
            lx = int(min(b["x0"] for b in hit)) - 12
            if lx - w >= 8:
                left_slides.append((9, lx, by))
        rx = int(x1 * px) + 10
        for _ in range(4):
            hit = [b for b in same_band if b["x0"] < rx + w and b["x1"] > rx]
            if not hit:
                break
            rx = int(max(b["x1"] for b in hit)) + 12
            if rx + w <= px - 8:
                right_slides.append((7, rx, by))
        below_c = (8, int((x0 + x1) / 2 * px), int(y1 * py) + 10)
        if outer_tight:
            # 贴边竖排（如右侧并排的「作词 / 作曲」）：优先沿里侧顺延排在同侧相邻译文旁，不挤进狭小外侧边缝导致左右来回跳
            inward_slides, outward_slides = (left_slides, right_slides) if on_right else (right_slides, left_slides)
            cands = [first] + inward_slides + [second, below_c] + outward_slides
        else:
            cands = [first, second, below_c] + (left_slides + right_slides if on_right else right_slides + left_slides)
    else:  # 另一侧：原文在下半就放到原文下面，反之放上面
        cands = [first]
        an, x, _ = first
        flip = {1: 7, 2: 8, 3: 9, 7: 1, 8: 2, 9: 3}[an]
        cands.append((flip, x, int(y1 * py) + 10 if flip in (7, 8, 9) else int(y0 * py) - 10))
        # 上下都没地方（上面是标题卡的另一行、下面到画面边了）：放在原文右边 / 左边，和原文一样高
        cy = int((y0 + y1) / 2 * py)
        cands += [(4, int(x1 * px) + 12, cy), (6, int(x0 * px) - 12, cy)]
    cands += [(8, px // 2, 24), (2, px // 2, py - 24)]

    def rect_of(an, x, y):
        bx0 = x if an % 3 == 1 else x - w / 2 if an % 3 == 2 else x - w
        bx0 = max(8, min(px - w - 8, bx0))  # 不出画面左右
        by0 = y - h if an <= 3 else y - h / 2 if an <= 6 else y
        return bx0, by0

    def clear(bx0, by0):
        if by0 < 0 or by0 + h > py:
            return False
        # 不压在自己的原文上（挪进画面时可能被推回到原文上；竖排的框不在 boxes 里）
        if x0 * px < bx0 + w and bx0 < x1 * px and y0 * py < by0 + h and by0 < y1 * py:
            return False
        for b in boxes:
            if not _overlaps_t(it, b):
                continue
            if b["x1"] <= bx0 or b["x0"] >= bx0 + w or b["bottom"] <= by0 or b["top"] >= by0 + h:
                continue
            return False
        return True

    for an, x, y in cands:
        bx0, by0 = rect_of(an, x, y)
        if clear(bx0, by0):
            # 左右被挪进画面时，锚点跟着换算
            x = bx0 if an % 3 == 1 else bx0 + w / 2 if an % 3 == 2 else bx0 + w
            return an, int(x), y, bx0, by0
    an, x, y = first
    bx0, by0 = rect_of(an, x, y)
    return an, int(bx0 if an % 3 == 1 else bx0 + w / 2 if an % 3 == 2 else bx0 + w), y, bx0, by0


# 竖排说明译文：标点换成竖排的写法
_VFORMS = str.maketrans({"（": "︵", "）": "︶", "(": "︵", ")": "︶", "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄",
                         "“": "﹁", "”": "﹂", "‘": "﹃", "’": "﹄", "【": "︻", "】": "︼", "《": "︽", "》": "︾",
                         "〈": "︿", "〉": "﹀", "…": "︙", "—": "︱", "ー": "︱", "－": "︱", "-": "︱",
                         "～": "︴", "〜": "︴", "：": "︓", ":": "︓"})
VERTICAL_LANGS = ("zh", "ja")   # 能竖排的译文语言
_ROW, _COL = 1.08, 1.30         # 竖排：每个字占的高度、每列占的宽度（字体实际方块字高 em = size * em_scale 的倍数）


def _vsteps(st):
    """按字体实际方块高度 em = size * em_scale 计算竖排行/列步进（同时兼容样式 spacing 微调）。
    ASS 字号对应 WinAscent + WinDescent，直接乘原始字号会让雅黑/思源/苹方等字体字距虚宽 30%~45%。"""
    em_px = max(8.0, st.size * fonts.metrics(st.font).em_scale)
    spacing = float(getattr(st, "spacing", 0) or 0)
    row_step = max(em_px * 0.95, em_px * _ROW + spacing)
    col_step = em_px * _COL
    return row_step, col_step


def _trim_blanks(cells):
    lo, hi = 0, len(cells)
    while lo < hi and not cells[lo]:
        lo += 1
    while hi > lo and not cells[hi - 1]:
        hi -= 1
    return cells[lo:hi]


def _pack_vertical_parts(parts, n, max_rows):
    """把按空格分开的片段放进 n 列（同列内片段之间补一个空格占位），每列不超过 max_rows；
    优先让最高列尽量矮、各列长度尽量均衡。放不下返回 None。"""
    m = len(parts)
    if m < n:
        return None
    lens = [len(p) for p in parts]
    avg = (sum(lens) + m - n) / n
    memo = {}

    def solve(i, k):
        if (i, k) in memo:
            return memo[(i, k)]
        if k == 1:
            h = sum(lens[i:m]) + (m - i - 1)
            res = ((h, (h - avg) ** 2), [parts[i:m]]) if h <= max_rows else None
            memo[(i, k)] = res
            return res
        best = None
        for j in range(i + 1, m - k + 2):
            h = sum(lens[i:j]) + (j - i - 1)
            if h > max_rows:
                break
            sub = solve(j, k - 1)
            if sub is None:
                continue
            cost = (max(h, sub[0][0]), (h - avg) ** 2 + sub[0][1])
            if best is None or cost < best[0]:
                best = (cost, [parts[i:j]] + sub[1])
        memo[(i, k)] = best
        return best

    ans = solve(0, n)
    if ans is None:
        return None
    cols = []
    for group in ans[1]:
        col = []
        for idx, p in enumerate(group):
            if idx:
                col.append("")
            col += p
        cols.append(col)
    return cols


def vertical_columns(text, max_rows, prefer_cols=1):
    """说明译文竖排：按换行分列（“店主\\n杉山淑子” → 两列）；同一行里的空格保留为同列内的竖向间距（“水都 新潟” → 一列，中间空一格），
    以下两种情况优先在空格处拆成多列（尽量各列均衡，不留首尾空格）：
    1) 单列超过 max_rows 放不下；
    2) 原文明确为多列（prefer_cols >= 2），译文未打换行但含空格分段（如“鲜血直流的赤足上 黑土飞扬”对应 2 列原歌词）。
    标点换成竖排的写法，一两位的数字 / 字母放在一格里（纵中横），更长的一个一格。返回 [[每格的字]]，第一列在最右边。"""
    max_rows = max(1, int(max_rows))
    raw_lines = [ln for ln in (text or "").replace("\\N", "\n").split("\n") if ln.strip()]
    want_split = prefer_cols >= 2 and len(raw_lines) == 1
    cols = []
    for line in raw_lines:
        cells = []
        for run in re.findall(r"[ \t　]+|[0-9A-Za-z]+|[^ \t　0-9A-Za-z]", line.strip()):
            if run[0].isspace():
                cells.append("")
            elif run[0].isascii() and run[0].isalnum():
                cells += [run] if len(run) <= 2 else list(run)
            else:
                cells.append(run.translate(_VFORMS))
        cells = _trim_blanks(cells)
        if not cells:
            continue
        parts = []
        cur = []
        for c in cells:
            if c:
                cur.append(c)
            elif cur:
                parts.append(cur)
                cur = []
        if cur:
            parts.append(cur)
        if want_split and len(parts) >= 2:
            target_n = max(-(-len(cells) // max_rows), min(int(prefer_cols), len(parts)))
            packed = _pack_vertical_parts(parts, target_n, max_rows)
            if packed:
                cols += packed
                continue
        if len(cells) <= max_rows:
            cols.append(cells)
            continue
        n = -(-len(cells) // max_rows)  # 放不下时拆成几列，各列尽量均衡（不剩下一两个字单独一列）
        packed = _pack_vertical_parts(parts, n, max_rows) if len(parts) >= n else None
        if packed:
            cols += packed
        else:
            per = -(-len(cells) // n)
            cols += [_trim_blanks(cells[k:k + per]) for k in range(0, len(cells), per)]
    return [c for c in cols if c]


def _vertical(it, st, px, py, aspect=16 / 9):
    """竖排译文的列和大小：
    - 字距与列距按字体实际方块高度 em = size * em_scale 计算（不同字体/字号视觉松紧度一致）；
    - 支持单条 style_override.max_rows 手动指定单列最大字数（最高优先级，不强制按原文列数拆列）；
    - 未手动指定时，相对原竖条高度适度放宽（不限制死原高度、也不放任拉成通天单列）；
      若原文明确为多列（orig_cols >= 2）且译文未打换行但含空格分段，优先按原文列数折列。
    返回 (列, 宽, 高, row_step, col_step)。"""
    ov = it.get("style_override") if isinstance(it.get("style_override"), dict) else {}
    row_step, col_step = _vsteps(st)
    canvas_rows = max(3, int((py - 40) / row_step))
    safe_rows = max(3, min(canvas_rows, int((py * 0.80) / row_step)))
    manual_rows = ov.get("max_rows")
    is_manual = isinstance(manual_rows, (int, float)) and int(manual_rows) >= 1
    if is_manual:
        rows = min(int(manual_rows), max(3, int((py - 24) / row_step)))
    else:
        ref = it.get("rect") or it.get("near")
        if ref and is_vertical(ref, aspect):
            ref_rows = max(3, round((ref[3] - ref[1]) * py / row_step))
            if it.get("placement") == "near" and not it.get("telop_bound"):
                rows = min(safe_rows, max(ref_rows + 1, round(ref_rows * 1.15)))
            else:
                rows = min(safe_rows, max(ref_rows + 2, round(ref_rows * 1.25)))
        else:
            rows = max(3, int((py * 0.72) / row_step))
    text = it.get("text") or "\n".join("\n".join(plain(l) for l in lines) for _, _, lines in it["layers"])
    prefer_cols = 1 if is_manual else max(1, int(it.get("orig_cols") or 1))
    cols = vertical_columns(text, rows, prefer_cols=prefer_cols)
    return cols, len(cols) * col_step, max((len(c) for c in cols), default=0) * row_step, row_step, col_step


def _vchars(cols, bx0, by0, w, row_step, col_step, valign="start"):
    """每个字的中心位置：[[x, y, 字]]，第一列在最右边；空字符串占位不输出，只留出列内间距。
    valign：竖排多列的列内垂直对齐（start=顶对齐 / center=垂直居中 / end=底对齐）。"""
    max_rows = max((len(c) for c in cols), default=0)
    out = []
    for i, col in enumerate(cols):
        pad = max_rows - len(col)
        y_off = 0.0 if valign == "start" else (pad * row_step / 2.0 if valign == "center" else pad * row_step)
        cx = round(bx0 + w - col_step * (i + 0.5))
        for j, ch in enumerate(col):
            if ch:
                out.append([cx, round(by0 + y_off + row_step * (j + 0.5)), ch])
    return out


def _apply_text_align(an, x, y, bx0, w, text_align):
    """保持字幕块水平范围 [bx0, bx0+w] 不变，套用独立的横排文字对齐（start=左 / center=中 / end=右）。"""
    if text_align not in ("start", "center", "end"):
        return an, round(x), round(y)
    row_base = 6 if an >= 7 else (3 if an >= 4 else 0)
    col = 1 if text_align == "start" else (2 if text_align == "center" else 3)
    nx = bx0 if col == 1 else (bx0 + w / 2 if col == 2 else bx0 + w)
    return row_base + col, round(nx), round(y)


def _dock_pos(an, w, h, px, py, margin_h=46, margin_v=46):
    """按 ASS 九宫格锚点 an（1-3 底部左/中/右，4-6 中部，7-9 顶部左/中/右）计算停靠坐标 (x, y, bx0, by0)。"""
    col = (an - 1) % 3
    if col == 0:
        x, bx0 = margin_h, margin_h
    elif col == 1:
        x, bx0 = px / 2, px / 2 - w / 2
    else:
        x, bx0 = px - margin_h, px - margin_h - w
    if an >= 7:
        y, by0 = margin_v, margin_v
    elif an >= 4:
        y, by0 = py / 2, py / 2 - h / 2
    else:
        y, by0 = py - margin_v, py - margin_v - h
    return x, y, bx0, by0


_HARDSUB_OVERLAP_TH = 0.2   # 原画面硬字幕（OCR 淡出尾影）：重叠 >200ms 才避让
_SUB_OVERLAP_TH = 0.02      # 已排中文字幕之间：重叠 >20ms（2 厘秒，ASS 可见帧级）即错层避让，杜绝同像素字压字


def _box(start, end, x0, x1, top, bottom, tall=False, min_ov=_HARDSUB_OVERLAP_TH, zone=False):
    return {"start": start, "end": end, "x0": x0, "x1": x1, "top": top, "bottom": bottom,
            "tall": tall, "min_ov": min_ov, "zone": zone}


def avoid_margin(item, boxes, base, x0, x1, height, py):
    """只在真的会撞上时才把台词往上推：时间重叠、左右重叠、上下也重叠（跳过高瘦竖排框，防顶上天）。"""
    m = base
    for _ in range(3):  # 推上去之后可能又碰到上面的框
        top, bottom = py - m - height, py - m
        moved = False
        for b in boxes:
            if b.get("tall"):
                continue
            if not _overlaps_t(item, b):
                continue
            if b["x1"] < x0 - 20 or b["x0"] > x1 + 20:
                continue
            if b["top"] >= bottom or b["bottom"] <= top:
                continue
            m = max(m, int(py - b["top"]) + 12)
            moved = True
        if not moved:
            break
    return m


def slide_x(item, boxes, base, w, height, px, py):
    """台词只是左右擦到一块画面字（右下角的人名条）时，原高度往左 / 右挪开，比整块推到画面中间好。
    返回挪到的中心 x；挪得太远（超过画面宽的 1/5）、出画面、挪了还撞的返回 None。"""
    top, bottom = py - base - height, py - base
    hits = [b for b in boxes if _overlaps_t(item, b)
            and b["top"] < bottom and b["bottom"] > top]
    if not hits:
        return None
    cands = sorted([min(b["x0"] for b in hits) - 24 - w / 2, max(b["x1"] for b in hits) + 24 + w / 2],
                   key=lambda c: abs(c - px / 2))
    for cx in cands:
        x0, x1 = cx - w / 2, cx + w / 2
        if abs(cx - px / 2) > px / 5 or x0 < px * 0.03 or x1 > px * 0.97:
            continue
        if all(b["x1"] < x0 - 20 or b["x0"] > x1 + 20 for b in hits):
            return cx
    return None


def _dock_stack(an, w, h, px, py, boxes, item, margin_h=46, margin_v=46):
    """九宫格停靠定位 + 同停靠区时间重叠时自动纵向顺延叠放（顶部/中部往下叠，底部往上叠）。
    遇到高瘦/竖排画面字（tall=True）时，避免把顶部/底部停靠字幕整块踢飞到画面另一端：
    先尝试沿画面内侧横向避让，放不下时跳过该 tall 障碍不再纵向越界顺延。"""
    x, y, bx0, by0 = _dock_pos(an, w, h, px, py, margin_h=margin_h, margin_v=margin_v)
    col = (an - 1) % 3
    for _ in range(6):
        hits = [
            b for b in boxes
            if _overlaps_t(item, b)
            and b["x1"] > bx0 and b["x0"] < bx0 + w
            and b["bottom"] > by0 and b["top"] < by0 + h
        ]
        if not hits:
            break
        tall_hits = [b for b in hits if b.get("tall")]
        normal_hits = [b for b in hits if not b.get("tall")]
        if tall_hits and not normal_hits:
            # 仅撞到竖排/高瘦侧边硬字幕：顶/底左停靠尝试右移避开，顶/底右停靠尝试左移避开，绝不纵向跨屏踢飞
            if col == 0:
                nbx0 = max(b["x1"] for b in tall_hits) + 12
                if nbx0 + w <= px - 8 and nbx0 > bx0 + 0.5:
                    bx0, x = nbx0, nbx0
                    continue
            elif col == 2:
                nbx0 = min(b["x0"] for b in tall_hits) - 12 - w
                if nbx0 >= 8 and nbx0 < bx0 - 0.5:
                    bx0, x = nbx0, nbx0 + w
                    continue
            break
        use_hits = normal_hits or hits
        if an <= 3:
            nby0 = max(8.0, min(b["top"] for b in use_hits) - 10 - h)
            if abs(nby0 - by0) < 0.5:
                break
            by0 = nby0
            y = by0 + h
        else:
            nby0 = min(py - h - 8.0, max(b["bottom"] for b in use_hits) + 10)
            if an >= 7 and nby0 > py * 0.45 and tall_hits:
                break
            if abs(nby0 - by0) < 0.5:
                break
            by0 = nby0
            y = by0 if an >= 7 else by0 + h / 2
    return x, y, bx0, by0


def _overlaps_t(a, b, th=None):
    limit = b.get("min_ov", _HARDSUB_OVERLAP_TH) if th is None else th
    return min(a["end"], b["end"]) - max(a["start"], b["start"]) > limit


def _hits_boxes(boxes, item, bx0, by0, w, h, pad_x=0, pad_y=0):
    return [
        b for b in boxes
        if _overlaps_t(item, b)
        and b["x1"] > bx0 - pad_x and b["x0"] < bx0 + w + pad_x
        and b["bottom"] > by0 - pad_y and b["top"] < by0 + h + pad_y
    ]


def _col_align(an, text_align):
    if text_align == "start":
        return 1
    if text_align == "center":
        return 2
    if text_align == "end":
        return 3
    return ((an - 1) % 3) + 1


def _row_rects(rows, bx0, by0, w, col_align=2):
    """按水平对齐方式（1=左 / 2=中 / 3=右）展开多行字幕每一行的真实矩形 [(rx0, ry0, rw, rh)]。"""
    if not rows or len(rows) <= 1:
        h = sum(r["height"] for r in rows) if rows else 0
        return [(bx0, by0, w, h)]
    out, y = [], by0
    for r in rows:
        rw, rh = r["width"] + 12, r["height"]
        rx0 = bx0 if col_align == 1 else (bx0 + w - rw if col_align == 3 else bx0 + (w - rw) / 2)
        out.append((rx0, y, rw, rh))
        y += rh
    return out


def _hits_rows(boxes, item, rows, bx0, by0, w, h, col_align=2, pad_x=0, pad_y=0):
    """按多行字幕每行的真实宽度做碰撞检测（单行退化为整块检测），避免短行左右空白误撞旁边人名条。"""
    if not rows or len(rows) <= 1:
        return _hits_boxes(boxes, item, bx0, by0, w, h, pad_x=pad_x, pad_y=pad_y)
    hits, seen = [], set()
    for rx0, ry0, rw, rh in _row_rects(rows, bx0, by0, w, col_align):
        for b in _hits_boxes(boxes, item, rx0, ry0, rw, rh, pad_x=pad_x, pad_y=pad_y):
            bid = id(b)
            if bid not in seen:
                seen.add(bid)
                hits.append(b)
    return hits


def _clamp_box(bx0, by0, w, h, px, py, pad=8):
    return max(pad, min(px - w - pad, bx0)), max(pad, min(py - h - pad, by0))


def _slot_near(it, ref_rect, vertical, w, h, px, py, boxes, bottom_spans, is_telop=False, rows=None):
    """2D 自由槽位排布（画面附着层：info 说明 & telop 硬字幕台词）：
    - 竖排沿用 _info_spot 并强制画布安全钳制；
    - 横排 telop（硬字幕台词）：优先紧贴自己硬字幕正上方（居中硬字幕保持画面正中防晃动），其次同高度左右微挪避让角落人名条，再试下方/上方；
    - 横排 info（说明字）：综合评估下、上、右、左四个紧贴槽位，碰撞时先尝试不离原字锚点的同高度微横移，再在局部邻域顺延 1~2 层，最后才兜底 AN8/AN2。"""
    x0, y0, x1, y1 = ref_rect
    rx0, ry0, rx1, ry1 = x0 * px, y0 * py, x1 * px, y1 * py
    rcx, rcy = (rx0 + rx1) / 2, (ry0 + ry1) / 2
    # 1) 手动避让区（如角落地图）内自带的说明标签仍贴在原字旁，不被外层地图避让区踢走；
    # 2) 与当前 ref_rect 同位置的上一句/下一句硬字幕淡出/淡入短尾影（<=0.5s，且自身是原画面硬字幕而非已排中文字幕）
    #    不应把整条 5~7 秒的译文平推出一大截空隙。
    def _is_fading_same_spot_hardsub(b):
        if b.get("zone") or b.get("min_ov", _HARDSUB_OVERLAP_TH) < _HARDSUB_OVERLAP_TH:
            return False
        if not (b["x1"] > rx0 and b["x0"] < rx1 and b["bottom"] > ry0 and b["top"] < ry1):
            return False
        ov = min(it["end"], b["end"]) - max(it["start"], b["start"])
        if not (0 < ov <= 0.5):
            return False
        return (b["start"] < it["start"] - 0.3 and b["end"] < it["end"] - 0.3) or (
            b["start"] > it["start"] + 0.3 and b["end"] > it["end"] + 0.3
        )

    boxes = [
        b for b in boxes
        if not (b.get("zone") and b["x0"] <= rcx <= b["x1"] and b["top"] <= rcy <= b["bottom"])
        and not _is_fading_same_spot_hardsub(b)
    ]
    if vertical:
        an, x, y, bx0, by0 = _info_spot(dict(it, rect=ref_rect), True, w, h, px, py, boxes)
        bx0, by0 = _clamp_box(bx0, by0, w, h, px, py)
        return an, int(round(bx0)), int(round(by0)), bx0, by0
    gap = 10
    ta = it.get("text_align")
    row_pad_x = 12 if (rows and len(rows) > 1) else 0

    def valid(bx0, by0, an=2):
        if by0 < 8 or by0 + h > py - 8 or bx0 < 8 or bx0 + w > px - 8:
            return False
        if rx0 < bx0 + w and bx0 < rx1 and ry0 < by0 + h and by0 < ry1:
            return False
        return not _hits_rows(boxes, it, rows, bx0, by0, w, h, col_align=_col_align(an, ta), pad_x=row_pad_x)

    over_b = [bs for bs in bottom_spans if min(it["end"], bs[1]) - max(it["start"], bs[0]) > 0.2]
    has_bottom_cue = bool(over_b)
    bottom_band_top = py - 46 - max((bs[2] for bs in over_b), default=110)

    if is_telop and abs((x0 + x1) / 2 - 0.5) < 0.10:
        cx_pref, an_top, an_bot = px / 2, 2, 8
    else:
        cx_n = (x0 + x1) / 2
        if cx_n < 0.33:
            cx_pref, an_top, an_bot = rx0, 1, 7
        elif cx_n > 0.67:
            cx_pref, an_top, an_bot = rx1, 3, 9
        else:
            cx_pref, an_top, an_bot = rcx, 2, 8

    cands = []

    def add_cand(pen, an, x, y):
        bx0 = x if an % 3 == 1 else x - w / 2 if an % 3 == 2 else x - w
        by0 = y - h if an <= 3 else y - h / 2 if an <= 6 else y
        bx0, by0 = _clamp_box(bx0, by0, w, h, px, py)
        if not valid(bx0, by0, an):
            return False
        extra = 0.0
        if not is_telop and has_bottom_cue and by0 + h > bottom_band_top - 8:
            if bx0 + w > px * 0.25 and bx0 < px * 0.75:
                extra += 80.0
        dist_from_ref = abs((by0 + h / 2) - rcy)
        cands.append((pen + extra + dist_from_ref * 0.05, an, bx0, by0))
        return True

    if is_telop:
        # 上半屏硬字幕优先贴下方，下半屏硬字幕优先贴正上方
        if rcy < py * 0.5:
            add_cand(0, an_bot, cx_pref, ry1 + gap)
            add_cand(25, an_top, cx_pref, ry0 - gap)
        else:
            add_cand(0, an_top, cx_pref, ry0 - gap)
            top_hits = _hits_rows(boxes, it, rows, cx_pref - w / 2, ry0 - gap - h, w, h,
                                  col_align=_col_align(an_top, ta), pad_x=row_pad_x)
            if top_hits:
                for sx in (max(b["x1"] for b in top_hits) + 16 + w / 2, min(b["x0"] for b in top_hits) - 16 - w / 2):
                    if abs(sx - px / 2) <= px * 0.25:
                        add_cand(20 + abs(sx - cx_pref) * 0.1, 2, sx, ry0 - gap)
            add_cand(25, an_bot, cx_pref, ry1 + gap)
        if not cands:
            cur_y = ry0 - gap
            for _ in range(4):
                hs = _hits_rows(boxes, it, rows, cx_pref - w / 2, cur_y - h, w, h,
                                col_align=_col_align(an_top, ta), pad_x=row_pad_x)
                if not hs:
                    add_cand(50, an_top, cx_pref, cur_y)
                    break
                cur_y = min(b["top"] for b in hs) - gap
    else:
        # 视觉一致性优先：上半屏说明字统一默认放下方，下半屏统一默认放上方；
        # 仅当（1）默认侧撞到其他框或越界，或（2）下半屏窄框本身侵入同时间底部台词区、放上方会叠成三层高塔时，才优先放侧边
        if rcy < py * 0.5:
            below_pen, above_pen, side_pen = 5, 30, 25
        else:
            three_tier = (
                has_bottom_cue
                and (x1 - x0) < 0.35
                and rx1 > px * 0.25 and rx0 < px * 0.75
                and ry1 > bottom_band_top - 12
                and (ry0 - gap - h) < py - 240
            )
            above_pen, below_pen, side_pen = 5, 25, (4 if three_tier else 20)
        add_cand(above_pen, an_top, cx_pref, ry0 - gap)
        add_cand(below_pen, an_bot, cx_pref, ry1 + gap)
        # 局部梯度 1：上方/下方紧贴仅发生小幅横向擦碰时，在不脱离原字水平覆盖范围的前提下同高度微横移
        for base_pen, an_try, y_try in ((above_pen, an_top, ry0 - gap), (below_pen, an_bot, ry1 + gap)):
            bx_def = cx_pref if an_try % 3 == 1 else (cx_pref - w / 2 if an_try % 3 == 2 else cx_pref - w)
            by_def = (y_try - h) if an_try <= 3 else y_try
            bx_def, by_def = _clamp_box(bx_def, by_def, w, h, px, py)
            hits = _hits_rows(boxes, it, rows, bx_def, by_def, w, h, col_align=_col_align(an_try, ta), pad_x=row_pad_x)
            if hits:
                for nbx in (min(b["x0"] for b in hits) - 12 - w, max(b["x1"] for b in hits) + 12):
                    nbx_c, _ = _clamp_box(nbx, by_def, w, h, px, py)
                    if nbx_c + w > rx0 + 16 and nbx_c < rx1 - 16:
                        nx = nbx_c if an_try % 3 == 1 else (nbx_c + w / 2 if an_try % 3 == 2 else nbx_c + w)
                        add_cand(base_pen + 12 + abs(nbx_c - bx_def) * 0.1, an_try, nx, y_try)
        add_cand(side_pen, 4, rx1 + 12, rcy)
        add_cand(side_pen, 6, rx0 - 12, rcy)
        # 局部梯度 2：四边与微横移均受阻时，沿远离画面边缘的方向在局部邻域顺延 1~2 层（不侵入画面中部人脸带）
        if not cands:
            orig_in_mid = py * 0.25 <= rcy <= py * 0.65
            step_up = rcy >= py * 0.5
            an_step = an_top if step_up else an_bot
            bx_step = cx_pref if an_step % 3 == 1 else (cx_pref - w / 2 if an_step % 3 == 2 else cx_pref - w)
            bx_step, _ = _clamp_box(bx_step, 8, w, h, px, py)
            cur_y = (ry0 - gap) if step_up else (ry1 + gap)
            for _ in range(2):
                by_try = (cur_y - h) if step_up else cur_y
                hs = _hits_rows(boxes, it, rows, bx_step, by_try, w, h, col_align=_col_align(an_step, ta), pad_x=row_pad_x)
                if not hs:
                    if abs(by_try - ry0) <= py * 0.25 and (orig_in_mid or by_try + h <= py * 0.25 or by_try >= py * 0.65):
                        add_cand(70, an_step, cx_pref, cur_y)
                    break
                cur_y = (min(b["top"] for b in hs) - gap) if step_up else (max(b["bottom"] for b in hs) + gap)
        add_cand(150, 8, px / 2, 24)
        add_cand(160, 2, px / 2, py - 24)

    if cands:
        cands.sort(key=lambda c: c[0])
        _, an, bx0, by0 = cands[0]
    else:
        an = an_top if rcy >= py * 0.5 else an_bot
        bx0 = cx_pref if an % 3 == 1 else cx_pref - w / 2 if an % 3 == 2 else cx_pref - w
        by0 = (ry0 - gap - h) if an <= 3 else (ry1 + gap)
        bx0, by0 = _clamp_box(bx0, by0, w, h, px, py)
    x = bx0 if an % 3 == 1 else bx0 + w / 2 if an % 3 == 2 else bx0 + w
    y = by0 + h if an <= 3 else by0 + h / 2 if an <= 6 else by0
    return an, int(round(x)), int(round(y)), bx0, by0


def _slot_bottom(it, w, h, px, py, boxes, base=46, rows=None, allow_shift_x=True, prefer_side=0):
    """2D 自由槽位排布（纯声道底部台词）：
    A. 默认底边 (mv=base)
    B. 障碍物下方空槽（微沉贴底 mv in [12..base]，充分利用画面字下方空位而不是盲目翻越）
    C. 底部同高度左右微挪（|dx| <= 0.24*px；大跨度侧移成本高于温和居中上抬，但低于多句并发堆塔，
       既防止单句/顺序句随意飞角落，又保留 3~4 句并发时向左右展开不叠高塔的能力）
    D. 障碍物之间或离底边最近的上方空槽（可搭配轻微左右微挪）
    返回 (an, x_or_None, y_or_None, mv, bx0, by0, used_fallback)。"""
    cx0 = px / 2
    bx0_def = cx0 - w / 2
    by0_def = py - base - h
    col_a = _col_align(2, it.get("text_align"))
    if not _hits_rows(boxes, it, rows, bx0_def, by0_def, w, h, col_align=col_a, pad_x=16, pad_y=0):
        return 2, None, None, base, bx0_def, by0_def, False

    cands = []

    def try_slot(bx0, by0, cost, explicit_x=False):
        if by0 < 12 or by0 + h > py - 12 or bx0 < 16 or bx0 + w > px - 16:
            return False
        if _hits_rows(boxes, it, rows, bx0, by0, w, h, col_align=col_a, pad_x=16, pad_y=0):
            return False
        mv = int(round(py - (by0 + h)))
        x = int(round(bx0 + w / 2)) if explicit_x else None
        y = int(round(by0 + h)) if explicit_x else None
        cands.append((cost, 2, x, y, mv, bx0, by0))
        return True

    def _side_cost(dx, cx_cand, hit_list, mv_try, lift=0.0, mid_pen=0.0):
        has_tall = any(b.get("tall") for b in hit_list)
        if not has_tall and dx > px * 0.14:
            base_c = 35.0 + dx * 0.65
        else:
            base_c = 25.0 + dx * 0.35
        side = -1 if cx_cand < cx0 else 1
        side_bonus = -20.0 if (prefer_side and side == prefer_side) else (20.0 if prefer_side else 0.0)
        return base_c + side_bonus + lift * 1.0 + max(0.0, base - mv_try) * 0.6 + mid_pen

    conc = [b for b in boxes if _overlaps_t(it, b)]

    # B. 障碍物下方空位（微沉贴底）
    colliding_def = [b for b in conc if b["x1"] > bx0_def - 16 and b["x0"] < bx0_def + w + 16
                     and b["bottom"] > by0_def and b["top"] < by0_def + h]
    if colliding_def:
        max_bot = max(b["bottom"] for b in colliding_def)
        for gap_y in (10, 6):
            by0_sink = max_bot + gap_y
            if by0_sink + h <= py - 12:
                mv_sink = py - (by0_sink + h)
                if try_slot(bx0_def, by0_sink, cost=15 + (base - mv_sink) * 0.6, explicit_x=False):
                    break

    def _shift_cx_cands(obs, by0_try, gap=20):
        row_boxes = _row_rects(rows, 0.0, by0_try, w, col_a)
        lefts, rights = [], []
        for rx_rel, ry0, rw, rh in row_boxes:
            for b in obs:
                if b["bottom"] > ry0 and b["top"] < ry0 + rh:
                    lefts.append(b["x0"] - gap - rx_rel - rw)
                    rights.append(b["x1"] + gap - rx_rel)
        cands_bx = []
        if lefts:
            cands_bx.append(min(lefts))
        if rights:
            cands_bx.append(max(rights))
        for bx_full in (min(b["x0"] for b in obs) - gap - w, max(b["x1"] for b in obs) + gap):
            if all(abs(bx_full - x) > 0.5 for x in cands_bx):
                cands_bx.append(bx_full)
        return [bx + w / 2 for bx in cands_bx]

    # C. 底部左右微挪
    if allow_shift_x:
        for mv_try in (base, 20):
            by0_try = py - mv_try - h
            band_hits = [b for b in conc if b["bottom"] > by0_try and b["top"] < by0_try + h]
            center_hits = _hits_rows(band_hits, it, rows, bx0_def, by0_try, w, h, col_align=col_a, pad_x=16, pad_y=0)
            if not center_hits:
                try_slot(bx0_def, by0_try, cost=(base - mv_try) * 0.6, explicit_x=False)
                continue
            for cx_cand in _shift_cx_cands(center_hits, by0_try, gap=20):
                dx = abs(cx_cand - cx0)
                if dx <= px * 0.24:
                    try_slot(cx_cand - w / 2, by0_try,
                             cost=_side_cost(dx, cx_cand, center_hits, mv_try), explicit_x=True)

    # D. 障碍物之间 / 离底边最近的上方空槽（跳过高瘦/竖排障碍物，不为了侧边竖条把台词踢上天）
    non_tall = [b for b in conc if not b.get("tall")]
    cand_tops = sorted({b["top"] - 10 - h for b in non_tall} | {b["bottom"] + 10 for b in non_tall}, reverse=True)
    for by0_try in cand_tops:
        if by0_try < 12 or by0_try + h > py - 12:
            continue
        mv_try = py - (by0_try + h)
        lift = max(0, mv_try - base)
        mid_pen = 180 if by0_try < py * 0.45 else (60 if by0_try < py * 0.60 else 0)
        if try_slot(bx0_def, by0_try, cost=40 + lift * 1.0 + mid_pen, explicit_x=False):
            continue
        if allow_shift_x:
            band_hs = [b for b in conc if b["bottom"] > by0_try and b["top"] < by0_try + h]
            hs = _hits_rows(band_hs, it, rows, bx0_def, by0_try, w, h, col_align=col_a, pad_x=16, pad_y=0)
            if hs:
                for cx_cand in _shift_cx_cands(hs, by0_try, gap=20):
                    dx = abs(cx_cand - cx0)
                    if dx <= px * 0.22:
                        try_slot(cx_cand - w / 2, by0_try,
                                 cost=20 + _side_cost(dx, cx_cand, hs, mv_try, lift=lift, mid_pen=mid_pen),
                                 explicit_x=True)

    # E. 顶部安全边兜底（仅当底部障碍 + 多轨滚动字幕堆得过高，迫使居中上抬侵入中屏人脸带 by0 < 0.45*py 时胜出）
    try_slot(bx0_def, float(base), cost=465.0, explicit_x=False)

    if cands:
        cands.sort(key=lambda c: c[0])
        _, an, x, y, mv, bx0, by0 = cands[0]
        return an, x, y, mv, bx0, by0, False
    # 满屏无任何空槽时（例如从底滚到顶的全屏演职员表）：回退至默认底边，避免乱跳或撞顶边
    return 2, None, None, base, bx0_def, by0_def, True


def _place_bottom_queue(queue, px, py, boxes, margin_v, placed):
    """批量排布纯声道底部台词，引入顺序序列一致性：
    - 真正同时出现的并发台词（如 2~4 人同时说话）各自自由 2D 排布（左右展开防堆高塔）；
    - 避让同一批静态画面障碍的顺序连续句（特别是同一条字幕拆出的多屏、或间隔 <=1.5s 的前后两句），
      若逐条独立排布会导致“忽侧忽上”或“忽左忽右”跳动，优先统一居中上抬（在舒适高度内），否则统一保持同侧。"""
    if not queue:
        return

    def _emit(entry, res):
        it, kind, placement, ass_layer, rows, ruby, w, h = entry
        an_b, x_b, y_b, mv, bx0, by0, _ = res
        if x_b is not None:
            an_b, x_b, y_b = _apply_text_align(an_b, x_b, y_b, bx0, w, it.get("text_align"))
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": mv, "rows": rows, "ruby": ruby, "an": an_b, "x": x_b, "y": y_b})
        elif it.get("text_align") and it.get("text_align") != "center":
            an_b, x_b, y_b = _apply_text_align(2, px / 2, py - mv, px / 2 - w / 2, w, it.get("text_align"))
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": mv, "rows": rows, "ruby": ruby, "an": an_b, "x": x_b, "y": y_b})
        else:
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": mv, "rows": rows, "ruby": ruby})
        boxes.append(_box(it["start"], it["end"], bx0, bx0 + w, by0, by0 + h, min_ov=_SUB_OVERLAP_TH))

    def _def_obs(entry):
        it, _, _, _, rows, _, w, h = entry
        col_a = _col_align(2, it.get("text_align"))
        return {id(b) for b in _hits_rows(boxes, it, rows, px / 2 - w / 2, py - margin_v - h, w, h,
                                          col_align=col_a, pad_x=16, pad_y=0)}

    # 预判每条底部台词是否与其他底部台词并发（时间重叠 > 0.05s）
    n = len(queue)
    is_conc = [False] * n
    for i in range(n):
        ti = queue[i][0]
        for j in range(i + 1, n):
            tj = queue[j][0]
            if tj["start"] >= ti["end"] - 0.05:
                break
            is_conc[i] = is_conc[j] = True

    def_hits = [_def_obs(e) for e in queue]
    i = 0
    while i < n:
        if is_conc[i] or not def_hits[i]:
            e = queue[i]
            res = _slot_bottom(e[0], e[6], e[7], px, py, boxes, base=margin_v, rows=e[4])
            _emit(e, res)
            i += 1
            continue
        # 收集避让同一静态障碍的顺序非并发链（相邻间隔 <= 1.5s 或同一 cue 拆出的多屏）
        j = i + 1
        while j < n and not is_conc[j] and def_hits[j]:
            prev_it, cur_it = queue[j - 1][0], queue[j][0]
            gap = cur_it["start"] - prev_it["end"]
            same_cue = bool(prev_it.get("cue") and prev_it.get("cue") == cur_it.get("cue"))
            if (gap <= 1.5 or same_cue) and (def_hits[j - 1] & def_hits[j]):
                j += 1
            else:
                break
        chain = queue[i:j]
        i = j
        if len(chain) == 1:
            e = chain[0]
            res = _slot_bottom(e[0], e[6], e[7], px, py, boxes, base=margin_v, rows=e[4])
            _emit(e, res)
            continue

        # 独立求解该顺序链，检查是否出现“忽侧忽上”、“左右来回跳”或“同句跨屏忽顶忽底”
        indep = [_slot_bottom(e[0], e[6], e[7], px, py, boxes, base=margin_v, rows=e[4]) for e in chain]
        h_modes = [0 if r[1] is None else (-1 if r[1] < px / 2 else 1) for r in indep]
        v_modes = [1 if r[5] < py * 0.25 else 0 for r in indep]
        chosen = indep
        if len(set(v_modes)) > 1:
            # 同一顺序链中部分屏因底部高障碍跳到了顶部安全边、另一部分留在中下部：优先整链统一停靠顶部安全边保持视线稳定
            top_chain = []
            for e in chain:
                it_c, _, _, _, rows_c, _, w_c, h_c = e
                bx_t, by_t = px / 2 - w_c / 2, float(margin_v)
                col_a = _col_align(2, it_c.get("text_align"))
                if not _hits_rows(boxes, it_c, rows_c, bx_t, by_t, w_c, h_c, col_align=col_a, pad_x=16, pad_y=0):
                    top_chain.append((2, None, None, int(round(py - (by_t + h_c))), bx_t, by_t, False))
            if len(top_chain) == len(chain):
                chosen = top_chain
        elif len(set(h_modes)) > 1:
            # 1) 优先尝试整链统一居中上抬（每条均无回退碰撞且不侵入中屏人脸带 by0 >= 0.45*py）
            centered = [_slot_bottom(e[0], e[6], e[7], px, py, boxes, base=margin_v, rows=e[4], allow_shift_x=False)
                        for e in chain]
            if all((not r[6]) and r[5] >= py * 0.45 for r in centered):
                chosen = centered
            else:
                # 2) 无法统一居中上抬时（例如高框/角落地图），尝试统一保持同一侧，避免左右来回跳
                side_opts = []
                for side in (-1, 1):
                    cand = [_slot_bottom(e[0], e[6], e[7], px, py, boxes, base=margin_v, rows=e[4], prefer_side=side)
                            for e in chain]
                    c_modes = [0 if r[1] is None else (-1 if r[1] < px / 2 else 1) for r in cand]
                    if all(not r[6]) and len(set(c_modes)) < len(set(h_modes)):
                        side_opts.append((len(set(c_modes)), sum(abs((r[1] or px / 2) - px / 2) for r in cand), cand))
                if side_opts:
                    side_opts.sort(key=lambda x: (x[0], x[1]))
                    chosen = side_opts[0][2]
        for e, res in zip(chain, chosen):
            _emit(e, res)


_STYLE_OV_KEYS = ("size_scale", "color", "outline", "shadow", "box", "box_color", "box_opacity", "font")


def _derive_item_styles(items, styles: dict, used: dict, fallback: str):
    """把单条 style_override 派生为临时 StyleCfg 注册到 used，不污染全局样式表。
    导出 ASS 与浏览器预览自动共享同一套派生样式（含字号缩放、颜色、描边、底色框、字体）。"""
    out = []
    for it in items:
        ov = it.get("style_override") if isinstance(it.get("style_override"), dict) else None
        vis = {k: ov[k] for k in _STYLE_OV_KEYS if ov and ov.get(k) is not None} if ov else {}
        if not vis:
            for ly, _, _ in it["layers"]:
                used[ly.style] = styles.get(ly.style) or styles.get(fallback) or next(iter(styles.values()))
            out.append(it)
            continue
        new_layers = []
        sig = hashlib.sha1(json.dumps(vis, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:6]
        for ly, code, lines in it["layers"]:
            base_name = ly.style
            base_st = styles.get(base_name) or styles.get(fallback) or next(iter(styles.values()))
            upd = {}
            if "size_scale" in vis and isinstance(vis["size_scale"], (int, float)) and 0.4 <= vis["size_scale"] <= 2.5:
                upd["size"] = max(12.0, round(base_st.size * float(vis["size_scale"]), 1))
            if "color" in vis and isinstance(vis["color"], str) and vis["color"].strip():
                upd["color"] = vis["color"].strip()
            if "outline" in vis and isinstance(vis["outline"], (int, float)):
                upd["outline"] = max(0.0, min(10.0, float(vis["outline"])))
            if "shadow" in vis and isinstance(vis["shadow"], (int, float)):
                upd["shadow"] = max(0.0, min(10.0, float(vis["shadow"])))
            if "box" in vis and isinstance(vis["box"], bool):
                upd["box"] = vis["box"]
            if "box_color" in vis and isinstance(vis["box_color"], str) and vis["box_color"].strip():
                upd["box_color"] = vis["box_color"].strip()
            if "box_opacity" in vis and isinstance(vis["box_opacity"], (int, float)):
                upd["box_opacity"] = max(0.0, min(1.0, float(vis["box_opacity"])))
            if "font" in vis and isinstance(vis["font"], str) and vis["font"].strip():
                upd["font"] = vis["font"].strip()
            if upd:
                dname = f"{base_name}_o{sig}"
                if dname not in used:
                    used[dname] = base_st.model_copy(update=upd)
                new_layers.append((ly.model_copy(update={"style": dname}), code, lines))
            else:
                used[base_name] = base_st
                new_layers.append((ly, code, lines))
        out.append(dict(it, layers=new_layers))
    return out


def _scroll_move_spec(it, w, h, px, py, hardsub_boxes=(), avoid_hardsub=True):
    """按原片滚动几何元数据计算 ASS \\move(x1, y1, x2, y2) 起止锚点坐标（默认 \\an2 底中或 \\an8 顶中）。
    优先贴合单条真实笔画边界 item_band（旧缓存无 item_band 时自动剥离解码预留的 0.025 外扩空白），
    并联动同期同带原画面硬字幕顶/底沿避免上下双行滚动署名中下行译文压住上行原文。"""
    sc = it["scroll"]
    axis = sc.get("axis", "x")
    direction = -1 if sc.get("dir", -1) < 0 else 1
    cb0, cb1 = sc.get("band") or ([0.82, 0.96] if axis == "x" else [0.25, 0.75])
    ib = sc.get("item_band")
    if isinstance(ib, (list, tuple)) and len(ib) == 2 and ib[0] < ib[1]:
        b0, b1 = float(ib[0]), float(ib[1])
    elif axis == "x" and (cb1 - cb0) >= 0.16:
        b0 = min(cb1 - 0.04, cb0 + 0.025)
        b1 = max(b0 + 0.04, cb1 - 0.025)
    else:
        b0, b1 = float(cb0), float(cb1)
    if axis == "x":
        t0, t1 = float(it["start"]), float(it["end"])
        dur = max(0.01, t1 - t0)
        if (cb0 + cb1) / 2 >= 0.45:
            an = 2
            top_y = b0 * py
            if avoid_hardsub:
                band_lo = max(0.45 * py, (cb0 - 0.04) * py)
                band_hi = min(float(py), (cb1 + 0.04) * py)
                for hb in hardsub_boxes:
                    if hb.get("zone") or hb.get("sub_track"):
                        continue
                    if min(t1, hb["end"]) - max(t0, hb["start"]) >= min(0.35, 0.25 * dur):
                        if hb["top"] >= band_lo and hb["bottom"] <= band_hi + 6:
                            top_y = min(top_y, float(hb["top"]))
            y = max(int(round(h + 10)), int(round(top_y - 6)))
        else:
            an = 8
            bot_y = b1 * py
            if avoid_hardsub:
                band_lo = max(0.0, (cb0 - 0.04) * py)
                band_hi = min(0.55 * py, (cb1 + 0.04) * py)
                for hb in hardsub_boxes:
                    if hb.get("zone") or hb.get("sub_track"):
                        continue
                    if min(t1, hb["end"]) - max(t0, hb["start"]) >= min(0.35, 0.25 * dur):
                        if hb["top"] >= band_lo - 6 and hb["bottom"] <= band_hi:
                            bot_y = max(bot_y, float(hb["bottom"]))
            y = min(int(round(py - h - 10)), int(round(bot_y + 6)))
        span_w = max(w, round(float(sc.get("w_norm") or 0.22) * px))
        x_right = int(round(px + span_w / 2))
        x_left = int(round(-span_w / 2))
        x1, x2 = (x_right, x_left) if direction < 0 else (x_left, x_right)
        return an, [x1, y, x2, y]
    span_h = max(h, round(float(sc.get("h_norm") or 0.08) * py))
    an = 2
    if (b1 - b0) <= 0.48 and (1.0 - b1) * px >= w + 32:
        x = int(round(b1 * px + 20 + w / 2))
        y_bot, y_top = int(round(py + span_h)), 0
    elif (b1 - b0) <= 0.48 and b0 * px >= w + 32:
        x = int(round(b0 * px - 20 - w / 2))
        y_bot, y_top = int(round(py + span_h)), 0
    else:
        x = int(round(max(w / 2 + 16, min(px - w / 2 - 16, (b0 + b1) / 2 * px))))
        y_bot, y_top = int(round(py + span_h + h + 8)), int(round(h + 8))
    y1, y2 = (y_bot, y_top) if direction < 0 else (y_top, y_bot)
    return an, [x, y1, x, y2]


def _move_track_entry(t0, t1, an, mv, w, h):
    """将 \\move(x1, y1, x2, y2) 轨迹转换为随时间 t 线性变化的包围盒参数，支持横/竖/斜向任意匀速运动碰撞求解。"""
    x1, y1, x2, y2 = (float(v) for v in mv)
    dur = max(0.01, float(t1 - t0))
    vx, vy = (x2 - x1) / dur, (y2 - y1) / dur
    ox = 0.0 if an % 3 == 1 else (-w / 2.0 if an % 3 == 2 else -float(w))
    oy = 0.0 if an >= 7 else (-h / 2.0 if an >= 4 else -float(h))
    return {
        "t0": float(t0), "t1": float(t1), "an": an, "mv": list(mv), "w": float(w), "h": float(h),
        "lx0": x1 + ox - vx * t0, "vx": vx,
        "ty0": y1 + oy - vy * t0, "vy": vy,
    }


def _clip_pos_linear(c0: float, c1: float, lo: float, hi: float):
    """求解线性不等式 c0 + c1 * t > 0 在区间 [lo, hi] 内的交集。"""
    if lo >= hi:
        return 1.0, 0.0
    if abs(c1) < 1e-9:
        return (lo, hi) if c0 > 0 else (1.0, 0.0)
    root = -c0 / c1
    return (max(lo, root), hi) if c1 > 0 else (lo, min(hi, root))


def _scroll_tracks_collide(a: dict, b: dict, pad_x: float = 18.0, pad_y: float = 6.0) -> bool:
    """精确解析求解两条 2D 匀速运动字幕在重叠时段 [max(t0), min(t1)] 内是否存在实时包围盒碰撞（重叠 > 50ms）。"""
    lo, hi = max(a["t0"], b["t0"]), min(a["t1"], b["t1"])
    if hi - lo <= 0.05:
        return False
    lo, hi = _clip_pos_linear((a["lx0"] + a["w"] + pad_x) - b["lx0"], a["vx"] - b["vx"], lo, hi)
    lo, hi = _clip_pos_linear((b["lx0"] + b["w"] + pad_x) - a["lx0"], b["vx"] - a["vx"], lo, hi)
    lo, hi = _clip_pos_linear((a["ty0"] + a["h"] + pad_y) - b["ty0"], a["vy"] - b["vy"], lo, hi)
    lo, hi = _clip_pos_linear((b["ty0"] + b["h"] + pad_y) - a["ty0"], b["vy"] - a["vy"], lo, hi)
    return (hi - lo) > 0.05


def _resolve_scroll_lane(it, an_m: int, base_mv: list[int], w: float, h: float, px: int, py: int, scroll_tracks: list[dict]) -> list[int]:
    """为未手调偏移的移动字幕做时空轨迹避让：前后紧随但空间不追尾的保持同轨平稳滚动；并排/追尾碰撞时自动向正交安全车道分道。"""
    t0, t1 = float(it["start"]), float(it["end"])
    base_tr = _move_track_entry(t0, t1, an_m, base_mv, w, h)
    conc = [tr for tr in scroll_tracks if min(t1, tr["t1"]) - max(t0, tr["t0"]) > 0.05]
    if not any(_scroll_tracks_collide(base_tr, tr) for tr in conc):
        return base_mv

    x1, y1, x2, y2 = base_mv
    mx, my = x2 - x1, y2 - y1
    oy = 0.0 if an_m >= 7 else (-h / 2.0 if an_m >= 4 else -float(h))
    ox = 0.0 if an_m % 3 == 1 else (-w / 2.0 if an_m % 3 == 2 else -float(w))

    if abs(mx) >= abs(my):
        prefer_up = 0.5 * (y1 + y2) >= 0.45 * py
        step = max(16, int(round(h + 8)))
        dy_cands = set()
        for k in range(1, 7):
            dy_cands.add(-k * step if prefer_up else k * step)
            dy_cands.add(k * step if prefer_up else -k * step)
        for tr in conc:
            if abs(tr["vy"]) < 1e-3:
                tr_top = tr["ty0"]
                tr_bot = tr_top + tr["h"]
                cur_top = y1 + oy
                dy_cands.add(int(round((tr_top - 8.0 - h) - cur_top)))
                dy_cands.add(int(round((tr_bot + 8.0) - cur_top)))
        ordered = sorted(
            dy_cands,
            key=lambda dy: (0 if (dy < 0) == prefer_up else 1, abs(dy)),
        )
        for dy in ordered:
            ny1, ny2 = y1 + dy, y2 + dy
            if min(ny1, ny2) + oy < 14 or max(ny1, ny2) + oy + h > py - 14:
                continue
            cand_mv = [x1, ny1, x2, ny2]
            cand_tr = _move_track_entry(t0, t1, an_m, cand_mv, w, h)
            if not any(_scroll_tracks_collide(cand_tr, tr) for tr in conc):
                return cand_mv
        return base_mv

    step_x = max(24, int(round(w + 24)))
    dx_cands = set()
    for k in range(1, 6):
        dx_cands.add(-k * step_x)
        dx_cands.add(k * step_x)
    for tr in conc:
        if abs(tr["vx"]) < 1e-3:
            tr_lx = tr["lx0"]
            tr_rx = tr_lx + tr["w"]
            cur_lx = x1 + ox
            dx_cands.add(int(round((tr_lx - 24.0 - w) - cur_lx)))
            dx_cands.add(int(round((tr_rx + 24.0) - cur_lx)))
    for dx in sorted(dx_cands, key=abs):
        nx1, nx2 = x1 + dx, x2 + dx
        if min(nx1, nx2) + ox < 14 or max(nx1, nx2) + ox + w > px - 14:
            continue
        cand_mv = [nx1, y1, nx2, y2]
        cand_tr = _move_track_entry(t0, t1, an_m, cand_mv, w, h)
        if not any(_scroll_tracks_collide(cand_tr, tr) for tr in conc):
            return cand_mv
    return base_mv


def _register_scroll_swept_box(boxes: list, it: dict, an_m: int, mv_coords: list[int], w: float, h: float, px: int, py: int):
    """将已排定的移动字幕在 [start, end] 期间扫过的占用带写入 boxes，使普通台词/旁白自动避让移动字幕。"""
    x1, y1, x2, y2 = (float(v) for v in mv_coords)
    ox = 0.0 if an_m % 3 == 1 else (-w / 2.0 if an_m % 3 == 2 else -float(w))
    oy = 0.0 if an_m >= 7 else (-h / 2.0 if an_m >= 4 else -float(h))
    sx0 = max(0.0, min(x1 + ox, x2 + ox))
    sx1 = min(float(px), max(x1 + ox + w, x2 + ox + w))
    sy0 = max(0.0, min(y1 + oy, y2 + oy))
    sy1 = min(float(py), max(y1 + oy + h, y2 + oy + h))
    if (sx1 - sx0) > 4.0 and (sy1 - sy0) > 4.0:
        is_tall = (sy1 - sy0) > py * 0.45 and (sx1 - sx0) < px * 0.45
        b = _box(it["start"], it["end"], sx0, sx1, sy0, sy1, tall=is_tall, min_ov=_SUB_OVERLAP_TH)
        b["sub_track"] = True
        boxes.append(b)


def place(items, profile, styles: dict, aspect, hardsub_boxes, margin_v=46, fallback="main"):
    """算出每条字幕在 1080p 画布上的位置（导出 ASS 和界面预览共用）。

    所有版式（bottom / near / dock）走同一套统一排布管线，按 telop_bound → near → dock → bottom 顺序占框：
      - 画面附着层（绑定硬字幕的 telop 与 info 说明）先贴原文占框，合成联合占用区，杜绝纯声道台词插队；
      - 底部常规台词使用 2D 自由槽位评分排布（支持障碍物下方微沉、左右微挪、空闲缝隙与顶边兜底）；
      - 手动拖过位置（pos）的字幕按锚点定位并钳制在画布安全区内，不再飞出画面。
    """
    py = 1080
    px = int(round(py * aspect))
    used = {}
    items = _derive_item_styles(items, styles, used, fallback)

    boxes = []
    for b in hardsub_boxes:
        is_zone = bool(b.get("zone"))
        if not profile.avoid_hardsub and not is_zone:
            continue
        r = b["rect"]
        # 竖排或高瘦框（手动避让区如角落地图高 > 35% 且宽 < 50%，普通硬字幕宽 < 35%）纳入避让并标记 tall=True（优先横挪，不盲目顶上天）
        max_tall_w = 0.50 if is_zone else 0.35
        is_tall = bool(b.get("vertical")) or ((r[3] - r[1]) > 0.35 and (r[2] - r[0]) < max_tall_w)
        boxes.append(_box(b["start"], b["end"], r[0] * px, r[2] * px, r[1] * py, r[3] * py, tall=is_tall, zone=is_zone))

    # 预扫底部纯声道台词的时间段与高度，供说明字避开底部常用带
    bottom_spans = []
    for it in items:
        pl = it.get("placement") or ("near" if it.get("kind") == "info" else "bottom")
        if pl == "bottom" and not it.get("near") and not it.get("pos") and not it.get("align"):
            rows = _rows(it, used)
            bottom_spans.append((it["start"], it["end"], sum(r["height"] for r in rows)))

    def _order_key(it):
        pl = it.get("placement") or ("near" if it.get("kind") == "info" else "bottom")
        is_scroll = getattr(profile, "scroll_move", False) and isinstance(it.get("scroll"), dict) and not it.get("pos") and not it.get("align")
        if it.get("pos") or (is_scroll and it.get("move_offset")):
            return (0, it["start"], 0.0)
        if is_scroll:
            sc = it["scroll"]
            ib = sc.get("item_band") or it.get("rect")
            y_mid = 0.5 * (ib[1] + ib[3]) if (isinstance(ib, (list, tuple)) and len(ib) == 4) else (
                0.5 * (ib[0] + ib[1]) if (isinstance(ib, (list, tuple)) and len(ib) == 2) else 0.9
            )
            cb = sc.get("band") or [0.82, 0.96]
            # 同时入画的上下双行署名（如上行「編集」、下行「音響効果」）：贴近滚轴带的下行先占下轨，上行顺势分到上轨，保持画面上下相对顺序
            y_tie = -y_mid if (0.5 * (cb[0] + cb[1]) >= 0.45) else y_mid
            return (1, round(float(it["start"]) * 2.0) / 2.0, y_tie)
        if it.get("telop_bound"):
            rank = 2
        elif pl == "near" or it.get("near"):
            rank = 3
        elif pl == "dock" or it.get("align"):
            rank = 4
        else:
            rank = 5
        return (rank, it["start"], 0.0)

    placed = []
    scroll_tracks = []
    bottom_queue = []
    for it in sorted(items, key=_order_key):
        placement = it.get("placement") or ("near" if it.get("kind") == "info" else "bottom")
        ass_layer = it.get("ass_layer", 1 if placement == "near" else 0)
        kind = it.get("kind") or ("info" if placement == "near" else "main")
        rows = _rows(it, used)
        ruby = any(r["ruby"] for r in rows)
        ref_rect = it.get("near") or (it.get("rect") if placement == "near" else None)
        auto_v = (bool(ref_rect) and not isinstance(it.get("scroll"), dict)
                  and is_vertical(ref_rect, aspect) and it["layers"][0][1].split("-")[0] in VERTICAL_LANGS)
        vert = it["vertical"] if it.get("vertical") is not None else auto_v

        if vert:
            style_name = it["layers"][0][0].style
            st = used[style_name]
            cols, w, h, row_step, col_step = _vertical(it, st, px, py, aspect)
            if it.get("pos"):
                an = it.get("align") or 2
                ax, ay = it["pos"][0] * px, it["pos"][1] * py
                bx0 = ax if an % 3 == 1 else ax - w / 2 if an % 3 == 2 else ax - w
                by0 = ay if an >= 7 else ay - h / 2 if an >= 4 else ay - h
                bx0, by0 = _clamp_box(bx0, by0, w, h, px, py)
            elif it.get("align"):
                _, _, bx0, by0 = _dock_stack(it["align"], w, h, px, py, boxes, it, margin_v=margin_v)
                bx0, by0 = _clamp_box(bx0, by0, w, h, px, py)
            elif ref_rect:
                _, _, _, bx0, by0 = _slot_near(it, ref_rect, True, w, h, px, py, boxes, bottom_spans)
            elif placement == "near":
                bx0, by0 = _clamp_box((px - w) / 2, 24, w, h, px, py)
            else:
                mv = avoid_margin(it, boxes, margin_v, px / 2 - w / 2, px / 2 + w / 2, h, py)
                bx0, by0 = _clamp_box((px - w) / 2, py - mv - h, w, h, px, py)
            if profile.avoid_hardsub or placement != "near":
                boxes.append(_box(it["start"], it["end"], bx0, bx0 + w, by0, by0 + h,
                                  tall=(h > py * 0.35 and w < px * 0.35), min_ov=_SUB_OVERLAP_TH))
            valign = it.get("text_align") or "start"
            placed.append({
                "kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                "margin_v": round(py - (by0 + h)), "rows": rows, "ruby": False,
                "style": style_name, "an": 7, "x": round(bx0), "y": round(by0),
                "vbox": [round(bx0), round(by0), round(w), round(h)],
                "vchars": _vchars(cols, bx0, by0, w, row_step, col_step, valign),
            })
            continue

        w = max((r["width"] for r in rows), default=0) + 12
        h = sum(r["height"] for r in rows)

        if getattr(profile, "scroll_move", False) and isinstance(it.get("scroll"), dict) and not it.get("pos") and not it.get("align"):
            an_m, base_mv = _scroll_move_spec(it, w, h, px, py, hardsub_boxes=boxes, avoid_hardsub=profile.avoid_hardsub)
            mv_off = it.get("move_offset")
            if isinstance(mv_off, (list, tuple)) and len(mv_off) == 2:
                dx_px = int(round(float(mv_off[0]) * px))
                dy_px = int(round(float(mv_off[1]) * py))
                mv_coords = [base_mv[0] + dx_px, base_mv[1] + dy_px, base_mv[2] + dx_px, base_mv[3] + dy_px]
            else:
                mv_coords = _resolve_scroll_lane(it, an_m, base_mv, w, h, px, py, scroll_tracks)
            scroll_tracks.append(_move_track_entry(it["start"], it["end"], an_m, mv_coords, w, h))
            if profile.avoid_hardsub or placement != "near":
                _register_scroll_swept_box(boxes, it, an_m, mv_coords, w, h, px, py)
            placed.append({
                "kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                "margin_v": 0, "rows": rows, "ruby": ruby, "an": an_m,
                "x": int(round((mv_coords[0] + mv_coords[2]) / 2)),
                "y": int(round((mv_coords[1] + mv_coords[3]) / 2)),
                "move": mv_coords,
            })
            continue

        if it.get("pos"):  # 手动拖过：不再自动避让硬字幕，但钳制在画布安全区内防止越界
            pos_an = it.get("align") or 2
            ax, ay = it["pos"][0] * px, it["pos"][1] * py
            bx0 = ax if pos_an % 3 == 1 else ax - w / 2 if pos_an % 3 == 2 else ax - w
            by0 = ay if pos_an >= 7 else ay - h / 2 if pos_an >= 4 else ay - h
            bx0, by0 = _clamp_box(bx0, by0, w, h, px, py)
            ax = bx0 if pos_an % 3 == 1 else bx0 + w / 2 if pos_an % 3 == 2 else bx0 + w
            ay = by0 if pos_an >= 7 else by0 + h / 2 if pos_an >= 4 else by0 + h
            an, x, y = _apply_text_align(pos_an, ax, ay, bx0, w, it.get("text_align"))
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": round(py - (by0 + h)), "rows": rows, "ruby": ruby, "an": an, "x": x, "y": y})
            if profile.avoid_hardsub or placement != "near":
                boxes.append(_box(it["start"], it["end"], bx0, bx0 + w, by0, by0 + h,
                                  tall=(h > py * 0.35 and w < px * 0.35), min_ov=_SUB_OVERLAP_TH))
            continue

        if it.get("align"):  # 九宫格停靠（来自版式 placement="dock" 或单条手动指定），同停靠区重叠自动顺延叠放
            an = it["align"]
            x, y, bx0, by0 = _dock_stack(an, w, h, px, py, boxes, it, margin_v=margin_v)
            an, x, y = _apply_text_align(an, x, y, bx0, w, it.get("text_align"))
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": round(py - (by0 + h)), "rows": rows, "ruby": ruby, "an": an, "x": x, "y": y})
            if profile.avoid_hardsub or placement != "near":
                boxes.append(_box(it["start"], it["end"], bx0, bx0 + w, by0, by0 + h,
                                  tall=(h > py * 0.35 and w < px * 0.35), min_ov=_SUB_OVERLAP_TH))
            continue

        if ref_rect:  # 画面附着层：贴着原画面字框（info 说明或自动/手动绑定的 telop 硬字幕台词）
            an_s, x_s, y_s, bx0, by0 = _slot_near(
                it, ref_rect, is_vertical(ref_rect, aspect), w, h, px, py, boxes, bottom_spans,
                is_telop=bool(it.get("telop_bound")), rows=rows,
            )
            an, x, y = _apply_text_align(an_s, x_s, y_s, bx0, w, it.get("text_align"))
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": round(py - (by0 + h)), "rows": rows, "ruby": ruby, "an": an, "x": x, "y": y})
            if profile.avoid_hardsub or placement != "near":
                boxes.append(_box(it["start"], it["end"], bx0, bx0 + w, by0, by0 + h,
                                  tall=(h > py * 0.35 and w < px * 0.35), min_ov=_SUB_OVERLAP_TH))
            continue

        if placement == "near":  # near 版式但没有画面框：退回到画面顶部正中（支持多条叠加）
            x, y, bx0, by0 = _dock_stack(8, w, h, px, py, boxes, it, margin_v=margin_v)
            an, x, y = _apply_text_align(8, x, y, bx0, w, it.get("text_align"))
            placed.append({"kind": kind, "placement": placement, "ass_layer": ass_layer, "item": it,
                           "margin_v": round(py - (by0 + h)), "rows": rows, "ruby": ruby, "an": an, "x": x, "y": y})
            if profile.avoid_hardsub:
                boxes.append(_box(it["start"], it["end"], bx0, bx0 + w, by0, by0 + h, min_ov=_SUB_OVERLAP_TH))
            continue

        # 纯声道底部台词：汇入底部队列统一做顺序一致性 + 2D 自由槽位排布
        bottom_queue.append((it, kind, placement, ass_layer, rows, ruby, w, h))
    _place_bottom_queue(bottom_queue, px, py, boxes, margin_v, placed)
    return px, py, used, placed


def write(path, items, profile, styles: dict, aspect, hardsub_boxes, margin_v=46, fallback="main", gaiji=None):
    """items 来自 layout.build。hardsub_boxes：[{start, end, rect, vertical}]，原画面硬字幕的位置。
    gaiji：ARIB-TTML 内嵌外字字体（NyaSubAribGaiji）包含的未映射私有区码位集合；传入时保留并用 \\fn 切字体，供 MKV / 压制内嵌渲染。"""
    px, py, used, placed = place(items, profile, styles, aspect, hardsub_boxes, margin_v, fallback)
    out = [header(px, py, used)]
    for p in placed:
        it = p["item"]
        layer_no = p.get("ass_layer", 1 if p["kind"] == "info" else 0)
        if p.get("vchars"):  # 竖排：一个字一个事件，各自定位（各家播放器显示得都一样）
            st_name = p.get("style") or it["layers"][0][0].style
            st_font = used[st_name].font if st_name in used else ""
            out += [f"Dialogue: {layer_no},{ts(it['start'])},{ts(it['end'])},{st_name},,0,0,0,,{{\\an5\\pos({x},{y})}}{c}"
                    for x, y, ch in p["vchars"] if (c := esc(ch, gaiji, st_font))]
            continue
        if p["ruby"]:
            an = p.get("an") or 2
            total_h = sum(r["height"] for r in p["rows"])
            mv_c = p.get("move")
            if mv_c:
                x1, y1, x2, y2 = mv_c
                bottom1 = y1 + total_h if an >= 7 else (y1 + total_h / 2 if an >= 4 else y1)
                out += _positioned(it, p["rows"], px, bottom1, x1, an=an, layer_no=layer_no, gaiji=gaiji,
                                   move_delta=(x2 - x1, y2 - y1))
                continue
            if p.get("y") is not None:
                bottom = p["y"] + total_h if an >= 7 else (p["y"] + total_h / 2 if an >= 4 else p["y"])
            else:
                bottom = py - p["margin_v"]
            out += _positioned(it, p["rows"], px, bottom, p.get("x"), an=an, layer_no=layer_no, gaiji=gaiji)
            continue
        first = it["layers"][0][0].style
        parts = []
        for _, (ly, _, lines) in enumerate(it["layers"]):
            st_font = used[ly.style].font if ly.style in used else ""
            seg = esc("\n".join(plain(l) for l in lines), gaiji, st_font)
            if seg:
                parts.append(seg if not parts else f"{{\\r{ly.style}}}{seg}")
        if not parts:
            continue
        body = "\\N".join(parts)
        if p.get("move"):
            an = p.get("an") or 2
            x1, y1, x2, y2 = p["move"]
            body = f"{{\\an{an}\\move({x1},{y1},{x2},{y2})}}" + body
            mv = 0
        elif p.get("x") is not None:
            an = p.get("an") or 2
            body = f"{{\\an{an}\\pos({p['x']},{p['y']})}}" + body
            mv = 0
        else:
            mv = p["margin_v"]
        out.append(f"Dialogue: {layer_no},{ts(it['start'])},{ts(it['end'])},{first},,0,0,{mv},,{body}")
    _save(path, out)


def plain(line):
    return "".join(t for t, _ in line)


RUBY_GAP = 0.06  # 注音与底字的间距（底字字号的比例）


def _rows(it, used):
    """每一行的尺寸。带注音的行高 = 底字字号 + 注音字号 + 间距；块宽取底字和注音中较宽的。"""
    rows = []
    lidxs = it.get("layer_indices") or []
    for li, (ly, _, lines) in enumerate(it["layers"]):
        st = used[ly.style]
        m = fonts.metrics(st.font)
        rsize = st.size * ly.annotate.size
        orig_idx = lidxs[li] if li < len(lidxs) else li
        for line in lines:
            chunks = []
            for i, (text, rt) in enumerate(line):
                bw = m.width(text, st.size)
                cw = bw
                if rt:
                    # 注音比底字宽时，可以向两侧的普通文字（假名等）各探出一个注音字宽，探不下的部分才撑宽底字；
                    # 两边挨着别的注音时不能探出，免得注音叠在一起
                    extra = m.width(rt, rsize) - bw
                    if extra > 0:
                        left_ok = i > 0 and not line[i - 1][1]
                        right_ok = i + 1 < len(line) and not line[i + 1][1]
                        allow = rsize if (left_ok and right_ok) else 0
                        cw = bw + max(0.0, extra - 2 * allow)
                chunks.append((text, rt, bw, cw))
            has_rt = any(rt for _, rt in line)
            rows.append({"ly": ly, "layer_idx": orig_idx, "st": st, "chunks": chunks, "ruby": has_rt, "rsize": rsize,
                         "width": sum(c[3] for c in chunks),
                         "height": st.size + (rsize + st.size * RUBY_GAP if has_rt else 0)})
    return rows


def _positioned(it, rows, px, bottom, cx=None, an=2, layer_no=0, gaiji=None, move_delta=None):
    """逐块定位：底字和注音都用 \\an2 以同一个中心 x 定位，注音一定正好在底字上方；
    宽度只影响块与块之间的间距。没有注音的块用 \\an1 从左边定位。
    an 的列（1/4/7 左对齐、2/5/8 居中、3/6/9 右对齐）决定每行的起始横坐标。"""
    out = []
    t0, t1 = ts(it["start"]), ts(it["end"])
    y = bottom

    def _loc(px0, py0):
        rx, ry = round(px0), round(py0)
        if move_delta is not None:
            return f"\\move({rx},{ry},{round(px0 + move_delta[0])},{round(py0 + move_delta[1])})"
        return f"\\pos({rx},{ry})"

    for r in reversed(rows):
        ly, st = r["ly"], r["st"]
        ax = px / 2 if cx is None else cx
        if an % 3 == 1:
            x = ax
        elif an % 3 == 0:
            x = ax - r["width"]
        else:
            x = ax - r["width"] / 2
        ruby_y = y - st.size - st.size * RUBY_GAP
        col = _inline_color(ly.annotate.color) if ly.annotate.color else ""
        bord = st.outline * ly.annotate.size
        for text, rt, bw, cw in r["chunks"]:
            body = esc(text, gaiji, st.font).replace(" ", "\\h")
            if rt:
                cx_ = x + cw / 2
                out.append(f"Dialogue: {layer_no},{t0},{t1},{ly.style},ruby,0,0,0,,{{\\an2{_loc(cx_, y)}}}{body}")
                out.append(f"Dialogue: {layer_no},{t0},{t1},{ly.style},ruby,0,0,0,,{{\\an2{_loc(cx_, ruby_y)}"
                           f"\\fs{r['rsize']:.0f}\\bord{bord:.1f}\\shad{st.shadow * ly.annotate.size:.1f}{col}}}{esc(rt, gaiji, st.font)}")
            elif text:
                out.append(f"Dialogue: {layer_no},{t0},{t1},{ly.style},ruby,0,0,0,,{{\\an1{_loc(x + (cw - bw) / 2, y)}}}{body}")
            x += cw
        y -= r["height"]
    return out


def _inline_color(hex_rgb):
    h = hex_rgb.lstrip("#")
    return f"\\c&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper() if len(h) == 6 else ""


MERGED_COLORS = {"subs": "#FFFFFF", "ocr": "#C8F0FF", "telop": "#C8F0FF", "info": "#FFE680", "asr": "#B4B4B4"}


def write_merged(path, cues, styles: dict, aspect, hardsub_boxes, fallback="main"):
    """原文合并字幕（不经过大模型）：白=字幕，浅蓝=画面台词，黄=画面说明，灰斜体=只有语音。"""
    py = 1080
    px = int(round(py * aspect))
    base = styles.get("orig_main") or styles.get(fallback) or next(iter(styles.values()))
    used = {}
    for kind, col in MERGED_COLORS.items():
        used[kind] = base.model_copy(update={"color": col, "italic": kind == "asr",
                                             "size": base.size * (0.8 if kind == "info" else 1)})
    out = [header(px, py, used)]
    for c in sorted(cues, key=lambda c: c["start"]):
        kind = c.get("kind", "subs")
        text = esc(c["orig"]["text"])
        end = max(c["end"], c["start"] + 0.8)
        if kind == "info" and c.get("rect"):
            an, x, y = info_pos(c["rect"], is_vertical(c["rect"], aspect), px, py)
            text = f"{{\\an{an}\\pos({x},{y})}}" + text
        out.append(f"Dialogue: 0,{ts(c['start'])},{ts(end)},{kind},,0,0,0,,{text}")
    _save(path, out)


def _save(path, lines):
    with open(path, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def from_srt(srt_path, out, style, aspect=16 / 9):
    """SRT 压制成硬字幕用：套上一个样式（字体、字号、描边）转成 ASS，字幕放在底部正中，和播放器里显示 SRT 差不多。"""
    import pysubs2

    subs = pysubs2.load(str(srt_path), encoding="utf-8-sig")
    py = 1080
    px = round(py * aspect)
    out_lines = [header(px, py, {"Default": style})]
    for ev in subs.events:
        if ev.is_comment or not ev.plaintext.strip():
            continue
        out_lines.append(f"Dialogue: 0,{ts(ev.start / 1000)},{ts(ev.end / 1000)},Default,,0,0,0,,{esc(ev.plaintext)}")
    with open(out, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write("\n".join(out_lines) + "\n")
    return out
