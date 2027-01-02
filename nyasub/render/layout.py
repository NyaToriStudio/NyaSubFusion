"""排版（与输出格式无关）：按字幕文件与版式解析图层 → 规范化 → 断行 → 长句拆条 → 注音 / 转写 → 消除重叠。

产出的“排版条目”交给 ass.py / srt.py 写文件：
    {"start", "end", "kind": "main" | "info", "placement": "bottom" | "near" | "dock",
     "layout": 版式名, "layers": [(LayerCfg, 语言, 行列表)], "layer_indices": [图层序号],
     "ass_layer": 0 | 1, "rect"?, "near"?, "pos"?, "align"?, "text_align"?, "vertical"?, "sources"}
每一行是若干块 [(文字, 注音或 None)]；没有注音的行就是一块。
"""
from bisect import bisect_left

from .. import lang
from ..core import segments
from ..env import log
from ..lang import ruby

_warned = set()


def _warn(key, msg):
    if key not in _warned:
        _warned.add(key)
        log(msg)


def plain(line):
    return "".join(t for t, _ in line)


def resolve_layout_name(profile, cue_type, cue_layout=None, seg_type=None, seg_layout=None):
    """解析这一条（或这一段）字幕在当前字幕文件下应该用哪个版式名；返回 None 表示不输出。

    优先级：
      1) 单段 / 单条显式指定的版式（仅当 profile.follow_cue_layout 为 True）
      2) 字幕文件的按类型映射（profile.type_layouts[effective_type]；"off" 表示不输出）
      3) 字幕文件的默认版式（profile.default_layout）
    """
    if getattr(profile, "follow_cue_layout", True):
        picked = seg_layout or cue_layout
        if picked:
            return None if picked == "off" else picked
    eff_type = seg_type or cue_type or "dialogue"
    tmap = getattr(profile, "type_layouts", None) or {}
    if eff_type in tmap:
        mapped = tmap[eff_type]
        if mapped == "off":
            return None
        if mapped:
            return mapped
    return getattr(profile, "default_layout", "bilingual")


def resolve_layers(layout_cfg, src_code, targets, label=""):
    """一个版式里实际要输出的图层：[(原始图层下标, LayerCfg, 语言代码)]；转写层的语言是被转写那一层的语言。"""
    out = []
    for idx, ly in enumerate(layout_cfg.layers):
        if ly.show == "off":
            continue
        if ly.role == "original":
            out.append((idx, ly, src_code))
        elif ly.role == "translation":
            out.append((idx, ly, lang.canonical(ly.lang or targets[0])))
        else:
            code = src_code if ly.of == "original" else lang.canonical(ly.of)
            if not lang.get(code).translit_name:
                _warn(("translit", code), f"提示：{lang.get(code).name}没有整行转写，版式「{label}」的转写层跳过")
                continue
            out.append((idx, ly, code))
    for _, ly, code in out:
        k = ly.annotate.kind
        if k != "none" and k not in lang.get(code).annotations:
            _warn(("annot", code, k), f"提示：{lang.get(code).name}不支持「{k}」注音，版式「{label}」的这一层不注音")
    return out


def _opts(cfg, code, style_ov=None):
    base = cfg.render.lang_options.get(code, {})
    if isinstance(style_ov, dict) and style_ov.get("keep_punct"):
        return {**base, "keep_punct": True}
    return base


def _max_chars(ly, pack, opts, style_ov=None):
    ov = style_ov if isinstance(style_ov, dict) else {}
    if ov.get("no_wrap"):
        return 999
    base = (ly.max_chars or 48) if ly.role == "transliteration" else (ly.max_chars or int(opts.get("line_chars") or pack.line_chars))
    sc = ov.get("size_scale")
    if isinstance(sc, (int, float)) and 0.4 <= sc <= 2.5 and sc != 1.0:
        return max(6, int(round(base / sc)))
    return base


def _rect_union(rects):
    return [min(r[0] for r in rects), min(r[1] for r in rects),
            max(r[2] for r in rects), max(r[3] for r in rects)]


def _boxes_near(r, b):
    """两块画面字框是否在空间上真正相邻（上下紧挨的多行、左右紧挨的同行两段或紧邻多列；隔着大半个屏幕的远框返回 False）。"""
    gap = max(b[3] - b[1], r[3] - r[1], 0.02) * 1.5
    same_row = min(r[3], b[3]) - max(r[1], b[1]) >= 0.5 * min(r[3] - r[1], b[3] - b[1])
    same_row_close = same_row and r[0] < b[2] + 0.12 and b[0] < r[2] + 0.12
    return same_row_close or (r[0] < b[2] + gap and b[0] < r[2] + gap and r[1] < b[3] + gap and b[1] < r[3] + gap)


def _resolve_ocr_near(cue, ocr_rects, span=None):
    """为 onscreen=True 的台词/旁白自动解析要绑定的原画面硬字幕框。
    span=(t0, t1) 时优先取与该段时间重叠的来源框；多来源框以（置信度 × 面积）最大的主框为锚，
    仅并入空间真正紧邻的同块框（如逐行渐显的上下两行或同行左右两半），绝不把跨屏孤立小框并进来撑成通天大框。"""
    if not ocr_rects or not cue.get("onscreen"):
        return None
    if cue.get("near") is False or cue.get("near") == "bottom":
        return None
    cands = []
    for sid in cue.get("sources") or []:
        b = ocr_rects.get(sid)
        if b and _rect_box(b.get("rect")):
            cands.append(b)
    if not cands:
        return None
    if span is not None and len(cands) > 1:
        t0, t1 = span
        hit = [b for b in cands if min(b["end"], t1) - max(b["start"], t0) > 0.1]
        if hit:
            cands = hit
    scored = [(b, _rect_box(b["rect"])) for b in cands]
    if len(scored) == 1:
        return scored[0][1]
    area = lambda r: max(1e-6, (r[2] - r[0]) * (r[3] - r[1]))
    best_b, best_r = max(scored, key=lambda x: float(x[0].get("ocr_score", x[0].get("score", 1.0)) or 1.0) * area(x[1]))
    group = [best_r]
    rest = [r for b, r in scored if b is not best_b]
    while True:
        add = [r for r in rest if any(_boxes_near(r, g) for g in group)]
        if not add:
            break
        group.extend(add)
        rest = [r for r in rest if r not in add]
    return _rect_union(group)


_BOTTOM_SPEECH_BAND = [0.15, 0.72, 0.85, 0.98]


def _rects_overlap(a, b):
    return bool(a and b and min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]))


def _fixed_speech_region(it):
    """固定层（fixed）中仍属于主台词流的条目在画面上的占用带（0~1）；说明牌、歌词停靠或移到中上屏的不返回。"""
    if it.get("placement") != "bottom" or it.get("vertical") is True:
        return None
    if it.get("pos"):
        px_n, py_n = it["pos"]
        return [max(0.0, px_n - 0.22), max(0.0, py_n - 0.10), min(1.0, px_n + 0.22), min(1.0, py_n + 0.14)]
    if it.get("align") is not None:
        an = it["align"]
        if an >= 4:
            return None
        xb = (0.0, 0.45) if an == 1 else ((0.55, 1.0) if an == 3 else (0.15, 0.85))
        return [xb[0], 0.72, xb[1], 0.98]
    if it.get("telop_bound") and it.get("near"):
        return it["near"]
    return None


def _trim_sequential_speech(bottom, fixed):
    """顺序交替的主台词流（纯声道 bottom、绑定硬字幕的 telop_bound、以及留在下屏微调过 pos/align 的台词）在交界处的短尾影重叠（<=0.8s）：
    - 同区域连续交替的主台词（淡出/OCR 尾影或语音尾音）：仅在首尾短重叠（<=0.8s）且后句起止均明显晚于前句时，把前句结束修剪到后句开始；
    - 仅当用户真正手动调整过前句的结束时间（manual_end=True）时保留原值，只改过开头或从机器候选恢复的条目照常修剪尾影。"""
    speech = [(it, False, _BOTTOM_SPEECH_BAND) for it in bottom]
    for it in fixed:
        reg = _fixed_speech_region(it)
        if reg is not None:
            speech.append((it, True, reg))
    speech.sort(key=lambda x: (x[0]["start"], x[0]["end"]))
    for i, (a, a_fixed, ra) in enumerate(speech):
        if a.get("manual_end"):
            continue
        for b, b_fixed, rb in speech[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if not a_fixed and not b_fixed:
                continue  # bottom ↔ bottom 已由 _resolve_overlaps 处理
            ov_t = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if not (0 < ov_t <= 0.8 and b["start"] > a["start"] + 0.3 and b["end"] > a["end"] + 0.3):
                continue
            if a_fixed and b_fixed:
                if not _rects_overlap(ra, rb):
                    continue
            else:
                # bottom ↔ fixed：自动绑定的 telop_bound 无论硬字幕在画面上屏或下屏都属同一主台词流；
                # 若 fixed 是用户手动挪了 pos/align，则仅在仍处于下屏台词带时修剪，不误剪用户刻意挪到上屏的并发句
                fx, freg = (a, ra) if a_fixed else (b, rb)
                if not fx.get("telop_bound") and not _rects_overlap(_BOTTOM_SPEECH_BAND, freg):
                    continue
            a["end"] = b["start"]
            break


def _fixed_track_region(it):
    """固定层（dock / 竖排 / 绑定画面字）在画布上的粗略占用区，用于判定两条顺序字幕是否占据同一位置。"""
    if it.get("near"):
        return it["near"]
    if it.get("pos"):
        px_n, py_n = it["pos"]
        return [max(0.0, px_n - 0.16), max(0.0, py_n - 0.16), min(1.0, px_n + 0.16), min(1.0, py_n + 0.16)]
    return None


def _trim_sequential_fixed(fixed):
    """修剪固定层顺序流（如连续歌词 dock align=7、同侧竖排/绑定画面字序列）首尾 <=0.8s 的淡出尾影重叠。
    只作用于 kind != 'info'（不碰说明牌/人名条）且非同步滚动字幕，仅当两条属于同一停靠位或同一画面重叠区域、
    后句起止明显晚于前句、前句非 manual_end 时修剪，不误伤真正长时间并发的双轨歌词或双人对话。"""
    seq = [it for it in fixed if it.get("kind") != "info" and not isinstance(it.get("scroll"), dict)]
    seq.sort(key=lambda x: (x["start"], x["end"]))
    for i, a in enumerate(seq):
        if a.get("manual_end"):
            continue
        ra = _fixed_track_region(a)
        a_dock = a.get("align") if (a.get("align") is not None and not a.get("near") and not a.get("pos")) else None
        for b in seq[i + 1:]:
            if b["start"] >= a["end"]:
                break
            ov_t = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if not (0 < ov_t <= 0.8 and b["start"] > a["start"] + 0.3 and b["end"] > a["end"] + 0.3):
                continue
            rb = _fixed_track_region(b)
            b_dock = b.get("align") if (b.get("align") is not None and not b.get("near") and not b.get("pos")) else None
            same_dock = a_dock is not None and a_dock == b_dock
            same_region = ra is not None and rb is not None and _rects_overlap(ra, rb)
            same_song = a.get("type") == "song" and b.get("type") == "song"
            if not (same_dock or same_region or same_song):
                continue
            a["end"] = b["start"]
            break


def build(cues, profile, cfg, src_code, tokens=None, ocr_rects=None):
    """tokens：{cue_id: {"orig": 注音词, "tr": {语言: 注音词}}}，来自 annotate 步骤；没有就不注音。
    ocr_rects：{oid: {"start", "end", "rect", ...}}，传入时为 onscreen 台词自动绑定对应画面字框。"""
    targets = [lang.canonical(t) for t in cfg.project.targets]
    seen = {}  # (layout_name, orig_layer_idx) → set()，用于 scope = first
    all_items = []
    for cue in sorted(cues, key=lambda c: c["start"]):
        all_items += _expand(cue, profile, cfg, src_code, targets, (tokens or {}).get(cue.get("id"), {}), seen, ocr_rects=ocr_rects)
    # 双轨模型：画面附着层（贴原文旁 / 绑定硬字幕的 telop / 停靠 / 手动拖过位置 / 竖排 / 同步滚动）不进纯声道流的 _resolve_overlaps
    use_scroll_move = bool(getattr(profile, "scroll_move", False))
    is_fixed = lambda m: bool(
        m.get("placement") != "bottom"
        or m.get("pos")
        or m.get("near")
        or m.get("vertical") is True
        or m.get("align") is not None
        or (use_scroll_move and isinstance(m.get("scroll"), dict))
    )
    fixed = [m for m in all_items if is_fixed(m)]
    bottom = _resolve_overlaps([m for m in all_items if not is_fixed(m)], merge=profile.simultaneous == "merge")
    _trim_sequential_speech(bottom, fixed)
    _trim_sequential_fixed(fixed)
    speech_blockers = [
        m for m in fixed
        if (reg := _fixed_speech_region(m)) is not None and _rects_overlap(_BOTTOM_SPEECH_BAND, reg)
    ]
    bottom = _extend_short(bottom, profile.min_duration, blockers=speech_blockers)
    return bottom + fixed


def _pos(cue):
    """手动拖过的位置：[x, y]（相对画面宽高 0~1，是字幕块锚点）；没有或不合法返回 None。"""
    p = cue.get("pos")
    if isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p):
        return [min(max(float(p[0]), 0.0), 1.0), min(max(float(p[1]), 0.0), 1.0)]
    return None


def _move_offset(cue):
    """移动字幕手动拖动/方向键微调的 2D 相对位移 [dx, dy]（相对画面宽高 -1~1，同时叠加到轨迹起止点）；没有返回 None。"""
    p = cue.get("move_offset")
    if isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p):
        return [min(max(float(p[0]), -1.0), 1.0), min(max(float(p[1]), -1.0), 1.0)]
    return None


def _rect_box(r):
    if isinstance(r, (list, tuple)) and len(r) == 4 and all(isinstance(v, (int, float)) for v in r) and r[0] < r[2] and r[1] < r[3]:
        return [min(max(float(v), 0.0), 1.0) for v in r]
    return None


def _near(cue):
    """台词 / 旁白选了跟着画面上哪块字显示：那块字的框 [x0, y0, x1, y1]（0~1）；没选返回 None。"""
    return _rect_box(cue.get("near"))


def _rect(cue):
    return _rect_box(cue.get("rect"))


def _vertical_opt(cue):
    """手动指定的横竖排：True 竖排 / False 横排 / None 自动。"""
    v = cue.get("vertical")
    return v if isinstance(v, bool) else None


def _align_opt(cue):
    """手动指定的九宫格停靠位置（1-9；None 自动）。"""
    v = cue.get("align")
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v in (1, 2, 3, 4, 5, 6, 7, 8, 9) else None


def _text_align_opt(cue):
    """独立的文字对齐（横排：start=左 / center=中 / end=右；竖排：start=顶 / center=中 / end=底；None=默认）。"""
    v = cue.get("text_align")
    return v if v in ("start", "center", "end") else None


def _orig_cols(cue):
    """原文显式行数（用于竖排多列原文配空格译文时自动对齐列数）。"""
    raw = ((cue.get("orig") or {}).get("text") or "").replace("\\N", "\n")
    return max(1, sum(1 for ln in raw.split("\n") if ln.strip()))


def _source_of(cue, ly, code):
    """(文字, 注音词的键)。转写层取被转写那一层的文字。"""
    if ly.role == "original" or (ly.role == "transliteration" and ly.of == "original"):
        return cue["orig"]["text"], "orig"
    return (cue.get("tr", {}).get(code) or {}).get("text", ""), code


def _screens(pack, text, maxc, max_lines):
    """一段放不下的文字分成几屏，每屏折行后不超过 max_lines 行：[[这一屏的行]]。
    先按原来的换行分（两个人的话、标题的两行），一行太长的在空格 / 标点处切开（pack.split 会吸附到附近的断点），
    再各自折行、尽量凑满一屏。不先折行再每两行一屏地硬切——那样会把一个词拆在两屏（“黄｜昏”）。
    找不到空格 / 标点的才只好按行切。"""
    units = []
    for seg in text.split("\n"):
        lines = pack.wrap(seg, maxc)
        if len(lines) > max_lines:
            n = -(-len(lines) // max_lines)
            units += [p for p in pack.split(seg, [1 / n] * n) if p.strip()]
        elif seg.strip():
            units.append(seg)
    screens, cur = [], []
    for u in units:
        lines = pack.wrap(u, maxc)
        if cur and len(cur) + len(lines) > max_lines:
            screens.append(cur)
            cur = []
        cur += lines
    if cur:
        screens.append(cur)
    return [s[i:i + max_lines] for s in screens for i in range(0, len(s), max_lines)] or [[]]


def _expand(cue, profile, cfg, src_code, targets, tok, seen, ocr_rects=None):
    """一条字幕 → 一条或几条（按“｜”或按长度拆）。
    多段字幕如果各段解析出的版式不同，按段拆成独立单段分别按各自版式排版；相同版式则整条一起排版。"""
    bars = segments.bars_ok(cue)
    n_seg = len(segments.pieces(cue["orig"]["text"])) if bars else 0
    if n_seg >= 2:
        per_seg = lambda key: cue.get(key) if len(cue.get(key) or []) == n_seg else None
        seg_type, seg_lay = per_seg("parts_type"), per_seg("parts_layout")
        names = [
            resolve_layout_name(
                profile,
                cue.get("type"),
                cue.get("layout"),
                seg_type[k] if seg_type else None,
                seg_lay[k] if seg_lay else None,
            )
            for k in range(n_seg)
        ]
        if len(set(names)) == 1:
            return [] if names[0] is None else _expand_with_layout(cue, names[0], profile, cfg, src_code, targets, tok, seen, ocr_rects=ocr_rects)
        # 各段使用了不同版式：按每段的时间拆成单段分别套用各自版式
        orig_ps = segments.pieces(cue["orig"]["text"])
        parts = cue.get("parts") if (cue.get("parts") and len(cue.get("parts")) == n_seg) else segments.proportional(cue)
        seg_show, pon = per_seg("parts_show"), per_seg("parts_onscreen")
        out = []
        for k in range(n_seg):
            if names[k] is None:
                continue
            sub_tr = {}
            for code, v in (cue.get("tr") or {}).items():
                ps = segments.pieces(v.get("text", ""))
                if len(ps) == n_seg:
                    sub_tr[code] = {"text": ps[k]}
            sub = dict(
                cue,
                start=parts[k][0],
                end=parts[k][1],
                orig={"lang": cue["orig"]["lang"], "text": orig_ps[k]},
                tr=sub_tr,
                type=(seg_type[k] if seg_type and seg_type[k] else None) or cue.get("type"),
                layout=(seg_lay[k] if seg_lay and seg_lay[k] else None) or cue.get("layout"),
                show_orig=(seg_show[k] if seg_show and seg_show[k] else None) or cue.get("show_orig"),
                onscreen=bool(pon[k]) if pon is not None else bool(cue.get("onscreen")),
            )
            for drop_k in ("parts", "parts_type", "parts_show", "parts_layout", "parts_onscreen"):
                sub.pop(drop_k, None)
            out += _expand_with_layout(sub, names[k], profile, cfg, src_code, targets, tok, seen, ocr_rects=ocr_rects)
        return out

    lname = resolve_layout_name(profile, cue.get("type"), cue.get("layout"))
    if lname is None:
        return []
    return _expand_with_layout(cue, lname, profile, cfg, src_code, targets, tok, seen, ocr_rects=ocr_rects)


def _expand_with_layout(cue, layout_name, profile, cfg, src_code, targets, tok, seen, ocr_rects=None):
    """在确定版式下把一条字幕展开成 1 条或多条排版条目。"""
    lcfg = cfg.render.layout(layout_name)
    layers = resolve_layers(lcfg, src_code, targets, label=layout_name)
    if not layers:
        return []

    placement = lcfg.placement
    bars = segments.bars_ok(cue) and placement != "near"
    n_seg = len(segments.pieces(cue["orig"]["text"])) if bars else 0
    per_seg = lambda key: cue.get(key) if n_seg and len(cue.get(key) or []) == n_seg else None
    seg_show, seg_type, pon = per_seg("parts_show"), per_seg("parts_type"), per_seg("parts_onscreen")
    force = cue.get("show_orig") if cue.get("show_orig") in ("on", "off") else None

    def orig_hidden(ly, k=None):
        """原文要不要显示（k = 第几段，None = 整条）：这一段手动指定的 > 整条手动指定的 > 画面上已有原文硬字幕就不显示。"""
        if ly.role != "original":
            return False
        f = (seg_show[k] if seg_show and k is not None else None) or force
        if f in ("on", "off"):
            return f == "off"
        if ly.show != "auto":
            return False
        return bool(pon[k]) if pon and k is not None else bool(cue.get("onscreen"))

    hidden = lambda ly: all(orig_hidden(ly, k) for k in range(n_seg)) if n_seg else orig_hidden(ly)
    has_orig_shown = any(ly.role == "original" and not hidden(ly) for _, ly, _ in layers)
    any_tr = any(_source_of(cue, ly, code)[0] for _, ly, code in layers if ly.role == "translation")
    fell_back = False
    texts = []  # [(原始图层下标, ly, 语言, 文字, 注音词的键)]
    for orig_idx, ly, code in layers:
        if hidden(ly):
            continue
        t, key = _source_of(cue, ly, code)
        if not t and ly.role == "translation" and not any_tr and not has_orig_shown and not fell_back:
            t, key, code = cue["orig"]["text"], "orig", cue["orig"]["lang"]  # 一条译文都没有时显示原文（只显示一次）
            fell_back = True
        if t and placement == "near":
            t = t.replace("｜", "")
        elif t and not bars and ly.role != "translation":  # 段数对不上：原文不按“｜”分，跟着译文的分屏按比例切
            t = t.replace("｜", " " if lang.get(code).word_based else "")
        if t:
            texts.append((orig_idx, ly, code, t, key))
    if not texts or all(ly.role == "transliteration" for _, ly, _, _, _ in texts):
        return []

    # 生效属性：单条显式定位（pos > align > near）> 版式设定（dock / near / bottom）> 自动
    cue_pos = _pos(cue)
    explicit_near = _near(cue)
    cue_align = _align_opt(cue)
    is_scroll_move = bool(
        getattr(profile, "scroll_move", False)
        and isinstance(cue.get("scroll"), dict)
        and not cue_pos
        and cue_align is None
    )
    eff_align = cue_align if cue_align is not None else (
        lcfg.align if placement == "dock" and not explicit_near and not cue_pos and not is_scroll_move else None
    )
    cue_ta = _text_align_opt(cue)
    eff_ta = cue_ta or (lcfg.text_align if lcfg.text_align != "auto" else None)
    cue_v = _vertical_opt(cue)
    if cue_v is not None:
        eff_v = cue_v
    elif lcfg.vertical == "vertical":
        eff_v = True
    elif lcfg.vertical == "horizontal":
        eff_v = False
    else:
        eff_v = None
    auto_telop_near = None
    if placement != "near" and not is_scroll_move and not explicit_near and not cue_pos and eff_align is None:
        auto_telop_near = _resolve_ocr_near(cue, ocr_rects)
    eff_near = explicit_near or (_rect(cue) if placement == "near" else auto_telop_near)
    telop_bound = bool(placement != "near" and (explicit_near or auto_telop_near))
    ass_layer = 1 if placement == "near" else 0
    kind = "info" if placement == "near" else "main"

    cue_ms = bool(cue["manual_start"]) if "manual_start" in cue else bool(cue.get("manual_time"))
    cue_me = bool(cue["manual_end"]) if "manual_end" in cue else bool(cue.get("manual_time"))
    cue_mt = bool(cue.get("manual_time") or cue_ms or cue_me)
    style_ov = cue.get("style_override") if isinstance(cue.get("style_override"), dict) else None
    # placement == "near" 或启用 scroll_move 的滚动字幕：整块一体排版/同步滚动，不按 max_lines 拆成多屏二次加速滚过
    if placement == "near" or is_scroll_move:
        lys, lidxs = [], []
        first_shown = ""
        for orig_idx, ly, code, t, key in texts:
            pack, opts = lang.get(code), _opts(cfg, code, style_ov)
            shown = pack.display(t, opts)
            if not first_shown:
                first_shown = shown
            if ly.role == "transliteration":
                lines = [shown]
            else:
                lines = pack.wrap(shown, _max_chars(ly, pack, opts, style_ov) + 4)
            words = tok.get("orig") if key == "orig" else tok.get("tr", {}).get(key)
            dec = _decorate(lines, ly, code, words, seen.setdefault((layout_name, orig_idx), set()), profile)
            if dec:
                lys.append((ly, code, dec))
                lidxs.append(orig_idx)
        if not lys:
            return []
        return [{
            "start": cue["start"], "end": cue["end"], "kind": kind, "placement": placement,
            "layout": layout_name, "type": cue.get("type"), "cue": cue.get("id"),
            "pos": _pos(cue), "near": eff_near, "rect": _rect(cue), "orig_cols": _orig_cols(cue),
            "vertical": eff_v, "align": eff_align, "text_align": eff_ta, "style_override": style_ov,
            "layers": lys, "layer_indices": lidxs, "ass_layer": ass_layer,
            "text": first_shown,  # 没折行的（竖排时按换行分列，同行空格留为列内间距）
            **({"scroll": cue["scroll"]} if isinstance(cue.get("scroll"), dict) else {}),
            **({"move_offset": mv_off} if (mv_off := _move_offset(cue)) is not None else {}),
            "sources": cue.get("sources", []), "onscreen": cue.get("onscreen", False),
            "manual_time": cue_mt, "manual_start": cue_ms, "manual_end": cue_me,
        }]

    # 主图层：第一个译文层（没有就第一个非转写层），决定怎么拆
    pi = next((i for i, x in enumerate(texts) if x[1].role == "translation"),
              next(i for i, x in enumerate(texts) if x[1].role != "transliteration"))
    _, p_ly, p_code, p_text, _ = texts[pi]
    p_pack, p_opts = lang.get(p_code), _opts(cfg, p_code, style_ov)
    p_pieces = [p for p in p_text.split("｜") if p.strip()] or [p_text]
    groups = []  # [(piece_index, [主图层行])]
    for k, piece in enumerate(p_pieces):
        chunks = _screens(p_pack, p_pack.display(piece, p_opts), _max_chars(p_ly, p_pack, p_opts, style_ov), profile.max_lines)
        groups += [(k, g) for g in chunks]
    weights = [max(1, sum(len(l) for l in g)) for _, g in groups]

    per_layer = []  # 每层每组的行（文字）
    for i, (_, ly, code, t, _) in enumerate(texts):
        if i == pi:
            per_layer.append([g for _, g in groups])
            continue
        pack, opts = lang.get(code), _opts(cfg, code, style_ov)
        pieces = [p for p in t.split("｜") if p.strip()]
        parts = []
        if len(pieces) == len(p_pieces):
            for k, piece in enumerate(pieces):
                sub = [w for (kk, _), w in zip(groups, weights) if kk == k]
                parts += pack.split(pack.display(piece, opts), [w / sum(sub) for w in sub])
        else:
            whole = pack.display(t.replace("｜", " " if pack.word_based else ""), opts)
            parts = pack.split(whole, [w / sum(weights) for w in weights])
        if ly.role == "transliteration":
            per_layer.append([[p] if p else [] for p in parts])  # 先保留原文，下面再转写
        else:
            per_layer.append([pack.wrap(p, _max_chars(ly, pack, opts, style_ov))[: profile.max_lines] if p else [] for p in parts])

    parts = cue.get("parts") if bars else None
    if parts and len(parts) == len(p_pieces):
        spans = []
        for k, (a, b) in enumerate(parts):
            ws = [w for (kk, _), w in zip(groups, weights) if kk == k]
            spans += [(b - a) * w / sum(ws) for w in ws]
    else:
        spans = [(cue["end"] - cue["start"]) * w / sum(weights) for w in weights]
    out, t0 = [], cue["start"]
    for gi, d in enumerate(spans):
        lys, lidxs = [], []
        for i, (orig_idx, ly, code, _, key) in enumerate(texts):
            lines = per_layer[i][gi]
            if not lines or (n_seg and orig_hidden(ly, groups[gi][0])):
                continue
            words = tok.get("orig") if key == "orig" else tok.get("tr", {}).get(key)
            dec = _decorate(lines, ly, code, words, seen.setdefault((layout_name, orig_idx), set()), profile)
            if dec:
                lys.append((ly, code, dec))
                lidxs.append(orig_idx)
        if lys:
            typ = (seg_type[groups[gi][0]] if seg_type and n_seg else None) or cue.get("type")
            seg_on = bool(pon[groups[gi][0]]) if (pon is not None and n_seg) else bool(cue.get("onscreen", False))
            seg_near = explicit_near
            seg_telop_bound = bool(explicit_near)
            if not seg_near and auto_telop_near and seg_on:
                seg_near = _resolve_ocr_near(cue, ocr_rects, span=(t0, t0 + d)) or auto_telop_near
                seg_telop_bound = bool(seg_near)
            raw_vtext = None
            if len(spans) == 1:
                first_lidx = lidxs[0]
                for orig_idx, _, code, t_raw, _ in texts:
                    if orig_idx == first_lidx:
                        pk = lang.get(code)
                        raw_vtext = pk.display(t_raw.replace("｜", " " if pk.word_based else ""), _opts(cfg, code, style_ov))
                        break
            out.append({
                "start": round(t0, 3), "end": round(t0 + d, 3), "kind": kind, "placement": placement,
                "layout": layout_name, "type": typ, "cue": cue.get("id"),
                "pos": _pos(cue), "near": seg_near, "rect": _rect(cue), "telop_bound": seg_telop_bound,
                "orig_cols": _orig_cols(cue) if len(spans) == 1 else 1,
                "vertical": eff_v, "align": eff_align, "text_align": eff_ta, "style_override": style_ov,
                "layers": lys, "layer_indices": lidxs, "ass_layer": ass_layer,
                **({"text": raw_vtext} if raw_vtext else {}),
                **({"scroll": cue["scroll"]} if isinstance(cue.get("scroll"), dict) else {}),
                **({"move_offset": mv_off} if (mv_off := _move_offset(cue)) is not None else {}),
                "sources": cue.get("sources", []), "onscreen": seg_on,
                "manual_time": cue_mt, "manual_start": False, "manual_end": False,
            })
        t0 += d
    if out:
        out[0]["manual_start"] = cue_ms
        out[-1]["manual_end"] = cue_me
    return out


def _decorate(lines, ly, code, words, seen, profile):
    """文字行 → 块行：注音层加上注音，转写层换成转写文字。"""
    pack = lang.get(code)
    if ly.role == "transliteration":
        if not words:
            _warn(("nowords", code), "提示：没有注音数据（未安装注音依赖？），转写层跳过")
            return []
        covered = []
        for line in ruby.chunkify(lines, words):
            for ch in line:
                if ch["key"] and ch["key"][0] not in covered:
                    covered.append(ch["key"][0])
        text = pack.transliterate([words[i] for i in covered], ly.tone)
        return [[(l, None)] for l in lang.get("en").wrap(text, _max_chars(ly, pack, {}))[: profile.max_lines]]
    cfg = ly.annotate
    if cfg.kind == "none" or cfg.kind not in pack.annotations or not words:
        if cfg.kind != "none" and cfg.kind in pack.annotations and not words:
            _warn(("nowords", code), "提示：没有注音数据（未安装注音依赖？），本次不注音")
        return [[(l, None)] for l in lines]
    out = []
    done = set()  # 一段底字只注一次（跨行时注在第一次出现处）
    firsts = {}   # 词 → 本组里第一次出现的位置
    for line in ruby.chunkify(lines, words):
        cur = []
        for ch in line:
            rt = None
            if ch["key"] and ch["key"] not in done:
                wi, si = ch["key"]
                word, seg = words[wi], words[wi]["segs"][si]
                first = word["t"] not in seen and firsts.setdefault(word["t"], wi) == wi
                if len(seg) > 1 and pack.ruby_visible(word, cfg, first):
                    rt = pack.ruby_text(seg, cfg)
                done.add(ch["key"])
            if rt is None and cur and cur[-1][1] is None:
                cur[-1] = (cur[-1][0] + ch["text"], None)
            else:
                cur.append((ch["text"], rt))
        out.append(cur)
    for line in ruby.chunkify(lines, words):  # 记下这一组出现过的词（scope = first）
        for ch in line:
            if ch["key"]:
                seen.add(words[ch["key"][0]]["t"])
    return out


def _resolve_overlaps(items, min_dur=0.6, merge=False):
    """台词不叠着显示：后一句开始时前一句结束。
    几乎同时开始的（不到 min_dur 秒）是同时出现的不同字幕（两个人同时说、旁白和画面上的台词同时出现），按输出方案的选择：
    - 分开（默认）：各自成块、各自的时间，同时显示（排版时上下错开，见 render/ass.place）；
    - merge：合成一屏，一条接一条地放——每条的译文和原文仍挨在一起，不按图层把几条的译文、原文分开堆。"""
    out = []
    for c in sorted(items, key=lambda c: (c["start"], c["end"])):
        prev = out[-1] if out else None
        if merge and prev and c["start"] < prev["end"] - 0.05 and c["start"] - prev["start"] < min_dur:
            prev["layers"] = prev["layers"] + c["layers"]
            prev["layer_indices"] = prev.get("layer_indices", []) + c.get("layer_indices", [])
            prev["end"] = max(prev["end"], c["end"])
            prev["sources"] = prev.get("sources", []) + c.get("sources", [])
            continue
        for p in out:
            if p.get("manual_end") or p["end"] <= c["start"] or c["start"] - p["start"] < min_dur:
                continue
            ov = p["end"] - c["start"]
            # 仅修剪顺序交替台词的首尾短尾影（<=0.8s 且后句结束不早于前句）；真正持续并发/抢话保留各自时间做 2D 排布
            if ov <= 0.8 and c["end"] >= p["end"] - 0.05:
                p["end"] = c["start"]
        out.append(dict(c))
    return out


def _extend_short(items, min_dur, blockers=()):
    """太短的字幕往后延长，但不盖到下一句（含同为主台词流的画面绑定硬字幕 blockers），
    且尊重用户手动调过的时间（manual_time=True 不再静默拉长，保证所见即所得）。"""
    if not items or min_dur <= 0:
        return items
    starts = sorted(x["start"] for x in (*items, *blockers))
    n = len(starts)
    for a in items:
        if a.get("manual_time"):
            continue
        want = a["start"] + min_dur
        if a["end"] >= want:
            continue
        # 找第一条在 a 结束之后（含紧邻）开始的主台词起点，避免把 a 延长跨进下一句
        idx = bisect_left(starts, a["end"] - 1e-6)
        while idx < n and starts[idx] <= a["start"] + 1e-6:
            idx += 1
        next_s = starts[idx] if idx < n else None
        a["end"] = round(max(a["end"], min(want, next_s) if next_s is not None else want), 3)
    return items


def _is_asr_only(item) -> bool:
    """是否完全来自语音识别（物理发声时间，无广播字幕/画面字自带的阅读留白）。"""
    srcs = item.get("sources") or []
    return bool(srcs) and all(str(s).startswith("a") for s in srcs)


def apply_reading_buffer(items, lead_in: float = 0.08, lead_out: float = 0.35, min_gap: float = 0.05):
    """在翻译结果落盘前（审校页展示之前）一次性施加温和阅读缓冲，确保审校页与导出字幕所见即所得（WYSIWYG）。"""
    if not items or (lead_in <= 0 and lead_out <= 0):
        return items
    n = len(items)
    orig = [(it["start"], it["end"]) for it in items]
    for i, it in enumerate(items):
        if it.get("onscreen") or not _is_asr_only(it):
            continue
        s, e = orig[i]
        prev_end = orig[i - 1][1] if i > 0 else None
        next_start = orig[i + 1][0] if i + 1 < n else None

        if lead_in > 0:
            if prev_end is None:
                it["start"] = round(max(0.0, s - lead_in), 3)
            elif s >= prev_end + min_gap:
                avail = s - prev_end - min_gap
                prev_pads = i > 0 and _is_asr_only(items[i - 1]) and not items[i - 1].get("onscreen")
                if prev_pads and lead_out > 0 and avail < lead_in + lead_out:
                    pad_in = min(lead_in, max(0.0, avail - min(lead_out, avail * 0.75)))
                else:
                    pad_in = min(lead_in, avail)
                if pad_in > 0.005:
                    it["start"] = round(max(0.0, s - pad_in), 3)

        if lead_out > 0:
            if next_start is None:
                it["end"] = round(e + lead_out, 3)
            elif next_start >= e + min_gap:
                avail = next_start - e - min_gap
                next_pads = i + 1 < n and _is_asr_only(items[i + 1]) and not items[i + 1].get("onscreen")
                if next_pads and lead_in > 0 and avail < lead_in + lead_out:
                    pad_out = min(lead_out, avail * 0.75)
                else:
                    pad_out = min(lead_out, avail)
                if pad_out > 0.005:
                    it["end"] = round(e + pad_out, 3)
    return items
