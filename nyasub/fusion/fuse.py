"""三路融合（规则版，不需要大模型）。

- 字幕 subs：文字最可信。
- 画面字 ocr：和字幕整句重复的去掉；其余统一作为客观画面字保留（不再在规则层硬猜 telop / info，
  也不再拿画面字的时间占框去屏蔽语音），交由 organize 大模型结合语义、坐标与画面统一判定台词还是说明。
  字幕和画面字同时存在时两者都保留——这正是“半句字幕、半句画面字”以及“旁白与画面说明牌共存”的情况。
- 语音 asr：能被字幕解释、或整句字面已被同期画面字完整说出的零歧义重复丢掉（附为参考或校准时间）；
  其余语音一律放行交给 organize 裁决。
产出的 items 交给大模型做最终的合并 / 纠错 / 翻译；cues 是不经过大模型的原文合并字幕。
"""
import re
from difflib import Match, SequenceMatcher

from ..textutil import covered, full_sim, norm, overlap, sim

# 字幕里不是“说话”的部分：（笑い声）（競りの声）这类括号说明、♪♬〜 音乐记号、➡ 接续符号
_NOT_SPEECH = re.compile(r"[（(\[［【][^）)\]］】]*[）)\]］】]|[♪♬〜～➡→]")


def spoken(text):
    """字幕里真正说出来的话（去掉说话人标注、音效 / 音乐说明）。"""
    return _NOT_SPEECH.sub("", text or "").strip()


def music_only(text):
    """只有音乐记号的字幕（「♬〜」）：只是告诉观众在放音乐，一挂十几秒，不翻译、不显示；后面带歌词的不算。"""
    return bool(re.search(r"[♪♬]", text or "")) and not re.sub(r"[♪♬〜～\s]", "", text)


def _concat(items, t0, t1, slack=0.0):
    hit = [x for x in items if overlap(x["start"] - slack, x["end"] + slack, t0, t1) > 0]
    return hit, "".join(x["text"] for x in hit)


def _coverage(intervals, t0, t1):
    segs = sorted((max(a, t0), min(b, t1)) for a, b in intervals if b > t0 and a < t1)
    total, cur0, cur1 = 0.0, None, None
    for a, b in segs:
        if cur1 is None or a > cur1:
            if cur1 is not None:
                total += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None:
        total += cur1 - cur0
    return total / max(1e-6, t1 - t0)


def _logo_ids(events, duration):
    """台标 / 水印：顶部同一小块位置反复出现、累计时间很长。OCR 每次认成不同的字，所以只按位置判断。"""
    cand = [e for e in events if e["rect"][3] < 0.2]
    limit = max(30.0, duration * 0.02)
    out = set()
    for e in cand:
        x0, y0, x1, y1 = e["rect"]
        total = 0.0
        for f in cand:
            a0, b0, a1, b1 = f["rect"]
            if abs((a0 + a1) - (x0 + x1)) < 0.04 and abs((b0 + b1) - (y0 + y1)) < 0.04 \
                    and abs((a1 - a0) - (x1 - x0)) < 0.05 and abs((b1 - b0) - (y1 - y0)) < 0.03:
                total += f["end"] - f["start"]
        if total > limit:
            out.add(e["id"])
    return out


def _bottom_center(e):
    x0, y0, x1, y1 = e["rect"]
    return e["zone"] == "bottom" and abs((x0 + x1) / 2 - 0.5) < 0.12


def _is_junk(e, pack):
    n = e["text"].replace("\n", "")
    dur = e["end"] - e["start"]
    if not norm(n):
        return True  # 纯标点、空白或空串
    if e.get("kind") != "caption" and not pack.meaningful.search(n) and len(n) <= 8:
        return True  # 未经整帧确认为叠加字幕的短非本语文字：招牌、标签、OCR 噪声
    if dur < 1.0 and not _bottom_center(e):
        return True  # 一闪而过的背景文字
    return False


def _rescued_titles(ocr_events):
    """视觉复核偶尔把标题卡（打在木纹、水面这类有纹理的背景上）判成实物上的字。同一集里同样的字、差不多的位置
    别处判成了叠加字幕的，这条也算叠加字幕；和它同时出现、挨着的（标题卡的另一行“ナマコ”）一起算。返回这些 id。"""
    caps = [e for e in ocr_events if e.get("kind") == "caption"]
    scene = [e for e in ocr_events if e.get("kind") == "scene"]
    mid = lambda r: ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)

    def same_spot(a, b):
        (ax, ay), (bx, by) = mid(a["rect"]), mid(b["rect"])
        return abs(ax - bx) < 0.06 and abs(ay - by) < 0.06

    def touching(a, b):
        pad = 0.5 * min(a["rect"][3] - a["rect"][1], b["rect"][3] - b["rect"][1])
        ra, rb = a["rect"], b["rect"]
        return ra[0] < rb[2] + pad and rb[0] < ra[2] + pad and ra[1] < rb[3] + pad and rb[1] < ra[3] + pad

    saved = [e for e in scene if any(full_sim(e["text"], c["text"]) >= 90 and same_spot(e, c) for c in caps)]
    saved += [e for e in scene if e not in saved
              and any(abs(e["start"] - s["start"]) < 1.5 and touching(e, s) for s in saved)]
    return {e["id"] for e in saved}


def prefilter(ocr_events, duration, pack):
    """标记不需要的画面字：台标 / 水印、杂讯、视觉大模型判定的实物上的字（招牌、地图、包装…）。"""
    logos = _logo_ids(ocr_events, duration or max((e["end"] for e in ocr_events), default=0))
    titles = _rescued_titles(ocr_events)
    split_frags = _rescued_split_frags(ocr_events, logos, pack)
    for e in ocr_events:
        e.pop("dropped", None)
        if e["id"] in logos:
            e["dropped"] = "logo"
        elif e.get("ruby_of"):  # 振假名：已经并到下面那条上（sources/ocr.attach_ruby）
            e["dropped"] = "ruby"
        elif _is_junk(e, pack) and e["id"] not in split_frags:
            e["dropped"] = "junk"
        elif e.get("kind") == "scene" and e["id"] not in titles:
            e["dropped"] = "scene"
        e["prefiltered"] = e.get("dropped") in ("logo", "junk", "ruby")  # 台标和杂讯不用送去视觉复核


def _caption_lines(ocr_events, asr, pack, asr_th):
    """识别时把背景上的字（地图、报纸、海报）和下面的硬字幕连成了一个框，整框被判成实物上的字丢掉，
    硬字幕那一行也跟着没了。丢掉的框里逐行看：底部居中、和同一时间的语音对得上的那几行留下来当画面字
    （位置换成那几行的，时间收到对上的那段语音），别的行照旧丢掉。返回留下来的个数。"""
    n = 0
    for e in ocr_events:
        pieces = e.get("pieces") or []
        if e.get("dropped") != "scene" or e.get("vertical") or len(pieces) < 2:
            continue
        a_hit, a_text = _concat(asr, e["start"], e["end"])
        if not a_text:
            continue
        said_line = [p for p in pieces if p[1] >= 0.7 and len(norm(p[4])) >= 3 and pack.meaningful.search(p[4])
                     and sim(p[4], a_text) >= asr_th]
        lines = [p for p in said_line if abs((p[0] + p[2]) / 2 - 0.5) < 0.12]
        # 两行字幕左对齐时，短的那行不居中（「(ワニが)ほんと好き」在「お正月くらいしか食べられないから」上面）：
        # 和留下的某行左边对齐、上下紧挨着的也是这条字幕
        grew = True
        while lines and grew:
            grew = False
            for p in said_line:
                if p not in lines and any(abs(p[0] - q[0]) <= 0.03 and max(p[1], q[1]) - min(p[3], q[3]) <= (q[3] - q[1])
                                          for q in lines):
                    lines.append(p)
                    grew = True
        if not lines or len(lines) == len(pieces):
            continue
        lines.sort(key=lambda p: p[1])
        text = "\n".join(p[4] for p in lines)
        said = [a for a in a_hit if sim(a["text"], text) >= asr_th] or a_hit
        rect = [round(min(p[0] for p in lines), 4), round(min(p[1] for p in lines), 4),
                round(max(p[2] for p in lines), 4), round(max(p[3] for p in lines), 4)]
        e["caption"] = {"text": text, "rect": rect, "from": e["text"]}
        e.update(text=text, rect=rect, lines=len(lines), zone="bottom",
                 start=round(max(e["start"], min(a["start"] for a in said) - 0.3), 3),
                 end=round(min(e["end"], max(a["end"] for a in said) + 0.5), 3))
        e.pop("dropped")
        _make_room(e, ocr_events)
        n += 1
    return n


def _make_room(e, ocr_events):
    """救回来的字幕行时间是整框（背景上的字）出现的时间、只按语音收了一下，常比这一行真正出现得早 / 晚：
    同一位置同时还有另一条硬字幕（「自分の性別がわからないとか」之后才是框里的「決めたくないとか」）时，
    这一行不可能同时在那儿，时间让开那一条，免得排到它前面。让开后剩不到 0.5 秒的不动。"""
    r = e["rect"]
    for o in ocr_events:
        if o is e or o.get("dropped") or o.get("vertical"):
            continue
        q = o["rect"]
        if min(r[2], q[2]) - max(r[0], q[0]) <= 0 or min(r[3], q[3]) - max(r[1], q[1]) <= 0:
            continue
        if overlap(e["start"], e["end"], o["start"], o["end"]) <= 0:
            continue
        if o["start"] <= e["start"] + 0.3:
            if e["end"] - o["end"] >= 0.5:
                e["start"] = round(o["end"], 3)
        elif o["start"] - e["start"] >= 0.5:
            e["end"] = round(o["start"], 3)


def _mostly_said(text, said, strict=False):
    """画面字的内容字幕基本都说到了：绝大部分出现在字幕里，或只有很短的单位/数字写法差异（“1kg”和“１キロ”）。
    非底部居中的标题 / 说明卡（strict=True）很容易和旁白共用关键词（「追憶のアジサイ」对「アジサイと…」），
    不能靠“未命中 ≤ 3 字”放宽，只拦几乎整句一致的；底部台词花字（strict=False）门槛略宽。"""
    cov = covered(text, said)
    if cov >= (0.8 if strict else 0.6):
        return True
    a, b = norm(text), norm(said)
    hit = {i for x in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if x.size >= 2
           for i in range(x.a, x.a + x.size)}
    miss = [ch for i, ch in enumerate(a) if i not in hit and ch.isalnum()]
    if cov >= 0.5 and 1 <= len(miss) <= 3 and all(ch.isascii() for ch in miss):
        return True  # 如 "1kg ＝ 8,000円" vs "１キロ８，０００円"（仅单位/英文缩写差几个 ASCII 字符）
    return not strict and len(a) >= 10 and len(miss) <= 2


_INTERJ = re.compile(r"^[ぁ-ゖー]{1,3}$")


def _content(speech):
    """语音里有内容的部分：去掉标点隔开的“ね。そう、あ、…うん”这种三个字以内的纯平假名语气词、应答。"""
    return "".join(p for p in re.split(r"[、。，,．.！？!?…\s]+", speech or "") if p and not _INTERJ.match(p))


def _share(speech, texts):
    """speech 有多少比例的字出现在这几条字里（每条分别对，按至少两个字连续相同的片段算；
    几条按时间排的先后不一定是说的先后，不能拼起来对）。"""
    a = norm(speech)
    if not a:
        return 1.0
    hit = set()
    for t in texts:
        for x in SequenceMatcher(None, a, norm(t), autojunk=False).get_matching_blocks():
            if x.size >= 2:
                hit.update(range(x.a, x.a + x.size))
    return len(hit) / len(a)


def _latin(text):
    """大半是拉丁字母（英文）。"""
    t = [ch for ch in norm(text) if ch.isalnum()]
    return bool(t) and sum(ch.isascii() and ch.isalpha() for ch in t) * 2 >= len(t)


def _unrelated(speech, hit):
    """同时只有画面字（没有广播字幕）、语音和画面字只是碰巧撞上一两个字（重叠度很低）、
    去掉语气词还有至少 4 个字：是画面字之外的另一句话（片尾标题卡或预告角标挂着，旁白说“ぜひご覧ください”“美しい街並みから”），
    附到画面字上当参考就丢了，单独成条放行给 organize。
    有广播字幕的地方，字幕没打的话是电视台有意不打的，照旧；英文的话配日文画面字
    （“Good night”和「グッドナイト」）是翻译关系、写法不同对不上，也照旧。"""
    c = _content(speech)
    texts = [x["text"] for x in hit]
    return (not any(x["src"] == "subs" for x in hit) and len(norm(c)) >= 4 and _share(c, texts) < 0.35
            and not _latin(speech) and not any(_latin(t) for t in texts))


def _quoted(text, speech):
    """画面字只是这句话里的几个字：几乎整个出现在语音里，而且不到语音（去掉语气词）的一半长（「刀剣」之于
    “刀剣の波紋や、切子の繊細な手仕事など…”）。和语音差不多长的（方言硬字幕、听错了几个字，
    「踊り食いね」之于“ね。そう、あ、踊り食いね、うん。”）不算。"""
    t = norm(text)
    return len(t) >= 2 and len(t) * 2 <= len(norm(_content(speech))) and covered(text, speech) >= 0.8


def _drop_vlm_dups(ocr_events, gap=1.0):
    """视觉复核“补出本地漏掉的字”时，模型给的框偶尔不对（框到了旁边没字的地方），本地明明认出了同一句，
    却当成漏掉的补了一条：位置不对，时间按那个框找也早了（「命日にお経さ読んで…」早出来 1.4 秒，盖住前一句）。
    和本地认出的某条字一样、时间重叠或相隔不到 1 秒的，丢掉补出来的这条，以本地的时间和位置为准。"""
    local = [e for e in ocr_events if e.get("found_by") != "vlm" and not e.get("dropped")]
    for e in ocr_events:
        t = norm(e["text"])
        if e.get("found_by") != "vlm" or e.get("dropped") or len(t) < 4:
            continue
        if any(full_sim(o["text"], e["text"]) >= 90 and o["start"] - gap <= e["end"] and e["start"] <= o["end"] + gap for o in local):
            e["dropped"] = "dup_vlm"


def _rect_area(r):
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _same_place(a, b, th=0.6):
    """两个框大半重合（交集占小的那个的 th 以上）。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return small > 0 and ix * iy >= th * small


def _same_box_static(a, b):
    """静态画面字严格同框：不仅重叠度高，而且宽高尺度一致（排除不同长短的两句居中台词）。"""
    wa, ha = a[2] - a[0], a[3] - a[1]
    wb, hb = b[2] - b[0], b[3] - b[1]
    if min(wa, ha, wb, hb) <= 0:
        return False
    return _same_place(a, b, th=0.75) and 0.75 <= wa / wb <= 1.33 and 0.75 <= ha / hb <= 1.33


def _rescued_split_frags(ocr_events, logos, pack, max_gap=3.0):
    """被动画遮挡或背景变化切碎的静态说明字前半/后半截（如地图上的「静岡市」先认出 0.9s，断档 2.7s 后又在同一框认出 4.1s）：
    单独看不足 1.0s 会被 _is_junk 误杀；若 3 秒内同一像素框有高置信同字伙伴且合并跨度够长，保留下来交给 _join_split 缝合。"""
    cands = [e for e in ocr_events if e["id"] not in logos and not e.get("ruby_of") and not e.get("moving")
             and len(norm(e.get("text") or "")) >= 2 and pack.meaningful.search((e.get("text") or "").replace("\n", ""))]
    cands.sort(key=lambda e: e["start"])
    saved = set()
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            d_gap = b["start"] - a["end"]
            if d_gap > max_gap:
                break
            if d_gap < -0.05 or max(b["end"], a["end"]) - min(a["start"], b["start"]) < 1.2:
                continue
            if min(a.get("score", 1.0), b.get("score", 1.0)) < 0.85:
                continue
            if full_sim(a["text"], b["text"]) >= 95 and _same_box_static(a["rect"], b["rect"]):
                saved.add(a["id"])
                saved.add(b["id"])
    return saved


def _is_centered_retypeset(head, e) -> bool:
    """判断后一条以 head 为前缀的画面字是否是“换了一张居中重排的新字幕卡”（如前人说「寒なった」停留 1.5s 后，
    下一人接话「寒なったね」左右对称外扩重排），而非固定起始边单向延伸的逐字打字机动画。"""
    if head.get("vertical") or e.get("vertical"):
        return False
    if e["start"] < head["end"] - 0.10 or (head["end"] - head["start"]) < 1.0:
        return False
    hx0, _, hx1, _ = head["rect"]
    ex0, _, ex1, _ = e["rect"]
    d_left = hx0 - ex0
    d_right = ex1 - hx1
    if d_left < 0.008 or d_right < 0.008:
        return False
    if not (0.35 <= d_left / d_right <= 2.85):
        return False
    return abs(((hx0 + hx1) - (ex0 + ex1)) * 0.5) <= 0.025


def _is_two_distinct_utterances(p, e, asr, pack) -> bool:
    """判断前后紧接的两条同位画面字 p → e 是否在音频里对应了“先后完整念出两遍”的独立发声：
    - 真打字机渐显或背景切换断轨（如「昆虫が」→「昆虫が 国とか…」、「国連が…」前半→后半）在原声里整句只念一遍，后半时段不会从头重念 p；
    - 两人接话/复述或同人连说两遍（如 #283「寒なった」→「寒なったね」）则在 p 时段已念完一遍 p，紧接着在 e 时段又从头完整念出 e（含重念 p 主干）。"""
    if not asr or e["start"] < p["end"] - 0.15:
        return False
    p_fn = pack.phonetic_norm if pack is not None else norm
    pp = p_fn(p["text"])
    ep = p_fn(e["text"])
    if len(pp) < 2 or len(ep) < 2:
        return False
    t_lo, t_hi = p["start"] - 0.35, e["end"] + 0.35
    near_asr = [a for a in asr if a["end"] >= t_lo and a["start"] <= t_hi]
    if not near_asr:
        return False
    stream = []  # [(phonetic_char, t_mid)]
    for a in near_asr:
        if pack is not None:
            for u in _build_asr_units(a, pack):
                if not u["p"]:
                    continue
                um = 0.5 * (u["s"] + u["e"])
                for ch in u["p"]:
                    stream.append((ch, um))
        else:
            an = norm(a.get("text") or "")
            if not an:
                continue
            a0, a1 = float(a["start"]), float(a["end"])
            for k, ch in enumerate(an):
                stream.append((ch, a0 + (a1 - a0) * (k + 0.5) / len(an)))
    if not stream:
        return False
    p_cut = min(p["end"] + 0.10, e["start"] + 0.15)
    p_toks = [i for i, (_, tm) in enumerate(stream) if p["start"] - 0.35 <= tm <= p_cut]
    if not p_toks:
        return False
    p_str = "".join(stream[i][0] for i in p_toks)
    p_blocks = [b for b in SequenceMatcher(None, pp, p_str, autojunk=False).get_matching_blocks() if b.size >= 2]
    p_hit = sum(b.size for b in p_blocks)
    if p_hit < max(2, int(0.65 * len(pp))):
        return False
    last_p_idx = max(p_toks[b.b + b.size - 1] for b in p_blocks)
    e_toks = [i for i in range(last_p_idx + 1, len(stream)) if e["start"] - 0.25 <= stream[i][1] <= e["end"] + 0.35]
    if not e_toks:
        return False
    e_str = "".join(stream[i][0] for i in e_toks)
    e_hit = sum(b.size for b in SequenceMatcher(None, ep, e_str, autojunk=False).get_matching_blocks() if b.size >= 2)
    re_p_hit = sum(b.size for b in SequenceMatcher(None, pp, e_str, autojunk=False).get_matching_blocks() if b.size >= 2)
    return e_hit >= max(2, int(0.65 * len(ep))) and re_p_hit >= max(2, int(0.60 * len(pp)))


def _join_split(ocr_events, gap=0.5, asr=(), pack=None):
    """同一行画面字被识别切成前后两条（「国連が昆虫食は世界の飢えを救う」31:16.9–20.2 和 20.2–21.3，背景一变跟踪就断了）：
    同一个位置、字一样、前后接着的，合成一条（时间接上），后面那条按重复去掉，否则同一句会显示、翻译两遍。
    静态画面字因局部动画/背景闪烁漏检 1~3 秒断成两截的（如「静岡市」或长句硬字幕中间掉 1.2s），在严格同框同字且中间无异文插入时同样缝合；
    底部居中的短应答（< 8 字，如连说两遍「そうそう」）仍只按 0.5 秒紧邻合并，绝不把真说两遍的短句吞掉。
    逐字出现的字幕先认出前半截（「昆虫が」→「昆虫が 国とか世界を救っちゃう」、「今では」→「今では 似たような…」）：
    前半截并进后面完整的那条（开始时间提前），否则前半截单独译一遍，“昆虫｜昆虫能拯救…”。"""
    ordered = sorted(ocr_events, key=lambda e: e["start"])

    def has_intervening(p, e):
        t0, t1 = p["end"], e["start"]
        if t1 - t0 <= gap:
            return False
        for m in ordered:
            if m is p or m is e:
                continue
            if m["start"] >= t1 - 0.05:
                break
            if m["end"] > t0 + 0.05 and len(norm(m["text"])) >= 2 and _same_place(p["rect"], m["rect"], th=0.5) \
                    and full_sim(p["text"], m["text"]) < 80:
                return True
        return False

    kept = []
    for e in ordered:
        a = norm(e["text"])
        # 允许同一位置、文字几乎相同的静态画面字在时间重叠时直接合一（如跨帧分别复核的两段片名大框，或粘了背景移动旗帜的小残框落在大框内）
        near = [
            p for p in reversed(kept)
            if e["start"] - p["end"] <= gap and p["start"] <= e["end"] + gap and _same_place(p["rect"], e["rect"])
            and (
                e["start"] - p["end"] >= -0.05
                or (not p.get("moving") and (not e.get("moving") or (not e.get("scroll") and _rect_area(e["rect"]) <= 0.6 * _rect_area(p["rect"]))))
            )
        ]
        prev = next(
            (p for p in near if len(a) >= 2 and full_sim(p["text"], e["text"]) >= 90
             and not _is_two_distinct_utterances(p, e, asr, pack)),
            None,
        )
        if prev is None and not e.get("moving") and len(a) >= (8 if _bottom_center(e) else 2):
            max_g = 2.0 if _bottom_center(e) else 3.0
            far = [p for p in reversed(kept)
                   if not p.get("moving") and gap < e["start"] - p["end"] <= max_g
                   and _same_box_static(p["rect"], e["rect"]) and full_sim(p["text"], e["text"]) >= 95
                   and not has_intervening(p, e)
                   and not _is_two_distinct_utterances(p, e, asr, pack)]
            prev = far[0] if far else None
        if prev:
            prev["start"] = round(min(prev["start"], e["start"]), 3)
            prev["end"] = round(max(prev["end"], e["end"]), 3)
            if not e.get("moving") and _rect_area(e["rect"]) > _rect_area(prev["rect"]) * 0.8:
                prev["rect"] = [
                    round(min(prev["rect"][0], e["rect"][0]), 4),
                    round(min(prev["rect"][1], e["rect"][1]), 4),
                    round(max(prev["rect"][2], e["rect"][2]), 4),
                    round(max(prev["rect"][3], e["rect"][3]), 4),
                ]
                prev["card_rect"] = list(prev["rect"])
            prev["card_span"] = [prev["start"], prev["end"]]
            if prev.get("ocr_check") and not e.get("ocr_check"):
                prev.pop("ocr_check", None)
                prev.pop("unverified", None)
            e["dup_of"] = [prev["id"]]
            e["merged_into"] = prev["id"]
            continue
        head = next(
            (p for p in near if 2 <= len(norm(p["text"])) < len(a) and a.startswith(norm(p["text"]))
             and not _is_centered_retypeset(p, e)
             and not _is_two_distinct_utterances(p, e, asr, pack)),
            None,
        )
        if head:
            kept.remove(head)
            e["start"] = round(min(e["start"], head["start"]), 3)
            e["end"] = round(max(e["end"], head["end"]), 3)
            e["card_span"] = [e["start"], e["end"]]
            head["dup_of"] = [e["id"]]
            head["merged_into"] = e["id"]
        kept.append(e)
    return kept


def _caption_block(pieces):
    """一框里的字幕那几行：底部居中的行，加上和它左边对齐、上下紧挨着的行（两行左对齐时短的那行不居中）。"""
    lines = [p for p in pieces if p[1] >= 0.8 and abs((p[0] + p[2]) / 2 - 0.5) < 0.12]
    grew = True
    while lines and grew:
        grew = False
        for p in pieces:
            if p not in lines and p[1] >= 0.7 and any(abs(p[0] - q[0]) <= 0.03 and max(p[1], q[1]) - min(p[3], q[3]) <= (q[3] - q[1])
                                                      for q in lines):
                lines.append(p)
                grew = True
    return lines


def _split_supers(ocr_events, pack):
    """识别时把人名条（「「ふすべ漬け」づくりの名人 吉田和子さん」，在字幕右上方）和下面的字幕连成了一框：
    整框会被当成一句台词翻译（“雪菜烫腌名手 吉田和子｜以前哪儿都是…”）。字幕那几行和上面不居中的另一块字分成两条，
    上面那块另起一条（编号加 n）。上面那块得像人名条（「…さん」「（82）」结尾）；字是模型改过的（和各块的字对不上）就不拆。"""
    out = []
    for e in ocr_events:
        out.append(e)
        pieces = e.get("pieces") or []
        if e.get("vertical") or len(pieces) < 2 or norm(e["text"]) != norm("".join(p[4] for p in pieces)):
            continue
        cap = _caption_block(pieces)
        rest = [p for p in pieces if p not in cap]
        if not cap or not rest:
            continue
        top = min(p[1] for p in cap)
        if any(p[3] > top + 0.01 or abs((p[0] + p[2]) / 2 - 0.5) < 0.12 for p in rest):
            continue  # 另一块不全在字幕上面，或者也居中（两三行居中的字幕、标题）：是一整块
        if not (pack.name_super and pack.name_super.search("\n".join(p[4] for p in rest))):
            continue  # 上面那块不像人名条：多半是另一个人的话（两人对话各占一行、错开放），还是一整块
        box = lambda ps: [round(min(p[0] for p in ps), 4), round(min(p[1] for p in ps), 4),
                          round(max(p[2] for p in ps), 4), round(max(p[3] for p in ps), 4)]
        cap.sort(key=lambda p: p[1])
        rest.sort(key=lambda p: (p[1], p[0]))
        from ..sources.ocr import _zone
        sup = dict(e, id=e["id"] + "n", text="\n".join(p[4] for p in rest), rect=box(rest), pieces=rest, lines=len(rest))
        sup["zone"] = _zone(sup["rect"], False)
        e.update(text="\n".join(p[4] for p in cap), rect=box(cap), pieces=cap, lines=len(cap), zone="bottom")
        out.append(sup)
    return out


def _drop_misread(ocr_events, pack, gap=0.5):
    """本地只认出几个乱码（「ER」）的地方，模型读出了一整句、和同一位置紧挨着的另一条差不多（字幕淡出那一刻，
    模型把正在消失的「NHKニュース 穴水町で…」编成了「NHKニュース 九州で…」）：是那一条的重复，去掉。
    方向保护：参照条目 o 的框面积与持续时长不得显著小于被淘汰条目 e，防止粘了背景乱码的短小残框借 _same_place 小面积分母反向杀掉完整大主框。"""
    for e in ocr_events:
        loc = e.get("text_local")
        if e.get("dropped") or e.get("found_by") == "vlm" or loc is None or len(norm(e["text"])) < 6 \
                or (pack.meaningful.search(loc) and len(norm(loc)) > 3):
            continue
        e_area = max(1e-6, _rect_area(e["rect"]))
        e_dur = max(0.05, e["end"] - e["start"])
        if any(o is not e and not o.get("dropped") and o["start"] - gap <= e["end"] and e["start"] <= o["end"] + gap
               and _same_place(o["rect"], e["rect"]) and sim(o["text"], e["text"]) >= 70
               and len(norm(o["text"])) >= len(norm(e["text"])) * 0.85
               and _rect_area(o["rect"]) >= 0.5 * e_area
               and (o["end"] - o["start"]) >= 0.5 * e_dur for o in ocr_events):
            e["dropped"] = "dup_vlm"


def _staggered(a, b, shift=0.8):
    """两条时间前后错开（头尾朝同一方向偏移、互不包含，且中点相差至少 shift 秒）：
    典型场景是 A 说一句（画面字）后 B 紧接着复述 / 反问（广播字幕），尾韵重叠但不是同一句话。"""
    ds, de = a["start"] - b["start"], a["end"] - b["end"]
    if ds * de <= 0:  # 一条包住另一条：属于同一次出现
        return False
    mid_diff = abs((a["start"] + a["end"]) - (b["start"] + b["end"])) / 2
    return mid_diff >= shift


def _is_ruby_like(top_e, bot_e):
    """顶部短纯假名小字（如振假名「はたたがみ」/「まつろ」在汉字上方）：不并入卡片正文。"""
    t = norm(top_e.get("text") or "")
    if not t or len(t) > 8:
        return False
    ha = top_e["rect"][3] - top_e["rect"][1]
    hb = bot_e["rect"][3] - bot_e["rect"][1]
    if ha >= 0.6 * max(hb, 1e-4):
        return False
    return all("\u3040" <= ch <= "\u30FF" or ch in "ー・" for ch in t)


def _group_layout_cards(ocr_events):
    """版面卡片聚类（空间版面结构与时间渐显解耦）：
    - 仅合并“空间紧邻（对齐 + 净距 <= 0.35×字高/字宽）且同生同灭（|Δstart|<=0.35s 且 |Δend|<=0.35s）”的静态画面字，
      在进入 fuse 分类前先合成一张完整卡片（防止同一张卡的上行判 info、下行判 telop 被撕裂）；
    - 先后出现但同灭的（逐行渐显）保持各自独立事件，不提前合并剧透；
    - 空间相隔较远的（如地图多地标）绝不合并；合并后文字严格按几何阅读顺序（横排自上而下，竖排自右向左）拼接。"""
    if len(ocr_events) < 2:
        return ocr_events
    n = len(ocr_events)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = ocr_events[i]
        if a.get("moving") or a.get("ruby_of"):
            continue
        for j in range(i + 1, n):
            b = ocr_events[j]
            if b.get("moving") or b.get("ruby_of"):
                continue
            if bool(a.get("vertical")) != bool(b.get("vertical")):
                continue
            if abs(a["start"] - b["start"]) > 0.35 or abs(a["end"] - b["end"]) > 0.35:
                continue
            ra, rb = a["rect"], b["rect"]
            if not a.get("vertical"):
                ha, hb = ra[3] - ra[1], rb[3] - rb[1]
                hmax = max(ha, hb, 0.02)
                ov_x = min(ra[2], rb[2]) - max(ra[0], rb[0])
                min_w = min(ra[2] - ra[0], rb[2] - rb[0])
                if min_w <= 0 or ov_x < 0.35 * min_w:
                    continue
                aligned = (abs(ra[0] - rb[0]) < 0.04
                           or abs((ra[0] + ra[2]) / 2 - (rb[0] + rb[2]) / 2) < 0.05
                           or abs(ra[2] - rb[2]) < 0.04)
                if not aligned:
                    continue
                top_e, bot_e = (a, b) if (ra[1] + ra[3]) <= (rb[1] + rb[3]) else (b, a)
                vgap = bot_e["rect"][1] - top_e["rect"][3]
                if not (-0.5 * min(ha, hb) <= vgap <= 0.35 * hmax):
                    continue
                if _is_ruby_like(top_e, bot_e):
                    continue
            else:
                wa, wb = ra[2] - ra[0], rb[2] - rb[0]
                wmax = max(wa, wb, 0.015)
                ov_y = min(ra[3], rb[3]) - max(ra[1], rb[1])
                min_h = min(ra[3] - ra[1], rb[3] - rb[1])
                if min_h <= 0 or ov_y < 0.35 * min_h:
                    continue
                aligned = abs(ra[1] - rb[1]) < 0.05 or abs(ra[3] - rb[3]) < 0.05
                if not aligned:
                    continue
                left_e, right_e = (a, b) if (ra[0] + ra[2]) <= (rb[0] + rb[2]) else (b, a)
                hgap = right_e["rect"][0] - left_e["rect"][2]
                if not (-0.5 * min(wa, wb) <= hgap <= 0.35 * wmax):
                    continue
            ra_id, rb_id = find(i), find(j)
            if ra_id != rb_id:
                parent[rb_id] = ra_id

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(ocr_events[i])

    out = []
    for members in groups.values():
        if len(members) == 1:
            out.append(members[0])
            continue
        vert = bool(members[0].get("vertical"))
        if vert:
            members.sort(key=lambda e: -(e["rect"][0] + e["rect"][2]) / 2)
        else:
            members.sort(key=lambda e: ((e["rect"][1] + e["rect"][3]) / 2, e["rect"][0]))
        head = dict(members[0])
        head["start"] = round(min(e["start"] for e in members), 3)
        head["end"] = round(max(e["end"] for e in members), 3)
        head["rect"] = [
            round(min(e["rect"][0] for e in members), 4),
            round(min(e["rect"][1] for e in members), 4),
            round(max(e["rect"][2] for e in members), 4),
            round(max(e["rect"][3] for e in members), 4),
        ]
        head["text"] = "\n".join(e["text"] for e in members if e.get("text"))
        head["lines"] = sum(e.get("lines") or 1 for e in members)
        head["score"] = round(sum(e.get("score", 1.0) for e in members) / len(members), 3)
        head["merged"] = [*(head.get("merged") or []), *[e["id"] for e in members[1:]]]
        merged_pieces = [
            list(p[:5]) for m_ev in members
            for p in (m_ev.get("pieces") or [[*m_ev["rect"], m_ev.get("text") or ""]])
            if isinstance(p, (list, tuple)) and len(p) >= 5
        ]
        if merged_pieces:
            head["pieces"] = merged_pieces
        if not all(("text_local" in m_ev or m_ev.get("found_by") == "vlm") for m_ev in members):
            head.pop("text_local", None)
        if any(e.get("ocr_check") for e in members):
            alt_lines, reasons = [], []
            for m_ev in members:
                if not m_ev.get("text"):
                    continue
                mc = m_ev.get("ocr_check")
                if mc:
                    alt_lines.append(mc["alt"] if mc.get("alt") else m_ev["text"])
                    if mc.get("reason") and mc["reason"] not in reasons:
                        reasons.append(mc["reason"])
                else:
                    alt_lines.append(m_ev["text"])
            alt_joined = "\n".join(alt_lines)
            head["ocr_check"] = {
                "alt": alt_joined if norm(alt_joined) != norm(head["text"]) else "",
                "reason": "；".join(reasons),
            }
        # 回写到原事件字典上，供 pipeline._fuse 写入 ocr_marks，闭合 _hardsub_boxes、_text_rects 与审校页画框的卡片几何/时间契约
        members[0]["card_rect"] = list(head["rect"])
        members[0]["card_span"] = [head["start"], head["end"]]
        members[0]["card_text"] = head["text"]
        if merged_pieces:
            members[0]["card_pieces"] = merged_pieces
        for m in members[1:]:
            m["merged_into"] = head["id"]
            for k_drop in ("card_rect", "card_span", "card_text", "card_pieces"):
                m.pop(k_drop, None)
        out.append(head)
    out.sort(key=lambda e: (e["start"], e["rect"][1]))
    return out


def _match_asr(item, asr, slack=0.5, pack=None):
    """把一条字幕 / 画面字对齐到同期最匹配的语音段（ASR）。
    返回 (matched_asr_list, speaker_or_None, word_start_or_None)。
    - 兼顾单向覆盖与剥离各语言语法虚词后的双向实词对等度（F1），正确识别节目组为短回答补充助词/介词（如「大阪。」→「大阪から」、
      "Osaka." → "From Osaka"），避免被后半程包含该词组但多出完整谓语的另一句接话截胡；
    - 结合语音自身落入字幕区间的包裹度（a_in_item）与话轮先后关系，区分真实说话期与短句字幕挂屏阅读停留尾段；
    - speaker 直接复用 ASR 声纹/角色标注；word_start 优先定位条目文字在 ASR 词级时间戳里的起点。"""
    hits = [a for a in asr if overlap(a["start"] - slack, a["end"] + slack, item["start"], item["end"]) > 0]
    if not hits:
        return [], None, None
    txt = spoken(item["text"]) if item.get("src") == "subs" else item["text"]
    nt = norm(txt)
    if not nt:
        return [], None, None
    ck_item = pack.content_key(txt) if pack is not None else (norm(_content(txt)) or nt)
    i_dur = max(0.1, item["end"] - item["start"])
    scored = []
    for a in hits:
        ov = overlap(a["start"], a["end"], item["start"], item["end"])
        a_dur = max(0.1, a["end"] - a["start"])
        a_in_item = ov / a_dur
        if len(nt) < 2:
            if ov > 0 and (full_sim(txt, a["text"]) >= 80 or nt in norm(a["text"])):
                scored.append((80.0 + a_in_item * 15.0 + ov * 5.0, ov, a))
            continue
        s = sim(txt, a["text"])
        c_cov = covered(txt, a["text"])
        f_sim = full_sim(txt, a["text"])
        ck_a = pack.content_key(a["text"]) if pack is not None else (norm(_content(a["text"])) or norm(a["text"]))
        cf1 = full_sim(ck_item, ck_a) if (ck_item and ck_a) else f_sim
        if s >= 65 or c_cov >= 0.5 or cf1 >= 70:
            lex = 0.55 * max(s, c_cov * 100.0) + 0.45 * max(cf1, f_sim)
            has_prior_turn = any(
                o_a is not a and o_a["end"] <= a["start"] + 0.05
                and overlap(o_a["start"], o_a["end"], item["start"], item["end"]) >= 0.7 * max(0.1, o_a["end"] - o_a["start"])
                for o_a in hits
            )
            tail_pen = 18.0 if (has_prior_turn and a["start"] >= item["start"] + 0.45 * i_dur and a["end"] > item["end"] + 0.15) else 0.0
            scored.append((lex + 16.0 * a_in_item + 6.0 * ov - tail_pen, ov, a))
    if not scored:
        return [], None, None
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    matched = [a for _, _, a in scored]
    best_a = matched[0]
    spk = (best_a.get("speaker") or "").strip() or None
    w_start = None
    words = best_a.get("words") or []
    prefix = nt[:min(3, len(nt))]
    if words and len(nt) >= 2:
        w_chars = []
        for w in words:
            for ch in norm(w.get("w", "")):
                w_chars.append((ch, float(w["s"])))
        w_str = "".join(ch for ch, _ in w_chars)
        pos = w_str.find(prefix)
        if pos >= 0:
            w_start = w_chars[pos][1]
    if w_start is None and len(nt) >= 2:
        # 没有词级时间戳时，仅当画面字与语音段开头一致或几乎整句相同时才安全吸附到段首
        a_norm = norm(best_a["text"])
        if a_norm.startswith(prefix) or full_sim(txt, best_a["text"]) >= 75:
            w_start = best_a["start"]
    return matched, spk, w_start


def _same_asr_utterance(e_asr_ids, e_spk, c):
    """若画面字与广播字幕各自都对齐到了语音，且映射到互不相交的语音段或不同说话人，说明不是同一句话。"""
    c_ids = c.get("_asr_ids")
    if e_asr_ids and c_ids and not (e_asr_ids & c_ids):
        return False
    if e_spk and c.get("speaker") and e_spk != c["speaker"]:
        return False
    return True


def _build_asr_units(a, pack):
    """把一条 ASR 语音段切为带精确起止时间的词素序列，读音由整句分词统一提取（避免逐字拆词导致汉字读音失真，且保证切片严格落在词素边界）。"""
    words = a.get("words") or []
    t0, t1 = float(a["start"]), float(a["end"])
    if words:
        joined = "".join(w.get("w", "") for w in words)
        char_s, char_e = [], []
        for w in words:
            ww = w.get("w", "")
            ws, we = float(w["s"]), float(w["e"])
            n_ch = max(1, len(ww))
            for k in range(len(ww)):
                char_s.append(ws + (we - ws) * k / n_ch)
                char_e.append(ws + (we - ws) * (k + 1) / n_ch)
    else:
        joined = a.get("text") or ""
        n_ch = max(1, len(joined))
        char_s = [t0 + (t1 - t0) * k / n_ch for k in range(len(joined))]
        char_e = [t0 + (t1 - t0) * (k + 1) / n_ch for k in range(len(joined))]
    if not joined:
        return []
    units = []
    for b, e, surf, p, pos0 in pack.phonetic_tokens(joined):
        if b >= len(char_s):
            continue
        ec = min(e, len(char_e))
        s0 = char_s[b]
        e0 = char_e[ec - 1] if ec > b else s0
        if not p and units:
            units[-1]["surf"] += surf
            units[-1]["e"] = max(units[-1]["e"], round(e0, 3))
        else:
            units.append({"surf": surf, "p": p, "s": round(s0, 3), "e": round(e0, 3), "pos": pos0})
    if len(units) >= 2 and not units[0]["p"]:
        units[1]["surf"] = units[0]["surf"] + units[1]["surf"]
        units[1]["s"] = min(units[0]["s"], units[1]["s"])
        units.pop(0)
    return units


def _speakers_conflict(item_a, item_b) -> bool:
    sa = (item_a.get("speaker") or "").strip()
    sb = (item_b.get("speaker") or "").strip()
    return bool(sa and sb and sa != sb)


def _unit_span_for_p(st, p_indices):
    if not p_indices:
        return st["a"]["start"], st["a"]["end"]
    u0 = st["p_u"][min(p_indices)]
    u1 = st["p_u"][max(p_indices)]
    return st["units"][u0]["s"], st["units"][u1]["e"]


def _consume_subs_on_asr_axis(asr, sub_items, pack):
    """第一阶段：构建 ASR 读音词素流状态，并由官方广播字幕 sub_items 做一对一单调字音额度核销。
    按连续音素字符流（而非按段条数）逐字核销：
    - 字幕切为 abc, def 而语音切为 abcd, ef 或 ab, cd, ef 时，跨段交界处的首/尾单音素余量也能顺畅衔接核销归零；
    - 同一句话只说一遍时核销后无剩余字音；真正说了两遍（如两人先后说「絶品」而广播字幕只有一条）时，必完整剩下一遍未核销字音。"""
    a_states = []
    for a in asr:
        units = _build_asr_units(a, pack)
        p_chars, p_u = [], []
        for ui, u in enumerate(units):
            for ch in u["p"]:
                p_chars.append(ch)
                p_u.append(ui)
        a_states.append({
            "a": a,
            "units": units,
            "has_words": bool(a.get("words")),
            "p_str": "".join(p_chars),
            "p_u": p_u,
            "cons_sub": [False] * len(p_chars),
            "cons_ocr": [False] * len(p_chars),
            "sub_links": [],   # [sub_item, ...]
            "ocr_links": [],   # [ocr_item, ...]
            "per_item_hits": {},  # item_id -> matched phonetic char count
        })

    sub_states = {}
    for c in sub_items:
        ct = spoken(c["text"])
        cp = pack.phonetic_norm(ct) if ct else ""
        c_used = [False] * len(cp)
        sub_states[c["id"]] = {"c": c, "cp": cp, "used": c_used}
        if not cp:
            continue
        cands = []
        for st in a_states:
            a = st["a"]
            if _speakers_conflict(c, a):
                continue
            ov = overlap(a["start"], a["end"], c["start"], c["end"])
            gap = max(0.0, max(a["start"] - c["end"], c["start"] - a["end"]))
            if ov > 0 or gap <= 0.20:
                cands.append((ov, -gap, st))
        cands.sort(key=lambda x: (x[0] > 0, x[0], x[1]), reverse=True)
        for ov, _, st in cands:
            rem_c = [i for i, u in enumerate(c_used) if not u]
            rem_a = [i for i, u in enumerate(st["cons_sub"]) if not u]
            if not rem_c or not rem_a:
                continue
            rem_c_s = "".join(cp[i] for i in rem_c)
            rem_a_s = "".join(st["p_str"][i] for i in rem_a)
            is_seam_1char = False
            if len(rem_c) == 1 or len(rem_a) == 1:
                if rem_c_s == rem_a_s and ov > 0:
                    blocks = [SequenceMatcher(None, rem_c_s, rem_a_s).find_longest_match(0, len(rem_c_s), 0, len(rem_a_s))]
                elif ov > 0 and len(rem_c) == 1 and len(cp) >= 2 and any(c_used):
                    if not c_used[0] and rem_a_s.endswith(rem_c_s):
                        blocks, is_seam_1char = [Match(0, len(rem_a_s) - 1, 1)], True
                    elif not c_used[-1] and rem_a_s.startswith(rem_c_s):
                        blocks, is_seam_1char = [Match(0, 0, 1)], True
                    else:
                        continue
                elif ov > 0 and len(rem_a) == 1 and len(st["p_str"]) >= 2 and any(st["cons_sub"]):
                    if not st["cons_sub"][0] and rem_c_s.endswith(rem_a_s):
                        blocks, is_seam_1char = [Match(len(rem_c_s) - 1, 0, 1)], True
                    elif not st["cons_sub"][-1] and rem_c_s.startswith(rem_a_s):
                        blocks, is_seam_1char = [Match(0, 0, 1)], True
                    else:
                        continue
                else:
                    continue
            else:
                blocks = [b for b in SequenceMatcher(None, rem_c_s, rem_a_s, autojunk=False).get_matching_blocks() if b.size >= 2]
            m_len = sum(b.size for b in blocks)
            if m_len < 1:
                continue
            if not is_seam_1char:
                if len(rem_a) >= 2 and len(cp) >= 2 and m_len < 2:
                    continue
                if m_len / len(rem_a) < 0.45 and m_len / len(cp) < 0.45 and m_len < 5:
                    continue
            if ov <= 0 and (m_len / len(rem_a) < 0.70 or m_len / len(cp) < 0.70):
                continue
            hit_a_p = [rem_a[b.b + k] for b in blocks for k in range(b.size)]
            # 局部子句核销保护（防 #205 下一句短字幕借尾音微弱重叠倒吞前一句末尾词）：
            # 若仅匹配该句 ASR 的局部（<70%），匹配词素自身的时间跨度须与字幕真实重合；单短句字幕自身也须与该语音充分重合
            if not is_seam_1char and len(st["p_str"]) > 0 and m_len / len(st["p_str"]) < 0.70:
                ms0, me0 = _unit_span_for_p(st, hit_a_p)
                if overlap(ms0, me0, c["start"], c["end"]) < 0.40 * max(0.25, me0 - ms0):
                    continue
                if m_len / len(cp) >= 0.70 and ov < 0.35 * max(0.3, c["end"] - c["start"]):
                    continue
            for b in blocks:
                for k in range(b.size):
                    c_used[rem_c[b.a + k]] = True
                    st["cons_sub"][rem_a[b.b + k]] = True
            if c not in st["sub_links"]:
                st["sub_links"].append(c)
            st["per_item_hits"][c["id"]] = st["per_item_hits"].get(c["id"], 0) + m_len
    return a_states, sub_states


def _ocr_backed_by_unconsumed_asr(e, e_spk, near_subs, a_states, sub_states, pack) -> bool:
    """检查候选被判 dup_of 的画面字 e 是否对应了广播字幕额度之外的“另一次真实未核销发声”：
    条件：① 同期相似广播字幕 near_subs 自身的字音额度已在 ASR 轴上核销饱和（>= 55%，即已找到属于它的那一次发声）；
         ② 扣除所有已被 subs 核销的字音后，时间窗内剩余的未核销 ASR 字音流仍能覆盖画面字 e（>= 55%）。
    同时满足即证明现场实际说了不止一遍（禁止 1 条广播字幕“一票两销”同时核销语音又删掉另一声的画面硬字幕）。"""
    if not near_subs or not a_states:
        return False
    saturated = any(
        (st_c := sub_states.get(c["id"])) is not None
        and len(st_c["cp"]) > 0
        and sum(st_c["used"]) / len(st_c["cp"]) >= 0.55
        for c in near_subs
    )
    if not saturated:
        return False
    op = pack.phonetic_norm(e["text"])
    if not op:
        return False
    e_probe = {"speaker": e_spk} if e_spk else {}
    o_used = [False] * len(op)
    cands = []
    for st in a_states:
        a = st["a"]
        if _speakers_conflict(e_probe, a):
            continue
        ov = overlap(a["start"], a["end"], e["start"], e["end"])
        gap = max(0.0, max(a["start"] - e["end"], e["start"] - a["end"]))
        if ov > 0 or gap <= 0.20:
            cands.append((ov, -gap, st))
    cands.sort(key=lambda x: (x[0] > 0, x[0], x[1]), reverse=True)
    for ov, _, st in cands:
        rem_o = [i for i, u in enumerate(o_used) if not u]
        rem_a = [i for i, us in enumerate(st["cons_sub"]) if not us]
        if not rem_o or not rem_a:
            continue
        rem_o_s = "".join(op[i] for i in rem_o)
        rem_a_s = "".join(st["p_str"][i] for i in rem_a)
        if len(rem_o) == 1 or len(rem_a) == 1:
            if rem_o_s == rem_a_s and ov > 0:
                blocks = [SequenceMatcher(None, rem_o_s, rem_a_s).find_longest_match(0, len(rem_o_s), 0, len(rem_a_s))]
            elif ov > 0 and len(rem_o) == 1 and len(op) >= 2 and any(o_used):
                if not o_used[0] and rem_a_s.endswith(rem_o_s):
                    blocks = [Match(0, len(rem_a_s) - 1, 1)]
                elif not o_used[-1] and rem_a_s.startswith(rem_o_s):
                    blocks = [Match(0, 0, 1)]
                else:
                    continue
            else:
                continue
        else:
            blocks = [b for b in SequenceMatcher(None, rem_o_s, rem_a_s, autojunk=False).get_matching_blocks() if b.size >= 2]
        m_len = sum(b.size for b in blocks)
        if m_len < 1:
            continue
        if ov <= 0 and (m_len / len(rem_a) < 0.70 or m_len / len(op) < 0.70):
            continue
        hit_a_p = [rem_a[b.b + k] for b in blocks for k in range(b.size)]
        ms0, me0 = _unit_span_for_p(st, hit_a_p)
        if overlap(ms0, me0, e["start"] - 0.25, e["end"] + 0.25) <= 0:
            continue
        for b in blocks:
            for k in range(b.size):
                o_used[rem_o[b.a + k]] = True
    need = max(2 if len(op) >= 2 else 1, int(0.55 * len(op)))
    return sum(o_used) >= need


def _settle_asr_axis(a_states, sub_states, sub_items, ocr_items, m: dict, pack):
    """在已完成广播字幕一对一字音额度核销（a_states / sub_states）的基础上，关联画面字并结算每条未核销 ASR。"""
    asr_th, dup_th = m["asr_match_similarity"], m["dup_similarity"]

    # 第二阶段：记录画面字 ocr_items 与未核销 ASR 词素的字面重合关联（绝不在规则层凭画面字删除语音！
    # 因规则层无法区分画面字是 info 说明牌还是 dialogue 台词硬字幕，去留与合并统一交由带画面的 organize 大模型裁决；
    # 此处关联仅用于：① 半句广播字幕 + 半句画面字/缺字尾音时挂载整句语序参考 asr_hint；② 识别广播字幕句尾缺字并标注客观的 ocr_overlap / completes_sub）
    for o in ocr_items:
        if o.get("persistent"):
            continue
        op = pack.phonetic_norm(o["text"])
        if not op:
            continue
        o_line_ps = [lp for ln in o["text"].splitlines() if (lp := pack.phonetic_norm(ln))]
        o_used = [False] * len(op)
        cands = []
        for st in a_states:
            a = st["a"]
            if _speakers_conflict(o, a):
                continue
            ov = overlap(a["start"], a["end"], o["start"], o["end"])
            gap = max(0.0, max(a["start"] - o["end"], o["start"] - a["end"]))
            if ov > 0 or gap <= 0.20:
                cands.append((ov, -gap, st))
        cands.sort(key=lambda x: (x[0] > 0, x[0], x[1]), reverse=True)
        for ov, _, st in cands:
            rem_o = [i for i, u in enumerate(o_used) if not u]
            rem_a = [i for i, (us, uo) in enumerate(zip(st["cons_sub"], st["cons_ocr"])) if not us and not uo]
            if not rem_o or not rem_a:
                continue
            rem_o_s = "".join(op[i] for i in rem_o)
            rem_a_s = "".join(st["p_str"][i] for i in rem_a)
            if len(rem_o) == 1 or len(rem_a) == 1:
                if rem_o_s == rem_a_s and ov > 0:
                    blocks = [SequenceMatcher(None, rem_o_s, rem_a_s).find_longest_match(0, len(rem_o_s), 0, len(rem_a_s))]
                else:
                    continue
            else:
                blocks = [b for b in SequenceMatcher(None, rem_o_s, rem_a_s, autojunk=False).get_matching_blocks() if b.size >= 2]
            m_len = sum(b.size for b in blocks)
            line_backed = (
                ov > 0 and m_len >= 4 and m_len / len(rem_a) >= 0.75
                and any(len(lp) >= 3 and m_len >= 0.75 * len(lp) for lp in o_line_ps)
            )
            if m_len / len(op) < 0.55 and not line_backed and full_sim(o["text"], st["a"]["text"]) < asr_th:
                continue
            if ov <= 0 and (m_len / len(rem_a) < 0.70 or m_len / len(op) < 0.70):
                continue
            for b in blocks:
                for k in range(b.size):
                    o_used[rem_o[b.a + k]] = True
                    st["cons_ocr"][rem_a[b.b + k]] = True
            if o not in st["ocr_links"]:
                st["ocr_links"].append(o)
            st["per_item_hits"][o["id"]] = st["per_item_hits"].get(o["id"], 0) + m_len

    # 第三阶段：结算每条 ASR（仅官方广播字幕 subs 有权核销语音；半截 subs 覆盖自动切出未覆盖前缀或后缀半句；画面字重合语音一律放行至 organize）
    asr_items, n_hint = [], 0
    for st_idx, st in enumerate(a_states):
        a = st["a"]
        a_content = _content(a["text"])
        a_cnorm = norm(a_content)
        a_cp = pack.phonetic_norm(a_content) if a_cnorm else ""
        p_len = len(st["p_str"])
        units = st["units"]
        all_links = st["sub_links"] + st["ocr_links"]
        eff_denom = min(p_len, max(1, len(a_cp))) if a_cp else p_len

        # 半句广播字幕 + 半句画面字/缺字尾音互补覆盖同一句原声（如 #118 c69「そうそう。」+ o443「個人です」，或 #23 c17 + o110「御用達」）时，把完整原声附为语序参考
        if len(a_cnorm) >= 3 and st["sub_links"] and st["ocr_links"]:
            n_both = sum(1 for us, uo in zip(st["cons_sub"], st["cons_ocr"]) if us or uo)
            n_ocr_only = sum(1 for us, uo in zip(st["cons_sub"], st["cons_ocr"]) if (not us) and uo)
            if n_both / max(1, eff_denom) >= 0.65:
                best_single = max((st["per_item_hits"].get(x["id"], 0) / max(1, eff_denom) for x in all_links), default=0.0)
                if best_single < 0.75 or n_ocr_only >= 2:
                    pool = st["sub_links"] if n_ocr_only >= 2 else all_links
                    target = max(pool, key=lambda x: overlap(x["start"], x["end"], a["start"], a["end"]))
                    hint = target.get("asr_hint", "")
                    if a["text"] not in hint:
                        target["asr_hint"] = (hint + " " + a["text"]).strip()
                        n_hint += 1

        # 检查官方广播字幕部分核销后是否留下了未覆盖的前半句或后半句（2C：#414 / u13 / u15 / u18，以及广播字幕因画面已有字省掉句尾词如 #23「御用達」/#101「小八豆」）
        if st["sub_links"] and units:
            u_tot = [len(u["p"]) for u in units]
            u_hit = [0] * len(units)
            u_ocr_hit = [0] * len(units)
            for pi, (us, uo) in enumerate(zip(st["cons_sub"], st["cons_ocr"])):
                if us:
                    u_hit[st["p_u"][pi]] += 1
                elif uo:
                    u_ocr_hit[st["p_u"][pi]] += 1
            u_cons = [(u_tot[i] > 0 and u_hit[i] * 2 >= u_tot[i]) for i in range(len(units))]
            if any(u_cons) and not all(u_cons):
                pre_end = 0
                while pre_end < len(units) and not u_cons[pre_end]:
                    pre_end += 1
                suf_start = len(units)
                while suf_start > 0 and not u_cons[suf_start - 1]:
                    suf_start -= 1
                while suf_start < len(units) and units[suf_start].get("pos") in ("助詞", "助動詞"):
                    suf_start += 1

                linked_st = [sub_states[c["id"]] for c in st["sub_links"] if c["id"] in sub_states]
                earliest_c = min(linked_st, key=lambda x: x["c"]["start"])
                latest_c = max(linked_st, key=lambda x: x["c"]["end"])
                c_head_unmatched = earliest_c["used"].index(True) if any(earliest_c["used"]) else 999
                c_tail_unmatched = list(reversed(latest_c["used"])).index(True) if any(latest_c["used"]) else 999

                sliced_item = None
                completes_sub_id = None
                if 0 < pre_end < len(units) and sum(u_cons[pre_end:]) >= 0.65 * (len(units) - pre_end) and c_head_unmatched <= 2:
                    sl = units[:pre_end]
                    sl_txt = "".join(u["surf"] for u in sl).strip().rstrip("、，, 　")
                    if len(norm(_content(sl_txt))) >= 4:
                        s0, e0 = sl[0]["s"], sl[-1]["e"]
                        if not st["has_words"] and earliest_c["c"]["start"] > s0 + 0.3:
                            e0 = round(min(e0, earliest_c["c"]["start"]), 3)
                        sub_cov = _coverage([(c["start"], c["end"]) for c in sub_items], s0, e0)
                        if e0 - s0 >= 0.55 and sub_cov < 0.55:
                            sliced_item = (s0, e0, sl_txt)
                if sliced_item is None and 0 < suf_start < len(units) and sum(u_cons[:suf_start]) >= 0.65 * suf_start and c_tail_unmatched <= 2:
                    sl = units[suf_start:]
                    sl_txt = "".join(u["surf"] for u in sl).strip().lstrip("、。，,.!！？?… 　")
                    sl_p_tot = sum(u_tot[suf_start:])
                    sl_ocr_p = sum(u_ocr_hit[suf_start:])
                    # 不依赖「…」等标点：若该广播字幕末尾读音已耗尽（c_tail_unmatched <= 1），而同一句原声紧接着念出的未核销尾词
                    # 在读音上被同期画面字印证（ocr_backed_tail），说明广播字幕因画面已印出该词而省去了句尾——豁免该条字幕自身的挂屏覆盖与 4 字门槛
                    ocr_backed_tail = (
                        c_tail_unmatched <= 1
                        and sl_p_tot >= 2
                        and sl_ocr_p >= max(2, int(0.5 * sl_p_tot))
                    )
                    min_chars = 2 if ocr_backed_tail else 4
                    min_dur = 0.25 if ocr_backed_tail else 0.55
                    if len(norm(_content(sl_txt))) >= min_chars:
                        raw_s0, e0 = sl[0]["s"], sl[-1]["e"]
                        s0 = raw_s0
                        if not st["has_words"] and latest_c["c"]["end"] < e0 - 0.3:
                            s0 = round(max(s0, latest_c["c"]["end"]), 3)
                        cov_pool = [c for c in sub_items if c not in st["sub_links"]] if ocr_backed_tail else sub_items
                        sub_cov = _coverage([(c["start"], c["end"]) for c in cov_pool], s0, e0)
                        if e0 - s0 >= min_dur and sub_cov < 0.55:
                            sliced_item = (s0, e0, sl_txt)
                            if ocr_backed_tail and (raw_s0 - units[suf_start - 1]["e"]) <= 0.8:
                                completes_sub_id = latest_c["c"]["id"]
                if sliced_item is not None:
                    s0, e0, sl_txt = sliced_item
                    asr_items.append({
                        "id": a["id"], "src": "asr", "start": round(s0, 3), "end": round(e0, 3), "text": sl_txt,
                        "uncovered": True,
                        **({"ocr_overlap": True} if st["ocr_links"] else {}),
                        **({"completes_sub": completes_sub_id} if completes_sub_id else {}),
                        **({"second_pass": True} if a.get("second_pass") else {}),
                        **({"speaker": a["speaker"]} if a.get("speaker") else {}),
                    })
                    continue

        # 仅官方广播字幕 sub_links 有权核销删除语音（去掉纯语气词后看实词读音覆盖率，兼顾整句读音覆盖率）
        n_sub = sum(st["cons_sub"])
        ratio_sub_total = (n_sub / p_len) if p_len else 0.0
        ratio_sub_content = (n_sub / eff_denom) if eff_denom else 0.0
        eff_sub_ratio = max(ratio_sub_total, min(1.0, ratio_sub_content))
        is_consumed = bool(st["sub_links"]) and (
            (eff_sub_ratio >= 0.55) if len(a_cnorm) >= 3 else (n_sub > 0 or ratio_sub_total >= 0.70)
        )
        if is_consumed:
            if len(a_cnorm) >= 3 and len(st["sub_links"]) >= 2:
                best_single = max((st["per_item_hits"].get(x["id"], 0) / max(1, eff_denom) for x in st["sub_links"]), default=0.0)
                if best_single < 0.75:
                    target = max(st["sub_links"], key=lambda x: overlap(x["start"], x["end"], a["start"], a["end"]))
                    hint = target.get("asr_hint", "")
                    if a["text"] not in hint:
                        target["asr_hint"] = (hint + " " + a["text"]).strip()
                        n_hint += 1
            continue

        # 未被字面核销的语音：仅当同期存在“未吃饱”（自身读音在 ASR 轴上命中 <55%，如重度方言听错）且说话人不冲突的广播字幕时，
        # 才作为该字幕的语音参考；已在 ASR 上找到对应原声的广播字幕绝不吞噬相邻独立短句（如「始めます。」）
        hungry_subs = [
            st_c["c"] for st_c in sub_states.values()
            if (sum(st_c["used"]) / max(1, len(st_c["cp"]))) < 0.55
            and not _speakers_conflict(st_c["c"], a)
            and overlap(a["start"], a["end"], st_c["c"]["start"], st_c["c"]["end"]) >= m["asr_uncovered_ratio"] * max(1e-6, a["end"] - a["start"])
        ]
        if hungry_subs:
            target = max(hungry_subs, key=lambda c: overlap(c["start"], c["end"], a["start"], a["end"]))
            target["asr_hint"] = (target.get("asr_hint", "") + " " + a["text"]).strip()
            n_hint += 1
            continue

        # 无广播字幕时，仅底部居中台词硬字幕期间的纯语气应答（「うん。」）或外语受访原声（配同期源语言译文字幕）附为参考
        hit_ocr, _ = _concat(ocr_items, a["start"], a["end"], slack=0.0)
        bc_caps = [
            o for o in hit_ocr
            if _bottom_center(o) and not o.get("persistent")
            and not (pack.name_super and pack.name_super.search(o["text"]))
            and len(norm(o["text"])) >= 6 and not _latin(o["text"])
        ]
        bc_cov = _coverage([(o["start"], o["end"]) for o in bc_caps], a["start"], a["end"]) if bc_caps else 0.0
        if bc_caps and bc_cov >= m["asr_uncovered_ratio"] and (
            len(a_cnorm) == 0 or (_latin(a["text"]) and pack.code not in ("en",))
        ):
            target = max(bc_caps, key=lambda o: overlap(o["start"], o["end"], a["start"], a["end"]))
            target["asr_hint"] = (target.get("asr_hint", "") + " " + a["text"]).strip()
            n_hint += 1
            continue

        completes_prev_id = None
        if (
            st_idx > 0
            and not st["sub_links"]
            and st["ocr_links"]
            and len(a_cnorm) >= 2
            and sum(st["cons_ocr"]) >= max(2, int(0.5 * max(1, eff_denom)))
        ):
            prev_st = a_states[st_idx - 1]
            prev_a = prev_st["a"]
            if (
                prev_st["sub_links"]
                and 0.0 <= a["start"] - prev_a["end"] <= 0.65
                and not _speakers_conflict(prev_a, a)
                and (prev_a.get("text") or "").rstrip()[-1:] not in ("。", "！", "？", ".", "!", "?")
                and sum(prev_st["cons_sub"]) / max(1, len(prev_st["p_str"])) >= 0.55
            ):
                prev_c = max(prev_st["sub_links"], key=lambda x: x["end"])
                prev_c_st = sub_states.get(prev_c["id"])
                prev_tail_unm = (
                    list(reversed(prev_c_st["used"])).index(True)
                    if (prev_c_st and any(prev_c_st["used"])) else 999
                )
                other_cov = _coverage(
                    [(c["start"], c["end"]) for c in sub_items if c is not prev_c],
                    a["start"], a["end"],
                )
                if prev_tail_unm <= 1 and not _speakers_conflict(prev_c, a) and other_cov < 0.55:
                    completes_prev_id = prev_c["id"]
                    full_uttr = (prev_a["text"].rstrip() + " " + a["text"].lstrip()).strip()
                    hint = prev_c.get("asr_hint", "")
                    if a["text"] not in hint:
                        prev_c["asr_hint"] = (hint + " " + full_uttr).strip()
                        n_hint += 1

        distinct_turn = any(o.get("distinct_from_subs") for o in st["ocr_links"]) or any(
            st_c["c"] not in st["sub_links"]
            and len(st_c["cp"]) > 0
            and sum(st_c["used"]) / len(st_c["cp"]) >= 0.70
            and overlap(a["start"] - 0.35, a["end"] + 0.35, st_c["c"]["start"], st_c["c"]["end"]) > 0
            and full_sim(a["text"], spoken(st_c["c"]["text"]) or st_c["c"]["text"]) >= dup_th
            for st_c in sub_states.values()
        )
        asr_items.append({"id": a["id"], "src": "asr", "start": a["start"], "end": a["end"], "text": a["text"],
                          "uncovered": True,
                          **({"ocr_overlap": True} if st["ocr_links"] else {}),
                          **({"distinct_from_subs": True} if distinct_turn else {}),
                          **({"completes_sub": completes_prev_id} if completes_prev_id else {}),
                          **({"second_pass": True} if a.get("second_pass") else {}),
                          **({"speaker": a["speaker"]} if a.get("speaker") else {})})
    return asr_items, n_hint


def fuse(subs, ocr_events, asr, m: dict, pack, duration=0.0):
    """m 是 FusionCfg 的 dict，pack 是源语言的语言包。"""
    dup_th, asr_th = m["dup_similarity"], m["asr_match_similarity"]

    from ..sources.segment import _LEAD_CLOSE_PUNCT

    cleaned_asr = []
    for a in asr:
        if any(h in a["text"] for h in pack.hallucinations) or (a.get("no_speech", 0) > 0.6 and a.get("logprob", 0) < -1.0):
            continue
        m_lead = _LEAD_CLOSE_PUNCT.match(a.get("text") or "")
        if m_lead and m_lead.group(3).strip():
            a = dict(a, text=m_lead.group(3).lstrip())
            if a.get("words"):
                ws = [dict(w) for w in a["words"]]
                mw = _LEAD_CLOSE_PUNCT.match(str(ws[0].get("w") or ""))
                if mw and mw.group(3).strip():
                    ws[0]["w"] = mw.group(1) + mw.group(3).lstrip()
                a["words"] = ws
        cleaned_asr.append(a)
    asr = cleaned_asr

    prefilter(ocr_events, duration, pack)
    n_caption = _caption_lines(ocr_events, asr, pack, asr_th)
    ocr_all = ocr_events
    _drop_vlm_dups(ocr_events)
    alive = _join_split(_split_supers([e for e in ocr_events if not e.get("dropped")], pack), asr=asr, pack=pack)
    _drop_misread(alive, pack)
    ocr_events = _group_layout_cards([e for e in alive if not e.get("dropped")])
    by_all = {e["id"]: e for e in ocr_all}
    for e in ocr_all:
        tgt = e.get("merged_into")
        seen_ids = {e["id"]}
        while tgt and tgt in by_all and tgt not in seen_ids and by_all[tgt].get("merged_into"):
            seen_ids.add(tgt)
            tgt = by_all[tgt]["merged_into"]
        if tgt:
            e["merged_into"] = tgt

    # 0. 广播字幕先过滤纯音乐记号并向 ASR 对齐（继承真实说话人与语音段归属，供后续零歧义去重和 organize 使用）
    sub_items = [dict(c, src="subs") for c in subs if not music_only(c["text"])]
    # 只有音乐记号的字幕（「♬〜」）只从广播字幕里去掉，不再拿来屏蔽音频流（ASR）：
    # 放音乐时的歌声歌词或漏打的对话正常放行，交由 organize 结合上下文判断去留。
    n_music = len(subs) - len(sub_items)
    for c in sub_items:
        m_asr, c_spk, _ = _match_asr(c, asr, slack=0.6, pack=pack)
        c["_asr_ids"] = {a["id"] for a in m_asr}
        if c_spk and not c.get("speaker"):
            c["speaker"] = c_spk

    # 0.5 先由官方广播字幕 sub_items 在 ASR 连续字音流上完成一对一额度核销（禁止 1 条广播字幕既核销语音、又在 dup_of 跨发声删掉另一声的画面硬字幕）
    a_states, sub_states = _consume_subs_on_asr_axis(asr, sub_items, pack)

    # 1. 画面字分类（先对齐 ASR，再结合剩余未核销字音额度做零歧义硬去重与词级安全吸附）
    reviewed = any("text_local" in e for e in ocr_all)  # 做过视觉复核（没复核过的条目才值得怀疑）
    ocr_items = []
    for e in ocr_events:
        e.pop("dup_of", None)
        m_asr, e_spk, w_start = _match_asr(e, asr, slack=0.5, pack=pack)
        e_asr_ids = {a["id"] for a in m_asr}
        hit, _ = _concat(sub_items, e["start"], e["end"], slack=1.0)
        # 对得上的字幕得和画面字同时在屏幕上：前后差一点、只是靠时间余量带进来的（画面字消失后才说的
        # “失敗しない清志さんも…”）不算；底部居中台词与字幕前后错开（A 说完 B 紧接着复述 / 反问，
        # 仅尾韵重叠）也不在这里硬去重，放行交给 organize 大模型结合上下文与说话人判断。
        bc = _bottom_center(e)
        near = [c for c in hit if overlap(e["start"], e["end"], c["start"], c["end"]) >= 0.3
                and not (bc and _staggered(e, c))
                and _same_asr_utterance(e_asr_ids, e_spk, c)]
        near_spoken = [spoken(c["text"]) or c["text"] for c in near]
        best = max((sim(e["text"], t) for t in near_spoken), default=0)
        said = "\n".join(near_spoken)
        q_e = "?" in e["text"] or "？" in e["text"]
        # 硬去重边界：
        # - 长句（>= 6 字）：按 _mostly_said 判断整句重复（省掉大量一字不差的重复台词）；
        #   底部居中台词还要求问号一致（陈述与反问不硬去重）；人名年龄卡要求更严（不吞掉带年龄/头衔的独立信息卡）；
        # - 短句（< 6 字，如一问一答「（取材者）全部？」vs「全部」、角落地名/人名卡「新潟港」「ラナさん」）：
        #   必须与某条字幕整条几乎完全一致且问号一致才硬去重，否则放行交给 organize 大模型按语义判断；
        # - 一对一字音额度防线：若 near 中的广播字幕自身字音额度已在 ASR 轴上核销完另一次发声，而剩余未核销 ASR 字音流
        #   仍能匹配当前画面字 e（说明现场实际说了不止一遍，如两人先后说「絶品」），严禁“一票两销”按 dup_of 删掉画面字。
        if len(norm(e["text"])) >= 6:
            q_ok = (not bc) or any(("?" in t or "？" in t) == q_e for t in near_spoken)
            et, st = norm(e["text"]), norm(said)
            is_name_card = bool(pack.name_super and pack.name_super.search(e["text"]))
            # 非底部居中的人名条、地名牌、短说明卡即使被旁白念到，本身也是独立画面标签而非台词硬字幕，
            # 不在规则层按 dup_of 吞掉，统一交给 organize 按 info 共存处理（避免“三个名字少一个”）
            non_bc_info_card = (
                e.get("kind") != "scene" and not bc
                and (is_name_card or (len(et) <= 12 and len(st) > 0 and len(et) < 0.65 * len(st)))
            )
            is_dup = bool(near and q_ok and not non_bc_info_card
                          and (best >= dup_th or sim(e["text"], said) >= dup_th)
                          and _mostly_said(e["text"], said, strict=(not bc) or is_name_card))
        else:
            # 短句（< 6 字）硬去重仅限底部居中台词（如一问一答「全部」），角落地名/短人名牌（「新潟港」「鮎飛つや」）一律放行给 organize
            is_dup = bool(bc and any(full_sim(e["text"], t) >= dup_th
                                     and ("?" in t or "？" in t) == q_e for t in near_spoken))
        distinct_from_subs = False
        if is_dup and _ocr_backed_by_unconsumed_asr(e, e_spk, near, a_states, sub_states, pack):
            is_dup = False
            distinct_from_subs = True
        if is_dup:
            e["dup_of"] = [c["id"] for c in hit]
            continue
        a_hit, a_text = _concat(asr, e["start"], e["end"])
        speech_ratio = _coverage([(a["start"], a["end"]) for a in a_hit], e["start"], e["end"])
        s = sim(e["text"], a_text) if a_text else 0
        # 同时段字幕在说别的话（画面字和字幕、语音都对不上）：多半是没人念出来的标题 / 菜名 / 说明，
        # 也可能是旁白同时另一个人说的话。这里不下结论（交给大模型按内容判断），只记下事实，
        # 大模型要是把它和台词合成一条，翻译阶段会按这个标记拆开（见 llm/translate.py split_unspoken）。
        talk = [c for c in hit if len(spoken(c["text"])) >= 2]
        sub_cov = _coverage([(c["start"], c["end"]) for c in talk], e["start"], e["end"]) if talk else 0.0
        other_talk = sub_cov >= 0.6 and s < asr_th
        is_name_card = bool(pack.name_super and pack.name_super.search(e["text"]))
        dur_e = e["end"] - e["start"]
        # 常驻 >= 15s 且字数远少于时长或同期语音量的角标/下期预告牌（如片尾 58s 左下角「世界ふれあい 街歩き」）：
        # 即便旁白在其中某两秒提到了该节目名，它也是常驻说明牌，不向该句旁白绑定说话人，也不拿来吞掉旁白语音
        persistent_card = (
            not e.get("moving")
            and dur_e >= 15.0
            and (s < asr_th or len(norm(e["text"])) / dur_e < 1.2 or len(norm(a_text)) > 2 * max(1, len(norm(e["text"]))))
        )
        # 有证据才用：复核时两次读法对不上、本地也没把握的（unverified），或者从没复核过、本地也没把握的画面字，
        # 语音又对不上：没有任何一方作证，多半是背景上的字读成了乱码（海报小字「加熱用のわに」读成「加他用のbに」），不要；
        # 但若整帧已确认为 kind='caption' 后期叠加字幕且整帧与特写均实际读出字迹（已标 ocr_check），保留并交审校页提示人工确认。
        keep_caption_check = e.get("kind") == "caption" and bool(e.get("ocr_check"))
        if s < asr_th and ((e.get("unverified") and not keep_caption_check)
                           or (reviewed and "text_local" not in e and e.get("score", 1.0) < 0.8)):
            e["dropped"] = "unverified"
            continue
        vlm_ok = ("text_local" in e) or (e.get("found_by") == "vlm")
        item = {"id": e["id"], "src": "ocr", "start": e["start"], "end": e["end"], "text": e["text"],
                "zone": e["zone"], "rect": e["rect"], "ocr_score": e["score"],
                **({"vlm_verified": True} if vlm_ok else {}),
                **({"moving": True} if e.get("moving") else {}),
                **({"scroll": e["scroll"]} if e.get("scroll") else {}),
                **({"distinct_from_subs": True} if distinct_from_subs else {})}
        if e.get("ocr_check"):
            item["ocr_check"] = dict(e["ocr_check"])
        if e.get("crop"):
            item["crop"] = e["crop"]
        if persistent_card:
            item["persistent"] = True
        best_a_txt = m_asr[0]["text"] if m_asr else ""
        # 仅当画面字本身是与语音对齐的说话内容（排除常驻角标、人名条、以及非底部居中且未能整句匹配该段语音的词卡）时，
        # 才继承声纹说话人并做词级起点吸附；同时保留 visual_start 供 organize 判为 info 时还原纯视觉起止时间
        is_spoken_align = (
            bool(m_asr) and not persistent_card and not is_name_card
            and (bc or _share(_content(best_a_txt), [e["text"]]) >= 0.70)
        )
        if e_spk and is_spoken_align:
            item["speaker"] = e_spk
        if other_talk:
            item["over_speech"] = True
        if is_spoken_align and w_start is not None and abs(w_start - e["start"]) <= m["snap_seconds"]:
            snapped = round(min(item["start"], w_start), 3)
            if snapped < item["start"]:
                item["visual_start"] = item["start"]
                item["start"] = snapped
        ocr_items.append(item)

    # 2. 语音：在已完成广播字幕字音额度核销的基础上关联画面字并结算未核销残余语音（含句首/句尾未核销半句切片）
    asr_items, n_hint = _settle_asr_axis(a_states, sub_states, sub_items, ocr_items, m, pack)

    for c in sub_items:
        c.pop("_asr_ids", None)
    for o in ocr_items:
        o.pop("persistent", None)

    items = sub_items + ocr_items + asr_items
    items.sort(key=lambda x: (x["start"], x["end"]))

    # 不经过大模型的原文合并字幕（--no-llm 预览用）
    cues = []
    for it in items:
        is_ocr = it["src"] in ("ocr", "telop", "info")
        no_llm_info = (it["src"] == "info") or (
            it["src"] == "ocr"
            and not (_bottom_center(it) and not (pack.name_super and pack.name_super.search(it["text"])))
        )
        cue = {"id": "m" + it["id"],
               "start": it.get("visual_start", it["start"]) if no_llm_info else it["start"],
               "end": it["end"],
               "kind": "info" if no_llm_info else ("telop" if is_ocr else it["src"]),
               "type": "info" if no_llm_info else "dialogue", "sources": [it["id"]],
               "onscreen": is_ocr, "orig": {"lang": pack.code, "text": it["text"]}}
        if it.get("rect"):
            cue["rect"] = it["rect"]
        cues.append(cue)
    stats = {
        "subs": len(subs), "subs_music": n_music, "ocr_total": len(ocr_all),
        "ocr_logo": sum(1 for e in ocr_all if e.get("dropped") == "logo"),
        "ocr_junk": sum(1 for e in ocr_all if e.get("dropped") == "junk"),
        "ocr_scene": sum(1 for e in ocr_all if e.get("dropped") == "scene"),
        "ocr_unverified": sum(1 for e in ocr_all if e.get("dropped") == "unverified"),
        "ocr_ruby": sum(1 for e in ocr_all if e.get("dropped") == "ruby"),
        "ocr_dup": sum(1 for e in ocr_events if e.get("dup_of")),
        "ocr_caption": n_caption,
        "ocr_kept": len(ocr_items),
        "asr_total": len(asr),
        "asr_uncovered": len(asr_items),
        "asr_hint": n_hint,
    }
    return {"items": items, "cues": cues, "stats": stats}
