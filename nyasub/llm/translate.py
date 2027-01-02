"""大模型阶段：整理（术语表 → 分段把几路来源合并成一条条字幕，只出原文）→ 翻译（只翻一次，翻的时候可以把相邻几条合成一条）
→ 分段、统一 → 其余目标语言。

两种跑法：
- api：直接调 OpenAI 兼容接口（见 client.py）。
- export：把任务写成文件，交给 Claude Code 之类的助手完成，再导回（见 jobs.py）。
"""
import re
import unicodedata
from difflib import SequenceMatcher

from .. import lang
from ..env import Cancelled, log, progress
from ..textutil import covered, fmt_time, full_sim, norm, sim, ws_norm
from . import prompts

SPEECH, SCREEN = ("subs", "asr"), ("ocr", "telop", "info")
_BRACKET_NOTE = re.compile(r"（[^（）]*）|\([^()]*\)|［[^［］]*］|\[[^\[\]]*\]|【[^【】]*】")


def chunk_items(items, seconds, max_items):
    chunks, cur, cur_start, cur_end = [], [], None, 0.0
    for it in items:
        if cur and it["start"] >= cur_end and (it["start"] - cur_start > seconds or len(cur) >= max_items):
            chunks.append(cur)
            cur = []
        if not cur:
            cur_start = it["start"]
        cur.append(it)
        cur_end = max(cur_end, it["end"])
    if cur:
        chunks.append(cur)
    return chunks


def fix_type(typ, srcs):
    """说明 / 人名条 / 标题是画面上打出来的字：来源里没有画面字（只有字幕、语音）的，是旁白念出来的，不能当说明（否则会显示到画面顶部）。
    反过来，旁白是有人念出来的：只有画面字、同时段的语音也没念这几个字的（配乐时打在画面上的叙述「今も子どもたちや鉄道ファンを笑顔に」），
    是说明字幕，不是旁白（大模型看它像叙述，常标成旁白）。"""
    if typ in ("info", "name", "title") and srcs and not any(s["src"] in SCREEN for s in srcs):
        return "narration"
    if typ == "narration" and srcs and all(s["src"] in SCREEN for s in srcs)             and not any(covered(s["text"], s.get("asr_hint") or "") >= 0.5 for s in srcs):
        return "info"
    return typ


def _timing(srcs, orig=""):
    """定时间用的来源：
    1) 没说话的字幕（♬〜、（笑い声））常常一挂十几秒，和别的来源并在一起时不算，免得把整条拉长；
    2) 说话台词硬字幕（ocr）或自带字幕（subs）与同句语音（asr）合并去重时，若非 asr 来源已完整覆盖该条原文（>=80%），
       且不存在补全缺字句尾的语音（completes_sub 或原文末尾含非 asr 未覆盖词），起止时间严格锚定画面硬字幕/自带字幕，
       避免语音前后气音把画面硬字幕的对齐时间拉歪；
       若语音补齐了未打字幕的句尾缺字或另半句（如缺字 subs + completes_sub 句尾 asr），则保留语音一起计算完整起止时间。"""
    from ..fusion.fuse import spoken

    said = [s for s in srcs if s["src"] not in SPEECH or spoken(s["text"])]
    base = said or srcs
    non_asr = [s for s in base if s["src"] != "asr"]
    asr_srcs = [s for s in base if s["src"] == "asr"]
    if non_asr and asr_srcs and orig and not any(s.get("completes_sub") for s in asr_srcs):
        clean_orig = orig.replace("｜", "").strip()
        non_asr_txt = "\n".join(s.get("text") or "" for s in non_asr)
        c_norm, na_norm = norm(clean_orig), norm(non_asr_txt)
        tail_completed = len(c_norm) >= len(na_norm) + 2 and bool(na_norm) and c_norm[-2:] not in na_norm[-4:]
        if clean_orig and not tail_completed and covered(clean_orig, non_asr_txt) >= 0.80:
            return non_asr
    return base


def _fix_info_line_order(orig, srcs):
    """说明类字幕由多块画面字合并而成时，强制校验行序与画面几何阅读顺序一致
    （横排从上到下，竖排从右到左），防止大模型按 start 时间或主观习惯把上下两行写反。"""
    if not orig or "｜" in orig or "\n" not in orig:
        return orig
    rs = [s for s in srcs if s.get("src") in SCREEN and s.get("rect") and s.get("text")]
    lines = [ln for ln in orig.split("\n") if ln.strip()]
    if len(rs) < 2 or len(lines) != len(rs):
        return orig
    used, matched = set(), []
    for ln in lines:
        nl = norm(ln)
        best_i, best_s = None, 0
        for i, s in enumerate(rs):
            if i in used:
                continue
            sc = 100 if nl and nl == norm(s["text"]) else sim(ln, s["text"])
            if sc > best_s:
                best_i, best_s = i, sc
        if best_i is None or best_s < 80:
            return orig
        used.add(best_i)
        matched.append((ln, rs[best_i]))
    vert = all(s.get("zone") in ("left", "right") for _, s in matched)
    if vert:
        # 仅当各列在水平方向真正分列（非同一列重叠）时才按自右向左重排
        xs = sorted((s["rect"][0] + s["rect"][2]) / 2 for _, s in matched)
        min_w = min(s["rect"][2] - s["rect"][0] for _, s in matched)
        if any(xs[k + 1] - xs[k] < 0.4 * max(min_w, 0.01) for k in range(len(xs) - 1)):
            return orig
        matched.sort(key=lambda pair: -(pair[1]["rect"][0] + pair[1]["rect"][2]) / 2)
    else:
        # 仅当各行在垂直方向真正上下错开（非同一行左右滚动/分片）时才按自上而下重排
        ys = sorted((s["rect"][1] + s["rect"][3]) / 2 for _, s in matched)
        min_h = min(s["rect"][3] - s["rect"][1] for _, s in matched)
        if any(ys[k + 1] - ys[k] < 0.4 * max(min_h, 0.01) for k in range(len(ys) - 1)):
            return orig
        matched.sort(key=lambda pair: ((pair[1]["rect"][1] + pair[1]["rect"][3]) / 2, pair[1]["rect"][0]))
    return "\n".join(ln for ln, _ in matched)


def make_cue(srcs, orig, tr, tgt, typ, src_lang, fallback=False):
    typ = fix_type(typ, srcs)
    if typ in ("info", "name", "title"):
        orig = _fix_info_line_order(orig, srcs)
    ts = _timing(srcs, orig)
    if tr:
        tr = lang.get(tgt).normalize_orthography(tr)
    cue = {"start": min(s["start"] for s in ts), "end": max(s["end"] for s in ts),
           "type": typ or "dialogue", "sources": [s["id"] for s in srcs],
           "onscreen": any(s["src"] in SCREEN for s in srcs),
           "orig": {"lang": src_lang, "text": orig}, "tr": {tgt: {"text": tr}} if tr else {}}
    if cue["type"] in ("info", "name", "title"):
        geo = info_geometry(srcs)
        if geo:
            cue["rect"] = geo["rect"]
            if all(s["src"] in SCREEN for s in ts):  # 只有画面字时，时间也只看主要的那几条
                cue["start"], cue["end"] = geo["start"], geo["end"]
    flags = []
    if all(s["src"] == "asr" for s in srcs):
        flags.append("asr_only")
    if any(s.get("ocr_score", 1) < 0.85 for s in srcs if s["src"] in SCREEN):
        flags.append("ocr_low_conf")
    if any(s.get("asr_hint") for s in srcs):
        flags.append("conflict")
    if fallback:
        flags.append("llm_fallback")
    spk_durs: dict[str, float] = {}
    for s in srcs:
        sp = (s.get("speaker") or "").strip()
        if sp:
            spk_durs[sp] = spk_durs.get(sp, 0.0) + max(0.1, float(s.get("end", 0)) - float(s.get("start", 0)))
    if len(spk_durs) == 1:
        cue["speaker"] = next(iter(spk_durs))
    elif len(spk_durs) > 1:
        named = [sp for sp in spk_durs if not (sp.startswith("S") and sp[1:].isdigit())]
        if len(named) == 1:
            cue["speaker"] = named[0]
        else:
            best_sp, best_d = max(spk_durs.items(), key=lambda kv: kv[1])
            if best_d >= 0.6 * sum(spk_durs.values()):
                cue["speaker"] = best_sp
    cue["flags"] = flags
    _attach_ocr_check(cue, srcs, orig)
    _attach_ocr_typo_fix(cue, srcs, orig, src_lang)
    return cue


def _is_pure_kana(s: str) -> bool:
    return bool(s) and all("\u3040" <= ch <= "\u30ff" or ch in "ー・" for ch in s)


def _attach_ocr_typo_fix(cue, srcs, orig, src_lang="ja"):
    """当经视觉大模型清晰确认（vlm_verified=True 且无 ocr_check）的画面硬字幕，在整理阶段被按语音/语境替换了错别字
    （如原片硬字幕印错「立抗ですね」→ 纠偏为「立坑ですね」）时，自动记入 auto_edits（ocr_fixed 警告，保持 show_orig 默认自动不强开），
    提醒审校人核对画面是否原片印错字（排除标点空白、删同名外语装饰副标、半句语音拼接以及纯假名转同音汉字等正常整理）。"""
    from difflib import SequenceMatcher

    from . import autoedit

    if not cue.get("onscreen") or any(s.get("src") == "subs" for s in srcs):
        return
    if any(x.get("kind") == "ocr" for x in (cue.get("auto_edits") or [])):
        return
    ocr_srcs = [s for s in srcs if s.get("src") in SCREEN and (s.get("text") or "").strip()]
    if not ocr_srcs or not all(s.get("vlm_verified") and not s.get("ocr_check") for s in ocr_srcs):
        return
    screen_raw = "\n".join((s.get("text") or "").strip() for s in ocr_srcs)
    clean_orig = (orig or "").replace("｜", "").strip()
    n_scr = norm(screen_raw)
    n_org = norm(clean_orig)
    if not n_scr or not n_org or n_scr == n_org:
        return
    if n_org in n_scr or n_scr in n_org:
        return
    scr_lines = [nl for ln in screen_raw.splitlines() if (nl := norm(ln))]
    org_lines = [nl for ln in clean_orig.splitlines() if (nl := norm(ln))]
    if (org_lines and all(any(ol in sl for sl in scr_lines) for ol in org_lines)) or (
        scr_lines and all(any(sl in ol for ol in org_lines) for sl in scr_lines)
    ):
        return
    if full_sim(n_scr, n_org) < 65:
        return
    replaces = [
        (n_scr[i1:i2], n_org[j1:j2])
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, n_scr, n_org, autojunk=False).get_opcodes()
        if tag == "replace" and i2 > i1 and j2 > j1
    ]
    if not replaces:
        return
    pack = lang.get(src_lang)
    # 排除纯假名转同音汉字（如画面打假名「たてこうですね」→ 规范写汉字「立坑ですね」，画面并非错别字）
    if all(_is_pure_kana(sa) and not _is_pure_kana(sb) for sa, sb in replaces):
        if pack.phonetic_norm(n_scr) == pack.phonetic_norm(n_org):
            return
    diff_pairs = "、".join(f"「{sa}→{sb}」" for sa, sb in replaces[:3])
    autoedit.record(
        cue, "ocr", "orig", screen_raw, clean_orig, applied=True,
        reason=f"画面印字与整理原文存在字词差异（{diff_pairs}）：疑原片硬字幕错别字已按语音/语境纠偏，请对照画面确认（若确系原片错字，可开启显示原文）",
    )


def _attach_ocr_check(cue, srcs, orig):
    """将来源中经整帧确认为画面字幕（caption）但大模型自身两次复核字迹不一致或特写模糊未看清的 ocr_check 记录挂载到字幕 auto_edits 上，
    在编辑器画面右上角与检视栏提示人工确认（若已被同条广播字幕/语音或另一干净同文框印证则不再冗余打扰）。"""
    from . import autoedit
    from .refine import _fold

    flagged = [s for s in srcs if s.get("src") in SCREEN and isinstance(s.get("ocr_check"), dict)]
    if not flagged:
        return
    speech_txt = "\n".join(s.get("text", "") for s in srcs if s.get("src") in SPEECH and s.get("text"))
    if speech_txt and sim(orig, speech_txt) >= 85:
        return
    clean_folds = [_fold(s.get("text") or "") for s in srcs if s.get("src") in SCREEN and not s.get("ocr_check")]
    active = [s for s in flagged if not any(_fold(s.get("text") or "") and _fold(s.get("text") or "") in cf for cf in clean_folds)]
    if not active:
        return
    fo = _fold(orig)
    other = ""
    reasons = []
    for s in active:
        chk = s["ocr_check"]
        st = (s.get("text") or "").strip()
        alt = (chk.get("alt") or "").strip()
        r = (chk.get("reason") or "").strip()
        if r and r not in reasons:
            reasons.append(r)
        if not other and alt:
            fs, fa = _fold(st), _fold(alt)
            if fa and fo == fs and fa != fo:
                other = alt
            elif st and st in orig and alt != st:
                cand_full = orig.replace(st, alt, 1)
                if _fold(cand_full) != fo:
                    other = cand_full
    autoedit.record(
        cue, "ocr", "orig", orig, other, applied=False,
        reason="；".join(reasons) or "画面字识别字迹存疑，请对照画面确认",
    )


def info_geometry(srcs):
    """说明类字幕的位置和时间：以最主要的那条画面字（置信度 × 面积最大）为准，
    只并上挨着它的（标题分成两行识别的情况）；离得远的（画面另一处被误认成同样文字的）不算，
    否则位置会取到两处之间、时间也被拉长。返回 {"rect", "start", "end"}，没有位置返回 None。"""
    rs = [s for s in srcs if s.get("rect")]
    if not rs:
        return None
    area = lambda r: max(1e-6, (r[2] - r[0]) * (r[3] - r[1]))
    best = max(rs, key=lambda s: s.get("ocr_score", 1) * area(s["rect"]))

    def near(r, b):
        gap = max(b[3] - b[1], r[3] - r[1], 0.02) * 1.5  # 相隔不超过一行半
        same_row = min(r[3], b[3]) - max(r[1], b[1]) >= 0.5 * min(r[3] - r[1], b[3] - b[1])  # 同一行左右两段（“制作・著作　NHK”）
        return same_row or (r[0] < b[2] + gap and b[0] < r[2] + gap and r[1] < b[3] + gap and b[1] < r[3] + gap)

    group, rest = [best], [s for s in rs if s is not best]
    while True:  # 挨着组里任何一条的都并进来（竖着叠了三段的台标：上段挨中段、中段挨下段）
        add = [s for s in rest if any(near(s["rect"], g["rect"]) for g in group)]
        if not add:
            break
        group += add
        rest = [s for s in rest if s not in add]
    s_start = lambda s: s.get("visual_start", s["start"])
    b0, b1 = s_start(best), best["end"]
    b_dur = max(0.1, b1 - b0)
    b_area = area(best["rect"])
    b_len = max(1, len(norm(best.get("text") or "")))

    def _cross_card_badge(s):
        """跨连续多张卡片常驻的小角标（如两段周三预告共享的『水』或『BS4K』）：合并空间框但不拉长当前主体卡片起止时间。"""
        if s is best:
            return False
        s0, s1 = s_start(s), s["end"]
        n_ch = len(norm(s.get("text") or ""))
        return (0 < n_ch <= 5 and n_ch < b_len and area(s["rect"]) < 0.45 * b_area
                and ((b0 - s0) >= 1.5 or (s1 - b1) >= 1.5)
                and (s1 - s0) >= b_dur + 1.5)

    core = [s for s in group if not _cross_card_badge(s)]
    return {"rect": [min(s["rect"][0] for s in group), min(s["rect"][1] for s in group),
                     max(s["rect"][2] for s in group), max(s["rect"][3] for s in group)],
            "start": min(s_start(s) for s in core), "end": max(s["end"] for s in core)}


def shown(cues):
    """去掉标成 drop 的条目（旧版本翻译结果里，模型想丢掉的条目被当成了字幕）。"""
    return [c for c in cues if c.get("type") != "drop"]


def apply_result(chunk, result, tgt, src_lang, *, skip_sound_annotations=False, has_visual=False):
    """校验大模型结果，返回 (cues, 漏掉的 id)。时间由 src 计算。
    has_visual=True 表示本段整理已附带真实参考画面（模型直接看图+坐标判断同卡合并与独立对象分拆），不再用盲几何规则 split_labels 事后强拆。"""
    by_id = {it["id"]: it for it in chunk}
    seen, cues = set(), []
    for c in result.get("cues", []) or []:
        src = [s for s in (c.get("src") or []) if s in by_id and s not in seen]
        if not src:
            continue
        seen.update(src)
        if c.get("type") == "drop":  # 模型有时把要丢掉的条目写成 type 为 drop 的字幕，而不是放进 drop 列表
            continue
        if skip_sound_annotations and c.get("type") == "sfx":  # 跳过声音说明时，模型仍标成 sfx 的整条也一并丢弃
            continue
        srcs = [by_id[s] for s in src]
        raw_orig = (c.get("orig") or c.get("ja") or "").strip().replace(" / ", "\n")  # “ / ”是提示词里的换行
        if skip_sound_annotations and not raw_orig:
            continue
        orig = raw_orig or "\n".join(s["text"] for s in srcs)
        if invented(srcs, orig):
            log(f"  {'、'.join(src)}：画面上认出的是「{srcs[0]['text'][:20]}」，整理成了「{orig[:20]}」，没有来源作证，不要")
            continue
        orig = keep_subs_lines(srcs, keep_subs_wording(srcs, orig))
        tr = (c.get("tr") or c.get("zh") or "").strip()
        orig, tr = _clean_completed_sub_seam(srcs, orig, tr, src_lang, tgt)
        srcs, orig, tr, split = split_unspoken(srcs, orig, tr)
        srcs, loose = split_orphans(srcs, orig)
        labels = None if has_visual else split_labels(srcs, c.get("type"))
        if labels:
            cues += [make_cue([it], it["text"], "", tgt, c.get("type"), src_lang) for it in labels]
            continue
        cues.append(make_cue(srcs, orig, tr, tgt, c.get("type"), src_lang))
        cues += [make_cue([it], o, t, tgt, "info", src_lang) for it, o, t in split]
        # 内容没用进这条字幕的画面字：单独成一条说明（译文之后补翻），不再把台词的时间拉长
        cues += [make_cue([it], it["text"], "", tgt, "info", src_lang) for it in loose]
    for d in result.get("drop", []) or []:
        if d in by_id:
            seen.add(d)
    return cues, [i for i in by_id if i not in seen]


def _clean_completed_sub_seam(srcs, orig, tr, src_lang, tgt_code=""):
    """当自带字幕（subs）与标有 completes_sub 的句尾缺字语音（asr）合并补全为同一句（不含画面硬字幕来源），
    且合并后整句在一屏两行容量以内时，确定性清除模型可能残留在两来源衔接处的省字省略号与“｜”分屏符
    （例如「地元で代々　酒屋を経営する…｜相馬康穣さん。」→「地元で代々　酒屋を経営する相馬康穣さん。」）。"""
    if not orig or any(s["src"] in SCREEN for s in srcs):
        return orig, tr
    sub_ids = {s["id"] for s in srcs if s["src"] == "subs"}
    comp_asrs = [s for s in srcs if s["src"] == "asr" and s.get("completes_sub") in sub_ids]
    if not sub_ids or not comp_asrs:
        return orig, tr
    src_pack = lang.get(src_lang)
    if len(norm(orig.replace("｜", ""))) > 2 * src_pack.line_chars + 6:
        return orig, tr
    # 1) 仅清除两段衔接分界“｜”紧邻的省字省略号与“｜”分屏符（保留句中原本就有的停顿省略号，如「派手… 派手というか」）
    new_orig = orig
    if "｜" in new_orig and len(new_orig.split("｜")) == 2:
        p0, p1 = new_orig.split("｜")
        if len(norm(p1)) <= max(14, max(len(norm(a["text"])) for a in comp_asrs) + 2):
            p0_clean = re.sub(r"(?:[…‥⋯]+|\.{2,})\s*$", "", p0.rstrip())
            new_orig = p0_clean + p1.lstrip()
    # 2) 无“｜”但原 subs 末尾确有省字省略号、模型拼接时把「…」原样留在了补全词前面（如「…納めるのが…御用達。」）
    for s in srcs:
        if s["src"] == "subs" and re.search(r"(?:[…‥⋯]+|\.{2,})\s*$", s["text"]):
            stem = re.sub(r"(?:[…‥⋯]+|\.{2,})\s*$", "", s["text"]).split("\n")[-1].strip()
            if len(stem) >= 2:
                new_orig = re.sub(re.escape(stem) + r"\s*(?:[…‥⋯]+|\.{2,})\s*(?=\S)", stem, new_orig)
    if tr and "｜" in orig and "｜" not in new_orig and len(tr.split("｜")) == 2:
        tp0, tp1 = tr.split("｜")
        tp0 = re.sub(r"(?:[…‥⋯]+|\.{2,})\s*$", "", tp0.rstrip())
        join = " " if (tgt_code and lang.get(tgt_code).word_based) else ""
        tr = tp0 + join + tp1.lstrip()
    return new_orig, tr


def split_unspoken(srcs, orig, tr):
    """大模型把没人说出来的画面字（菜名、标题）和台词合成了一条时，按“｜”分段拆出来。
    只拆规则融合标了 over_speech（同一时间字幕在说别的话）的画面字。

    合在一起的话，这几个字会跟着台词提前出现、用台词的样式显示（明明没人说），还会和下一句台词时间重叠。
    原文和译文的段数一致、能找到和这条画面字整体对得上的连续几段才拆；拆不了就保持原样。
    返回 (留下的来源, 原文, 译文, [(拆出的画面字, 原文段, 译文段)])。"""
    speech = [s for s in srcs if s["src"] in SPEECH]
    screen = [s for s in srcs if s["src"] in SCREEN]
    if not speech or not screen:
        return srcs, orig, tr, []
    said = "".join(s["text"] + s.get("asr_hint", "") for s in speech)
    # 只拆“同一时间字幕在说别的话”的画面字。半句字幕、半句画面字是同一句话：画面字出现时字幕通常不重复显示，不会有这个标记
    loose = [s for s in screen if s.get("over_speech") and sim(s["text"], said) < 80]
    o_parts = orig.split("｜")
    t_parts = tr.split("｜") if tr else [""] * len(o_parts)  # 整理只出原文：没有译文，只按原文拆
    if not loose or len(o_parts) < 2 or len(o_parts) != len(t_parts):
        return srcs, orig, tr, []
    split = []
    for s in loose:
        # 找和这条画面字整体对得上的连续几段（“五十猛｜三次”这种两行的标签会被分成两段）；
        # 用整体相似度而不是部分包含：台词里提到同一个词（“昔は「虫踏み」と呼ばれていました”）不算
        best, span = 0.0, None
        for i in range(len(o_parts)):
            for j in range(i + 1, len(o_parts) + 1):
                if j - i >= len(o_parts):  # 至少留一段给台词
                    continue
                part = "".join(o_parts[i:j])
                score = full_sim(s["text"], part)
                # 大模型只保留了画面字的一部分（“冬を食べる／坂網鴨”只留“坂網鴨”）：这段是画面字的一部分、台词里又没有，也算
                if score < 70 and sim(part, s["text"]) >= 90 and sim(part, said) < 60 and len(part.strip()) >= 2:
                    score = 70
                if score > best:
                    best, span = score, (i, j)
        if not span or best < 70:
            continue
        i, j = span
        split.append((s, "｜".join(p.strip() for p in o_parts[i:j]), "｜".join(p.strip() for p in t_parts[i:j]) if tr else ""))
        del o_parts[i:j], t_parts[i:j]
    if not split:
        return srcs, orig, tr, []
    gone = {id(s) for s, _, _ in split}
    return [s for s in srcs if id(s) not in gone], "｜".join(o_parts), "｜".join(t_parts) if tr else "", split


def keep_subs_wording(srcs, orig):
    """字幕（subs）是官方文字，最可信：大模型整理原文时改掉的字（比如把人名“キミイ”换成了另一个人“一美”）改回字幕的写法。
    只改“替换”的小片段（前后都对得上、两边都不超过 6 个字）；大模型删掉的、加进来的（画面字的半句）不动；“｜”位置保持。"""
    subs = sorted((s for s in srcs if s["src"] == "subs"), key=lambda s: s["start"])
    if not subs:
        return orig
    ref = "".join(s["text"].replace("➡", "").replace(" / ", "").replace("\n", "") for s in subs)
    flat, bars = "", []
    for ch in orig:
        if ch == "｜":
            bars.append(len(flat))
        else:
            flat += ch
    out, moved = "", {}  # moved：原来第 i 个字 → 新文字里的位置（放回“｜”用）
    ops = SequenceMatcher(None, flat, ref, autojunk=False).get_opcodes()
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        if op == "insert":
            continue
        start = len(out)
        # 只改“夹在两段相同文字中间、长短差不多”的替换（字被换掉了）；只是全角半角、空格不同的不改；
        # 删掉括号说明后只剩空白或标点的也不补回。
        swap = (op == "replace" and max(i2 - i1, j2 - j1) <= 6 and abs((i2 - i1) - (j2 - j1)) <= 2
                and 0 < k < len(ops) - 1 and ops[k - 1][0] == "equal" and ops[k + 1][0] == "equal"
                and "\n" not in flat[i1:i2] and bool(norm(flat[i1:i2])) and norm(flat[i1:i2]) != norm(ref[j1:j2]))
        if swap:
            for i in range(i1, i2):
                moved[i] = start if i == i1 else start + (j2 - j1)
            out += ref[j1:j2]
        else:
            for i in range(i1, i2):
                moved[i] = start + (i - i1)
            out += flat[i1:i2]
    moved[len(flat)] = len(out)
    for p in sorted({moved[b] for b in bars}, reverse=True):
        out = out[:p] + "｜" + out[p:]
    return out


def keep_subs_lines(srcs, orig):
    """字幕是官方文字：大模型整理原文时整行漏抄了（两行的字幕「水鳥が快適に生息できる環境が／守られていると➡」只抄了第一行），
    补回去，放在同一条字幕前一行的后面（换行照字幕的）；找不到前一行就放在后一行前面，都找不到不补。
    只补整行都没出现的、有 4 个字以上的行；只有括号里的说明（「(げたの音)」）不补（整理可能有意拿掉）。"""
    subs = sorted((s for s in srcs if s["src"] == "subs"), key=lambda s: s["start"])
    lines = [ln.replace("➡", "").strip() for s in subs for ln in s["text"].replace(" / ", "\n").split("\n")]
    lines = [ln for ln in lines if ln]
    for k, ln in enumerate(lines):
        bare = _BRACKET_NOTE.sub("", ln)
        if len(norm(bare)) < 4 or covered(ln, orig) >= 0.5 or covered(bare, orig) >= 0.5:
            continue
        prev = next((p for p in reversed(lines[:k]) if covered(p, orig) >= 0.9 and p in orig), None)
        nxt = next((p for p in lines[k + 1:] if covered(p, orig) >= 0.9 and p in orig), None)
        if prev:
            i = orig.index(prev) + len(prev)
            orig = orig[:i] + "\n" + ln + orig[i:]
        elif nxt:
            i = orig.index(nxt)
            orig = orig[:i] + ln + "\n" + orig[i:]
        else:
            continue
        log(f"  字幕「{ln}」整理时漏掉了，补回原文")
    return orig


def split_orphans(srcs, orig):
    """大模型把“同一时间字幕在说别的话”的画面字并进了台词，但原文里根本没用它的内容（只是时间挨着），
    比如采访时画面上打出的问题概括、标签、注释：拆出来单独显示。返回 (留下的来源, 拆出的画面字)。"""
    if not any(s["src"] in SPEECH for s in srcs):
        return srcs, []
    text = orig.replace("｜", "")
    loose = [s for s in srcs if s["src"] in SCREEN and s.get("over_speech") and covered(s["text"], text) < 0.8]
    if not loose:
        return srcs, []
    return [s for s in srcs if s not in loose], loose


def invented(srcs, orig):
    """整理只该合并、纠正错字，不该编：只有画面字（没有广播字幕、语音）的一条，整理后的原文和画面上认出的字、
    附带的语音参考连一半都对不上，就是模型自己编的（乱码「加他用のbに」被“纠正”成「三が日用の分に」，还当成了台词）。"""
    if not srcs or any(s["src"] in SPEECH for s in srcs):
        return False
    support = "\n".join(s["text"] + "\n" + s.get("asr_hint", "") for s in srcs)
    return covered(orig.replace("｜", ""), support) < 0.5


def split_labels(srcs, kind):
    """大模型把同一时间、画面上不同地方的几个标签合成了一条说明（老照片上分别标在两个人身上的「父」「啓全さん」，
    合起来成了“父亲 启全”，像是在说父亲叫启全）：各自单独一条。
    只拆说明类、各块字不挨着（不是同一块字的上下两行）、字互不相干（滚动的片尾字幕是同一行字换了位置，不拆）、
    同时在画面上的。返回拆开的各块；不用拆返回 None。"""
    if kind not in ("info", "name", "title") or len(srcs) < 2 or any(s["src"] not in SCREEN or not s.get("rect") for s in srcs):
        return None

    def apart(a, b):
        ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if ix > 0 and iy > 0:
            return False
        return not (ix > -0.02 and -iy <= min(a[3] - a[1], b[3] - b[1]))  # 左右有重合、上下紧挨着：同一块的两行

    pairs = [(a, b) for i, a in enumerate(srcs) for b in srcs[i + 1:]]
    together = lambda a, b: min(a["end"], b["end"]) - max(a["start"], b["start"]) >= 0.5 * min(a["end"] - a["start"], b["end"] - b["start"])
    if all(apart(a["rect"], b["rect"]) and sim(a["text"], b["text"]) < 50 and together(a, b) for a, b in pairs):
        return sorted(srcs, key=lambda s: (s["start"], s["rect"][1], s["rect"][0]))
    return None


def fallback(chunk, missing, tgt, src_lang):
    """模型漏掉的条目：字幕和底部台词画面字保留原文（不译），其余丢弃。"""
    from ..fusion.fuse import _bottom_center

    return [make_cue([it], it["text"], "", tgt, "dialogue", src_lang, fallback=True)
            for it in chunk if it["id"] in missing
            and (it["src"] in ("subs", "telop") or (it["src"] == "ocr" and it.get("rect") and _bottom_center(it)))]


def merge_dup_info(cues, keep=()):
    """同一块画面字被识别成了两条（两行的人名条被跟踪成上下两条、文字却一样）：合成一条，不再显示两遍。
    条件：都是说明类、文字几乎一样、时间重叠一半以上。keep 里的（手动改过的）不动。"""
    info = sorted((c for c in cues if c.get("type") in ("info", "name", "title") and c.get("id") not in keep),
                  key=lambda c: c["start"])
    gone = set()
    for i, a in enumerate(info):
        if id(a) in gone:
            continue
        for b in info[i + 1:]:
            if b["start"] > a["end"]:
                break
            if id(b) in gone:
                continue
            ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
            same = full_sim(a["orig"]["text"].replace("｜", ""), b["orig"]["text"].replace("｜", "")) >= 85
            if same and ov > 0.5 * min(a["end"] - a["start"], b["end"] - b["start"]):
                a["sources"] = a.get("sources", []) + [s for s in b.get("sources", []) if s not in a.get("sources", [])]
                a["start"], a["end"] = min(a["start"], b["start"]), max(a["end"], b["end"])
                a["tr"] = {**(b.get("tr") or {}), **(a.get("tr") or {})}
                a_has_ocr = any(x.get("kind") == "ocr" for x in a.get("auto_edits") or [])
                b_has_ocr = any(x.get("kind") == "ocr" for x in b.get("auto_edits") or [])
                if a_has_ocr and not b_has_ocr:
                    from . import autoedit

                    autoedit.drop(a, "ocr")
                gone.add(id(b))
    return [c for c in cues if id(c) not in gone]


def finalize(cues):
    """去掉重复的说明、排序、编号。"""
    cues[:] = merge_dup_info(cues)
    cues.sort(key=lambda c: (c["start"], c["end"]))
    for i, c in enumerate(cues, 1):
        c["id"] = f"q{i}"
    return cues


def normalize_terms_orthography(terms, tgt_pack):
    """将术语表中的目标语言译法（及中文说明备注）统一归正为目标语言官方规范字形（如 飞騨→飞驒、中嶋雫→中岛雫）。"""
    if not terms or tgt_pack is None:
        return terms
    norm_note = tgt_pack.code.startswith("zh")
    for i, t in enumerate(terms):
        if not isinstance(t, dict):
            continue
        tr_v = t.get("tr")
        nt_v = t.get("note")
        new_tr = tgt_pack.normalize_orthography(tr_v) if isinstance(tr_v, str) and tr_v else tr_v
        new_nt = tgt_pack.normalize_orthography(nt_v) if (norm_note and isinstance(nt_v, str) and nt_v) else nt_v
        if new_tr != tr_v or new_nt != nt_v:
            upd = dict(t)
            if new_tr != tr_v:
                upd["tr"] = new_tr
            if new_nt != nt_v:
                upd["note"] = new_nt
            terms[i] = upd
    return terms


def merge_terms(known, new):
    """作品术语表在前（人工确认过的优先），新术语按去空白规范化去重后追加（保留缺失的读音/别名）。"""
    from ..core.glossary import merge_terms as _merge_terms

    return _merge_terms(known, new)


def recall(chunk, done, tgt_code, per_item=2, limit=15):
    """译文记忆：这一段里和前面已经翻好的字幕原文相同 / 很像的条目，找出前面的译法和前后各一句。
    只是给大模型参考，沿用还是另译由它按前后文判断（同样的话换了场景可能是另一回事）。
    规整后完全相同的不限长度（「ほ〜い」这种短句也要前后一致）；相近的只看相似度阈值
    （ratio = 2M/(m+n)，较短一句少于 5 个字时不完全相同到不了 90）。前面有几种译法就各给一条（最早那条），
    只差标点的算同一种，每条最多给 per_item 种。
    返回 [(条目 id, 前面那条的开始时间, 前面的原文, 前面的译文, 前一句原文, 后一句原文)]。"""
    # 前面每条字幕整句，加上它的每一段（一句话常被拆在两块画面字里，这里的条目只是其中一块）
    keys = [{norm(c["orig"]["text"].replace("｜", ""))} | {norm(p) for p in c["orig"]["text"].split("｜")} for c in done]
    out = []
    for it in chunk:
        a = norm(it["text"].replace("➡", ""))
        if not a:
            continue
        seen, picked = set(), []
        for i, bs in enumerate(keys):
            if not any(b and (a == b or full_sim(a, b) >= 90) for b in bs):
                continue
            tr = done[i].get("tr", {}).get(tgt_code, {}).get("text", "")
            if tr and (norm(tr) or tr) not in seen:
                seen.add(norm(tr) or tr)
                picked.append(i)
        for i in picked[:per_item]:
            ctx = lambda j: done[j]["orig"]["text"] if 0 <= j < len(done) else ""
            out.append((it["id"], done[i]["start"], done[i]["orig"]["text"], done[i]["tr"][tgt_code]["text"], ctx(i - 1), ctx(i + 1)))
    return out[:limit]


def organize_api(items, cfg, cache_dir, src_code, known_terms, *, video=None, grid_dir=None,
                 on_vision_unsupported=None):
    """整理（只出原文，不翻译）：术语表 / 概要 → 分段把几路来源合并成一条条字幕（多来源合并、纠正错字、分类、丢杂字）。
    要看译文才能定的合并、分屏放在翻译那一步。提供 video + grid_dir 时按段附 3×3 参考画面拼图（不支持图片的接口自动降级纯文本）。
    返回 (cues, glossary)。"""
    from pathlib import Path

    from .client import FatalLLMError, LLM, is_vision_unsupported_error

    llm = LLM(cfg, cache_dir=cache_dir, effort=cfg.effort("organize"), purpose="organize")
    src = lang.get(src_code)
    tgt_code = lang.canonical(cfg.project.targets[0])
    tgt = lang.get(tgt_code)

    asr_only = prompts.is_asr_only(items)
    merge_asr_speech = prompts.is_asr_speech_primary(items)
    content_kind = getattr(cfg.project, "content_kind", "auto") or "auto"

    log("生成源语言概要 / 专名正字与读音")
    gl = llm.chat_json(
        prompts.source_glossary_system(src, cfg.project.context, cfg.project.synopsis,
                                       asr_only=asr_only, content_kind=content_kind),
        prompts.glossary_input(items, known_terms),
    )
    src_only_terms = []
    for t in gl.get("terms") or []:
        if not isinstance(t, dict) or not (t.get("src") or "").strip():
            continue
        entry = {"src": src.normalize_orthography(t["src"].strip())}
        if (t.get("reading") or "").strip():
            entry["reading"] = t["reading"].strip()
        if (t.get("type") or "").strip():
            entry["type"] = t["type"].strip()
        src_only_terms.append(entry)
    terms = merge_terms(known_terms, src_only_terms)
    normalize_terms_orthography(terms, tgt)
    summary_txt = src.normalize_orthography((gl.get("summary") or "").strip())
    style_profile = (gl.get("style_profile") or "").strip()
    glossary = {
        "summary": summary_txt,
        **({"style_profile": style_profile} if style_profile else {}),
        "terms": terms,
        "new": 0,
    }
    gl_text = prompts.glossary_text(terms, include_untranslated=True)

    skip_sound = bool(cfg.subs.skip_sound_annotations)
    system = prompts.organize_system(src, cfg.project.context, cfg.project.synopsis,
                                     skip_sound_annotations=skip_sound, asr_only=asr_only,
                                     merge_asr_speech=merge_asr_speech, content_kind=content_kind)
    chunks = chunk_items(items, cfg.llm.chunk_seconds, cfg.llm.chunk_max_items)
    use_grids = bool(video and grid_dir and Path(video).is_file())
    if use_grids:
        from ..sources import asr_visual
    all_cues = []
    grids_ever_ok = False

    def _ask_chunk(user_text, chunk_grids):
        nonlocal use_grids, grids_ever_ok
        if use_grids and chunk_grids:
            try:
                res = llm.chat_json(system, user_text + prompts.ORGANIZE_GRIDS_NOTE, chunk_grids)
                grids_ever_ok = True
                return res, True
            except FatalLLMError as e:
                if grids_ever_ok or not is_vision_unsupported_error(e):
                    raise
                use_grids = False
                if callable(on_vision_unsupported):
                    on_vision_unsupported()
                log(f"  整理接口不接受图片（{str(e)[:120]}），这一集改为不带画面拼图整理")
        return llm.chat_json(system, user_text), False

    for i, chunk in enumerate(chunks, 1):
        progress(i - 1, len(chunks), f"整理 {i}/{len(chunks)} 段", every=0)
        log(f"整理第 {i}/{len(chunks)} 段（{fmt_time(chunk[0]['start'])} 起，{len(chunk)} 条）")
        prompt = prompts.organize_prompt(chunk, gl_text, glossary["summary"], all_cues[-6:], asr_only=asr_only)
        chunk_grids = []
        if use_grids:
            c_start, c_end = float(chunk[0]["start"]), float(max(x["end"] for x in chunk))
            chunk_grids = asr_visual.extract_chunk_grids(
                video, c_start, c_end,
                Path(grid_dir) / f"chunk_{i:03d}_{int(c_start)}_{int(c_end)}",
                interval=5.0, abs_time=True,
            )
        raw_res, used_visual = _ask_chunk(prompt, chunk_grids)
        cues, missing = apply_result(chunk, raw_res, tgt_code, src.code,
                                     skip_sound_annotations=skip_sound, has_visual=used_visual)
        if missing:
            log(f"  模型漏了 {len(missing)} 条，补问一次")
            retry, retry_visual = _ask_chunk(prompt + f"\n\n上次输出漏掉了这些 id：{', '.join(missing)}。请重新完整输出。", chunk_grids)
            cues2, missing2 = apply_result(chunk, retry, tgt_code, src.code,
                                           skip_sound_annotations=skip_sound, has_visual=retry_visual)
            if len(missing2) < len(missing):
                cues, missing = cues2, missing2
            cues += fallback(chunk, missing, tgt_code, src.code)
        all_cues += sorted(cues, key=lambda x: x["start"])
    for c in all_cues:
        c["tr"] = {}  # 整理不翻译：模型顺手写了译文也不要
    return finalize(all_cues), glossary


MERGE_MAX, MERGE_GAP, MERGE_DUR, ONSCREEN_GAP = 4, 2.0, 12.0, 0.8


def can_merge(group):
    """翻译时合成一条的几条：都是对话或都是旁白、总“｜”分段不超过 MERGE_MAX、总时长不超过 MERGE_DUR、
    相邻间隔不超过 MERGE_GAP（两条均含画面字时不超过 ONSCREEN_GAP，避免跨明显画面空档硬并多块屏幕字）。"""
    from ..core import segments

    if len(group) > MERGE_MAX or len({c.get("type") for c in group}) != 1 or group[0].get("type") not in ("dialogue", "monologue", "narration"):
        return False
    spks = {c.get("speaker") for c in group if (c.get("speaker") or "").strip()}
    if len(spks) > 1:
        return False
    if sum(len(segments.pieces(c["orig"]["text"])) or 1 for c in group) > MERGE_MAX:
        return False
    if max(c["end"] for c in group) - min(c["start"] for c in group) > MERGE_DUR:
        return False
    for a, b in zip(group, group[1:]):
        gap = b["start"] - a["end"]
        limit = ONSCREEN_GAP if (a.get("onscreen") and b.get("onscreen")) else MERGE_GAP
        if gap > limit:
            return False
    return True


def merge_cues(group, tr, tgt_code):
    """几条整理好的字幕合成一条：原文按顺序用“｜”接起来（每条原来是一屏），时间、来源合起来。"""
    c = dict(group[0])
    c["flags"] = list(c.get("flags", []))
    if c.get("auto_edits"):
        c["auto_edits"] = [dict(x) for x in c["auto_edits"]]
    if len(group) > 1:
        srcs, flags, merged_edits = [], [], []
        joined_orig = "｜".join(g["orig"]["text"] for g in group)
        for gi, g in enumerate(group):
            srcs += [s for s in g.get("sources", []) if s not in srcs]
            flags += [f for f in g.get("flags", []) if f not in flags]
            for ae in g.get("auto_edits") or ():
                if any(x.get("kind") == ae.get("kind") and x.get("field") == ae.get("field") for x in merged_edits):
                    continue
                cp = dict(ae)
                if cp.get("field") == "orig":
                    if cp.get("after"):
                        parts_after = [x["orig"]["text"] for x in group]
                        parts_after[gi] = cp["after"]
                        cp["after"] = "｜".join(parts_after)
                    cp["before"] = joined_orig
                merged_edits.append(cp)
        c.update(start=min(g["start"] for g in group), end=max(g["end"] for g in group), sources=srcs, flags=flags,
                 onscreen=any(g.get("onscreen") for g in group),
                 orig=dict(group[0]["orig"], text=joined_orig))
        if merged_edits:
            c["auto_edits"] = merged_edits
        else:
            c.pop("auto_edits", None)
        if not (c.get("speaker") or "").strip():
            spk = next((g["speaker"] for g in group if (g.get("speaker") or "").strip()), None)
            if spk:
                c["speaker"] = spk
    c["tr"] = {**(c.get("tr") or {}), tgt_code: {"text": tr}}
    return c


def apply_translation(chunk, result, tgt_code):
    """校验翻译结果：每项 ids 是一条或连续几条（合成一条，见 can_merge）。返回 (翻好的字幕, 没翻到的条目)。
    合并不合规矩、译文是空的，这几条都当没翻到。"""
    pos = {c["id"]: i for i, c in enumerate(chunk)}
    tgt_pack = lang.get(tgt_code)
    seen, out = set(), []
    for x in (result or {}).get("items") or []:
        if not isinstance(x, dict):
            continue
        ids = x.get("ids") if isinstance(x.get("ids"), list) else ([x["id"]] if x.get("id") else [])
        ids = [str(i) for i in ids]
        if not ids or len(set(ids)) != len(ids) or any(i not in pos or i in seen for i in ids):
            continue
        ix = sorted(pos[i] for i in ids)
        group = [chunk[i] for i in ix]
        tr = tgt_pack.normalize_orthography((x.get("tr") or "").strip().replace(" / ", "\n"))
        if not tr or ix != list(range(ix[0], ix[-1] + 1)) or (len(group) > 1 and not can_merge(group)):
            continue
        seen.update(ids)
        out.append(merge_cues(group, tr, tgt_code))
    return out, [c for c in chunk if c["id"] not in seen]


def listen_note(chunk):
    """这几条里有听原声的标注时，提示词后面加上标注的说明（没有标注时提示词和以前一样，缓存照用）。"""
    from .listen import NOTE

    return NOTE if any(c.get("listen") for c in chunk) else ""


def chunk_images(chunk, frames):
    """这几条字幕的画面：每条取第一张有截图的来源。"""
    out = []
    for c in chunk:
        p = next((frames[s] for s in c.get("sources") or [] if frames.get(s)), None)
        if p:
            out.append({"path": str(p), "label": f"图 {len(out) + 1} · {c['id']}", "detail": "low"})
    return out


class Asker:
    """带画面问；接口不收图片（模型不支持看图）就这一集剩下的都不带图。"""

    def __init__(self, llm, frames):
        self.llm, self.frames, self.use, self.ever_ok = llm, frames or {}, bool(frames), False

    def __call__(self, system, prompt, chunk, limit=None):
        from .client import FatalLLMError, is_vision_unsupported_error

        imgs = chunk_images(chunk, self.frames)[:limit] if self.use else []
        if imgs:
            try:
                res = self.llm.chat_json(system, prompt + prompts.FRAMES_NOTE, imgs)
                self.ever_ok = True
                return res
            except FatalLLMError as e:
                if self.ever_ok or not is_vision_unsupported_error(e):
                    raise
                self.use = False
                log(f"  翻译接口不接受图片（{str(e)[:120]}），这一集改为不带画面截图翻译")
        return self.llm.chat_json(system, prompt)


def learn_terms(glossary, res, tgt_pack=None):
    """这一段/这一组新定下的专名译法（术语表里尚未有译名的专有名词/特定名物）记下来，后面各段沿用，并自动继承源语言阶段提取的读音。"""
    raw_new = (res or {}).get("new_terms") or []
    learned = []
    for t in raw_new:
        if not isinstance(t, dict):
            continue
        s = (t.get("src") or "").strip()
        tr = (t.get("tr") or "").strip()
        if not s or not tr:
            continue
        learned.append({
            "src": s,
            "tr": tr,
            "type": (t.get("type") or "").strip() or "其他",
            "note": (t.get("note") or "").strip() or "翻译时补充",
        })
    if learned:
        if tgt_pack is not None:
            normalize_terms_orthography(learned, tgt_pack)
        glossary["terms"] = merge_terms(glossary["terms"], learned)


def _translation_context(project_context: str, summary: str, style_profile: str = "", content_kind: str = "auto") -> str:
    """合并用户写的节目说明（风格、称呼约定等）、体裁语体基调与本集概要，作为宏观大前提参考。"""
    parts = []
    base = (project_context or "").strip()
    if base:
        parts.append(base)
    kind_lbl = prompts.CONTENT_KIND_LABELS.get(content_kind, "")
    sp = (style_profile or "").strip()
    macro = "；".join(x for x in (f"节目大类：{kind_lbl}" if kind_lbl else "", sp) if x)
    if macro and macro not in base:
        parts.append(f"体裁与语体基调（仅作宏观大前提参考，具体用词依当段场景、画面实物、语气和句式判断）：{macro}")
    ep = (summary or "").strip()
    if ep and ep not in base:
        parts.append(f"本集概要：{ep}" if parts else ep)
    return "\n\n".join(parts)


def _localize_summary(llm, glossary, src, tgt):
    """整集翻译与专名全部定稿后，按最终确认的术语表将源语言概要译为目标语言，供界面“术语表”页展示且与全集译名 100% 一致。"""
    raw_sum = (glossary.get("summary") or "").strip()
    if not raw_sum or src.code == tgt.code or not tgt.leftover(raw_sum):
        return
    gl_text = prompts.glossary_text(glossary.get("terms") or [])
    system = (
        f"你是{src.name}→{tgt.name}影视字幕编辑。请将下面的本集概要准确译为简洁通顺的{tgt.name}（3~6 句话），"
        "文中涉及的人名、地名、专有名词与特色名物严格采用给定术语表中的指定译名。\n"
        f"{tgt.prompt_lexicon_rules()}\n"
        '只输出 JSON：{"summary": "译好的本集概要"}'
    )
    user = (f"## 已定稿术语表\n{gl_text}\n\n" if gl_text != "（无）" else "") + f"## 源语言概要\n{raw_sum}"
    try:
        res = llm.chat_json(system, user)
        tr_sum = (res.get("summary") or "").strip()
        if tr_sum:
            glossary["summary_source"] = raw_sum
            glossary["summary"] = tgt.normalize_orthography(tr_sum) if tgt.code.startswith("zh") else tr_sum
    except Cancelled:
        raise
    except Exception as e:
        log(f"  本集概要转写目标语言跳过，保留源语言概要：{e}")


def translate_chunks(llm, cues, glossary, cfg, src, tgt, tgt_code, frames=None):
    """普通翻译：整理好的字幕按时间分段，一段一段翻（带前文译文、译文记忆、画面），可以把相邻几条合成一条翻。
    这一集新定下的译名记进 glossary["terms"]。返回翻好的字幕（没翻到的留着空译文，之后补翻）。"""
    system = prompts.translate_system(src, tgt, _translation_context(cfg.project.context, glossary.get("summary", "")),
                                      cfg.render.lang_options.get(tgt_code, {}))
    ask = Asker(llm, frames)
    chunks = chunk_items(cues, cfg.llm.chunk_seconds, cfg.llm.chunk_max_items)
    done = []
    for i, chunk in enumerate(chunks, 1):
        progress(i - 1, len(chunks), f"翻译 {i}/{len(chunks)} 段", every=0)
        log(f"翻译第 {i}/{len(chunks)} 段（{fmt_time(chunk[0]['start'])} 起，{len(chunk)} 条）")
        gl_text = prompts.glossary_text(glossary["terms"])
        memory = recall([{"id": c["id"], "text": c["orig"]["text"]} for c in chunk], done, tgt_code)
        prompt = prompts.translate_prompt(chunk, gl_text, glossary.get("summary"), done[-6:], tgt_code, memory)
        prompt += listen_note(chunk)
        res = ask(system, prompt, chunk)
        out, missing = apply_translation(chunk, res, tgt_code)
        if missing:
            log(f"  模型漏了 {len(missing)} 条，补问一次")
            res2 = ask(system, prompt + f"\n\n上次输出漏掉了这些 id：{', '.join(c['id'] for c in missing)}。请重新完整输出。", chunk)
            out2, missing2 = apply_translation(chunk, res2, tgt_code)
            if len(missing2) < len(missing):
                res, out, missing = res2, out2, missing2
        learn_terms(glossary, res, tgt_pack=tgt)
        done += sorted(out + [dict(c, flags=list(c.get("flags", []))) for c in missing], key=lambda c: (c["start"], c["end"]))
    return done


def translate_api(cues, glossary, items, cfg, cache_dir, src_code, known_terms, frames=None):
    """翻译（只翻一次，思考程度用在这一次）：整理好的字幕 → 普通翻译或分组按顺序翻（都可以把相邻几条合成一条翻）
    → 补翻漏掉的 → 按来源重新分段、拆太长的 → 术语核对、重复句一致性检查 → 其余目标语言。
    items：融合后的来源条目（分段时看来源的时间）；frames：{来源条目 id: 画面截图路径}。返回 (cues, glossary)。"""
    from .client import LLM
    from .consistency import unify

    llm = LLM(cfg, cache_dir=cache_dir)
    deep = LLM(cfg, cache_dir=cache_dir, effort=cfg.effort("translate"))
    src = lang.get(src_code)
    targets = [lang.canonical(t) for t in cfg.project.targets]
    tgt_code = targets[0]
    tgt = lang.get(tgt_code)
    n_before = len(cues)
    content_kind = getattr(cfg.project, "content_kind", "auto") or "auto"
    translation_cfg = cfg.model_copy(deep=True)
    translation_cfg.project.context = _translation_context(
        cfg.project.context,
        glossary.get("summary", ""),
        style_profile=glossary.get("style_profile", ""),
        content_kind=content_kind,
    )
    normalize_terms_orthography(glossary["terms"], tgt)
    fix_terms(llm, glossary["terms"], src, tgt, translation_cfg.project.context)  # 整理时定的译法夹着原文的（旧工程的整理结果）先改好再翻
    normalize_terms_orthography(glossary["terms"], tgt)
    fixed = {ws_norm(t.get("src")): t for t in glossary["terms"] if ws_norm(t.get("src"))}
    known_terms = [fixed.get(ws_norm(t.get("src")), t) for t in known_terms or []]  # 分组翻按作品术语表重排术语，用改好的那份
    if cfg.llm.grouped:
        from . import fine

        cues = fine.run(deep, llm, cues, translation_cfg, src, tgt, tgt_code, glossary, known_terms, frames)
    else:
        if deep.effort:
            log(f"翻译：思考程度「{deep.effort}」")
        cues = translate_chunks(deep, cues, glossary, translation_cfg, src, tgt, tgt_code, frames)
    if len(cues) < n_before:
        log(f"翻译时合并了 {n_before - len(cues)} 处（一句话被拆在几屏里、按原来的分法拆开译不通顺）")
    cues = finalize(cues)
    terms = glossary["terms"]
    normalize_terms_orthography(terms, tgt)
    fix_terms(llm, terms, src, tgt, translation_cfg.project.context)  # 人物表、翻译时新收的
    normalize_terms_orthography(terms, tgt)
    known_tr_cnt = sum(1 for t in (known_terms or []) if (t.get("tr") or "").strip())
    cur_tr_cnt = sum(1 for t in terms if (t.get("tr") or "").strip())
    glossary["new"] = max(0, cur_tr_cnt - known_tr_cnt)
    gl_text = prompts.glossary_text(terms)
    translate_missing(llm, cues, src, tgt_code, gl_text, translation_cfg)
    by_id = {it["id"]: it for it in items}
    resegment(llm, cues, by_id, src, tgt_code, translation_cfg)
    split_long(llm, cues, by_id, src, tgt_code, translation_cfg)
    restore_labels(cues, terms, tgt_code)
    # 后处理统一走：代码找候选 → 模型带上下文 / 画面确认（可以拒绝）→ 代码复查 → 记进 auto_edits
    enforce_terms(llm, cues, terms, src, tgt_code, translation_cfg, frames=frames)
    unify(llm, cues, src, tgt, tgt_code, terms=terms, summary=translation_cfg.project.context, frames=frames)
    fix_leftover(llm, cues, terms, src, tgt, tgt_code, translation_cfg)
    for c in cues:
        tr_obj = (c.get("tr") or {}).get(tgt_code)
        if tr_obj and tr_obj.get("text"):
            tr_obj["text"] = tgt.normalize_orthography(tr_obj["text"])
    _localize_summary(llm, glossary, src, tgt)

    for extra in targets[1:]:
        translate_extra(llm, cues, src, extra, tgt_code, gl_text, translation_cfg)
    return cues, glossary


_KATA = "ァ-ヺー"
_HIRA = "ぁ-ゖー"  # 平假名名字（“みーちゃん”）


def _mentions(text, name):
    """原文里有没有提到这个名字。片假名名字要前后都不接着片假名（“イナ”不算“イナゴ”）；
    平假名名字前面不能接着长音 / 片假名（“みー”不算“まーみー”里的那半截）；前面接助词（“これはみーちゃん”）、后面接“ちゃん”“の”照样算。
    其余词 / 短语忽略全角半角和空白差异（如「もういちど　日本を見つける」匹配「もういちど 日本を見つける」）。"""
    n = unicodedata.normalize("NFKC", (name or "").strip())
    if not n:
        return False
    t = unicodedata.normalize("NFKC", text or "")
    if re.fullmatch(f"[{_KATA}]+", n):
        return re.search(f"(?<![{_KATA}]){re.escape(n)}(?![{_KATA}])", t) is not None
    if re.fullmatch(f"[{_HIRA}]+", n):
        return re.search(f"(?<![{_KATA}]){re.escape(n)}", t) is not None
    kn = ws_norm(n)
    return bool(kn) and kn in ws_norm(t)


def _spans(text, name):
    """名字在原文里出现的位置（ws_norm 后的坐标），匹配规则同 _mentions。"""
    n = unicodedata.normalize("NFKC", (name or "").strip())
    if not n:
        return []
    t = ws_norm(text)
    if re.fullmatch(f"[{_KATA}]+", n):
        pat = f"(?<![{_KATA}]){re.escape(n)}(?![{_KATA}])"
    elif re.fullmatch(f"[{_HIRA}]+", n):
        pat = f"(?<![{_KATA}]){re.escape(n)}"
    else:
        kn = ws_norm(n)
        if not kn:
            return []
        pat = re.escape(kn)
    return [(m.start(), m.end()) for m in re.finditer(pat, t)]


def term_misses(cues, terms, tgt_code):
    """译文里没按术语表翻的名字 / 术语：[(条目序号, [(原文, 译名)])]。术语表里的每一条都查（人名、店名、食物、器物都一样，
    术语表就是用来保证全集统一的）。“ミーちゃん”去掉敬称是“ミー”：长音也算字，两个字的名字不能当成太短跳过。
    术语重叠时按最长匹配：原文里被更长的术语整个盖住的那一处不再单独要求短术语
    （「猫つぐら→稻草猫窝」里的「つぐら→稻草笼」不算漏，否则两个要求互相矛盾，改哪个都不对）。"""
    want, tgt = [], lang.get(tgt_code)
    for t in terms:
        s = re.sub(r"(さん|様|君|ちゃん|くん)$", "", (t.get("src") or "").strip())
        tr = re.split(r"[（(]", (t.get("tr") or "").strip())[0].strip()  # “常用名（当地叫法）”只要求前半
        if tgt.leftover(t.get("tr"), t.get("src")):  # 译法里夹着看不懂的字（fix_terms 没改好的）：照它改只会把这些字搬进译文
            continue
        if len(re.sub(r"\s", "", s)) >= 2 and norm(s) and tr and (s, tr) not in want:
            want.append((s, tr))
    out = []
    for i, c in enumerate(cues):
        tr = c.get("tr", {}).get(tgt_code, {}).get("text", "")
        if not tr:
            continue
        tr_norm = ws_norm(tr)
        hits = [(s, t, sp) for s, t in want if (sp := _spans(c["orig"]["text"], s))]
        miss = []
        for s, t, sp in hits:
            free = [a for a in sp if not any(b[1] - b[0] > a[1] - a[0] and b[0] <= a[0] and a[1] <= b[1]
                                             for _, _, sp2 in hits for b in sp2)]
            if free and ws_norm(t) not in tr_norm:
                miss.append((s, t))
        if miss:
            out.append((i, miss))
    return out


def _miss_names(cue, tr_text, terms, tgt_code):
    probe = dict(cue, tr={**(cue.get("tr") or {}), tgt_code: {"text": tr_text}})
    return {s for _, m in term_misses([probe], terms, tgt_code) for s, _ in m}


def term_breaks(cue, old, new, terms, tgt_code):
    """把译文从 old 改成 new 会不会破坏术语：返回改完后新出现的“漏术语”（术语表最优先，自动改写不能把它改坏）。"""
    if not terms:
        return []
    return sorted(_miss_names(cue, new, terms, tgt_code) - _miss_names(cue, old, terms, tgt_code))


def review_text(cues, idxs, tgt_code, around=2):
    """后处理请模型确认时每条字幕的写法，和翻译时对齐：时间、类型、原文、听原声标注、现在的译文，
    加上前后各 around 条（带译文）。返回 {序号: 文字}。"""
    from .fine import KIND
    from .listen import note_text

    flat = lambda t: (t or "").replace("\n", " / ")
    tr = lambda c: flat(c.get("tr", {}).get(tgt_code, {}).get("text", ""))
    ctx = lambda c: f"{flat(c['orig']['text'])} → {tr(c) or '（未译）'}"
    out = {}
    for i in idxs:
        c = cues[i]
        pre = [ctx(x) for x in cues[max(0, i - around):i]]
        post = [ctx(x) for x in cues[i + 1:i + 1 + around]]
        out[i] = (f"[{c['id']}] {fmt_time(c['start'])} {KIND.get(c.get('type'), c.get('type') or '')}：原文：{flat(c['orig']['text'])}"
                  f"{note_text(c)}\n　译文：{tr(c)}"
                  + (f"\n　前文：{'；'.join(pre)}" if pre else "")
                  + (f"\n　后文：{'；'.join(post)}" if post else ""))
    return out


def terms_in(cues, terms):
    """这几条原文里出现的术语（给确认步骤看：术语表里的译名不要动）。"""
    text = "\x00".join(c["orig"]["text"] for c in cues)
    seen, out = set(), []
    for t in terms or []:
        s, tr = (t.get("src") or "").strip(), (t.get("tr") or "").strip()
        k = ws_norm(s)
        if k and tr and k not in seen and _mentions(text, s):
            seen.add(k)
            out.append(f"{s} → {tr}")
    return out


_LABEL = re.compile(r"^[（(]([^）)\n]{1,12})[）)]")


def restore_labels(cues, terms, tgt_code):
    """原文开头有说话人标签（「（中村）これがね…」），译文却把它丢了的：按术语表的译名补回去（「（中村）这个啊……」）。
    只补术语表里有的名字（「（妻は）」这种不是名字的不补，交给模型）。"""
    names = {}
    for t in terms:
        src, tr = (t.get("src") or "").strip(), re.split(r"[（(]", (t.get("tr") or "").strip())[0].strip()
        if src and tr:
            for cand in (src, re.sub(r"(さん|様|君|ちゃん|くん)$", "", src)):
                ck = ws_norm(cand)
                if ck:
                    names.setdefault(ck, tr)
    n = 0
    for c in cues:
        m = _LABEL.match(c["orig"]["text"])
        tr = c.get("tr", {}).get(tgt_code, {}).get("text", "")
        lk = ws_norm(m.group(1)) if m else ""
        if not m or not tr or _LABEL.match(tr) or not lk or lk not in names:
            continue
        c["tr"][tgt_code] = {**c["tr"][tgt_code], "text": f"（{names[lk]}）{tr}"}
        n += 1
    if n:
        log(f"补回说话人标签：{n} 条译文把原文开头的（说话人）丢了")


def enforce_terms(llm, cues, terms, src, tgt_code, cfg, batch=10, frames=None):
    """术语核对：译文里没用术语表译名的（前面几段还没定下译名时随手音译的、把两个人名弄混的、
    猫的名字一会儿“牛奶”一会儿“咪酱”的、食物换了个叫法的）。代码只负责找；模型带着前后文和画面确认，
    可以拒绝（同形异义、指定译名在这里不通）；改完代码复查（指定译名用上了、没破坏别的术语、分段不变），
    通过才采用。改了的、模型拒绝的、复查没通过的都记进 auto_edits（后两种是建议，标待审校）。"""
    from ..core import segments
    from . import autoedit

    field = f"tr.{tgt_code}"
    todo = [(i, m) for i, m in term_misses(cues, terms, tgt_code) if not autoedit.settled(cues[i], ("terms",))]
    if not todo:
        return
    log(f"术语核对：{len(todo)} 条译文里的名字 / 叫法和术语表不一致，请大模型逐条确认")
    tgt = lang.get(tgt_code)
    system = (f"你是{src.name}→{tgt.name}字幕校对。节目信息：{cfg.project.context or '（未提供）'}\n"
              "下面每条字幕的译文里，有名字 / 叫法没有用术语表的指定译名（这是按字面查出来的，可能误报）。"
              "逐条看原文、前后文和画面判断：\n"
              "- 原文这里确实指术语表里的那个人 / 地方 / 东西：ok 为 true，只把这些名字 / 叫法改成指定译名，语句其他部分尽量不动；\n"
              "- 原文这里指的不是那个东西（同形异义、只是字面碰巧包含），或者指定译名放在这句里明显不通：ok 为 false，不改，用一句话说明理由。\n"
              "拿不准就 ok 为 false。译文里的“｜”分段、“ / ”换行保持原样。\n"
              f"微调语句衔接时须遵守：{tgt.prompt_lexicon_rules()}\n"
              '输出 JSON：{"items": [{"id": "q12", "ok": true, "tr": "改好的译文", "reason": "一句话理由"}]}，每条都要输出。')
    ask = Asker(llm, frames)
    fixed = kept = 0
    for k in range(0, len(todo), batch):
        group = todo[k:k + batch]
        texts = review_text(cues, [i for i, _ in group], tgt_code)
        lines = [texts[i] + "\n　指定译名：" + "、".join(f"{s} → {t}" for s, t in miss) for i, miss in group]
        try:
            res = ask(system, "\n\n".join(lines), [cues[i] for i, _ in group], limit=12)
        except Cancelled:  # 停止按钮：不能当成一次普通失败吞掉
            raise
        except Exception as e:
            log(f"  术语核对失败，保持原样：{e}")
            continue
        got = {str(x.get("id")): x for x in res.get("items", []) or [] if isinstance(x, dict)}
        for i, miss in group:
            c = cues[i]
            x = got.get(c["id"])
            if not x:
                continue
            old = c["tr"][tgt_code]["text"]
            names = "、".join(f"{s} → {t}" for s, t in miss)
            new = tgt.normalize_orthography((x.get("tr") or "").strip().replace(" / ", "\n"))
            if x.get("ok") is False or (x.get("ok") is None and not new):
                autoedit.record(c, "terms", field, old, "", applied=False,
                                reason=f"没按术语表改（{names}）：{x.get('reason') or '模型判断这里不适用'}")
                kept += 1
                continue
            asked = {s for s, _ in miss}
            if not new or new == old:
                problem = "模型没给出改法"
            elif len(segments.pieces(new)) != len(segments.pieces(old)) or new.count("\n") != old.count("\n"):
                problem = "改后分段 / 换行对不上"
            elif _miss_names(c, new, terms, tgt_code) & asked:
                problem = "改后仍没用指定译名"
            else:
                broke = term_breaks(c, old, new, terms, tgt_code)
                problem = f"改后会破坏其他术语（{'、'.join(broke)}）" if broke else ""
            if problem:
                autoedit.record(c, "terms", field, old, new, applied=False, reason=f"{names}：{problem}，没有采用")
                kept += 1
                continue
            c["tr"][tgt_code] = {"text": new}
            autoedit.record(c, "terms", field, old, new, applied=True,
                            reason=f"按术语表改：{names}" + (f"（{x['reason']}）" if x.get("reason") else ""))
            fixed += 1
    log(f"术语核对：改了 {fixed} 条" + (f"；{kept} 条模型判断不适用或改后没通过复查，保持原样（标记待审校）" if kept else ""))


def fix_terms(llm, terms, src, tgt, context):
    """术语表里译法夹着观众看不懂的字的（「ヘビトンボ幼虫（孙太郎）」「ざざ虫（扎扎虫）」「慎也さん」「孙太郎（dobsonfly幼虫）」）：
    “术语核对”还会照着它把这些字搬进译文。请大模型按节目说明重新给这几条的译法，就地改 terms 里的条目。
    改不好的留着，术语核对时不再按它改（term_misses）。"""
    bad = [i for i, t in enumerate(terms) if tgt.leftover(t.get("tr"), t.get("src"))]
    if not bad:
        return
    log(f"术语表：{len(bad)} 条译法里夹着{src.name}假名 / 英文（" + "、".join(terms[i]["tr"] for i in bad[:5])
        + ("……" if len(bad) > 5 else "") + f"），改成{tgt.name}")
    system = (f"你是{src.name}→{tgt.name}影视字幕的术语校对。节目信息：{context or '（未提供）'}\n"
              f"下面这些术语的译法里还留着{src.name}假名、英文单词，或存在一对多待按语境消歧的异体/繁简残字（如「鍾→钟/锺」「鍊→炼/链」「发→發/髮」）。"
              f"请给出只用规范{tgt.name}书写的准确译法：\n"
              f"- 动物、植物、食物、器物用{tgt.name}最常用的叫法，常用名不明确时用学名 / 正式名；"
              f"当地特有的叫法写成“常用名（当地叫法的音译或直译）”；\n"
              f"- 人名、地名、店名、作品名采用官方或权威通行标准译名（无通行译名的规范音译或意译），人名不带敬称（「さん」「ちゃん」去掉），有歧义字时按词义准确消歧；\n"
              "- 要简短，是字幕里直接用的写法。\n"
              f"- {tgt.prompt_lexicon_rules()}\n"
              '输出 JSON：{"terms": [{"id": "t1", "tr": "新的译法"}]}')
    lines = [f"[t{k}] {terms[i]['src']}" + (f"（读音 {terms[i]['reading']}）" if terms[i].get("reading") else "")
             + f"　现在的译法：{terms[i]['tr']}　类型：{terms[i].get('type') or '其他'}"
             + (f"　说明：{terms[i]['note']}" if terms[i].get("note") else "") for k, i in enumerate(bad, 1)]
    try:
        res = llm.chat_json(system, "\n".join(lines))
    except Cancelled:
        raise
    except Exception as e:
        log(f"  术语表没改成，保持原样：{e}")
        return
    got = {str(x.get("id")).strip(): tgt.normalize_orthography((x.get("tr") or "").strip())
           for x in res.get("terms", []) or [] if isinstance(x, dict)}
    for k, i in enumerate(bad, 1):
        new = got.get(f"t{k}")
        if new and not tgt.leftover(new, terms[i]["src"]):
            terms[i] = {**terms[i], "tr": new}
    left = [terms[i]["tr"] for i in bad if tgt.leftover(terms[i]["tr"], terms[i]["src"])]
    if left:
        log(f"  {len(left)} 条没改好（{'、'.join(left[:5])}），术语核对时不按它改")


def fix_leftover(llm, cues, terms, src, tgt, tgt_code, cfg, batch=30):
    """最后检查一遍：译文里还夹着观众看不懂的字的（照抄了没译的名字、歌名、方言词，原文没有的英文单词），
    请大模型只把这些地方译成目标语言。改完复查（不再夹着、分段不变、没破坏术语），采用的记进 auto_edits。"""
    from ..core import segments
    from . import autoedit

    tr_of = lambda c: c.get("tr", {}).get(tgt_code, {}).get("text", "")
    todo = [c for c in cues if tgt.leftover(tr_of(c), c["orig"]["text"])]
    if not todo:
        return
    log(f"译文里还夹着{src.name}假名 / 英文：{len(todo)} 条，改成{tgt.name}")
    system = (f"你是{src.name}→{tgt.name}字幕校对。节目信息：{cfg.project.context or '（未提供）'}\n"
              f"下面每条字幕的译文里还留着{src.name}假名、原文没有的英文单词，或一对多待按语境消歧的异体/繁简残字（如「錢鍾書→钱锺书」与「時鐘→时钟」、「頭髮→头发」与「出發→出发」）。"
              f"请结合上下文只把这些地方改成规范{tgt.name}"
              "（名字采用官方/通行译名或规范音译，歧义字按语境准确选字，事物用常用名，术语表里有的用术语表的译法），语句其他部分尽量不动；"
              f"译文里的“｜”分段、“ / ”换行保持原样。\n{tgt.prompt_lexicon_rules()}\n"
              '输出 JSON：{"items": [{"id": "q12", "tr": "改好的译文"}]}')
    flat = lambda t: t.replace("\n", " / ")
    fixed = 0
    for k in range(0, len(todo), batch):
        group = todo[k:k + batch]
        lines = []
        for c in group:
            names = [f"{t['src']} → {t['tr']}" for t in terms if t.get("src") and t.get("tr")
                     and not tgt.leftover(t["tr"], t["src"]) and _mentions(c["orig"]["text"], t["src"])]
            lines.append(f"[{c['id']}] 原文：{flat(c['orig']['text'])}\n　译文：{flat(tr_of(c))}"
                         + (f"\n　术语表：{'、'.join(names)}" if names else ""))
        try:
            res = llm.chat_json(system, "\n\n".join(lines))
        except Cancelled:
            raise
        except Exception as e:
            log(f"  没改成，保持原样：{e}")
            continue
        got = {str(x.get("id")): tgt.normalize_orthography((x.get("tr") or "").strip().replace(" / ", "\n"))
               for x in res.get("items", []) or [] if isinstance(x, dict)}
        for c in group:
            new, old = got.get(c["id"]), tr_of(c)
            if new and not tgt.leftover(new, c["orig"]["text"]) \
                    and len(segments.pieces(new)) == len(segments.pieces(old)) and new.count("\n") == old.count("\n") \
                    and not term_breaks(c, old, new, terms, tgt_code):  # 不能把术语改坏
                c["tr"][tgt_code] = {**c["tr"][tgt_code], "text": new}
                autoedit.record(c, "leftover", f"tr.{tgt_code}", old, new, applied=True,
                                reason=f"译文里夹着{src.name}假名 / 英文，改成{tgt.name}")
                fixed += 1
    if fixed < len(todo):
        log(f"  {len(todo) - fixed} 条没改好，保持原样")


def resegment(llm, cues, items, src, tgt_code, cfg, batch=15):
    """原文和译文的“｜”分段段数对不上的（几条字幕合成一句时常见），或者“｜”落在一条字幕中间的（大模型把换行当成了分屏，
    译文常跟着错开一段）：请大模型按来源字幕的换屏和停顿重新分段，原文和译文分成同样多段。
    原文只许动“｜”的位置；对不上的保持原样（排版时按译文的分段换屏；落在一条字幕中间的整理时合回去）。"""
    from ..core import segments

    def inside(c, orig=None):
        """“｜”落在同一条字幕 / 画面字中间：大模型把里面的换行当成了分屏（段数对得上也算，译文常错开一段）。"""
        if c.get("type") not in ("dialogue", "monologue", "narration"):
            return False
        return bool(segments.card_bars(c if orig is None else dict(c, orig=dict(c["orig"], text=orig)), items))

    todo, wrong = [], set()
    for i, c in enumerate(cues):
        o, t = c["orig"]["text"], c.get("tr", {}).get(tgt_code, {}).get("text", "")
        if not t or "｜" not in o + t:
            continue
        if inside(c):
            wrong.add(i)
        if i in wrong or (not segments.bars_ok(c) and not segments.reconcile(o, {tgt_code: t})):
            todo.append(i)
    if not todo:
        return
    log(f"重新分段：{len(todo)} 条字幕的原文和译文分段对不上，或者分屏落在一条字幕中间")
    tgt = lang.get(tgt_code)
    system = (f"你是{src.name}→{tgt.name}字幕校对。下面每条字幕由几条原来的字幕合成，要用“｜”分成几屏依次显示，"
              "但原文和译文的分段对不上，或者“｜”放在了一条来源字幕的中间。请重新分段：\n"
              "- 每条来源字幕原来就是一屏：“｜”只放在两条来源的交界处；来源里的“ / ”是同一屏里的换行，不是分屏，那里不能放“｜”；\n"
              "- 分段对应来源里原来的换屏和说话的停顿（看来源的时间），每屏一眼读得完、不超过 2 行，不要断在半句话中间；\n"
              "- 原文和译文分成同样多段，每段的主要信息一一对应；\n"
              f"{prompts.SUBTITLE_FLOW_RULES}\n"
              "- 原文只能调整“｜”的位置，文字一个字都不能改；译文尽量保持原来的措辞。\n"
              '输出 JSON：{"items": [{"id": "q12", "orig": "分好段的原文", "tr": "分好同样多段的译文"}]}')
    for k in range(0, len(todo), batch):
        group = todo[k:k + batch]
        blocks = []
        for i in group:
            c = cues[i]
            srcs = sorted((items[s] for s in c.get("sources", []) if s in items), key=lambda s: s["start"])
            src_lines = "\n".join(f"　[{prompts.SRC_LABEL.get(s['src'], s['src'])} {fmt_time(s['start'])}-{fmt_time(s['end'])}] "
                                  f"{prompts.lines_text(s)}" for s in srcs)
            blocks.append(f"[{c['id']}]\n来源：\n{src_lines}\n原文：{c['orig']['text']}\n译文：{c['tr'][tgt_code]['text']}")
        try:
            res = llm.chat_json(system, "\n\n".join(blocks))
        except Cancelled:  # 停止按钮：不能当成一次普通失败吞掉
            raise
        except Exception as e:
            log(f"  重新分段失败，保持原样：{e}")
            continue
        got = {str(x.get("id")): x for x in res.get("items", []) or [] if isinstance(x, dict)}
        for i in group:
            c, g = cues[i], got.get(cues[i]["id"]) or {}
            o, t = (g.get("orig") or "").strip(), tgt.normalize_orthography((g.get("tr") or "").strip())
            same_text = norm(o.replace("｜", "")) == norm(c["orig"]["text"].replace("｜", ""))
            n = len(segments.pieces(o))
            # 只有一条来源的，合成一屏（不分段）也对；分屏还落在一条字幕中间的不要
            if (o and t and same_text and n == len(segments.pieces(t)) and (n >= 2 or i in wrong)
                    and not inside(c, o)):
                c["orig"]["text"], c["tr"][tgt_code] = o, {"text": t}


def split_long(llm, cues, items, src, tgt_code, cfg, batch=15):
    """一屏（两行）放不下的长句：请大模型在意群边界把原文和译文一起分成几段，每段单独一屏、各有时间（编辑器里能看到、能调）。
    不在排版时按字数硬切，免得一个词被拆开、原文和译文对不上。原文的字不能动，只加“｜”；分不好的保持原样。"""
    from ..core import segments

    cap = 2 * segments.line_chars(tgt_code, cfg)  # 一屏两行能放几个字

    def too_long(c):
        t = c.get("tr", {}).get(tgt_code, {}).get("text", "")
        ps = segments.pieces(t) if segments.bars_ok(c) else [segments.unbar(t, tgt_code)]
        return any(segments.screen_lines(p, tgt_code, cfg) > 2 for p in ps)

    todo = [i for i, c in enumerate(cues) if c.get("type") in ("dialogue", "monologue", "narration") and too_long(c)]
    if not todo:
        return
    log(f"长句分段：{len(todo)} 条字幕一屏放不下，请大模型按意思分段")
    tgt = lang.get(tgt_code)
    system = (f"你是{src.name}→{tgt.name}字幕校对。下面每条字幕太长，一屏（两行）放不下，要用“｜”分成几段依次显示：\n"
              f"- 每段译文不超过 {cap} 个字，一眼读得完；段数尽量少；\n"
              "- 只在意群 / 句子的边界分开，不要把一个词、一个短语拆开；分段尽量对应说话的停顿（看来源的时间）；\n"
              "- 原文和译文分成同样多段，每段的主要信息一一对应；\n"
              f"{prompts.SUBTITLE_FLOW_RULES}\n"
              "- 原文只能加“｜”，文字一个字都不能改；已有的“｜”可以保留或移动；译文尽量保持原来的措辞。\n"
              '输出 JSON：{"items": [{"id": "q12", "orig": "分好段的原文", "tr": "分好同样多段的译文"}]}')
    done = 0
    for k in range(0, len(todo), batch):
        group = todo[k:k + batch]
        blocks = []
        for i in group:
            c = cues[i]
            srcs = sorted((items[s] for s in c.get("sources", []) if s in items), key=lambda s: s["start"])
            src_lines = "\n".join(f"　[{prompts.SRC_LABEL.get(s['src'], s['src'])} {fmt_time(s['start'])}-{fmt_time(s['end'])}] "
                                  f"{prompts.lines_text(s)}" for s in srcs)
            blocks.append(f"[{c['id']}] {fmt_time(c['start'])}-{fmt_time(c['end'])}\n来源：\n{src_lines}\n"
                          f"原文：{c['orig']['text']}\n译文：{c['tr'][tgt_code]['text']}")
        try:
            res = llm.chat_json(system, "\n\n".join(blocks))
        except Cancelled:
            raise
        except Exception as e:
            log(f"  长句分段失败，保持原样（输出时按字数分屏）：{e}")
            continue
        got = {str(x.get("id")): x for x in res.get("items", []) or [] if isinstance(x, dict)}
        for i in group:
            c, g = cues[i], got.get(cues[i]["id"]) or {}
            o, t = (g.get("orig") or "").strip(), tgt.normalize_orthography((g.get("tr") or "").strip())
            same_text = norm(o.replace("｜", "")) == norm(c["orig"]["text"].replace("｜", ""))
            if o and t and same_text and len(segments.pieces(o)) == len(segments.pieces(t)) >= 2:
                c["orig"]["text"], c["tr"][tgt_code] = o, {"text": t}
                done += 1
    log(f"长句分段：{done} 条分好了段")


def translate_missing(llm, cues, src, tgt_code, gl_text, cfg, batch=30):
    """还没有译文的条目（拆出来的画面字、模型漏掉的台词）补翻一次，带前后文。"""
    tgt = lang.get(tgt_code)
    todo = [i for i, c in enumerate(cues) if c["orig"]["text"].strip() and not c.get("tr", {}).get(tgt_code, {}).get("text")]
    if not todo:
        return
    log(f"补翻 {len(todo)} 条没有译文的字幕 / 画面字")
    system = prompts.missing_system(src, tgt, cfg.project.context, cfg.render.lang_options.get(tgt_code, {}))
    for k in range(0, len(todo), batch):
        group = todo[k:k + batch]
        try:
            res = llm.chat_json(system, prompts.missing_prompt(cues, group, gl_text, tgt_code))
        except Cancelled:  # 停止按钮：不能当成一次普通失败吞掉
            raise
        except Exception as e:
            log(f"  补翻失败，保留原文：{e}")
            continue
        got = {str(x.get("id")): tgt.normalize_orthography((x.get("tr") or "").strip()) for x in res.get("items", []) or []}
        for i in group:
            c = cues[i]
            if got.get(c["id"]):
                c.setdefault("tr", {})[tgt_code] = {"text": got[c["id"]]}
                if "llm_fallback" in c["flags"]:
                    c["flags"].remove("llm_fallback")
            elif "llm_fallback" not in c["flags"]:
                c["flags"].append("llm_fallback")


def translate_extra(llm, cues, src, tgt_code, ref_code, gl_text, cfg, batch=40):
    """在第一个目标语言的基础上，把整理好的原文再翻成另一种语言。"""
    tgt = lang.get(tgt_code)
    system = prompts.extra_target_system(src, tgt, lang.get(ref_code), cfg.project.context,
                                         cfg.render.lang_options.get(tgt_code, {}))
    todo = [c for c in cues if c["orig"]["text"]]
    for i in range(0, len(todo), batch):
        group = todo[i:i + batch]
        progress(i, len(todo), f"翻译成{tgt.name}", every=0)
        log(f"翻译成{tgt.name}：{i + 1}~{i + len(group)} / {len(todo)}")
        res = llm.chat_json(system, prompts.extra_target_prompt(group, gl_text, src.code, ref_code))
        got = {str(x.get("id")): tgt.normalize_orthography((x.get("tr") or "").strip()) for x in res.get("items", []) or []}
        for c in group:
            if got.get(c["id"]):
                c["tr"][tgt_code] = {"text": got[c["id"]]}
            elif "llm_fallback" not in c["flags"]:
                c["flags"].append("llm_fallback")


def add_quality_flags(cues):
    """语速检查：译文每秒字数超过语言包上限。"""
    for c in cues:
        dur = max(0.1, c["end"] - c["start"])
        for code, t in c.get("tr", {}).items():
            pack = lang.get(code)
            if pack.length(t["text"].replace("｜", "")) / dur > pack.cps and "cps_high" not in c["flags"]:
                c["flags"].append("cps_high")
        c["review"] = "todo" if c["flags"] else "ok"
    return cues


def _format_context_cue_line(c: dict, target_id: str, tgt_code: str) -> str:
    """格式化单条前后文字幕，附带精确时间窗、字幕类型、说话人与听音语气，便于模型识别紧邻接话/同词附和与场景语境。"""
    is_me = c.get("id") == target_id
    mark = "→ 【本条】" if is_me else "　 "
    span = f"{fmt_time(c.get('start', 0.0))}-{fmt_time(c.get('end', 0.0))}"
    typ_lbl = prompts.KIND.get(c.get("type", ""), c.get("type") or "对话")
    meta = [span, typ_lbl]
    if c.get("speaker"):
        meta.append(f"说话人:{c['speaker']}")
    lsn = c.get("listen") if isinstance(c.get("listen"), dict) else None
    if lsn:
        lt = "·".join(x for x in (lsn.get("kind"), lsn.get("tone")) if x)
        if lt:
            meta.append(f"语气:{lt}")
    orig_flat = (c.get("orig", {}).get("text") or "").replace("\n", " / ")
    tr_txt = (c.get("tr", {}).get(tgt_code, {}).get("text") or "").replace("\n", " / ")
    tr_part = f"　〔当前译文：{tr_txt}〕" if (tr_txt or is_me) else "　〔未译〕"
    return f"{mark} [{ ' | '.join(meta) }] {orig_flat}{tr_part}"


def _chat_json_optional_image(llm, system: str, user: str, image_path=None, image_label: str = "本条时刻画面"):
    """单条翻译/重译可选附带当前时刻画面截图；若用户配的是不支持看图的纯文本翻译模型，自动降级纯文本完成请求。"""
    from pathlib import Path

    from .client import FatalLLMError, is_vision_unsupported_error

    if image_path and Path(image_path).is_file():
        try:
            return llm.chat_json(
                system,
                user + "\n\n（附图为本条字幕对应时刻的画面，供判断说话场景、人物神态或画面说明文字所指对象，不要把画面里无关的字译进本条。）",
                images=[{"path": str(image_path), "label": image_label, "detail": "low"}],
            )
        except FatalLLMError as e:
            if not is_vision_unsupported_error(e):
                raise
            log(f"  单条翻译接口不接受图片（{str(e)[:120]}），改为纯文本完成")
    return llm.chat_json(system, user)


def _normalize_single_cue_alt(item, cur_orig: str, src_code: str, tgt):
    from ..core import segments

    if isinstance(item, str):
        item = {"tr": item}
    if not isinstance(item, dict) or not (item.get("tr") or "").strip():
        return None
    o = (item.get("orig") or cur_orig).strip()
    t = tgt.normalize_orthography(item["tr"].strip())
    if norm(o.replace("｜", "")) != norm(cur_orig.replace("｜", "")):
        o = cur_orig
    if len(segments.pieces(o)) != len(segments.pieces(t)):
        if len(segments.pieces(t)) == len(segments.pieces(cur_orig)):
            o = cur_orig
        else:
            o, t = segments.unbar(o, src_code), segments.unbar(t, tgt.code)
    return {"orig": o, "tr": t}


def translate_one_cue(cfg, cache_dir, cue, context, src_code, tgt_code, terms,
                      instruction="", sources=(), orig_edited=False,
                      summary="", style_profile="", all_cues=(), image_path=None):
    """新建 / 恢复来源 / 补关联改原文时的单条连贯翻译（对齐整集流水线上下文规格）：
    携带节目宏观信息（本集概要与体裁语体）、术语表、全集译文记忆、带时间戳/类型/说话人的前后已译字幕及当处画面截图，
    直接产出与前后紧邻对话（含同词复述/附和/问答呼应）完全衔接统一的 1 条最佳译文 {"orig", "tr"}。"""
    from ..core import segments
    from ..env import op_stage
    from .client import LLM

    llm = LLM(cfg, cache_dir=cache_dir)
    op_stage(f"请 {getattr(llm, 'model', '大模型')} 结合上下文翻译…")
    src, tgt = lang.get(src_code), lang.get(tgt_code)
    cur_orig = cue["orig"]["text"]
    macro_ctx = _translation_context(cfg.project.context, summary, style_profile, cfg.project.content_kind)
    bg = prompts._background(macro_ctx, cfg.project.synopsis)
    is_info = cue.get("type") in ("info", "name", "title")
    system = (
        f"你是资深{src.name}→{tgt.name}影视字幕译者。{bg}\n"
        f"给你一条待翻译的字幕（类型：{prompts.KIND.get(cue.get('type', ''), '对话')}）、它的来源条目（带精确时间）以及前后已翻译好的相邻字幕，"
        f"请像整集连贯翻译一样，给出最准确、最贴合当前场景的 1 条{tgt.name}译文（不是换花样改写）。\n"
        "- 前后文连贯与呼应统一（核心要求）：\n"
        "  仔细对照前后紧邻字幕的时间间隔、说话人、类型与已定译文；\n"
        "  - 若本条是说话内容（对话/独白/旁白），且紧邻前后句存在同词附和、复述、一唱一和或问答呼应"
        "（例如前一人感叹某词，零点几秒后另一人或采访者紧接着复述/附和同一词），本条必须采用与紧邻呼应句一致的译法、句式与情感语气，"
        "严禁前句译成孤立生硬的名词词牌、后句却是口语感叹导致前后割裂；\n"
        + ("  - 本条类型为画面说明/标题（info）：结合画面与上下文译为简洁自然的说明字幕，不要添加原文没有的信息。\n" if is_info else "")
        + f"{prompts.scene_term_rules(src, tgt)}\n"
        "分段：一条字幕可以用“｜”分成几屏依次显示。一屏放得下（不超过 2 行）又没有明显换屏停顿的保持单屏不要分；"
        "确需分屏时原文和译文必须分成同样多段、一一对应，原文只能调整“｜”的位置，文字一个字都不能改。\n"
        f"{prompts.SUBTITLE_FLOW_RULES}\n"
        + ("这条字幕的原文是用户手动改过的：严格按“本条待译原文”翻译；来源仅作时间和语境参考，原文里删掉的内容不要从来源里加回来。\n"
           if orig_edited else "")
        + f"{tgt.prompt_target_rules(cfg.render.lang_options.get(tgt_code, {}))}\n"
        '只输出 JSON：{"orig": "原文（必要时含｜分段）", "tr": "译文（与原文同样多段）"}'
    )
    parts = cue.get("parts") or [[cue["start"], cue["end"]]]
    o_ps = segments.pieces(cur_orig) if len(parts) > 1 else [cur_orig]
    seg_lines = [
        f"第{i + 1}段 {fmt_time(a)}-{fmt_time(b)}（{prompts.KIND.get(cue.get('type', ''), '对话')}"
        + (f"，说话人:{cue['speaker']}" if cue.get("speaker") else "")
        + f"）：{o_ps[i] if i < len(o_ps) else ''}"
        for i, (a, b) in enumerate(parts)
    ]
    src_lines = [
        f"[{prompts.SRC_LABEL.get(s['src'], s['src'])} {fmt_time(s['start'])}-{fmt_time(s['end'])}"
        + (f" 说话人:{s['speaker']}" if s.get("speaker") else "")
        + f"] {prompts.lines_text(s)}"
        for s in sorted(sources, key=lambda s: s["start"])
    ]
    ctx_ids = {c.get("id") for c in context}
    far_done = [
        c for c in (all_cues or ())
        if c.get("id") not in ctx_ids and (c.get("tr", {}).get(tgt_code, {}).get("text") or "").strip()
    ]
    mem = recall([{"id": cue["id"], "text": cur_orig}], far_done, tgt_code) if far_done else []
    mem_block = ""
    if mem:
        flat = lambda t: (t or "").replace("\n", " / ")
        mem_block = (
            "\n\n## 本集其他位置出现过的相同 / 相近原文（译文记忆，供统一参考）\n"
            + "\n".join(
                f"位置 {fmt_time(t)}：{flat(o)} → {tr}　〔前一句：{flat(p) or '（无）'}　后一句：{flat(n) or '（无）'}〕"
                for _, t, o, tr, p, n in mem
            )
        )
    ctx_lines = [_format_context_cue_line(c, cue["id"], tgt_code) for c in context]
    user = (
        f"## 术语表\n{prompts.glossary_text(terms)}"
        + "\n\n## 本条待译原文\n" + "\n".join(seg_lines)
        + ((("\n\n## 本条改之前的来源（只看时间和语境，内容以原文为准）\n" if orig_edited else "\n\n## 本条的来源\n")
            + "\n".join(src_lines)) if src_lines else "")
        + mem_block
        + "\n\n## 前后文（按时间顺序排列，含时间、类型、说话人与已定译文）\n" + "\n".join(ctx_lines)
    )
    if instruction:
        user += f"\n\n## 补充说明\n{instruction}"
    use_img = image_path if cfg.llm.frames else None
    res = _chat_json_optional_image(llm, system, user, image_path=use_img)
    if isinstance(res, dict) and (res.get("tr") or "").strip():
        got = _normalize_single_cue_alt(res, cur_orig, src_code, tgt)
        if got:
            return got
    for a in (res.get("alts") or []) if isinstance(res, dict) else []:
        got = _normalize_single_cue_alt(a, cur_orig, src_code, tgt)
        if got:
            return got
    return None


def retranslate(cfg, cache_dir, cue, context, src_code, tgt_code, terms, instruction="", sources=(), orig_edited=False,
                summary="", style_profile="", image_path=None):
    """整句重译：给出 3 个候选 [{"orig": 分好段的原文, "tr": 分好段的译文}]。
    分段可以保持，也可以按来源字幕的时间、停顿和每屏长度重新分（原文文字不变，只动“｜”的位置）。
    context 是前后几条字幕（含当前条）；sources 是这条字幕的来源条目（带时间）。
    orig_edited：用户手动改过原文——按改后的原文翻译，来源只用来看时间和语境，原文里删掉的不能从来源里加回来。"""
    from ..core import segments
    from ..env import op_stage
    from .client import LLM

    llm = LLM(cfg, cache_dir=cache_dir)
    op_stage(f"请 {getattr(llm, 'model', '大模型')} 翻译候选…")
    src, tgt = lang.get(src_code), lang.get(tgt_code)
    cur_orig = cue["orig"]["text"]
    cur_tr = cue.get("tr", {}).get(tgt_code, {}).get("text", "")
    macro_ctx = _translation_context(cfg.project.context, summary, style_profile, cfg.project.content_kind)
    bg = prompts._background(macro_ctx, cfg.project.synopsis)
    first_time_note = (
        "当前这条字幕尚未有译文（新建或补漏条目）：第 1 个推荐候选必须优先保证与前后紧邻已译字幕的语境、语气和呼应关系一致"
        "（若紧邻句存在同词附和、复述或问答呼应，第 1 候选须沿用一致译法），第 2、3 候选再提供自然的替代表达。\n"
        if not cur_tr.strip() else ""
    )
    system = (f"你是资深{src.name}→{tgt.name}影视字幕译者兼校对。{bg}\n"
              f"给你一条字幕的原文、当前分段和译文、它的来源（原来的字幕 / 画面字 / 语音，带时间）和前后文，"
              f"请给出 3 个不同的{tgt.name}译文候选，按推荐程度排序。\n"
              + first_time_note
              + "分段：一条字幕可以用“｜”分成几屏依次显示。当前分段合理就保持；不合理就重新分。"
              "分段要对应来源里原来的换屏和说话的停顿（看来源的时间），每屏一眼读得完、不超过 2 行；"
              "一屏放得下又没有明显停顿的不要分。原文和译文必须分成同样多段、一一对应，"
              "原文只能调整“｜”的位置，文字一个字都不能改。不同候选的分段可以不同。\n"
              f"{prompts.SUBTITLE_FLOW_RULES}\n"
              + ("这条字幕的原文是用户手动改过的：严格按“本条当前分段”里的原文翻译。来源是改之前识别到的内容，"
                 "只用来参考时间、停顿和语境；原文里没有的内容（被删掉的说话人标注、语气词、半句话等）不要从来源里加回来。\n"
                 if orig_edited else "")
              + f"{tgt.prompt_target_rules(cfg.render.lang_options.get(tgt_code, {}))}\n"
              '输出 JSON：{"alts": [{"orig": "用｜分好段的原文", "tr": "用｜分好同样多段的译文"}, ...]}')
    parts = cue.get("parts") or [[cue["start"], cue["end"]]]
    o_ps = segments.pieces(cur_orig) if len(parts) > 1 else [cur_orig]
    t_ps = segments.pieces(cur_tr) if len(parts) > 1 else [cur_tr]
    seg_lines = [f"第{i + 1}段 {fmt_time(a)}-{fmt_time(b)}：{o_ps[i] if i < len(o_ps) else ''}　〔{t_ps[i] if i < len(t_ps) else ''}〕"
                 for i, (a, b) in enumerate(parts)]
    src_lines = [f"[{prompts.SRC_LABEL.get(s['src'], s['src'])} {fmt_time(s['start'])}-{fmt_time(s['end'])}] "
                 f"{prompts.lines_text(s)}" for s in sorted(sources, key=lambda s: s["start"])]
    ctx = [_format_context_cue_line(c, cue["id"], tgt_code) for c in context]
    user = (f"## 术语表\n{prompts.glossary_text(terms)}\n\n## 本条当前分段\n" + "\n".join(seg_lines)
            + ((("\n\n## 本条改之前的来源（只看时间和语境，内容以原文为准）\n" if orig_edited else "\n\n## 本条的来源\n")
                + "\n".join(src_lines)) if src_lines else "")
            + "\n\n## 前后文\n" + "\n".join(ctx))
    if instruction:
        user += f"\n\n## 额外要求\n{instruction}"
    use_img = image_path if cfg.llm.frames else None
    res = _chat_json_optional_image(llm, system, user, image_path=use_img)
    out = []
    for a in res.get("alts", []) or []:
        got = _normalize_single_cue_alt(a, cur_orig, src_code, tgt)
        if got:
            out.append(got)
    return out[:3]


def retranslate_batch(cfg, cache_dir, all_cues, target_ids, src_code, tgt_code, terms,
                      summary="", instruction="", batch_size=40):
    """整批重译选中的多条字幕（台词、旁白、插曲歌词均适用）：
    复用整部翻译的完整上下文（节目信息、剧情概要、术语表、目标语言排版规范、前后文已翻字幕），
    把选中的所有条目作为一个连贯整体发给大模型统一翻译，按原 id 逐条返回 {cid: tr}。"""
    from ..core import segments
    from ..env import op_stage
    from .client import LLM

    want = set(target_ids)
    ordered = sorted(all_cues, key=lambda c: (c["start"], c["end"]))
    idxs = [i for i, c in enumerate(ordered) if c["id"] in want and (c.get("orig") or {}).get("text", "").strip()]
    if not idxs:
        return {}
    llm = LLM(cfg, cache_dir=cache_dir, no_cache=True)
    src, tgt = lang.get(src_code), lang.get(tgt_code)
    tgt_opts = cfg.render.lang_options.get(tgt_code, {})
    bg = prompts._background(cfg.project.context, cfg.project.synopsis)
    has_song = any(ordered[i].get("type") == "song" for i in idxs)
    song_note = (
        "- 选中内容包含歌曲/插曲歌词：请先通读整段歌词再翻译，理清跨行的修饰关系和完整句意，"
        "译文保留抒情节奏与上下连贯，不要逐句孤立直译；每条仍与对应原文行对齐。\n"
        if has_song else ""
    )
    system = (
        f"你是资深{src.name}→{tgt.name}影视字幕译者。{bg}\n"
        f"你会收到一段按时间顺序排列的{src.name}字幕（带类型），以及前后的已翻字幕作衔接参考。"
        f"请将「待重译字幕」作为一个整体通读理解后，逐条输出流畅、连贯的{tgt.name}译文。\n"
        '输出 JSON：{"items": [{"id": "q12", "tr": "译文"}]}，待重译的每个 id 都必须出现且只出现一次，不能合并或漏掉。\n'
        "- 跨行句意：如果一句话或一段歌词横跨相邻几条字幕，先理解整句意思再拆分到各条，"
        "确保前后衔接自然、上下通顺，不要每条各自孤立直译。\n"
        f"{song_note}"
        "- 原文里的“｜”是分屏标记：译文必须用“｜”分成同样多段，每段主要信息一一对应；原文没有“｜”的译文也不要加“｜”。\n"
        "- 原文里的“ / ”是换行：译文只在这些地方或一行放不下时才换行（JSON 里写作 \\n），不要写“ / ”。\n"
        "- 人名、地名、专有名词、动植物和食物名称严格按术语表统一。\n"
        f"{prompts.SUBTITLE_FLOW_RULES}\n"
        f"- {tgt.prompt_target_rules(tgt_opts)}"
    )
    gl_text = prompts.glossary_text(terms)
    flat = lambda t: (t or "").replace("\n", " / ")
    out = {}
    total_batches = (len(idxs) + batch_size - 1) // batch_size
    for bi, k in enumerate(range(0, len(idxs), batch_size)):
        group_idx = idxs[k:k + batch_size]
        op_stage(f"正在整批重译（第 {bi + 1}/{total_batches} 批，共 {len(idxs)} 条）…", done=bi, total=total_batches)
        lo, hi = group_idx[0], group_idx[-1]
        before = [ordered[j] for j in range(max(0, lo - 6), lo)]
        after = [ordered[j] for j in range(hi + 1, min(len(ordered), hi + 5))]
        parts = []
        if summary:
            parts.append(f"## 本集概要\n{summary}")
        parts.append(f"## 术语表\n{gl_text}")
        if before:
            parts.append("## 前文（已翻译，仅供衔接参考，不要输出）\n" + "\n".join(
                f"{flat(c['orig']['text'])} → {flat(out.get(c['id']) or c.get('tr', {}).get(tgt_code, {}).get('text', ''))}"
                for c in before))
        parts.append("## 待重译字幕（请整体理解后逐条输出）\n" + "\n".join(prompts.cue_line(ordered[j], tgt_code) for j in group_idx))
        if after:
            parts.append("## 后文（已翻译，仅供衔接参考，不要输出）\n" + "\n".join(
                f"{flat(c['orig']['text'])} → {flat(c.get('tr', {}).get(tgt_code, {}).get('text', ''))}"
                for c in after))
        if instruction and instruction.strip():
            parts.append(f"## 额外要求 / 参考资料\n{instruction.strip()}")
        parts.append("请按要求输出 JSON。")
        res = llm.chat_json(system, "\n\n".join(parts))
        got = {str(x.get("id")): tgt.normalize_orthography((x.get("tr") or "").strip().replace(" / ", "\n"))
               for x in (res.get("items") or []) if isinstance(x, dict)}
        for j in group_idx:
            c = ordered[j]
            tr = got.get(c["id"])
            if not tr:
                continue
            orig_n = len(segments.pieces(c["orig"]["text"]))
            if orig_n <= 1:
                tr = segments.unbar(tr, tgt_code)
            elif len(segments.pieces(tr)) != orig_n:
                reconciled = segments.reconcile(c["orig"]["text"], {tgt_code: tr})
                tr = reconciled[tgt_code] if reconciled else segments.unbar(tr, tgt_code)
            out[c["id"]] = tr
    return out
