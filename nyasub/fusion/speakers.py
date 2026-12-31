"""一条字幕里明确是两个人说的话（字幕的颜色 / 位置 / 说话人标记看得出来，或者大模型判断出来的）：
拆成各自独立的字幕。优先用语音识别的逐词/逐段真实起止时间定位各句（允许真实同时/抢话重叠），
对不上语音的分句放入剩余未占用窗口或保留原广播字幕的并发时间段，不按字数盲切到错误时间。"""
from difflib import SequenceMatcher

from ..textutil import covered, norm
from .fuse import spoken

MIN_PART = 0.5  # 拆出来的每条至少显示这么久
LEAD_IN = 0.08
LEAD_OUT = 0.35
_CLAUSE_PUNCT = set("。．.！？!?、，,；;：:…‥「」『』（）()—\n")
_CONT_TAIL = ("➡", "…", "‥", "...", "→")


def _heard(segs, t0, t1):
    """这段时间里语音识别听到的字：[(规范化后的字, 开始时间)]。
    有逐词时间戳（本机 Whisper）就用词时间；只有段级时间戳（云端 ASR / 强制对齐）时把整段字均匀摊在段内。"""
    out = []
    for s in segs:
        if s["end"] < t0 or s["start"] > t1:
            continue
        words = s.get("words") or []
        if words:
            for w in words:
                if t0 <= w["s"] <= t1:
                    out += [(ch, w["s"]) for ch in norm(w["w"])]
        elif (n := norm(s.get("text", ""))) and s["end"] > s["start"]:
            dur = s["end"] - s["start"]
            for k, ch in enumerate(n):
                t = round(s["start"] + dur * k / len(n), 3)
                if t0 <= t <= t1:
                    out.append((ch, t))
    return out


def speech_starts(parts, start, end, segs):
    """每一部分从什么时候开始（第一部分就是整条的开始）：[开始时间...]、有几个分界对上了语音。
    供单说话人长句按“｜”顺序分屏（core/segments.py）使用。"""
    heard = _heard(segs, start - 1.0, end + 1.0)
    text = "".join(ch for ch, _ in heard)
    total = sum(len(norm(p)) for p in parts) or 1
    n_parts = len(parts)
    can_fit = (end - start) >= n_parts * MIN_PART

    def find(n, pos):
        if not text or not n or pos >= len(text):
            return None
        sm = SequenceMatcher(None, text[pos:], n, autojunk=False)
        b = next((b for b in sm.get_matching_blocks() if b.size >= min(2, len(n))), None)
        return (pos + b.a, b.size) if b else None

    first = find(norm(parts[0]), 0)
    out, done, pos, matched = [start], len(norm(parts[0])), (first[0] + first[1]) if first else 0, 0
    for idx, p in enumerate(parts[1:], start=1):
        t, n = None, norm(p)
        hit = find(n, pos)
        if hit:
            t, pos = heard[hit[0]][1], hit[0] + hit[1]
        lo = out[-1] + MIN_PART
        hi = end - (n_parts - idx) * MIN_PART
        if t is not None and lo <= t <= hi:
            matched += 1
        else:
            t = start + (end - start) * done / total
            if can_fit:
                t = min(max(t, lo), hi)
        out.append(round(t, 3))
        done += len(n)
    return out, matched


def _rich_heard_spans(segs, t0, t1):
    """这段时间里语音识别听到的字及上下文结构元数据：
    返回列表，每项为 dict:
      ch: 规范化单字, s: 开始秒, e: 结束秒, seg: 段序号, spk: 说话人,
      lb: 左子句/停顿边界强度(0~1), rb: 右子句/停顿边界强度(0~1), seg_len: 所属段总字数
    同时兼容无逐词时间戳的段级 ASR（按字均分时间并保留段内标点子句边界）。"""
    out = []
    for seg_idx, s in enumerate(segs):
        if s["end"] < t0 or s["start"] > t1:
            continue
        spk = (s.get("speaker") or "").strip()
        words = s.get("words") or []
        seg_items = []
        if words:
            nw = len(words)
            prev_we = None
            pending_punct = True  # 段首天然是句界
            for idx, w in enumerate(words):
                raw_w = str(w.get("w") or "")
                ws = float(w["s"])
                if "e" in w and w["e"] is not None:
                    we = max(ws + 0.04, float(w["e"]))
                elif idx + 1 < nw and float(words[idx + 1]["s"]) > ws:
                    we = min(float(words[idx + 1]["s"]), ws + 0.35)
                elif float(s.get("end") or 0) > ws:
                    we = min(float(s["end"]), ws + 0.4)
                else:
                    we = ws + 0.15
                wn = norm(raw_w)
                lead_punct = any(c in _CLAUSE_PUNCT for c in raw_w[:1])
                trail_punct = any(c in _CLAUSE_PUNCT for c in raw_w[-2:]) if raw_w else False
                gap_brk = 0.0
                if prev_we is not None and ws - prev_we >= 0.22:
                    gap_brk = min(1.0, (ws - prev_we) / 0.45)
                    if seg_items:
                        seg_items[-1]["rb"] = max(seg_items[-1]["rb"], gap_brk)
                if not wn:
                    if any(c in _CLAUSE_PUNCT for c in raw_w):
                        pending_punct = True
                        if seg_items:
                            seg_items[-1]["rb"] = max(seg_items[-1]["rb"], 0.85)
                    prev_we = we
                    continue
                if lead_punct and seg_items:
                    seg_items[-1]["rb"] = max(seg_items[-1]["rb"], 0.85)
                dur = max(0.02, we - ws)
                for k, ch in enumerate(wn):
                    cs = round(ws + dur * k / len(wn), 3)
                    ce = round(ws + dur * (k + 1) / len(wn), 3)
                    lb = 0.0
                    if k == 0:
                        lb = max(1.0 if not seg_items else 0.0, 0.85 if (pending_punct or lead_punct) else 0.0, gap_brk)
                    rb = 0.85 if (k == len(wn) - 1 and trail_punct) else 0.0
                    seg_items.append({"ch": ch, "s": cs, "e": ce, "seg": seg_idx, "spk": spk, "lb": lb, "rb": rb})
                pending_punct = trail_punct
                prev_we = we
        else:
            raw_txt = s.get("text", "") or ""
            # 逐字符扫描原文本，保留标点在规范化字符间的子句边界
            norm_chars = []
            pending_brk = 1.0
            for raw_ch in raw_txt:
                if raw_ch in _CLAUSE_PUNCT:
                    pending_brk = max(pending_brk, 0.85)
                    if norm_chars:
                        norm_chars[-1][2] = max(norm_chars[-1][2], 0.85)
                    continue
                cn = norm(raw_ch)
                if not cn:
                    continue
                for k, c1 in enumerate(cn):
                    norm_chars.append([c1, pending_brk if k == 0 else 0.0, 0.0])
                pending_brk = 0.0
            if norm_chars and s["end"] > s["start"]:
                norm_chars[-1][2] = 1.0
                n_len = len(norm_chars)
                dur = s["end"] - s["start"]
                for k, (ch, lb, rb) in enumerate(norm_chars):
                    cs = round(s["start"] + dur * k / n_len, 3)
                    ce = round(s["start"] + dur * (k + 1) / n_len, 3)
                    seg_items.append({"ch": ch, "s": cs, "e": ce, "seg": seg_idx, "spk": spk, "lb": lb, "rb": rb})
        if seg_items:
            seg_items[0]["lb"] = 1.0
            seg_items[-1]["rb"] = 1.0
            slen = len(seg_items)
            for it in seg_items:
                it["seg_len"] = slen
                if it["e"] >= t0 and it["s"] <= t1:
                    out.append(it)
    return out


def _enum_utterance_candidates(heard, text, sp):
    """在局部窗口内枚举 sp 的全部候选出现位置（解决单次 SequenceMatcher 只返回首处匹配、漏掉后文独立成句同词的问题）。
    返回 [(i0, i1, got), ...]。"""
    n_text, n_sp = len(text), len(sp)
    if not n_text or not n_sp:
        return []
    min_sz = min(2, n_sp)
    anchors = {0}
    for i, h in enumerate(heard):
        if h["lb"] >= 0.5:
            anchors.add(i)
    step_gram = 1 if n_sp <= 4 else 2
    for g in range(0, max(1, n_sp - min_sz + 1), step_gram):
        sub = sp[g:g + min_sz]
        idx = text.find(sub)
        while idx != -1:
            anchors.add(max(0, idx - g - 2))
            idx = text.find(sub, idx + 1)

    max_span = max(3.0, n_sp * 0.35 + 1.0)
    win_len = max(n_sp * 2 + 6, 10)
    best_by_span = {}
    for w0 in sorted(anchors):
        if w0 >= n_text:
            continue
        w1 = min(n_text, w0 + win_len)
        sm = SequenceMatcher(None, text[w0:w1], sp, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size >= min_sz]
        if not blocks:
            continue
        for bi in range(len(blocks)):
            b0 = blocks[bi]
            i0 = w0 + b0.a
            valid = [b0]
            for b in blocks[bi + 1:]:
                ie = w0 + b.a + b.size - 1
                if heard[ie]["e"] - heard[i0]["s"] <= max_span:
                    valid.append(b)
            got = sum(b.size for b in valid)
            if n_sp >= 6 and got < 0.35 * n_sp:
                continue
            i1 = w0 + valid[-1].a + valid[-1].size - 1
            rs, re_t = heard[i0]["s"], max(heard[i0]["s"] + 0.05, heard[i1]["e"])
            if re_t - rs > max_span + 0.5:
                continue
            key = (i0, i1)
            if got > best_by_span.get(key, 0):
                best_by_span[key] = got
    return [(i0, i1, got) for (i0, i1), got in sorted(best_by_span.items())]


def _score_candidate(heard, i0, i1, got, sp, start, end, *, continues=False, claimed_segs=()):
    """多信号综合置信度打分（看词匹配度 + 看前后停顿/标点子句边界 + 相邻字幕归属 + 原字幕时间窗软参考）：
    不满足最低可信结构（如嵌在他人完整词组中间、左右均无子句边界的短词）时返回 None，杜绝乱对。"""
    n_sp = len(sp)
    cov = got / max(1, n_sp)
    span_chars = max(1, i1 - i0 + 1)
    density = got / span_chars
    if n_sp <= 3 and (cov < 0.66 or density < 0.6):
        return None

    rs, re_t = heard[i0]["s"], max(heard[i0]["s"] + 0.05, heard[i1]["e"])
    # 放宽软搜索外边界（容忍原广播字幕偏早或偏晚 1s+），不做 -0.35s 硬截断
    if re_t < start - 1.2 or rs > end + 1.2:
        return None

    lb = heard[i0]["lb"]
    rb = 1.0 if continues else heard[i1]["rb"]
    same_seg = heard[i0]["seg"] == heard[i1]["seg"]
    seg_cov = min(1.0, span_chars / max(1, heard[i0]["seg_len"])) if same_seg else min(1.0, cov)

    # 核心防乱对：短词（<=4 字，如『硬い』『痛い』）若左右既无句首/句尾也无标点或停顿，且只占所在语音句很小一部分，
    # 说明只是别人另一句完整话肚子里的定语/词根（如『すごく[硬い]竿なの』），直接淘汰，宁缺毋滥
    if n_sp <= 4 and lb < 0.45 and rb < 0.45 and seg_cov < 0.55:
        return None

    lex_score = 45.0 * cov + 15.0 * min(1.0, density)
    ctx_score = 14.0 * lb + 14.0 * rb + 8.0 * seg_cov

    # 原字幕时间窗仅作平缓软权重（窗口内微加分，偏出窗口按距离平缓衰减）
    dur = max(0.05, re_t - rs)
    ov = max(0.0, min(end, re_t) - max(start, rs)) / dur
    mid = 0.5 * (rs + re_t)
    outside = max(0.0, start - mid, mid - end)
    time_score = 10.0 * ov - 6.0 * outside

    # 若该语音段主体已被前一条或后一条相邻广播字幕完整认领，大幅降权防止跨条抢词
    adj_pen = 28.0 if (same_seg and heard[i0]["seg"] in claimed_segs and seg_cov < 0.85) else 0.0
    total = lex_score + ctx_score + time_score - adj_pen
    return total if total >= 38.0 else None


def speech_spans(parts, start, end, segs, *, part_voices=None, claimed_segs=()):
    """多说话人广播字幕各句的真实 [开始, 结束] 列表与命中数：
    - 按多信号置信度（词匹配 + 左右停顿/标点子句边界 + 说话人切换 + 时间窗软参考）对整条字幕所有分句做全局单调最优配对；
    - 命中 ASR 的分句使用真实语音起止时间（加温和阅读缓冲），允许真实抢话/齐声重叠；
    - 齐声/合唱（两人同说一句祝酒/寒暄，单声道 ASR 只转写出一遍）共享该段语音时间；
    - 部分命中时，未命中的笑声/音效/短句优先填入相邻已命中句留出的空闲子窗口；若无空闲子窗口则保留原广播 [start, end] 并发显示；
    - 完全无 ASR 命中时，各句均保留原广播 [start, end] 并发显示（不再按字数盲切）。"""
    n_parts = len(parts)
    heard = _rich_heard_spans(segs, start - 1.6, end + 1.6)
    if not heard:
        return [(round(start, 3), round(end, 3))] * n_parts, 0
    text = "".join(h["ch"] for h in heard)
    sp_list = [norm(spoken(p)) for p in parts]

    # 1. 为每个分句枚举并评估所有合格候选
    part_cands = []  # 每项: [(i0, i1, rs, re_t, spk, score), ...]
    for idx, (p, sp) in enumerate(zip(parts, sp_list)):
        if not sp:
            part_cands.append([])
            continue
        continues = (idx == n_parts - 1) and p.rstrip().endswith(_CONT_TAIL)
        scored = []
        for i0, i1, got in _enum_utterance_candidates(heard, text, sp):
            sc = _score_candidate(
                heard, i0, i1, got, sp, start, end,
                continues=continues, claimed_segs=claimed_segs,
            )
            if sc is not None:
                rs, re_t = heard[i0]["s"], max(heard[i0]["s"] + 0.05, heard[i1]["e"])
                spk = heard[i0]["spk"] or heard[i1]["spk"]
                scored.append((i0, i1, rs, re_t, spk, sc))
        part_cands.append(scored)

    # 2. 全局单调动态规划：整组台词联合选出总置信度最高的配对序列（每个分句可命中某候选、齐声复用上一句、或留空 None）
    # 状态 key: (last_matched_part_idx, last_cand_idx_in_that_part)，初始 (-1, -1) -> (0.0, [])
    states = {(-1, -1): (0.0, [])}
    for idx in range(n_parts):
        sp = sp_list[idx]
        cands = part_cands[idx]
        nxt_states = {}

        def _put(st_key, val_score, choices):
            prev_best = nxt_states.get(st_key)
            if prev_best is None or val_score > prev_best[0]:
                nxt_states[st_key] = (val_score, choices)

        for (lp, lc), (acc, hist) in states.items():
            # 分支 A：本分句留空（未对上语音）
            _put((lp, lc), acc, [*hist, None])

            # 分支 B：本分句命中某个严格递增的候选 ci
            prev_cand = part_cands[lp][lc] if lp >= 0 else None
            for ci, cand in enumerate(cands):
                i0, i1, rs, re_t, spk, sc = cand
                if prev_cand is not None and i0 <= prev_cand[1]:
                    continue
                bonus = 0.0
                if prev_cand is not None:
                    prev_spk = prev_cand[4]
                    diff_voice = (part_voices is None) or (part_voices[lp] != part_voices[idx])
                    if diff_voice and prev_spk and spk:
                        bonus += 8.0 if prev_spk != spk else (-4.0 if len(sp) <= 4 else 0.0)
                # 若后面还有分句，而当前候选已经贴近字幕尾端、把后续分句的空间挤没了，施加软布局惩罚（当后面分句无法命中任何更晚候选时自动生效）
                rem_parts = n_parts - 1 - idx
                tail_slack = (end + LEAD_OUT) - max(start, rs - LEAD_IN) - MIN_PART
                has_later_cand = any(
                    any(c2[0] > i1 for c2 in part_cands[ later_k ])
                    for later_k in range(idx + 1, n_parts)
                )
                if rem_parts > 0 and not has_later_cand and tail_slack < rem_parts * MIN_PART - 0.05:
                    bonus -= 12.0
                _put((idx, ci), acc + sc + bonus, [*hist, (rs, re_t, False)])

            # 分支 C：齐声/合唱（两人同声说同一句寒暄/祝酒，单声道 ASR 只出一条，共享紧邻上一分句的命中区间）
            if sp and len(sp) >= 3 and lp == idx - 1 and prev_cand is not None:
                pi0, pi1, prs, pre_t, _, _ = prev_cand
                prev_sp = sp_list[lp]
                prev_txt = text[pi0:pi1 + 1]
                has_later_other = any(h["s"] > pre_t + 0.2 for h in heard[pi1 + 1:])
                if (covered(sp, prev_txt) >= 0.75 or covered(sp, prev_sp) >= 0.85) and (len(sp) >= 5 or has_later_other):
                    # 齐声加分低于真实独立的第二句命中（若有真实的第二句语音则分支 B 自然胜出；仅单条齐声语音时分支 C 胜过留空）
                    _put((lp, lc), acc + 30.0, [*hist, (prs, pre_t, True)])

        states = nxt_states

    _, raw = max(states.values(), key=lambda item: item[0])
    matched = sum(1 for r in raw if r is not None)
    if matched == 0:
        return [(round(start, 3), round(end, 3))] * n_parts, 0

    spans = [None] * n_parts
    for k, r in enumerate(raw):
        if r is None:
            continue
        rs, re_t, is_chorus = r
        if (k == 0 or is_chorus) and rs <= start + 0.4:
            sk = start
        else:
            sk = max(start, rs - LEAD_IN)
        if k > 0 and raw[k - 1] is not None and not is_chorus and rs >= raw[k - 1][1] - 0.05:
            sk = max(sk, raw[k - 1][1])
        ek = min(end + LEAD_OUT, max(re_t + LEAD_OUT, sk + MIN_PART))
        # 若下一句已命中且属于顺序接话（非同时抢话），收住前句阅读缓冲尾巴以免制造假重叠
        if k + 1 < n_parts and raw[k + 1] is not None and not raw[k + 1][2] and raw[k + 1][0] >= re_t - 0.05:
            nxt_s = max(raw[k + 1][0] - LEAD_IN, re_t)
            if nxt_s - sk >= MIN_PART:
                ek = min(ek, nxt_s)
        if ek > end and re_t <= end:
            ek = min(ek, end) if end - sk >= MIN_PART else ek
        spans[k] = (round(max(0.0, sk), 3), round(max(sk + MIN_PART, ek), 3))

    # 填充未命中分句：相邻已命中句之间留有足够空闲子窗口时放入该子窗口（如问完后的笑声/音效），否则保留原广播 [start, end] 并发
    k = 0
    while k < n_parts:
        if spans[k] is not None:
            k += 1
            continue
        u0 = k
        while k < n_parts and spans[k] is None:
            k += 1
        m = k - u0
        win_s = spans[u0 - 1][1] if u0 > 0 else start
        win_e = spans[k][0] if k < n_parts else end
        if win_e - win_s >= m * MIN_PART - 1e-6:
            weights = [max(1, len(norm(parts[j]))) for j in range(u0, k)]
            tot_w = sum(weights)
            cur_t = win_s
            avail = win_e - win_s
            for offset, w in enumerate(weights):
                idx = u0 + offset
                rem = m - offset - 1
                lo = cur_t + MIN_PART
                hi = win_e - rem * MIN_PART
                nxt_t = win_e if rem == 0 else min(max(cur_t + avail * w / tot_w, lo), hi)
                spans[idx] = (round(cur_t, 3), round(nxt_t, 3))
                cur_t = nxt_t
        else:
            for idx in range(u0, k):
                spans[idx] = (round(start, 3), round(max(start + MIN_PART, end), 3))
    return spans, matched


def _neighbor_claimed_segs(subs, idx, segs):
    """找出已被紧邻上一条或下一条单人广播字幕高重合认领的 ASR 段序号，防止多人短句跨条抢走邻句语音。"""
    if not segs:
        return set()
    claimed = set()
    for nb_i in (idx - 1, idx + 1):
        if not (0 <= nb_i < len(subs)):
            continue
        nb = subs[nb_i]
        nb_sp = norm(spoken(nb.get("text") or ""))
        if len(nb_sp) < 3:
            continue
        ns0, ns1 = nb["start"], nb["end"]
        for si, sg in enumerate(segs):
            if sg["end"] < ns0 - 0.8 or sg["start"] > ns1 + 0.8:
                continue
            sg_n = norm(sg.get("text") or "".join(str(w.get("w") or "") for w in (sg.get("words") or ())))
            if len(sg_n) >= 3 and covered(sg_n, nb_sp) >= 0.7 and covered(nb_sp, sg_n) >= 0.5:
                claimed.add(si)
    return claimed


def split_speakers(subs, segs):
    """带 voices（各行是谁说的）且不止一个人的字幕，拆成各自独立的字幕：c470 → c470、c470b。
    整条连 MIN_PART 秒都不到（或完全无语音且不够拆）的极短闪现条保持原样，并保留 voices 供下游标记换人。"""
    out = []
    segs = segs or []
    for ci, c in enumerate(subs):
        vs, lines = c.get("voices"), c["text"].split("\n")
        if not vs or len(vs) != len(lines) or len(set(vs)) < 2:
            out.append({k: v for k, v in c.items() if k not in ("voices", "speaker_check")})
            continue
        parts, part_voices, cur = [], [], None
        for v, line in zip(vs, lines):
            if parts and v == cur:
                parts[-1] += "\n" + line
            else:
                parts.append(line)
                part_voices.append(v)
            cur = v
        if c["end"] - c["start"] < MIN_PART - 1e-6:
            out.append({k: v for k, v in c.items() if k != "speaker_check"})
            continue
        claimed = _neighbor_claimed_segs(subs, ci, segs)
        spans, matched = speech_spans(parts, c["start"], c["end"], segs, part_voices=part_voices, claimed_segs=claimed)
        if matched == 0 and (c["end"] - c["start"]) < len(parts) * MIN_PART - 1e-6:
            out.append({k: v for k, v in c.items() if k != "speaker_check"})
            continue
        if any(b - a < MIN_PART - 1e-6 for a, b in spans):
            out.append({k: v for k, v in c.items() if k != "speaker_check"})
            continue
        base = {k: v for k, v in c.items() if k not in ("voices", "speaker_check", "id", "start", "end", "text")}
        for k, (p, (a, b)) in enumerate(zip(parts, spans)):
            out.append({**base, "id": c["id"] + ("" if k == 0 else chr(ord("a") + k)), "start": a, "end": b,
                        "text": p, "split_from": c["id"]})
    return out
