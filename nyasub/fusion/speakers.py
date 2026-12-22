"""一条字幕里明确是两个人说的话（字幕的颜色 / 位置 / 说话人标记看得出来，或者大模型判断出来的）：
拆成各自独立的字幕。优先用语音识别的逐词/逐段真实起止时间定位各句（允许真实同时/抢话重叠），
对不上语音的分句放入剩余未占用窗口或保留原广播字幕的并发时间段，不按字数盲切到错误时间。"""
from difflib import SequenceMatcher

from ..textutil import covered, norm
from .fuse import spoken

MIN_PART = 0.5  # 拆出来的每条至少显示这么久
LEAD_IN = 0.08
LEAD_OUT = 0.35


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


def _heard_spans(segs, t0, t1):
    """这段时间里语音识别听到的字及每个字的起止时间：[(规范化后的字, 开始时间, 结束时间)]。"""
    out = []
    for s in segs:
        if s["end"] < t0 or s["start"] > t1:
            continue
        words = s.get("words") or []
        if words:
            nw = len(words)
            for idx, w in enumerate(words):
                ws = float(w["s"])
                if "e" in w and w["e"] is not None:
                    we = max(ws + 0.04, float(w["e"]))
                elif idx + 1 < nw and float(words[idx + 1]["s"]) > ws:
                    we = min(float(words[idx + 1]["s"]), ws + 0.35)
                elif float(s.get("end") or 0) > ws:
                    we = min(float(s["end"]), ws + 0.4)
                else:
                    we = ws + 0.15
                if we < t0 or ws > t1:
                    continue
                wn = norm(w["w"])
                if not wn:
                    continue
                dur = max(0.02, we - ws)
                for k, ch in enumerate(wn):
                    cs = round(ws + dur * k / len(wn), 3)
                    ce = round(ws + dur * (k + 1) / len(wn), 3)
                    out.append((ch, cs, ce))
        elif (n := norm(s.get("text", ""))) and s["end"] > s["start"]:
            dur = s["end"] - s["start"]
            for k, ch in enumerate(n):
                cs = round(s["start"] + dur * k / len(n), 3)
                ce = round(s["start"] + dur * (k + 1) / len(n), 3)
                if ce >= t0 and cs <= t1:
                    out.append((ch, cs, ce))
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


def _match_utterance(heard, text, sp, pos):
    """在 heard[pos:] 中匹配单句台词 sp，返回 (首字下标, 末字下标) 或 None。"""
    if not text or not sp or pos >= len(text):
        return None
    sm = SequenceMatcher(None, text[pos:], sp, autojunk=False)
    min_sz = min(2, len(sp))
    blocks = [b for b in sm.get_matching_blocks() if b.size >= min_sz]
    if not blocks:
        return None
    b0 = blocks[0]
    i0 = pos + b0.a
    max_span = max(3.0, len(sp) * 0.35 + 1.0)
    valid = [b0]
    for b in blocks[1:]:
        ie = pos + b.a + b.size - 1
        if heard[ie][2] - heard[i0][1] <= max_span:
            valid.append(b)
    got = sum(b.size for b in valid)
    if len(sp) >= 6 and got < 0.35 * len(sp):
        return None
    i_end = pos + valid[-1].a + valid[-1].size - 1
    return i0, i_end


def speech_spans(parts, start, end, segs):
    """多说话人广播字幕各句的真实 [开始, 结束] 列表与命中数：
    - 命中 ASR 的分句使用真实语音起止时间（加温和阅读缓冲），允许真实抢话/齐声重叠；
    - 齐声/合唱（两人同说一句祝酒/寒暄，单声道 ASR 只转写出一遍）共享该段语音时间；
    - 部分命中时，未命中的笑声/音效/短句优先填入相邻已命中句留出的空闲子窗口；若无空闲子窗口则保留原广播 [start, end] 并发显示；
    - 完全无 ASR 命中时，各句均保留原广播 [start, end] 并发显示（不再按字数盲切）。"""
    n_parts = len(parts)
    heard = _heard_spans(segs, start - 1.0, end + 1.0)
    if not heard:
        return [(round(start, 3), round(end, 3))] * n_parts, 0
    text = "".join(ch for ch, _, _ in heard)
    in_card_pos = next((i for i, (_, _, ce) in enumerate(heard) if ce >= start - 0.35), 0)

    raw = [None] * n_parts  # (raw_s, raw_e, is_chorus)
    pos = 0
    last_hit = None  # (i0, i1, sp)
    matched = 0
    for idx, p in enumerate(parts):
        sp = norm(spoken(p))
        hit = None
        if sp:
            if pos < in_card_pos:
                hit = _match_utterance(heard, text, sp, in_card_pos)
            if hit is None:
                hit = _match_utterance(heard, text, sp, pos)
        if hit is not None:
            i0, i1 = hit
            rs, re_t = heard[i0][1], max(heard[i0][1] + 0.05, heard[i1][2])
            # 仅接受落在原广播字幕合理邻域内的语音命中
            if re_t >= start - 0.25 and rs <= end + 0.35:
                raw[idx] = (rs, re_t, False)
                last_hit = (i0, i1, sp)
                pos = i1 + 1
                matched += 1
                continue
        # 齐声/同时开口（如两人同时说「よろしくお願いします」，单声道 ASR 只出一条，且其后已有别的说话内容或句长足够）
        if sp and len(sp) >= 3 and last_hit is not None:
            pi0, pi1, psp = last_hit
            prev_txt = text[pi0:pi1 + 1]
            prev_re = heard[pi1][2]
            has_later_other = any(cs > prev_re + 0.2 for _, cs, _ in heard[pi1 + 1:])
            if (covered(sp, prev_txt) >= 0.75 or covered(sp, psp) >= 0.85) and (len(sp) >= 5 or has_later_other):
                raw[idx] = (heard[pi0][1], max(heard[pi0][1] + 0.05, prev_re), True)
                matched += 1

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


def split_speakers(subs, segs):
    """带 voices（各行是谁说的）且不止一个人的字幕，拆成各自独立的字幕：c470 → c470、c470b。
    整条连 MIN_PART 秒都不到（或完全无语音且不够拆）的极短闪现条保持原样，并保留 voices 供下游标记换人。"""
    out = []
    for c in subs:
        vs, lines = c.get("voices"), c["text"].split("\n")
        if not vs or len(vs) != len(lines) or len(set(vs)) < 2:
            out.append({k: v for k, v in c.items() if k not in ("voices", "speaker_check")})
            continue
        parts, cur = [], None
        for v, line in zip(vs, lines):
            if parts and v == cur:
                parts[-1] += "\n" + line
            else:
                parts.append(line)
            cur = v
        if c["end"] - c["start"] < MIN_PART - 1e-6:
            out.append({k: v for k, v in c.items() if k != "speaker_check"})
            continue
        spans, matched = speech_spans(parts, c["start"], c["end"], segs or [])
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
