"""字幕的线索看不出一条字幕里是不是换了人说话（位置只错开一点、纯文字字幕没有任何标记）：请大模型判断。
给它看各行的文字、在画面上的位置和颜色、前后各一条字幕、这段时间语音识别听到了什么（带时间，看得出停顿和对答）。"""
from ..env import Cancelled, log
from ..textutil import fmt_time

SYSTEM = (
    "你是影视字幕整理助手。下面每条是一条字幕（同一时间显示在画面上的几行），要判断这几行是一个人说的，"
    "还是几个人各说各的（对话、一问一答、旁白和采访对象等）。\n"
    "线索：各行在画面上的位置（横向占画面的百分比）和颜色——同一个人的话折行一般左对齐或右对齐、颜色相同，"
    "不同的人常放在画面不同位置或用不同颜色，但不绝对；行首的（名字）、⚟、“- ”是说话人标记；"
    "内容是否接得上（一句话折行 vs 一问一答、附和、回答）；语音识别里中间有没有停顿、像不像换了一个人在说。\n"
    '输出 JSON：{"items": [{"id": "c12", "voices": [0, 0, 1], "reason": "一句话理由"}]}。'
    "voices 每行一个数字，同一个人用同一个数字，从 0 开始按出场先后编号；一个人说的就全是 0。拿不准就当一个人（全 0）。")


def _item_text(c, prev, nxt, segs):
    lines = []
    for k, ln in enumerate(c["speaker_check"], 1):
        where = f"位置 {ln['pos']}" if ln.get("pos") else "位置不明"
        color = f"，颜色 {ln['color']}" if ln.get("color") else ""
        lines.append(f"　第{k}行（{where}{color}）：{ln['text']}")
    heard = [f"{fmt_time(s['start'])}-{fmt_time(s['end'])}"
             + (f"[{s['speaker']}]" if s.get("speaker") else "")
             + f" {s['text']}" for s in segs
             if s["end"] > c["start"] - 1 and s["start"] < c["end"] + 1]
    return (f"[{c['id']}] {fmt_time(c['start'])}-{fmt_time(c['end'])}\n" + "\n".join(lines)
            + f"\n　前一条字幕：{(prev or {}).get('text', '（无）').replace(chr(10), ' / ')}"
            + f"\n　后一条字幕：{(nxt or {}).get('text', '（无）').replace(chr(10), ' / ')}"
            + "\n　这段时间语音识别听到的：" + ("；".join(heard) if heard else "（没有）"))


def judge(llm, subs, segs, batch=30):
    """字幕里带 speaker_check（线索看不出来）的条目，请大模型判断各行是谁说的，结果写进 voices。返回判断了几条、几条有两个人。"""
    idx = [i for i, c in enumerate(subs) if c.get("speaker_check")]
    if not idx:
        return 0, 0
    log(f"说话人：{len(idx)} 条字幕看不出是不是两个人说的，请大模型判断")
    multi = 0
    for k in range(0, len(idx), batch):
        part = idx[k:k + batch]
        prompt = "\n\n".join(_item_text(subs[i], subs[i - 1] if i else None, subs[i + 1] if i + 1 < len(subs) else None, segs)
                             for i in part)
        try:
            res = llm.chat_json(SYSTEM, prompt)
        except Cancelled:
            raise
        except Exception as e:
            log(f"  说话人判断失败，这几条当成一个人：{e}")
            continue
        got = {str(x.get("id")): x.get("voices") for x in res.get("items", []) or [] if isinstance(x, dict)}
        for i in part:
            c, vs = subs[i], got.get(subs[i]["id"])
            n = len(c["text"].split("\n"))
            if not isinstance(vs, list) or len(vs) != n or not all(isinstance(v, int) for v in vs):
                continue
            order = {}  # 按出场先后重新编号：[1, 1, 0] → [0, 0, 1]
            vs = [order.setdefault(v, len(order)) for v in vs]
            if len(set(vs)) > 1:
                c["voices"] = vs
                multi += 1
            else:
                c.pop("voices", None)
    log(f"说话人：{multi} 条判断为几个人各说各的，会拆成独立的字幕")
    return len(idx), multi


ATTR_SYSTEM = """你是影视字幕说话人归属助手。
你会收到一部剧集/动画的节目资料、已知角色名单，以及本集语音声纹聚类得到的匿名说话人编号（S1、S2、…）各自说过的代表性台词和连续对话片段。

你的任务：根据自称（俺/僕/私/わし/あたし等）、口癖、敬语与语态、以及对话里互相呼喊的名字（如 A 喊了「信乃！」，紧接着回答他的 B 往往是信乃），把能确定身份的编号映射到具体角色名。

严格原则：
1. **宁缺毋滥**：只有证据充分、基本确定时才给 confidence="high"（或确有呼称印证给 "medium"）；拿不准、龙套或声音混杂的编号请将 name 留空、confidence="low"，绝不要硬猜。
2. 角色名优先使用节目资料/术语表中的标准写法（如「犬塚信乃」或简洁常用名，保持一致）。
3. 不同编号可以同属一个角色吗？只有在声纹把同一人拆成两簇（如平静与哭喊）且对话语境 100% 证实是同一人时才允许；通常一一对应。

只输出 JSON：
{"mapping": {"S1": {"name": "角色名或空", "confidence": "high|medium|low", "reason": "简短依据"}}}"""


def attribute_speakers(
    llm,
    segs: list[dict],
    *,
    context: str = "",
    synopsis: str = "",
    terms=None,
    max_samples: int = 8,
) -> dict[str, str]:
    """用纯文本大模型将匿名声纹簇编号（S1/S2/...）映射为具体角色名，就地更新 segs['speaker']，返回生效映射表。"""
    import re

    anon_re = re.compile(r"^S\d+$")
    by_spk: dict[str, list[dict]] = {}
    for s in segs:
        spk = (s.get("speaker") or "").strip()
        if spk and anon_re.match(spk) and (s.get("text") or "").strip():
            by_spk.setdefault(spk, []).append(s)

    # 至少有 2 句的声纹簇才参与角色推断，避免把单句噪音送去猜名字
    cands = {k: v for k, v in by_spk.items() if len(v) >= 2}
    if not cands:
        return {}

    parts: list[str] = []
    if (context or "").strip():
        parts.append("【节目说明】\n" + context.strip()[:2500])
    if (synopsis or "").strip():
        parts.append("【本集简介】\n" + synopsis.strip()[:1200])
    known_names: set[str] = set()
    if terms:
        role_items = []
        for t in terms:
            if not isinstance(t, dict):
                continue
            src = (t.get("src") or "").strip()
            tr = (t.get("tr") or "").strip()
            rd = (t.get("reading") or "").strip()
            if not src:
                continue
            known_names.add(src)
            if tr:
                known_names.add(tr)
            lbl = src + (f"（{rd}）" if rd and rd != src else "") + (f"={tr}" if tr and tr != src else "")
            if t.get("type"):
                lbl += f"[{t['type']}]"
            role_items.append(lbl)
        if role_items:
            parts.append("【已知专名与角色表】\n" + "、".join(role_items[:120]))

    # 每个簇挑出覆盖前中后期的代表性长句
    profile_lines = []
    for spk in sorted(cands, key=lambda k: int(k[1:])):
        items = cands[spk]
        # 优先信息量大的长句，并按时间均匀抽样
        ranked = sorted(items, key=lambda x: len(x["text"]), reverse=True)[: max_samples * 2]
        ranked.sort(key=lambda x: float(x["start"]))
        step = max(1, len(ranked) // max_samples)
        picked = ranked[::step][:max_samples]
        samples = " / ".join(f"({fmt_time(x['start'])}) {x['text'][:45]}" for x in picked)
        profile_lines.append(f"- {spk}（共 {len(items)} 句，首现 {fmt_time(items[0]['start'])}）：{samples}")
    parts.append("【各说话人编号代表台词】\n" + "\n".join(profile_lines))

    # 摘取一段换人最密集的连续对话（最多 40 句），保留已具名角色（如跨集声纹已认出的主角）作为呼称锚点
    labeled = [s for s in segs if (s.get("speaker") or "").strip()]
    if len(labeled) >= 4:
        win_n = min(40, len(labeled))
        best_i, best_switches = 0, -1
        for i in range(0, len(labeled) - win_n + 1):
            window = labeled[i:i + win_n]
            if not any((x.get("speaker") or "").strip() in cands for x in window):
                continue
            sw = sum(1 for k in range(1, win_n) if window[k]["speaker"] != window[k - 1]["speaker"])
            if sw > best_switches:
                best_switches, best_i = sw, i
        if best_switches >= 0:
            excerpt = "\n".join(
                f"{fmt_time(s['start'])} [{s['speaker']}] {s['text'][:60]}"
                for s in labeled[best_i:best_i + win_n]
            )
            parts.append("【连续对话摘录（用于结合呼称推断身份）】\n" + excerpt)

    prompt = "\n\n".join(parts) + "\n\n请按要求输出 JSON。"
    try:
        res = llm.chat_json(ATTR_SYSTEM, prompt)
    except Cancelled:
        raise
    except Exception as e:
        log(f"说话人角色归属失败（保留原始编号）：{e}")
        return {}

    raw_map = (res or {}).get("mapping") if isinstance(res, dict) else None
    if not isinstance(raw_map, dict):
        return {}

    ctx_blob = f"{context}\n{synopsis}"
    accepted: dict[str, str] = {}
    for spk, info in raw_map.items():
        if spk not in cands or not isinstance(info, dict):
            continue
        name = str(info.get("name") or "").strip()[:24]
        conf = str(info.get("confidence") or "").strip().lower()
        if not name or anon_re.match(name):
            continue
        in_known = (name in known_names) or (bool(ctx_blob) and name in ctx_blob)
        if conf == "high" or (conf == "medium" and in_known):
            accepted[spk] = name

    if not accepted:
        log("说话人角色归属：未找到高置信度角色映射，保留匿名编号")
        return {}

    for s in segs:
        spk = (s.get("speaker") or "").strip()
        if spk in accepted:
            s["speaker"] = accepted[spk]
    pairs = "、".join(f"{k}→{v}" for k, v in sorted(accepted.items(), key=lambda kv: int(kv[0][1:])))
    log(f"说话人角色归属：映射 {len(accepted)}/{len(cands)} 位说话人（{pairs}）")
    return accepted
