"""重复句一致性检查（以前叫“统一译法”）：先找出原文相同 / 相近、译法不一样的字幕（不用大模型），
再让大模型带着前后文、听原声标注和画面逐组判断该不该统一。

同样的话换了场景可能是另一回事（不同段落里的“（鳴き声）”、不同场合的「はい」），所以不按规则一刀切。
检测这一步宁多勿漏：规整后完全相同的不限长度（「ほ〜い」这种短句也会前后不一致）；误报只是多问一组，
改不改由模型判断；模型判断该统一的才改，改完代码复查（分段不变、不破坏术语），改动记进 auto_edits。
"""
from collections import defaultdict

from ..env import Cancelled, log, op_stage
from ..textutil import full_sim, norm

SUB_MIN = 3      # 包含匹配（一句里含着另一句）要求的最短长度：太短的片段到处都能碰上
MAX_SHOW = 10    # 一组最多给大模型看几处
MAX_IMAGES = 12  # 一次请求最多带几张画面


def _split(text):
    """按“｜”分段、再按换行分行。"""
    return [p for seg in text.split("｜") for p in seg.split("\n")]


def _units(cue, tgt_code):
    """一条字幕拆成几块来比，各带这块的译文（拿得到的话）：整句（译文就是整条译文），
    加上每一段 / 每一行（一句话常拆在两块画面字里，标题卡常是两行；原文和译文的行数对得上才知道这一行的译文）。
    返回 [(规范化后的原文, 这块的译文或 None)]。"""
    o = cue["orig"]["text"]
    t = cue.get("tr", {}).get(tgt_code, {}).get("text", "")
    out = {norm(o.replace("｜", "").replace("\n", "")): t or None}
    ol, tl = _split(o), _split(t)
    for k, line in enumerate(ol):
        out.setdefault(norm(line), tl[k].strip() if len(ol) == len(tl) and len(ol) > 1 else None)
    return [(u, tr) for u, tr in out.items() if u]


def _covers(u, key):
    """这块原文算不算 key 这句：一样；相似度 ≥ 90（较短一句不到 5 个字时，不完全相同到不了 90）；
    或者包含它、多出来的不多、而且 key 不太短（“冬を食べるワニ”算“冬を食べる”；提到“一美さん”的一长句不算）。"""
    if u == key:
        return True
    if key in u:
        return len(key) >= SUB_MIN and len(key) * 2 >= len(u)
    return full_sim(u, key) >= 90


def _same_tr(a, b):
    """译文只差标点（“嗯！”和“嗯”）算同一种译法。"""
    return (norm(a) or a) == (norm(b) or b)


def similar_groups(cues, tgt_code):
    """原文相同 / 相近的字幕分成组：[[条目序号...]]。每组围绕一句共同的原文（不会顺着链子把不相干的连成一组），
    只留下这句话的译法确实不一样的组（整条的译文、或者对得上的那一行的译文不一样，只差标点不算；
    较长的那条字幕的译文里包含了别处的译法，算一致）。"""
    units = [(i, u, tr) for i, c in enumerate(cues) for u, tr in _units(c, tgt_code)]
    index = defaultdict(set)  # 三个字的片段 → 有这个片段的块，只比有共同片段的，免得两两全比；短块按整块索引
    for k, (_, u, _) in enumerate(units):
        if len(u) < 3:
            index[("=", u)].add(k)
        for j in range(len(u) - 2):
            index[u[j:j + 3]].add(k)
    groups, seen = [], set()
    # 顺序要固定（集合的顺序每个进程不一样）：分组顺序一变，请求就和缓存对不上，重跑的结果也会略有出入
    for key in sorted({u for _, u, _ in units}, key=lambda u: (len(u), u)):
        if len(key) < 3:  # 短句只能完全相同（包含要求 ≥ SUB_MIN，相似度到不了 90）
            cands = index[("=", key)]
        else:
            cands = set().union(*(index[key[j:j + 3]] for j in range(len(key) - 2)))
        members = {}
        for k in sorted(cands):
            i, u, tr = units[k]
            if _covers(u, key):
                exact = u == key or full_sim(u, key) >= 90
                if i not in members or (exact and not members[i][0]):
                    members[i] = (exact, tr if exact else None, cues[i].get("tr", {}).get(tgt_code, {}).get("text", ""))
        if len(members) < 2:
            continue
        ids = tuple(sorted(members))
        if ids in seen:
            continue
        own = {}  # 这句话本身的各种译法（只差标点的算一种）
        for exact, tr, _ in members.values():
            if exact and tr:
                own.setdefault(norm(tr) or tr, tr)
        if not own:
            continue
        differ = len(own) > 1 or any(not exact and not any(norm(x) in norm(full) for x in own.values())
                                     for exact, _, full in members.values())
        if differ:
            seen.add(ids)
            groups.append(list(ids))
    # 一组的条目全在另一组里：只问大的那组，免得同一批字幕被分两次判断、结论还不一样
    return [g for g in groups if not any(set(g) < set(h) for h in groups)]


def _system(src, tgt, summary=""):
    return (f"你是资深{src.name}→{tgt.name}影视字幕校对，负责全集译法前后一致。"
            + (f"本集概要：{summary}\n" if summary else "")
            + "下面每一组是原文相同或很像的几条字幕（带时间、类型、听原声的标注、前后各两句和现在的译文，可能附画面）。"
            "这些组是按字面找出来的，很多只是碰巧一样。逐组判断：\n"
            "- 指的是同一回事（同一个标题 / 栏目名 / 标语、同一件事、同一个场景里反复出现的同一句话、前后呼应的同一句话），"
            "且核心用词 / 关键词的译法存在实质差异（不同译词或不同概念表达）：same 为 true，"
            "优先统一到符合官方/权威通行标准译名、规范用字与地道母语出版级用词的那种译法（绝不向照搬源语言同形“假朋友”、异体错字或生硬翻译腔的译法看齐），"
            "把这组里需要改的条目改成统一的译法；\n"
            "- 以下情况 same 为 false，什么都不改：\n"
            "  1) 场景不同、说的不是同一回事（同样的音效在不同段落里可能是不同的动物，同样的应答在不同语境里意思不同）；\n"
            "  2) 核心译法已经一致、呼应已经成立，差别只是自然语境下的语气、礼貌程度、口语助词 / 语气词，"
            "或对话口语与旁白 / 说明文字之间的语体差异——不要为了字面完全一致而机械删改；\n"
            "改的时候只统一相同的那部分：原文多出来的部分（“冬を食べるワニ”里的“ワニ”）照原来的译法保留，"
            "“术语表”里列出的名字 / 叫法照给出的译名，不要改动；"
            "译文里的“｜”分段保持原样（段数不变）；“ / ”表示换行（两行的标题卡、两个人各说一句），也照样保留“ / ”。"
            "拿不准就 same 为 false。\n"
            f"校对用词基准：{tgt.prompt_lexicon_rules()}\n"
            '输出 JSON：{"groups": [{"g": 1, "same": true, "reason": "一句话理由", '
            '"items": [{"id": "q12", "tr": "改好的译文"}]}]}，same 为 false 时 items 为空；只列需要改的条目。')


def _group_text(n, g, cues, tgt_code, texts):
    return "\n".join([f"## 第 {n} 组"] + [texts[i] for i in g[:MAX_SHOW]])


def _batches(groups, batch, frames):
    """带画面时每次少问几组，画面总数不超过 MAX_IMAGES。"""
    if not frames:
        return [groups[k:k + batch] for k in range(0, len(groups), batch)]
    out, cur, imgs = [], [], 0
    for g in groups:
        n = min(len(g), MAX_SHOW)
        if cur and (len(cur) >= batch or imgs + n > MAX_IMAGES):
            out.append(cur)
            cur, imgs = [], 0
        cur.append(g)
        imgs += n
    if cur:
        out.append(cur)
    return out


def unify(llm, cues, src, tgt, tgt_code, batch=8, terms=None, summary="", frames=None, groups=None):
    """找出原文相同 / 相近的组，请大模型逐组判断要不要统一，该统一的改译文（复查通过才改）、记进 auto_edits。
    terms：术语表（改动不能破坏术语）；summary：本集概要；frames：{来源条目 id: 截图}，给了就附画面；
    groups：已经算好的分组（不给就现算）。看过、点了“保留 / 不采纳”的条目不再改。
    返回每组的判断 [{"ids", "same", "reason", "changed"}]（日志和对比用）。"""
    from ..core import segments
    from . import autoedit
    from .translate import Asker, term_breaks, terms_in, review_text

    groups = similar_groups(cues, tgt_code) if groups is None else groups
    if not groups:
        return []
    log(f"重复句一致性检查：{len(groups)} 组原文相同 / 相近、译法不一样，请大模型逐组判断")
    by_id = {c["id"]: c for c in cues}
    field = f"tr.{tgt_code}"
    ask = Asker(llm, frames)
    report = []
    parts = _batches(groups, batch, frames)
    for bi, part in enumerate(parts):
        op_stage(f"逐组判断译法一致性（第 {bi + 1}/{len(parts)} 批，共 {len(groups)} 组）…", done=bi, total=len(parts))
        shown = [i for g in part for i in g[:MAX_SHOW]]
        texts = review_text(cues, shown, tgt_code)
        tl = terms_in([cues[i] for i in shown], terms)
        prompt = (("## 术语表（这些名字 / 叫法的译名不要动）\n" + "\n".join(tl) + "\n\n") if tl else "") \
            + "\n\n".join(_group_text(n, g, cues, tgt_code, texts) for n, g in enumerate(part, 1))
        try:
            res = ask(_system(src, tgt, summary), prompt, [cues[i] for i in shown], limit=MAX_IMAGES)
        except Cancelled:
            raise
        except Exception as e:
            log(f"  重复句一致性检查失败，保持原样：{e}")
            continue
        got = {int(x.get("g", 0)): x for x in res.get("groups", []) or [] if isinstance(x, dict)}
        for n, g in enumerate(part, 1):
            x = got.get(n) or {}
            ids = [cues[i]["id"] for i in g]
            changed = []
            if x.get("same"):
                for it in x.get("items") or []:
                    # 提示词里换行写成“ / ”，回答里也是：换回换行
                    c, new = by_id.get(str(it.get("id"))), (it.get("tr") or "").strip().replace(" / ", "\n")
                    if not c or c["id"] not in ids or not new or autoedit.settled(c, ("unify",)):
                        continue
                    old = c["tr"].get(tgt_code, {}).get("text", "")
                    # 分段（“｜”）和换行（两行的标题卡、两个人各说一句）都得保持
                    if new == old or len(segments.pieces(new)) != len(segments.pieces(old)) \
                            or new.count("\n") != old.count("\n"):
                        continue
                    refs = [i for i in ids if i != c["id"]]
                    broke = term_breaks(c, old, new, terms, tgt_code)
                    if broke:
                        autoedit.record(c, "unify", field, old, new, applied=False, refs=refs,
                                        reason=f"{x.get('reason', '')}（改后会破坏术语：{'、'.join(broke)}，没有采用）")
                        continue
                    c["tr"][tgt_code] = {"text": new}
                    autoedit.record(c, "unify", field, old, new, applied=True, reason=x.get("reason", ""), refs=refs)
                    changed.append((c["id"], old, new))
            report.append({"ids": ids, "same": bool(x.get("same")), "reason": x.get("reason", ""), "changed": changed})
    n_same = sum(1 for r in report if r["same"])
    n_changed = sum(len(r["changed"]) for r in report)
    log(f"重复句一致性检查：{n_same} 组判断为同一回事，改了 {n_changed} 条（标记待审校）；{len(report) - n_same} 组场景不同，保持原样")
    return report
