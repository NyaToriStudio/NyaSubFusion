"""手动修改：存在项目目录的 edits.json，注音和输出前套用；上游重跑也不会丢。

    {"cues": {"q3": {"orig": "…", "tr": {"zh-Hans": "…"}, "start": 1.2, "end": 3.4, "type": "…",
                     "review": "ok", "delete": true}},
     "ops":  [{"op": "split", "id": "q3", "at": 12.5, "orig": ["前半", "后半"], "tr": {"zh-Hans": ["…", "…"]}},
              {"op": "merge", "ids": ["q5", "q6"]},
              {"op": "insert", "id": "u1", "start": 20.0, "end": 22.0, "type": "dialogue", "orig": "", "tr": {}}]}

套用顺序：字段修改 → 结构操作（按顺序）→ 再套一遍字段修改（拆分 / 插入出来的新条目也能改字）。
字段修改都是“设成某个值”，套两遍结果不变。
旧格式（id 直接在顶层）也支持。

每次修改前把旧内容压进 edits_history.json，用来撤销 / 重做（最多 100 步）。
"""
import copy
import os
import threading

from .. import lang
from .store import load_json, save_json

HISTORY_MAX = 100
_STORE_LOCKS_GUARD = threading.Lock()
_STORE_LOCKS: dict[str, threading.RLock] = {}


def _lock_for(path):
    key = os.path.normcase(os.path.abspath(str(path)))
    with _STORE_LOCKS_GUARD:
        lk = _STORE_LOCKS.get(key)
        if lk is None:
            lk = _STORE_LOCKS[key] = threading.RLock()
        return lk


def _clean_rect(r):
    if not isinstance(r, (list, tuple)) or len(r) != 4:
        return None
    try:
        x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in r]
    except (TypeError, ValueError):
        return None
    x0, x1 = (x0, x1) if x0 <= x1 else (x1, x0)
    y0, y1 = (y0, y1) if y0 <= y1 else (y1, y0)
    if x1 - x0 < 0.005 or y1 - y0 < 0.005:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _clean_avoid_zones(raw):
    out = []
    seen = set()
    for z in raw or []:
        if not isinstance(z, dict):
            continue
        zid = str(z.get("id") or "").strip()
        rect = _clean_rect(z.get("rect"))
        try:
            s0, s1 = round(max(0.0, float(z.get("start"))), 3), round(max(0.0, float(z.get("end"))), 3)
        except (TypeError, ValueError):
            continue
        if not zid or zid in seen or not rect or s1 <= s0:
            continue
        seen.add(zid)
        entry = {"id": zid, "start": s0, "end": s1, "rect": rect}
        lbl = str(z.get("label") or "").strip()
        if lbl:
            entry["label"] = lbl
        out.append(entry)
    out.sort(key=lambda z: (z["start"], z["end"], z["id"]))
    return out


def normalize(edits):
    """统一成 {"cues", "ops", ...}。另外几项（见 rebase.py）：anchors（被修改条目的锚点）、
    base（记锚点时翻译结果的指纹）、orphans（重新翻译后对不上、没有套用的修改）、
    ocr_avoid（单个画面字的避让覆写）、avoid_zones（手动框选的画面避让区）。"""
    edits = edits or {}
    if "cues" in edits or "ops" in edits or "ocr_avoid" in edits or "avoid_zones" in edits:
        out = {"cues": dict(edits.get("cues") or {}), "ops": list(edits.get("ops") or [])}
        for k in ("anchors", "base", "orphans", "ocr_avoid"):
            if edits.get(k):
                out[k] = dict(edits[k]) if k == "ocr_avoid" else edits[k]
        zones = _clean_avoid_zones(edits.get("avoid_zones"))
        if zones:
            out["avoid_zones"] = zones
        return out
    return {"cues": {k: v for k, v in edits.items() if not k.startswith("_")}, "ops": []}


def _fields(cues, fields):
    out = []
    for c in cues:
        e = fields.get(c["id"])
        if not e:
            out.append(c)
            continue
        if e.get("delete"):
            continue
        c = dict(c, tr={k: dict(v) for k, v in c.get("tr", {}).items()}, orig=dict(c["orig"]))
        old_s, old_e, old_p = float(c["start"]), float(c["end"]), c.get("parts")
        for k in ("start", "end", "type", "review", "parts", "rect", "show_orig", "pos", "move_offset", "near", "vertical", "align", "text_align", "layout", "sources", "style_override", "auto_edits", "song_ref", "song_locked") + tuple(SEG_KEYS):
            if k in e:
                c[k] = e[k]
        if "speaker" in e:
            spk = str(e["speaker"] or "").strip()
            if spk:
                c["speaker"] = spk
            else:
                c.pop("speaker", None)
        if not e.get("_bulk_shifted"):
            ms = bool(c.get("manual_start"))
            me = bool(c.get("manual_end"))
            mp = bool(c.get("manual_parts"))
            if "start" in e and abs(float(e["start"]) - old_s) > 1e-4:
                ms = True
            if "end" in e and abs(float(e["end"]) - old_e) > 1e-4:
                me = True
            if "parts" in e and e["parts"]:
                if abs(float(e["parts"][0][0]) - old_s) > 1e-4:
                    ms = True
                if abs(float(e["parts"][-1][1]) - old_e) > 1e-4:
                    me = True
                if e["parts"] != old_p:
                    mp = True
            if ms or me or mp or c.get("manual_time"):
                c["manual_start"] = ms
                c["manual_end"] = me
                if mp:
                    c["manual_parts"] = True
                c["manual_time"] = bool(ms or me or mp)
        if "orig" in e:
            c["orig"]["text"] = e["orig"]
        for code, text in (e.get("tr") or {}).items():
            c["tr"][code] = {"text": text}
        out.append(c)
    return out


# 每段单独的设置（列表，一段一个，None = 跟随整条）→ 只剩一段时对应的整条设置
SEG_KEYS = {"parts_type": "type", "parts_show": "show_orig", "parts_layout": "layout"}


def _seg_lists(c, a, b, n_a):
    """拆成两条时，每段的设置跟着各自的段走；拆出来只剩一段的，变成那一条的整条设置。"""
    from . import segments

    n = len(segments.pieces(c["orig"]["text"]))
    for key, whole in SEG_KEYS.items():
        lst = c.get(key)
        for part, sub in ((a, (lst or [])[:n_a]), (b, (lst or [])[n_a:])):
            part.pop(key, None)
            if not lst or len(lst) != n:
                continue
            if len(sub) == 1:
                if sub[0] is not None:
                    part[whole] = sub[0]
            elif any(x is not None for x in sub):
                part[key] = sub


def _split(cues, op):
    out = []
    for c in cues:
        if c["id"] != op["id"] or not (c["start"] < op["at"] < c["end"]):
            out.append(c)
            continue
        a, b = copy.deepcopy(c), copy.deepcopy(c)
        a["id"], b["id"] = c["id"] + "a", c["id"] + "b"
        a["end"] = b["start"] = op["at"]
        a["manual_start"] = bool(c.get("manual_start", c.get("manual_time", False)))
        a["manual_end"] = True
        b["manual_start"] = True
        b["manual_end"] = bool(c.get("manual_end", c.get("manual_time", False)))
        a["manual_time"] = b["manual_time"] = True
        oa, ob = (op.get("orig") or [c["orig"]["text"], ""])[:2]
        a["orig"]["text"], b["orig"]["text"] = oa, ob
        for code, halves in (op.get("tr") or {}).items():
            a["tr"][code], b["tr"][code] = {"text": halves[0]}, {"text": halves[1]}
        a["review"] = b["review"] = "todo"
        from . import segments

        _seg_lists(c, a, b, len(segments.pieces(oa)) or 1)
        out += [a, b]
    return out


def _merge_sort_key(c, order_map):
    """多条合并时的排序：先按出现时间，同一时刻出现的画面字按从上到下（同行容差内按从左到右）版面阅读顺序排。"""
    r = c.get("rect")
    has_r = isinstance(r, (list, tuple)) and len(r) == 4
    y_bucket = round(float(r[1]), 1) if has_r else 9.9
    x0 = float(r[0]) if has_r else 9.9
    return (round(float(c["start"]), 2), y_bucket, x0, order_map.get(c["id"], 0))


def _merge(cues, op):
    id_set = set(op["ids"])
    order_map = {c["id"]: idx for idx, c in enumerate(cues)}
    group = [c for c in cues if c["id"] in id_set]
    if len(group) < 2:
        return cues
    group.sort(key=lambda c: _merge_sort_key(c, order_map))
    first_c = min(group, key=lambda c: c["start"])
    last_c = max(group, key=lambda c: c["end"])
    head = copy.deepcopy(group[0])
    for k in ("parts", "parts_onscreen", "auto_edits", *SEG_KEYS):
        head.pop(k, None)
    head["start"] = first_c["start"]
    head["end"] = last_c["end"]
    ms = bool(first_c.get("manual_start", first_c.get("manual_time", False)))
    me = bool(last_c.get("manual_end", last_c.get("manual_time", False)))
    head["manual_start"], head["manual_end"], head["manual_time"] = ms, me, bool(ms or me)
    head["orig"]["text"] = "\n".join(c["orig"]["text"] for c in group if c["orig"]["text"])
    codes = {k for c in group for k in c.get("tr", {})}
    head["tr"] = {k: {"text": "\n".join(c["tr"][k]["text"] for c in group if c.get("tr", {}).get(k, {}).get("text"))}
                  for k in codes}
    head["sources"] = list(dict.fromkeys(s for c in group for s in c.get("sources", [])))
    head["flags"] = sorted({f for c in group for f in c.get("flags", [])})
    head["onscreen"] = any(c.get("onscreen") for c in group)
    if not (head.get("speaker") or "").strip():
        spk = next((c.get("speaker") for c in group if (c.get("speaker") or "").strip()), None)
        if spk:
            head["speaker"] = spk
    # 合并多条带画面框的说明字幕时，同步将 rect 合并为外接并集框，避免只保留第一条的框导致定位偏移
    rects = [c["rect"] for c in group if isinstance(c.get("rect"), (list, tuple)) and len(c["rect"]) == 4]
    if len(rects) >= 2:
        head["rect"] = [round(min(r[0] for r in rects), 4), round(min(r[1] for r in rects), 4),
                        round(max(r[2] for r in rects), 4), round(max(r[3] for r in rects), 4)]
        head.pop("pos", None)
        head.pop("move_offset", None)
        head.pop("near", None)
    elif len(rects) == 1 and "rect" not in head:
        head["rect"] = list(rects[0])
    head["review"] = "todo"
    rest = {c["id"] for c in group[1:]}
    return [head if c["id"] == head["id"] and c["id"] == group[0]["id"] else c for c in cues if c["id"] not in rest]


def _effective_sources(cue, fields):
    f = fields.get(cue["id"]) or {}
    if f.get("delete"):
        return ()
    return f["sources"] if "sources" in f else cue.get("sources", ())


def _insert(cues, op, src_lang, fields=None):
    # 恢复的画面字：重新翻译后这条画面字已经用进了字幕（融合规则改好了），就不再另外插一条，免得同一块字出现两次。
    # 已标记删除的条目不参与去重（删掉之前恢复出来的 u* 后，再点恢复应正常生效）；
    # keep：新建的时候来源就已经用在别的字幕里了（用户特意另建一条），照样插
    fields = fields or {}
    if op.get("sources") and not op.get("keep") and any(
        set(op["sources"]) & set(_effective_sources(c, fields)) for c in cues
    ):
        return cues
    cid = op["id"]
    used = {c["id"] for c in cues}
    if cid in used:  # 兼容历史并发写入产生的重复 id，自动顺延避免前端无法选中
        k = 2
        while f"{cid}_{k}" in used:
            k += 1
        cid = f"{cid}_{k}"
    # 纯手工插入的空字幕（无机器来源 sources）起止由用户指定；从画面字/语音/字幕轨新建或恢复的条目沿用机器候选时间
    pure_manual = bool(op["manual_time"]) if "manual_time" in op else not bool(op.get("sources"))
    cue = {"id": cid, "start": op["start"], "end": op["end"], "type": op.get("type", "dialogue"),
           "sources": list(op.get("sources") or []), "onscreen": bool(op.get("onscreen")),
           "orig": {"lang": src_lang, "text": op.get("orig", "")},
           "tr": {k: {"text": v} for k, v in (op.get("tr") or {}).items()}, "flags": ["manual"], "review": "todo",
           "manual_start": pure_manual, "manual_end": pure_manual, "manual_time": pure_manual}
    if op.get("rect"):  # 恢复的画面字：位置用它的框
        cue["rect"] = op["rect"]
    if op.get("song_ref"):
        cue["song_ref"] = op["song_ref"]
    if op.get("song_locked"):
        cue["song_locked"] = True
    return cues + [cue]


def apply(cues, edits, src_lang=None):
    e = normalize(edits)
    if not e["cues"] and not e["ops"]:
        return cues
    out = _fields(cues, e["cues"])
    for op in e["ops"]:
        if op.get("op") == "split":
            out = _split(out, op)
        elif op.get("op") == "merge":
            out = _merge(out, op)
        elif op.get("op") == "insert":
            out = _insert(out, op, src_lang or (cues[0]["orig"]["lang"] if cues else ""), e["cues"])
    out = _fields(out, e["cues"])
    return sorted(out, key=lambda c: (c["start"], c["end"]))


# ---------------- 生成操作 ----------------


def split_op(cue, at):
    """在 at 秒处拆开，文字按时间比例切，切点吸附到空格 / 标点。"""
    r = (at - cue["start"]) / max(1e-6, cue["end"] - cue["start"])

    def halves(text, code):
        pack = lang.get(code)
        a, b = pack.split(text.replace("｜", ""), [r, 1 - r])
        return [a, b]
    return {"op": "split", "id": cue["id"], "at": round(at, 3),
            "orig": halves(cue["orig"]["text"], cue["orig"]["lang"]),
            "tr": {code: halves(v["text"], code) for code, v in cue.get("tr", {}).items()}}


def piece_split_ops(cue, ks):
    """在“｜”分段的第 k 个分界处（k 从 1 起）拆成单独的字幕，文字按段切、时间用每段的时间。
    ks 可以有几个（全部拆开）：从后往前拆，每次拆的是上一次拆出的前半条。返回 (操作列表, 拆完后第一条的 id)。"""
    from . import segments

    ps = segments.pieces(cue["orig"]["text"])
    trs = {code: segments.pieces(v["text"]) for code, v in cue.get("tr", {}).items() if v.get("text")}
    parts = cue.get("parts") or segments.proportional(cue)
    ops, cid, end = [], cue["id"], len(ps)
    for k in sorted(set(ks), reverse=True):
        if not 0 < k < len(ps):
            continue
        op = {"op": "split", "id": cid, "at": parts[k][0],
              "orig": ["｜".join(ps[:k]), "｜".join(ps[k:end])],
              "tr": {code: ["｜".join(p[:k]), "｜".join(p[k:end])] for code, p in trs.items() if len(p) == len(ps)}}
        ops.append(op)
        cid, end = cid + "a", k
    return ops, cid


def piece_join_fields(cue, k):
    """把第 k 个分界前后两段合成一段（去掉那个“｜”）。返回字段修改。"""
    from . import segments

    def join(text, code):
        ps = segments.pieces(text)
        if not 0 < k < len(ps):
            return text
        return "｜".join(ps[:k - 1] + [segments.joiner(code).join([ps[k - 1].strip(), ps[k].strip()])] + ps[k + 1:])
    out = {"orig": join(cue["orig"]["text"], cue["orig"]["lang"]),
           "tr": {code: join(v["text"], code) for code, v in cue.get("tr", {}).items() if v.get("text")}}
    parts = cue.get("parts")
    if parts and 0 < k < len(parts):
        out["parts"] = parts[:k - 1] + [[parts[k - 1][0], parts[k][1]]] + parts[k + 1:]
    for key in SEG_KEYS:  # 合成的那段沿用前一段的设置（前一段没设就用后一段的）
        lst = cue.get(key)
        if lst and 0 < k < len(lst):
            out[key] = lst[:k - 1] + [lst[k - 1] if lst[k - 1] is not None else lst[k]] + lst[k + 1:]
    return out


def piece_cut_fields(cue, t):
    """在 t 秒处把所在的那一段一分为二（同一条字幕里多一屏），文字按时间比例切。返回字段修改；t 不在某段中间返回 None。"""
    from . import segments

    parts = cue.get("parts") or [[cue["start"], cue["end"]]]
    k = next((i for i, (a, b) in enumerate(parts) if a + 0.2 < t < b - 0.2), None)
    if k is None:
        return None
    a, b = parts[k]
    r = (t - a) / (b - a)

    def cut(text, code):
        ps = segments.pieces(text) if len(parts) > 1 else [text]
        if len(ps) != len(parts):
            return None
        x, y = lang.get(code).split(ps[k].strip(), [r, 1 - r])
        if not x.strip() or not y.strip():
            return None
        return "｜".join(ps[:k] + [x.strip(), y.strip()] + ps[k + 1:])

    orig = cut(cue["orig"]["text"], cue["orig"]["lang"])
    if orig is None:
        return None
    tr = {code: cut(v["text"], code) for code, v in cue.get("tr", {}).items() if v.get("text")}
    out = {"orig": orig, "tr": {k2: v for k2, v in tr.items() if v is not None},
           "parts": parts[:k] + [[a, round(t, 3)], [round(t, 3), b]] + parts[k + 1:]}
    for key, whole in SEG_KEYS.items():  # 分出来的两段沿用原来那段的设置
        lst = cue.get(key) if len(parts) > 1 else [cue.get(whole) if key == "parts_show" else None]
        if lst and len(lst) == len(parts) and any(x is not None for x in lst):
            out[key] = lst[:k] + [lst[k], lst[k]] + lst[k + 1:]
    return out


def piece_swap_fields(cue, i, j):
    """第 i 段和第 j 段（从 0 起）互换文字（原文、各译文，以及各段单独的类型 / 原文显示）。
    每段的时间位置不动：第 i 屏还是原来的时间，只是换成另一段的内容。返回字段修改；段号不对返回 None。"""
    from . import segments

    n = len(segments.pieces(cue["orig"]["text"]))
    if not (0 <= i < n and 0 <= j < n) or i == j:
        return None

    def swap(text):
        ps = segments.pieces(text)
        if len(ps) != n:
            return None
        ps[i], ps[j] = ps[j], ps[i]
        return "｜".join(p.strip() for p in ps)

    out = {"orig": swap(cue["orig"]["text"]),
           "tr": {code: t for code, v in cue.get("tr", {}).items() if v.get("text") and (t := swap(v["text"])) is not None}}
    for key in SEG_KEYS:
        lst = cue.get(key)
        if lst and len(lst) == n:
            lst = list(lst)
            lst[i], lst[j] = lst[j], lst[i]
            out[key] = lst
    return out


def piece_isolate_ops(cue, seg):
    """把第 seg 段（从 0 起）单独拆成一条：返回 (操作列表, 那一条的 id)。"""
    from . import segments

    n = len(segments.pieces(cue["orig"]["text"]))
    ks = [k for k in (seg, seg + 1) if 0 < k < n]
    ops, _ = piece_split_ops(cue, ks)
    cid = cue["id"]
    if len(ks) == 2:
        return ops, cid + "ab"
    if ks == [seg]:      # 最后一段：拆出的后半条
        return ops, cid + "b"
    if ks == [seg + 1]:  # 第一段：拆出的前半条
        return ops, cid + "a"
    return ops, cid


FIELD_LBL = {"orig": "原文", "tr": "译文", "start": "时间", "end": "时间", "parts": "分段时间", "type": "类型",
             "review": "审校状态", "delete": "删除", "rect": "位置", "near": "位置", "show_orig": "原文显示", "vertical": "排布方向",
             "align": "画面位置", "text_align": "文字对齐", "pos": "位置", "move_offset": "移动轨迹位置", "layout": "版式", "style_override": "单条样式",
             "speaker": "说话人", "song_ref": "关联歌曲",
             "parts_type": "分段类型", "parts_show": "分段原文显示", "parts_layout": "分段版式", "sources": "关联的来源"}
OP_LBL = {"split": "拆分", "merge": "合并", "insert": "插入"}
SRC_LBL = {"o": "画面字", "c": "字幕轨", "a": "语音"}  # 来源 id 的开头


def _insert_label(op):
    """插入的是哪种：没用上的画面字恢复成字幕 / 从时间轴上的一块来源新建 / 补录歌词 / 手动插入。"""
    if op.get("song_ref"):
        return "补录歌词"
    src = (op.get("sources") or [""])[0][:1]
    if not src:
        return OP_LBL["insert"]
    if src == "o" and not op.get("keep"):
        return "恢复画面字"
    return f"从{SRC_LBL.get(src, '来源')}新建字幕"


def describe_change(before, after, undone):
    """撤销 / 重做前后的修改记录比一比：改的是哪一条、改了什么，界面跳过去并提示。
    undone = True 表示这是撤销（after 是撤销后的状态）。返回 {"id": 跳到哪一条（可能没有）, "at": 时间（没有 id 时用）, "what": 说明}。"""
    b, a = normalize(before), normalize(after)
    ops_b, ops_a = b["ops"], a["ops"]
    short, long_ = (ops_a, ops_b) if len(ops_a) < len(ops_b) else (ops_b, ops_a)
    if len(short) != len(long_) and long_[:len(short)] == short:
        op = long_[len(short)]                      # 撤销 / 重做的是一个结构操作（拆分 / 合并 / 插入）
        gone = undone                              # 撤销 = 这个操作没了；重做 = 这个操作回来了
        kind = op.get("op")
        if kind == "split":
            cid = op["id"] if gone else op["id"] + "a"
        elif kind == "merge":
            cid = op["ids"][0]
        else:
            cid = None if gone else op.get("id")
        n = len(long_) - len(short)
        what = (_insert_label(op) if kind == "insert" else OP_LBL.get(kind, kind)) + (f"等 {n} 步" if n > 1 else "")
        return {"id": cid, "at": op.get("at") or op.get("start"), "what": what}
    changed = sorted(cid for cid in set(b["cues"]) | set(a["cues"]) if b["cues"].get(cid) != a["cues"].get(cid))
    if not changed:
        ov_b, ov_a = b.get("ocr_avoid") or {}, a.get("ocr_avoid") or {}
        ov_chg = [oid for oid in set(ov_b) | set(ov_a) if ov_b.get(oid) != ov_a.get(oid)]
        if ov_chg:
            what = f"画面字避让 {ov_chg[0]}" + (f"等 {len(ov_chg)} 处" if len(ov_chg) > 1 else "")
            return {"id": None, "at": None, "what": what, "oid": ov_chg[0]}
        zb = {z["id"]: z for z in (b.get("avoid_zones") or [])}
        za = {z["id"]: z for z in (a.get("avoid_zones") or [])}
        z_chg = [zid for zid in sorted(set(zb) | set(za)) if zb.get(zid) != za.get(zid)]
        if z_chg:
            zid = z_chg[0]
            ref = za.get(zid) or zb.get(zid)
            if zid in za and zid not in zb:
                act = "恢复避让区" if undone else "新增避让区"
            elif zid in zb and zid not in za:
                act = "删除避让区" if not undone else "新增避让区"
            else:
                act = "调整避让区"
            return {"id": None, "at": ref.get("start") if ref else None, "what": f"{act} {zid}"}
        return {"id": None, "at": None, "what": "修改"}
    cid = changed[0]
    old, new = b["cues"].get(cid, {}), a["cues"].get(cid, {})
    keys = [k for k in set(old) | set(new) if old.get(k) != new.get(k)]
    names = []
    for k in keys:
        lbl = FIELD_LBL.get(k, k)
        if lbl not in names:
            names.append(lbl)
    what = "、".join(names) or "修改"
    hi, lo = (b, a) if undone else (a, b)  # 并入之后 / 之前的状态
    hs, ls = hi["cues"].get(cid, {}).get("sources") or [], lo["cues"].get(cid, {}).get("sources")
    # 之前没改过来源（记录里没有原来的列表）：并入的那一块接在最后
    more = hs[-1:] if ls is None and "sources" in keys else [s for s in hs if s not in (ls or [])]
    if more and len(changed) == 1:  # 时间轴上把一块来源并入了这条（原文、时间、译文跟着改）
        what = f"并入{SRC_LBL.get(more[0][:1], '来源')} {more[0]}"
    if len(changed) > 1:
        what += f"（共 {len(changed)} 条）"
    deleted = new.get("delete") and not old.get("delete")
    return {"id": None if deleted else cid, "at": new.get("start", old.get("start")), "what": what}


def next_zone_id(edits):
    e = normalize(edits)
    used = {z.get("id") for z in (e.get("avoid_zones") or []) if z.get("id")}
    n = 1
    for zid in used:
        if isinstance(zid, str) and zid.startswith("z") and zid[1:].isdigit():
            n = max(n, int(zid[1:]) + 1)
    while f"z{n}" in used:
        n += 1
    return f"z{n}"


def next_insert_id(edits):
    e = normalize(edits)
    used = {op.get("id") for op in e["ops"] if op.get("id")} | set(e["cues"])
    n = 1
    for cid in used:
        if isinstance(cid, str) and cid.startswith("u") and cid[1:].isdigit():
            n = max(n, int(cid[1:]) + 1)
    while f"u{n}" in used:
        n += 1
    return f"u{n}"


# ---------------- 读写与历史 ----------------


class Store:
    def __init__(self, proj):
        self.path = proj / "edits.json"
        self.hist = proj / "edits_history.json"
        self._lock = _lock_for(self.path)

    def load(self):
        with self._lock:
            return normalize(load_json(self.path, {}))

    def save(self, new):
        """保存并把旧内容压进撤销栈。"""
        with self._lock:
            old = self.load()
            if old == new:
                return new
            h = load_json(self.hist, {"past": [], "future": []})
            h["past"] = (h["past"] + [old])[-HISTORY_MAX:]
            h["future"] = []
            save_json(self.hist, h)
            save_json(self.path, new)
            return new

    def write_quiet(self, new):
        """不进撤销栈地保存（记锚点、重新翻译后对编号这类程序自己做的整理）。"""
        with self._lock:
            save_json(self.path, new)

    def map_history(self, fn):
        """撤销 / 重做栈里的每一个状态都用 fn 整理一遍（重新翻译后编号变了，撤销回去也要是新的编号）。"""
        with self._lock:
            h = load_json(self.hist, {"past": [], "future": []})
            if h["past"] or h["future"]:
                save_json(self.hist, {k: [fn(normalize(x)) for x in h[k]] for k in ("past", "future")})

    def _move(self, src, dst):
        with self._lock:
            h = load_json(self.hist, {"past": [], "future": []})
            if not h[src]:
                return None
            cur = self.load()
            prev = h[src].pop()
            h[dst].append(cur)
            save_json(self.hist, h)
            save_json(self.path, prev)
            return prev

    def undo(self):
        return self._move("past", "future")

    def redo(self):
        return self._move("future", "past")

    def depth(self):
        with self._lock:
            h = load_json(self.hist, {"past": [], "future": []})
            return {"undo": len(h["past"]), "redo": len(h["future"])}

    # 便捷操作
    def set_fields(self, cid, body):
        with self._lock:
            e = self.load()
            cur = dict(e["cues"].get(cid, {}))
            for k, v in body.items():
                if k == "tr":
                    cur["tr"] = {**cur.get("tr", {}), **v}
                else:
                    cur[k] = v
            if any(k in body for k in ("start", "end", "parts")):
                cur.pop("_bulk_shifted", None)  # 用户手动改过时间：后续批量平移跳过此条
            e["cues"][cid] = cur
            return self.save(e)

    def set_each(self, bodies):
        """几条各改各的字段（重复句一致性检查：每条的新译文不一样），算一步撤销。bodies：{条目 id: 字段}。"""
        with self._lock:
            e = self.load()
            for cid, body in bodies.items():
                cur = dict(e["cues"].get(cid, {}))
                for k, v in body.items():
                    cur[k] = {**cur.get(k, {}), **v} if k == "tr" else v
                e["cues"][cid] = cur
            return self.save(e)

    def set_many(self, cids, body):
        """几条一起改同样的字段（播放看过的一批自动标成已审），算一步撤销。"""
        with self._lock:
            e = self.load()
            for cid in cids:
                e["cues"][cid] = {**e["cues"].get(cid, {}), **body}
            return self.save(e)

    def set_ocr_avoid(self, oid, value):
        """设置单个画面字的避让覆写：True=强制避让，False=强制忽略，None=恢复自动。"""
        with self._lock:
            e = self.load()
            ov = dict(e.get("ocr_avoid") or {})
            if value is None:
                ov.pop(oid, None)
            else:
                ov[oid] = bool(value)
            if ov:
                e["ocr_avoid"] = ov
            else:
                e.pop("ocr_avoid", None)
            return self.save(e)

    def add_avoid_zone(self, start, end, rect, label=""):
        """新增一个手动避让区（地图、角落图例等），返回 (zone, edits)。"""
        r = _clean_rect(rect)
        if not r:
            raise ValueError("避让区矩形范围无效")
        s0, s1 = round(max(0.0, float(start)), 3), round(max(0.0, float(end)), 3)
        if s1 <= s0:
            raise ValueError("避让区结束时间必须大于开始时间")
        with self._lock:
            e = self.load()
            zid = next_zone_id(e)
            zone = {"id": zid, "start": s0, "end": s1, "rect": r}
            lbl = str(label or "").strip()
            if lbl:
                zone["label"] = lbl
            zones = _clean_avoid_zones(list(e.get("avoid_zones") or []) + [zone])
            e["avoid_zones"] = zones
            return zone, self.save(e)

    def update_avoid_zone(self, zid, body):
        """更新手动避让区的时间、位置或备注，返回 (zone_or_None, edits)。"""
        with self._lock:
            e = self.load()
            zones = list(e.get("avoid_zones") or [])
            idx = next((i for i, z in enumerate(zones) if z.get("id") == zid), None)
            if idx is None:
                return None, e
            cur = dict(zones[idx])
            if "start" in body and body["start"] is not None:
                cur["start"] = round(max(0.0, float(body["start"])), 3)
            if "end" in body and body["end"] is not None:
                cur["end"] = round(max(0.0, float(body["end"])), 3)
            if cur["end"] <= cur["start"]:
                raise ValueError("避让区结束时间必须大于开始时间")
            if "rect" in body and body["rect"] is not None:
                r = _clean_rect(body["rect"])
                if not r:
                    raise ValueError("避让区矩形范围无效")
                cur["rect"] = r
            if "label" in body:
                lbl = str(body["label"] or "").strip()
                if lbl:
                    cur["label"] = lbl
                else:
                    cur.pop("label", None)
            zones[idx] = cur
            e["avoid_zones"] = _clean_avoid_zones(zones)
            saved = self.save(e)
            updated = next((z for z in (saved.get("avoid_zones") or []) if z.get("id") == zid), cur)
            return updated, saved

    def delete_avoid_zone(self, zid):
        """删除手动避让区，返回 (deleted_bool, edits)。"""
        with self._lock:
            e = self.load()
            zones = [z for z in (e.get("avoid_zones") or []) if z.get("id") != zid]
            if len(zones) == len(e.get("avoid_zones") or []):
                return False, e
            if zones:
                e["avoid_zones"] = zones
            else:
                e.pop("avoid_zones", None)
            return True, self.save(e)

    def add_op(self, op):
        with self._lock:
            e = self.load()
            e["ops"].append(op)
            return self.save(e)

    def add_merge_op(self, cues, ids):
        """将任意 2 条及以上字幕合并为一条整块（支持跨行多选）：
        同步更新首条已有字段覆写与外接并集框 rect，避免合并前对首条做过的单条修改在二次 _fields 时反盖合并结果，
        且确保重注音 info_geometry 完整保留用户手工合并的跨区域并集框。返回合并后的目标 cue id。"""
        id_set = {str(x) for x in (ids or []) if x}
        order_map = {c["id"]: idx for idx, c in enumerate(cues)}
        group = [c for c in cues if c["id"] in id_set]
        if len(group) < 2:
            raise ValueError("至少需要选择 2 条字幕才能合并")
        group.sort(key=lambda c: _merge_sort_key(c, order_map))
        sorted_ids = [c["id"] for c in group]
        merged_list = _merge(cues, {"ids": sorted_ids})
        head = next(c for c in merged_list if c["id"] == sorted_ids[0])
        rects = [c["rect"] for c in group if isinstance(c.get("rect"), (list, tuple)) and len(c["rect"]) == 4]
        with self._lock:
            e = self.load()
            e["ops"].append({"op": "merge", "ids": sorted_ids})
            cur = dict(e["cues"].get(head["id"]) or {})
            for k in ("parts", "pos", "move_offset", "near", *SEG_KEYS):
                cur.pop(k, None)
            if "orig" in cur:
                cur["orig"] = head["orig"]["text"]
            if "tr" in cur:
                cur["tr"] = {k: v["text"] for k, v in (head.get("tr") or {}).items()}
            if "start" in cur:
                cur["start"] = head["start"]
            if "end" in cur:
                cur["end"] = head["end"]
            if "sources" in cur:
                cur["sources"] = head["sources"]
            if len(rects) >= 2:
                cur["rect"] = head["rect"]
            if cur:
                e["cues"][head["id"]] = cur
            else:
                e["cues"].pop(head["id"], None)
            self.save(e)
            return head["id"]

    def add_insert_op(self, op):
        """在锁内分配唯一 insert id 并原子写入，避免并发新建（如等待大模型翻译期间连续点击）撞号或覆盖。"""
        return self.add_insert_ops([op])[0]

    def add_insert_ops(self, ops):
        """批量分配连续唯一 insert id 并作为单步操作原子写入（Ctrl+Z 一次全部撤销）。"""
        if not ops:
            return []
        with self._lock:
            e = self.load()
            nids = []
            for op in ops:
                nid = next_insert_id(e)
                entry = dict(op, op="insert", id=nid)
                e["ops"].append(entry)
                nids.append(nid)
            self.save(e)
            return nids
