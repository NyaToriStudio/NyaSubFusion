"""机器改动记录（auto_edits）：歌词库替换、重复句一致性检查、术语核对、清残留假名……统一记在字幕条目上。

每条记录：{"kind", "field", "before", "after", "applied", "reason", "refs", "state"}
- kind：song（歌词库替换原文）/ unify（重复句一致性检查）/ terms（术语核对）/ leftover（清残留假名）
- field：orig 或 tr.<语言代码>
- applied：True = 已经改了（before 是改之前的文字，可一键恢复）；False = 只是建议（after 是建议的写法，可一键采用）
- state：open（待处理）/ kept（看过、保留现状）/ ignored（看过、不采纳）
界面上统一显示：仍是 open 且没有被处理掉（已改的还没恢复、建议的还没采用）时提示。
"""

FLAG = {"song": "song_sub_diff", "unify": "unified", "terms": "term_fixed", "leftover": "leftover_fixed", "ocr": "ocr_fixed"}
SUGGEST_FLAG = {"terms": "term_check", "unify": "unify_check", "ocr": "ocr_check"}


def get_text(cue, field):
    if field == "orig":
        return (cue.get("orig") or {}).get("text") or ""
    if field.startswith("tr."):
        return ((cue.get("tr") or {}).get(field[3:]) or {}).get("text") or ""
    return ""


def record(cue, kind, field, before, after, applied=True, reason="", refs=()):
    """记一笔：同一 kind + field 只留一条（多次改动时 before 保留最早的那次），并加上对应的 flag。"""
    lst = cue.setdefault("auto_edits", [])
    e = next((x for x in lst if x.get("kind") == kind and x.get("field") == field), None)
    if e is None:
        e = {"kind": kind, "field": field, "before": before}
        lst.append(e)
    elif not applied and e.get("applied"):
        return e  # 已经实际改过的记录不被后来的“建议”覆盖
    e.update(after=after, applied=bool(applied), reason=reason or e.get("reason", ""),
             refs=[r for r in refs if r] or e.get("refs", []), state="open")
    flag = (FLAG if applied else SUGGEST_FLAG).get(kind)
    flags = cue.setdefault("flags", [])
    if flag and flag not in flags:
        flags.append(flag)
    return e


def drop(cue, kind, field=None):
    """去掉某类记录（歌词替换后又没差异了）及其 flag。"""
    lst = cue.get("auto_edits") or []
    keep = [x for x in lst if not (x.get("kind") == kind and (field is None or x.get("field") == field))]
    if len(keep) != len(lst):
        if keep:
            cue["auto_edits"] = keep
        else:
            cue.pop("auto_edits", None)
    if not any(x.get("kind") == kind for x in keep):
        for flag in (FLAG.get(kind), SUGGEST_FLAG.get(kind)):
            if flag and flag in (cue.get("flags") or []):
                cue["flags"].remove(flag)


def settled(cue, kinds):
    """这条在这些 kind 上已经被人看过（保留 / 不采纳）：自动步骤不再改它。"""
    return any(x.get("kind") in kinds and x.get("state") in ("kept", "ignored") for x in cue.get("auto_edits") or [])
