"""重复句一致性检查：先找原文相同 / 相近的组（不用大模型），再由大模型逐组判断要不要统一。"""
from nyasub import lang
from nyasub.llm.consistency import similar_groups, unify


def _c(i, start, orig, tr):
    return {"id": f"q{i}", "start": start, "end": start + 2, "type": "info", "flags": [],
            "orig": {"lang": "ja", "text": orig}, "tr": {"zh-Hans": {"text": tr}}}


CUES = [_c(1, 120, "冬を食べる｜あの手この手の物語", "冬日滋味｜巧思百态"),
        _c(2, 680, "冬を食べるワニ", "品味冬天 鲨鱼"),
        _c(3, 1019, "冬を食べる\n雪納豆", "品味冬日\n雪纳豆"),
        _c(4, 1972, "冬を食べる", "品尝冬日"),
        _c(5, 158, "（鳴き声）", "（鸭鸣）"),
        _c(6, 353, "（鳴き声）", "（鸟鸣声）"),
        _c(7, 650, "（笑い声）", "（笑声）"),
        _c(8, 1451, "おぉ〜！　何十年ぶりだ\n（笑い声）", "哦！几十年没吃到了\n（笑声）"),
        _c(9, 1100, "でも一美さんは　西和賀で生きることにこだわり続けました。", "但一美始终坚持要在西和贺生活"),
        _c(10, 1040, "一美さん", "一美"),
        _c(11, 3000, "うん。", "嗯"), _c(12, 3100, "うん！", "嗯！"),
        _c(13, 3200, "ほ〜い｡", "法——"), _c(14, 3300, "ほ〜い｡", "噢——")]


def test_groups_found_without_chaining():
    groups = [{CUES[i]["id"] for i in g} for g in similar_groups(CUES, "zh-Hans")]
    assert {"q1", "q2", "q3", "q4"} in groups              # 标题卡（包含关系、多行的一行也算）
    assert {"q5", "q6"} in groups                          # 同样的音效：交给大模型判断
    assert not any("q7" in g or "q8" in g for g in groups)  # 长的那条译文里包含同样的译法：算一致
    assert not any("q9" in g for g in groups)              # 只是提到同一个名字的长句：不算
    assert {"q13", "q14"} in groups                        # 短句也找（不再按字数跳过），交给模型判断
    assert not any("q11" in g for g in groups)             # 译文只差标点（嗯 / 嗯！）：算一致


def test_short_fragments_do_not_match_by_containment():
    """包含匹配要求片段不太短：「はい」不会因为被「はいそう」包含就和它成组。"""
    cues = [_c(1, 0, "はい", "好的"), _c(2, 10, "はいそう", "对，就是")]
    assert similar_groups(cues, "zh-Hans") == []


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def chat_json(self, system, user):
        self.prompts.append(user)
        return self.answer


def test_unify_applies_only_groups_judged_same():
    cues = [dict(c, flags=[]) for c in CUES]
    order = [{c["id"] for c in [cues[i] for i in g]} for g in similar_groups(cues, "zh-Hans")]
    n_title, n_bird = order.index({"q1", "q2", "q3", "q4"}) + 1, order.index({"q5", "q6"}) + 1
    llm = FakeLLM({"groups": [
        {"g": n_title, "same": True, "reason": "同一个系列标题",
         "items": [{"id": "q1", "tr": "品尝冬日｜巧思百态"}, {"id": "q2", "tr": "品尝冬日 鲨鱼"},
                   {"id": "q3", "tr": "品尝冬日 / 雪纳豆"}, {"id": "q4", "tr": "品尝冬日｜x"}]},  # 换行写成“ / ”的换回来；分段数不对的不用
        {"g": n_bird, "same": False, "reason": "不同段落的不同鸟", "items": [{"id": "q6", "tr": "（鸭鸣）"}]}]})
    report = unify(llm, cues, lang.get("ja"), lang.get("zh-Hans"), "zh-Hans", batch=20)
    by = {c["id"]: c for c in cues}
    assert by["q1"]["tr"]["zh-Hans"]["text"] == "品尝冬日｜巧思百态" and "unified" in by["q1"]["flags"]
    assert by["q2"]["tr"]["zh-Hans"]["text"] == "品尝冬日 鲨鱼"
    assert by["q3"]["tr"]["zh-Hans"]["text"] == "品尝冬日\n雪纳豆"
    assert by["q4"]["tr"]["zh-Hans"]["text"] == "品尝冬日"                # 段数不对：保持原样
    assert by["q6"]["tr"]["zh-Hans"]["text"] == "（鸟鸣声）" and not by["q6"]["flags"]  # 判断不统一：不动
    # 改动记进 auto_edits：改之前的译文、理由、参照条目
    e = by["q1"]["auto_edits"][0]
    assert e["kind"] == "unify" and e["applied"] and e["before"] == "冬日滋味｜巧思百态" and e["reason"] == "同一个系列标题"
    assert set(e["refs"]) == {"q2", "q3", "q4"}
    assert "前文" in llm.prompts[0] and "后文" in llm.prompts[0]
    assert sum(len(r["changed"]) for r in report) == 3


def test_unify_keeps_terms_and_skips_settled():
    """改动会破坏术语表的不采用（记成建议）；看过点了“保留”的条目不再改。"""
    cues = [_c(1, 0, "猫つぐらを作る", "编稻草猫窝"), _c(2, 100, "猫つぐらを作る", "编猫笼子"),
            _c(3, 200, "ほ〜い｡", "法——"), _c(4, 300, "ほ〜い｡", "噢——")]
    cues[3]["auto_edits"] = [{"kind": "unify", "field": "tr.zh-Hans", "before": "噢——", "applied": True, "state": "kept"}]
    terms = [{"src": "猫つぐら", "tr": "稻草猫窝"}]
    order = [{cues[i]["id"] for i in g} for g in similar_groups(cues, "zh-Hans")]
    g_cat, g_hoi = order.index({"q1", "q2"}) + 1, order.index({"q3", "q4"}) + 1
    llm = FakeLLM({"groups": [{"g": g_cat, "same": True, "reason": "同一件事", "items": [{"id": "q1", "tr": "编猫笼子"}]},
                              {"g": g_hoi, "same": True, "reason": "同一句", "items": [{"id": "q4", "tr": "法——"}]}]})
    unify(llm, cues, lang.get("ja"), lang.get("zh-Hans"), "zh-Hans", terms=terms)
    assert cues[0]["tr"]["zh-Hans"]["text"] == "编稻草猫窝"
    assert cues[0]["auto_edits"][0]["applied"] is False and "破坏术语" in cues[0]["auto_edits"][0]["reason"]
    assert cues[3]["tr"]["zh-Hans"]["text"] == "噢——"
    assert "稻草猫窝" in llm.prompts[0]  # 本组出现的术语给模型看


def test_group_order_same_in_every_process():
    """分组顺序不随进程变（集合的顺序跟着 PYTHONHASHSEED 变）：顺序一变，请求就和缓存对不上。"""
    import subprocess
    import sys

    code = ("from tests.test_consistency import _c; from nyasub.llm.consistency import similar_groups; "
            "cues = [_c(i * 2 + k, i * 100 + k * 10, w, w + str(k)) "
            "for i, w in enumerate(['（鳴き声）', '（笑い声）', '（拍手）ー', '（波の音）', '（風の音）', '（鈴の音）']) for k in (0, 1)]; "
            "print(similar_groups(cues, 'zh-Hans'))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**__import__("os").environ, "PYTHONHASHSEED": str(seed)}).stdout for seed in (1, 2, 3, 4)}
    assert len(outs) == 1


def test_consistency_system_prompt_guards_against_minor_register_diffs():
    from nyasub.llm.consistency import _system

    sys_prompt = _system(lang.get("ja"), lang.get("en"), "Summary")
    assert "实质差异" in sys_prompt and "语体差异" in sys_prompt and "不要为了字面完全一致而机械删改" in sys_prompt
