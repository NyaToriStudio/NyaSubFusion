"""术语核对：重叠术语按最长匹配；模型可以拒绝；改完复查；改动记进 auto_edits。"""
from types import SimpleNamespace

from nyasub import lang
from nyasub.llm.translate import enforce_terms, recall, term_breaks, term_misses

TERMS = [{"src": "つぐら", "tr": "稻草笼"}, {"src": "猫つぐら", "tr": "稻草猫窝"}, {"src": "大根つぐら", "tr": "萝卜草笼"}]
CFG = SimpleNamespace(project=SimpleNamespace(context=""))


def _c(i, orig, tr, t=0):
    return {"id": f"q{i}", "start": t, "end": t + 2, "type": "narration", "flags": [],
            "orig": {"lang": "ja", "text": orig}, "tr": {"zh-Hans": {"text": tr}}}


def test_overlapping_terms_use_longest_match():
    """「猫つぐら」里的「つぐら」被长术语盖住，不再单独要求“稻草笼”（以前两个要求互相矛盾，越改越错）。"""
    cues = [_c(1, "猫つぐら", "稻草猫窝"), _c(2, "大根つぐら", "萝卜草笼"),
            _c(3, "猫つぐらと つぐら", "稻草猫窝和草编筐"),  # 单独出现的「つぐら」仍然要查
            _c(4, "猫つぐら", "猫稻草笼")]
    assert term_misses(cues, TERMS, "zh-Hans") == [(2, [("つぐら", "稻草笼")]), (3, [("猫つぐら", "稻草猫窝")])]


def test_term_breaks_detects_new_misses():
    c = _c(1, "猫つぐらを作る", "编稻草猫窝")
    assert term_breaks(c, "编稻草猫窝", "编猫笼子", TERMS, "zh-Hans") == ["猫つぐら"]
    assert term_breaks(c, "编稻草猫窝", "在编稻草猫窝", TERMS, "zh-Hans") == []


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def chat_json(self, system, user):
        self.prompts.append((system, user))
        return self.answer


def test_enforce_terms_refuse_verify_and_record():
    cues = [_c(1, "前のこと", "之前的事", 0), _c(2, "猫つぐらだ", "是猫笼子", 10), _c(3, "大根つぐら", "萝卜笼", 20),
            _c(4, "猫つぐらかな", "是猫窝吗", 30)]
    llm = FakeLLM({"items": [
        {"id": "q2", "ok": True, "tr": "是稻草猫窝", "reason": "指猫窝"},
        {"id": "q3", "ok": False, "reason": "这里说的是别的东西"},
        {"id": "q4", "ok": True, "tr": "是猫窝吗"}]})  # 改了等于没改：复查不通过
    enforce_terms(llm, cues, TERMS, lang.get("ja"), "zh-Hans", CFG)
    system, user = llm.prompts[0]
    assert "ok 为 false" in system and "前文" in user and "指定译名：猫つぐら → 稻草猫窝" in user
    a, b, d = cues[1], cues[2], cues[3]
    assert a["tr"]["zh-Hans"]["text"] == "是稻草猫窝" and "term_fixed" in a["flags"]
    assert a["auto_edits"][0] | {} == {**a["auto_edits"][0], "kind": "terms", "applied": True, "before": "是猫笼子"}
    assert b["tr"]["zh-Hans"]["text"] == "萝卜笼" and "term_check" in b["flags"]
    assert b["auto_edits"][0]["applied"] is False and "别的东西" in b["auto_edits"][0]["reason"]
    assert d["tr"]["zh-Hans"]["text"] == "是猫窝吗" and d["auto_edits"][0]["applied"] is False


def test_recall_short_exact_repeats():
    """译文记忆不再跳过短句：「ほ〜い」前面译过就给参考；只差标点的译法算一种。"""
    done = [_c(1, "ほ〜い｡", "法——", 0), _c(2, "この声は 仏法の｢法｣｡", "这喊声 是佛法的“法”", 3),
            _c(3, "ほ〜い｡", "法——！", 6)]
    mem = recall([{"id": "x", "text": "ほ〜い｡"}], done, "zh-Hans")
    assert [(m[0], m[3]) for m in mem] == [("x", "法——")]
    assert mem[0][5] == "この声は 仏法の｢法｣｡"
