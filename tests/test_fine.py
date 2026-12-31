"""整理只出原文、翻译只翻一次：普通翻译，或者分组按顺序翻（人物表 → 分组 → 一组一组翻）；思考程度只用在翻译那一次。"""
import json
import re

from nyasub import cli
from nyasub.llm import client, fine

from . import fakellm

_LINE = re.compile(r"^\[(q\d+)\] \d\d:\d\d \S+?：(.*)$", re.M)


def _cues(n):
    return [{"id": f"q{i}", "start": i * 2.0, "end": i * 2 + 1.5, "type": "dialogue",
             "orig": {"lang": "ja", "text": f"原文{i}"}, "tr": {"zh-Hans": {"text": f"旧{i}"}}} for i in range(1, n + 1)]


def test_groups_fill_gaps_trim_overlap_and_split_big_ones():
    cues = _cues(30)
    res = {"groups": [{"from": "q1", "to": "q3", "topic": "开头"},
                      {"from": "q6", "to": "q8"},                   # q4–q5 漏了：补成一组
                      {"from": "q7", "to": "q9"},                   # 和上一组重叠：从 q9 开始
                      {"from": "q10", "to": "q27", "topic": "长"},  # 18 条：平均拆成两份 9 条
                      {"from": "q99", "to": "q100"}]}               # 对不上的忽略；q28–q30 补成一组
    got = [(cues[a]["id"], cues[b]["id"], t) for a, b, t in fine.make_groups(res, cues)]
    assert got == [("q1", "q3", "开头"), ("q4", "q5", ""), ("q6", "q8", ""), ("q9", "q9", ""),
                   ("q10", "q18", "长"), ("q19", "q27", "长"), ("q28", "q30", "")]


def test_cast_terms_join_all_names_and_skip_one_letter_names():
    cast = [{"names": [{"src": "ミルク", "tr": "牛奶"}, {"src": "ミーちゃん", "tr": "牛奶"}, {"src": "ミ", "tr": "牛"}],
             "kind": "动物", "who": "敏子的猫"}]
    terms = fine.cast_terms(cast)
    assert [(t["src"], t["tr"]) for t in terms] == [("ミルク", "牛奶"), ("ミーちゃん", "牛奶")]
    assert "也叫 ミーちゃん" in terms[0]["note"] and terms[0]["type"] == "人名"


def test_prompt_has_context_memory_and_only_relevant_cast():
    cues = _cues(12)
    cues[2]["orig"]["text"] = "ミルクー"
    cues[9]["orig"]["text"] = "原文1"  # 和前面的 q1 一样：给前面的译法
    cast = [{"names": [{"src": "ミルク", "tr": "牛奶"}], "kind": "动物", "who": "猫"},
            {"names": [{"src": "真兵", "tr": "真兵"}], "kind": "人", "who": "图书馆主人"}]
    p = fine.group_prompt(cues, 8, 10, "找猫", "zh-Hans", "概要", [], cast)
    assert "## 这一组（找猫）" in p and "[q9] 00:18-00:19 对话：原文9" in p and "[q12]" not in p
    assert "原文8 → 旧8" in p              # 前文带已经翻好的译文
    assert "00:24 原文12" in p             # 后文只有原文
    assert "前面 00:02：原文1 → 旧1" in p   # 译文记忆
    assert "ミルク→牛奶" in p and "真兵" not in p


def _responder(seen, merge=False):
    def call(self, system, user, images=None):
        seen.append((system, self.effort, bool(images)))
        if "整理出登场的人和动物" in system:
            return {"characters": [{"names": [{"src": "深浦町", "tr": "深浦镇"}, {"src": "ミルク", "tr": "牛奶"}],
                                    "kind": "人", "who": "测试"}]}
        if "分组，翻译时一组一起翻" in system:
            ids = [m[0] for m in _LINE.findall(user)]
            return {"groups": [{"from": ids[0], "to": ids[-1], "topic": "全部"}]}
        if "每次给你一组连续的字幕" in system:
            items = _GROUP_LINE.findall(user.split("## 这一组")[1].split("## 后文")[0])
            out = [{"ids": [i], "tr": "精:" + t.replace(" / ", "\n")} for i, t in items]
            if merge and len(out) >= 2:  # 前两条合成一条翻
                out[:2] = [{"ids": [items[0][0], items[1][0]], "tr": "精:合一"}]
            return {"items": out}
        if "还没有翻译的" in system:  # 补翻
            return {"items": [{"id": i, "tr": "补:" + t} for i, t in _MISSING_LINE.findall(user)]}
        return fakellm.respond(system, user)
    return call


_MISSING_LINE = re.compile(r"^\[(q\d+)\] \S+ (.*)$", re.M)
_GROUP_LINE = re.compile(r"^\[(q\d+)\] [\d:]+-[\d:]+ \S+?：(.*)$", re.M)
_GROUP = "每次给你一组连续的字幕"


def test_organize_has_no_translation_and_translate_runs_once(sample, api_config, monkeypatch):
    """整理只出原文；翻译只翻一次：普通翻译时思考程度用在翻译的分段请求上，整理、术语表都不设。"""
    fakellm.install(monkeypatch)
    seen = []
    monkeypatch.setattr(client.LLM, "_call", _responder(seen))
    cfg = api_config.with_name("effort.toml")
    cfg.write_text(api_config.read_text(encoding="utf-8") + 'reasoning_effort = "high"\n', encoding="utf-8")
    assert cli.main(["run", str(sample), "--no-asr", "--no-ocr", "--config", str(cfg)]) == 0
    stages = sample.with_name("sample.nyasub") / "stages"
    organized = json.loads((stages / "organize.json").read_text(encoding="utf-8"))
    assert organized["cues"] and all(not c["tr"] for c in organized["cues"])
    organize_calls = [s for s, _, _ in seen if "不翻译" in s]
    translate_calls = [(s, e, img) for s, e, img in seen if '"items": [{"ids"' in s]
    assert organize_calls and translate_calls and not any("译文" in s.split("输出 JSON")[1][:80] for s in organize_calls)
    assert {e for _, e, _ in translate_calls} == {"high"}
    assert {e for s, e, _ in seen if '"items": [{"ids"' not in s} == {""}
    # 参考画面开启时：翻译附逐条关键帧，整理附 3×3 缩略画面拼图（数量远少于逐条截图）
    assert any(img for _, _, img in translate_calls) and any(img for s, _, img in seen if "不翻译" in s)
    data = json.loads((stages / "translate.json").read_text(encoding="utf-8"))
    assert all(c["tr"]["zh-Hans"]["text"].startswith("译:") for c in data["cues"])


def test_pipeline_grouped_translates_once_with_effort_only_there(sample, api_config, monkeypatch):
    fakellm.install(monkeypatch)
    seen = []
    monkeypatch.setattr(client.LLM, "_call", _responder(seen, merge=True))
    cfg = api_config.with_name("fine.toml")
    cfg.write_text(api_config.read_text(encoding="utf-8") + 'grouped = true\nreasoning_effort = "high"\n', encoding="utf-8")
    assert cli.main(["run", str(sample), "--no-asr", "--no-ocr", "--config", str(cfg)]) == 0

    stages = sample.with_name("sample.nyasub") / "stages"
    data = json.loads((stages / "translate.json").read_text(encoding="utf-8"))
    organized = json.loads((stages / "organize.json").read_text(encoding="utf-8"))
    texts = [c["tr"]["zh-Hans"]["text"] for c in data["cues"]]
    # 模型想把前两条合成一条，但两条隔了 7 秒（不是同一句话被拆开）：不合，这两条之后逐条补翻；其余照分组翻的译文
    assert len(data["cues"]) == len(organized["cues"])
    assert texts[0].startswith("补:") and texts[1].startswith("补:") and all(t.startswith("精:") for t in texts[2:])
    assert not data["cues"][0]["flags"]
    # 普通翻译没有跑：分组翻代替它
    assert not any('"items": [{"ids"' in s and _GROUP not in s for s, _, _ in seen)
    # 人物表的译名排在这一集自动收的术语前面
    assert next(t for t in data["glossary"]["terms"] if t["src"] == "深浦町")["tr"] == "深浦镇"
    assert data["glossary"]["cast"][0]["who"] == "测试"
    # 思考程度只用在分组翻那几次请求；整理、人物表、分组都不设
    assert {e for s, e, _ in seen if _GROUP in s} == {"high"}
    assert {e for s, e, _ in seen if _GROUP not in s} == {""}
    assert any(img for s, _, img in seen if _GROUP in s)


def test_merge_only_adjacent_speech_close_in_time():
    from nyasub.llm.translate import apply_translation

    def cue(i, start, typ="dialogue"):
        return {"id": f"q{i}", "start": start, "end": start + 1.5, "type": typ, "sources": [f"c{i}"], "flags": [],
                "orig": {"lang": "ja", "text": f"原{i}"}, "tr": {}}

    chunk = [cue(1, 0), cue(2, 2), cue(3, 4, "info"), cue(4, 6), cue(5, 20), cue(6, 22)]
    res = {"items": [{"ids": ["q1", "q2"], "tr": "一二｜合"},    # 相邻的两句对话：合
                     {"ids": ["q3", "q4"], "tr": "说明和对话"},  # 说明不能和台词合：当没翻到
                     {"ids": ["q4", "q5"], "tr": "隔太久"},      # 间隔 12.5 秒：不合
                     {"id": "q5", "tr": "五"},                 # 旧写法 id 也认
                     {"ids": ["q6", "q6"], "tr": "重复"}]}
    out, missing = apply_translation(chunk, res, "zh-Hans")
    assert [(c["orig"]["text"], c["tr"]["zh-Hans"]["text"]) for c in out] == [("原1｜原2", "一二｜合"), ("原5", "五")]
    assert out[0]["start"] == 0 and out[0]["end"] == 3.5 and out[0]["sources"] == ["c1", "c2"]
    assert [c["id"] for c in missing] == ["q3", "q4", "q6"]


def test_effort_dropped_when_api_rejects_it(monkeypatch):
    from nyasub.core import config as config_mod

    monkeypatch.setenv("NYASUB_TEST_KEY", "x")
    cfg = config_mod.Config.model_validate({"llm": {"model": "m", "api_key_env": "NYASUB_TEST_KEY", "max_retries": 2}})
    llm = client.LLM(cfg, effort="xhigh")
    sent = []

    class Err(Exception):
        status_code = 400

    class Resp:
        choices = [type("C", (), {"message": type("M", (), {"content": '{"ok": 1}'})()})()]

    def create(**kw):
        sent.append(kw.get("reasoning_effort"))
        if kw.get("reasoning_effort"):
            raise Err("Unsupported value: 'reasoning_effort' does not support 'xhigh'")
        return Resp()

    monkeypatch.setattr(llm.client.chat.completions, "create", create)
    assert llm._call("s", "u", None) == {"ok": 1}
    assert sent == ["xhigh", None] and llm.effort == ""


def test_turning_fine_on_keeps_organize_and_redoes_translate(sample, api_config, monkeypatch):
    """精翻（分组翻 + 思考 high）开 / 关只影响翻译：整理不用重做，只花翻译那部分。"""
    fakellm.install(monkeypatch)
    seen = []
    monkeypatch.setattr(client.LLM, "_call", _responder(seen))
    stages = sample.with_name("sample.nyasub") / "stages"
    assert cli.main(["run", str(sample), "--no-asr", "--no-ocr", "--config", str(api_config)]) == 0
    org = (stages / "organize.fp").read_text(encoding="utf-8")
    tr = (stages / "translate.fp").read_text(encoding="utf-8")
    fine_cfg = api_config.with_name("fine.toml")
    fine_cfg.write_text(api_config.read_text(encoding="utf-8") + 'grouped = true\nreasoning_effort = "high"\n', encoding="utf-8")
    seen.clear()
    assert cli.main(["run", str(sample), "--no-asr", "--no-ocr", "--config", str(fine_cfg)]) == 0
    assert (stages / "organize.fp").read_text(encoding="utf-8") == org
    assert (stages / "translate.fp").read_text(encoding="utf-8") != tr
    assert seen and all("术语整理" not in s and "不翻译" not in s for s, _, _ in seen)
    # 关掉：整理照旧，翻译回到原来的结果
    assert cli.main(["run", str(sample), "--no-asr", "--no-ocr", "--config", str(api_config)]) == 0
    assert (stages / "organize.fp").read_text(encoding="utf-8") == org
    assert json.loads((stages / "translate.fp").read_text(encoding="utf-8"))["out"] == json.loads(tr)["out"]


def test_glossary_and_term_misses_ignore_cjk_whitespace_differences():
    """术语表里的全角空格、多空格或单条内换行，不影响分组翻译和统一译名的匹配；纯英文词间空格仍保留。"""
    from nyasub.llm.translate import term_misses

    cues = _cues(4)
    cues[0]["orig"]["text"] = "風の中に\n土のにおいに\nもういちど 日本を見つける。"
    cues[0]["tr"]["zh-Hans"]["text"] = "在风中\n在泥土的气息里\n重新发现日本"
    cues[1]["orig"]["text"] = "私を\n見つける。"
    cues[1]["tr"]["zh-Hans"]["text"] = "找到自己"
    cues[2]["orig"]["text"] = "china"
    cues[2]["tr"]["zh-Hans"]["text"] = "中国"
    cues[3]["orig"]["text"] = "New\nYork"
    cues[3]["tr"]["zh-Hans"]["text"] = "纽约市"
    terms = [
        {"src": "もういちど　日本を見つける", "tr": "再次发现日本"},
        {"src": "私を見つける", "tr": "发现自己"},
        {"src": "in a", "tr": "在里面"},
        {"src": "New  York", "tr": "纽约"},
    ]
    p = fine.group_prompt(cues, 0, 3, "开场", "zh-Hans", "概要", terms, [])
    assert "もういちど　日本を見つける → 再次发现日本" in p
    assert "私を見つける → 发现自己" in p
    assert "New  York → 纽约" in p
    assert "in a → 在里面" not in p
    # 跨两条相邻字幕不拼成一条误命中
    split_cues = _cues(2)
    split_cues[0]["orig"]["text"] = "私を"
    split_cues[1]["orig"]["text"] = "見つける。"
    p2 = fine.group_prompt(split_cues, 0, 1, "", "zh-Hans", "", [{"src": "私を見つける", "tr": "发现自己"}], [])
    assert "私を見つける → 发现自己" not in p2
    # 统一译名兜底也能检出漏用
    assert term_misses(cues, terms, "zh-Hans") == [
        (0, [("もういちど　日本を見つける", "再次发现日本")]),
        (1, [("私を見つける", "发现自己")]),
    ]


def test_source_only_organize_glossary_fuses_with_dynamic_fine_new_terms_and_localizes_summary(tmp_path):
    """议题 1 回归：organize 仅提取源语言正字与读音（不出 tr），精翻按组动态学习 new_terms 融合读音并供后组沿用，定稿后再转写展示概要。"""
    from nyasub import lang
    from nyasub.core import config as config_mod
    from nyasub.core import glossary as gl_mod
    from nyasub.llm import prompts
    from nyasub.llm import translate as tr_mod

    ja = lang.get("ja")
    zh = lang.get("zh-Hans")
    cast_sys = fine.cast_system(ja, zh)
    assert "不要另起名字" not in cast_sys
    assert "小健 / 阿健" in cast_sys

    # 1. organize 预扫仅保留源语言 src + reading，即使返回了 tr 也不在整理阶段锁定
    cfg = config_mod.Config()
    cfg.project.source = "ja"
    cfg.project.targets = ["zh-Hans"]
    cfg.project.content_kind = "documentary"

    class FakeOrgLLM:
        def __init__(self):
            self.prompts = []

        def chat_json(self, system, user, images=None):
            self.prompts.append((system, user))
            if "源语言术语整理助手" in system:
                return {
                    "summary": "本回は仙台箪笥とイグネの歴史を紹介する。",
                    "style_profile": "人文历史纪实，正式考据解说结合当地匠人方言访谈",
                    "terms": [
                        {"src": "仙台箪笥", "reading": "せんだいだんす", "tr": "仙台衣柜", "type": "物品"},
                        {"src": "イグネ", "reading": "いぐね", "type": "物品"},
                    ],
                }
            return {"cues": [{"src": ["c1"], "type": "narration", "orig": "仙台箪笥です。"}], "drop": []}

    fake_org = FakeOrgLLM()
    items = [{"id": "c1", "src": "subs", "start": 1.0, "end": 3.0, "text": "仙台箪笥です。"}]
    orig_llm = client.LLM
    try:
        client.LLM = lambda *a, **kw: fake_org
        org_cues, org_gl = tr_mod.organize_api(items, cfg, tmp_path / "cache", "ja", [])
    finally:
        client.LLM = orig_llm

    assert len(org_cues) == 1
    assert org_gl["summary"] == "本回は仙台箪笥とイグネの歴史を紹介する。"
    assert "人文历史纪实" in org_gl["style_profile"]
    # 整理阶段产出的自动条目不带 tr，但保留 reading，且传给 organize 段的术语文本包含源语言词条与读音
    t_tansu = next(t for t in org_gl["terms"] if t["src"] == "仙台箪笥")
    assert "tr" not in t_tansu and t_tansu["reading"] == "せんだいだんす"
    assert "仙台箪笥（せんだいだんす）" in fake_org.prompts[1][1]
    # 翻译提示词默认不渲染无 tr 的源语言词条
    assert prompts.glossary_text(org_gl["terms"]) == "（无）"

    # 2. 精翻第 1 组动态输出 new_terms 后，自动融合 reading，并在第 2 组提示词里立即生效
    cues = [
        {"id": "q1", "start": 10.0, "end": 13.0, "type": "narration", "sources": ["c1"], "flags": [],
         "orig": {"lang": "ja", "text": "１００年使える仙台箪笥です。"}, "tr": {}},
        {"id": "q2", "start": 40.0, "end": 43.0, "type": "narration", "sources": ["c2"], "flags": [],
         "orig": {"lang": "ja", "text": "仙台箪笥の金具を作っています。"}, "tr": {}},
    ]
    group_users = []

    class FakeTrLLM:
        effort = "high"

        def chat_json(self, system, user, images=None):
            if "整理出登场的人和动物" in system:
                return {"characters": []}
            if "分组，翻译时一组一起翻" in system:
                return {"groups": [{"from": "q1", "to": "q1", "topic": "开场介绍"},
                                   {"from": "q2", "to": "q2", "topic": "匠人制作"}]}
            if "每次给你一组连续的字幕" in system:
                group_users.append(user)
                if "[q1]" in user:
                    return {
                        "items": [{"ids": ["q1"], "tr": "这是能用百年的仙台箪笥"}],
                        "new_terms": [{"src": "仙台箪笥", "tr": "仙台箪笥", "type": "物品"}],
                    }
                return {"items": [{"ids": ["q2"], "tr": "正在制作仙台箪笥的金属件"}]}
            if "本集概要准确译为" in system:
                assert "仙台箪笥（せんだいだんす） → 仙台箪笥" in user
                return {"summary": "本集介绍仙台箪笥与防风林的历史。"}
            return {}

    fake_tr = FakeTrLLM()
    done = fine.run(fake_tr, fake_tr, cues, cfg, ja, zh, "zh-Hans", org_gl, [])
    assert len(done) == 2
    assert "仙台箪笥 →" not in group_users[0]          # 第 1 组首次遇到前无预设盲猜译名
    assert "仙台箪笥 → 仙台箪笥" in group_users[1]      # 第 2 组立即沿用第 1 组定下的译名
    fused_term = next(t for t in org_gl["terms"] if t["src"] == "仙台箪笥")
    assert fused_term["tr"] == "仙台箪笥" and fused_term["reading"] == "せんだいだんす"

    # 3. 定稿后将源语言概要按最终术语表转写为中文，且落盘术语表过滤未翻译的纯读音条目
    tr_mod._localize_summary(fake_tr, org_gl, ja, zh)
    assert org_gl["summary"] == "本集介绍仙台箪笥与防风林的历史。"
    assert org_gl["summary_source"] == "本回は仙台箪笥とイグネの歴史を紹介する。"
    ep_gl_path = tmp_path / "glossary.json"
    gl_mod.save_episode_glossary(ep_gl_path, org_gl["terms"], "ep1")
    saved_terms = gl_mod.load_episode_terms(ep_gl_path)
    assert [t["src"] for t in saved_terms] == ["仙台箪笥"]

