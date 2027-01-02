"""没人说出来的画面字（菜名、标题）：不和台词合成一条；说明译文不压住画面上的字。

用例来自《新日本風土記》：旁白在说“郷土料理の治部煮風に仕立てた鴨鍋。”，画面上打出菜名“鴨治部すき”。
"""
from nyasub import lang
from nyasub.core import config
from nyasub.core.config import LayerCfg, LayoutCfg, ProfileCfg
from nyasub.fusion.fuse import fuse
from nyasub.llm.translate import apply_result, make_cue
from nyasub.render import ass, layout

FUSION = config.FusionCfg().model_dump()


def _ocr(id, start, end, text, rect=(0.37, 0.86, 0.63, 0.98), zone="bottom"):
    return {"id": id, "start": start, "end": end, "text": text, "rect": list(rect), "zone": zone, "score": 0.99,
            "lines": text.count("\n") + 1}


SUBS = [{"id": "c18", "start": 136.6, "end": 142.5, "text": "郷土料理の治部煮風に仕立てた鴨鍋。"},
        {"id": "c19", "start": 142.5, "end": 145.8, "text": "ただの鴨ではありません。"}]


def test_fuse_marks_screen_text_over_other_speech():
    ocr = [_ocr("o32", 141.4, 146.1, "鴨治部すき"),
           _ocr("o40", 200.0, 203.0, "だから元気出んのよ")]          # 同时只有“（笑い声）”：不算有人在说别的话
    subs = SUBS + [{"id": "c30", "start": 200.5, "end": 202.5, "text": "（笑い声）"}]
    out = fuse(subs, ocr, [], FUSION, lang.get("ja"), 300)
    items = {it["id"]: it for it in out["items"]}
    assert items["o32"].get("over_speech") is True
    assert not items["o40"].get("over_speech")


def _items(**over):
    o32 = {"id": "o32", "src": "telop", "start": 141.4, "end": 146.1, "text": "鴨治部すき",
           "rect": [0.37, 0.86, 0.63, 0.98], "over_speech": True}
    o32.update(over)
    return [dict(SUBS[0], src="subs"), o32, dict(SUBS[1], src="subs")]


def test_unspoken_label_merged_into_narration_is_split_out():
    res = {"cues": [{"src": ["c18", "o32"], "type": "narration", "orig": "郷土料理の治部煮風に仕立てた鴨鍋。｜鴨治部すき",
                     "tr": "以乡土料理治部煮风味烹制的鸭锅｜鸭治部锅"},
                    {"src": ["c19"], "type": "narration", "orig": "ただの鴨ではありません。", "tr": "这可不是普通的鸭子"}]}
    cues, missing = apply_result(_items(), res, "zh-Hans", "ja")
    assert not missing
    by = {tuple(c["sources"]): c for c in cues}
    nar, card = by[("c18",)], by[("o32",)]
    assert (nar["start"], nar["end"], nar["tr"]["zh-Hans"]["text"]) == (136.6, 142.5, "以乡土料理治部煮风味烹制的鸭锅")
    assert (card["start"], card["type"], card["tr"]["zh-Hans"]["text"]) == (141.4, "info", "鸭治部锅")
    assert card["rect"] == [0.37, 0.86, 0.63, 0.98]


def test_split_keeps_real_merges():
    # 1. 半句字幕、半句画面字（没有 over_speech 标记）：是同一句话，保持合并
    res = {"cues": [{"src": ["c18", "o32"], "type": "narration", "orig": "郷土料理の治部煮風に仕立てた鴨鍋。｜鴨治部すき",
                     "tr": "甲｜乙"}, {"src": ["c19"], "orig": "x", "tr": "y"}]}
    cues, _ = apply_result(_items(over_speech=False), res, "zh-Hans", "ja")
    assert any(c["sources"] == ["c18", "o32"] for c in cues)
    # 2. 台词里本来就说到了这个词：那一段是字幕的内容，不能当成画面字拆走；
    #    画面上的标签本身单独成一条说明（只显示译文），台词的文字和时间不受影响
    items = [{"id": "c224", "src": "subs", "start": 1530.4, "end": 1537.5,
              "text": "網の形にちなんで四手網漁。\n昔は「虫踏み」と呼ばれていました。"},
             {"id": "o489", "src": "telop", "start": 1532.4, "end": 1538.4, "text": "虫踏み\n四手網漁", "over_speech": True}]
    res = {"cues": [{"src": ["c224", "o489"], "type": "narration",
                     "orig": "網の形にちなんで四手網漁。｜昔は「虫踏み」と呼ばれていました。", "tr": "甲｜乙"}]}
    cues, _ = apply_result(items, res, "zh-Hans", "ja")
    assert [c["sources"] for c in cues] == [["c224"], ["o489"]]
    assert cues[0]["orig"]["text"] == "網の形にちなんで四手網漁。｜昔は「虫踏み」と呼ばれていました。"
    assert (cues[0]["start"], cues[0]["end"]) == (1530.4, 1537.5)
    assert cues[1]["type"] == "info" and cues[1]["tr"] == {}  # 译文之后补翻


def test_orphan_caption_split_out():
    # 采访时画面上打出的问题概括：大模型并进了台词，但台词里没用它的内容 → 单独成一条，不再把台词的结束时间拉长
    items = [{"id": "c145", "src": "subs", "start": 1058.4, "end": 1062.467, "text": "（取材者）シンプルな疑問として\n収穫した時に出荷しても➡"},
             {"id": "c146", "src": "subs", "start": 1062.467, "end": 1064.801, "text": "売れるわけですよね。"},
             {"id": "o212", "src": "telop", "start": 1061.057, "end": 1065.057, "text": "収穫して出荷したらいいのでは？", "over_speech": True}]
    res = {"cues": [{"src": ["c145", "c146", "o212"], "type": "dialogue",
                     "orig": "（取材者）シンプルな疑問として｜収穫した時に出荷しても売れるわけですよね。", "tr": "甲｜乙"}]}
    cues, missing = apply_result(items, res, "zh-Hans", "ja")
    assert not missing
    assert [c["sources"] for c in cues] == [["c145", "c146"], ["o212"]]
    assert cues[0]["end"] == 1064.801
    assert cues[1]["orig"]["text"] == "収穫して出荷したらいいのでは？" and cues[1]["type"] == "info"


def test_labels_at_separate_places_stay_separate():
    # 老照片上分别标在两个人身上的「父」「啓全さん」：大模型合成了一条“父\n啓全さん”（译成“父亲 启全”像是父亲叫启全），拆回两条。
    # 同一块字的上下两行（人名条）、滚动的片尾字幕（同一行字换了位置）不拆
    items = [{"id": "o939", "src": "info", "start": 2166.0, "end": 2171.4, "text": "父", "rect": [0.55, 0.23, 0.59, 0.3]},
             {"id": "o940", "src": "info", "start": 2166.0, "end": 2171.4, "text": "啓全さん", "rect": [0.32, 0.62, 0.46, 0.69]},
             {"id": "o1229", "src": "info", "start": 3348.0, "end": 3353.6, "text": "清志さんの妻", "rect": [0.12, 0.62, 0.4, 0.68]},
             {"id": "o1230", "src": "info", "start": 3348.0, "end": 3353.6, "text": "吉田 貴美子 さん", "rect": [0.12, 0.68, 0.4, 0.74]},
             {"id": "o1347", "src": "telop", "start": 3494.9, "end": 3497.0, "text": "ディレクター 佐野 達也", "rect": [0.72, 0.83, 0.99, 0.98]},
             {"id": "v158", "src": "telop", "start": 3494.9, "end": 3497.0, "text": "レクター 佐野 達也\n田才 孝子", "rect": [0.0, 0.83, 0.23, 0.96]}]
    res = {"cues": [{"src": ["o939", "o940"], "type": "info", "orig": "父\n啓全さん"},
                    {"src": ["o1229", "o1230"], "type": "info", "orig": "清志さんの妻\n吉田 貴美子 さん"},
                    {"src": ["o1347", "v158"], "type": "info", "orig": "ディレクター 佐野達也\n田才孝子"}]}
    cues, missing = apply_result(items, res, "zh-Hans", "ja")
    assert not missing
    assert [(c["sources"], c["orig"]["text"]) for c in cues] == [
        (["o939"], "父"), (["o940"], "啓全さん"), (["o1229", "o1230"], "清志さんの妻\n吉田 貴美子 さん"),
        (["o1347", "v158"], "ディレクター 佐野達也\n田才孝子")]


def test_split_label_partly_kept_and_multi_part():
    # 大模型只保留了画面字的一部分（“冬を食べる／坂網鴨”只留“坂網鴨”）
    items = [{"id": "c20", "src": "subs", "start": 148.1, "end": 156.0, "text": "３００年続く伝統の猟でとられた\n極上　かつレアな鴨肉です。"},
             {"id": "o33", "src": "telop", "start": 149.1, "end": 158.1, "text": "冬を食べる\n坂網鴨", "over_speech": True}]
    res = {"cues": [{"src": ["c20", "o33"], "orig": "３００年続く伝統の猟でとられた｜極上 かつレアな鴨肉です。｜坂網鴨",
                     "tr": "以延续三百年的传统捕猎所得｜顶级而稀有的鸭肉｜坂网鸭"}]}
    cues, _ = apply_result(items, res, "zh-Hans", "ja")
    assert {c["tr"]["zh-Hans"]["text"] for c in cues} == {"以延续三百年的传统捕猎所得｜顶级而稀有的鸭肉", "坂网鸭"}
    # 两行的地名标签被分成两段：一起拆出来
    items = [{"id": "c100", "src": "subs", "start": 789.7, "end": 794.6, "text": "山を越えた日本海側\n島根県の五十猛漁港。"},
             {"id": "o235", "src": "info", "start": 791.1, "end": 796.7, "text": "五十猛\n三次", "over_speech": True}]
    res = {"cues": [{"src": ["c100", "o235"], "orig": "山を越えた日本海側｜島根県の五十猛漁港｜五十猛｜三次", "tr": "甲｜乙｜丙｜丁"}]}
    cues, _ = apply_result(items, res, "zh-Hans", "ja")
    assert {c["tr"]["zh-Hans"]["text"] for c in cues} == {"甲｜乙", "丙｜丁"}


def test_info_rect_is_union_of_sources():
    a = {"id": "o29", "src": "telop", "start": 120, "end": 127, "text": "あの手この手の物語", "rect": [0.04, 0.82, 0.66, 1.0]}
    b = {"id": "o30", "src": "telop", "start": 120, "end": 127, "text": "冬を食べる", "rect": [0.0, 0.6, 0.36, 0.93]}
    assert make_cue([a, b], "冬を食べる｜あの手この手の物語", "品尝冬天", "zh-Hans", "info", "ja")["rect"] == [0.0, 0.6, 0.66, 1.0]


def test_info_translation_avoids_other_screen_text():
    """标题只识别出下半部分的框：贴着框的上方会压到没识别全的大字（另一个框），要换个位置。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    cue = {"id": "q1", "start": 120, "end": 127, "type": "info", "onscreen": True, "rect": [0.04, 0.82, 0.66, 1.0],
           "orig": {"lang": "ja", "text": "あの手この手の物語"}, "tr": {"zh-Hans": {"text": "各式各样的故事"}}, "sources": ["o29"]}
    other = {"start": 120, "end": 127, "rect": [0.0, 0.55, 0.4, 0.8]}  # “冬を食べる”的大字
    items = layout.build([cue], prof, cfg, "ja")
    px, py, used, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [other])
    p = placed[0]
    st = cfg.render.styles["info"]
    h = st.size * 1.25
    top = p["y"] - h if p["an"] in (1, 2, 3) else p["y"]
    assert top + h <= 0.55 * py or top >= 0.8 * py  # 没有压到另一个框
    assert 0 <= top and top + h <= py


def test_info_position_ignores_far_stray_source():
    from nyasub.llm.translate import info_geometry

    # 画面右边缘一小块误认成同样文字的（o213）不能把位置拉到画面中间、把时间提前
    stray = {"id": "o213", "src": "info", "start": 675.474, "end": 678.14, "rect": [0.9699, 0.4229, 0.9992, 0.4486], "ocr_score": 0.703}
    title = {"id": "o217", "src": "info", "start": 679.14, "end": 686.474, "rect": [0.0152, 0.8389, 0.3352, 0.9986], "ocr_score": 0.958}
    assert info_geometry([stray, title]) == {"rect": title["rect"], "start": 679.14, "end": 686.474}
    # 竖着叠的三段台标、同一行左右两段：都并在一起
    logo = [{"id": "a", "start": 0, "end": 5, "rect": [0.075, 0.5375, 0.2117, 0.6375]},
            {"id": "b", "start": 0, "end": 5, "rect": [0.0516, 0.7458, 0.2359, 0.7833]},
            {"id": "c", "start": 0, "end": 5, "rect": [0.0844, 0.8882, 0.2129, 0.9819]}]
    assert info_geometry(logo)["rect"] == [0.0516, 0.5375, 0.2359, 0.9819]
    credit = [{"id": "a", "start": 0, "end": 5, "rect": [0.07, 0.83, 0.3, 0.9]}, {"id": "b", "start": 0, "end": 5, "rect": [0.78, 0.83, 0.98, 0.9]}]
    assert info_geometry(credit)["rect"] == [0.07, 0.83, 0.98, 0.9]
    # 跨两张预告卡常驻的小角标（#751『水』持续 14.8s，主体『大草原の小さな家』仅前 7.7s）：框并入角标，但结束时间锚定主体不被拉长 +7.1s
    promo_badge = {"id": "o2483", "src": "ocr", "start": 3573.248, "end": 3588.048, "text": "水",
                   "rect": [0.0461, 0.8319, 0.1156, 0.9556], "ocr_score": 0.99}
    promo_time = {"id": "o2482", "src": "ocr", "start": 3573.248, "end": 3580.748, "text": "BS4K 夜8:00",
                  "rect": [0.1219, 0.8306, 0.4062, 0.9514], "ocr_score": 0.98}
    promo_title = {"id": "o2481", "src": "ocr", "start": 3573.248, "end": 3580.948, "text": "大草原の\n小さな家",
                   "rect": [0.412, 0.752, 0.682, 0.9472], "ocr_score": 0.98}
    g = info_geometry([promo_time, promo_title, promo_badge])
    assert g["rect"][0] == 0.0461 and (g["start"], g["end"]) == (3573.248, 3580.948)


def test_refine_rejects_reading_copied_from_another_image():
    from nyasub.llm.refine import borrowed

    group = [{"id": "o213", "text": "的精切日手的梯切目"}, {"id": "o217", "text": "冬を食べるワニ"}, {"id": "o1010", "text": "近"}]
    got = [{"text": "冬を食べる ワニ"}, {"text": "冬を食べるワニ"}, {"text": "米沢市 / 近藤"}]
    assert borrowed(group, got) == [0]  # 只认出一个字的补全不算串图


def test_refine_asks_suspect_image_alone(tmp_path):
    from nyasub.llm import refine

    paths = []
    for i in range(3):
        f = tmp_path / f"{i}.jpg"
        f.write_bytes(b"x%d" % i)
        paths.append(str(f))
    group = [{"id": "o28", "text": "冬を食べる\nあの手この手の物語"}, {"id": "o29", "text": "冬生食饭冬里食品"},
             {"id": "o31", "text": "語り柴田祐規子"}]
    calls = []

    class Fake:
        def chat_json(self, system, user, images=None):
            calls.append([i["label"] for i in images])
            if len(images) == 1:  # 单独问：片名动画的另一帧，字确实一样
                return {"items": [{"no": 1, "text": "冬を食べる / あの手この手の物語", "kind": "caption"}]}
            # 一批里返回顺序打乱了，按编号对回去
            return {"items": [{"no": 3, "text": "語り 柴田祐規子"}, {"no": 1, "text": "冬を食べる / あの手この手の物語"},
                              {"no": 2, "text": "冬を食べる / あの手この手の物語"}]}

    got = refine._ask(Fake(), group, paths)
    assert calls == [["第 1 张", "第 2 张", "第 3 张"], ["第 1 张"]]
    assert [g["text"] for g in got] == ["冬を食べる / あの手この手の物語"] * 2 + ["語り 柴田祐規子"]


def test_subs_wording_kept_and_names_checked():
    from nyasub.llm.translate import keep_subs_wording, term_misses

    # 大模型把字幕里的“キミイ”改成了另一个人“一美”：改回字幕的写法，“｜”位置不变
    subs = [{"src": "subs", "start": 0, "text": "それでも　地元の人たちが\n亡きキミイさんの思いを受け継ぎ➡"},
            {"src": "subs", "start": 1, "text": "伝統の味を守ろうとしています。"}]
    assert keep_subs_wording(subs, "それでも　地元の人たちが｜亡き一美さんの思いを受け継ぎ｜伝統の味を守ろうとしています。") == \
        "それでも　地元の人たちが｜亡きキミイさんの思いを受け継ぎ｜伝統の味を守ろうとしています。"
    # 画面字那半句不动；只是全角半角不同的也不动
    mixed = [{"src": "telop", "start": 0, "text": "非常に歩留まりの悪い野菜です"}, {"src": "subs", "start": 1, "text": "７年前"}]
    assert keep_subs_wording(mixed, "非常に歩留まりの悪い野菜です｜7年前") == "非常に歩留まりの悪い野菜です｜7年前"
    # 译文没按术语表的名字翻：找出来；片假名名字不算更长单词的一部分
    cues = [{"orig": {"text": "これはキミイの写真"}, "tr": {"zh-Hans": {"text": "这是Kimi的照片"}}},
            {"orig": {"text": "キミイさんの夢"}, "tr": {"zh-Hans": {"text": "纪美的梦想"}}},
            {"orig": {"text": "蚕のさなぎに イナゴ"}, "tr": {"zh-Hans": {"text": "蚕蛹和蚱蜢"}}}]
    terms = [{"src": "キミイさん", "tr": "纪美", "type": "人名"}, {"src": "イナ", "tr": "伊那", "type": "地名"}]
    assert term_misses(cues, terms, "zh-Hans") == [(0, [("キミイ", "纪美")])]
    # 店名、食物等术语表里的每一条都要统一；用了术语表译法的不算
    cues = [{"orig": {"text": "今夜 どろぶねで"}, "tr": {"zh-Hans": {"text": "今夜 在泥舟"}}},
            {"orig": {"text": "ナマコを干す"}, "tr": {"zh-Hans": {"text": "晒干海参"}}},
            {"orig": {"text": "ナマコの酢の物"}, "tr": {"zh-Hans": {"text": "醋拌海鼠"}}}]
    terms = [{"src": "どろぶね", "tr": "泥船", "type": "场所"}, {"src": "ナマコ", "tr": "海参", "type": "其他"}]
    assert term_misses(cues, terms, "zh-Hans") == [(0, [("どろぶね", "泥船")]), (2, [("ナマコ", "海参")])]


def test_refine_moments_shared_when_on_screen():
    from nyasub.llm.refine import plan_moments

    def ev(i, start, end, snap, rect, crop=None, **kw):
        return {"id": i, "start": start, "end": end, "snap_t": snap, "rect": rect, "crop_rect": crop or rect, **kw}

    bottle = ev("o18", 64.0, 66.0, 64.4, [0.95, 0.6, 0.97, 0.7])
    one = ev("o19", 64.2, 65.6, 64.5, [0.98, 0.4, 0.99, 0.44])           # 同一时刻在画面上：共用 o18 那一帧
    pan = ev("o42", 63.0, 66.0, 64.6, [0.5, 0.1, 0.6, 0.2], [0.3, 0.1, 0.6, 0.2])  # 镜头摇移，别的时刻框不准
    later = ev("o50", 70.0, 72.0, 70.5, [0.1, 0.8, 0.9, 0.9])
    m = plan_moments([later, pan, one, bottle])
    assert {t: [e["id"] for e in es] for t, es in m.items()} == {64.4: ["o18", "o19"], 64.6: ["o42"], 70.5: ["o50"]}

    # 前一句还没消失的换字交界处（背景牌刚好在那 0.3s 截图）：下一句不能共用那张含上一句字的帧，要改用自己清晰的时刻
    prev_cap = ev("o1476", 1844.45, 1847.55, 1846.20, [0.17, 0.85, 0.83, 0.98])
    bg_sign = ev("o1482", 1847.35, 1851.55, 1847.50, [0.10, 0.20, 0.20, 0.30])
    next_cap = ev("o1480", 1847.25, 1851.55, 1849.30, [0.07, 0.84, 0.93, 0.98])
    m2 = plan_moments([prev_cap, bg_sign, next_cap])
    assert {t: [e["id"] for e in es] for t, es in m2.items()} == {
        1846.20: ["o1476"], 1847.50: ["o1482"], 1849.30: ["o1480"],
    }

    # 长时间背景大框和末尾才出现的短字幕不算一起出现：不能共用同一帧
    long_bg = ev("o280", 1323.82, 1333.52, 1332.57, [0.1375, 0.7306, 0.9148, 0.9861])
    short_cap = ev("o283", 1330.02, 1332.62, 1330.17, [0.2918, 0.9042, 0.7047, 0.9833])
    m3 = plan_moments([long_bg, short_cap])
    assert {t: [e["id"] for e in es] for t, es in m3.items()} == {1330.17: ["o283"], 1332.57: ["o280"]}


def test_refine_match_merges_split_title_and_finds_misses():
    from nyasub.llm.refine import match_moment, read_items

    def ev(i, rect, start=10.0, end=14.0):
        return {"id": i, "start": start, "end": end, "rect": rect, "text": i}

    # 标题「サヨナラまでの日々」被本地切成两块（一起出现）；下面一条字幕被标题的框盖住一部分；
    # 一条不在这一刻复核的字；一条模型没读到的字
    a, b = ev("o1", [0.35, 0.76, 0.6, 0.89]), ev("o2", [0.62, 0.75, 0.96, 0.91], start=10.2)
    sub = ev("o3", [0.2, 0.84, 0.8, 0.9], start=11.0, end=20.0)
    other = ev("o4", [0.1, 0.1, 0.3, 0.2])
    unseen = ev("o5", [0.5, 0.3, 0.6, 0.35])
    raw = {"items": [{"text": "サヨナラまでの日々", "kind": "caption", "bbox": [354, 764, 957, 892]},
                     {"text": "字幕です", "kind": "caption", "bbox": [200, 840, 800, 900]},
                     {"text": "せふり", "kind": "scene", "bbox": [160, 360, 300, 490]},       # 本地漏掉的
                     {"text": "看板", "kind": "scene", "bbox": [100, 100, 300, 200]},         # 归 o4（不在这一刻复核）
                     {"text": "私の居場所", "kind": "caption", "bbox": [850, 140, 945, 172]},  # 台标：排除区
                     {"text": "", "bbox": [0, 0, 10, 10]}]}
    regions = [{"rect": [0, 0, 1, 1], "exclude": False}, {"rect": [0.824, 0.025, 0.976, 0.181], "exclude": True}]
    items = read_items(raw, regions)
    assert [it["text"] for it in items] == ["サヨナラまでの日々", "字幕です", "せふり", "看板"]
    visible = [(e, e["rect"]) for e in (a, b, sub, other, unseen)]
    groups, misses = match_moment(items, visible, {"o1", "o2", "o3", "o5"})
    got = {tuple(e["id"] for e in evs): [it["text"] for it in its] for evs, its in groups}
    assert got == {("o1", "o2"): ["サヨナラまでの日々"], ("o3",): ["字幕です"], ("o5",): []}
    assert [it["text"] for it in misses] == ["せふり"]


def test_vlm_groups_atomic_caption_lines_and_keeps_adjacent_scene_separate(tmp_path, monkeypatch):
    """静态字不预合并：地图标号「24」和两行白色字幕作为独立原子轨迹送入整帧复核，
    由 VLM 分别归入 scene 与 caption，字幕自动合成一条且框紧贴字幕、不混入「24」。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import client, refine
    from nyasub.sources import media

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((720, 1280, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    events = [
        {"id": "o1", "start": 10.0, "end": 13.7, "snap_t": 10.2, "rect": [0.168, 0.811, 0.220, 0.886],
         "text": "24", "vertical": False, "lines": 1, "score": 0.99, "pieces": [[0.168, 0.811, 0.220, 0.886, "24"]]},
        {"id": "o2", "start": 10.0, "end": 13.7, "snap_t": 10.2, "rect": [0.282, 0.826, 0.716, 0.915],
         "text": "ここだったら白浜中学校に", "vertical": False, "lines": 1, "score": 1.0,
         "pieces": [[0.282, 0.826, 0.716, 0.915, "ここだったら白浜中学校に"]]},
        {"id": "o3", "start": 10.0, "end": 13.7, "snap_t": 10.2, "rect": [0.270, 0.910, 0.710, 0.980],
         "text": "避難するんですけど", "vertical": False, "lines": 1, "score": 1.0,
         "pieces": [[0.270, 0.910, 0.710, 0.980, "避難するんですけど"]]},
    ]

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                return {"items": [
                    {"text": "24", "kind": "scene", "bbox": [163, 808, 224, 890]},
                    {"text": "ここだったら白浜中学校に / 避難するんですけど", "kind": "caption", "bbox": [270, 822, 718, 982]},
                ]}
            return {"text": "ここだったら白浜中学校に / 避難するんですけど", "kind": "caption"}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(1280, 720))
    caps = [e for e in out if e.get("kind") == "caption"]
    scenes = [e for e in out if e.get("kind") == "scene"]
    assert len(caps) == 1 and len(scenes) == 1
    assert caps[0]["text"] == "ここだったら白浜中学校に\n避難するんですけど"
    assert caps[0]["rect"] == [0.27, 0.822, 0.718, 0.982]
    assert caps[0]["rect_local"] == [0.27, 0.826, 0.716, 0.98]
    assert scenes[0]["text"] == "24"


def test_refine_frames_end_to_end(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (t - 2, t + 3))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    events = [{"id": "o1", "start": 10.0, "end": 14.0, "snap_t": 12.0, "rect": [0.62, 0.75, 0.96, 0.91], "text": "わでの曰々",
               "vertical": False, "lines": 1, "crop": "crops/o1.jpg", "pieces": [[0.62, 0.75, 0.96, 0.91, "わでの曰々"]]},
              {"id": "o2", "start": 10.2, "end": 14.0, "snap_t": 12.0, "rect": [0.35, 0.76, 0.6, 0.89], "text": "坂道の上の家",
               "vertical": False, "lines": 1, "crop": "crops/o2.jpg", "pieces": [[0.35, 0.76, 0.6, 0.89, "坂道の上の家"]]}]
    asked = []

    class Fake:
        def chat_json(self, system, user, images=None):
            asked.append(system)
            if system == refine.READ_SYSTEM:
                return {"items": [{"text": "サヨナラまでの日々", "kind": "caption", "bbox": [354, 764, 957, 892]},
                                  {"text": "せふり さしみコンニャク", "kind": "scene", "bbox": [160, 300, 700, 600]}]}
            return {"text": "サヨナラまでの日々", "kind": "caption"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    assert sorted(e["id"] for e in out) == ["o1", "v1"]  # o2 并进了 o1；补出一条本地漏掉的
    t, v = (next(e for e in out if e["id"] == i) for i in ("o1", "v1"))
    assert (t["text"], t["text_local"], t["kind"], t["start"], t["merged"]) == \
        ("サヨナラまでの日々", "坂道の上の家わでの曰々", "caption", 10.0, ["o2"])
    assert t["rect"] == [0.354, 0.764, 0.957, 0.892] and t["rect_local"] == [0.35, 0.75, 0.96, 0.91]
    assert len(t["pieces"]) == 2
    assert (v["text"], v["kind"], v["start"], v["end"], v["found_by"]) == ("せふり さしみコンニャク", "scene", 10.0, 15.0, "vlm")
    assert (tmp_path / v["crop"]).exists()
    # 本地读的和模型读的差很多：截特写再问了一次；临时截的画面删掉了
    assert asked.count(refine.RECHECK_SYSTEM) == 1
    assert not (tmp_path / "crops" / "read").exists()


def test_refine_frames_also_checks_events_without_a_saved_crop(tmp_path, monkeypatch):
    """识别时没存下截图的框（「加熱用のわに」读成乱码「加他用のbに」）：按画面复核时照样看，模型认出是实物上的字。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (t - 2, t + 3))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    events = [{"id": "o245", "start": 672.1, "end": 673.6, "snap_t": None, "rect": [0.8441, 0.7681, 0.8828, 0.7979],
               "text": "加他用のbに", "vertical": False, "lines": 1, "score": 0.709,
               "pieces": [[0.8441, 0.7681, 0.8828, 0.7979, "加他用のbに"]]}]

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                return {"items": [{"text": "加熱用のわに", "kind": "scene", "bbox": [844, 768, 883, 798]}]}
            return {"text": "加熱用のわに", "kind": "scene"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    e = next(e for e in out if e["id"] == "o245")
    assert (e["text"], e["text_local"], e["kind"]) == ("加熱用のわに", "加他用のbに", "scene")


def test_refine_rechecks_when_confident_local_reading_differs(tmp_path, monkeypatch):
    """本地读得很有把握，模型整帧读出来的只有结尾几个字一样（竖排海报「西和賀の良さを 全国に発信しよう」读成
    「冬の食と手に発信しよう」）：截特写再问，按特写读的来。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (t - 2, t + 3))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    events = [{"id": "o559", "start": 1165.0, "end": 1170.4, "snap_t": 1165.26, "rect": [0.5859, 0.0125, 0.6922, 0.8583],
               "text": "西和賀の良さを\n全国に発信しよう", "vertical": True, "lines": 2, "score": 0.981, "crop": "crops/o559.jpg",
               "pieces": [[0.6344, 0.0125, 0.6922, 0.5958, "西和賀の良さを"], [0.5859, 0.1903, 0.6492, 0.8583, "全国に発信しよう"]]}]
    asked = []

    class Fake:
        def chat_json(self, system, user, images=None):
            asked.append(system)
            if system == refine.READ_SYSTEM:
                return {"items": [{"text": "冬の食と手に発信しよう", "kind": "scene", "bbox": [590, 0, 685, 846]}]}
            return {"text": "西和賀の良さを\n全国に発信しよう"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    e = next(e for e in out if e["id"] == "o559")
    assert asked.count(refine.RECHECK_SYSTEM) == 1
    assert (e["text"], e["kind"]) == ("西和賀の良さを\n全国に発信しよう", "scene")


def test_refine_keeps_confident_local_text_when_model_calls_it_scene(tmp_path, monkeypatch):
    """默认不锁本地（refine_lock_local=False）时，整帧与特写一致确认的文字直接采用模型结果；
    开启锁本地（refine_lock_local=True）时，本地有把握的行照留，模型补出的整行（特写里也有）加上。"""
    import copy
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (t - 2, t + 3))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    events = [{"id": "o1215", "start": 3306.5, "end": 3310.5, "snap_t": 3308.5, "rect": [0.2359, 0.9042, 0.7664, 0.9833],
               "text": "「失敗したかな」とか言う時ある", "lines": 1, "score": 0.999, "crop": "crops/o1215.jpg",
               "pieces": [[0.2359, 0.9042, 0.7664, 0.9833, "「失敗したかな」とか言う時ある"]]}]
    two = "部長とか課長とかになったり\n「失敗したかな」とか"

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                return {"items": [{"text": two.replace("\n", " / "), "kind": "scene", "bbox": [236, 880, 766, 983]}]}
            return {"text": two, "kind": "scene"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())

    out_default = refine.refine_ocr(copy.deepcopy(events), Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    assert next(e for e in out_default if e["id"] == "o1215")["text"] == two

    cfg_locked = Config()
    cfg_locked.ocr.refine_lock_local = True
    out_locked = refine.refine_ocr(copy.deepcopy(events), cfg_locked, str(tmp_path), None, video=str(video), size=(3840, 2160))
    assert next(e for e in out_locked if e["id"] == "o1215")["text"] == "部長とか課長とかになったり\n「失敗したかな」とか言う時ある"


def test_refine_rechecks_small_changes_to_confident_caption_and_caps_retime(tmp_path, monkeypatch):
    """字幕本地读得很准（0.98 以上），模型只改了一个字（「鮭とば」→「鮭とは」）：截特写再问，按特写定。
    本地只认出一小块、按模型的框找时间的，最多往前后各放宽 RETIME_MAX 秒（雪景背景里找过头，标题早出来 7 秒）。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (t - 7, t + 3))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    events = [{"id": "o858", "start": 1973.9, "end": 1980.5, "snap_t": 1974.0, "rect": [0.06, 0.85, 0.27, 0.98], "text": "鮭とば",
               "vertical": False, "lines": 1, "score": 0.987, "crop": "crops/o858.jpg", "pieces": [[0.06, 0.85, 0.27, 0.98, "鮭とば"]]},
              {"id": "o1360", "start": 3538.4, "end": 3541.2, "snap_t": 3538.5, "rect": [0.53, 0.68, 0.92, 1.0], "text": "風土記",
               "vertical": False, "lines": 1, "score": 0.878, "crop": "crops/o1360.jpg",
               "pieces": [[0.53, 0.68, 0.92, 1.0, "風土記"]]}]
    asked = []

    class Fake:
        def chat_json(self, system, user, images=None):
            asked.append((system, user))
            if system == refine.READ_SYSTEM:
                if "1974" in str(images):
                    return {"items": [{"text": "鮭とは", "kind": "caption", "bbox": [60, 850, 270, 980]}]}
                return {"items": [{"text": "新日本風土記", "kind": "caption", "bbox": [300, 400, 950, 1000]}]}
            if "風土記" in user:
                return {"text": "新日本風土記", "kind": "caption"}
            return {"text": "鮭とば", "kind": "caption"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = {e["id"]: e for e in refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))}
    assert out["o858"]["text"] == "鮭とば"
    assert sum(1 for s, u in asked if s == refine.RECHECK_SYSTEM and "鮭" in u) == 1
    assert out["o1360"]["start"] == round(3538.4 - refine.RETIME_MAX, 3)


def test_unread_boxes_tracked_into_hints():
    """书法片名：本地只认出「新」，下面那块找到了位置但没认出字。停留够久、没被别的字盖住的才交给复核。"""
    import numpy as np

    from nyasub.sources import ocr

    box = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    raw = [(box(1009, 387, 1182, 472), "新", 1.0), (box(990, 480, 1230, 715), "", 0.0),
           (box(400, 300, 410, 309), "", 0.0)]  # 太小的（树叶）不算
    dets = [{"rect": (1009.0, 387.0, 1182.0, 472.0), "text": "新"}]
    assert ocr._unread(raw, dets, 1280, 720) == [(990.0, 480.0, 1230.0, 715.0)]

    regions = []
    for i in range(16):  # 1.5 秒，后面的帧框得更全
        t = 16.0 + i * 0.1
        ocr._track_unread(regions, [(990.0, 480.0, 1230.0, 715.0 + (5 if i > 8 else 0))], t, 0.75)
    ocr._track_unread(regions, [(100.0, 100.0, 300.0, 200.0)], 16.0, 0.75)  # 一闪而过
    hints = ocr._unread_hints(regions, [], 1280, 720, 1.0)
    assert len(hints) == 1 and hints[0]["start"] == 16.0 and hints[0]["t"] == 16.9
    # 本地已经有字盖住这块（会照常复核）：不另看
    ev = {"start": 15.0, "end": 20.0, "rect": [0.77, 0.66, 0.97, 1.0]}
    assert ocr._unread_hints(regions, [ev], 1280, 720, 1.0) == []


def test_refine_reads_unread_spot_only_there(tmp_path, monkeypatch):
    """本地认不出字的地方单独看一帧：只补那块地方读到的字；附近已有复核时刻的不另看。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    grabbed = []
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: grabbed.extend(times) or {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 0.7, 3), round(t + 5.1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    events = [{"id": "o1", "start": 1.0, "end": 4.0, "snap_t": 2.0, "rect": [0.79, 0.9, 0.98, 0.98], "text": "声 松たか子",
               "vertical": False, "lines": 1, "crop": "crops/o1.jpg", "pieces": [[0.79, 0.9, 0.98, 0.98, "声 松たか子"]]}]
    unread = [{"start": 16.0, "end": 21.5, "t": 16.9, "rect": [0.77, 0.66, 0.97, 1.0]},
              {"start": 1.5, "end": 3.0, "t": 2.5, "rect": [0.1, 0.1, 0.3, 0.2]}]  # 2 秒那一帧本来就要读

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                return {"items": [{"text": "新日本風土記", "kind": "caption", "bbox": [780, 670, 960, 990]},
                                  {"text": "声 松たか子", "kind": "caption", "bbox": [790, 900, 980, 980]},
                                  {"text": "電力", "kind": "scene", "bbox": [300, 200, 400, 260]}]}  # 背景里别处的字
            return {"text": "新日本風土記", "kind": "caption"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(3840, 2160), unread=unread)
    assert 2.5 not in grabbed and {2.0, 16.9}.issubset(set(grabbed))
    added = [e for e in out if e.get("found_by") == "vlm"]
    # 2 秒那帧上的「新日本風土記」「電力」照常按漏检补；16.9 秒那帧只补认不出字那块的
    late = [e for e in added if e["start"] >= 16]
    assert [(e["text"], e["start"], e["end"]) for e in late] == [("新日本風土記", 16.2, 22.0)]


# ---- 本地截图方式（llm/refine_crop，0.3 以前的做法）----


def test_refine_context_frames_shared_by_same_moment():
    from nyasub.llm.refine_crop import plan_groups

    def ev(i, start, end, snap, rect, crop=None, **kw):
        return {"id": i, "start": start, "end": end, "snap_t": snap, "rect": rect, "crop_rect": crop or rect, **kw}

    bottle = ev("o18", 64.0, 66.0, 64.4, [0.95, 0.6, 0.97, 0.7])
    one = ev("o19", 64.2, 65.6, 64.5, [0.98, 0.4, 0.99, 0.44])           # 同一时刻在画面上：共用 o18 那一帧
    pan = ev("o42", 63.0, 66.0, 64.6, [0.5, 0.1, 0.6, 0.2], [0.3, 0.1, 0.6, 0.2])  # 镜头摇移，别的时刻框不准
    later = ev("o50", 70.0, 72.0, 70.5, [0.1, 0.8, 0.9, 0.9])
    groups = plan_groups([later, pan, one, bottle], 4, context=True)
    assert [[e["id"] for e in g] for g, _ in groups] == [["o18", "o19", "o42", "o50"]]
    assert groups[0][1] == [64.4, 64.4, 64.6, 70.5]
    # 不带画面：顺序、分批和以前一样（请求缓存照样命中）
    assert [[e["id"] for e in g] for g, at in plan_groups([later, pan, one, bottle], 3)] == [["o50", "o42", "o19"], ["o18"]]


def test_refine_context_frame_marked(tmp_path):
    import cv2
    import numpy as np

    from nyasub.llm.refine_crop import mark_frame

    f = tmp_path / "f.jpg"
    cv2.imwrite(str(f), np.full((720, 1280, 3), 128, np.uint8))
    e = {"id": "o19", "start": 64.2, "end": 65.6, "snap_t": 64.5, "rect": [0.98, 0.4, 0.99, 0.44]}
    out = mark_frame(str(f), [e], [1], 64.5, str(tmp_path / "m"))
    img = cv2.imread(out)
    assert img.shape[:2] == (360, 640)
    assert (np.abs(img.astype(int) - 128).sum(axis=2) > 60).sum() > 50  # 画上了框和编号


def test_refine_context_asks_with_frames(tmp_path):
    from nyasub.llm import refine_crop as refine

    paths = []
    for i in range(2):
        f = tmp_path / f"{i}.jpg"
        f.write_bytes(b"x%d" % i)
        paths.append(str(f))
    group = [{"id": "o18", "text": "辛口純米"}, {"id": "o19", "text": "生"}]
    calls = []

    class Fake:
        def chat_json(self, system, user, images=None):
            calls.append((system, [i["label"] for i in images]))
            return {"items": [{"no": 1, "text": "辛口純米", "kind": "scene"}, {"no": 2, "text": "生", "kind": "scene"}]}

    got = refine._ask(Fake(), group, paths, lambda idx: [(paths[0], list(range(len(idx))))])
    assert calls[0][0] == refine.VLM_CTX_SYSTEM
    assert calls[0][1] == ["画面 A（框出了编号 1、2）", "第 1 张（编号 1 的特写，在画面 A 上）", "第 2 张（编号 2 的特写，在画面 A 上）"]
    assert [g["kind"] for g in got] == ["scene", "scene"]


def test_refine_recrop_boxes_text_at_snapshot(tmp_path):
    import cv2
    import numpy as np

    from nyasub.llm import refine_crop as refine

    f = tmp_path / "f.jpg"
    cv2.imwrite(str(f), np.full((1080, 1920, 3), 128, np.uint8))
    # 镜头摇移：截图框是整段移动范围（会带进片名），截图那一刻的位置只在其中一小块
    pan = {"id": "o42", "start": 238.0, "end": 242.0, "snap_t": 238.9, "lines": 1, "vertical": False,
           "rect": [0.5, 0.1, 0.55, 0.2], "crop_rect": [0.4, 0.05, 0.9, 0.3], "snap_rect": [0.8, 0.12, 0.85, 0.22]}
    p = refine.recrop(str(f), pan, 238.9, str(tmp_path / "r"))
    img = cv2.imread(p)
    assert img.shape[1] < 0.2 * 1920  # 只截了那一刻字的位置（整段移动范围有 960 宽）
    red = (img[:, :, 2] > 200) & (img[:, :, 1] < 80)
    assert red.sum() > 50  # 框出了要转写的字
    # 旧项目没记下那一刻的位置、字又挪过：框不准，用原来的特写
    old = dict(pan)
    del old["snap_rect"]
    assert refine.recrop(str(f), old, 238.9, str(tmp_path / "r")) is None


def test_refine_boxed_crops_told_to_model(tmp_path):
    from nyasub.llm import refine_crop as refine

    paths = []
    for i in range(2):
        f = tmp_path / f"{i}.jpg"
        f.write_bytes(b"x%d" % i)
        paths.append(str(f))
    calls = []

    class Fake:
        def chat_json(self, system, user, images=None):
            calls.append((system, [i["label"] for i in images]))
            return {"items": [{"no": 1, "text": "ネプ山坂", "kind": "scene"}, {"no": 2, "text": "第十号", "kind": "scene"}]}

    refine._ask(Fake(), [{"id": "o42", "text": "ネプ山坊"}, {"id": "o60", "text": "第十号"}], paths, boxed=[True, False])
    assert calls[0][0] == refine.VLM_SYSTEM + refine.BOXED_NOTE
    assert calls[0][1] == ["第 1 张（红框里是要转写的字）", "第 2 张"]


def test_refine_keeps_kind_when_mixed_up_or_batch_fails(tmp_path):
    from nyasub.core.config import Config
    from nyasub.llm import refine

    paths = []
    for i in range(2):
        f = tmp_path / f"{i}.jpg"
        f.write_bytes(b"x%d" % i)
        paths.append(str(f))
    group = [{"id": "o232", "text": "净速上证"}, {"id": "o236", "text": "フジタフーズ"}]

    class Mixed:
        def chat_json(self, system, user, images=None):
            if len(images) == 1:  # 单独问：字看不清，但看得出是价签上的字
                return {"items": [{"no": 1, "text": "", "kind": "scene"}]}
            return {"items": [{"no": 1, "text": "フジタフーズ", "kind": "caption"}, {"no": 2, "text": "フジタフーズ", "kind": "scene"}]}

    got = refine._ask(Mixed(), group, paths)
    assert got[0] == {"kind": "scene"}  # 文字保留本地结果，类型用单独问的

    calls = []

    class Broken:
        def chat_json(self, system, user, images=None):
            calls.append(len(images))
            if len(images) > 1:
                return {"items": [{"no": 1, "text": "x"}]}  # 条数不对
            return {"items": [{"no": 1, "text": "ok", "kind": "scene"}]}

    import nyasub.llm.client as client
    events = [dict(e, crop=f"{i}.jpg", start=i, end=i + 2, rect=[0, 0, 0.1, 0.1]) for i, e in enumerate(group)]
    orig = client.LLM
    client.LLM = lambda *a, **k: Broken()
    try:
        refine.refine_ocr(events, Config(), str(tmp_path), None)
    finally:
        client.LLM = orig
    assert calls == [2, 1, 1]  # 一批失败后逐条单独问
    assert [(e["text"], e["kind"]) for e in events] == [("ok", "scene"), ("ok", "scene")]


def test_dialogue_slides_aside_from_name_card():
    """右下角的人名条只擦到台词右边一点：台词原高度往左挪开，不整块推到画面中间；整行的硬字幕照旧往上推。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    cue = {"id": "q385", "start": 1688.4, "end": 1696.9, "type": "narration", "onscreen": False,
           "orig": {"lang": "ja", "text": "もともと虫を食べる文化は"}, "tr": {"zh-Hans": {"text": "长野县各地原本都有食虫文化"}}}
    items = layout.build([cue], prof, cfg, "ja")
    card = {"start": 1691.1, "end": 1697.4, "rect": [0.6242, 0.7097, 0.8227, 0.95]}  # 牧田 豊さん
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [card])
    p = placed[0]
    assert p["margin_v"] == 46 and p["x"] < px / 2 and p["y"] == py - 46
    caption = {"start": 1688.0, "end": 1697.0, "rect": [0.1, 0.85, 0.9, 0.98]}
    _, _, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [caption])
    assert placed[0]["margin_v"] > 46 and placed[0].get("x") is None


def test_fuse_dup_needs_subs_on_screen_at_the_same_time():
    """“私 失敗しないので”消失后旁白才说“失敗しない清志さんも…”（只是靠时间余量带进来、共用一个短语）：
    不算重复，照常用；同时在屏幕上的真正重复照样去掉。"""
    subs = [{"id": "c498", "start": 3287.1, "end": 3289.3, "text": "（笑い声）"},
            {"id": "c499", "start": 3289.3, "end": 3293.6, "text": "失敗しない清志さんも　今年６２歳。"},
            {"id": "c470", "start": 3111.6, "end": 3115.0, "text": "（取材者）百姓たちが作り上げた野菜。\nそう　農家が。"}]
    ocr = [_ocr("o1115", 3286.1, 3289.0, "私 失敗しないので"),
           _ocr("o1041", 3109.9, 3116.5, "昔の百姓たちが作り上げた野菜\n農家が")]
    fuse(subs, ocr, [], FUSION, lang.get("ja"), 3600)
    assert "dup_of" not in ocr[0] and ocr[1]["dup_of"] == ["c470"]


def test_title_card_misjudged_as_scene_is_rescued():
    """同样的“冬を食べる”在别处判成了叠加字幕：这里判成实物上的字的那张标题卡（连同下面一行“ナマコ”）救回来。"""
    card = _ocr("o777", 1972.9, 1980.5, "冬を食べる", (0.0211, 0.7472, 0.1922, 0.8514))
    card["kind"] = "caption"
    a = dict(_ocr("o932", 2562.5, 2568.0, "冬を食べる", (0.0203, 0.7528, 0.1891, 0.8514)), kind="scene")
    b = dict(_ocr("o933", 2563.3, 2568.0, "ナマコ", (0.0523, 0.8361, 0.2703, 0.9917)), kind="scene")
    sign = dict(_ocr("o100", 2562.5, 2568.0, "冬を食べる", (0.7, 0.2, 0.9, 0.3)), kind="scene")  # 别的位置：不算
    fuse([], [card, a, b, sign], [], FUSION, lang.get("ja"), 3600)
    assert not a.get("dropped") and not b.get("dropped") and sign["dropped"] == "scene"


def test_caption_line_merged_with_scene_text_is_kept():
    """沿线地图的字和下面的硬字幕连成了一框，整框判成实物上的字：底部居中、和语音对得上的那一行留下来当画面字
    （位置是那一行的，时间收到那段语音），语音不再单独成条；地图的字照旧丢掉。"""
    box = dict(_ocr("o84", 128.6, 134.4, "岳南電車全駅から富士山が望める鉄道\n沿線MAP Gakunan Electric Train map\nこの“赤がえる”撮りたいの私",
                    (0.268, 0.7056, 0.7289, 0.9833)), kind="scene",
               pieces=[[0.4301, 0.7264, 0.566, 0.8333, "全駅から富士山が望める鉄道"], [0.4133, 0.7792, 0.5469, 0.9299, "沿線MAP"],
                       [0.268, 0.9, 0.7289, 0.9833, "この“赤がえる”撮りたいの私"]])
    sign = dict(_ocr("o85", 128.6, 134.4, "駅前商店街\nようこそ", (0.3, 0.75, 0.7, 0.98)), kind="scene",
                pieces=[[0.3, 0.75, 0.7, 0.85, "駅前商店街"], [0.3, 0.88, 0.7, 0.98, "ようこそ"]])   # 和语音对不上：照旧丢掉
    asr = [{"id": "a3-2", "start": 126.0, "end": 129.5, "text": "ここ11時29分？降りました。"},
           {"id": "a3-3", "start": 130.1, "end": 132.2, "text": "いや、この赤蛙を撮りたいの、私。"}]
    out = fuse([], [box, sign], asr, FUSION, lang.get("ja"), 3600)
    items = {it["id"]: it for it in out["items"]}
    o = items["o84"]
    assert o["src"] == "ocr" and o["text"] == "この“赤がえる”撮りたいの私" and o["rect"] == [0.268, 0.9, 0.7289, 0.9833]
    assert 129.7 <= o["start"] <= 130.1 and o["end"] <= 132.8
    assert "a3-3" in items and items["a3-3"].get("ocr_overlap") is True and "o85" not in items and sign["dropped"] == "scene"
    assert box["caption"]["from"].startswith("岳南電車") and out["stats"]["ocr_caption"] == 1


def test_caption_line_from_scene_box_waits_for_other_caption():
    """旗子上的字和下面的硬字幕「決めたくないとか」连成一框（整框出现的时间更早）：同一位置先出的是另一条硬字幕
    「自分の性別がわからないとか」，救回来的那一行时间让开它，排在它后面。"""
    box = dict(_ocr("o644", 2427.3, 2431.0, "DONYOKU\n決めたくないとか", (0.3375, 0.5736, 0.6672, 0.9986)), kind="scene",
               pieces=[[0.5453, 0.5736, 0.6672, 0.7972, "DONYOKU"], [0.3375, 0.825, 0.6602, 0.9986, "決めたくないとか"]])
    first = dict(_ocr("o645", 2427.4, 2429.4, "自分の性別がわからないとか", (0.264, 0.906, 0.737, 0.974)), kind="caption")
    asr = [{"id": "a1", "start": 2413.3, "end": 2441.0,
            "text": "自分の性別がわからないとか、決めたくないとか、決めつけられたくないっていう人が"}]
    out = fuse([], [box, first], asr, FUSION, lang.get("ja"), 3600)
    ocr_out = sorted([it for it in out["items"] if it["src"] == "ocr"], key=lambda it: it["start"])
    assert [it["id"] for it in ocr_out] == ["o645", "o644"]
    assert ocr_out[1]["start"] == 2429.4 and ocr_out[1]["text"] == "決めたくないとか"


def test_info_translation_beside_box_when_above_and_below_blocked():
    """标题卡第二行“鮭とば”：上面是第一行，下面到画面边了，译文放在右边，不跑到画面顶部。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    cue = {"id": "q449", "start": 1973.9, "end": 1980.5, "type": "info", "onscreen": True, "rect": [0.0492, 0.8306, 0.2742, 0.9931],
           "orig": {"lang": "ja", "text": "鮭とば"}, "tr": {"zh-Hans": {"text": "鲑鱼干"}}, "sources": ["o778"]}
    first_line = {"start": 1972.9, "end": 1980.5, "rect": [0.0211, 0.7472, 0.1922, 0.8514]}
    px, py, _, placed = ass.place(layout.build([cue], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [first_line])
    p = placed[0]
    assert p["an"] == 4 and p["x"] > 0.2742 * px and 0.83 * py < p["y"] < 0.99 * py


def test_subs_line_also_printed_on_screen_hides_original(sample):
    """字幕的这句话画面上也打着（画面字当成重复去掉了）：原文不再显示；画面上只打了句子里提到的地名，照常显示。"""
    from nyasub.core import pipeline

    r = pipeline.Run(sample, config.Config(), pipeline.Options())
    r.results = {
        "fuse": {"items": [{"id": "c470", "src": "subs", "start": 3111.6, "end": 3115.0, "text": "（取材者）百姓たちが作り上げた野菜。そう　農家が。"},
                           {"id": "c33", "src": "subs", "start": 162.4, "end": 166.0, "text": "舞台は日本海に　ほど近い　片野鴨池。"}],
                 "ocr_marks": {"o1041": {"dup_of": ["c470"]}, "o50": {"dup_of": ["c33"]}}},
        "ocr_refine": [dict(_ocr("o1041", 3109.9, 3116.5, "昔の百姓たちが作り上げた野菜\n農家が")),
                       dict(_ocr("o50", 162.0, 167.0, "片野鴨池", (0.6, 0.5, 0.8, 0.58)))],
    }
    cue = lambda i, sid, s, e, t: {"id": i, "start": s, "end": e, "type": "dialogue", "sources": [sid], "onscreen": False,
                                   "orig": {"lang": "ja", "text": t}, "tr": {"zh-Hans": {"text": "译"}}}
    out = {c["id"]: c for c in r._tidy([cue("q653", "c470", 3111.6, 3115.0, "（取材者）百姓たちが作り上げた野菜。　そう　農家が。"),
                                        cue("q33", "c33", 162.4, 166.0, "舞台は日本海に　ほど近い　片野鴨池。")], {})}
    assert out["q653"]["onscreen"] and not out["q33"]["onscreen"]


def test_vertical_name_card_translation_goes_outward():
    """竖排人名条：人一般在条的里侧（靠画面中间），译文放外侧；外侧放不下才放里侧；不压在条上。"""
    from nyasub.render.ass import _info_spot

    px, py, w, h = 1920, 1080, 460, 52
    it = lambda r: {"start": 0, "end": 3, "rect": list(r)}
    # 截图那张：条在画面中间偏右，人在左边 → 放右边
    an, x, y, bx0, by0 = _info_spot(it((0.527, 0.25, 0.612, 0.71)), True, w, h, px, py, [])
    assert an == 7 and bx0 >= 0.612 * px
    # 条贴着右边：右边放不下 → 放左边（里侧），也不压在条上
    an, x, y, bx0, by0 = _info_spot(it((0.88, 0.2, 0.95, 0.7)), True, w, h, px, py, [])
    assert bx0 + w <= 0.88 * px
    # 条在左半：放左边（外侧）
    an, x, y, bx0, by0 = _info_spot(it((0.30, 0.2, 0.36, 0.7)), True, w, h, px, py, [])
    assert an == 9 and bx0 + w <= 0.30 * px


def test_vertical_name_card_translation_is_vertical(tmp_path):
    """竖排人名条的中文译文也竖排：按空格分列（头衔一列、名字一列，从右往左），贴在竖条外侧；
    导出的 ASS 一个字一个事件；关掉开关、或者译成英文的照旧横排。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    rect = [0.527, 0.25, 0.612, 0.71]
    cue = {"id": "q1", "start": 10, "end": 14, "type": "info", "onscreen": True, "rect": rect,
           "orig": {"lang": "ja", "text": "富士製紙協同組合\n相原和生さん"}, "tr": {"zh-Hans": {"text": "富士造纸合作社 相原和生"}}, "sources": ["o1"]}
    items = layout.build([cue], prof, cfg, "ja")
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [])
    p = placed[0]
    cols = {}
    for x, y, ch in p["vchars"]:
        cols.setdefault(x, []).append(ch)
    xs = sorted(cols, reverse=True)
    assert ["".join(cols[x]) for x in xs] == ["富士造纸合作社", "相原和生"]   # 第一列在右边
    assert p["vbox"][0] >= rect[2] * px                                       # 在竖条外侧（右边）
    out = tmp_path / "v.ass"
    ass.write(out, items, prof, cfg.render.styles, 16 / 9, [])
    ev = [l for l in out.read_text(encoding="utf-8-sig").splitlines() if l.startswith("Dialogue")]
    assert len(ev) == 11 and all("{\\an5\\pos(" in l for l in ev)
    # 关掉竖排：横排
    cfg.render.layouts["info_h"] = LayoutCfg(layers=[LayerCfg(role="translation", style="info")], placement="near", vertical="horizontal")
    prof2 = ProfileCfg(name="t", default_layout="translation", type_layouts={"info": "info_h", "name": "info_h", "title": "info_h"})
    assert "vchars" not in ass.place(layout.build([cue], prof2, cfg, "ja"), prof2, cfg.render.styles, 16 / 9, [])[3][0]
    # 译成英文：横排
    en = dict(cue, tr={"en": {"text": "Kazuo Aihara"}})
    cfg.render.layouts["info_en"] = LayoutCfg(layers=[LayerCfg(role="translation", lang="en", style="info")], placement="near")
    prof3 = ProfileCfg(name="t", default_layout="translation", type_layouts={"info": "info_en", "name": "info_en", "title": "info_en"})
    assert "vchars" not in ass.place(layout.build([en], prof3, cfg, "ja"), prof3, cfg.render.styles, 16 / 9, [])[3][0]


def test_vertical_columns_space_vs_newline():
    """竖排只有换行强制分列；同一行里的空格保留为同列内的竖向间距，放不下时才优先在空格处拆列。"""
    # 1. 同行空格且高度放得下：保持一列，空格占位留出间距
    assert ass.vertical_columns("水都 新潟", 8) == [["水", "都", "", "新", "潟"]]
    assert ass.vertical_columns("水都　新潟", 8) == [["水", "都", "", "新", "潟"]]
    # 2. 显式换行：总是分成两列
    assert ass.vertical_columns("店主\n杉山淑子", 8) == [["店", "主"], ["杉", "山", "淑", "子"]]
    # 3. 同行空格但单列放不下：优先在空格处拆列，且不留首尾空格
    assert ass.vertical_columns("富士造纸合作社 相原和生", 8) == [list("富士造纸合作社"), list("相原和生")]
    assert ass.vertical_columns("水都 新潟", 4) == [["水", "都"], ["新", "潟"]]
    assert ass.vertical_columns("东京都 新宿区 歌舞伎町", 8) == [["东", "京", "都", "", "新", "宿", "区"], list("歌舞伎町")]
    # 4. 整段渲染：单列含空格只输出 4 个可见字事件，但中间留出一格竖向间距
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    cue = {"id": "q_v", "start": 1, "end": 5, "type": "info", "onscreen": True, "rect": [0.78, 0.15, 0.86, 0.85],
           "orig": {"lang": "ja", "text": "水都 新潟"}, "tr": {"zh-Hans": {"text": "水都 新潟"}}, "sources": ["o1"]}
    _, _, _, placed = ass.place(layout.build([cue], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])
    vc = placed[0]["vchars"]
    assert len(vc) == 4
    assert len({x for x, _, _ in vc}) == 1                     # 全部在同一列
    assert [ch for _, _, ch in vc] == ["水", "都", "新", "潟"]
    dy_normal = vc[1][1] - vc[0][1]
    dy_gap = vc[2][1] - vc[1][1]
    assert dy_gap >= round(dy_normal * 1.8)                    # “都”和“新”之间有一格空格间距


def test_dialogue_vertical_preset_and_manual_override(tmp_path):
    """台词跟着竖排画面字时自动竖排；台词和说明都可以手动强制横排 / 竖排，并正常导出 ASS。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    vrect = [0.75, 0.2, 0.81, 0.72]   # 竖排框
    hrect = [0.2, 0.8, 0.8, 0.88]     # 横排框
    dlg = {"id": "q1", "start": 1, "end": 4, "type": "dialogue", "onscreen": True, "near": vrect,
           "orig": {"lang": "ja", "text": "私を見つける"}, "tr": {"zh-Hans": {"text": "发现自己"}}, "sources": ["o1"]}
    # 1. 台词跟随竖排画面字：自动预设竖排，贴在竖条外侧（右边）
    items = layout.build([dlg], prof, cfg, "ja")
    px, _, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [])
    assert placed[0]["kind"] == "main" and len(placed[0]["vchars"]) == 4
    assert placed[0]["vbox"][0] >= vrect[2] * px
    out = tmp_path / "dlg_v.ass"
    ass.write(out, items, prof, cfg.render.styles, 16 / 9, [])
    ev = [l for l in out.read_text(encoding="utf-8-sig").splitlines() if l.startswith("Dialogue")]
    assert len(ev) == 4 and all("{\\an5\\pos(" in l for l in ev)
    # 2. 手动改横排：覆盖自动竖排
    dlg_h = dict(dlg, vertical=False)
    assert "vchars" not in ass.place(layout.build([dlg_h], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])[3][0]
    # 3. 底部台词（无 near）手动改竖排：也能竖排
    dlg_bottom_v = {"id": "q2", "start": 5, "end": 8, "type": "dialogue", "onscreen": False, "vertical": True,
                    "orig": {"lang": "ja", "text": "風の中に"}, "tr": {"zh-Hans": {"text": "在风中"}}, "sources": ["c1"]}
    p_bv = ass.place(layout.build([dlg_bottom_v], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])[3][0]
    assert len(p_bv["vchars"]) == 3
    # 4. 说明类横排框手动改竖排、竖排框手动改横排
    info_h_to_v = {"id": "q3", "start": 9, "end": 12, "type": "info", "onscreen": True, "rect": hrect, "vertical": True,
                   "orig": {"lang": "ja", "text": "青森"}, "tr": {"zh-Hans": {"text": "青森县"}}, "sources": ["o2"]}
    assert len(ass.place(layout.build([info_h_to_v], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])[3][0]["vchars"]) == 3
    info_v_to_h = dict(info_h_to_v, rect=vrect, vertical=False)
    assert "vchars" not in ass.place(layout.build([info_v_to_h], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])[3][0]


def test_align_corner_presets_and_ass_export(tmp_path):
    """手动指定九宫格停靠角（如左上角 \\an7 放背景歌词、右上角 \\an9）：
    1. 预览坐标与 ASS 标签一致；2. 不和底部普通台词互相截断时间；3. 带注音时也按左/右对齐。"""
    cfg = config.Config()
    cfg.render.layouts["orig_tr"] = LayoutCfg(layers=[LayerCfg(role="original"), LayerCfg(role="translation")])
    prof = ProfileCfg(name="t", default_layout="orig_tr")
    song_tl = {"id": "s1", "start": 10.0, "end": 16.0, "type": "song", "onscreen": False, "align": 7,
               "orig": {"lang": "ja", "text": "こつんと街を打つ"}, "tr": {"zh-Hans": {"text": "轻敲街道"}}, "sources": ["a1"]}
    dlg_bot = {"id": "d1", "start": 12.0, "end": 15.0, "type": "dialogue", "onscreen": False,
               "orig": {"lang": "ja", "text": "こんにちは"}, "tr": {"zh-Hans": {"text": "你好"}}, "sources": ["c1"]}
    song_tr = {"id": "s2", "start": 20.0, "end": 24.0, "type": "song", "onscreen": False, "align": 9,
               "orig": {"lang": "ja", "text": "夕立にざわめく"}, "tr": {"zh-Hans": {"text": "骤雨喧哗"}}, "sources": ["a2"]}
    items = layout.build([song_tl, dlg_bot, song_tr], prof, cfg, "ja")
    # 左上角歌词与底部台词同时显示，不互相截断结束时间
    by_cue = {it["cue"]: it for it in items}
    assert by_cue["s1"]["end"] == 16.0 and by_cue["d1"]["start"] == 12.0

    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [])
    p_by = {p["item"]["cue"]: p for p in placed}
    assert p_by["s1"]["an"] == 7 and p_by["s1"]["x"] == 46 and p_by["s1"]["y"] == 46
    assert p_by["s2"]["an"] == 9 and p_by["s2"]["x"] == px - 46 and p_by["s2"]["y"] == 46

    out = tmp_path / "aligned.ass"
    ass.write(out, items, prof, cfg.render.styles, 16 / 9, [])
    evs = [l for l in out.read_text(encoding="utf-8-sig").splitlines() if l.startswith("Dialogue:")]
    assert any("{\\an7\\pos(46,46)}" in l and "こつんと街を打つ" in l for l in evs)
    assert any(f"{{\\an9\\pos({px - 46},46)}}" in l and "夕立にざわめく" in l for l in evs)


def test_vertical_info_slides_beside_sibling_and_centers_vertically():
    """1. 并排的竖排说明（如作词/作曲两列都在右侧贴边）：第二条应沿同侧顺延排在第一条旁边同高度，不飞到画面顶部正中；
    2. 超高大字竖排标题（如水都 新潟）：译文在原竖条高度内垂直居中。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    c1 = {"id": "q253", "start": 10.0, "end": 20.0, "type": "info", "onscreen": True,
          "rect": [0.9461, 0.5986, 0.9789, 0.8389],
          "orig": {"lang": "ja", "text": "作詞北原白秋"}, "tr": {"zh-Hans": {"text": "作词 北原白秋"}}, "sources": ["o1"]}
    c2 = {"id": "q254", "start": 10.0, "end": 20.0, "type": "info", "onscreen": True,
          "rect": [0.9273, 0.5986, 0.9586, 0.8389],
          "orig": {"lang": "ja", "text": "作曲 町田嘉章"}, "tr": {"zh-Hans": {"text": "作曲 町田嘉章"}}, "sources": ["o2"]}
    c3 = {"id": "q30", "start": 30.0, "end": 36.0, "type": "info", "onscreen": True,
          "rect": [0.8797, 0.4069, 0.9898, 0.9986],
          "orig": {"lang": "ja", "text": "水都 新潟"}, "tr": {"zh-Hans": {"text": "水都 新潟"}}, "sources": ["o3"]}
    items = layout.build([c1, c2, c3], prof, cfg, "ja")
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [])
    by = {p["item"]["cue"]: p for p in placed}
    b1, b2, b3 = by["q253"]["vbox"], by["q254"]["vbox"], by["q30"]["vbox"]
    # 1. q254 顺延排在 q253 左侧同一高度，不叠在一起、也不飞到顶部 (y=24)
    assert b2[1] == b1[1] and b2[1] > py * 0.5
    assert b2[0] + b2[2] <= b1[0]
    # 2. q30 垂直居中在 [0.4069, 0.9986] 范围内
    ref_mid = (0.4069 + 0.9986) / 2 * py
    box_mid = b3[1] + b3[3] / 2
    assert abs(box_mid - ref_mid) < 10


def test_drop_misread_keeps_more_complete_caption_and_crop_expands_for_big_single_char(tmp_path):
    """1) _drop_misread 不应把完整的双语/多行大标题（如「新日本風土記\\nSHIN NIHON FUDOKI」）因为重叠了较短的残缺英文子框而误杀；
    2) 大字号长停留的单字残框（毛笔书法大标题首字），save_crop 应向下扩大留白让 VLM 看全整块标题。"""
    import cv2
    import numpy as np
    from nyasub import lang
    from nyasub.fusion.fuse import _drop_misread
    from nyasub.sources import ocr

    ev_full = {"id": "o1577", "start": 3535.4, "end": 3541.3, "text": "新日本風土記\nSHIN NIHON FUDOKI",
               "text_local": "SHIN NIHON FUDOKI", "rect": [0.767, 0.545, 0.956, 0.978]}
    ev_part = {"id": "o1579", "start": 3537.0, "end": 3541.1, "text": "SHIN NIHON FUDOKI",
               "text_local": "SHIN NIHON FUDOKI", "rect": [0.712, 0.755, 0.947, 0.774]}
    _drop_misread([ev_full, ev_part], lang.get("ja"))
    assert not ev_full.get("dropped")

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ev_big = {"id": "o861", "start": 1796.8, "end": 1803.7, "text": "新", "lines": 1, "vertical": False,
              "rect": [0.074, 0.536, 0.209, 0.638]}
    out = tmp_path / "big.jpg"
    assert ocr.save_crop(img, ev_big, str(out))
    crop = cv2.imread(str(out))
    # 720p 下原框高约 73px，常规 0.8x pad 总高约 190px；大字单字残框向下扩 3.5x 后应 >= 300px
    assert crop.shape[0] >= 300


def test_fuse_does_not_hard_drop_short_qa_or_place_name_card():
    """短句（< 6 字）不做部分包含硬去重：
    1) 一问一答（「（取材者）全部？」vs 画面台词「全部」）放行交给 organize 大模型；
    2) 旁白顺口提到地名时，屏幕上的独立地名卡（「新潟港」）不被硬删。"""
    subs = [
        {"id": "c391", "start": 3085.5, "end": 3087.5, "text": "（取材者）全部？"},
        {"id": "c91", "start": 718.0, "end": 724.0, "text": "日本海に面し、信濃川が注ぐ新潟港。"},
    ]
    ocr = [
        _ocr("o1429", 3086.3, 3087.0, "全部"),
        _ocr("o488", 718.5, 724.4, "新潟港", rect=(0.70, 0.20, 0.88, 0.30)),
    ]
    out = fuse(subs, ocr, [], FUSION, lang.get("ja"), 3600)
    kept = {it["id"] for it in out["items"]}
    assert "o1429" in kept and not ocr[0].get("dup_of")
    assert "o488" in kept and not ocr[1].get("dup_of")


def test_decoupled_position_and_text_align(tmp_path):
    """画面停靠位置（align 1-9）与块内文字对齐（text_align）完全独立：
    1. 横排停靠左上角（align=7）同时设居中对齐（text_align='center'）→ 仍在左上角，但 ASS 用 \\an8 居中；
    2. 竖排多列（2 字 vs 4 字）支持顶对齐 / 垂直居中 / 底对齐。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")
    # 1. 横排：左上角 + 居中对齐
    c_h = {"id": "h1", "start": 1.0, "end": 4.0, "type": "song", "onscreen": False,
           "align": 7, "text_align": "center",
           "orig": {"lang": "ja", "text": "長い行\n短"}, "tr": {"zh-Hans": {"text": "比较长的一行歌词\n短行"}}, "sources": ["a1"]}
    px, py, _, placed_h = ass.place(layout.build([c_h], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])
    ph = placed_h[0]
    assert ph["an"] == 8 and ph["y"] == 46 and ph["x"] > 46 and ph["x"] < px / 3
    # 2. 竖排多列：顶对齐 / 垂直居中 / 底对齐
    ys = {}
    for ta in ("start", "center", "end"):
        c_v = {"id": f"v_{ta}", "start": 10.0, "end": 14.0, "type": "info", "onscreen": True,
               "vertical": True, "align": 6, "text_align": ta,
               "orig": {"lang": "ja", "text": "作詞\n北原白秋"}, "tr": {"zh-Hans": {"text": "作词\n北原白秋"}}, "sources": ["o1"]}
        _, _, _, pv = ass.place(layout.build([c_v], prof, cfg, "ja"), prof, cfg.render.styles, 16 / 9, [])
        # 右列第一个字“作”的 y 坐标
        ys[ta] = next(y for _, y, ch in pv[0]["vchars"] if ch == "作")
    assert ys["start"] < ys["center"] < ys["end"]
    assert abs((ys["center"] - ys["start"]) - (ys["end"] - ys["center"])) <= 2


def test_edited_translation_keeps_segments(sample):
    """只改了译文（把放错段的半句剪掉）：原文照没改过时一样整理（落在同一条字幕中间的“｜”合回去），
    和译文段数一样，照常分段——不会因为对不上整条变成一段、“｜”露在字里。"""
    from nyasub.core import pipeline, segments

    r = pipeline.Run(sample, config.Config(), pipeline.Options())
    r.results = {"fuse": {"items": [
        {"id": "c500", "src": "subs", "start": 2435.8, "end": 2438.5, "text": "ペーパーキットって富士市\n紙のまちなんで"},
        {"id": "c501", "src": "subs", "start": 2438.5, "end": 2443.0, "text": "富士市でやらない手はないな\n会社辞めたらやろうかなって思ってたんですね"}]}}
    orig = "ペーパーキットって富士市｜紙のまちなんで｜富士市でやらない手はないな 会社辞めたらやろうかなって思ってたんですね"
    tr = "纸模型套件嘛，富士市是纸之城｜在富士市做再合适不过了 我当时想，等辞职后就来做"
    cue = {"id": "q457", "start": 2435.8, "end": 2443.0, "type": "dialogue", "sources": ["c500", "c501"], "onscreen": False,
           "orig": {"lang": "ja", "text": orig}, "tr": {"zh-Hans": {"text": tr}}}
    out = r._tidy([cue], {"q457": {"tr": {"zh-Hans": tr}}})[0]
    assert segments.pieces(out["orig"]["text"]) == ["ペーパーキットって富士市　紙のまちなんで", "富士市でやらない手はないな 会社辞めたらやろうかなって思ってたんですね"]
    assert out["tr"]["zh-Hans"]["text"] == tr and segments.bars_ok(out) and len(out["parts"]) == 2


def test_track_region_follows_overlay_on_busy_background(tmp_path):
    """本地漏掉的字（补出来的）前后找时间：满是边缘、一直在变的背景上叠着一块字，2~5 秒在画面上。"""
    import cv2
    import numpy as np

    from nyasub.sources.ocr import track_region

    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    rng = np.random.default_rng(0)
    for i in range(80):
        img = rng.integers(0, 120, (360, 640, 3), dtype=np.uint8)  # 碎石一样的背景，每帧都不一样
        if 20 <= i < 50:
            cv2.putText(img, "SAYONARA", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 3)
        out.write(img)
    out.release()
    start, end = track_region(path, 3.5, [0.17, 0.68, 0.83, 0.86], aspect=16 / 9, window=8)
    assert abs(start - 2.0) <= 0.4 and abs(end - 5.0) <= 0.4


def test_refine_folds_duplicate_pieces_of_same_text():
    """本地切出的一小块单独复核成了整块字、或者只剩标题的一个字：并进认全的那条；不相干的、杂讯里的不并。"""
    from nyasub.llm.refine import fold_dups

    full = {"id": "o146", "start": 1199.07, "end": 1207.77, "text": "森のなかのふたり", "rect": [0.458, 0.731, 0.956, 0.862]}
    dup = {"id": "o147", "start": 1198.92, "end": 1207.72, "text": "森のなかのふたり", "rect": [0.459, 0.733, 0.952, 0.863]}
    one = {"id": "o148", "start": 1203.17, "end": 1207.37, "text": "森", "rect": [0.459, 0.732, 0.538, 0.806]}
    other = {"id": "o149", "start": 1200.0, "end": 1206.0, "text": "二人", "rect": [0.5, 0.75, 0.6, 0.8]}
    junk = {"id": "o200", "start": 1380.4, "end": 1384.2, "text": "シ\n16\n1\nルネサ", "rect": [0.308, 0.588, 0.359, 0.999], "dropped": "junk"}
    good = {"id": "v10", "start": 1380.4, "end": 1384.2, "text": "シ\n16\n1", "rect": [0.31, 0.584, 0.343, 0.774]}
    ev = [full, dup, one, other, junk, good]
    assert fold_dups(ev) == 2
    assert [e["id"] for e in ev] == ["o146", "o149", "o200", "v10"]
    assert full["start"] == 1198.92 and set(full["merged"]) == {"o147", "o148"}

    # 已确认的短字幕不能被并进未确认的大框长事件里
    unverified_big = {"id": "o280", "start": 1323.82, "end": 1333.52, "text": "よろしくお願いいたします",
                      "rect": [0.1375, 0.7306, 0.9148, 0.9861], "unverified": True}
    verified_cap = {"id": "o283", "start": 1330.02, "end": 1332.62, "text": "よろしくお願いいたします",
                    "rect": [0.2918, 0.9042, 0.7047, 0.9833]}
    ev2 = [unverified_big, verified_cap]
    assert fold_dups(ev2) == 0
    assert [e["id"] for e in ev2] == ["o280", "o283"]

    # 逐行先后渐显（o27 先出现 0.8s，o28 后出现且被复核读成两行、甚至被 track_region 往回拉早了 start）：
    # 按 start_local 识别为逐行渐显，从 o28 剥离 o27 那一行并恢复 o28 真实起点与框
    first_line = {"id": "o27", "start": 99.446, "end": 101.046, "text": "ここに", "kind": "caption",
                  "rect": [0.4516, 0.9028, 0.5547, 0.9847],
                  "pieces": [[0.4516, 0.9028, 0.5547, 0.9847, "ここに"]]}
    both_lines = {"id": "o28", "start": 99.446, "start_local": 100.246, "end": 101.096,
                  "text": "そうでしたか\nここに", "kind": "caption",
                  "rect": [0.4082, 0.8187, 0.598, 0.9847],
                  "pieces": [[0.4082, 0.8187, 0.598, 0.9056, "そうでしたか"]]}
    ev3 = [first_line, both_lines]
    assert fold_dups(ev3) == 0
    assert [e["id"] for e in ev3] == ["o27", "o28"]
    assert first_line["start"] == 99.446 and first_line["text"] == "ここに"
    assert both_lines["start"] == 100.246 and both_lines["text"] == "そうでしたか"
    assert "start_local" not in both_lines
    assert both_lines["rect"] == [0.4082, 0.8187, 0.598, 0.9056]

    # 同行跨卡片公共角标（#757：前一段为『水 BS4K』，o2489『BS4K』3581.448..3597.348，后一段 o2500 读为『日 BS4K』3588.748..3597.348）：
    # o2500 起点不能被拉早 7.3s，且 o2489 被裁回前一段 3581.448..3588.748 留给上一张卡
    shared_bs4k = {"id": "o2489", "start": 3581.448, "end": 3597.348, "text": "BS4K", "kind": "caption",
                   "rect": [0.125, 0.8792, 0.2219, 0.9431]}
    sun_bs4k = {"id": "o2500", "start": 3588.748, "start_local": 3588.748, "end": 3597.348, "text": "日 BS4K",
                "kind": "caption", "rect": [0.047, 0.832, 0.223, 0.956]}
    ev4 = [shared_bs4k, sun_bs4k]
    assert fold_dups(ev4) == 0
    assert sun_bs4k["start"] == 3588.748 and sun_bs4k["end"] == 3597.348
    assert shared_bs4k["start"] == 3581.448 and shared_bs4k["end"] == 3588.748


def test_music_mark_subtitle_does_not_stretch_cue():
    """「♬〜」字幕一挂十几秒，和片名并成一条时时间按片名的；只有它自己时照旧。"""
    from nyasub.llm.translate import make_cue

    music = {"id": "c133", "src": "subs", "start": 1193.334, "end": 1209.134, "text": "♬〜"}
    title = {"id": "o146", "src": "info", "start": 1199.065, "end": 1207.765, "text": "森のなかのふたり",
             "rect": [0.458, 0.731, 0.956, 0.862], "ocr_score": 0.985}
    c = make_cue([music, title], "森のなかのふたり", "森林中的两人", "zh-Hans", "info", "ja")
    assert (c["start"], c["end"]) == (1199.065, 1207.765) and c["sources"] == ["c133", "o146"]
    c = make_cue([music], "♬〜", "♬～", "zh-Hans", "song", "ja")
    assert (c["start"], c["end"]) == (1193.334, 1209.134)


def test_refine_miss_found_by_local_a_moment_later_not_added(tmp_path, monkeypatch):
    """模型在某一刻读到的字，本地隔一下（0.25 秒后）才认出来：不另补一条（找不到时间时按前后各 1 秒，译文会提前出来），
    本地那条的开始放宽到这一刻；同一位置换了一句的照样补。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 1, 3), round(t + 1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")
    bottle = {"id": "o619", "start": 2367.565, "end": 2368.165, "snap_t": 2367.715, "rect": [0.2852, 0.7722, 0.325, 0.8042],
              "text": "BACARDI", "vertical": False, "lines": 1, "crop": "crops/o619.jpg", "pieces": []}
    line = {"id": "o620", "start": 2367.965, "end": 2371.765, "snap_t": 2368.115, "rect": [0.364, 0.844, 0.631, 0.978],
            "text": "ここがないと多分\nだめになると思う", "vertical": False, "lines": 2, "pieces": [], "text_local": "x"}
    said = "ここがないと多分 / だめになると思う"

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                return {"items": [{"text": "BACARDI", "kind": "scene", "bbox": [285, 772, 325, 804]},
                                  {"text": said, "kind": "caption", "bbox": [363, 844, 635, 975]}]}
            if "ここがないと" in user:  # 补出的字幕要特写再读一遍作证
                return {"text": said, "kind": "caption"}
            return {"text": "BACARDI", "kind": "scene"}

    import nyasub.llm.client as client
    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    out = refine.refine_ocr([bottle, line], Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    assert not [e for e in out if e.get("found_by") == "vlm"]
    assert line["start"] == 2367.715 and line["end"] == 2371.765

    other = dict(line, id="o621", text="居場所がないと思う", start=2367.965)
    bottle.pop("text_local", None)
    out = refine.refine_ocr([dict(bottle), other], Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    assert [e["text"] for e in out if e.get("found_by") == "vlm"] == ["ここがないと多分\nだめになると思う"]


def test_dialogue_can_follow_its_screen_text():
    """画面上打出来的台词默认在底部；选了跟着那块画面字，就贴在那块字旁边，和底部同时说的另一句各放各的。"""
    cfg = config.Config()
    prof = ProfileCfg(name="t", default_layout="translation")

    def cue(i, text, near=None):
        return {"id": i, "start": 10.0, "end": 14.0, "type": "dialogue", "onscreen": True, "sources": [],
                "orig": {"lang": "ja", "text": "あ"}, "tr": {"zh-Hans": {"text": text}}, **({"near": near} if near else {})}

    left = [0.05, 0.2, 0.3, 0.3]  # 左边那个人的话
    items = layout.build([cue("q1", "左边的人说的话", left), cue("q2", "底部的一句")], prof, cfg, "ja")
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [])
    p = {x["item"]["cue"]: x for x in placed}
    assert p["q1"]["x"] < 0.5 * px and 0.3 * py < p["q1"]["y"] < 0.5 * py  # 贴在左上那块字下面
    assert p["q2"].get("x") is None and p["q2"]["item"]["end"] == 14.0     # 底部那句照常，时间不被截
    assert layout.build([cue("q3", "x", [0.5, 0.5, 0.4, 0.6])], prof, cfg, "ja")[0]["near"] is None  # 不像框的不算


def test_vlm_duplicate_of_local_caption_dropped():
    """视觉复核补出的字和本地认出的同一句（框不对、时间早了 1.4 秒）：丢掉补出的，以本地为准；别的补出来的照旧留着。"""
    local = dict(_ocr("o839", 3254.0, 3258.7, "命日にお経さ読んで\n参っとったんやけど", (0.3336, 0.8347, 0.6648, 0.9819)), kind="caption")
    dup = dict(_ocr("v207", 3252.6, 3254.4, "命日にお経さ読んで\n参っとったんやけど", (0.337, 0.605, 0.851, 0.707)),
               kind="caption", found_by="vlm")
    new = dict(_ocr("v208", 3260.0, 3262.0, "仏壇も変になっとる", (0.3, 0.85, 0.7, 0.97)), kind="caption", found_by="vlm")
    out = fuse([], [local, dup, new], [], FUSION, lang.get("ja"), 3600)
    assert [it["id"] for it in out["items"]] == ["o839", "v208"] and dup["dropped"] == "dup_vlm"


def test_glossary_enforced_for_every_type_and_short_names():
    from nyasub.llm.translate import restore_labels, term_misses

    terms = [{"src": "ミーちゃん", "tr": "牛奶", "type": "人名"}, {"src": "みーちゃん", "tr": "牛奶", "type": "人名"},
             {"src": "さしみこんにゃく", "tr": "刺身魔芋", "type": "物品"}, {"src": "中村", "tr": "中村", "type": "人名"}]
    cues = [{"orig": {"text": "ミーちゃん！"}, "tr": {"zh-Hans": {"text": "咪酱！"}}},
            {"orig": {"text": "もちろん　出来たて　さしみこんにゃく！"}, "tr": {"zh-Hans": {"text": "当然是刚做好的生鱼片魔芋！"}}},
            {"orig": {"text": "まーみー 豚肉ちょうだい"}, "tr": {"zh-Hans": {"text": "真美子 给我猪肉"}}},   # “みー”只是半截
            {"orig": {"text": "ばーちゃんと みーちゃんの家"}, "tr": {"zh-Hans": {"text": "奶奶和牛奶的家"}}},
            {"orig": {"text": "（中村）これがね…"}, "tr": {"zh-Hans": {"text": "这个啊……"}}},
            {"orig": {"text": "（妻は）図書館で働いてた"}, "tr": {"zh-Hans": {"text": "原本在图书馆工作"}}}]
    assert term_misses(cues, terms, "zh-Hans") == [(0, [("ミー", "牛奶")]), (1, [("さしみこんにゃく", "刺身魔芋")]),
                                                   (4, [("中村", "中村")])]
    restore_labels(cues, terms, "zh-Hans")
    assert cues[4]["tr"]["zh-Hans"]["text"] == "（中村）这个啊……"
    assert cues[5]["tr"]["zh-Hans"]["text"] == "原本在图书馆工作"   # 不是名字的标签不补


def test_vlm_text_read_slightly_outside_excluded_region_still_excluded():
    """台标下面的「私の居場所」实际在排除区里，模型给的框往下偏了一点、中心落到排除区外：大半在外扩一圈里，照样排除；
    底部的字幕、旁边的竖排字不受影响。"""
    from nyasub.llm.refine import read_items

    regions = [{"rect": [0.824, 0.025, 0.976, 0.181], "exclude": True}]
    raw = {"items": [{"text": "私の居場所", "kind": "caption", "bbox": [850, 188, 947, 227]},
                     {"text": "新日本風土記", "kind": "caption", "bbox": [824, 49, 968, 138]},
                     {"text": "居場所がないと思う", "kind": "caption", "bbox": [340, 914, 661, 980]},
                     {"text": "弱者の居場所がない社会", "kind": "scene", "bbox": [808, 353, 836, 891]}]}
    assert [it["text"] for it in read_items(raw, regions)] == ["居場所がないと思う", "弱者の居場所がない社会"]


def test_model_box_too_flat_for_its_text_is_clipped():
    """模型的框只框了字的下面一条（「回せ回せ回せ」）：扁得装不下这几个字，用本地的框；
    模型的框比本地的小但装得下（本地的框连着树叶，「とうとう」）：照用模型的框。"""
    from nyasub.llm.refine import _clipped

    asp = 16 / 9
    assert _clipped([0.389, 0.96, 0.61, 0.979], "回せ回せ回せ", False, asp)
    assert not _clipped([0.3836, 0.9069, 0.6133, 0.9792], "回せ回せ回せ", False, asp)
    assert not _clipped([0.444, 0.914, 0.556, 0.975], "とうとう", False, asp)
    assert not _clipped([0.45, 0.916, 0.551, 0.968], "この戸", False, asp)
    assert _clipped([0.90, 0.20, 0.905, 0.60], "縦書きの字幕です", True, asp)


def test_close_up_blacks_out_excluded_regions(tmp_path):
    """截大框的特写时四周多留的一圈会截到台标：排除区（外扩一圈）涂黑，模型就读不到台标、不会当成这块的字。"""
    import cv2
    import numpy as np

    from nyasub.llm import refine

    img = np.full((200, 400, 3), 255, np.uint8)
    path = tmp_path / "f.png"
    cv2.imwrite(str(path), img)
    regions = [{"rect": [0.8, 0.0, 1.0, 0.2], "exclude": True}, {"rect": [0.0, 0.0, 0.1, 0.1], "exclude": False}]
    plain = cv2.imread(refine._Frame(path, str(tmp_path), 400).crop([0.5, 0.15, 0.95, 0.6], "a"))
    masked = cv2.imread(refine._Frame(path, str(tmp_path), 400, mask=regions).crop([0.5, 0.15, 0.95, 0.6], "b"))
    assert plain.min() > 200
    assert masked[0, -1].max() < 30 and masked[-1, 0].min() > 200  # 右上角（台标）涂黑，别处不动


def test_exclude_region_is_spatial_only_and_keeps_same_text_elsewhere():
    """排除区只负责过滤该区域内的台标/角标，不按文字内容全局拉黑：
    画面其他区域出现与角标同名的剧集主标题（「奥出雲」）或包含地名的字时，特写确认照常生效，不能被标成 unverified。"""
    from nyasub.llm.refine import _apply_frame_groups, read_items

    regions = [{"rect": [0.824, 0.025, 0.976, 0.181], "exclude": True}]
    raw = {"items": [
        {"text": "新日本風土記 / 奥出雲", "kind": "caption", "bbox": [827, 30, 975, 176]},
        {"text": "奥出雲", "kind": "caption", "bbox": [758, 325, 876, 887]},
    ]}
    # 排除区里的台标被丢弃，但画面右侧的主标题「奥出雲」保留
    assert [it["text"] for it in read_items(raw, regions)] == ["奥出雲"]

    keep = {
        "id": "o15", "start": 107.91, "end": 115.21, "text": "奧出雲", "text_local": "奧出雲",
        "score": 0.875, "vertical": True, "rect": [0.7586, 0.325, 0.8766, 0.8875],
        "zone": "right", "lines": 1, "pieces": [[0.7625, 0.3306, 0.875, 0.8819, "奧出雲"]],
    }
    entries = [(0, "settle", [keep], keep, "奧出雲", "奥出雲", "caption", [0.7586, 0.325, 0.8766, 0.8875], 0.875)]
    rechecks = {(0, "g", 0): {"text": "奥出雲", "kind": "caption"}}
    n = {"recheck": 0, "kept_local": 0, "retimed": 0}
    _apply_frame_groups(entries, {"o15": keep["rect"]}, [], 16 / 9, "", 111.0, n, rechecks, 0)
    assert keep["text"] == "奥出雲"
    assert keep["kind"] == "caption"
    assert not keep.get("unverified")


def test_screen_only_narration_without_voice_is_info():
    """配乐时打在画面上的叙述（只有画面字、语音没念）是说明，不是旁白；画面字和语音念的一样的（烧进画面的旁白字幕）照旧是旁白。"""
    from nyasub.llm.translate import fix_type

    caption = {"src": "telop", "text": "今も子どもたちや鉄道ファンを笑顔に", "asr_hint": "おーい、お母さん。"}
    assert fix_type("narration", [caption]) == "info"
    assert fix_type("narration", [dict(caption, asr_hint="")]) == "info"
    voiced = dict(caption, asr_hint="今も子どもたちや鉄道ファンを笑顔にしています")
    assert fix_type("narration", [voiced]) == "narration"
    assert fix_type("narration", [{"src": "subs", "text": "午前６時。"}]) == "narration"
    assert fix_type("dialogue", [caption]) == "dialogue"


def test_terms_and_translations_with_kana_are_fixed_into_chinese():
    """术语表的译法夹着假名（「ヘビトンボ幼虫（孙太郎）」）：先改成中文；改不好的不再拿来统一译名（照它改只会把假名搬进译文）。
    最后译文里还有假名的，请模型只改那几处，分段 / 换行对不上、还留着假名的不收。"""
    from types import SimpleNamespace

    from nyasub.llm.translate import fix_leftover, fix_terms, term_misses

    class LLM:
        def __init__(self, answer):
            self.answer, self.calls = answer, []

        def chat_json(self, system, user):
            self.calls.append((system, user))
            return self.answer

    ja, zh = lang.get("ja"), lang.get("zh-Hans")
    terms = [{"src": "孫太郎", "reading": "まごたろう", "tr": "ヘビトンボ幼虫（孙太郎）", "type": "物品"},
             {"src": "ざざ虫", "tr": "ざざ虫（扎扎虫）", "type": "物品"},
             {"src": "慎也", "tr": "慎也さん", "type": "人名"},
             {"src": "天竜川", "tr": "天龙川", "type": "地名"},
             {"src": "孫太郎（ヘビトンボ）", "tr": "孙太郎（dobsonfly幼虫）", "type": "人名"},  # 没译出来的英文普通名词也算
             {"src": "ジャトコ前", "tr": "JATCO前", "type": "场所"}]                       # 大写的英文写法照常用
    llm = LLM({"terms": [{"id": "t1", "tr": "齿蛉幼虫（孙太郎）"}, {"id": "t2", "tr": "ざざ虫"}, {"id": "t4", "tr": "孙太郎（dobsonfly幼虫）"}]})
    fix_terms(llm, terms, ja, zh, "专有名词用俗名、学名")
    assert "专有名词用俗名、学名" in llm.calls[0][0] and "天竜川" not in llm.calls[0][1] and "JATCO" not in llm.calls[0][1]
    assert [t["tr"] for t in terms] == ["齿蛉幼虫（孙太郎）", "ざざ虫（扎扎虫）", "慎也さん", "天龙川",
                                        "孙太郎（dobsonfly幼虫）", "JATCO前"]  # 模型还写假名 / 英文的不收
    cues = [{"id": "q1", "orig": {"text": "ざざ虫を食べる　慎也さん"}, "tr": {"zh-Hans": {"text": "吃扎扎虫的慎也"}}},
            {"id": "q2", "orig": {"text": "これ 孫太郎"}, "tr": {"zh-Hans": {"text": "这是孙太郎"}}}]
    assert term_misses(cues, terms, "zh-Hans") == [(1, [("孫太郎", "齿蛉幼虫")])]  # 没改好的两条不拿来统一

    cues = [{"id": "q1", "orig": {"text": "ざざ虫で乾杯やわ"}, "tr": {"zh-Hans": {"text": "为ざざ虫干杯！"}}},
            {"id": "q2", "orig": {"text": "天竜川の｜ざざ虫"}, "tr": {"zh-Hans": {"text": "天龙川的｜ざざ虫"}}},
            {"id": "q3", "orig": {"text": "どうですか"}, "tr": {"zh-Hans": {"text": "怎么样"}}}]
    llm = LLM({"items": [{"id": "q1", "tr": "为扎扎虫干杯！"}, {"id": "q2", "tr": "天龙川的扎扎虫"}]})
    fix_leftover(llm, cues, terms, ja, zh, "zh-Hans", SimpleNamespace(project=SimpleNamespace(context="")))
    assert "q3" not in llm.calls[0][1] and "天竜川 → 天龙川" in llm.calls[0][1]
    assert [c["tr"]["zh-Hans"]["text"] for c in cues] == ["为扎扎虫干杯！", "天龙川的｜ざざ虫", "怎么样"]  # 分段对不上的不收


def test_settle_keeps_confident_local_text():
    """_settle 双模式校验：
    1) 默认 lock_local=False（配合 1920p 整帧 + 4K 特写 + 逐字禁脑补提示词）：直接采用特写确认的结果（含补回双列艺术字漏字、纠正本地高分错字）；
       特写为空（未读出）时保留高置信本地文字；三方全对不上标为没证据。
    2) lock_local=True（弱视觉模型保守模式）：本地有把握（>=0.9）时只允许模型补行首行尾或改形近字（_keep_local）。"""
    import numpy as np
    from nyasub.llm import refine
    from nyasub.llm.refine import _settle

    # 1) 默认 lock_local=False：直接采用整帧+特写确认结果（含仙台/飞驒 #38「日本人の記憶」、「千年の美」及本地高分错字修正）
    assert _settle("日本人の\n記憶", "日本人の\n記憶", "日本記憶", 0.976) == ("日本人の\n記憶", True)
    assert _settle("日本の記憶", "日本人の記憶", "日本記憶", 0.976) == ("日本人の記憶", True)
    assert _settle("日本記憶", "日本人の記憶", "日本記憶", 0.976) == ("日本人の記憶", True)
    assert _settle("千年の美", "千年の美", "千年美", 0.986) == ("千年の美", True)
    assert _settle("古川町観光協会", "古川町観光協会", "古川町视光協会", 0.945) == ("古川町観光協会", True)
    # 特写为空（未读出）时不盲信整帧单次幻觉；滚动字幕与低分三方冲突照旧保护
    assert _settle("これ以上のことはないべ", "", "これ以上のことはない", 0.992) == ("これ以上のことはない", True)
    assert _settle("NHKニュース 九州で", "", "ER", 0.959) == ("ER", True)
    assert _settle("三が日用の分に", "加熱用のわに", "加他用のbに", 0.709) == ("加熱用のわに", False)

    # 特写规划：取 VLM 框与本地框并集，并将同一时刻落在该框内的已识别子框（如 o70「日本人」）一并作为候选透传
    o70 = {"id": "o70", "start": 208.05, "end": 210.65, "text": "日本人", "text_local": "日本人",
           "rect": [0.5273, 0.0979, 0.6508, 0.5958], "vertical": True, "lines": 1, "score": 0.966}
    o71 = {"id": "o71", "start": 209.35, "end": 210.95, "text": "日本記憶",
           "rect": [0.3844, 0.0222, 0.7145, 0.9986], "vertical": True, "lines": 1, "score": 0.976}
    dummy_frame = object.__new__(refine._Frame)
    dummy_frame.img = np.zeros((100, 100, 3), dtype=np.uint8)
    captured = []
    dummy_frame.crop = lambda r, name: (captured.append(r) or "dummy.jpg")
    recheck_jobs = []
    visible = [(o70, o70["rect"]), (o71, o71["rect"])]
    boxes = {"o70": o70["rect"], "o71": o71["rect"]}
    n_stat = {"matched": 0, "merged": 0, "unseen": 0}
    refine._plan_frame_groups(
        dummy_frame, "k", [([o71], [{"text": "日本の記憶", "kind": "caption", "box": [0.475, 0.153, 0.617, 0.889]}])],
        set(), 16 / 9, n_stat, recheck_jobs, 0, visible=visible, boxes=boxes,
    )
    assert len(recheck_jobs) == 1
    assert captured[0] == [0.3844, 0.0222, 0.7145, 0.9986]  # 并集框不裁掉 o71 边缘
    assert recheck_jobs[0][2] == ["日本の記憶", "日本記憶", "日本人"]  # 同框可见子框 o70 一并列为候选

    # 2) lock_local=True（弱模型保守锁本地模式）：原有 _keep_local 保护完全保留
    assert _settle("鮭とは", "鮭とは", "鮭とば", 0.987, lock_local=True) == ("鮭とば", True)
    assert _settle("蓬間 正樹さん", "蓬間 正樹さん", "差間正樹さん", 0.998, lock_local=True) == ("差間正樹さん", True)
    two = "中嶋さんは凍みこんにゃくを作り続ける\n数少ない農家"
    assert _settle(two, two, "中嶋さんは凍みこんにゃく作りを守る\n数少ない農家", 0.997, lock_local=True) == \
        ("中嶋さんは凍みこんにゃく作りを守る\n数少ない農家", True)
    assert _settle("よう泳いできてくれたと思いました", "よう泳いできてくれたと思いました",
                   "よう泳いできてくれた思いました", 0.999, lock_local=True) == ("よう泳いできてくれた思いました", True)
    assert _settle("ひとり", "ひとり", "ひとり独身", 0.998, lock_local=True) == ("ひとり独身", True)
    assert _settle("ナマコ作り", "クチコの作り", "クチコ作り", 0.985, lock_local=True) == ("クチコ作り", True)
    m = "こんなんありますよ\n世の中に知らせたい"
    assert _settle(m, m, "世の中に知らしめたい", 1.0, lock_local=True) == ("こんなんありますよ\n世の中に知らしめたい", True)
    assert _settle(m, "世の中に知らせたい", "世の中に知らしめたい", 1.0, lock_local=True) == ("世の中に知らしめたい", True)
    m = "部長とか課長とかになったり\n「失敗したかな」とか"
    assert _settle(m, m, "「失敗したかな」とか言う時ある", 0.999, lock_local=True) == ("部長とか課長とかになったり\n「失敗したかな」とか言う時ある", True)
    assert _settle("これ以上のことはないべ", "これ以上のことはないべ", "これ以上のことはない", 0.992, lock_local=True) == ("これ以上のことはないべ", True)
    assert _settle("これ以上のことはないべ", "", "これ以上のことはない", 0.992, lock_local=True) == ("これ以上のことはない", True)
    assert _settle("カーブを曲がった", "カーブを曲がった", "カ一ブを曲がった", 0.984, lock_local=True) == ("カーブを曲がった", True)
    assert _settle("2019年 アイヌ施策推進法", "2019年 アイヌ施策推進法", "2019年アイ又施策推進法", 0.966, lock_local=True) == ("2019年 アイヌ施策推進法", True)
    assert _settle("NHKニュース 九州で", "", "ER", 0.959, lock_local=True) == ("ER", True)
    m = "映像技術　西田 彩華\n音響効果　河原 久美子"
    assert _settle(m, m, "西田彩華映像技術\n音響効果　河原 久美子", 0.997, moving=True) == (m, True)
    assert _settle(m, "映像技術", "西田彩華映像技術", 0.997, moving=True) == ("西田彩華映像技術", True)
    assert _settle("サヨナラまでの日々", "サヨナラまでの日々", "サヨナラ", 0.7) == ("サヨナラまでの日々", True)


def test_organize_restores_subtitle_lines_the_model_left_out():
    """整理时大模型整行漏抄了字幕（城崎温泉 q41：两行的「水鳥が快適に生息できる環境が／守られていると➡」只抄了第一行）：
    补回同一条字幕前一行的后面；括号里的说明、已经抄了的不动。"""
    from nyasub.llm.translate import apply_result

    chunk = [{"id": "c27", "src": "subs", "start": 189.62, "end": 193.52, "text": "水鳥が快適に生息できる環境が\n守られていると➡"},
             {"id": "c28", "src": "subs", "start": 193.52, "end": 196.0, "text": "下流の水田や湿地とともに➡"},
             {"id": "c29", "src": "subs", "start": 196.0, "end": 200.43, "text": "ラムサール条約に 登録されています｡"},
             {"id": "c30", "src": "subs", "start": 201.0, "end": 203.0, "text": "(げたの音)\nいい音ですね"}]
    result = {"cues": [{"src": ["c27", "c28", "c29"], "type": "narration",
                        "orig": "水鳥が快適に生息できる環境が｜下流の水田や湿地とともに｜ラムサール条約に 登録されています｡"},
                       {"src": ["c30"], "type": "dialogue", "orig": "いい音ですね"}]}
    cues, missing = apply_result(chunk, result, "zh-Hans", "ja")
    assert not missing
    assert cues[0]["orig"]["text"] == "水鳥が快適に生息できる環境が\n守られていると｜下流の水田や湿地とともに｜ラムサール条約に 登録されています｡"
    assert cues[1]["orig"]["text"] == "いい音ですね"   # 只是括号里的说明，整理有意拿掉的不补


def test_organize_drops_lines_its_sources_do_not_support():
    """整理把乱码“纠正”成一句台词（「加他用のbに」→「三が日用の分に」）：画面字里一半都对不上，不要；只是改了错字的照旧。"""
    items = [{"id": "o245", "src": "telop", "start": 672.0, "end": 673.6, "text": "加他用のbに"},
             {"id": "o244", "src": "telop", "start": 671.9, "end": 675.4, "text": "お正月用と年末用"},
             {"id": "o559", "src": "info", "start": 1165.0, "end": 1170.4, "text": "西和箕町の良さを\n全国に発信しよう"}]
    res = {"cues": [{"src": ["o245"], "type": "dialogue", "orig": "三が日用の分に"},
                    {"src": ["o244"], "type": "dialogue", "orig": "お正月用と年末用"},
                    {"src": ["o559"], "type": "info", "orig": "西和賀の良さを\n全国に発信しよう"}]}
    cues, missing = apply_result(items, res, "zh-Hans", "ja")
    assert not missing and [c["sources"] for c in cues] == [["o244"], ["o559"]]


def test_refine_frames_concurrency_preserves_exact_results(tmp_path, monkeypatch):
    """frame 模式并发复核：OpenAI 接口确实并发请求，且结果与串行完全一致。"""
    import copy
    import threading
    import time

    import cv2
    import numpy as np

    import nyasub.llm.client as client
    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((1080, 1920, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 1, 3), round(t + 1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    # 3 个时刻（其中第 1 帧放 2 条与本地差距大的字触发同帧并发特写），加 1 条本地漏检
    base_events = [
        {"id": "o1", "start": 10.0, "end": 12.0, "snap_t": 11.0, "rect": [0.1, 0.8, 0.4, 0.9], "text": "误认甲",
         "vertical": False, "lines": 1, "crop": "crops/o1.jpg", "pieces": [[0.1, 0.8, 0.4, 0.9, "误认甲"]]},
        {"id": "o2", "start": 10.0, "end": 12.0, "snap_t": 11.0, "rect": [0.5, 0.8, 0.8, 0.9], "text": "误认乙",
         "vertical": False, "lines": 1, "crop": "crops/o2.jpg", "pieces": [[0.5, 0.8, 0.8, 0.9, "误认乙"]]},
        {"id": "o3", "start": 20.0, "end": 22.0, "snap_t": 21.0, "rect": [0.1, 0.8, 0.5, 0.9], "text": "正字丙",
         "vertical": False, "lines": 1, "crop": "crops/o3.jpg", "pieces": [[0.1, 0.8, 0.5, 0.9, "正字丙"]]},
        {"id": "o4", "start": 30.0, "end": 32.0, "snap_t": 31.0, "rect": [0.1, 0.8, 0.5, 0.9], "text": "误认丁",
         "vertical": False, "lines": 1, "crop": "crops/o4.jpg", "pieces": [[0.1, 0.8, 0.5, 0.9, "误认丁"]]},
    ]

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class Fake:
        kind = "openai"

        def chat_json(self, system, user, images=None):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.05)
                if system == refine.READ_SYSTEM:
                    name = Path_name(images[0]["path"])
                    if name.startswith("000011000"):
                        return {"items": [
                            {"text": "正解甲", "kind": "caption", "bbox": [100, 800, 400, 900]},
                            {"text": "正解乙", "kind": "caption", "bbox": [500, 800, 800, 900]},
                            {"text": "招牌丁", "kind": "scene", "bbox": [150, 200, 450, 350]},
                        ]}
                    if name.startswith("000021000"):
                        return {"items": [{"text": "正字丙", "kind": "caption", "bbox": [100, 800, 500, 900]}]}
                    return {"items": [{"text": "正解丁", "kind": "caption", "bbox": [100, 800, 500, 900]}]}
                if "误认甲" in user:
                    return {"text": "正解甲", "kind": "caption"}
                if "误认乙" in user:
                    return {"text": "正解乙", "kind": "caption"}
                if "误认丁" in user:
                    return {"text": "正解丁", "kind": "caption"}
                return {"text": "招牌丁", "kind": "scene"}
            finally:
                with lock:
                    state["active"] -= 1

    def Path_name(p):
        import os
        return os.path.basename(p)

    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    cfg1 = Config()
    cfg1.ocr.refine_concurrency = 1
    out1 = refine.refine_ocr(copy.deepcopy(base_events), cfg1, str(tmp_path), None, video=str(video), size=(1920, 1080))
    assert state["peak"] == 1

    state["active"] = state["peak"] = 0
    cfg4 = Config()
    cfg4.ocr.refine_concurrency = 4
    out4 = refine.refine_ocr(copy.deepcopy(base_events), cfg4, str(tmp_path), None, video=str(video), size=(1920, 1080))
    assert state["peak"] >= 2
    assert out4 == out1


def test_refine_cross_frame_recheck_concurrency(tmp_path, monkeypatch):
    """跨帧特写并发：即使每帧只有 1 处特写，整批 12 帧里的特写也能跨帧并发且结果完全一致。"""
    import copy
    import os
    import threading
    import time

    import cv2
    import numpy as np

    import nyasub.llm.client as client
    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((1080, 1920, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 1, 3), round(t + 1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    # 4 个不同时刻，每帧各自只有 1 处差异很大的字（单帧内永远只能达到 1 并发）
    base_events = [
        {"id": f"e{i}", "start": i * 10.0, "end": i * 10.0 + 2.0, "snap_t": i * 10.0 + 1.0,
         "rect": [0.1, 0.8, 0.5, 0.9], "text": f"误认{i}", "vertical": False, "lines": 1,
         "crop": f"crops/e{i}.jpg", "pieces": [[0.1, 0.8, 0.5, 0.9, f"误认{i}"]]}
        for i in range(4)
    ]

    lock = threading.Lock()
    state = {"rc_active": 0, "rc_peak": 0}

    class FakeCross:
        kind = "openai"

        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                idx = int(os.path.basename(images[0]["path"]).split(".")[0]) // 10000
                return {"items": [{"text": f"正解{idx}", "kind": "caption", "bbox": [100, 800, 500, 900]}]}
            with lock:
                state["rc_active"] += 1
                state["rc_peak"] = max(state["rc_peak"], state["rc_active"])
            try:
                time.sleep(0.05)
                for i in range(4):
                    if f"误认{i}" in user:
                        return {"text": f"正解{i}", "kind": "caption"}
                return {"text": "", "kind": "caption"}
            finally:
                with lock:
                    state["rc_active"] -= 1

    monkeypatch.setattr(client, "LLM", lambda *a, **k: FakeCross())
    cfg1 = Config()
    cfg1.ocr.refine_concurrency = 1
    out1 = refine.refine_ocr(copy.deepcopy(base_events), cfg1, str(tmp_path), None, video=str(video), size=(1920, 1080))
    assert state["rc_peak"] == 1

    state["rc_active"] = state["rc_peak"] = 0
    cfg4 = Config()
    cfg4.ocr.refine_concurrency = 4
    out4 = refine.refine_ocr(copy.deepcopy(base_events), cfg4, str(tmp_path), None, video=str(video), size=(1920, 1080))
    assert state["rc_peak"] >= 2
    assert out4 == out1


def test_refine_crop_concurrency_and_cancel_and_cli_serial(tmp_path, monkeypatch):
    """crop 模式并发一致、取消事件及时中断排队任务，以及本机 CLI 保持串行。"""
    import copy
    import threading
    import time

    import cv2
    import numpy as np
    import pytest

    import nyasub.llm.client as client
    from nyasub import env
    from nyasub.core.config import Config
    from nyasub.llm import refine, refine_crop
    from nyasub.sources import media

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((720, 1280, 3), 120, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    crops = tmp_path / "crops"
    crops.mkdir()
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    base_events = []
    for i in range(4):
        (crops / f"e{i}.jpg").write_bytes(b"img%d" % i)
        base_events.append({
            "id": f"e{i}", "start": i * 10.0, "end": i * 10.0 + 2.0, "snap_t": i * 10.0 + 1.0,
            "rect": [0.1, 0.8, 0.4, 0.9], "snap_rect": [0.1, 0.8, 0.4, 0.9],
            "text": f"错字{i}", "vertical": False, "lines": 1, "crop": f"crops/e{i}.jpg",
        })

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class FakeCrop:
        kind = "openai"

        def chat_json(self, system, user, images=None):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.05)
                # 根据 hint 里的 "错字N" 精准返回
                for i in range(4):
                    if f"错字{i}" in user:
                        return {"items": [{"no": 1, "text": f"正字{i}", "kind": "scene"}]}
                return {"items": [{"no": 1, "text": "未知", "kind": "scene"}]}
            finally:
                with lock:
                    state["active"] -= 1

    monkeypatch.setattr(client, "LLM", lambda *a, **k: FakeCrop())
    cfg1 = Config()
    cfg1.ocr.refine_concurrency = 1
    out1 = refine_crop.refine_ocr(copy.deepcopy(base_events), cfg1, str(tmp_path), None, batch=1,
                                  video=str(video), context=True, boxed=True)
    assert state["peak"] == 1

    state["active"] = state["peak"] = 0
    cfg4 = Config()
    cfg4.ocr.refine_concurrency = 4
    out4 = refine_crop.refine_ocr(copy.deepcopy(base_events), cfg4, str(tmp_path), None, batch=1,
                                  video=str(video), context=True, boxed=True)
    assert state["peak"] >= 2
    assert out4 == out1

    # 本机 CLI（agy / codex）自动保持串行
    class FakeCli:
        kind = "agy"

    assert refine.refine_workers(cfg4, FakeCli()) == 1

    # 取消信号可及时中断 parallel_map
    cancel_ev = threading.Event()
    started = threading.Event()

    def slow_job(x):
        started.set()
        for _ in range(40):
            env.check_cancel()
            time.sleep(0.02)
        return x

    env.set_cancel(cancel_ev)
    try:
        threading.Timer(0.05, cancel_ev.set).start()
        with pytest.raises(env.Cancelled):
            refine.parallel_map(list(range(8)), slow_job, workers=4)
        assert started.is_set()
    finally:
        env.set_cancel(None)


def test_refine_skip_small_scene_option(tmp_path, monkeypatch):
    """开启 refine_skip_small_scene 后：整帧已判为 scene 且字很小的条不再发特写请求，小字 caption 照常特写复核。"""
    import copy

    import cv2
    import numpy as np

    import nyasub.llm.client as client
    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((1080, 1920, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 1, 3), round(t + 1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    # 本地已有 1 条与整帧一致的小字 scene；同一帧模型另外新读出 1 条小字 scene 和 1 条小字 caption
    base_events = [
        {"id": "o1", "start": 10.0, "end": 12.0, "snap_t": 11.0, "rect": [0.1, 0.2, 0.25, 0.22],
         "text": "神社絵馬", "vertical": False, "lines": 1, "crop": "crops/o1.jpg",
         "pieces": [[0.1, 0.2, 0.25, 0.22, "神社絵馬"]]},
    ]
    recheck_calls = []

    class Fake:
        kind = "openai"

        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                return {"items": [
                    {"text": "神社絵馬", "kind": "scene", "bbox": [100, 200, 250, 220]},
                    {"text": "遠景看板", "kind": "scene", "bbox": [600, 200, 750, 220]},
                    {"text": "小字旁白", "kind": "caption", "bbox": [200, 880, 500, 905]},
                ]}
            recheck_calls.append(user)
            if "小字旁白" in user:
                return {"text": "小字旁白", "kind": "caption"}
            if "遠景看板" in user:
                return {"text": "遠景看板", "kind": "scene"}
            return {"text": "神社絵馬", "kind": "scene"}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())

    # 默认关闭：3 处小字均触发特写
    cfg_off = Config()
    assert cfg_off.ocr.refine_skip_small_scene is False
    out_off = refine.refine_ocr(copy.deepcopy(base_events), cfg_off, str(tmp_path), None, video=str(video), size=(1920, 1080))
    assert len(recheck_calls) == 3

    # 开启后：小字 scene（o1 与漏检的「遠景看板」）跳过特写但仍保留条目，只有 caption 触发特写
    recheck_calls.clear()
    cfg_on = Config()
    cfg_on.ocr.refine_skip_small_scene = True
    out_on = refine.refine_ocr(copy.deepcopy(base_events), cfg_on, str(tmp_path), None, video=str(video), size=(1920, 1080))
    assert len(recheck_calls) == 1 and "小字旁白" in recheck_calls[0]
    assert sorted((e["text"], e.get("kind")) for e in out_on) == [
        ("小字旁白", "caption"), ("神社絵馬", "scene"), ("遠景看板", "scene"),
    ]
    assert len(out_on) == len(out_off)


def test_vlm_bbox_drift_and_bloat_do_not_override_accurate_local_box(tmp_path, monkeypatch):
    """本地已认全文字时，以 DBNet 本地框为几何真相：
    - VLM 框向右虚大（o18 模型）不撑大框，也不误触发 track_region 拉长结束时间；
    - VLM 框整帧上偏（o378 模型）不把框往上拉偏；
    - 花字标题本地只认出一小截、VLM 补全整句时，仍采用 VLM 框并触发 track_region。"""
    import cv2
    import numpy as np

    from nyasub.core.config import Config
    from nyasub.llm import client, refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((720, 1280, 3), 90, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    retimed = []
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (retimed.append(round(t, 1)) or (t - 1.5, t + 1.5)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    events = [
        {"id": "o18", "start": 84.038, "end": 88.338, "snap_t": 84.188,
         "rect": [0.3148, 0.8986, 0.6828, 0.9889], "text": "清めたまえ祓いたまえ",
         "vertical": False, "lines": 1, "score": 0.988,
         "pieces": [[0.3148, 0.8986, 0.6828, 0.9889, "清めたまえ祓いたまえ"]]},
        {"id": "o378", "start": 2168.038, "end": 2171.238, "snap_t": 2168.188,
         "rect": [0.2477, 0.9014, 0.7539, 0.9833], "text": "平穏な日々台風などの来ないこと",
         "vertical": False, "lines": 1, "score": 1.0,
         "pieces": [[0.2477, 0.9014, 0.7539, 0.9833, "平穏な日々台風などの来ないこと"]]},
        {"id": "o99", "start": 500.0, "end": 502.0, "snap_t": 501.0,
         "rect": [0.55, 0.75, 0.65, 0.88], "text": "たり",
         "vertical": False, "lines": 1, "score": 0.85,
         "pieces": [[0.55, 0.75, 0.65, 0.88, "たり"]]},
    ]

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                s = str(images)
                if "000084188" in s:
                    return {"items": [{"text": "清めたまえ、祓いたまえ", "kind": "caption", "bbox": [321, 879, 827, 987]}]}
                if "002168188" in s:
                    return {"items": [{"text": "平穏な日々 台風などの来ないこと", "kind": "caption", "bbox": [251, 852, 739, 928]}]}
                return {"items": [{"text": "森のなかのふたり", "kind": "caption", "bbox": [200, 700, 700, 900]}]}
            return {"text": "森のなかのふたり", "kind": "caption"}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    cfg_local_box = Config()
    cfg_local_box.ocr.refine_vlm_box = False
    out = {e["id"]: e for e in refine.refine_ocr(events, cfg_local_box, str(tmp_path), None, video=str(video), size=(1280, 720))}
    assert out["o18"]["rect"] == [0.3148, 0.8986, 0.6828, 0.9889]
    assert out["o18"]["end"] == 88.338
    assert out["o378"]["rect"] == [0.2477, 0.9014, 0.7539, 0.9833]
    assert out["o378"]["end"] == 2171.238
    assert out["o99"]["rect"] == [0.2, 0.7, 0.7, 0.9]
    assert retimed == [501.0]
    # 单字漏检补成两字大标题（「り」→「祟り」）：同样判定为 VLM 补字，采用 VLM 框
    assert refine._vlm_expanded("祟り", "り")
    assert not refine._vlm_expanded("鮭とば", "鮭とは")


def test_prefiltered_ruby_does_not_steal_vlm_box_and_merge_maintains_rect():
    """多行标题（o29 + o31）伴随完全落在 VLM 大框内的振假名（o30, prefiltered）：
    1. match_moment 中 o30 不以 overlap=1.0 截胡 VLM 框；
    2. _merge_into 合并后同步更新 rect、crop_rect、zone，维持数据结构不变量。"""
    from nyasub.llm.refine import _merge_into, match_moment

    o29 = {"id": "o29", "start": 122.338, "end": 129.438, "rect": [0.1812, 0.6528, 0.4742, 0.8333],
           "text": "入らずの森", "vertical": False, "lines": 1, "pieces": [[0.1812, 0.6528, 0.4742, 0.8333, "入らずの森"]]}
    o30 = {"id": "o30", "start": 122.338, "end": 129.438, "rect": [0.5172, 0.7583, 0.5617, 0.8097],
           "text": "モリ", "vertical": False, "lines": 1, "prefiltered": True}
    o31 = {"id": "o31", "start": 122.338, "end": 129.438, "rect": [0.3273, 0.7917, 0.5875, 0.9528],
           "text": "畏れの杜", "vertical": False, "lines": 1, "pieces": [[0.3273, 0.7917, 0.5875, 0.9528, "畏れの杜"]]}
    items = [{"text": "入らずの\n眠れの杜", "kind": "caption", "box": [0.205, 0.697, 0.579, 0.942]}]
    visible = [(e, e["rect"]) for e in (o29, o30, o31)]
    groups, misses = match_moment(items, visible, {"o29", "o31"})
    assert misses == []
    assert len(groups) == 1
    evs, its = groups[0]
    assert [e["id"] for e in evs] == ["o29", "o31"]
    assert len(its) == 1 and its[0]["text"] == "入らずの\n眠れの杜"

    _merge_into(o29, [o31])
    assert o29["rect"] == [0.1812, 0.6528, 0.5875, 0.9528]
    assert o29["crop_rect"] == [0.1812, 0.6528, 0.5875, 0.9528]
    assert len(o29["pieces"]) == 2


def test_stage_b_motion_vertical_and_merge_rect():
    """阶段 B：
    1. 淡入/淡出导致首尾帧位移但中段静止的字幕不再误判为 moving；真正持续滚动字幕仍判 moving；
    2. 即使 moving=True，_merge_into 合并多行/多列时仍更新 rect 为并集；
    3. 双列紧邻竖排横切碎片（作作/曲詞/町北/田原）重组为 1 个 vertical=True 候选框。"""
    from nyasub.llm.refine import _merge_into, merge_2col_vertical_slices
    from nyasub.sources.ocr import Track, _motion

    # 1a. 静止淡入/淡出字幕：第 0 帧偏上、中段完全静止、最后 1 帧偏下 -> 不应判 moving
    tr_static = Track(1, 0.0, {"rect": (100, 100, 140, 220), "text": "冬潮", "score": 0.95, "vertical": True})
    for k in range(1, 8):
        tr_static.add(k * 0.5, {"rect": (100, 100, 140, 700), "text": "冬潮の哭けととどろく", "score": 0.98, "vertical": True})
    tr_static.add(4.0, {"rect": (100, 500, 140, 700), "text": "夜の宿", "score": 0.9, "vertical": True})
    assert _motion(tr_static, (0, 0, 1920, 1080)) is None

    # 1b. 真正匀速上滚的片尾字幕 -> 应判 moving
    tr_scroll = Track(2, 0.0, {"rect": (600, 900, 1000, 940), "text": "制作 著作", "score": 0.95, "vertical": False})
    for k in range(1, 9):
        y = 900 - k * 45
        tr_scroll.add(k * 0.5, {"rect": (600, y, 1000, y + 40), "text": "制作 著作", "score": 0.95, "vertical": False})
    assert _motion(tr_scroll, (0, 0, 1920, 1080)) is not None

    # 2. moving=True 时 _merge_into 依然更新 rect 并集
    a = {"id": "o319", "start": 10.0, "end": 18.0, "rect": [0.048, 0.142, 0.102, 0.938], "text": "こいし", "vertical": True, "moving": True}
    b = {"id": "o320", "start": 10.0, "end": 18.0, "rect": [0.105, 0.150, 0.156, 0.876], "text": "死んだ父さま", "vertical": True}
    _merge_into(a, [b])
    assert a["rect"] == [0.048, 0.142, 0.156, 0.938]

    # 3. 双列竖排横切碎片重组
    evs = [
        {"id": "o575", "start": 1.0, "end": 8.0, "rect": [0.929, 0.603, 0.977, 0.654], "text": "作作", "vertical": False, "score": 0.9},
        {"id": "o576", "start": 1.0, "end": 7.5, "rect": [0.930, 0.635, 0.977, 0.685], "text": "曲詞", "vertical": False, "score": 0.9},
        {"id": "o577", "start": 1.0, "end": 8.0, "rect": [0.928, 0.685, 0.977, 0.735], "text": "町北", "vertical": False, "score": 0.9},
        {"id": "o578", "start": 1.0, "end": 8.0, "rect": [0.928, 0.715, 0.978, 0.768], "text": "田原", "vertical": False, "score": 0.9},
    ]
    merged_n = merge_2col_vertical_slices(evs, aspect=16 / 9)
    assert merged_n == 3 and len(evs) == 1 and evs[0]["vertical"] is True


def test_stage_b_layout_cards_dup_guard_and_reading_order():
    """阶段 B：版面卡片聚类（同生同灭合并 / 逐行渐显保留 / 远距不并 / 振假名不并）、dup_of 短人名条保护、说明行序校验。"""
    from nyasub import lang
    from nyasub.core.config import FusionCfg
    from nyasub.fusion.fuse import _group_layout_cards, fuse
    from nyasub.llm.translate import _fix_info_line_order

    # 1. 版面卡片聚类
    evs = [
        # 同生同灭紧邻两行（如 #q433）-> 合并为 1 卡，且按 y 从上到下
        {"id": "o785", "start": 10.2, "end": 20.0, "rect": [0.015, 0.815, 0.748, 0.932], "text": "北陸以北では自然林がある", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
        {"id": "o784", "start": 10.0, "end": 20.0, "rect": [0.017, 0.733, 0.319, 0.835], "text": "秋田県男鹿市", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
        # 逐行渐显（起点差 3.0s，同灭）-> 保持分开，不剧透
        {"id": "o1", "start": 30.0, "end": 38.0, "rect": [0.20, 0.78, 0.60, 0.85], "text": "酒田甚句", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
        {"id": "o2", "start": 33.0, "end": 38.0, "rect": [0.20, 0.85, 0.70, 0.92], "text": "北前船の時代の繁栄を歌う", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
        # 地图远距地标（如 #q295，间距 > 1.5x 字高）-> 保持分开
        {"id": "o560", "start": 50.0, "end": 55.0, "rect": [0.826, 0.715, 0.884, 0.758], "text": "新潟港", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
        {"id": "o559", "start": 50.0, "end": 55.0, "rect": [0.840, 0.831, 0.878, 0.860], "text": "新潟県", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
        # 振假名小字在汉字上方 -> 不并入卡片
        {"id": "o35", "start": 70.0, "end": 75.0, "rect": [0.40, 0.72, 0.55, 0.75], "text": "はたたがみ", "vertical": False, "lines": 1, "score": 0.95, "zone": "bottom"},
        {"id": "o36", "start": 70.0, "end": 75.0, "rect": [0.40, 0.75, 0.55, 0.83], "text": "霹靂神", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom"},
    ]
    grouped = _group_layout_cards(evs)
    texts = [e["text"] for e in grouped]
    assert "秋田県男鹿市\n北陸以北では自然林がある" in texts
    assert "酒田甚句" in texts and "北前船の時代の繁栄を歌う" in texts
    assert "新潟港" in texts and "新潟県" in texts
    assert "霹靂神" in texts and "はたたがみ" in texts

    # 2. dup_of 不吞掉嵌入长旁白中的非底部居中短人名条（如 #q192 o333）
    subs = [{"id": "c104", "start": 100.0, "end": 106.0, "text": "四十物正子さんが作っているのは昆布締め。"}]
    ocrs = [{"id": "o333", "start": 100.0, "end": 105.0, "rect": [0.129, 0.718, 0.399, 0.832],
             "text": "四十物 正子さん", "vertical": False, "lines": 1, "score": 0.98, "zone": "bottom", "kind": "caption"}]
    fused = fuse(subs, ocrs, [], FusionCfg().model_dump(), lang.get("ja"), duration=600.0)
    assert any(it["id"] == "o333" for it in fused["items"])
    assert not ocrs[0].get("dup_of")

    # 3. _fix_info_line_order 纠正倒序的上下两行说明字
    srcs = [
        {"id": "o559", "src": "info", "rect": [0.840, 0.831, 0.878, 0.860], "text": "新潟県", "zone": "bottom"},
        {"id": "o560", "src": "info", "rect": [0.826, 0.715, 0.884, 0.758], "text": "新潟港", "zone": "bottom"},
    ]
    assert _fix_info_line_order("新潟県\n新潟港", srcs) == "新潟港\n新潟県"


def test_organize_visual_skips_split_labels_and_multiselect_merge_block(tmp_path):
    """议题 7：
    1) organize 带真实参考画面（has_visual=True）时信任模型看图合好的分栏卡片，不再被盲几何 split_labels 劈碎；无画面（has_visual=False）时照旧兜底拆分；
    2) Store.add_merge_op 支持跨行多选（中间夹了旁白）合并整块：同时刻画面字按从上到下、从左到右排好，保留合并前单条编辑，生成并集外框 rect，且一步 Ctrl+Z 完整撤销。"""
    from nyasub.core import edits as edits_mod
    from nyasub.llm.translate import apply_result

    chunk = [
        {"id": "o2504", "src": "ocr", "start": 3597.85, "end": 3605.95, "text": "火", "rect": [0.5148, 0.1556, 0.5758, 0.2639]},
        {"id": "o2507", "src": "ocr", "start": 3597.85, "end": 3605.95, "text": "夜11:15\nウルトラQ\n4Kリマスター版",
         "rect": [0.6281, 0.1639, 0.8211, 0.5069]},
    ]
    llm_res = {"cues": [{"src": ["o2504", "o2507"], "type": "info", "orig": "火 夜11:15\nウルトラQ\n4Kリマスター版"}], "drop": []}

    cues_vis, miss_vis = apply_result(chunk, llm_res, "zh-Hans", "ja", has_visual=True)
    assert miss_vis == [] and len(cues_vis) == 1
    assert cues_vis[0]["sources"] == ["o2504", "o2507"]

    cues_blind, _ = apply_result(chunk, llm_res, "zh-Hans", "ja", has_visual=False)
    assert len(cues_blind) == 2

    # 编辑器多选整块合并（含非相邻跨旁白 + 合并前改过单条译文 + 一步撤销）
    base_cues = [
        {"id": "q1", "start": 3597.85, "end": 3605.95, "type": "info", "sources": ["o2507"], "onscreen": True,
         "rect": [0.6281, 0.1639, 0.8211, 0.5069], "orig": {"lang": "ja", "text": "夜11:15\nウルトラQ"},
         "tr": {"zh-Hans": {"text": "晚11:15\n《奥特Q》"}}, "flags": [], "review": "todo"},
        {"id": "q2", "start": 3598.52, "end": 3601.54, "type": "narration", "sources": ["a881"], "onscreen": False,
         "orig": {"lang": "ja", "text": "最新のアニメから"}, "tr": {"zh-Hans": {"text": "从最新动画"}}, "flags": [], "review": "todo"},
        {"id": "q3", "start": 3597.85, "end": 3605.95, "type": "info", "sources": ["o2504"], "onscreen": True,
         "rect": [0.5148, 0.1556, 0.5758, 0.2639], "orig": {"lang": "ja", "text": "火"},
         "tr": {"zh-Hans": {"text": "火曜"}}, "flags": [], "review": "todo"},
    ]
    store = edits_mod.Store(tmp_path)
    store.set_fields("q3", {"tr": {"zh-Hans": "周二"}})
    cur = edits_mod.apply(base_cues, store.load(), "ja")
    head_id = store.add_merge_op(cur, ["q1", "q3"])
    assert head_id == "q3"  # 同一时刻 x 更靠左的『火』(0.5148) 排在『夜11:15』(0.6281) 前面
    merged = edits_mod.apply(base_cues, store.load(), "ja")
    assert [c["id"] for c in merged] == ["q3", "q2"]
    assert merged[0]["tr"]["zh-Hans"]["text"] == "周二\n晚11:15\n《奥特Q》"
    assert merged[0]["rect"] == [0.5148, 0.1556, 0.8211, 0.5069]

    # 一步 Ctrl+Z 撤销后完整还原合并前的 3 条与 q3 的单条编辑
    store.undo()
    undone = edits_mod.apply(base_cues, store.load(), "ja")
    assert len(undone) == 3
    assert next(c for c in undone if c["id"] == "q3")["tr"]["zh-Hans"]["text"] == "周二"


def test_full_frame_kind_authority_unseen_boxed_frame_and_caption_not_junk(tmp_path, monkeypatch):
    """议题 7 第 1、3 点不变量：
    1) 整帧已检出项（settle / recheck / 漏检补出）的 kind 完全由整帧权威决定，局部特写 RECHECK_SYSTEM 仅核对笔画，绝不把整帧判准的 caption（如『世界ネコ歩き』『ニッポン』『未来へ』）翻成 scene；
    2) 整帧漏检的本地框（mode='unseen'）必须同时传入『整帧画面（红框标出目标位置）』+『红框处的放大特写』（UNSEEN_RECHECK_SYSTEM），保证 kind 始终基于整帧判断；
    3) 经整帧确认为 kind='caption' 的短英文/数字叠加字幕（如『BS4K』『Travel』『14:47:16』）不再被误标为 dropped='junk'，而 scene 或未确认为 caption 的短外文招牌/噪点照旧按 junk 过滤。"""
    import cv2
    import numpy as np

    import nyasub.llm.client as client
    from nyasub import lang
    from nyasub.core.config import Config
    from nyasub.fusion.fuse import fuse, prefilter
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 120, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 1, 3), round(t + 1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    events = [
        # o9：本地漏了猫图形字（世界歩き -> 世界ネコ歩き），触发 settle 特写
        {"id": "o9", "start": 0.0, "end": 5.2, "snap_t": 0.9, "rect": [0.715, 0.395, 0.890, 0.455],
         "text": "世界歩き", "vertical": False, "lines": 1, "score": 0.96, "zone": "top",
         "pieces": [[0.715, 0.395, 0.890, 0.455, "世界歩き"]]},
        # o15：小字高 < SMALL_LINE（0.025 < 0.035），触发 small_recheck 特写
        {"id": "o15", "start": 0.0, "end": 5.2, "snap_t": 0.9, "rect": [0.730, 0.700, 0.805, 0.725],
         "text": "ニッポン", "vertical": False, "lines": 1, "score": 0.99, "zone": "bottom",
         "pieces": [[0.730, 0.700, 0.805, 0.725, "ニッポン"]]},
        # o12 / o20：复核前被 prefilter 预标为 junk 的短英文/数字叠加字幕
        {"id": "o12", "start": 0.0, "end": 5.2, "snap_t": 0.9, "rect": [0.433, 0.540, 0.578, 0.650],
         "text": "BS4K", "vertical": False, "lines": 1, "score": 1.0, "zone": "middle",
         "pieces": [[0.433, 0.540, 0.578, 0.650, "BS4K"]]},
        {"id": "o20", "start": 6.0, "end": 11.0, "snap_t": 7.0, "rect": [0.350, 0.420, 0.650, 0.520],
         "text": "Travel", "vertical": False, "lines": 1, "score": 1.0, "zone": "middle",
         "pieces": [[0.350, 0.420, 0.650, 0.520, "Travel"]]},
        # o_unseen：整帧未检出，走 unseen 分支，必须收到带红框整帧 + 放大特写
        {"id": "o_unseen", "start": 0.0, "end": 5.2, "snap_t": 0.9, "rect": [0.120, 0.200, 0.240, 0.260],
         "text": "営業中", "vertical": False, "lines": 1, "score": 0.95, "zone": "top",
         "pieces": [[0.120, 0.200, 0.240, 0.260, "営業中"]]},
        # o_sign：真实街边英文短词（整帧判为 scene），融合阶段仍须作为 junk 丢弃
        {"id": "o_sign", "start": 0.0, "end": 5.2, "snap_t": 0.9, "rect": [0.020, 0.200, 0.090, 0.250],
         "text": "EXIT", "vertical": False, "lines": 1, "score": 0.98, "zone": "top",
         "pieces": [[0.020, 0.200, 0.090, 0.250, "EXIT"]]},
    ]
    ja = lang.get("ja")
    prefilter(events, 60.0, ja)
    assert events[2]["dropped"] == "junk" and events[3]["dropped"] == "junk"

    calls = []

    class FakeVLM:
        def chat_json(self, system, user, images=None):
            labels = [im.get("label") for im in (images or ())]
            if system == refine.UNSEEN_RECHECK_SYSTEM:
                ctx_img = cv2.imread(images[0]["path"])
                # 验证整帧图上确实画出了红色标注框
                red_px = ((ctx_img[:, :, 2] > 200) & (ctx_img[:, :, 1] < 90)).sum()
                calls.append(("unseen", labels, int(red_px)))
                return {"text": "営業中", "kind": "scene"}
            if system == refine.RECHECK_SYSTEM:
                calls.append(("recheck", labels, user))
                # 故意返回 scene 字段，验证即使模型多返回了 kind='scene' 也绝不污染整帧已判准的 caption
                if "世界" in user:
                    return {"text": "世界ネコ歩き", "kind": "scene"}
                if "ニッポン" in user:
                    return {"text": "ニッポン", "kind": "scene"}
                return {"text": "14:47:16", "kind": "scene"}
            return {"items": [
                {"text": "世界ネコ歩き", "kind": "caption", "bbox": [715, 395, 890, 455]},
                {"text": "ニッポン", "kind": "caption", "bbox": [730, 700, 805, 725]},
                {"text": "BS4K", "kind": "caption", "bbox": [433, 540, 578, 650]},
                {"text": "Travel", "kind": "caption", "bbox": [350, 420, 650, 520]},
                {"text": "EXIT", "kind": "scene", "bbox": [20, 200, 90, 250]},
                {"text": "14:47:16", "kind": "caption", "bbox": [820, 50, 960, 100]},
            ]}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: FakeVLM())
    refined = refine.refine_ocr(events, Config(), str(tmp_path), None, video=str(video), size=(3840, 2160))
    by_id = {e["id"]: e for e in refined}

    # 1) 整帧 caption 绝不被特写翻成 scene；漏检补出的 14:47:16 也成功补出且保持 caption
    assert by_id["o9"]["text"] == "世界ネコ歩き" and by_id["o9"]["kind"] == "caption"
    assert by_id["o15"]["text"] == "ニッポン" and by_id["o15"]["kind"] == "caption"
    assert by_id["v1"]["text"] == "14:47:16" and by_id["v1"]["kind"] == "caption"

    # 2) unseen 收到带红框整帧 + 放大特写两张图，成功从整帧判出 scene
    unseen_calls = [c for c in calls if c[0] == "unseen"]
    assert len(unseen_calls) == 1
    assert unseen_calls[0][1] == ["整帧画面（红框标出目标位置）", "红框处的放大特写"]
    assert unseen_calls[0][2] > 100
    assert by_id["o_unseen"]["kind"] == "scene"

    # 3) 整帧确认为 caption 的 BS4K / Travel / 14:47:16 清除预筛 junk 且融合正常放行；EXIT / 営業中 正常过滤
    assert "dropped" not in by_id["o12"] and "dropped" not in by_id["o20"]
    fused = fuse([], [dict(e) for e in refined], [], Config().fusion.model_dump(), ja, duration=60.0)
    kept_texts = {it["text"] for it in fused["items"]}
    assert {"世界ネコ歩き", "ニッポン", "BS4K", "Travel", "14:47:16"} <= kept_texts
    assert "EXIT" not in kept_texts and "営業中" not in kept_texts


def test_static_midpoint_dual_crop_vlm_box_split_and_moving_untouched(tmp_path, monkeypatch):
    """议题 7 第 2 点 + 静态选帧/双时刻特写不变量（移动字幕严格保持单帧锁定不动）：
    1) 静态叠化画面字（如 #40 o76『千年の美』[213.55, 215.35] 与前镜 o74 [211.05, 214.05] 交叠，原 snap_t=213.70）
       自动避开叠化过渡带，改取干净稳定区间的中点（~214.80s）；
    2) 移动字幕（moving=True，如片尾滚动职员表 snap_t=50.15s）严格锁定在原 snap_t=50.15s，且绝不触发双时刻特写；
    3) 长停留静态字触发特写重核（如 #41 o78『旅』1.6s）时，传入同一位置前后两个时刻的特写（『特写（前段时刻）』『特写（后段时刻）』）；
    4) 开启 refine_vlm_box=True 后：
       - 本地粘连单框（如 o17 粘连『夜7:30』与『ぶらり』）直接按 VLM 拆成独立条目 o17 与 o17_2，各自拥有独立 VLM 框并经 4K 特写核正笔画（『ふらり』→『ぶらり』）；
       - 1 对 1 静态字采用 VLM 位置框，若单框触发 _clipped 异常压扁则自动回退本地 DBNet 框。"""
    import cv2
    import numpy as np

    import nyasub.llm.client as client
    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.sources import media, ocr

    frame = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame), np.full((2160, 3840, 3), 110, np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda video, times, out, **kw: {round(t, 3): frame for t in times})
    monkeypatch.setattr(ocr, "track_region", lambda video, t, rect, aspect=16 / 9: (round(t - 1, 3), round(t + 1, 3)))
    (tmp_path / "crops").mkdir()
    video = tmp_path / "v.ts"
    video.write_bytes(b"x")

    # 0) 验证静态轨迹 Track.converged_snapshot：首帧截图卡在刚露头 0.15s 时，snap_t 自动推进到稳定帧段中点
    tr_static = ocr.Track(1, 213.55, {"rect": (200, 10, 500, 680), "text": "千年美", "score": 0.98, "vertical": True})
    tr_static.set_snapshot("crops/o76.jpg", 3, (200, 10, 500, 680), 213.70, "千年美", 0.98)
    for k in range(1, 10):
        tr_static.add(round(213.55 + k * 0.2, 2), {"rect": (200, 10, 500, 680), "text": "千年美", "score": 0.99, "vertical": True})
    _, _, conv_t = tr_static.converged_snapshot("千年美", tr_static.median_rect("千年美"))
    assert 214.3 <= conv_t <= 214.7

    # 1) 验证 plan_moments：静态叠化避开交叠区取干净中点，而 moving=True 严格保留原 snap_t
    o74 = {"id": "o74", "start": 211.048, "end": 214.048, "snap_t": 211.198,
           "rect": [0.20, 0.05, 0.48, 0.92], "text": "夢", "vertical": True}
    o76 = {"id": "o76", "start": 213.548, "end": 215.348, "snap_t": 213.698,
           "rect": [0.182, 0.0, 0.4875, 0.9583], "text": "千年美", "vertical": True}
    credit = {"id": "o_roll", "start": 50.0, "end": 56.0, "snap_t": 50.15, "moving": True,
              "rect": [0.30, 0.40, 0.70, 0.55], "snap_rect": [0.30, 0.40, 0.70, 0.55], "text": "制作 NHK"}
    moms = refine.plan_moments([o74, o76, credit])
    t_o76 = next(t for t, evs in moms.items() if any(e["id"] == "o76" for e in evs))
    t_roll = next(t for t, evs in moms.items() if any(e["id"] == "o_roll" for e in evs))
    assert t_o76 > 214.4  # 完全避开 [213.548, 214.048] 叠化残影带
    assert t_roll == 50.15  # 移动字幕一毫秒也不挪动

    # 2) 验证双时刻静态特写 + 移动字幕单帧保护 + refine_vlm_box 拆分与 _clipped 回退
    events = [
        # 图 1 右下角 o17：DBNet 粘连框 [0.5445, 0.7417, 0.843, 0.8569]，本地只读出『夜7:30』
        {"id": "o17", "start": 0.748, "end": 5.948, "snap_t": 0.898,
         "rect": [0.5445, 0.7417, 0.843, 0.8569], "text": "夜7:30", "vertical": False, "lines": 1,
         "score": 0.998, "zone": "bottom", "pieces": [[0.5445, 0.7417, 0.843, 0.8569, "夜7:30"]]},
        # #41 o78：静态大字『旅』1.6s，整帧因枫叶误读『秋』，触发前后双时刻特写
        {"id": "o78", "start": 216.948, "end": 218.548, "snap_t": 217.098,
         "rect": [0.4109, 0.3993, 0.7539, 0.9111], "text": "旅", "vertical": False, "lines": 1,
         "score": 1.0, "zone": "bottom", "pieces": [[0.4109, 0.3993, 0.7539, 0.9111, "旅"]]},
        # o_flat：1 对 1 静态字，但 VLM 框故意压扁触发 _clipped -> 必须自动回退本地框
        {"id": "o_flat", "start": 0.748, "end": 5.948, "snap_t": 0.898,
         "rect": [0.3836, 0.9069, 0.6133, 0.9792], "text": "回せ回せ回せ", "vertical": False, "lines": 1,
         "score": 0.99, "zone": "bottom", "pieces": [[0.3836, 0.9069, 0.6133, 0.9792, "回せ回せ回せ"]]},
        # o_roll：移动字幕触发特写时仍只能发单张特写，绝不发双时刻特写
        {"id": "o_roll", "start": 50.0, "end": 56.0, "snap_t": 50.15, "moving": True,
         "rect": [0.30, 0.40, 0.70, 0.55], "snap_rect": [0.30, 0.40, 0.70, 0.55],
         "text": "映像技術 西田", "vertical": False, "lines": 1, "score": 0.99, "zone": "middle",
         "pieces": [[0.30, 0.40, 0.70, 0.55, "映像技術 西田"]]},
    ]

    recheck_labels = {}

    class Fake:
        def chat_json(self, system, user, images=None):
            if system == refine.READ_SYSTEM:
                s = str(images)
                if "000050150" in s:
                    return {"items": [{"text": "映像技術 西田彩華", "kind": "caption", "bbox": [300, 400, 700, 550]}]}
                if "000217" in s:
                    return {"items": [{"text": "秋", "kind": "caption", "bbox": [420, 410, 740, 900]}]}
                return {"items": [
                    {"text": "夜7:30", "kind": "caption", "bbox": [546, 782, 670, 835]},
                    {"text": "ふらり", "kind": "caption", "bbox": [698, 735, 833, 849]},
                    {"text": "回せ回せ回せ", "kind": "caption", "bbox": [389, 960, 610, 979]},  # 异常压扁框
                ]}
            labels = [im.get("label") for im in (images or ())]
            if "ふらり" in user:
                recheck_labels["burari"] = labels
                return {"text": "ぶらり"}
            if "秋" in user:
                recheck_labels["tabi"] = labels
                return {"text": "旅"}
            recheck_labels["roll"] = labels
            return {"text": "映像技術 西田彩華"}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: Fake())
    cfg = Config()
    cfg.ocr.refine_vlm_box = True
    out = {e["id"]: e for e in refine.refine_ocr(events, cfg, str(tmp_path), None, video=str(video), size=(3840, 2160))}

    # 1) o17 被拆成独立的 o17（左：夜7:30）与 o17_2（右：ぶらり），各自采用 VLM 独立框且经双时刻 4K 特写补正浊点
    assert out["o17"]["text"] == "夜7:30" and out["o17"]["rect"] == [0.546, 0.782, 0.67, 0.835]
    assert out["o17_2"]["text"] == "ぶらり" and out["o17_2"]["rect"] == [0.698, 0.735, 0.833, 0.849]
    assert recheck_labels["burari"] == ["特写（前段时刻）", "特写（后段时刻）"]

    # 2) #41 o78 静态字收到前后双时刻特写，抗枫叶干扰认回『旅』，且在 refine_vlm_box=True 下采用正常 VLM 框
    assert out["o78"]["text"] == "旅" and out["o78"]["rect"] == [0.42, 0.41, 0.74, 0.9]
    assert recheck_labels["tabi"] == ["特写（前段时刻）", "特写（后段时刻）"]

    # 3) 异常压扁的 VLM 框自动回退本地 DBNet 框
    assert out["o_flat"]["rect"] == [0.3836, 0.9069, 0.6133, 0.9792]

    # 4) 移动字幕严格保持单张特写，绝不跨时刻截第 2 张
    assert recheck_labels["roll"] == ["特写"]
    assert out["o_roll"]["text"] == "映像技術 西田彩華"


def test_scroll_refine_slit_filmstrip_fallback_and_ass_move_render(tmp_path, monkeypatch):
    """滚动字幕三模式（single / filmstrip / slit）与 ASS \\move 同步滚动渲染全链路验证：
    1) slit（全景长条拼接）：对匀速横滚视频自动测速、无插值拼全景长图，单次 VLM 请求消除碎片重复并由像素坐标精确反推入画/出画时间；
       对非匀速/抖动镜头移动段自动回退常规单帧复核，绝不强拼；
    2) filmstrip（连续抽帧序列）：按重叠步长抽连续原生帧拼图，单次 VLM 请求去重并过滤 scene 街招；
    3) scroll_move 开关：关闭时输出常规固定 \\pos 定位，开启时输出同步方向与速度的 {\\an2\\move(x1,y1,x2,y2)}（含带注音图层），且向前端预览暴露 move 坐标。"""
    import cv2
    import numpy as np

    import nyasub.llm.client as client
    from nyasub.core.config import AnnotateCfg, Config, LayerCfg, LayoutCfg, ProfileCfg
    from nyasub.llm import refine, refine_scroll
    from nyasub.render import ass, layout

    # 生成一段 6.0s、30fps、640x360 的真实匀速右→左底部横滚视频（速度 8px/帧 = 240px/s）
    vid = tmp_path / "scroll.mp4"
    vw, vh, fps = 640, 360, 30
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
    canvas_w = 2400
    strip = np.full((80, canvas_w, 3), 18, dtype=np.uint8)
    # 在长卷轴 x=700..920 与 x=1120..1380 处画两组高对比度白色横滚字块
    cv2.putText(strip, "STAFF A", (700, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (245, 245, 245), 3, cv2.LINE_AA)
    cv2.putText(strip, "DIRECTOR B", (1120, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (245, 245, 245), 3, cv2.LINE_AA)
    for fi in range(180):
        img = np.full((vh, vw, 3), 24, dtype=np.uint8)
        x0 = fi * 8
        img[270:350, :] = strip[:, x0:x0 + vw]
        writer.write(img)
    writer.release()
    (tmp_path / "crops").mkdir()

    frag_events = [
        {"id": "o10", "start": 0.3, "end": 3.5, "snap_t": 1.2, "moving": True,
         "rect": [0.65, 0.76, 0.99, 0.95], "snap_rect": [0.65, 0.76, 0.99, 0.95],
         "text": "STAFF", "vertical": False, "lines": 1, "score": 0.92, "zone": "bottom"},
        {"id": "o11", "start": 1.0, "end": 3.9, "snap_t": 2.0, "moving": True,
         "rect": [0.30, 0.76, 0.70, 0.95], "snap_rect": [0.30, 0.76, 0.70, 0.95],
         "text": "STAFF A", "vertical": False, "lines": 1, "score": 0.95, "zone": "bottom"},
        {"id": "o12", "start": 2.0, "end": 5.2, "snap_t": 2.6, "moving": True,
         "rect": [0.70, 0.76, 0.99, 0.95], "snap_rect": [0.70, 0.76, 0.99, 0.95],
         "text": "DIRECT", "vertical": False, "lines": 1, "score": 0.89, "zone": "bottom"},
        {"id": "o13", "start": 2.5, "end": 5.6, "snap_t": 3.6, "moving": True,
         "rect": [0.25, 0.76, 0.75, 0.95], "snap_rect": [0.25, 0.76, 0.75, 0.95],
         "text": "DIRECTOR B", "vertical": False, "lines": 1, "score": 0.96, "zone": "bottom"},
    ]

    asked_systems = []

    class FakeScrollVLM:
        def chat_json(self, system, user, images=None):
            asked_systems.append(system)
            if system == refine_scroll.SLIT_X_SYSTEM:
                return {"items": [
                    {"text": "撮影 吉野 耕作", "kind": "caption", "bbox": [180, 120, 360, 420]},
                    {"text": "ディレクター 望月 澪 / 中澤 秀彰", "kind": "caption", "bbox": [480, 120, 760, 460]},
                    {"text": "SHOP SIGN", "kind": "scene", "bbox": [820, 120, 920, 300]},
                ]}
            if system == refine_scroll.FILMSTRIP_X_SYSTEM:
                return {"items": [
                    {"text": "撮影 吉野 耕作", "kind": "caption", "first_frame": 1, "last_frame": 3},
                    {"text": "ディレクター 望月 澪 / 中澤 秀彰", "kind": "caption", "first_frame": 2, "last_frame": 4},
                    {"text": "SHOP SIGN", "kind": "scene", "first_frame": 1, "last_frame": 2},
                ]}
            return {"items": []}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: FakeScrollVLM())

    # 1) slit 模式：4 条残缺重复碎片整理为 2 组完整滚动 caption，仅发 1 次请求，且附带 scroll 元数据
    cfg_slit = Config()
    cfg_slit.ocr.refine_scroll = "slit"
    out_slit = refine.refine_ocr([dict(e) for e in frag_events], cfg_slit, str(tmp_path), None, video=str(vid), size=(vw, vh))
    assert asked_systems == [refine_scroll.SLIT_X_SYSTEM]
    assert [e["text"] for e in out_slit] == ["撮影 吉野 耕作", "ディレクター 望月 澪\n中澤 秀彰"]
    assert all(e.get("moving") and e.get("scroll", {}).get("axis") == "x" and e["scroll"]["dir"] == -1 for e in out_slit)
    assert out_slit[0]["start"] < out_slit[1]["start"]

    # 2) filmstrip 模式：连续抽帧序列去重并过滤 scene
    asked_systems.clear()
    cfg_film = Config()
    cfg_film.ocr.refine_scroll = "filmstrip"
    out_film = refine.refine_ocr([dict(e) for e in frag_events], cfg_film, str(tmp_path), None, video=str(vid), size=(vw, vh))
    assert refine_scroll.FILMSTRIP_X_SYSTEM in asked_systems
    assert [e["text"] for e in out_film] == ["撮影 吉野 耕作", "ディレクター 望月 澪\n中澤 秀彰"]
    assert all(e.get("scroll", {}).get("axis") == "x" for e in out_film)

    # 3) 非匀速/无滚动纹理帧序列：estimate_velocity 不满足匀速条件，slit 自动跳过不强拼
    blank_frames = np.full((30, 80, 640, 3), 30, dtype=np.uint8)
    step_b, _, _, n_val_b = refine_scroll.estimate_velocity(blank_frames, "x")
    assert n_val_b == 0 and step_b == 0.0

    # 4) ASS 渲染对比：scroll_move=False 走常规固定 \pos；scroll_move=True 输出同步 \move(x1,y1,x2,y2)（含注音层）
    cues = [{
        "id": "q_cr1", "start": 3529.7, "end": 3534.9, "type": "info", "onscreen": True,
        "rect": out_slit[0]["rect"], "scroll": out_slit[0]["scroll"], "sources": [out_slit[0]["id"]],
        "orig": {"lang": "ja", "text": "撮影 吉野 耕作"},
        "tr": {"zh-Hans": {"text": "摄影 吉野耕作"}},
    }]
    rcfg = Config()
    prof_static = ProfileCfg(name="st", default_layout="translation", scroll_move=False)
    items_st = layout.build(cues, prof_static, rcfg, "ja")
    ass_st = tmp_path / "static.ass"
    ass.write(str(ass_st), items_st, prof_static, rcfg.render.styles, 16 / 9, [])
    txt_st = ass_st.read_text(encoding="utf-8-sig")
    assert "\\move(" not in txt_st and "\\pos(" in txt_st

    prof_move = ProfileCfg(name="mv", default_layout="translation", scroll_move=True)
    items_mv = layout.build(cues, prof_move, rcfg, "ja")
    _, _, _, placed_mv = ass.place(items_mv, prof_move, rcfg.render.styles, 16 / 9, [])
    assert placed_mv[0].get("move") and placed_mv[0]["move"][0] > placed_mv[0]["move"][2]  # 右→左：x1 > x2
    ass_mv = tmp_path / "move.ass"
    ass.write(str(ass_mv), items_mv, prof_move, rcfg.render.styles, 16 / 9, [])
    txt_mv = ass_mv.read_text(encoding="utf-8-sig")
    assert "\\move(" in txt_mv and "摄影 吉野耕作" in txt_mv

    # 竖向滚动（axis='y', 下→上 dir=-1）+ 注音图层同样支持 \move
    cues_v = [{
        "id": "q_cr2", "start": 10.0, "end": 16.0, "type": "info", "onscreen": True,
        "rect": [0.35, 0.40, 0.65, 0.50],
        "scroll": {"axis": "y", "dir": -1, "band": [0.35, 0.65], "h_norm": 0.10},
        "sources": ["o_v1"],
        "orig": {"lang": "ja", "text": "撮影"},
        "tr": {"zh-Hans": {"text": "摄影"}},
    }]
    rcfg.render.layouts["ruby_info"] = LayoutCfg(
        layers=[LayerCfg(role="original", style="info", annotate=AnnotateCfg(kind="furigana", scope="all"))],
        placement="near",
    )
    prof_v = ProfileCfg(name="mv_v", default_layout="ruby_info", type_layouts={"info": "ruby_info"}, scroll_move=True)
    toks = {"q_cr2": {"orig": [{"t": "撮影", "segs": [["撮", "さつ"], ["影", "えい"]], "pos": "名詞", "p": False, "num": False, "src": "dict", "guess": False}], "tr": {}}}
    items_v = layout.build(cues_v, prof_v, rcfg, "ja", tokens=toks)
    _, _, _, placed_v = ass.place(items_v, prof_v, rcfg.render.styles, 16 / 9, [])
    assert placed_v[0]["move"][1] > placed_v[0]["move"][3]  # 下→上：y1 > y2
    ass_v = tmp_path / "move_ruby.ass"
    ass.write(str(ass_v), items_v, prof_v, rcfg.render.styles, 16 / 9, [])
    txt_v = ass_v.read_text(encoding="utf-8-sig")
    assert txt_v.count("\\move(") >= 4  # 底字与振假名逐块同步 \move


def test_caption_ocr_check_pure_vlm_uncertainty_and_anti_regression_invariants(tmp_path, monkeypatch):
    """议题 2 与防回退契约：
    1. 提示词严禁根据背景景物联想猜字，明确排除屋顶瓦片、格栅等非文字几何纹理；
    2. 防回退：整帧与特写达成一致时，绝不因本地假高分（score=1.0）不同而误报 ocr_check，fuse 绝不透传 text_local，
       invented() 严守防线拦截 organize 篡改纯画面字原文；
    3. 仅当整帧确认为 kind='caption' 且大模型自身出现不确定性（整帧与特写均读出字但两次读法不一致，或明确有字但特写模糊返回空串）时
       生成 ocr_check 与 auto_edits(kind='ocr')；屋顶瓦片（scene）与单次背景乱码幻觉绝不挂标并被丢弃。"""
    import cv2
    import numpy as np

    from nyasub import lang
    from nyasub.core.config import Config
    from nyasub.fusion.fuse import fuse
    from nyasub.llm import refine
    from nyasub.llm.translate import apply_result

    for prompt in (refine.READ_SYSTEM, refine.RECHECK_SYSTEM, refine.UNSEEN_RECHECK_SYSTEM, refine.VLM_SYSTEM):
        assert "瓦片" in prompt and ("景物" in prompt or "联想" in prompt)

    frame_p = tmp_path / "f.jpg"
    cv2.imwrite(str(frame_p), np.full((1080, 1920, 3), 120, np.uint8))
    frame = refine._Frame(frame_p, str(tmp_path), 1920)

    # A. 本地假高分错字（score=0.98『古川町视光協会』），整帧与特写一致确认为『古川町観光協会』→ 绝不因本地高分弹 ocr_check
    e_vlm_sure = {
        "id": "o50", "start": 216.95, "end": 218.55, "text": "古川町视光協会", "text_local": "古川町视光協会",
        "score": 0.98, "vertical": False, "rect": [0.41, 0.40, 0.75, 0.91], "zone": "bottom", "lines": 1,
        "pieces": [[0.41, 0.40, 0.75, 0.91, "古川町视光協会"]],
    }
    # B. 整帧未检出（unseen），红框整帧确认为 caption 但特写模糊返回空串 → 挂 ocr_check 待人工确认
    e_blur = {
        "id": "o88", "start": 230.0, "end": 233.0, "text": "杜の都", "text_local": "杜の都",
        "score": 0.96, "vertical": True, "rect": [0.80, 0.20, 0.88, 0.70], "zone": "right", "lines": 1,
        "pieces": [[0.80, 0.20, 0.88, 0.70, "杜の都"]],
    }
    # C. 屋顶瓦片（unseen，红框整帧判为 scene 且特写为空）→ 绝不产生 ocr_check，按实物字过滤
    e_tile = {
        "id": "o_tile", "start": 240.0, "end": 243.0, "text": "川三", "text_local": "川三",
        "score": 0.96, "vertical": True, "rect": [0.20, 0.15, 0.30, 0.45], "zone": "left", "lines": 1,
        "pieces": [[0.20, 0.15, 0.30, 0.45, "川三"]],
    }
    # D. 整帧与特写均读出真实文字但模型自身两次读法不一致的 caption（unverified=True）→ 挂 ocr_check，列出模型两次读法
    e_diff = {
        "id": "o2374", "start": 3581.5, "end": 3588.1, "text": "夜9:00刑事ンボ", "text_local": "夜9:00刑事ンボ",
        "score": 0.79, "vertical": False, "rect": [0.10, 0.75, 0.45, 0.92], "zone": "bottom", "lines": 1,
        "pieces": [[0.10, 0.75, 0.45, 0.92, "夜9:00刑事ンボ"]],
    }
    # E. 背景纹理单次幻觉（本地仅乱码 'ER'，特写为空串）→ unverified=True 且无 ocr_check，fuse 照旧丢弃
    e_halluc = {
        "id": "o_hal", "start": 2706.0, "end": 2709.7, "text": "ER", "text_local": "ER",
        "score": 0.72, "vertical": False, "rect": [0.02, 0.94, 0.45, 0.98], "zone": "bottom", "lines": 1,
        "pieces": [[0.02, 0.94, 0.45, 0.98, "ER"]],
    }

    entries = [
        (0, "settle", [e_vlm_sure], e_vlm_sure, "古川町视光協会", "古川町観光協会", "caption", e_vlm_sure["rect"], 0.98),
        (1, "unseen", [e_blur], e_blur, "杜の都", None, None, None, 0.96),
        (2, "unseen", [e_tile], e_tile, "川三", None, None, None, 0.96),
        (3, "settle", [e_diff], e_diff, "夜9:00刑事ンボ", "夜9:00 刑事コロンボ", "caption", e_diff["rect"], 0.79),
        (4, "settle", [e_halluc], e_halluc, "ER", "NHKニュース 九州で最盛期", "caption", e_halluc["rect"], 0.72),
    ]
    rechecks = {
        (0, "g", 0): {"text": "古川町観光協会"},
        (0, "g", 1): {"text": "", "kind": "caption"},
        (0, "g", 2): {"text": "", "kind": "scene"},
        (0, "g", 3): {"text": "刑事コロンボ"},
        (0, "g", 4): {"text": ""},
    }
    boxes = {e["id"]: e["rect"] for e in (e_vlm_sure, e_blur, e_tile, e_diff, e_halluc)}
    n = {"recheck": 0, "kept_local": 0, "retimed": 0, "unconfirmed": 0}
    refine._apply_frame_groups(entries, boxes, [], 16 / 9, "", 217.5, n, rechecks, 0, frame=frame, key="k", workdir=str(tmp_path))

    assert e_vlm_sure["text"] == "古川町観光協会" and "ocr_check" not in e_vlm_sure
    assert e_blur["text"] == "杜の都" and e_blur.get("ocr_check") and e_blur["ocr_check"]["alt"] == ""
    assert e_tile["kind"] == "scene" and "ocr_check" not in e_tile
    assert e_diff.get("unverified") and e_diff.get("ocr_check", {}).get("alt") == "夜9:00 刑事コロンボ"
    assert e_halluc.get("unverified") and "ocr_check" not in e_halluc

    # F. 本地漏检的 caption，整帧与特写均认出字但有异体字差异（『崎 都惠』vs『崎 都恵』）→ 补入并挂 ocr_check
    added = []
    monkeypatch.setattr("nyasub.sources.ocr.track_region", lambda *a, **k: (3527.0, 3530.0))
    (tmp_path / "crops").mkdir(exist_ok=True)
    refine._apply_frame_misses(
        frame, "mkey", [(0, [0.1, 0.85, 0.3, 0.92], False, "崎 都惠", "caption")],
        [], set(), added, 16 / 9, "", str(tmp_path), 3528.2, n, {(0, "m", 0): {"text": "崎 都恵"}}, 0,
    )
    assert len(added) == 1 and added[0]["text"] == "崎 都恵" and added[0].get("ocr_check", {}).get("alt") == "崎 都惠"

    # G. fuse 不透传 text_local，瓦片(scene)与单次乱码幻觉(e_halluc)丢弃；invented() 拦截 organize 擅改纯画面字原文
    cfg = Config()
    ja = lang.get("ja")
    fused = fuse([], [e_vlm_sure, e_blur, e_tile, e_diff, e_halluc, added[0]], [], cfg.fusion.model_dump(), ja, 3600)
    kept_map = {it["id"]: it for it in fused["items"]}
    assert {"o50", "o88", "o2374", "v1"} <= set(kept_map)
    assert "o_tile" not in kept_map and "o_hal" not in kept_map
    assert all("text_local" not in it for it in fused["items"])

    # organize 若擅自把『古川町観光協会』改写成毫不相干的词，必须被 invented() 拦下
    bad_org = {"cues": [{"src": ["o50"], "type": "info", "orig": "仙台市役所"}]}
    bad_cues, _ = apply_result(fused["items"], bad_org, "zh-Hans", "ja", has_visual=True)
    assert bad_cues == []

    org_res = {"cues": [
        {"src": ["o50"], "type": "info", "orig": "古川町観光協会"},
        {"src": ["o88"], "type": "info", "orig": "杜の都"},
        {"src": ["o2374"], "type": "info", "orig": "刑事コロンボ"},
        {"src": ["v1"], "type": "info", "orig": "崎 都恵"},
    ]}
    cues, _ = apply_result(fused["items"], org_res, "zh-Hans", "ja", has_visual=True)
    assert [c["orig"]["text"] for c in cues] == ["古川町観光協会", "杜の都", "刑事コロンボ", "崎 都恵"]
    assert not cues[0].get("auto_edits") and "ocr_check" not in cues[0]["flags"]
    assert cues[1]["auto_edits"][0]["kind"] == "ocr" and cues[1]["auto_edits"][0]["after"] == ""
    assert cues[2]["auto_edits"][0]["kind"] == "ocr" and cues[2]["auto_edits"][0]["after"] == "夜9:00 刑事コロンボ"
    assert cues[3]["auto_edits"][0]["kind"] == "ocr" and cues[3]["auto_edits"][0]["after"] == "崎 都惠"


def test_title_card_bg_moving_fragment_cannot_kill_full_boxes_and_logo_roman_rule():
    """议题 5 回归（#388『新日本風土記』）：
    1. _merge_into 合并子块时同步合并 text_local，fold_dups 允许静态 caption 主大框吸收粘上背景移动旗帜（无 scroll）的小残框；
    2. 即使在旧缓存中存在两条跨帧重叠大框 o1120/o1129（text_local 仅 1~2 字）与 1.3s 移动小残框 o1126（text_local 含 18 字英文乱码），
       fuse 也能将三者缝合为唯一一条完整 7.4s 大框，绝不允许短小残框借 _same_place 小面积分母反向双杀主框；
    3. organize 提示词明确仅省略同一标题/Logo 块内的同名装饰罗马音/直译副标，绝不删台词句中掺杂外文与有独立含义的外文说明。"""
    from nyasub import lang
    from nyasub.core.config import Config
    from nyasub.fusion.fuse import fuse
    from nyasub.llm import prompts, refine

    ja = lang.get("ja")
    cfg = Config()
    assert cfg.ocr.refine_vlm_box is True  # 默认开启采用视觉大模型分块与框

    # 0) match_moment 源头隔离：飘过十字标题框角落的移动路旗（o1126, moving=True）以及角落无关静止背景小店招，均不混入静止标题组、也不冒领标题
    vlm_title = [{"text": "新日本風土記\nSHIN NIHON FUDOKI", "kind": "caption", "box": [0.043, 0.450, 0.328, 0.977]}]
    static_ki = {"id": "o1128", "start": 2200.95, "end": 2201.95, "text": "記", "rect": [0.1152, 0.8556, 0.2723, 0.9604]}
    moving_flag = {"id": "o1126", "start": 2200.65, "end": 2201.65, "text": "Hatrl Metropolitan", "moving": True, "rect": [0.2672, 0.95, 0.3273, 0.9833]}
    static_shop = {"id": "o1199", "start": 2200.65, "end": 2201.65, "text": "Hotel Metropolitan", "rect": [0.2672, 0.95, 0.3273, 0.9833]}
    static_2char_shop = {"id": "o1200", "start": 2200.0, "end": 2205.0, "text": "茶寮", "score": 0.93, "rect": [0.12, 0.55, 0.31, 0.78]}
    vis = [(static_ki, static_ki["rect"]), (moving_flag, moving_flag["rect"]), (static_shop, static_shop["rect"]), (static_2char_shop, static_2char_shop["rect"])]
    groups, misses = refine.match_moment(vlm_title, vis, {"o1128", "o1126", "o1199", "o1200"})
    by_grp = {tuple(e["id"] for e in evs): [it["text"] for it in its] for evs, its in groups}
    assert by_grp[("o1128",)] == ["新日本風土記\nSHIN NIHON FUDOKI"]
    assert by_grp[("o1126",)] == [] and by_grp[("o1199",)] == [] and by_grp[("o1200",)] == [] and misses == []

    # 即使前景花字标题本地 0 检出，仅检出后方重叠的静态商店招牌（如『仙台銀行』），也不让店招冒领花字标题时间
    vlm_callig = [{"text": "千年の美", "kind": "caption", "box": [0.40, 0.25, 0.62, 0.75]}]
    bg_bank = {"id": "o_bank", "start": 0.0, "end": 12.0, "text": "仙台銀行", "score": 0.96, "rect": [0.42, 0.55, 0.58, 0.62]}
    groups_b, misses_b = refine.match_moment(vlm_callig, [(bg_bank, bg_bank["rect"])], {"o_bank"})
    assert groups_b == [([bg_bank], [])] and [m["text"] for m in misses_b] == ["千年の美"]

    # 1) refine 层：_merge_into 合并 text_local + fold_dups 静态主框吸收无 scroll 移动小残框
    e_top = {"id": "o1", "start": 2198.7, "end": 2201.5, "text": "亲新", "text_local": "亲新", "rect": [0.11, 0.44, 0.25, 0.54]}
    e_mid = {"id": "o2", "start": 2198.6, "end": 2200.4, "text": "SHINNIHONFUDOKI", "text_local": "SHINNIHONFUDOKI", "rect": [0.08, 0.68, 0.30, 0.72]}
    refine._merge_into(e_top, [e_mid])
    assert "亲新" in e_top["text_local"] and "SHINNIHONFUDOKI" in e_top["text_local"]

    big_cap = {
        "id": "o1129", "start": 2200.148, "end": 2205.398, "kind": "caption",
        "rect": [0.041, 0.45, 0.33, 0.999], "text": "新日本風土記\nSHIN NIHON FUDOKI", "text_local": "新",
    }
    frag_mov = {
        "id": "o1126", "start": 2200.648, "end": 2201.948, "kind": "caption", "moving": True,
        "rect": [0.1152, 0.8556, 0.3273, 0.9833], "text": "新日本風土記\nSHIN NIHON FUDOKI", "text_local": "記\nHatrl Metropolitan",
    }
    evs_fold = [dict(big_cap), dict(frag_mov)]
    assert refine.fold_dups(evs_fold) == 1
    assert len(evs_fold) == 1 and evs_fold[0]["id"] == "o1129" and "Hatrl" in evs_fold[0]["text_local"]

    # 2) fuse 层：直接回放仙台 #388 旧缓存三框并存场景，合成为唯一一条 2197.998..2205.398 完整大框
    o1120 = {
        "id": "o1120", "start": 2197.998, "end": 2201.548, "kind": "caption", "zone": "bottom", "score": 0.92,
        "rect": [0.043, 0.447, 0.332, 0.963], "text": "新日本風土記\nSHIN NIHON FUDOKI", "text_local": "亲新",
    }
    out = fuse([], [dict(o1120), dict(frag_mov), dict(big_cap)], [], cfg.fusion.model_dump(), ja, 3600)
    ocr_out = [it for it in out["items"] if it["src"] == "ocr"]
    assert len(ocr_out) == 1
    assert (ocr_out[0]["start"], ocr_out[0]["end"]) == (2197.998, 2205.398)
    assert ocr_out[0]["rect"] == [0.041, 0.447, 0.332, 0.999]

    # 3) organize 提示词多语种通用安全边界校验（不写死特定剧名或单一语种）
    for code in ("ja", "zh", "en", "ko"):
        org_sys = prompts.organize_system(lang.get(code), "")
        assert "同块标题 / Logo 的同名装饰副标" in org_sys
        assert "任何说话句子（dialogue/monologue/narration/song）中夹杂的外语或字母词绝不能删" in org_sys
        assert "新日本風土記" not in org_sys


def test_low_conf_text_unread_promotion_dropped_single_frame_bridge_and_empty_frame_reset():
    """片头 03:41 超大单字『愛』（单字 0.52~0.89 夹首尾孤立 >=0.9 单帧）与低分书法片名（0.58~0.598）回归：
    1. _detect 空帧（boxes is None）彻底清空 eng.raw / unread / unread_low / raw_rects，不跨帧残留；
    2. 方案 1 分档门槛：有低分字迹（score>=0.45，>=2 帧）稳定 >=1.0s 即产出 unread 复核提示，纯 0 分无字框 1.1s（<1.5s）仍过滤；
    3. 孤立 1 帧冲过 0.9 进入 dets 后被 _build_events 淘汰时，_fold_dropped_tracks_into_unread 将其并回桥接，不掐断连续时长。"""
    from types import SimpleNamespace
    import numpy as np
    from nyasub.core.config import Config
    from nyasub.sources import ocr

    box = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    img = np.zeros((720, 1280, 3), np.uint8)

    # 1) 空帧清空残留状态
    state = {"empty": False}

    class FakeEng:
        def __init__(self):
            self.raw = []

        def __call__(self, _im):
            if state["empty"]:
                return SimpleNamespace(boxes=None, txts=None, scores=None)
            b = box(580, 0, 1278, 718)
            self.raw = [(b, "爱", 0.82)]
            return SimpleNamespace(boxes=[b], txts=["爱"], scores=[0.82])

    eng = FakeEng()
    assert ocr._detect(eng, img, 0.6) == []
    assert len(eng.unread) == 1 and len(eng.unread_low) == 1 and len(eng.raw_rects) == 1
    state["empty"] = True
    assert ocr._detect(eng, img, 0.6) == []
    assert eng.raw == [] and eng.unread == [] and eng.unread_low == [] and eng.raw_rects == []

    # 2) 纯 0 分框 1.1s（<1.5s）不进 hints；低分有字迹 1.1s（>=1.0s）进 hints
    reg_zero, reg_low = [], []
    r_big = (580.0, 0.0, 1278.0, 718.0)
    for i in range(11):  # 10fps 下 11 帧 = 1.0s 跨度 + 0.1s 帧宽 = 1.1s
        t = round(100.0 + i * 0.1, 3)
        ocr._track_unread(reg_zero, [r_big], t, 0.35, low_rects=())
        ocr._track_unread(reg_low, [r_big], t, 0.35, low_rects=[r_big])
    assert ocr._unread_hints(reg_zero, [], 1280, 720, min_dur=1.5, low_min_dur=1.0, fps=10.0) == []
    hints_low = ocr._unread_hints(reg_low, [], 1280, 720, min_dur=1.5, low_min_dur=1.0, fps=10.0)
    assert len(hints_low) == 1 and hints_low[0]["start"] == 99.95 and hints_low[0]["end"] == 101.05

    # 3) 中间一帧冲过 0.90 进入 dets 把 unread 切成前后各 0.4s 两半，单帧轨迹被淘汰后并回桥接为完整 1.1s
    c = Config().ocr.model_dump()
    regions_split, active, closed = [], [], []
    nid = 1
    for i in range(10):  # 221.0 .. 221.9（共 10 帧 = 1.0s 实际覆盖）
        t = round(221.0 + i * 0.1, 3)
        if i == 5:  # 221.5s 孤立 1 帧 score=0.92 进 dets（间隔 0.2s，若在 3fps 下间隔 0.67s 则直接断成两截 <1.0s）
            nid = ocr._step(active, [{"rect": r_big, "text": "爱", "score": 0.92, "vertical": False}], t, nid, 2, lambda: "")
        else:
            ocr._track_unread(regions_split, [r_big], t, 0.15, low_rects=[r_big])
    closed = ocr._rejoin(closed + active)
    evs = ocr._build_events(closed, c, 10.0, 1280, 720, 3600.0, group_static=False)
    assert evs == []  # 孤立 1 帧不足 2 帧被 _build_events 丢弃
    assert len(regions_split) == 2  # 桥接前被切成了前后两段（各 0.4s，单段均不足 1.0s）
    ocr._fold_dropped_tracks_into_unread(regions_split, closed, c, 10.0, 1280, 720, 0.35)
    bridged = ocr._unread_hints(regions_split, evs, 1280, 720, min_dur=1.5, low_min_dur=1.0, fps=10.0)
    assert len(bridged) == 1 and bridged[0]["start"] == 220.95 and bridged[0]["end"] == 221.95


def test_unseen_context_masks_other_detected_boxes_and_near_merges_only_adjacent_boxes(tmp_path):
    """御用達集 #22（01:50.6）回归：
    1. 第一步整帧识别图（_Frame.scaled）完全不遮挡；仅在单问 unseen 小框生成红框整帧参考图（_Frame.marked）时，
       将同帧别处已检出且不与红框重叠的文字框（如底部亮白台词）涂暗遮挡，而红框目标自身像素与载体背景完全保留；
    2. 排版层 _resolve_ocr_near 在多来源框时以（置信度×面积）最大主框为锚，仅并入空间真正紧邻的框：
       - 逐行渐显的上下两行硬字幕照常合并为整体框（译文置顶于第 1 行上方，不压第 1 行日文）；
       - 即使混入左上角跨屏小框 o107，也绝不拉成通天大框把台词踢到画面顶部（y=24）。"""
    import cv2
    import numpy as np
    from nyasub.core.config import Config
    from nyasub.llm import refine
    from nyasub.render import ass, layout

    # 1) 验证 _Frame.scaled 原样无遮挡 vs _Frame.marked 精准遮挡别处已检出框且保护红框目标
    raw_img = np.full((1080, 1920, 3), 180, np.uint8)
    raw_img[74:121, 122:226] = 210     # 左上角墙上小展签 o107 [0.0633, 0.0681, 0.1180, 0.1125]
    raw_img[873:1038, 413:1516] = 255  # 底部亮白大台词 o104 [0.215, 0.808, 0.790, 0.962]
    src_path = tmp_path / "src.jpg"
    cv2.imwrite(str(src_path), raw_img)

    fr = refine._Frame(str(src_path), str(tmp_path), 1920)
    p_clean = fr.scaled("clean")
    im_clean = cv2.imread(p_clean)
    assert int(im_clean[950, 960].mean()) > 245  # 第一步整帧图底部亮白台词完全无遮挡

    r_plaque = [0.0633, 0.0681, 0.1180, 0.1125]
    r_bottom = [0.215, 0.808, 0.790, 0.962]
    r_touching = [0.060, 0.065, 0.125, 0.120]  # 与目标重叠的框绝不遮挡
    p_ctx = fr.marked(r_plaque, "o107", hide=[r_bottom, r_touching])
    im_ctx = cv2.imread(p_ctx)
    assert int(im_ctx[950, 960].mean()) == 36    # 底部已检出亮白台词在 unseen 参考图中被涂暗遮住
    assert int(im_ctx[96, 170].mean()) > 200     # 左上角红框目标内部像素完全保留未受遮挡
    assert int(im_ctx[500, 960].mean()) > 170    # 墙面整体环境完全保留

    # 2) 验证 _resolve_ocr_near：跨屏左上角 o107 不并入底部主框 o104，字幕正常贴在底部硬字幕上方而非踢到顶部
    ocr_rects = {
        "o104": {"rect": [0.215, 0.808, 0.790, 0.962], "start": 110.553, "end": 117.353, "ocr_score": 0.999},
        "o107": {"rect": [0.0633, 0.0681, 0.1180, 0.1125], "start": 112.153, "end": 113.353, "ocr_score": 0.654},
    }
    cue_q22 = {
        "id": "q22", "start": 110.553, "end": 117.353, "type": "dialogue",
        "sources": ["o104", "o107", "a32", "a33"], "onscreen": True,
        "orig": {"lang": "ja", "text": "宮内省に認められたっていうのはすごく大きなことだったみたいですね"},
        "tr": {"zh-Hans": {"text": "能得到宫内省的认可\n似乎是件非常了不起的事"}},
    }
    assert layout._resolve_ocr_near(cue_q22, ocr_rects) == [0.215, 0.808, 0.790, 0.962]

    cfg = Config()
    prof = cfg.render.profiles[0]
    built = layout.build([cue_q22], prof, cfg, "ja", ocr_rects=ocr_rects)
    _, _, _, placed = ass.place(built, prof, cfg.render.styles, 16 / 9, [
        {"id": "o104", "start": 110.553, "end": 117.353, "rect": [0.215, 0.808, 0.790, 0.962]},
        {"id": "o107", "start": 112.153, "end": 113.353, "rect": [0.0633, 0.0681, 0.1180, 0.1125]},
    ])
    assert len(placed) == 1 and placed[0]["y"] > 700  # 稳稳贴在底部 o104 正上方（~862px），绝不飞到顶部 y=24

    # 3) 验证真正紧邻的上下两行硬字幕仍正常合并为整体外接框，不压第 1 行原文
    adj_rects = {
        "o_l1": {"rect": [0.211, 0.806, 0.731, 0.890], "start": 110.5, "end": 117.3, "ocr_score": 0.99},
        "o_l2": {"rect": [0.213, 0.881, 0.787, 0.958], "start": 111.0, "end": 117.3, "ocr_score": 0.99},
    }
    cue_2line = dict(cue_q22, sources=["o_l1", "o_l2"])
    assert layout._resolve_ocr_near(cue_2line, adj_rects) == [0.211, 0.806, 0.787, 0.958]


def test_scroll_move_relative_offset_lane_splitting_and_bottom_avoidance():
    """议题 7 回归：
    1) 移动字幕支持 2D 相对位移 move_offset=[dx, dy]，同时平移 \\move 起止点且保持滚动速度/方向不变（不退化为静态 \\pos）；
    2) 前后顺序入画且空间不追尾的横向滚动字幕保持同轨平稳滚动；同时入画上下并列的双行滚动署名（如「編集」与「音響効果」）自动分道错开且保持上下相对顺序；
    3) 移动字幕扫过的条带写入 boxes，普通底部旁白/台词自动上抬避让移动字幕，绝不重叠撞车。"""
    from nyasub.core.config import Config, ProfileCfg
    from nyasub.render import ass, layout

    cfg = Config()
    prof = ProfileCfg(name="mv", default_layout="bilingual", type_layouts={"info": "translation"}, scroll_move=True, avoid_hardsub=True)

    cues = [
        # 顺序入画不追尾的两条滚动署名：应保持同一基准 Y 轨道
        {
            "id": "q_s1", "start": 10.0, "end": 15.6, "type": "info", "onscreen": True, "sources": ["os1"],
            "rect": [0.40, 0.83, 0.60, 0.95],
            "scroll": {"axis": "x", "dir": -1, "band": [0.83, 0.95], "w_norm": 0.18},
            "orig": {"lang": "ja", "text": "声 松たか子"}, "tr": {"zh-Hans": {"text": "朗读 松隆子"}},
        },
        {
            "id": "q_s2", "start": 12.2, "end": 17.8, "type": "info", "onscreen": True, "sources": ["os2"],
            "rect": [0.40, 0.83, 0.60, 0.95],
            "scroll": {"axis": "x", "dir": -1, "band": [0.83, 0.95], "w_norm": 0.18},
            "orig": {"lang": "ja", "text": "撮影 金沢裕司"}, "tr": {"zh-Hans": {"text": "摄影 金泽裕司"}},
        },
        # 同时段同水平位置上下双行滚动署名（上行「編集」y=0.83..0.89，下行「音響効果」y=0.89..0.95）：必须自动分道且上行在上轨
        {
            "id": "q_top_row", "start": 20.1, "end": 26.2, "type": "info", "onscreen": True, "sources": ["os_top"],
            "rect": [0.37, 0.83, 0.63, 0.89],
            "scroll": {"axis": "x", "dir": -1, "band": [0.83, 0.95], "w_norm": 0.26},
            "orig": {"lang": "ja", "text": "編集 行徳美津子"}, "tr": {"zh-Hans": {"text": "剪辑 行德美津子"}},
        },
        {
            "id": "q_bot_row", "start": 19.9, "end": 26.2, "type": "info", "onscreen": True, "sources": ["os_bot"],
            "rect": [0.35, 0.89, 0.65, 0.95],
            "scroll": {"axis": "x", "dir": -1, "band": [0.83, 0.95], "w_norm": 0.30},
            "orig": {"lang": "ja", "text": "音響効果 河原久美子"}, "tr": {"zh-Hans": {"text": "音响效果 河原久美子"}},
        },
        # 同时段普通底部旁白：必须避开原画面硬字幕（0.83..0.95）以及分道后的两轨滚动译文
        {
            "id": "q_nar", "start": 19.5, "end": 25.5, "type": "narration", "onscreen": False, "sources": ["c_nar"],
            "orig": {"lang": "ja", "text": "今に受け継がれた手仕事の数々。"},
            "tr": {"zh-Hans": {"text": "诸多手工技艺才得以传承至今"}},
        },
    ]
    hardsubs = [
        {"id": "os_band", "start": 10.0, "end": 27.0, "rect": [0.0, 0.83, 1.0, 0.95], "vertical": False},
    ]
    items = layout.build(cues, prof, cfg, "ja")
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, hardsubs)
    by_cue = {p["item"]["cue"]: p for p in placed}

    # 1) 顺序不追尾保持同轨
    assert by_cue["q_s1"]["move"][1] == by_cue["q_s2"]["move"][1]

    # 2) 并排上下双行自动分道，且上行「剪辑」Y 坐标严格高于（小于）下行「音响效果」顶边
    y_bot_lane = by_cue["q_bot_row"]["move"][1]
    h_bot_lane = sum(r["height"] for r in by_cue["q_bot_row"]["rows"])
    y_top_lane = by_cue["q_top_row"]["move"][1]
    h_top_lane = sum(r["height"] for r in by_cue["q_top_row"]["rows"])
    assert y_top_lane <= y_bot_lane - h_bot_lane - 6

    # 3) 普通底部旁白底边严格避开上轨滚动译文顶边（或停靠顶部安全区），绝不重叠
    scroll_top_edge = y_top_lane - h_top_lane
    nar_bot = py - by_cue["q_nar"]["margin_v"]
    nar_top = nar_bot - sum(r["height"] for r in by_cue["q_nar"]["rows"])
    assert nar_bot <= scroll_top_edge - 6 or nar_top >= 40 and nar_bot < 250

    # 4) 手动 2D 相对偏移 move_offset=[+0.05, -0.10]：同时平移起止点 (x1+dx, y1+dy, x2+dx, y2+dy)，仍保持 \move 滚动
    cue_shifted = dict(cues[0], move_offset=[0.05, -0.10])
    items_sh = layout.build([cue_shifted], prof, cfg, "ja")
    _, _, _, placed_sh = ass.place(items_sh, prof, cfg.render.styles, 16 / 9, [])
    mv0 = by_cue["q_s1"]["move"]
    mv1 = placed_sh[0]["move"]
    dx_exp, dy_exp = round(0.05 * px), round(-0.10 * py)
    assert mv1 == [mv0[0] + dx_exp, mv0[1] + dy_exp, mv0[2] + dx_exp, mv0[3] + dy_exp]
    assert (mv1[2] - mv1[0], mv1[3] - mv1[1]) == (mv0[2] - mv0[0], mv0[3] - mv0[1])


def test_slit_band_assignment_cross_seam_item_band_and_multiline_scroll():
    """议题 8 回归（「資料提供 / 秩父宮妃勢津子殿下顕彰委員会 / 歌志内市郷土館 札幌テレビ放送」）：
    1) _smart_cuts 优先在真正的组间宽空白（>=110px）处切分，绝不把「职务　姓名/机构」（40px 组内列间距）劈成上下两条 Band；
    2) _resolve_slit_x_span：
       - 单条框上沿蹭到上一条 Band 时按真实笔画像素加权锁定归属 Band，不因 ymid // band_total_h 错分到上一条 Band；
       - 若超宽块跨越切缝（Band k 右端未占用字块紧贴切缝 + Band k+1 左端紧接切缝起笔，如缓存中的 bbox=[7,347,475,506]），
         精准还原跨缝连续起止坐标，不再错抢前一条「映像技術」的起点；
    3) 实测单条真实笔画上下沿 item_band 紧贴原字上沿排布（消除解码 ±0.025 外扩带来的悬空顶脸），
       且 3 行移动字幕在 bottom/dock 版式下启用 scroll_move 时保持单块完整匀速滚过，绝不被 max_lines=2 劈成两段倍速重滚。"""
    import numpy as np
    from nyasub.core.config import Config, ProfileCfg
    from nyasub.llm import refine_scroll
    from nyasub.render import ass, layout

    # 1) _smart_cuts：x=700..870 是 170px 组间大空白，x=1115..1155 是 40px 组内列间距（「資料提供　秩父宮妃…」）
    ink = np.zeros((3200,), dtype=np.int64)
    ink[40:700] = 28      # 前一组：「映像技術 正岡卓哉」
    ink[870:1115] = 26    # 后一组左列：「資料提供」
    ink[1155:2450] = 32   # 后一组右列：「秩父宮妃勢津子殿下顕彰委員会 / 歌志内市郷土館…」
    ink[2700:3120] = 25   # 下一组
    cuts = refine_scroll._smart_cuts(ink, 3200, max_seg=2500, min_seg=520, min_gap=110)
    # 第一刀必须落在 700..870 的组间宽空白或 2450..2700 的组间宽空白，绝不落在 1115..1155 组内列间距
    assert all(not (1110 <= c <= 1160) for c in cuts)
    assert any(700 <= c <= 870 or 2450 <= c <= 2700 for c in cuts)

    # 2) _resolve_slit_x_span：复现缓存中的跨缝 bbox=[7, 347, 475, 506]（9 条 Band，ch=276，banner_h=32 -> SH=2772, SW=2400）
    ch, banner_h, SW = 276, 32, 2400
    segs = [
        (0, 1800), (1800, 3600), (3600, 5400),
        (5400, 6540),   # Band 4 (k=3)：宽仅 1140px，左端 5440..6105 是「映像技術」，右端 6270..6525 是「資料提供」
        (6540, 8940),   # Band 5 (k=4)：左端 6558..7680 紧接切缝 6540 是「秩父宮妃… / 歌志内市…」
        (8940, 10800), (10800, 12600), (12600, 14400), (14400, 16000),
    ]
    SH = len(segs) * (banner_h + ch)
    stroke_mask = np.zeros((ch, 16000), dtype=bool)
    stroke_mask[56:122, 5440:6105] = True   # Band 4 左端：「映像技術 正岡卓哉」
    stroke_mask[56:124, 6270:6525] = True   # Band 4 右端紧挨切缝 6540：「資料提供」
    stroke_mask[55:218, 6558:7680] = True   # Band 5 左端紧接切缝 6540：「秩父宮妃… / 歌志内市…」
    stroke_mask[54:120, 7990:8620] = True   # Band 5 右侧上行：「編集」
    stroke_mask[150:218, 7860:8608] = True  # Band 5 右侧下行：「音響効果」

    claimed = []
    # 先解析「映像技術」（bbox=[17, 347, 295, 372]）
    px0_a, px1_a, ly0_a, ly1_a, cl_a = refine_scroll._resolve_slit_x_span(
        17, 347, 295, 372, segs, SW, SH, ch, banner_h, stroke_mask, claimed,
    )
    claimed.extend(cl_a)
    assert 5430 <= px0_a <= 5455 and 6095 <= px1_a <= 6120

    # 再解析跨缝「資料提供…」（bbox=[7, 347, 475, 506]）：起点必须锚定 Band 4 右端 6264（绝不抢 5416），终点延伸到 Band 5 的 7686
    px0_b, px1_b, ly0_b, ly1_b, cl_b = refine_scroll._resolve_slit_x_span(
        7, 347, 475, 506, segs, SW, SH, ch, banner_h, stroke_mask, claimed,
    )
    claimed.extend(cl_b)
    assert 6255 <= px0_b <= 6280 and 7670 <= px1_b <= 7700

    # 单条框上沿微蹭上一条 Band 空白但笔画全在 Band 5（如「編集」by0=440 落入 Band 4 底部空白）：仍精准归属 Band 5
    px0_c, px1_c, ly0_c, ly1_c, _ = refine_scroll._resolve_slit_x_span(
        606, 440, 868, 478, segs, SW, SH, ch, banner_h, stroke_mask, claimed,
    )
    assert 7980 <= px0_c <= 8010 and 8610 <= px1_c <= 8640

    # 3) 实测紧致 item_band 与 3 行移动字幕完整单块滚动定位
    cy0, sh = 1038, 1350
    tight_band = refine_scroll._tighten_band_from_mask(stroke_mask, cy0, sh, [0.7694, 0.9728])
    assert 0.805 <= tight_band[0] <= 0.815  # 剥离 ±0.025 外扩空白（0.7694 -> ~0.809，对应 1080p ~874px）
    ib_b = refine_scroll._measure_item_band(stroke_mask, px0_b, px1_b, ly0_b, ly1_b, cy0, sh, tight_band)
    assert 0.805 <= ib_b[0] <= 0.815 and 0.925 <= ib_b[1] <= 0.940

    cfg = Config()
    # 即使版式映射为 bottom（max_lines=2）或 dock（info_top），开启 scroll_move 后 3 行滚动署名也绝不被拆成两屏倍速重滚
    for t_lay in ("info", "translation", "info_top"):
        prof = ProfileCfg(name=f"mv_{t_lay}", default_layout="bilingual", type_layouts={"info": t_lay}, scroll_move=True)
        cue_3line = {
            "id": "q627", "start": 3516.75, "end": 3524.15, "type": "info", "onscreen": True, "sources": ["o2025_s7"],
            "rect": [0.21, ib_b[0], 0.79, ib_b[1]],
            "scroll": {"axis": "x", "dir": -1, "band": tight_band, "item_band": ib_b, "w_norm": 0.58},
            "orig": {"lang": "ja", "text": "資料提供\n秩父宮妃勢津子殿下顕彰委員会\n歌志内市郷土館 札幌テレビ放送"},
            "tr": {"zh-Hans": {"text": "资料提供\n秩父宫妃势津子殿下显彰委员会\n歌志内市乡土馆 札幌电视台"}},
        }
        built = layout.build([cue_3line], prof, cfg, "ja")
        assert len(built) == 1, f"{t_lay} must keep 3-line scrolling credit as 1 intact block"
        _, _, _, placed = ass.place(built, prof, cfg.render.styles, 16 / 9, [
            {"id": "o2025_s7", "start": 3516.75, "end": 3524.15, "rect": [0.21, ib_b[0], 0.79, ib_b[1]]},
        ])
        assert len(placed) == 1 and placed[0].get("move")
        assert len(placed[0]["rows"]) == 3
        # Y 锚点紧贴真实原字顶边（~874 - 6 = 868px），显著低于旧版粗框顶 823px
        assert 858 <= placed[0]["move"][1] <= 875





