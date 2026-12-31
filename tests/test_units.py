"""各模块的单元测试（不需要 ffmpeg / 模型）。"""
from nyasub import lang
from nyasub.core import config
from nyasub.core.config import LayerCfg, ProfileCfg
from nyasub.fusion.fuse import fuse
from nyasub.llm.translate import add_quality_flags, apply_result, merge_terms
from nyasub.render import layout

# ---------------- 语言包 ----------------


def test_lang_aliases_and_detect():
    assert lang.canonical("zh") == "zh-Hans"
    assert lang.canonical("jpn") == "ja"
    assert lang.get("fr").word_based  # 没有专门语言包的语言走通用规则
    assert lang.detect("今日はいい天気ですね") == "ja"
    assert lang.detect("今天天气很好") == "zh-Hans"
    assert lang.detect("Hello there, nice weather") == "en"
    assert lang.detect("안녕하세요 반갑습니다") == "ko"


def test_zh_punctuation_rules():
    zh = lang.get("zh-Hans")
    assert zh.display("今天天气很好，我们出去玩吧。", {}) == "今天天气很好　我们出去玩吧"
    assert zh.display("今天天气很好，我们出去玩吧。", {"comma_to_space": False}) == "今天天气很好，我们出去玩吧"
    assert zh.display("真的吗？！", {}) == "真的吗？！"


def test_wrap_rules():
    zh = lang.get("zh-Hans")
    lines = zh.wrap("这是一句非常非常长的中文字幕　需要在合适的地方断开才好看", 16)
    assert all(len(l) <= 16 for l in lines) and len(lines) == 2
    en = lang.get("en")
    lines = en.wrap("This is a fairly long English subtitle line that needs to be wrapped nicely", 42)
    assert len(lines) == 2 and all(len(l) <= 42 for l in lines)
    assert abs(len(lines[0]) - len(lines[1])) < 12  # 两行尽量等长
    ja = lang.get("ja")
    assert all(not l.startswith(("、", "。")) for l in ja.wrap("あいうえおかきくけこさしすせそ、たちつてと", 15))


# ---------------- 配置 ----------------


def test_config_layers(tmp_path, isolated_home):
    (isolated_home / "config.toml").write_text('[llm]\nmodel = "user-model"\n[asr]\nmodel = "small"\n', encoding="utf-8")
    sdir = isolated_home / "series" / "show"
    sdir.mkdir(parents=True)
    (sdir / "series.toml").write_text('[project]\ncontext = "作品说明"\n[asr]\nmodel = "medium"\n', encoding="utf-8")
    proj = tmp_path / "project.toml"
    proj.write_text('[project]\nseries = "show"\n', encoding="utf-8")
    cfg, files = config.load(None, proj, {"llm": {"model": "cli-model"}})
    # 归入作品时，仅 project.context（节目说明）实时跟随 series.toml 共享，其余作品设置不参与合并
    assert cfg.project.context == "作品说明" and cfg.asr.model == "small"   # 用户层
    assert cfg.llm.model == "cli-model"        # 命令行最高
    assert files[-1] == "命令行" and not any("series" in f for f in files)
    assert cfg.pick("asr.model", "project.series") == {"asr.model": "small", "project.series": "show"}
    assert config.series_effective("show").asr.model == "medium"   # 作品的默认设置本身：用户层 + 作品设置


def test_llm_mode_auto(monkeypatch):
    cfg = config.Config()
    assert cfg.llm_mode() == "export"
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    cfg = config.Config.model_validate({"llm": {"model": "m"}})
    assert cfg.llm_mode() == "api"


# ---------------- 融合 ----------------

FUSION = config.FusionCfg().model_dump()


def _ocr(id_, start, end, text, rect=(0.3, 0.82, 0.7, 0.92), zone="bottom", lines=1, score=0.95):
    return {"id": id_, "start": start, "end": end, "text": text, "rect": list(rect), "zone": zone,
            "lines": lines, "score": score, "vertical": False}


def test_fuse_rules():
    ja = lang.get("ja")
    subs = [{"id": "c1", "start": 1.0, "end": 3.0, "text": "この港では"}]
    ocr = [
        _ocr("o1", 1.0, 3.0, "この港では"),                    # 与字幕重复 → 去掉
        _ocr("o2", 3.0, 5.0, "昔から鯛漁が盛んです"),           # 半句在画面字 → 台词
        _ocr("o3", 6.0, 8.0, "北海道・積丹町", rect=(0.04, 0.07, 0.27, 0.15), zone="top"),  # 说明
    ]
    asr = [
        {"id": "a1", "start": 9.0, "end": 10.5, "text": "よいしょっと"},            # 没有字幕覆盖 → 单独成条
        {"id": "a2", "start": 1.1, "end": 2.9, "text": "全然ちがう内容の言葉です"},  # 对不上 → 附为语音参考
        {"id": "a3", "start": 20.0, "end": 22.0, "text": "ご視聴ありがとうございました"},  # 幻觉 → 丢弃
    ]
    out = fuse(subs, ocr, asr, FUSION, ja, 30)
    kinds = {it["id"]: it["src"] for it in out["items"]}
    assert kinds == {"c1": "subs", "o2": "ocr", "o3": "ocr", "a1": "asr"}
    assert ocr[0]["dup_of"] == ["c1"]
    c1 = next(it for it in out["items"] if it["id"] == "c1")
    assert "全然" in c1["asr_hint"]
    assert out["stats"]["asr_total"] == 2


def test_fuse_dup_needs_most_of_the_text():
    """同时的字幕只说到画面字的一小段（“仮設。” 对 “おれ仮設におった”）：是另一句话，留着送去翻译；
    字幕基本都说到了（写法不同的“1kg”“１キロ”只差两三个字）还是算重复。"""
    ja = lang.get("ja")
    subs = [{"id": "c1", "start": 1.0, "end": 3.0, "text": "仮設。"},
            {"id": "c2", "start": 5.0, "end": 8.0, "text": "今年は１キロ８，０００円。"},
            {"id": "c3", "start": 10.0, "end": 12.0, "text": "落ち着きます？"}]
    ocr = [_ocr("o1", 1.0, 3.0, "おれ仮設におった"),
           _ocr("o2", 5.0, 8.0, "1kg ＝ 8,000円", rect=(0.6, 0.3, 0.9, 0.4), zone="middle"),
           _ocr("o3", 10.0, 12.0, "本が好きなので落ち着きます")]
    out = fuse(subs, ocr, [], FUSION, ja, 30)
    kept = {it["id"] for it in out["items"]}
    assert "o1" in kept and "o3" in kept and not ocr[0].get("dup_of")
    assert "o2" not in kept and ocr[1]["dup_of"] == ["c2"]

    # 非底部居中的章节标题只和旁白共用了一个词（「追憶のアジサイ」对「アジサイと…」）：不算重复，留作说明
    sub_nar = [{"id": "c459", "start": 3146.6, "end": 3151.2, "text": "アジサイと 心潤すラブストーリー｡"}]
    title = _ocr("o2134", 3146.9, 3151.7, "追憶のアジサイ", rect=(0.5, 0.763, 0.891, 0.867), zone="bottom")
    out2 = fuse(sub_nar, [title], [], FUSION, ja, 3600)
    assert not title.get("dup_of")
    assert [(it["id"], it["src"]) for it in out2["items"] if it["id"] == "o2134"] == [("o2134", "ocr")]

    # A 说一句（底部居中画面字）后 B 紧接着复述 / 反问（广播字幕），尾韵重叠但起止错开：不硬去重，交给 organize
    subs_echo = [
        {"id": "c63", "start": 336.07, "end": 338.50, "text": "孫も　いっしょですね。"},
        {"id": "c64", "start": 343.33, "end": 346.50, "text": "（千代子）もうちょっと太るといいけど。"},
        {"id": "c70", "start": 400.0, "end": 402.5, "text": "もうちょっと太るといいけど？"},
    ]
    ocr_echo = [
        _ocr("o44", 334.71, 337.21, "孫もいっしょや"),
        _ocr("o47", 341.81, 345.31, "もうちょっと太るといいけどな"),
        _ocr("o70", 400.0, 402.5, "もうちょっと太るといいけどな"),
    ]
    out3 = fuse(subs_echo, ocr_echo, [], FUSION, ja, 3600)
    kept3 = {it["id"] for it in out3["items"]}
    assert {"o44", "o47", "o70"} <= kept3
    assert all(not e.get("dup_of") for e in ocr_echo)


def test_fuse_keeps_speech_when_screen_only_quotes_a_few_words():
    """没有字幕的预告：旁白一整句，画面上只打出其中两三个字（「伝統工芸」「建築」）。这句话单独放行进 organize，
    同时不再在融合层硬删画面字（避免短硬字幕被语音顶掉、语音又在 organize 里被下一屏顶掉而两头落空），统一交给 organize 裁决。"""
    ja = lang.get("ja")
    ocr = [_ocr("o1", 10.0, 12.5, "伝統工芸", rect=(0.08, 0.55, 0.49, 0.72), zone="middle"),
           _ocr("o2", 15.8, 17.4, "建築", rect=(0.05, 0.76, 0.28, 0.95)),
           _ocr("o3", 40.0, 43.0, "昔 昭和の夜汽車というのは"),
           _ocr("o4", 43.0, 46.0, "こういうほのかな明かりを"),
           _ocr("o5", 46.0, 49.0, "つけてたということで"),
           _ocr("o6", 60.0, 62.0, "踊り食いね"),
           _ocr("o154", 80.0, 81.9, "あと同時に"),
           _ocr("o155", 81.9, 87.0, "命を頂く 食材のありがたさ大事さ")]
    asr = [{"id": "a1", "start": 10.0, "end": 17.0, "text": "日本の伝統工芸をはじめ、各地の食文化、建築まで、"},
           {"id": "a2", "start": 40.0, "end": 49.0, "text": "昔昭和の夜汽車っていうのはこういうね、ほのかな明かりをですね、つけてたということで"},
           {"id": "a3", "start": 60.0, "end": 62.0, "text": "ね。そう、あ、踊り食いね、うん。"},
           {"id": "a96", "start": 80.4, "end": 83.7, "text": "ま、と同時に、命をいただくじゃないですけど、"}]
    out = fuse([], ocr, asr, FUSION, ja, 100)
    kept = {it["id"]: it for it in out["items"]}
    assert kept["a1"]["src"] == "asr" and {"o1", "o2"} <= set(kept)
    assert not ocr[0].get("dup_of") and not ocr[1].get("dup_of")
    assert {"o3", "o4", "o5", "o6", "a2", "a3"} <= set(kept)
    assert kept["a2"].get("ocr_overlap") is True and kept["a3"].get("ocr_overlap") is True
    assert {"o154", "o155", "a96"} <= set(kept) and not ocr[6].get("dup_of")


def test_fuse_keeps_bottom_interview_caption_shorter_than_speech():
    """采访硬字幕把话缩短了（语音还多说了两句）：融合层不预删画面字或语音，标记 ocr_overlap 一并交由 organize 合并去重。"""
    ja = lang.get("ja")
    ocr = [_ocr("o632", 1378.7, 1385.6, "豆を煮た弁当も何も\n雪の中に迷い込んでしまった", rect=(0.27, 0.83, 0.73, 0.98), lines=2)]
    asr = [{"id": "a281", "start": 1378.9, "end": 1385.2,
            "text": "豆を煮た弁当もなにも雪の中さ舞い込んでしまって、どこに置いたか忘れてしまって、見えないくなってしまって、"}]
    out = fuse([], ocr, asr, FUSION, ja, 2000)
    kept = {it["id"]: it for it in out["items"]}
    assert "o632" in kept and "a281" in kept and kept["a281"].get("ocr_overlap") is True and not ocr[0].get("dup_of")


def test_fuse_rescues_left_aligned_caption_line_from_sign_box():
    """字幕和旁边的价格牌连成一框、整框判成实物上的字：两行字幕左对齐，短的那行不居中，也要一起救回来；牌子上的字不要。"""
    ja = lang.get("ja")
    e = _ocr("o268", 688.7, 694.1, "わにで\n(ワニが)ほんと好き590油\nお正月くらいしか食べられないからかんす",
             rect=(0.22, 0.64, 0.92, 0.98), lines=3)
    e.update(kind="scene", pieces=[[0.8047, 0.6389, 0.9187, 0.7493, "わにで"], [0.6687, 0.7972, 0.7773, 0.9292, "590"],
                                      [0.2234, 0.8361, 0.5344, 0.9083, "(ワニが)ほんと好き"],
                                      [0.807, 0.8653, 0.9152, 0.9715, "かんす"],
                                      [0.2211, 0.9028, 0.7781, 0.9833, "お正月くらいしか食べられないから"]])
    asr = [{"id": "a1", "start": 688.0, "end": 694.0, "text": "美味しいんですよ。美味しい。 ほんと好き。ほんとお正月ぐらいしか食べれない。"}]
    out = fuse([], [e], asr, FUSION, ja, 1000)
    it = next(it for it in out["items"] if it["id"] == "o268")
    assert it["text"] == "(ワニが)ほんと好き\nお正月くらいしか食べられないから"


def test_fuse_splits_name_super_from_caption_and_joins_typed_out_head():
    """人名条和字幕连成一框：拆成人名条（说明）和字幕；字幕逐字出现时先认出的前半截并进完整的那条。
    上面一行不像人名条的（两人对话错开放）不拆。"""
    ja = lang.get("ja")
    head = _ocr("o1138", 3176.5, 3177.7, "どこでもな", rect=(0.1867, 0.9056, 0.3531, 0.9833))
    e = _ocr("o1141", 3177.7, 3187.3, "「ふすべ漬け」づくりの名人\n吉田和子さん\nどこでもな母ちゃんの仕事だったもんな",
             rect=(0.19, 0.67, 0.92, 0.98), lines=3)
    e["pieces"] = [[0.4867, 0.6708, 0.9211, 0.7597, "「ふすべ漬け」づくりの名人"], [0.6898, 0.7639, 0.9227, 0.8486, "吉田和子さん"],
                   [0.1883, 0.9069, 0.8109, 0.9792, "どこでもな母ちゃんの仕事だったもんな"]]
    talk = _ocr("o768", 1275.7, 1279.3, "変わんないですね\n調子どうですか？", rect=(0.137, 0.774, 0.637, 0.984), lines=2)
    talk["pieces"] = [[0.1328, 0.7674, 0.4273, 0.8444, "変わんないですね"], [0.3633, 0.9056, 0.6391, 0.9819, "調子どうですか？"]]
    out = fuse([], [head, e, talk], [], FUSION, ja, 4000)
    kept = {it["id"]: it for it in out["items"]}
    assert kept["o1141"]["text"] == "どこでもな母ちゃんの仕事だったもんな" and kept["o1141"]["start"] == 3176.5
    assert kept["o1141n"]["text"] == "「ふすべ漬け」づくりの名人\n吉田和子さん" and kept["o1141n"]["src"] == "ocr"
    assert "o1138" not in kept and head["dup_of"] == ["o1141"]
    assert kept["o768"]["text"] == "変わんないですね\n調子どうですか？" and "o768n" not in kept


def test_fuse_drops_model_reading_of_garbage_next_to_same_caption():
    """本地只认出「ER」的地方，复核时模型读成了和旁边那条差不多的一整句（字幕淡出那一刻编的）：按重复去掉。"""
    ja = lang.get("ja")
    a = _ocr("o1035", 2702.8, 2707.9, "NHKニュース　穴水町で「クチコ」作り最盛期（2011年）", rect=(0.02, 0.93, 0.45, 0.98))
    b = _ocr("o1036", 2706.0, 2709.7, "NHKニュース　九州で「クチコ」作り最盛期（2011年）", rect=(0.02, 0.94, 0.45, 0.98))
    a["text_local"], b["text_local"] = a["text"], "ER"
    out = fuse([], [a, b], [], FUSION, ja, 3000)
    assert {it["id"] for it in out["items"]} == {"o1035"}


def test_fuse_joins_one_caption_split_in_two():
    """同一行字幕被识别切成前后两条（背景一变跟踪就断了）：合成一条，不显示两遍；位置不同、隔得远的不合。"""
    ja = lang.get("ja")
    ocr = [_ocr("o842", 1876.9, 1880.2, "国連が昆虫食は世界の飢えを救う", rect=(0.16, 0.89, 0.84, 0.99)),
           _ocr("o844", 1880.2, 1881.3, "国連が 昆虫食は 世界の飢えを救う", rect=(0.17, 0.9, 0.84, 0.98)),
           _ocr("o900", 1900.0, 1902.0, "ありがとう"),
           _ocr("o901", 1905.0, 1907.0, "ありがとう")]
    out = fuse([], ocr, [], FUSION, ja, 2000)
    kept = {it["id"]: it for it in out["items"]}
    assert "o844" not in kept and kept["o842"]["end"] == 1881.3 and ocr[1]["dup_of"] == ["o842"]
    assert {"o900", "o901"} <= set(kept)


def test_fuse_unrelated_speech_under_screen_text_stands_alone():
    """标题卡挂了十几秒，旁白同时说“ぜひご覧ください”，和卡上的字一个词都对不上：是另一句话，单独成条。
    有实际广播字幕的地方、英文的话配日文画面字、只是“うん”这种应答的，照旧附为参考。"""
    ja = lang.get("ja")
    subs = [{"id": "c1", "start": 30.0, "end": 45.0, "text": "美味しい甘酒ができました。"}]
    ocr = [_ocr("o1", 0.0, 12.0, "毎週 水曜 夜７時３０分放送"),
           _ocr("o2", 20.0, 24.0, "とてもラッキーですね"),
           _ocr("o3", 30.0, 40.0, "自分たちが育てた米を原料にして作る甘酒"),
           _ocr("o4", 50.0, 55.0, "来年の夏頃には運転手になれるかもしれない")]
    asr = [{"id": "a1", "start": 9.0, "end": 10.5, "text": "ぜひご覧ください。"},
           {"id": "a2", "start": 20.5, "end": 23.0, "text": "We are very lucky."},
           {"id": "a3", "start": 32.0, "end": 34.0, "text": "生姜蜂蜜ってのがあるから。"},
           {"id": "a4", "start": 52.0, "end": 52.5, "text": "うん。"}]
    out = fuse(subs, ocr, asr, FUSION, ja, 100)
    kept = {it["id"]: it for it in out["items"]}
    assert kept["a1"]["src"] == "asr" and not kept["o1"].get("asr_hint")
    assert "a2" not in kept and kept["o2"]["asr_hint"] == "We are very lucky."
    assert "a3" not in kept and "a4" not in kept and kept["o4"]["asr_hint"] == "うん。"


def test_fuse_drops_music_only_subs():
    """只有「♬〜」的广播字幕过滤掉（一挂十几秒，还会把并进来的片名拉长），但不再拿来屏蔽同时间段的 ASR（如背景歌词或漏打对话）；带歌词的广播字幕留着。"""
    from nyasub.fusion.fuse import music_only

    assert music_only("♬〜") and music_only("♪ ～") and not music_only("♬今夜 どろぶねで") and not music_only("（笑い声）")
    ja = lang.get("ja")
    subs = [{"id": "c1", "start": 1.0, "end": 16.0, "text": "♬〜"},
            {"id": "c2", "start": 20.0, "end": 23.0, "text": "♬今夜 どろぶねで"}]
    asr = [{"id": "a1", "start": 3.0, "end": 9.0, "text": "a door marked nevermore,"}]
    out = fuse(subs, [], asr, FUSION, ja, 30)
    assert [it["id"] for it in out["items"]] == ["a1", "c2"] and out["stats"]["subs_music"] == 1
    assert out["items"][0]["src"] == "asr" and out["items"][0]["uncovered"] is True


# ---------------- 翻译结果校验 ----------------


def test_apply_result_and_flags():
    chunk = [
        {"id": "c1", "src": "subs", "start": 0, "end": 2, "text": "A"},
        {"id": "o2", "src": "telop", "start": 2, "end": 4, "text": "B", "ocr_score": 0.7},
        {"id": "a3", "src": "asr", "start": 5, "end": 6, "text": "C"},
    ]
    res = {"cues": [{"src": ["c1", "o2"], "type": "dialogue", "orig": "AB", "tr": "甲乙"},
                    {"src": ["c1"], "orig": "重复引用应被忽略", "tr": "x"}], "drop": []}
    cues, missing = apply_result(chunk, res, "zh-Hans", "ja")
    assert len(cues) == 1 and missing == ["a3"]
    c = cues[0]
    assert (c["start"], c["end"]) == (0, 4)
    assert c["onscreen"] and "ocr_low_conf" in c["flags"]
    c["tr"]["zh-Hans"]["text"] = "这是一句在四秒内根本念不完的非常非常长的中文译文" * 2  # 4 秒 48 字
    add_quality_flags(cues)
    assert "cps_high" in c["flags"] and c["review"] == "todo"


def test_merge_terms_prefers_known():
    known = [{"src": "積丹", "tr": "积丹（人工）"}]
    new = [{"src": "積丹", "tr": "积丹（模型）"}, {"src": "岬", "tr": "岬"}]
    assert [t["tr"] for t in merge_terms(known, new)] == ["积丹（人工）", "岬"]


# ---------------- 排版 ----------------


def _cue(**kw):
    c = {"id": "q1", "start": 0.0, "end": 6.0, "type": "dialogue", "sources": ["c1"], "onscreen": False,
         "orig": {"lang": "ja", "text": "前半の文です｜後半の文です"},
         "tr": {"zh-Hans": {"text": "前半句｜后半句"}, "en": {"text": "First half｜second half"}}, "flags": []}
    c.update(kw)
    return c


def _profile(cfg, *layers, **kw):
    cfg.render.layouts["_test"] = config.LayoutCfg(layers=list(layers))
    return ProfileCfg(name="t", default_layout="_test", **kw)


def _txt(lines):
    return [layout.plain(l) for l in lines]


def test_layout_split_by_bar_and_layers():
    cfg = config.Config.model_validate({"project": {"targets": ["zh-Hans", "en"]}})
    prof = _profile(cfg, LayerCfg(role="translation"), LayerCfg(role="translation", lang="en", style="sub"),
                    LayerCfg(role="original", show="auto", style="sub"))
    items = layout.build([_cue()], prof, cfg, "ja")
    assert len(items) == 2                          # 按“｜”拆成先后两条
    assert items[0]["end"] == items[1]["start"]
    first = [(ly.role, code, _txt(lines)) for ly, code, lines in items[0]["layers"]]
    assert first == [("translation", "zh-Hans", ["前半句"]), ("translation", "en", ["First half"]),
                     ("original", "ja", ["前半の文です"])]


def test_layout_auto_original_and_info():
    cfg = config.Config()
    prof = _profile(cfg, LayerCfg(role="translation"), LayerCfg(role="original", show="auto"))
    onscreen = _cue(onscreen=True, orig={"lang": "ja", "text": "原文"}, tr={"zh-Hans": {"text": "译文"}})
    info = _cue(id="q2", type="info", rect=[0.1, 0.1, 0.3, 0.15], orig={"lang": "ja", "text": "地名"},
                tr={"zh-Hans": {"text": "地名译文"}})
    items = layout.build([onscreen, info], prof, cfg, "ja")
    main = [i for i in items if i["kind"] == "main"]
    near = [i for i in items if i["kind"] == "info"]
    assert [ly.role for ly, _, _ in main[0]["layers"]] == ["translation"]  # 画面上有原文 → 不重复显示
    assert near[0]["rect"] and _txt(near[0]["layers"][0][2]) == ["地名译文"]
    off = layout.build([info], _profile(cfg, LayerCfg(role="translation"), type_layouts={"info": "off"}), cfg, "ja")
    assert off == []


def test_layout_missing_translation_falls_back_to_original():
    cfg = config.Config()
    prof = _profile(cfg, LayerCfg(role="translation"), LayerCfg(role="translation", lang="en"))
    items = layout.build([_cue(tr={}, orig={"lang": "ja", "text": "訳なし"})], prof, cfg, "ja")
    assert [(code, _txt(lines)) for _, code, lines in items[0]["layers"]] == [("ja", ["訳なし"])]  # 原文只显示一次
    # 有中文、没有英文：英文层留空，不拿原文顶替
    items = layout.build([_cue(tr={"zh-Hans": {"text": "有译文"}})], prof, cfg, "ja")
    assert [(code, _txt(lines)) for _, code, lines in items[0]["layers"]] == [("zh-Hans", ["有译文"])]


def test_fuse_drops_unconfirmed_screen_lines_nobody_says():
    """有证据才用：复核时两次读法对不上、本地也没把握的（unverified），或者没复核过、本地也没把握的台词，
    语音又对不上：不要。语音对得上的、本地有把握的、说明类的照旧。"""
    ja = lang.get("ja")
    ocr = [dict(_ocr("o245", 672.0, 673.6, "加他用のbに", rect=(0.84, 0.77, 0.88, 0.8), score=0.709)),
           dict(_ocr("o1036", 2706.0, 2709.7, "NHKニュース 九州で作り最盛期", rect=(0.02, 0.94, 0.45, 0.98)), unverified=True, text_local="ER"),
           dict(_ocr("o244", 671.9, 675.4, "お正月用と年末用"), text_local="お正月用と年末用"),
           dict(_ocr("o300", 700.0, 703.0, "ちょっと待って", score=0.7)),
           dict(_ocr("o301", 710.0, 713.0, "中村昭彦", rect=(0.05, 0.6, 0.2, 0.66), zone="middle", score=0.82))]
    asr = [{"id": "a0", "start": 671.9, "end": 675.4, "text": "お正月用と年末用。"},
           {"id": "a1", "start": 700.0, "end": 703.0, "text": "ちょっと待って。"}]
    out = fuse([], ocr, asr, FUSION, ja, 3000)
    kept = {it["id"] for it in out["items"]}
    assert {"o244", "o300", "o301"} <= kept and "o245" not in kept and "o1036" not in kept
    assert ocr[0]["dropped"] == ocr[1]["dropped"] == "unverified" and out["stats"]["ocr_unverified"] == 2


def test_asr_load_audio_bypasses_pyav(tmp_path, monkeypatch):
    """16kHz 16-bit WAV 直接用 wave 读取，不经过 faster-whisper 内部的 av.open（兼容 PyAV 19+）。"""
    import wave

    import av
    import numpy as np

    from nyasub.sources.asr import _load_audio

    def _boom(*args, **kwargs):
        raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")

    monkeypatch.setattr(av, "open", _boom)

    mono = tmp_path / "mono.wav"
    samples = np.array([0, 16384, -16384, 32767], dtype=np.int16)
    with wave.open(str(mono), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.tobytes())
    arr = _load_audio(mono)
    assert arr.dtype == np.float32 and len(arr) == 4
    assert np.allclose(arr[:3], [0.0, 0.5, -0.5], atol=1e-4)

    stereo = tmp_path / "stereo.wav"
    st = np.array([16384, -16384, 16384, 16384], dtype=np.int16)
    with wave.open(str(stereo), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(st.tobytes())
    arr2 = _load_audio(stereo)
    assert arr2.dtype == np.float32 and np.allclose(arr2, [0.0, 0.5], atol=1e-4)
