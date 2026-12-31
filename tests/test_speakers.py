"""字幕里的说话人线索：一条字幕里的换行是换了一个人，还是一个人的话折行。
各种字幕格式给的线索不一样（广播字幕的颜色和位置、ASS 的样式、SRT 的“- ”），都没有就不下结论。"""
from nyasub.core import segments
from nyasub.llm.prompts import lines_text
from nyasub.sources.subtitle import load_cues, voices

YELLOW, WHITE = "#FFFF00FF", "#FFFFFFFF"


def test_broadcast_lines_by_color_and_alignment():
    # 采访者在左、回答的人在右，左右两边都没对齐：两个人（碰巧中心差不多，不能看中心）
    assert voices([("（取材者）百姓たちが作り上げた野菜。", (WHITE, 552, 3192, 216)),
                   ("そう　農家が。", (WHITE, 1432, 2392, 216))]) == [0, 1]
    # 旁白右对齐折行、左对齐缩进一个字折行：同一个人
    assert voices([("長さ３．５メートル　重さ８００グラムほどの", (YELLOW, 792, 3592, 216)),
                   ("特殊な道具を使います。", (YELLOW, 1912, 3592, 216))]) is None
    assert voices([("それでも", (YELLOW, 552, 1192, 216)), ("僅かに残る雪菜農家の中では　最年少。", (YELLOW, 632, 3352, 216))]) is None
    # 颜色不一样（旁白黄色、说话的人白色）：换了人
    assert voices([("そして…。", (YELLOW, 1512, 2232, 216)), ("川でとった鮭を使って作る　とばです。", (WHITE, 552, 3272, 216))]) == [0, 1]


def test_plain_text_markers_and_no_hint():
    # SRT 这类纯文字：只能看行首的说话人标记
    assert voices([("- 行くぞ", None), ("- うん", None)]) == [0, 1]
    assert voices([("これ　一美さん。", None), ("（康子）甘いやろ。", None)]) == [0, 1]
    # 什么线索都没有：不下结论，交给大模型
    assert voices([("鴨が飛び込むと　網の下が外れて", None), ("身動きできなくなる仕掛け。", None)]) is None


def test_ass_styles_mark_speakers(tmp_path):
    p = tmp_path / "a.ass"
    p.write_text("[Script Info]\nPlayResX: 1920\nPlayResY: 1080\n\n[V4+ Styles]\n"
                 "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
                 "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
                 "Style: A,Arial,50,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,40,1\n"
                 "Style: B,Arial,50,&H0000FFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,40,1\n\n"
                 "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                 "Dialogue: 0,0:00:01.00,0:00:03.00,A,,0,0,0,,おはよう\\N元気？\n"
                 "Dialogue: 0,0:00:01.00,0:00:03.00,B,,0,0,0,,うん\n", encoding="utf-8")
    cue = load_cues(str(p))[0]
    assert cue["text"] == "おはよう\n元気？\nうん" and cue["voices"] == [0, 0, 1]


def test_prompt_marks_speaker_change():
    assert lines_text({"text": "（取材者）百姓たちが作り上げた野菜。\nそう　農家が。", "voices": [0, 1]}) == \
        "（取材者）百姓たちが作り上げた野菜。 ‖ そう　農家が。"
    assert lines_text({"text": "藩は\n餌場である周辺の田んぼを守りました。"}) == "藩は / 餌場である周辺の田んぼを守りました。"


def test_split_inside_caption_rejoined_by_speaker():
    """大模型把一条字幕里两个人的话分成了两屏：合回一屏时两个人的话换行隔开；同一个人的折行接成一句。"""
    items = {"c470": {"id": "c470", "src": "subs", "start": 3111.6, "end": 3115.0,
                      "text": "（取材者）百姓たちが作り上げた野菜\nそう　農家が。", "voices": [0, 1]},
             "c51": {"id": "c51", "src": "subs", "start": 385.6, "end": 390.8, "text": "藩は\n餌場である周辺の田んぼを守りました。"}}
    two = {"id": "q1", "start": 3111.6, "end": 3115.0, "sources": ["c470"],
           "orig": {"lang": "ja", "text": "（取材者）百姓たちが作り上げた野菜｜そう　農家が。"}, "tr": {}}
    one = {"id": "q2", "start": 385.6, "end": 390.8, "sources": ["c51"],
           "orig": {"lang": "ja", "text": "藩は｜餌場である周辺の田んぼを守りました。"}, "tr": {}}
    assert segments.card_bars(two, items) == [1] and segments.voice_change(two, items, 1) is True
    assert segments.card_bars(one, items) == [1] and segments.voice_change(one, items, 1) is None


def test_unsure_layout_goes_to_model():
    from nyasub.sources.subtitle import speaker_check

    # 位置只错开一点、颜色一样：看不出来，交给大模型（附上各行的位置和颜色）
    lines = [("（取材者）この冬場の。", (WHITE, 1112, 2652, 216)), ("はい。", (WHITE, 1692, 2052, 216))]
    assert voices(lines) is None
    chk = speaker_check(lines, 3840)
    assert [x["text"] for x in chk] == ["（取材者）この冬場の。", "はい。"] and chk[1]["pos"] == "44%–53%"
    # 线索都确定（对齐的折行 / 明显分开）：不用问
    assert speaker_check([("それでも", (YELLOW, 552, 1192, 216)), ("僅かに残る", (YELLOW, 632, 3352, 216))], 3840) is None
    # 纯文字、没有任何标记的两行：看不出来
    assert speaker_check([("鴨が飛び込むと", None), ("身動きできなくなる仕掛け。", None)], 1920)


def test_split_two_speakers_by_speech_timing():
    from nyasub.fusion.speakers import split_speakers

    words = lambda t0, text, step=0.1: [{"w": ch, "s": round(t0 + k * step, 3)} for k, ch in enumerate(text)]
    segs = [{"start": 3108.5, "end": 3112.2, "words": words(3110.3, "百姓たちが作り上げた野菜")},
            {"start": 3114.0, "end": 3114.8, "words": words(3114.045, "そう農家が")}]
    subs = [{"id": "c470", "start": 3111.6, "end": 3115.0, "text": "（取材者）百姓たちが作り上げた野菜。\nそう　農家が。", "voices": [0, 1]},
            {"id": "c471", "start": 3115.4, "end": 3121.0, "text": "雪菜の歴史は\n江戸時代中ごろに遡ります。"}]
    out = split_speakers(subs, segs)
    # 第一位说话人按 ASR 真实收尾 + 0.35s 阅读缓冲收起（不在两句中间 2s 空档死挂）；第二位按 ASR 开口起
    assert [(c["id"], c["start"], c["end"], c["text"]) for c in out[:2]] == [
        ("c470", 3111.6, 3112.15, "（取材者）百姓たちが作り上げた野菜。"), ("c470b", 3113.965, 3115.0, "そう　農家が。")]
    assert out[1]["split_from"] == "c470" and "voices" not in out[0]
    assert out[2]["id"] == "c471" and out[2]["text"] == "雪菜の歴史は\n江戸時代中ごろに遡ります。"  # 一个人的折行不拆
    # 没有语音识别：不再盲按字数比硬切，保留整卡区间并发排布；太短拆不开的保持原样并保留 voices
    est = split_speakers([dict(subs[0])], [])
    assert [(c["id"], c["start"], c["end"]) for c in est] == [("c470", 3111.6, 3115.0), ("c470b", 3111.6, 3115.0)]
    unsplit = split_speakers([dict(subs[0], end=3112.3)], [])
    assert len(unsplit) == 1 and unsplit[0]["voices"] == [0, 1]


def test_split_speakers_segment_asr_and_short_reply_clamp():
    """云端 ASR 只有段级时间（无 words）也能对上开口时刻；无 ASR 时整卡并发保底，有部分 ASR 命中时未命中短问句嵌入剩余空窗。"""
    from nyasub.fusion.speakers import MIN_PART, split_speakers

    c59 = {"id": "c59", "start": 322.834, "end": 327.501,
           "text": "５か月かな…。\n５か月？\n５か月ぐらいですね。\nへえ〜。", "voices": [0, 1, 2, 3]}
    # 无 ASR：总时长 >= 4 * MIN_PART，4 段并发保留整卡时间，不做盲切
    out_no_asr = split_speakers([c59], [])
    assert [c["id"] for c in out_no_asr] == ["c59", "c59b", "c59c", "c59d"]
    assert all((c["start"], c["end"]) == (322.834, 327.501) for c in out_no_asr)

    # 段级 ASR（无 words）：应精准落到各段起点附近，且每段 >= MIN_PART
    segs = [
        {"start": 319.18, "end": 323.70, "text": "これはまだ何ヶ月かしら？5ヶ月かな、6ヶ月？5ヶ月…"},
        {"start": 323.74, "end": 326.00, "text": "5ヶ月、5ヶ月ぐらいですね。"},
        {"start": 326.00, "end": 326.25, "text": "へえー。"},
    ]
    out_asr = split_speakers([c59], segs)
    assert [c["id"] for c in out_asr] == ["c59", "c59b", "c59c", "c59d"]
    assert out_asr[3]["start"] >= 325.9
    assert all(c["end"] - c["start"] >= MIN_PART - 1e-6 for c in out_asr)

    # 多人齐声（如碰杯同声说「よろしくお願いします」后接「乾杯」）：共用匹配的真实语音区间，不挂到下一句末尾
    c374 = {"id": "c374", "start": 2030.5, "end": 2035.03,
            "text": "よろしくお願いします。\nよろしくお願いします。", "voices": [0, 1]}
    segs_chorus = [
        {"start": 2030.54, "end": 2031.93, "text": "よろしくお願いします。"},
        {"start": 2033.20, "end": 2034.60, "text": "乾杯！"},
    ]
    out_chorus = split_speakers([c374], segs_chorus)
    assert len(out_chorus) == 2
    assert out_chorus[0]["start"] == out_chorus[1]["start"]
    assert out_chorus[0]["end"] == out_chorus[1]["end"] < 2032.5


def test_model_judges_unsure_items():
    from nyasub.llm.speakers import judge

    class Fake:
        def chat_json(self, system, user):
            self.user = user
            return {"items": [{"id": "c1", "voices": [1, 1, 0]}, {"id": "c2", "voices": [0, 0]}, {"id": "c3", "voices": [0]}]}

    subs = [{"id": "c1", "start": 0, "end": 3, "text": "あ\nい\nう", "speaker_check": [{"text": "あ"}, {"text": "い"}, {"text": "う"}]},
            {"id": "c2", "start": 3, "end": 5, "text": "え\nお", "speaker_check": [{"text": "え"}, {"text": "お"}]},
            {"id": "c3", "start": 5, "end": 7, "text": "か\nき", "speaker_check": [{"text": "か"}, {"text": "き"}]}]
    llm = Fake()
    assert judge(llm, subs, [{"start": 0.5, "end": 2, "text": "あいう"}]) == (3, 1)
    assert subs[0]["voices"] == [0, 0, 1]                     # 按出场先后重新编号
    assert "voices" not in subs[1] and "voices" not in subs[2]  # 一个人 / 回答的行数不对：不拆
    assert "语音识别听到的" in llm.user and "前一条字幕" in llm.user


def test_long_line_split_by_model_and_timed_by_speech():
    from nyasub.core import config
    from nyasub.llm.translate import split_long

    cfg = config.Config()
    long_tr = "春天就把它围在塑料大棚里，再放进蜜蜂让它自行授粉，每年都用这种方法来保护种子"
    cue = {"id": "q9", "start": 100.0, "end": 108.0, "type": "narration", "sources": ["c9"], "flags": [],
           "orig": {"lang": "ja", "text": "春になるとビニールハウスに囲って中にミツバチを放して自家受粉するように毎年種を守ります"},
           "tr": {"zh-Hans": {"text": long_tr}}}
    bad = dict(cue, id="q10", orig=dict(cue["orig"]), tr={"zh-Hans": {"text": long_tr}})

    class Fake:
        def chat_json(self, system, user):
            return {"items": [
                {"id": "q9", "orig": "春になるとビニールハウスに囲って｜中にミツバチを放して自家受粉するように｜毎年種を守ります",
                 "tr": "春天就把它围在塑料大棚里｜再放进蜜蜂让它自行授粉｜每年都用这种方法来保护种子"},
                {"id": "q10", "orig": "春になると｜ハウスで守ります", "tr": "甲｜乙"}]}   # 改了原文的字：不用
    split_long(Fake(), [cue, bad], {}, __import__("nyasub").lang.get("ja"), "zh-Hans", cfg)
    assert cue["orig"]["text"].count("｜") == 2 and cue["tr"]["zh-Hans"]["text"].count("｜") == 2
    assert "｜" not in bad["orig"]["text"]
    # 每段的时间：用语音识别的逐字时间找每段开口的时刻
    words = lambda t0, text: [{"w": ch, "s": round(t0 + k * 0.1, 3)} for k, ch in enumerate(text)]
    segs = [{"start": 100.0, "end": 108.0, "words": words(100.2, "春になるとビニールハウスに囲って") + words(103.5, "中にミツバチを放して")
             + words(106.4, "毎年種を守ります")}]
    assert segments.speech_parts(cue, segs) == [[100.0, 103.5], [103.5, 106.4], [106.4, 108.0]]
    assert segments.speech_parts(cue, []) is None


def test_split_speakers_multi_signal_avoids_embedded_repeat_and_handles_missing_question():
    """议题 3 回归：
    1. 原广播字幕时间窗偏早（1316.667 蹭到上一句『すごく硬い竿なの。』尾巴 1316.75）时，
       『硬い？ / 硬い。』不能贪心错抢上一句修饰词组中间的『硬い』（1316.19–1316.49），
       应通过子句停顿/标点边界 + 说话人切换 + 全局单调配对精准落位到独立成句的 a299 与 a300；
    2. 即使第一句提问『硬い？』被 ASR 完全漏听（仅有 a298 与答句 a300），也绝不乱对到 a298 句中词，
       且答句 a300 自动归属第二分句、第一分句填入前段空闲窗口；
    3. 末尾带『➡』跨屏未说完的分句允许合法匹配下一段长语音的句首。"""
    from nyasub.fusion.speakers import split_speakers

    w_a298 = [
        {"w": "す", "s": 1315.85, "e": 1315.99}, {"w": "ご", "s": 1315.99, "e": 1316.089},
        {"w": "く", "s": 1316.089, "e": 1316.189}, {"w": "硬", "s": 1316.189, "e": 1316.34},
        {"w": "い", "s": 1316.34, "e": 1316.49}, {"w": "竿", "s": 1316.49, "e": 1316.669},
        {"w": "な", "s": 1316.669, "e": 1316.73}, {"w": "の", "s": 1316.73, "e": 1316.749},
        {"w": "。", "s": 1316.75, "e": 1316.75},
    ]
    w_a299 = [{"w": "硬", "s": 1317.33, "e": 1317.54}, {"w": "い", "s": 1317.54, "e": 1317.71}, {"w": "。", "s": 1317.71, "e": 1317.71}]
    w_a300 = [{"w": "硬", "s": 1318.11, "e": 1318.319}, {"w": "い", "s": 1318.319, "e": 1318.489}, {"w": "。", "s": 1318.49, "e": 1318.49}]
    segs = [
        {"start": 1315.85, "end": 1316.75, "speaker": "S11", "text": "すごく硬い竿なの。", "words": w_a298},
        {"start": 1317.33, "end": 1317.71, "speaker": "S24", "text": "硬い。", "words": w_a299},
        {"start": 1318.11, "end": 1318.49, "speaker": "S11", "text": "硬い。", "words": w_a300},
    ]
    c165 = {"id": "c165", "start": 1316.667, "end": 1318.733, "text": "硬い？\n硬い。", "voices": [0, 1]}

    out = split_speakers([c165], segs)
    assert [(c["id"], c["start"], c["end"], c["text"]) for c in out] == [
        ("c165", 1317.25, 1318.03, "硬い？"),
        ("c165b", 1318.03, 1318.733, "硬い。"),
    ]

    # 哪怕提问 a299 被 ASR 漏听，也绝不把『硬い？』乱对到『すごく[硬い]竿なの』肚子里，且 a300 准确归属答句 c165b
    out_miss_q = split_speakers([c165], [segs[0], segs[2]])
    assert out_miss_q[0]["start"] == 1316.667 and out_miss_q[0]["end"] == 1318.03
    assert out_miss_q[1]["start"] == 1318.03 and out_miss_q[1]["end"] == 1318.733

    # 末尾带 ➡ 跨屏未说完的分句合法匹配长句开头
    c225 = {"id": "c225", "start": 1815.7, "end": 1817.73, "text": "おいくらぐらいなんですか？\nこれは　ほとんど➡", "voices": [0, 1]}
    segs_cont = [
        {"start": 1816.073, "end": 1816.933, "text": "おいくらぐらいなんですか？"},
        {"start": 1817.113, "end": 1819.253, "text": "これはほとんど100万越しました、5個で。"},
    ]
    out_cont = split_speakers([c225], segs_cont)
    assert (out_cont[0]["start"], out_cont[0]["end"]) == (1815.7, 1817.033)
    assert out_cont[1]["start"] == 1817.033

