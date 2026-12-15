"""v0.7.0 M3 测试：语音辅助多音字注音（listen 提取 readings，annotate 按 cue 粒度覆盖且人工词典优先）。"""
from nyasub.core.config import Config
from nyasub.core.pipeline import Options, Run
from nyasub.llm import listen


def test_listen_clean_note_extracts_valid_readings_and_covers_monologue_and_song():
    c_dlg = {"id": "q1", "start": 1.0, "end": 3.0, "type": "dialogue", "sources": ["c1"],
             "orig": {"lang": "ja", "text": "明日の希望を歌うよ"}}
    c_mono = {"id": "q2", "start": 4.0, "end": 6.0, "type": "monologue", "sources": ["a2"],
              "orig": {"lang": "ja", "text": "あの時、俺たちは"}}
    c_song = {"id": "q3", "start": 7.0, "end": 10.0, "type": "song", "sources": ["a3"],
              "orig": {"lang": "ja", "text": "生命への神秘を覚え"}}

    wins = listen.windows([c_dlg, c_mono, c_song])
    assert len(wins) == 1 and [c["id"] for c in wins[0][2]] == ["q1", "q2", "q3"]

    note = listen.clean_note({
        "kind": "陈述",
        "tone": "激昂",
        "readings": [
            {"src": "明日", "reading": "あす"},
            {"src": "不存在的词", "reading": "なに"},
            {"src": "歌う", "reading": "歌う"},
        ],
    }, c_dlg)
    assert note["readings"] == [{"src": "明日", "reading": "あす"}]
    # note_text 给翻译看时不混入 readings 字段
    assert "あす" not in listen.note_text({"listen": note})


def test_annotate_uses_per_cue_audio_readings_and_respects_user_dict_priority(tmp_path):
    """同一集里不同 cue 对同一多音字「明日」可按各自语音分别注音（あした vs あす），且人工词典优先级最高。"""
    vid = tmp_path / "ep1.mp4"
    vid.write_bytes(b"")
    cfg = Config()
    cfg.project.source = "ja"
    run = Run(vid, cfg, Options())
    run.src = "ja"
    run.results = {"ocr_refine": []}

    translated = {
        "glossary": {"terms": [{"src": "生命", "reading": "せいめい", "tr": "生命"}]},
        "cues": [
            {"id": "q1", "start": 0.0, "end": 2.0, "type": "dialogue", "sources": ["a1"], "onscreen": False,
             "orig": {"lang": "ja", "text": "明日また来ます"}, "tr": {"zh-Hans": {"text": "明天再来"}},
             "flags": [], "review": "ok",
             "listen": {"readings": [{"src": "明日", "reading": "あした"}]}},
            {"id": "q2", "start": 3.0, "end": 6.0, "type": "song", "sources": ["a2"], "onscreen": False,
             "orig": {"lang": "ja", "text": "明日の希望と生命"}, "tr": {"zh-Hans": {"text": "明日的希望与生命"}},
             "flags": [], "review": "ok",
             "listen": {"readings": [{"src": "明日", "reading": "あす"}, {"src": "生命", "reading": "いのち"}]}},
        ],
    }

    res = run._annotate(translated)
    w1 = {w["t"]: w for w in res["tokens"]["q1"]["orig"]}
    w2 = {w["t"]: w for w in res["tokens"]["q2"]["orig"]}
    assert w1["明日"]["segs"] == [["明日", "あした"]] and w1["明日"]["src"] == "audio"
    assert w2["明日"]["segs"] == [["明日", "あす"]] and w2["明日"]["src"] == "audio"
    # 语音听出的「いのち」优先级高于术语表默认「せいめい」
    assert w2["生命"]["segs"] == [["生命", "いのち"]] and w2["生命"]["src"] == "audio"


def test_arib_ttml_recovers_broadcast_furigana_hints(tmp_path):
    """4K 广播 ARIB-TTML 字幕里的振假名小字不再白白丢弃，能按坐标投影回收为官方读音提示。"""
    from nyasub.sources.subtitle import load_arib_ttml

    ttml = """<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling" xml:lang="ja">
  <head>
    <styling>
      <style xml:id="body" tts:fontSize="100px" tts:color="#FFFFFFFF"/>
      <style xml:id="ruby" tts:fontSize="50px" tts:color="#FFFFFFFF"/>
    </styling>
    <layout>
      <region xml:id="r_body" tts:origin="200px 800px" tts:extent="600px 120px"/>
      <region xml:id="r_ruby" tts:origin="200px 740px" tts:extent="200px 60px"/>
    </layout>
  </head>
  <body>
    <div begin="00:00:01.000" end="00:00:04.000">
      <p region="r_ruby"><span style="ruby">そら</span></p>
      <p region="r_body"><span style="body">宇宙の果て</span></p>
    </div>
  </body>
</tt>"""
    p = tmp_path / "arib.ttml"
    p.write_text(ttml, encoding="utf-8")
    cues = load_arib_ttml(str(p))
    assert len(cues) == 1
    assert cues[0]["text"] == "宇宙の果て"
    assert cues[0].get("ruby_hints") == [{"src": "宇宙", "reading": "そら"}]


def test_arib_ttml_svg_gaiji_mapping_and_ttf(tmp_path):
    """4K ARIB-TTML 内嵌的 SVG 外字：已知字形哈希自动映射到标准 Unicode，未知外字保留供前端 TTF 渲染。"""
    import io
    from fontTools.ttLib import TTFont
    from nyasub.sources.subtitle import (
        _ARIB_SVG_UNICODE,
        build_arib_gaiji_ttf,
        extract_arib_ttml_glyphs,
        load_arib_ttml,
    )

    known_d = "M100,100 L900,100 L500,900 z"
    unknown_d = "M100,200 C150,400 350,400 400,200 L400,800 z"  # 含三次贝塞尔曲线
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"><defs><font>
      <font-face units-per-em="1024" ascent="974" descent="50" />
      <glyph unicode="&#xe02d;" horiz-adv-x="1024" d="{known_d}" />
      <glyph unicode="&#xe099;" horiz-adv-x="1024" d="{unknown_d}" />
    </font></defs></svg>"""
    ttml = """<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling" xml:lang="ja">
  <head><styling><style xml:id="b" tts:fontSize="100px"/></styling>
  <layout><region xml:id="r" tts:origin="100px 800px" tts:extent="800px 120px"/></layout></head>
  <body><div begin="00:00:01.000" end="00:00:05.000">
    <p region="r"><span style="b">&#xe02d;歌&#xe099;</span></p>
  </div></body>
</tt>"""
    bin_path = tmp_path / "arib_ttml_2.bin"
    bin_path.write_bytes((svg + ttml).encode("utf-8"))

    glyphs = extract_arib_ttml_glyphs(bin_path)
    assert set(glyphs) == {0xE02D, 0xE099}

    # 临时注册 known_d 的哈希，验证已知外字转标准 Unicode、未知外字保留 PUA
    h_known = glyphs[0xE02D]["hash"]
    _ARIB_SVG_UNICODE[h_known] = "〽"
    try:
        cues = load_arib_ttml(str(bin_path))
        assert len(cues) == 1
        assert cues[0]["text"] == "〽歌\ue099"
    finally:
        _ARIB_SVG_UNICODE.pop(h_known, None)

    # 生成的 TrueType 字体应合法并包含全部 SVG 外字码位
    ttf = build_arib_gaiji_ttf(glyphs)
    assert len(ttf) > 200
    font = TTFont(io.BytesIO(ttf))
    cmap = font.getBestCmap()
    assert 0xE02D in cmap and 0xE099 in cmap


def test_export_strips_unmapped_pua(tmp_path):
    """未映射的私有区外字在导出 ASS / SRT 时自动清理，不留豆腐块，纯外字空条目不写出。"""
    from nyasub.core.config import Config, LayerCfg, LayoutCfg, ProfileCfg
    from nyasub.render import ass, layout, srt

    cfg = Config()
    cfg.render.layouts["orig_only"] = LayoutCfg(layers=[LayerCfg(role="original")])
    prof = ProfileCfg(name="t", default_layout="orig_only")
    cues = [
        {"id": "q1", "start": 1.0, "end": 3.0, "type": "dialogue", "onscreen": False,
         "orig": {"lang": "ja", "text": "〽歌\ue099テスト"}, "tr": {}, "sources": ["c1"]},
        {"id": "q2", "start": 4.0, "end": 6.0, "type": "dialogue", "onscreen": False,
         "orig": {"lang": "ja", "text": "\ue099"}, "tr": {}, "sources": ["c2"]},
    ]
    items = layout.build(cues, prof, cfg, "ja")
    ass_path = tmp_path / "out.ass"
    srt_path = tmp_path / "out.srt"
    ass.write(ass_path, items, prof, cfg.render.styles, 16 / 9, [])
    srt.write(srt_path, items)

    ass_txt = ass_path.read_text(encoding="utf-8-sig")
    srt_txt = srt_path.read_text(encoding="utf-8-sig")
    assert "\ue099" not in ass_txt and "〽歌テスト" in ass_txt
    assert "\ue099" not in srt_txt and "〽歌テスト" in srt_txt
    # 纯 PUA 条目 q2 不应生成空 Dialogue / 空 SRT 块
    assert len([l for l in ass_txt.splitlines() if l.startswith("Dialogue:")]) == 1
    assert srt_txt.strip().startswith("1\n") and "\n2\n" not in srt_txt


def test_arib_ttml_svg_gaiji_resolves_in_broadcast_and_kanji_cache(tmp_path, monkeypatch):
    """4K ARIB-TTML 外字在广播原样 ASS 与融合字幕中共用映射，且复杂汉字外字可通过识别缓存自动转标准 Unicode。"""
    from nyasub.render import broadcast
    from nyasub.sources import subtitle

    monkeypatch.setattr(subtitle, "_gaiji_cache_path", lambda: tmp_path / "gaiji_cache.json")
    complex_d = ("M100,100 L900,100 L900,200 L100,200 z "
                 "M200,300 L800,300 L800,600 L200,600 z "
                 "M150,700 L850,700 L850,900 L150,900 z " + ("L500,500 " * 40))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"><defs><font>
      <font-face units-per-em="1024" ascent="920" descent="104" />
      <glyph unicode="&#xe00a;" horiz-adv-x="1024" d="{complex_d}" />
    </font></defs></svg>"""
    ttml = """<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling" xml:lang="ja">
  <head><styling><style xml:id="b" tts:fontSize="144px 144px"/></styling>
  <layout><region xml:id="r" tts:origin="100px 800px" tts:extent="800px 200px"/></layout></head>
  <body><div begin="00:00:01.000" end="00:00:04.000">
    <p region="r"><span style="b">材料は&#x3000;&#xe00a;。</span></p>
  </div></body>
</tt>"""
    bin_path = tmp_path / "arib_ttml_2.bin"
    bin_path.write_bytes((svg + ttml).encode("utf-8"))

    calls = []
    monkeypatch.setattr(subtitle, "_ocr_arib_svg_kanji", lambda cp, g: (calls.append(cp), "葛")[1])

    cues = subtitle.load_arib_ttml(str(bin_path))
    assert cues[0]["text"] == "材料は\u3000葛。"
    assert len(calls) == 1

    # 第二次（例如导出广播字幕 .ja-broadcast.ass）直接命中持久化哈希缓存，不再重复跑 OCR
    docs, _ = broadcast.parse_ttml(str(bin_path))
    assert docs[0]["boxes"][0]["spans"][0]["text"] == "材料は\u3000葛。"
    assert len(calls) == 1


def test_unmapped_arib_gaiji_embeds_into_ass_and_mkv_font_collection(tmp_path):
    """无法转标准 Unicode 的 ARIB-TTML 特殊符号外字：ASS 用 \\fnNyaSubAribGaiji 切字体并恢复当前层字体，MKV/压制可自动收集并子集化内嵌该字体。"""
    from fontTools.ttLib import TTFont
    from nyasub.core.config import Config, LayerCfg, LayoutCfg, ProfileCfg
    from nyasub.render import ass, broadcast, layout, video
    from nyasub.sources import subtitle

    icon_d = "M100,200 C150,400 350,400 400,200 L400,800 z"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"><defs><font>
      <font-face units-per-em="1024" ascent="920" descent="104" />
      <glyph unicode="&#xe099;" horiz-adv-x="1024" d="{icon_d}" />
    </font></defs></svg>"""
    ttml = """<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling" xml:lang="ja">
  <head><styling><style xml:id="b" tts:fontSize="144px 144px"/></styling>
  <layout><region xml:id="r" tts:origin="100px 800px" tts:extent="800px 200px"/></layout></head>
  <body><div begin="00:00:01.000" end="00:00:04.000">
    <p region="r"><span style="b">記号&#xe099;あり</span></p>
  </div></body>
</tt>"""
    bin_path = tmp_path / "arib_ttml_2.bin"
    bin_path.write_bytes((svg + ttml).encode("utf-8"))

    glyphs = subtitle.extract_arib_ttml_glyphs(bin_path)
    ttf_path = tmp_path / "arib_glyphs.ttf"
    ttf_path.write_bytes(subtitle.build_arib_gaiji_ttf(glyphs))

    # 1) 双语 ASS 导出：保留 0xE099 并切 NyaSubAribGaiji，再恢复到 sub 层字体（Yu Gothic）
    cfg = Config()
    cfg.render.layouts["bi"] = LayoutCfg(layers=[
        LayerCfg(role="translation", lang="zh-Hans", style="main"),
        LayerCfg(role="original", style="sub"),
    ])
    prof = ProfileCfg(name="bi", default_layout="bi")
    cues = [{"id": "q1", "start": 1.0, "end": 4.0, "type": "dialogue", "onscreen": False,
             "orig": {"lang": "ja", "text": "記号\ue099あり"}, "tr": {"zh-Hans": {"text": "有记号"}}, "sources": ["c1"]}]
    items = layout.build(cues, prof, cfg, "ja")
    ass_path = tmp_path / "out.ass"
    ass.write(ass_path, items, prof, cfg.render.styles, 16 / 9, [], gaiji={0xE099})
    ass_txt = ass_path.read_text(encoding="utf-8-sig")
    sub_font = cfg.render.styles["sub"].font
    assert f"{{\\fnNyaSubAribGaiji}}\ue099{{\\fn{sub_font}}}" in ass_txt

    # 2) 广播原样 ASS 同样用 NyaSubAribGaiji 包装未映射外字
    bc_path = tmp_path / "bc.ass"
    broadcast.ttml_to_ass(bin_path, bc_path, font="MS Gothic")
    bc_font = broadcast.pick_font("MS Gothic")
    assert f"{{\\fnNyaSubAribGaiji}}\ue099{{\\fn{bc_font}}}" in bc_path.read_text(encoding="utf-8-sig")

    # 3) MKV 封装 / 压制字体收集：自动带上并子集化 NyaSubAribGaiji.ttf
    files, _ = video.collect_fonts([ass_path], tmp_path / "mux_fonts", mode="subset",
                                   extra_fonts={"NyaSubAribGaiji": ttf_path})
    gaiji_files = [f for f in files if f.name == "NyaSubAribGaiji.ttf"]
    assert len(gaiji_files) == 1
    assert 0xE099 in TTFont(gaiji_files[0]).getBestCmap()
