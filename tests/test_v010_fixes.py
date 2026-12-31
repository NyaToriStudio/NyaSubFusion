"""回归测试：
1. 2K ARIB STD-B24 DRCS 点阵外字解包、ISO-2022 引用扫描、图标防误判与 ASS「〓」回填；
2. 竖排台词高度按画布/字号自由放宽 + 垂直对称居中（不波及 info 说明牌分列与非竖排语言）；
3. 歌词 dock / 竖排 near 顺序短尾影修剪、同位淡出硬字幕豁免与 _dock_stack 竖排防踢底；
4. VLM 复核 plan_moments 换句边界保护（不复用过渡帧、同 snap_t 不覆盖）与 _keep_local 零交集不拼接；
5. 底部避让：顺序句/同句分屏保持一致稳定（不忽侧忽上/左右乒乓），多句并发仍可左右展开防堆塔。
"""
import numpy as np
from PIL import Image, ImageDraw

from nyasub.core.config import Config, LayerCfg, LayoutCfg, ProfileCfg
from nyasub.llm import refine
from nyasub.render import ass, layout
from nyasub.sources import arib_drcs


def _build_drcs_packet(set_byte: int, char_code: int, w: int, h: int, bitmap: bytes) -> bytes:
    """构造标准 ARIB STD-B24 同步 PES 包：含 0x30 1 字节 DRCS 定义 + 0x20 正文引用。"""
    # 0x30 unit: n_code(1) + code(2) + n_font(1) + font_mode(1) + depth(1) + w(1) + h(1) + bitmap
    u_drcs_body = bytes([1, set_byte, char_code, 1, 0x01, 0x00, w, h]) + bitmap
    u_drcs = b"\x1f\x30" + len(u_drcs_body).to_bytes(3, "big") + u_drcs_body
    # 0x20 unit: ESC * SP <set_byte> (designate DRCS to G2) + SS2 <char_code> + LS0
    u_text_body = bytes([0x1B, 0x2A, 0x20, set_byte, 0x19, char_code, 0x0F])
    u_text = b"\x1f\x20" + len(u_text_body).to_bytes(3, "big") + u_text_body
    loop = u_drcs + u_text
    stmt = bytes([0x3F]) + len(loop).to_bytes(3, "big") + loop
    dg = bytes([0x04, 0x00, 0x00]) + len(stmt).to_bytes(2, "big") + stmt
    return b"\x80\xff\xf0" + dg


def test_arib_drcs_packet_parse_patch_and_icon_guard(tmp_path, monkeypatch):
    bm = bytes([0xAA] * ((36 * 36) // 8))
    pkt = _build_drcs_packet(0x41, 0x21, 36, 36, bm)
    defs, usages = arib_drcs.parse_drcs_packet(pkt)
    assert (0x41, 0x21) in defs
    assert defs[(0x41, 0x21)]["w"] == 36 and defs[(0x41, 0x21)]["h"] == 36
    assert usages == [(0x41, 0x21)]

    ass_file = tmp_path / "sub.ass"
    ass_file.write_text(
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:30:22.01,0:30:26.61,Default,,0,0,0,,青森･八戸市の会社員 〓田英男さん｡\n"
        "Dialogue: 0,0:31:07.20,0:31:13.70,Default,,0,0,0,,気を取り直して 〓田さんが\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setattr(arib_drcs, "_drcs_cache_path", lambda: tmp_path / "drcs_cache.json")
    monkeypatch.setattr(
        arib_drcs,
        "_read_arib_packets_windows",
        lambda _v, _i, _ts: [(1822.28, pkt), (1867.47, pkt)],
    )
    calls = []
    monkeypatch.setattr(arib_drcs, "_ocr_drcs_kanji", lambda g: (calls.append(g["hash"]), "濵")[1])

    n = arib_drcs.patch_ass_drcs("dummy.ts", {"sub_index": 0, "codec": "arib_caption"}, str(ass_file))
    assert n == 2
    assert len(calls) == 1  # 同字形哈希走内存去重，仅识别一次
    patched = ass_file.read_text(encoding="utf-8-sig")
    assert "〓" not in patched
    assert "濵田英男さん｡" in patched and "濵田さんが" in patched

    # 再次处理同字形直接命中磁盘缓存，不再调用识别
    ass_file2 = tmp_path / "sub2.ass"
    ass_file2.write_text(
        "Dialogue: 0,0:30:22.01,0:30:26.61,Default,,0,0,0,,〓田さん\n",
        encoding="utf-8",
    )
    assert arib_drcs.patch_ass_drcs("dummy.ts", {"sub_index": 0, "codec": "arib_caption"}, str(ass_file2)) == 1
    assert len(calls) == 1


def test_arib_drcs_rejects_geometric_icons():
    """简单几何图标/手机图形不应被等比拉伸误判为「丨」等简单汉字。"""
    def _make(draw_fn):
        im = Image.new("L", (36, 36), 255)
        draw_fn(ImageDraw.Draw(im))
        arr = (np.array(im) < 128).astype(np.uint8)
        bits = "".join(str(x) for x in arr.ravel())
        bm = bytes(int(bits[i : i + 8].ljust(8, "0"), 2) for i in range(0, len(bits), 8))
        return {"w": 36, "h": 36, "bpp": 1, "bitmap": bm, "hash": "icon"}

    for fn in (
        lambda d: d.ellipse([4, 4, 31, 31], outline=0, width=3),
        lambda d: d.polygon([(18, 4), (4, 31), (31, 31)], outline=0, width=3),
        lambda d: (d.rectangle([10, 3, 25, 32], outline=0, width=2), d.rectangle([13, 7, 22, 24], fill=0)),
    ):
        assert arib_drcs._ocr_drcs_kanji(_make(fn)) is None


def test_vertical_dialogue_height_relaxed_and_centered_without_breaking_info_or_english():
    cfg = Config()
    cfg.render.styles["main"].size = 60
    prof = cfg.render.profiles[0]
    ocr_rects = {
        "o399": {"id": "o399", "start": 10.0, "end": 14.0, "rect": [0.887, 0.225, 0.9574, 0.767], "vertical": True},
        "o435": {"id": "o435", "start": 20.0, "end": 24.0, "rect": [0.059, 0.2514, 0.0957, 0.7514], "vertical": True},
        "o211": {"id": "o211", "start": 30.0, "end": 33.0, "rect": [0.9008, 0.3931, 0.9391, 0.6042], "vertical": True},
    }
    cues = [
        {"id": "q399", "start": 10.0, "end": 14.0, "type": "dialogue", "onscreen": True, "sources": ["o399"],
         "orig": {"lang": "ja", "text": "濱田さんにとって\nこの場所はどういう場所"},
         "tr": {"zh-Hans": {"text": "对滨田先生来说\n这里是个怎样的地方？"}}},
        {"id": "q435", "start": 20.0, "end": 24.0, "type": "dialogue", "onscreen": True, "sources": ["o435"],
         "orig": {"lang": "ja", "text": "どういう顔なんですか"},
         "tr": {"zh-Hans": {"text": "是什么样的表情呢？"}}},
        {"id": "q211", "start": 30.0, "end": 33.0, "type": "dialogue", "onscreen": True, "sources": ["o211"],
         "orig": {"lang": "ja", "text": "ご家族は？"},
         "tr": {"zh-Hans": {"text": "您的家人呢？"}}},
    ]
    items = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    _, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, list(ocr_rects.values()))
    by = {p["item"]["cue"]: p for p in placed}
    # q399 保持 2 列（不再因第 2 行 10 字 > 9 而拆成 3 列）
    assert len({x for x, _, _ in by["q399"]["vchars"]}) == 2
    # q435 与 q211 均保持 1 列，且 q211 围绕原竖条垂直中心（~538px）对称居中而非锁死顶边向下冲
    assert len({x for x, _, _ in by["q435"]["vchars"]}) == 1
    assert len({x for x, _, _ in by["q211"]["vchars"]}) == 1
    vbox211 = by["q211"]["vbox"]
    ref_cy = (0.3931 + 0.6042) / 2 * py
    assert abs((vbox211[1] + vbox211[3] / 2) - ref_cy) <= 10

    # 非竖排语言（如英文译文）自动保持横排，不受竖排逻辑影响
    cfg_en = Config()
    cfg_en.project.targets = ["en"]
    c_en = {"id": "qe", "start": 10.0, "end": 14.0, "type": "dialogue", "onscreen": True, "sources": ["o435"],
            "orig": {"lang": "ja", "text": "どういう顔なんですか"},
            "tr": {"en": {"text": "What kind of expression?"}}}
    items_en = layout.build([c_en], prof, cfg_en, "ja", ocr_rects=ocr_rects)
    _, _, _, placed_en = ass.place(items_en, prof, cfg_en.render.styles, 16 / 9, list(ocr_rects.values()))
    assert not placed_en[0].get("vchars")


def test_sequential_song_dock_and_near_trim_without_pingpong_or_gap():
    cfg = Config()
    cfg.render.styles["main"].size = 60
    cfg.render.layouts["歌词"] = LayoutCfg(
        placement="dock", align=7,
        layers=[LayerCfg(role="translation", show="on", style="main")],
    )
    prof = ProfileCfg(name="bilingual", default_layout="bilingual", type_layouts={"song": "歌词"})
    hardsub = [
        {"id": "o1", "start": 10.0, "end": 17.5, "rect": [0.1367, 0.1611, 0.1781, 0.5806], "vertical": True},
        {"id": "o2", "start": 17.25, "end": 24.65, "rect": [0.055, 0.24, 0.18, 0.76], "vertical": True},
        {"id": "o3", "start": 24.60, "end": 31.05, "rect": [0.053, 0.201, 0.182, 0.788], "vertical": True},
        {"id": "o4", "start": 30.70, "end": 35.90, "rect": [0.0922, 0.2694, 0.1375, 0.6917], "vertical": True},
    ]
    ocr_rects = {b["id"]: b for b in hardsub}
    base_cues = [
        {"id": "s0", "start": 3.0, "end": 10.32, "type": "song", "onscreen": False, "sources": ["c1"],
         "orig": {"lang": "ja", "text": "♬ 繁る巨木に"}, "tr": {"zh-Hans": {"text": "♬ 在繁茂巨木上"}}},
        {"id": "s1", "start": 10.0, "end": 17.5, "type": "song", "onscreen": True, "sources": ["o1"],
         "orig": {"lang": "ja", "text": "さっさ倒して"}, "tr": {"zh-Hans": {"text": "利落放倒 踏上树桩"}}},
        {"id": "s2", "start": 17.25, "end": 24.65, "type": "song", "onscreen": True, "sources": ["o2"],
         "orig": {"lang": "ja", "text": "血吹く素足に"}, "tr": {"zh-Hans": {"text": "鲜血直流的赤足上 黑土飞扬"}}},
        {"id": "s3", "start": 24.60, "end": 31.05, "type": "song", "onscreen": True, "sources": ["o3"],
         "orig": {"lang": "ja", "text": "どんと腕組み\nどんと腕組み"}, "tr": {"zh-Hans": {"text": "豪迈地挽起手臂\n豪迈地挽起手臂"}}},
        {"id": "s4", "start": 30.70, "end": 35.90, "type": "song", "onscreen": True, "sources": ["o4"],
         "orig": {"lang": "ja", "text": "たむろを築く"}, "tr": {"zh-Hans": {"text": "筑起聚落"}}},
    ]

    # 1) 默认 dock align=7 模式：顺序短尾影全部剪齐，全部稳定停靠左上角 (46, 46)，不出现一上一下乱跳
    items_dock = layout.build([dict(c) for c in base_cues], prof, cfg, "ja", ocr_rects=ocr_rects)
    _, _, _, placed_dock = ass.place(items_dock, prof, cfg.render.styles, 16 / 9, hardsub)
    for p in placed_dock:
        assert p["x"] == 46 and p["y"] == 46

    # 2) 手动绑定 near 跟随画面字：全部紧贴各自竖条右侧（间隙 <= 12px），不留 170~250px 大空档，且 s0 不被踢到底部
    near_cues = [dict(c) for c in base_cues]
    for c, b in zip(near_cues[1:], hardsub):
        c["near"] = b["rect"]
    items_near = layout.build(near_cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    px, _, _, placed_near = ass.place(items_near, prof, cfg.render.styles, 16 / 9, hardsub)
    by_n = {p["item"]["cue"]: p for p in placed_near}
    assert by_n["s0"]["y"] == 46
    for cid, b in zip(("s1", "s2", "s3", "s4"), hardsub):
        gap = by_n[cid]["vbox"][0] - round(b["rect"][2] * px)
        assert 0 <= gap <= 12


def test_refine_boundary_moment_and_keep_local_disjoint_guard():
    # 复现 #683/#684：o1451 紧接 o1453+o1454，背景字 o1452 在交界处 3503.16 建帧
    o1451 = {"id": "o1451", "start": 3500.31, "end": 3503.11, "snap_t": 3500.46,
             "rect": [0.380, 0.910, 0.620, 0.983], "text": "嫌だなって感じ"}
    o1452 = {"id": "o1452", "start": 3502.81, "end": 3504.01, "snap_t": 3503.16,
             "rect": [0.133, 0.322, 0.198, 0.430], "text": "好"}
    o1453 = {"id": "o1453", "start": 3503.11, "end": 3508.01, "snap_t": 3503.26,
             "rect": [0.304, 0.833, 0.695, 0.901], "text": "あ片づけないとだめだな"}
    o1454 = {"id": "o1454", "start": 3503.11, "end": 3508.01, "snap_t": 3503.26,
             "rect": [0.304, 0.913, 0.694, 0.979], "text": "ほんとにそういう感じだよ"}

    moments = refine.plan_moments([o1451, o1452, o1453, o1454])
    assert [e["id"] for e in moments[3503.16]] == ["o1452"]
    t_next = next(t for t, evs in moments.items() if any(e["id"] == "o1453" for e in evs))
    assert t_next > 3503.3 and {e["id"] for e in moments[t_next]} == {"o1453", "o1454"}

    # _keep_local 零交集不变量：完全无关的串帧文本严禁拼接进高置信度本地字幕
    assert refine._keep_local("嫌だなって感じ", "嫌だなって感じ", "ほんとにそういう感じだよ") == "ほんとにそういう感じだよ"
    # 合法补全（存在匹配行 + 补出漏检行）照常生效
    assert refine._keep_local(
        "あ片づけないとだめだな\nほんとにそういう感じだよ",
        "あ片づけないとだめだな\nほんとにそういう感じだよ",
        "ほんとにそういう感じだよ",
    ) == "あ片づけないとだめだな\nほんとにそういう感じだよ"


def test_bottom_avoidance_sequential_coherence_vs_concurrent_spread():
    cfg = Config()
    cfg.render.styles["main"].size = 60
    cfg.render.styles["sub"].size = 55
    prof = cfg.render.profiles[0]

    # 1) 顺序两句（含同句拆两屏）避让同一个底部画面字：统一居中上抬，不再前句在上方、后句突然掉到右下角
    obs = [{"id": "o1", "start": 10.0, "end": 22.0, "rect": [0.02, 0.68, 0.54, 0.98], "vertical": False}]
    seq_cues = [
        {"id": "q1", "start": 10.0, "end": 16.0, "type": "narration", "onscreen": False, "sources": ["c1"],
         "orig": {"lang": "ja", "text": "酸ヶ湯｡ 昭和29年 その効能と整った環境が認められ"},
         "tr": {"zh-Hans": {"text": "酸汤 昭和29年 其功效与完善的环境得到认可"}}},
        {"id": "q2", "start": 16.0, "end": 20.0, "type": "narration", "onscreen": False, "sources": ["c2"],
         "orig": {"lang": "ja", "text": "国民保養温泉地 第１号に｡"},
         "tr": {"zh-Hans": {"text": "成为国民保养温泉地第1号"}}},
    ]
    items_seq = layout.build(seq_cues, prof, cfg, "ja")
    _, _, _, placed_seq = ass.place(items_seq, prof, cfg.render.styles, 16 / 9, obs)
    by_s = {p["item"]["cue"]: p for p in placed_seq}
    assert by_s["q1"].get("x") is None and by_s["q2"].get("x") is None
    assert by_s["q1"]["margin_v"] == by_s["q2"]["margin_v"] > 200

    # 2) 3 句同时并发（+ 底部硬字幕）：仍允许向左右展开，不把全部 3 句堆成通天高塔
    conc_obs = [{"id": "o2", "start": 30.0, "end": 36.0, "rect": [0.35, 0.86, 0.65, 0.98], "vertical": False}]
    conc_cues = [
        {"id": "c1", "start": 30.0, "end": 35.0, "type": "dialogue", "onscreen": False, "sources": ["a1"],
         "orig": {"lang": "ja", "text": "みんなこっち"}, "tr": {"zh-Hans": {"text": "大家快过来"}}},
        {"id": "c2", "start": 30.2, "end": 35.0, "type": "dialogue", "onscreen": False, "sources": ["a2"],
         "orig": {"lang": "ja", "text": "すごい雪だ"}, "tr": {"zh-Hans": {"text": "好大的雪啊"}}},
        {"id": "c3", "start": 30.3, "end": 35.0, "type": "dialogue", "onscreen": False, "sources": ["a3"],
         "orig": {"lang": "ja", "text": "気をつけて"}, "tr": {"zh-Hans": {"text": "小心脚下"}}},
    ]
    items_conc = layout.build(conc_cues, prof, cfg, "ja")
    _, py, _, placed_conc = ass.place(items_conc, prof, cfg.render.styles, 16 / 9, conc_obs)
    # 至少有一句在左右侧展开（x is not None），且所有句都留在下半屏（不叠飞到画面顶部）
    assert any(p.get("x") is not None for p in placed_conc)
    assert all(p["margin_v"] < py * 0.55 for p in placed_conc)


def test_vertical_em_scale_spacing_and_orig_multicol_wrapping():
    from nyasub.render import fonts

    cfg = Config()
    cfg.render.styles["main"].size = 60
    prof = cfg.render.profiles[0]
    ocr_rects = {
        # 2 列错落歌词框（复现 #499：血吹く素足に\n黒土弾む）
        "o500": {"id": "o500", "start": 10.0, "end": 16.0, "rect": [0.054, 0.172, 0.176, 0.815], "vertical": True},
        # 较矮的 1 列竖条（400px 高），配 14 字长句不应拉成通天单列
        "o_short": {"id": "o_short", "start": 20.0, "end": 25.0, "rect": [0.90, 0.30, 0.94, 0.67], "vertical": True},
    }
    cues = [
        {"id": "q500", "start": 10.0, "end": 16.0, "type": "song", "onscreen": True, "near": ocr_rects["o500"]["rect"],
         "sources": ["o500"], "orig": {"lang": "ja", "text": "血吹く素足に\n黒土弾む"},
         "tr": {"zh-Hans": {"text": "鲜血直流的赤足上 黑土飞扬"}}},
        {"id": "q500_manual", "start": 17.0, "end": 19.0, "type": "song", "onscreen": True, "near": ocr_rects["o500"]["rect"],
         "sources": ["o500"], "style_override": {"max_rows": 16},
         "orig": {"lang": "ja", "text": "血吹く素足に\n黒土弾む"},
         "tr": {"zh-Hans": {"text": "鲜血直流的赤足上 黑土飞扬"}}},
        {"id": "q_long", "start": 20.0, "end": 25.0, "type": "dialogue", "onscreen": True, "sources": ["o_short"],
         "orig": {"lang": "ja", "text": "短い原稿"},
         "tr": {"zh-Hans": {"text": "这句中文译文实在太长了 放一列会太高"}}},
    ]
    items = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    _, _, used, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, list(ocr_rects.values()))
    by = {p["item"]["cue"]: p for p in placed}

    # 1) 竖排字距按字体实际方块高度 em = size * em_scale 计算（而非虚宽的原始 ASS 字号）
    st = used[by["q500"]["style"]]
    expected_dy = st.size * fonts.metrics(st.font).em_scale * ass._ROW
    vc500 = by["q500"]["vchars"]
    xs = sorted({x for x, _, _ in vc500}, reverse=True)
    assert len(xs) == 2  # 原文 2 列 + 译文空格分段 → 自动折为 2 列
    cols = ["".join(ch for x, _, ch in sorted(vc500, key=lambda t: t[1]) if x == cx) for cx in xs]
    assert cols == ["鲜血直流的赤足上", "黑土飞扬"]
    ys0 = sorted(y for x, y, _ in vc500 if x == xs[0])
    assert abs((ys0[1] - ys0[0]) - expected_dy) <= 1.5
    assert (ys0[1] - ys0[0]) < st.size * 0.95  # 显著紧于旧版 size * 1.08 (64.8px)

    # 2) 手动指定 style_override.max_rows 仍拥有最高优先级，不被原文列数强拆
    assert len({x for x, _, _ in by["q500_manual"]["vchars"]}) == 1

    # 3) 中短竖条配超长单行译文：适度放宽但不拉成通天单列，自动拆成 2 列
    assert len({x for x, _, _ in by["q_long"]["vchars"]}) == 2
