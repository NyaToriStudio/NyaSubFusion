"""全局不变量回归测试：OCR 轨迹收敛与物理拆轨、振假名描边容差、VLM 图文归组、卡片框契约、排版优先级与逐行/局部避让。"""
from nyasub import lang
from nyasub.core.config import Config, LayoutCfg, LayerCfg, ProfileCfg
from nyasub.core.pipeline import Options, Run
from nyasub.fusion.fuse import fuse
from nyasub.llm.refine import box_at, fold_dups, match_moment, plan_moments
from nyasub.render import ass, fonts, layout
from nyasub.sources import ocr


def _step_frames(frames, fps=10.0, need=5):
    active, nid = [], 1
    for i, dets in enumerate(frames):
        t = i / fps
        norm_dets = [{"text": txt, "rect": r, "score": sc, "vertical": False} for txt, r, sc in dets]
        nid = ocr._step(active, norm_dets, t, nid, need, lambda i=i: f"f{i}.jpg")
    return ocr._rejoin(active)


def test_centered_relayout_extension_and_static_shrink_split_but_left_anchored_reveal_stays_one():
    # 1) 居中重排扩句（いやだ -> いやだって？）：x0 明显左移 -> 拆成两条
    r1 = (576.0, 652.0, 704.0, 707.0)  # h=55
    r2 = (513.0, 652.0, 764.0, 707.0)  # x0 左移 63px > 0.4*55
    trs = _step_frames([[("いやだ", r1, 0.98)]] * 10 + [[("いやだって？", r2, 0.98)]] * 10)
    assert [t.best_text() for t in trs] == ["いやだ", "いやだって？"]

    # 2) 静态换句变短（それは大砲だよ -> 大砲？）：中间子串 + 标点变化 + 居中内缩 -> 拆成两条
    r3 = (484.0, 653.0, 796.0, 706.0)
    r4 = (572.0, 653.0, 708.0, 706.0)
    trs2 = _step_frames([[("それは大砲だよ", r3, 0.98)]] * 10 + [[("大砲？", r4, 0.98)]] * 10)
    assert [t.best_text() for t in trs2] == ["それは大砲だよ", "大砲？"]

    # 3) 左边缘锚定渐显追加（横須賀ネイビーバーガー -> 横須賀ネイビーバーガー ポテトMで）：保持一条，收敛到完整句与完整框
    ra = (287.0, 652.0, 775.0, 707.0)
    rb = (286.0, 652.0, 990.0, 707.0)
    trs3 = _step_frames([[("横須賀ネイビーバーガー", ra, 0.99)]] * 20 + [[("横須賀ネイビーバーガー ポテトMで", rb, 0.98)]] * 10)
    assert len(trs3) == 1
    assert trs3[0].best_text() == "横須賀ネイビーバーガー ポテトMで"
    mr = trs3[0].median_rect()
    assert mr[2] > 950.0  # 收敛到完整句宽度而非前半句


def test_single_frame_background_bloat_does_not_pollute_static_rect_or_snapshot():
    clean_r = (260.0, 600.0, 913.0, 652.0)   # h=52
    bloat_r = (251.0, 571.0, 1028.0, 675.0)  # h=104 (2x 虚大单帧背景擦碰)
    frames = [[("どんどん自分で整備できる機会を", clean_r, 0.99)]] * 8
    frames.append([("どんどん自分で整備できる機会を1", bloat_r, 0.85)])
    frames += [[("どんどん自分で整備できる機会を", clean_r, 0.99)]] * 8
    trs = _step_frames(frames)
    assert len(trs) == 1
    tr = trs[0]
    assert tr.best_text() == "どんどん自分で整備できる機会を"
    mr = tr.median_rect()
    assert abs(mr[1] - 600.0) < 1.0 and abs(mr[3] - 652.0) < 1.0
    _, sr, _ = tr.converged_snapshot(tr.best_text(), mr)
    assert (sr[3] - sr[1]) <= 60.0  # 单帧虚大框被淘汰


def test_plan_moments_does_not_reuse_earlier_frame_for_late_reveal():
    early = {"id": "o1", "start": 436.2, "end": 438.6, "snap_t": 437.0, "rect": [0.07, 0.06, 0.12, 0.12], "text": "USS"}
    reveal = {"id": "o2", "start": 435.7, "end": 442.2, "snap_t": 439.7, "rect": [0.22, 0.91, 0.77, 0.98], "text": "横須賀ネイビーバーガー ポテトMで"}
    moments = plan_moments([early, reveal])
    assert 439.7 in moments and reveal in moments[439.7]
    # 静态字幕 box_at 始终返回多帧稳健 rect，不被单帧 snap_rect 覆盖
    noisy = {"id": "o3", "start": 10.0, "end": 15.0, "snap_t": 12.0,
             "rect": [0.2, 0.83, 0.7, 0.90], "snap_rect": [0.19, 0.75, 0.80, 0.95], "crop_rect": [0.19, 0.75, 0.80, 0.95]}
    assert box_at(noisy, 12.0) == [0.2, 0.83, 0.7, 0.90]


def test_attach_ruby_tolerates_outline_touch():
    ja = lang.get("ja")
    base = {"id": "o2857", "start": 3474.9, "end": 3481.9, "text": "横須賀を“終のすみか”にしたいですか？",
            "rect": [0.0168, 0.7819, 0.6941, 0.8743], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99}
    ruby = {"id": "o2858", "start": 3475.0, "end": 3481.9, "text": "つい",
            "rect": [0.1773, 0.7611, 0.2227, 0.7986], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99}
    out = {e["id"]: e for e in ocr.attach_ruby([ruby, base], ja)}
    assert out["o2858"].get("ruby_of") == "o2857"
    assert out["o2857"]["ruby"][0]["base"] == "終"


def test_match_moment_co_matches_drifted_vlm_two_line_caption_but_not_progressive_reveal():
    # 同生同灭两行，VLM 框上偏仅命中第 1 行 -> 图文联合归入同组
    l1 = {"id": "o1", "start": 10.0, "end": 13.0, "rect": [0.39, 0.835, 0.60, 0.907], "text": "ママが怒るよ", "vertical": False}
    l2 = {"id": "o2", "start": 10.0, "end": 13.0, "rect": [0.39, 0.900, 0.60, 0.983], "text": "ママは君に..", "vertical": False}
    vlm = [{"text": "ママが怒るよ\nママは君に…", "kind": "caption", "box": [0.397, 0.764, 0.603, 0.910]}]
    groups, misses = match_moment(vlm, [(l1, l1["rect"]), (l2, l2["rect"])], {"o1", "o2"})
    assert misses == []
    assert len(groups) == 1 and [e["id"] for e in groups[0][0]] == ["o1", "o2"]

    # 逐行渐显（第 1 行早出现 2 秒）-> 严禁吸合，保持独立两组
    p1 = dict(l1, start=8.0)
    groups2, _ = match_moment(vlm, [(p1, p1["rect"]), (l2, l2["rect"])], {"o1", "o2"})
    assert len(groups2) == 2

    # fold_dups：跨帧复核后多行块含整行且紧邻 -> 逐行渐显走剥离，同生同灭走合并
    early_l1 = {"id": "o10", "start": 100.0, "end": 110.0, "rect": [0.20, 0.833, 0.71, 0.906], "text": "第一行", "kind": "caption"}
    late_both = {"id": "o11", "start": 104.0, "end": 110.0, "rect": [0.20, 0.832, 0.80, 0.983], "text": "第一行\n第二行",
                 "kind": "caption", "pieces": [[0.20, 0.904, 0.80, 0.979, "第二行"]]}
    evs = [early_l1, late_both]
    assert fold_dups(evs) == 0
    assert late_both["text"] == "第二行" and late_both["rect"] == [0.20, 0.904, 0.80, 0.979]


def test_group_layout_cards_propagates_merged_into_and_card_rect_to_hardsub_boxes(tmp_path):
    e1 = {"id": "o1", "start": 10.0, "end": 13.0, "rect": [0.39, 0.835, 0.60, 0.907],
          "text": "船が出ちゃって", "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99, "kind": "caption"}
    e2 = {"id": "o2", "start": 10.0, "end": 13.0, "rect": [0.33, 0.903, 0.67, 0.983],
          "text": "来ない人もいたんだよ", "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99, "kind": "caption"}
    events = [dict(e1), dict(e2)]
    fused = fuse([], events, [], Config().fusion.model_dump(), lang.get("ja"), duration=60.0)
    fused["ocr_marks"] = {e["id"]: {k: e[k] for k in ("dropped", "dup_of", "caption", "merged_into", "card_rect") if e.get(k)} for e in events}
    assert fused["ocr_marks"]["o2"]["merged_into"] == "o1"
    assert fused["ocr_marks"]["o1"]["card_rect"] == [0.33, 0.835, 0.67, 0.983]

    vid = tmp_path / "t.mp4"
    vid.write_bytes(b"")
    run = Run(str(vid), Config(), Options())
    cues = [{"id": "q1", "sources": ["o1"]}]
    boxes = run._hardsub_boxes([e1, e2], fused, cues=cues, avoid_overrides={})
    assert [b["id"] for b in boxes] == ["o1"]
    assert boxes[0]["rect"] == [0.33, 0.835, 0.67, 0.983]


def test_explicit_near_overrides_dock_layout_and_per_row_and_info_local_avoidance():
    cfg = Config()
    cfg.render.layouts["歌词"] = LayoutCfg(
        placement="dock", align=7,
        layers=[LayerCfg(role="translation", show="on", style="main")],
    )
    prof = ProfileCfg(name="bilingual", default_layout="bilingual", type_layouts={"song": "歌词", "info": "info"})

    # 1) 自定义 dock 版式（align=7）单条点“跟随画面字”：不再被 align=7 劫持，贴原竖条右侧
    song_near = {"id": "q1", "start": 10.0, "end": 20.0, "type": "song", "onscreen": True,
                 "orig": {"lang": "ja", "text": "眠れぬ夜"}, "tr": {"zh-Hans": {"text": "♪ 度过无数个不眠之夜\n引领我走向黎明"}},
                 "near": [0.0641, 0.1514, 0.1555, 0.8486]}
    song_dock = {"id": "q2", "start": 30.0, "end": 35.0, "type": "song", "onscreen": False,
                 "orig": {"lang": "ja", "text": "歌"}, "tr": {"zh-Hans": {"text": "♪ 歌声"}}}
    items = layout.build([song_near, song_dock], prof, cfg, "ja")
    by_c = {it["cue"]: it for it in items}
    assert by_c["q1"]["align"] is None and by_c["q1"]["near"] == song_near["near"]
    assert by_c["q2"]["align"] == 7
    _, _, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9,
                                [{"start": 10.0, "end": 20.0, "rect": [0.0641, 0.1514, 0.1555, 0.8486], "vertical": True}])
    p1 = next(p for p in placed if p["item"]["cue"] == "q1")
    assert p1["vbox"][0] >= int(0.1555 * 1920)  # 落在原竖条右侧而非被挤到左下角

    # 2) 多行逐行轮廓碰撞（#467）：短第一行落在左右人名条缝隙中，不盲目顶到人名条上方
    c_467 = {"id": "q467", "start": 100.0, "end": 104.0, "type": "dialogue", "onscreen": True, "sources": ["o3"],
             "orig": {"lang": "ja", "text": "ござをひいて\nままごとしたり"},
             "tr": {"zh-Hans": {"text": "铺上草席\n玩过家家 做了各种各样的事"}}}
    hboxes = [
        {"id": "o1", "start": 100.0, "end": 105.0, "rect": [0.0727, 0.6472, 0.3742, 0.7333], "vertical": False},
        {"id": "o2", "start": 100.0, "end": 105.0, "rect": [0.5664, 0.5958, 0.8688, 0.7333], "vertical": False},
        {"id": "o3", "start": 100.0, "end": 104.0, "rect": [0.2133, 0.8347, 0.7867, 0.9764], "vertical": False},
    ]
    items_467 = layout.build([c_467], prof, cfg, "ja", ocr_rects={b["id"]: b for b in hboxes})
    _, _, _, placed_467 = ass.place(items_467, prof, cfg.render.styles, 16 / 9, hboxes)
    assert placed_467[0]["y"] >= 880  # 紧贴硬字幕上方（约 891），不跳到人名条上方（633）

    # 3) info 局部微横移避让（#605）：左下角说明字仅横向擦碰底部台词 24px 时，向左微让留在原字上方，不飞 AN8
    c_605 = {"id": "q605", "start": 200.0, "end": 220.0, "type": "info", "onscreen": True,
             "orig": {"lang": "ja", "text": "撮影：平和船団メンバー"},
             "tr": {"zh-Hans": {"text": "摄影：和平船团成员"}},
             "rect": [0.0211, 0.9375, 0.2008, 0.9806]}
    hboxes_605 = [
        {"id": "o10", "start": 200.0, "end": 220.0, "rect": [0.0211, 0.9375, 0.2008, 0.9806], "vertical": False},
        {"id": "o11", "start": 208.0, "end": 213.0, "rect": [0.2281, 0.8319, 0.7711, 0.9778], "vertical": False},
    ]
    items_605 = layout.build([c_605], prof, cfg, "ja")
    _, _, _, placed_605 = ass.place(items_605, prof, cfg.render.styles, 16 / 9, hboxes_605)
    assert placed_605[0]["an"] == 1 and placed_605[0]["y"] > 950  # 紧贴原字正上方，不飞去 AN8(y=24)


def test_missing_font_metrics_fallback_keeps_layout_stable_cross_platform(monkeypatch):
    """非 Windows 环境未安装 Microsoft YaHei 时（系统 CJK 回退 / 无任何字体兜底），字宽与 em_scale 估算不虚胖。"""
    cfg = Config()
    prof = ProfileCfg(name="bilingual", default_layout="bilingual", type_layouts={"info": "info"})
    c_467 = {"id": "q467", "start": 100.0, "end": 104.0, "type": "dialogue", "onscreen": True, "sources": ["o3"],
             "orig": {"lang": "ja", "text": "ござをひいて\nままごとしたり"},
             "tr": {"zh-Hans": {"text": "铺上草席\n玩过家家 做了各种各样的事"}}}
    hboxes = [
        {"id": "o1", "start": 100.0, "end": 105.0, "rect": [0.0727, 0.6472, 0.3742, 0.7333], "vertical": False},
        {"id": "o2", "start": 100.0, "end": 105.0, "rect": [0.5664, 0.5958, 0.8688, 0.7333], "vertical": False},
        {"id": "o3", "start": 100.0, "end": 104.0, "rect": [0.2133, 0.8347, 0.7867, 0.9764], "vertical": False},
    ]
    items_467 = layout.build([c_467], prof, cfg, "ja", ocr_rects={b["id"]: b for b in hboxes})

    # 1) 完全无可用系统字体时：em_scale 走 0.75 兜底，字宽不按 1.0 虚胖，#467 仍紧贴硬字幕上方
    with monkeypatch.context() as mp:
        mp.setattr(fonts, "find", lambda *a, **k: None)
        fonts.metrics.cache_clear()
        try:
            m = fonts.metrics("Microsoft YaHei")
            assert not m.found and m.cmap is None
            assert 0.65 <= m.em_scale <= 0.85
            assert 160 <= m.width("铺上草席", 60) <= 200
            _, _, _, placed = ass.place(items_467, prof, cfg.render.styles, 16 / 9, hboxes)
            assert placed[0]["y"] >= 880
        finally:
            fonts.metrics.cache_clear()

    # 2) 请求字体未安装但系统有 CJK 回退字体时：found 为 False，但实际按回退字体度量且不虚胖
    m_missing = fonts.metrics("NonExistentFont_CrossPlatform_Test")
    assert not m_missing.found
    if any(fonts.find(fb) for fb in fonts._FALLBACK_FONTS):
        assert m_missing.cmap is not None
    assert 0.60 <= m_missing.em_scale <= 0.85
    assert 150 <= m_missing.width("铺上草席", 60) <= 205
    fonts.metrics.cache_clear()


def test_static_split_bridging_card_span_and_repeated_short_reaction_guard(tmp_path):
    """静态同框断档缝合（#75 / #143）与 card_span 契约闭合；底部短应答（<8 字）跨秒连说两遍绝不误并。"""
    ja = lang.get("ja")
    fcfg = Config().fusion.model_dump()

    # 1) #143：静岡市前半截 <1.0s 不被 _is_junk 误杀，与后半截跨 2.7s 缝合后自动与静岡県聚合成单张卡片，且不被长旁白吞掉
    subs = [{"id": "c86", "start": 759.967, "end": 765.833, "text": "東海道　３つ目の城下町\n静岡県静岡市。"}]
    asr = [{"id": "a1", "start": 760.53, "end": 765.01, "text": "東海道三つ目の城下町、静岡県静岡市。"}]
    o409 = {"id": "o409", "start": 759.725, "end": 767.425, "text": "静岡県",
            "rect": [0.2375, 0.7653, 0.2953, 0.8097], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.977}
    o411 = {"id": "o411", "start": 759.725, "end": 760.625, "text": "静岡市",
            "rect": [0.2344, 0.7903, 0.2961, 0.8431], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.999}
    o412 = {"id": "o412", "start": 763.325, "end": 767.425, "text": "静岡市",
            "rect": [0.2344, 0.7917, 0.2961, 0.8444], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.999}
    # 2) #75：长句底部居中硬字幕中间漏检/误读 1.2s，缝合为单条连续事件并回写 card_span
    o303 = {"id": "o303", "start": 389.725, "end": 390.025, "text": "住民自体が本当にのんびりしているから",
            "rect": [0.1891, 0.9042, 0.8109, 0.9833], "vertical": False, "lines": 1, "zone": "bottom", "score": 1.0}
    o304 = {"id": "o304", "start": 391.125, "end": 392.525, "text": "21",
            "rect": [0.1883, 0.9028, 0.8113, 0.9833], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.704}
    o305 = {"id": "o305", "start": 391.225, "end": 392.625, "text": "住民自体が本当にのんびりしているから",
            "rect": [0.1883, 0.9028, 0.8117, 0.9833], "vertical": False, "lines": 1, "zone": "bottom", "score": 1.0}
    # 3) 护栏：底部居中短应答（「そうそう」）隔 1.5s 真说了两遍 -> 保持独立两条
    r_ack = [0.42, 0.905, 0.58, 0.983]
    ack1 = {"id": "o1", "start": 10.0, "end": 11.0, "text": "そうそう", "rect": r_ack, "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99}
    ack2 = {"id": "o2", "start": 12.5, "end": 13.5, "text": "そうそう", "rect": r_ack, "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99}

    raw_events = [dict(x) for x in (ack1, ack2, o303, o304, o305, o409, o411, o412)]
    work_events = [dict(x) for x in raw_events]
    fused = fuse(subs, work_events, asr, fcfg, ja, duration=1000.0)
    fused["ocr_marks"] = {
        e["id"]: {k: e[k] for k in ("dropped", "dup_of", "caption", "merged_into", "card_rect", "card_span") if e.get(k)}
        for e in work_events
    }
    items = {it["id"]: it for it in fused["items"]}

    assert "o1" in items and "o2" in items
    assert "o303" in items and "o305" not in items
    assert items["o303"]["start"] == 389.725 and items["o303"]["end"] == 392.625
    assert "o409" in items and "o411" not in items and "o412" not in items
    assert items["o409"]["text"] == "静岡県\n静岡市"
    assert items["o409"]["start"] == 759.725 and items["o409"]["end"] == 767.425

    vid = tmp_path / "t.mp4"
    vid.write_bytes(b"")
    run = Run(str(vid), Config(), Options())
    boxes = {b["id"]: b for b in run._hardsub_boxes(raw_events, fused, cues=[
        {"id": "q75", "sources": ["o303"]}, {"id": "q143", "sources": ["o409"]},
    ], avoid_overrides={})}
    assert boxes["o303"]["start"] == 389.725 and boxes["o303"]["end"] == 392.625 and "o305" not in boxes
    assert boxes["o409"]["start"] == 759.725 and boxes["o409"]["end"] == 767.425 and "o411" not in boxes and "o412" not in boxes


def test_large_unspoken_display_title_vs_bloated_single_line_dialogue():
    """#108/#598 大号过场标题不误标为 telop 且提示词带「大字」；#428 仅纵向粘连虚高的普通台词不误标「大字」。"""
    from nyasub.llm import prompts

    ja = lang.get("ja")
    fcfg = Config().fusion.model_dump()
    subs = [{"id": "c65", "start": 594.7, "end": 600.7, "text": "明治になって石造りになった蔵の一つが狩野川沿いに残っています。"}]
    asr = [
        {"id": "a1", "start": 594.84, "end": 600.32, "text": "明治になって石造りになった蔵の一つが、狩野川沿いに残っています。"},
        {"id": "a2", "start": 2315.65, "end": 2318.72, "text": "そういう魅力っちゅうのがあるけどね、石には。"},
    ]
    o342 = {"id": "o342", "start": 592.925, "end": 601.525, "text": "おいしい城下",
            "rect": [0.4211, 0.7806, 0.9914, 0.9986], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.992}
    o1260 = {"id": "o1260", "start": 2315.425, "end": 2316.025, "text": "そういう魅力っちゅうのがあるでね石には",
             "rect": [0.1578, 0.8389, 0.8453, 0.9986], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.991}
    fused = fuse(subs, [dict(o342), dict(o1260)], asr, fcfg, ja, duration=3600.0)
    by_id = {it["id"]: it for it in fused["items"]}
    assert by_id["o342"]["src"] == "ocr"
    assert "大字" in prompts.item_line(by_id["o342"]) and "像台词" not in prompts.item_line(by_id["o342"])
    assert by_id["o1260"]["src"] == "ocr"
    assert "大字" not in prompts.item_line(by_id["o1260"])


def test_refine_ocr_outage_circuit_breaker_does_not_poison_text_local(tmp_path, monkeypatch):
    """VLM 失败（503 宕机或 400 重试耗尽）时一律异常中止、严禁静默回退本地 OCR 或伪造 text_local。"""
    import numpy as np
    import pytest
    from nyasub.llm import client, refine
    from nyasub.llm.client import FatalLLMError
    from nyasub.sources import media

    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"0")
    img_p = tmp_path / "f.jpg"
    ocr._imwrite(str(img_p), np.zeros((180, 320, 3), dtype=np.uint8))
    monkeypatch.setattr(media, "grab_frames", lambda _v, part, *_a, **_k: {round(t, 3): str(img_p) for t in part})

    base_evs = [
        {"id": f"o{i}", "start": float(i * 2), "end": float(i * 2 + 1.5), "snap_t": float(i * 2 + 0.5),
         "text": f"テスト字幕{i}", "rect": [0.2, 0.88, 0.8, 0.96], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99}
        for i in range(1, 31)
    ]

    # 1) 503 连续全灭：最多跑 2 批（24 帧）即熔断抛错，不空转完 30 帧，也不打 text_local
    calls_503 = []

    class Dead503:
        kind = "openai"

        def chat_json(self, *_a, **_k):
            calls_503.append(1)
            raise RuntimeError("大模型接口多次失败：Error code: 503")

    monkeypatch.setattr(client, "LLM", lambda *a, **k: Dead503())
    evs1 = [dict(e) for e in base_evs]
    with pytest.raises(RuntimeError, match="失败"):
        refine.refine_ocr(evs1, Config(), str(tmp_path), None, video=str(vid), size=(320, 180))
    assert len(calls_503) == 24
    assert not any("text_local" in e for e in evs1)

    # 2) 400/415/422 重试耗尽后的 FatalLLMError（无论首帧还是中途）：严禁静默跳过或回退本地 OCR，必须直接抛异常中止
    class NoVision400:
        kind = "openai"

        def chat_json(self, *_a, **_k):
            err = FatalLLMError("image input is not supported")
            err.status = 400
            raise err

    monkeypatch.setattr(client, "LLM", lambda *a, **k: NoVision400())
    evs2 = [dict(e) for e in base_evs[:3]]
    with pytest.raises(FatalLLMError, match="不回退本地 OCR"):
        refine.refine_ocr(evs2, Config(), str(tmp_path), None, video=str(vid), size=(320, 180))
    assert not any("text_local" in e for e in evs2)

    # 2b) 中途网关节点报 400（前 1 帧成功、第 2 帧报 400）：同样直接抛 FatalLLMError 中止，不写半成品缓存
    mid_400_calls = []

    class MidGateway400:
        kind = "openai"

        def chat_json(self, *_a, **_k):
            mid_400_calls.append(1)
            if len(mid_400_calls) >= 2:
                err = FatalLLMError("The 'gpt-6-luna' model is not supported when using Codex with a ChatGPT account.")
                err.status = 400
                raise err
            return {"items": [{"text": "テスト字幕1", "kind": "caption", "box": [200, 880, 800, 960]}]}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: MidGateway400())
    evs2b = [dict(e) for e in base_evs[:3]]
    with pytest.raises(FatalLLMError, match="不回退本地 OCR"):
        refine.refine_ocr(evs2b, Config(), str(tmp_path), None, video=str(vid), size=(320, 180))

    # 3) 偶发单帧 503：不静默放行进入后续翻译，抛错暂停以便基于 llm_cache 秒续补跑
    calls_one = []

    class OneBlip503:
        kind = "openai"

        def chat_json(self, system, *_a, **_k):
            calls_one.append(1)
            if len(calls_one) == 2:
                raise RuntimeError("大模型接口多次失败：Error code: 503")
            if "特写" in system:
                return {"text": "テスト字幕", "kind": "caption"}
            return {"items": []}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: OneBlip503())
    evs3 = [dict(e) for e in base_evs[:3]]
    with pytest.raises(RuntimeError, match="已暂停后续流程"):
        refine.refine_ocr(evs3, Config(), str(tmp_path), None, video=str(vid), size=(320, 180))

    # 4) 中途宕机（前 1 批成功、随后连续 2 批 503）：同样立即熔断中止，不跑完剩余批次
    calls_mid = []

    class MidOutage503:
        kind = "openai"

        def chat_json(self, system, *_a, **_k):
            if "特写" in system:
                return {"text": "ok", "kind": "caption"}
            calls_mid.append(1)
            if len(calls_mid) > 12:
                raise RuntimeError("大模型接口多次失败：Error code: 503")
            return {"items": []}

    monkeypatch.setattr(client, "LLM", lambda *a, **k: MidOutage503())
    evs4 = [dict(e) for e in base_evs] + [
        {"id": f"o{i}", "start": float(i * 2), "end": float(i * 2 + 1.5), "snap_t": float(i * 2 + 0.5),
         "text": f"テスト字幕{i}", "rect": [0.2, 0.88, 0.8, 0.96], "vertical": False, "lines": 1, "zone": "bottom", "score": 0.99}
        for i in range(31, 45)
    ]
    with pytest.raises(RuntimeError, match="连续多批全部失败"):
        refine.refine_ocr(evs4, Config(), str(tmp_path), None, video=str(vid), size=(320, 180))
    assert len(calls_mid) == 36  # 第 1 批 12 帧成功 + 第 2/3 批 24 帧失败后立即熔断，不再跑第 4 批


def test_llm_client_retries_transient_gateway_400_then_aborts_on_exhaustion(monkeypatch):
    """多节点网关偶发切到坏节点返回 HTTP 400 时先按 max_retries 重试；重试恢复即成功，重试耗尽抛 FatalLLMError(status=400)。"""
    import pytest
    import time
    from nyasub.core import config as config_mod
    from nyasub.llm import client
    from nyasub.llm.client import FatalLLMError

    monkeypatch.setenv("NYASUB_TEST_KEY", "x")
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    cfg = config_mod.Config.model_validate({"llm": {"model": "gpt-6-luna", "api_key_env": "NYASUB_TEST_KEY", "max_retries": 2}})
    llm = client.LLM(cfg)

    class BadNode400(Exception):
        status_code = 400

    class Resp:
        usage = None
        choices = [type("C", (), {"message": type("M", (), {"content": '{"ok": true}'})()})()]

    # 1) 第 1 次命中坏节点 400，第 2 次重试切到健康节点恢复
    calls = []

    def flaky_create(**_kw):
        calls.append(1)
        if len(calls) == 1:
            raise BadNode400("Error code: 400 - The 'gpt-6-luna' model is not supported when using Codex with a ChatGPT account.")
        return Resp()

    monkeypatch.setattr(llm.client.chat.completions, "create", flaky_create)
    assert llm._call("sys", "usr", None) == {"ok": True}
    assert len(calls) == 2

    # 2) 连续 1 + max_retries 次均报 400：重试耗尽后抛 FatalLLMError(status=400)
    calls.clear()

    def always_400(**_kw):
        calls.append(1)
        raise BadNode400("Error code: 400 - The 'gpt-6-luna' model is not supported when using Codex with a ChatGPT account.")

    monkeypatch.setattr(llm.client.chat.completions, "create", always_400)
    with pytest.raises(FatalLLMError, match="重试 2 次后仍失败") as ei:
        llm._call("sys", "usr", None)
    assert ei.value.status == 400
    assert len(calls) == 3

    # 3) 401 鉴权错误不浪费重试，首包立即抛 FatalLLMError(status=401)
    class BadAuth401(Exception):
        status_code = 401

    calls.clear()
    monkeypatch.setattr(llm.client.chat.completions, "create", lambda **_kw: (calls.append(1), (_ for _ in ()).throw(BadAuth401("invalid api key"))))
    with pytest.raises(FatalLLMError) as ei401:
        llm._call("sys", "usr", None)
    assert ei401.value.status == 401
    assert len(calls) == 1


def test_vlm_verified_hardsub_typo_correction_flags_ocr_fixed_without_forcing_show_orig():
    """#553：经 VLM 清晰确认的画面硬字幕（如原片印错「立抗ですね」）被 organize 结合语音/语境纠偏为「立坑ですね」时，
    自动挂 ocr_fixed（auto_edits applied=True）警告且不强制开启 show_orig；
    纯假名转同音汉字（「たてこうですね」→「立坑ですね」）、删同名外语装饰副标、半句语音拼接及未复核本地 OCR 均零误报。"""
    from nyasub import lang
    from nyasub.core import config
    from nyasub.fusion.fuse import fuse
    from nyasub.llm import translate

    ja = lang.get("ja")
    f_cfg = config.FusionCfg().model_dump()

    # 1) 经 VLM 确认（含 text_local）的原片硬字幕错字「立抗ですね」+ ASR「立坑ですね。」→ 整理为「立坑ですね」：触发 ocr_fixed，show_orig 保持未设置
    ocr_typo = [{
        "id": "o1711", "start": 3064.25, "end": 3067.45, "text": "立抗ですね", "text_local": "立抗ですね",
        "kind": "caption", "rect": [0.405, 0.879, 0.593, 0.962], "zone": "bottom", "lines": 1, "score": 1.0, "vertical": False,
    }]
    asr_ok = [{"id": "a768", "start": 3064.33, "end": 3065.33, "text": "立坑ですね。", "speaker": "S43"}]
    fused = fuse([], ocr_typo, asr_ok, f_cfg, ja, 3600.0)
    cues, _ = translate.apply_result(fused["items"], {
        "cues": [{"src": ["o1711", "a768"], "type": "dialogue", "orig": "立坑ですね"}], "drop": [],
    }, "zh-Hans", "ja", has_visual=True)
    assert len(cues) == 1
    c = cues[0]
    assert "ocr_fixed" in c["flags"] and "show_orig" not in c
    ae = next(x for x in c["auto_edits"] if x["kind"] == "ocr")
    assert ae["applied"] is True and ae["before"] == "立抗ですね" and ae["after"] == "立坑ですね"
    assert "抗→坑" in ae["reason"]

    # 2) 纯假名转同音汉字（「たてこうですね」→「立坑ですね」）：正常表记规范，零误报
    cues_kana, _ = translate.apply_result([
        {"id": "o1", "src": "ocr", "start": 1.0, "end": 3.0, "text": "たてこうですね", "vlm_verified": True, "rect": [0.4, 0.88, 0.6, 0.96]},
        {"id": "a1", "src": 2.0, "src": "asr", "start": 1.0, "end": 2.5, "text": "立坑ですね。"},
    ], {"cues": [{"src": ["o1", "a1"], "type": "dialogue", "orig": "立坑ですね"}], "drop": []}, "zh-Hans", "ja", has_visual=True)
    assert "ocr_fixed" not in cues_kana[0]["flags"] and not cues_kana[0].get("auto_edits")

    # 3) 删同名外语装饰副标（「新日本風土記\nSHIN NIHON FUDOKI」→「新日本風土記」）与半句拼接（「個人です」→「そうそう、個人です」）：零误报
    cues_norm, _ = translate.apply_result([
        {"id": "o2", "src": "ocr", "start": 5.0, "end": 8.0, "text": "新日本風土記\nSHIN NIHON FUDOKI", "vlm_verified": True, "rect": [0.7, 0.4, 0.95, 0.95]},
        {"id": "o3", "src": "ocr", "start": 10.0, "end": 12.0, "text": "個人です", "vlm_verified": True, "rect": [0.4, 0.88, 0.6, 0.96]},
        {"id": "a3", "src": "asr", "start": 9.2, "end": 12.0, "text": "そうそう、個人です。"},
    ], {"cues": [
        {"src": ["o2"], "type": "info", "orig": "新日本風土記"},
        {"src": ["a3", "o3"], "type": "dialogue", "orig": "そうそう、個人です"},
    ], "drop": []}, "zh-Hans", "ja", has_visual=True)
    assert all("ocr_fixed" not in x["flags"] and not x.get("auto_edits") for x in cues_norm)

    # 4) 未开视觉复核（无 vlm_verified）：本地 720p OCR 纠错不报警告，避免满屏打扰
    cues_local, _ = translate.apply_result([
        {"id": "o4", "src": "ocr", "start": 15.0, "end": 18.0, "text": "立抗ですね", "rect": [0.4, 0.88, 0.6, 0.96]},
        {"id": "a4", "src": "asr", "start": 15.0, "end": 17.0, "text": "立坑ですね。"},
    ], {"cues": [{"src": ["o4", "a4"], "type": "dialogue", "orig": "立坑ですね"}], "drop": []}, "zh-Hans", "ja", has_visual=True)
    assert "ocr_fixed" not in cues_local[0]["flags"] and not cues_local[0].get("auto_edits")


def test_merged_card_pieces_tighten_rect_on_downstream_trim_and_keep_same_block_deco(sample, tmp_path):
    """#606：_group_layout_cards 合并同生同灭相邻块时完整传递全量子块 card_pieces：
    1) 若下游删掉了混入的背景杂行（如 #606 笔记本字 o1814..o1820），_text_rects 能凭 card_pieces 精确收紧回底部字幕行；
    2) 若下游省掉的是紧贴主标题且水平包络在内的同块装饰小字（任意语种），tight_rect._same_block 按纯几何关系自动保留完整外框。"""
    from nyasub import lang
    from nyasub.core import config, pipeline
    from nyasub.fusion.fuse import fuse

    ja = lang.get("ja")
    raw_events = [
        # 实片 #606 真实坐标：笔记本手写字 o1814/o1815/o1819 与底部两行大字幕 o1821/o1822 在 4.2s 固定镜头内同生同灭粘连
        {"id": "o1814", "start": 3414.853, "end": 3419.053, "text": "本体引返し", "rect": [0.4992, 0.6694, 0.6094, 0.7181],
         "zone": "bottom", "lines": 1, "score": 0.90, "vertical": False,
         "pieces": [[0.4992, 0.6694, 0.6094, 0.7181, "本体引返し"]]},
        {"id": "o1815", "start": 3414.853, "end": 3419.053, "text": "バーカ-24×/900", "rect": [0.493, 0.7007, 0.632, 0.7576],
         "zone": "bottom", "lines": 1, "score": 0.90, "vertical": False,
         "pieces": [[0.493, 0.7007, 0.632, 0.7576, "バーカ-24×/900"]]},
        {"id": "o1819", "start": 3414.853, "end": 3419.053, "text": "本体引返しユビヌキの数", "rect": [0.4758, 0.7646, 0.6402, 0.8292],
         "zone": "bottom", "lines": 1, "score": 0.90, "vertical": False,
         "pieces": [[0.4758, 0.7646, 0.6402, 0.8292, "本体引返しユビヌキの数"]]},
        {"id": "o1821", "start": 3414.853, "end": 3419.053, "text": "それで全部型起こしてから", "rect": [0.2953, 0.8014, 0.7418, 0.8882],
         "zone": "bottom", "lines": 1, "score": 0.99, "vertical": False,
         "pieces": [[0.2953, 0.8014, 0.7418, 0.8882, "それで全部型起こしてから"]]},
        {"id": "o1822", "start": 3414.853, "end": 3419.053, "text": "作業したって感じですね", "rect": [0.2945, 0.875, 0.677, 0.9597],
         "zone": "bottom", "lines": 1, "score": 0.99, "vertical": False,
         "pieces": [[0.2945, 0.875, 0.677, 0.9597, "作業したって感じですね"]]},
        # 同块标题 + 紧贴主标题水平范围内的附属装饰小字（不限语种，纯几何 _same_block 保护）
        {"id": "o_logo1", "start": 10.0, "end": 15.0, "text": "ワイルドライフ", "rect": [0.18, 0.30, 0.42, 0.40],
         "zone": "middle", "lines": 1, "score": 0.99, "vertical": False},
        {"id": "o_logo2", "start": 10.0, "end": 15.0, "text": "自然紀行シリーズ", "rect": [0.22, 0.41, 0.38, 0.45],
         "zone": "middle", "lines": 1, "score": 0.99, "vertical": False},
    ]
    ev_copy = [dict(e) for e in raw_events]
    fused = fuse([], ev_copy, [], config.FusionCfg().model_dump(), ja, 3600.0)
    fused["ocr_marks"] = {
        e["id"]: {k: e[k] for k in ("dropped", "dup_of", "caption", "merged_into", "card_rect", "card_span", "card_text", "card_pieces") if e.get(k)}
        for e in ev_copy
    }
    assert len(fused["ocr_marks"]["o1814"]["card_pieces"]) == 5

    r = pipeline.Run(sample, config.Config(), pipeline.Options())
    r.src = "ja"
    r.results["probe"] = {"video": False, "duration": 3600.0}
    r.results["ocr_refine"] = raw_events
    r.results["fuse"] = fused
    cues = [
        {"id": "q606", "start": 3414.853, "end": 3419.053, "type": "dialogue", "sources": ["o1814"], "onscreen": True,
         "orig": {"lang": "ja", "text": "それで全部型起こしてから\n作業したって感じですね"}, "tr": {}},
        {"id": "q_logo", "start": 10.0, "end": 15.0, "type": "info", "sources": ["o_logo1"], "onscreen": True,
         "orig": {"lang": "ja", "text": "ワイルドライフ"}, "tr": {}},
    ]
    rects = r._text_rects(cues)
    assert rects["o1814"] == [0.2945, 0.8014, 0.7418, 0.9597]
    assert "o_logo1" not in rects  # 紧贴主标题内的同块装饰副标（不论何种文字）按纯几何 _same_block 保留完整外框


