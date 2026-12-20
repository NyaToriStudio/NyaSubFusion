"""版式（render.layouts，配置格式 4）综合测试：
- v3 → v4 无损自动迁移与备份；
- 歌词场景（先原文后译文 + 左上角停靠 + 左对齐 + 独立样式 + 同停靠点重叠自动顺延叠放）；
- 优先级链（单条手动微调 > 单段/单条版式 > 类型映射 > 文件默认）与 follow_cue_layout=False 屏蔽；
- 类型映射为 off 跳过输出；
- 多段字幕（｜）分段 parts_layout 渲染与拆/合/切/换同步；
- 服务端 factory.layouts 与分段版式接口。
"""
import re
import tomllib

from nyasub.core import config, edits
from nyasub.core.config import Config, LayerCfg, LayoutCfg, ProfileCfg, StyleCfg
from nyasub.render import ass, layout, srt

from .test_server import client, opened  # noqa: F401


def _cue(cid, start, end, orig, tr, typ="dialogue", **extra):
    return {
        "id": cid, "start": start, "end": end, "type": typ, "sources": ["a1"], "onscreen": False,
        "orig": {"lang": "ja", "text": orig},
        "tr": {"zh-Hans": {"text": tr}} if tr else {},
        "flags": [],
        **extra,
    }


def test_v3_project_upgrades_losslessly_to_v4_with_backup(tmp_path, isolated_home):
    pf = tmp_path / "project.toml"
    pf.write_text("""version = 3
[render.styles.main]
size = 62
[render.styles.sub]
size = 36
[render.styles.info]
size = 44

[[render.profiles]]
name = "bilingual"
format = "ass"
filename = "{stem}.{tr}.{ext}"
info_mode = "near"
info_style = "info"
info_vertical = true
layers = [
  { role = "translation", style = "main" },
  { role = "original", show = "auto", style = "sub" },
]

[[render.profiles]]
name = "custom_orig_first"
format = "ass"
filename = "{stem}.custom.{ext}"
info_mode = "off"
layers = [
  { role = "original", show = "on", style = "sub" },
  { role = "translation", style = "main" },
]

[[render.profiles]]
name = "translation"
format = "srt"
filename = "{stem}.{tr}.{ext}"
info_mode = "top"
layers = [{ role = "translation", style = "main" }]
""", encoding="utf-8")

    cfg, _ = config.load(None, pf)
    raw = tomllib.loads(pf.read_text(encoding="utf-8"))
    assert raw["version"] == 4
    assert list((tmp_path / "backup").glob("project-*-v3.toml"))
    # v2 已删除的出厂样式不会在 v4 升级时复活
    assert set(cfg.render.styles) == {"main", "sub", "info"}
    # 与出厂一致的直接复用出厂版式名，定制的生成独立版式
    profs = {p.name: p for p in cfg.render.profiles}
    assert profs["bilingual"].default_layout == "bilingual"
    assert profs["bilingual"].type_layouts == {"info": "info", "name": "info", "title": "info"}
    assert profs["bilingual"].follow_cue_layout is True

    assert profs["custom_orig_first"].default_layout == "custom_orig_first"
    assert profs["custom_orig_first"].type_layouts == {"info": "off", "name": "off", "title": "off"}
    assert [l.role for l in cfg.render.layouts["custom_orig_first"].layers] == ["original", "translation"]

    assert profs["translation"].default_layout == "translation"
    assert profs["translation"].type_layouts == {"info": "info_top", "name": "info_top", "title": "info_top"}
    assert profs["translation"].follow_cue_layout is False


def test_lyrics_layout_orig_first_top_left_and_dock_stacking(tmp_path):
    cfg = Config()
    cfg.render.styles["song_orig"] = StyleCfg(font="Yu Gothic", size=40, color="#A8D8FF", outline=2)
    cfg.render.styles["song_tr"] = StyleCfg(font="Microsoft YaHei", size=44, color="#FFE680", outline=2)
    cfg.render.layouts["歌词"] = LayoutCfg(
        layers=[
            LayerCfg(role="original", show="on", style="song_orig"),
            LayerCfg(role="translation", style="song_tr"),
        ],
        placement="dock",
        align=7,
        text_align="start",
    )
    ass_prof = ProfileCfg(
        name="bilingual",
        default_layout="bilingual",
        type_layouts={"info": "info", "name": "info", "title": "info", "song": "歌词"},
        follow_cue_layout=True,
    )
    srt_prof = ProfileCfg(
        name="translation",
        format="srt",
        default_layout="translation",
        type_layouts={"info": "info_top", "name": "info_top", "title": "info_top"},
        follow_cue_layout=False,
    )

    cues = [
        _cue("s1", 10.0, 16.0, "夜空に星が降る", "星辰坠落夜空", typ="song"),
        _cue("s2", 12.0, 17.0, "君の名前を呼ぶ", "呼唤着你的名字", typ="song"),
        _cue("d1", 11.0, 15.0, "すごいね", "真厉害啊", typ="dialogue"),
        _cue("d2", 20.0, 23.0, "特別な台詞", "特殊台词", typ="dialogue", layout="歌词"),
    ]

    # 1) 双语 ASS：歌词按类型映射到“歌词”版式（先原文后译文、左上角左对齐），重叠歌词向下顺延不覆盖，底部台词不被截断
    items = layout.build(cues, ass_prof, cfg, "ja")
    by_cue = {it["cue"]: it for it in items}
    assert by_cue["s1"]["end"] == 16.0 and by_cue["d1"]["start"] == 11.0 and by_cue["d1"]["end"] == 15.0
    assert by_cue["s1"]["layout"] == "歌词" and by_cue["d2"]["layout"] == "歌词" and by_cue["d1"]["layout"] == "bilingual"

    out_ass = tmp_path / "out.ass"
    ass.write(out_ass, items, ass_prof, cfg.render.styles, 16 / 9, [])
    lines = [l for l in out_ass.read_text(encoding="utf-8-sig").splitlines() if l.startswith("Dialogue:")]
    s1_line = next(l for l in lines if "夜空に星が降る" in l)
    s2_line = next(l for l in lines if "君の名前を呼ぶ" in l)
    d1_line = next(l for l in lines if "真厉害啊" in l)
    d2_line = next(l for l in lines if "特別な台詞" in l)

    # 先原文（song_orig）后译文（song_tr）
    assert ",song_orig,," in s1_line and "{\\an7\\pos(" in s1_line
    assert s1_line.index("夜空に星が降る") < s1_line.index("{\\rsong_tr}星辰坠落夜空")
    assert ",song_orig,," in d2_line and "{\\an7\\pos(" in d2_line
    # 常规台词仍是先译文（main）后原文（sub）
    assert ",main,," in d1_line and d1_line.index("真厉害啊") < d1_line.index("{\\rsub}すごいね")

    # 两句同时出现的左上角歌词自动向下顺延叠放（s2 的 y 大于 s1 的 y）
    y1 = int(re.search(r"\\pos\(\d+,(\d+)\)", s1_line).group(1))
    y2 = int(re.search(r"\\pos\(\d+,(\d+)\)", s2_line).group(1))
    assert y2 > y1 + 40

    # 2) 纯译文 SRT：follow_cue_layout=False，忽略单条 layout="歌词"，始终只输出译文
    srt_items = layout.build(cues, srt_prof, cfg, "ja")
    out_srt = tmp_path / "out.srt"
    srt.write(out_srt, srt_items)
    srt_txt = out_srt.read_text(encoding="utf-8-sig")
    assert "星辰坠落夜空" in srt_txt and "特殊台词" in srt_txt
    assert "夜空に星が降る" not in srt_txt and "特別な台詞" not in srt_txt


def test_precedence_and_type_off():
    cfg = Config()
    cfg.render.layouts["top_left"] = LayoutCfg(
        layers=[LayerCfg(role="original", show="on", style="sub"), LayerCfg(role="translation", style="main")],
        placement="dock",
        align=7,
        text_align="start",
    )
    prof = ProfileCfg(
        name="bilingual",
        default_layout="bilingual",
        type_layouts={"sfx": "off", "song": "top_left"},
        follow_cue_layout=True,
    )
    # 1) sfx 映射为 off → 不输出
    c_sfx = _cue("q1", 1.0, 3.0, "ドン！", "咚！", typ="sfx")
    assert layout.build([c_sfx], prof, cfg, "ja") == []
    # 2) 单条手动微调（align=9, text_align="end", show_orig="off"）覆盖版式设定（align=7, text_align="start", show="on"）
    c_song = _cue("q2", 4.0, 8.0, "歌う", "歌唱", typ="song", align=9, text_align="end", show_orig="off")
    items = layout.build([c_song], prof, cfg, "ja")
    assert len(items) == 1
    assert items[0]["align"] == 9 and items[0]["text_align"] == "end"
    assert [ly.role for ly, _, _ in items[0]["layers"]] == ["translation"]


def test_multi_segment_parts_layout_and_edits():
    cfg = Config()
    cfg.render.layouts["歌词"] = LayoutCfg(
        layers=[LayerCfg(role="original", show="on", style="sub"), LayerCfg(role="translation", style="main")],
        placement="dock",
        align=7,
        text_align="start",
    )
    prof = ProfileCfg(name="bilingual", default_layout="bilingual", follow_cue_layout=True)
    cue = _cue(
        "q1", 0.0, 6.0, "前半｜後半", "前半译｜后半译",
        parts=[[0.0, 3.0], [3.0, 6.0]],
        parts_layout=[None, "歌词"],
    )
    items = layout.build([cue], prof, cfg, "ja")
    assert len(items) == 2
    by_start = {it["start"]: it for it in items}
    # 第一段跟随默认 bilingual（先译文后原文，常规底部）
    assert by_start[0.0]["layout"] == "bilingual" and by_start[0.0]["placement"] == "bottom"
    assert [ly.role for ly, _, _ in by_start[0.0]["layers"]] == ["translation", "original"]
    # 第二段使用“歌词”（先原文后译文，左上角停靠）
    assert by_start[3.0]["layout"] == "歌词" and by_start[3.0]["placement"] == "dock" and by_start[3.0]["align"] == 7
    assert [ly.role for ly, _, _ in by_start[3.0]["layers"]] == ["original", "translation"]

    # edits.py：互换分段与拆分成两条时，parts_layout 自动同步
    swapped = edits.piece_swap_fields(cue, 0, 1)
    assert swapped["parts_layout"] == ["歌词", None]
    ops, _ = edits.piece_split_ops(cue, [1])
    split_cues = edits.apply([cue], {"cues": {}, "ops": ops}, "ja")
    assert len(split_cues) == 2
    assert "layout" not in split_cues[0] and split_cues[1]["layout"] == "歌词"


def test_server_config_factory_and_layouts_validation(client, sample):
    pid, _ = opened(client, sample)
    r = client.get(f"/api/projects/{pid}/config").json()
    assert r["project"]["version"] == 4
    assert set(r["factory"]["layouts"]) == set(config.DEFAULT_LAYOUTS)
    assert set(config.DEFAULT_LAYOUTS).issubset(set(r["project"]["render"]["layouts"]))

    proj = r["project"]
    del proj["render"]["layouts"]["learn"]
    r2 = client.put(f"/api/projects/{pid}/config", json={"project": proj}).json()["config"]
    assert "learn" not in r2["effective"]["render"]["layouts"]

    proj["render"]["layouts"]["off"] = {"layers": [{"role": "translation", "style": "main"}]}
    assert client.put(f"/api/projects/{pid}/config", json={"project": proj}).status_code == 400


def test_stage_a_dual_track_and_free_slot_layout():
    """阶段 A：onscreen 台词自动绑定硬字幕（不被非硬字幕截断、不被插队），2D 槽位优先利用下方空位，手动竖排不越界。"""
    cfg = config.Config()
    prof = cfg.render.profiles[0]
    ocr_rects = {
        "o1": {"id": "o1", "start": 1.0, "end": 6.0, "rect": [0.25, 0.90, 0.75, 0.98], "vertical": False},
        "o2": {"id": "o2", "start": 5.6, "end": 9.0, "rect": [0.25, 0.90, 0.75, 0.98], "vertical": False},
        "o3": {"id": "o3", "start": 10.0, "end": 15.0, "rect": [0.45, 0.66, 0.72, 0.79], "vertical": False},
    }
    cues = [
        # 硬字幕台词 q1 与非硬字幕插话 q2 重叠，且与同位置下一句硬字幕 q3 有 0.4s 尾影重叠
        {"id": "q1", "start": 1.0, "end": 6.0, "type": "dialogue", "onscreen": True, "sources": ["o1"],
         "orig": {"lang": "ja", "text": "毎年飾ります"}, "tr": {"zh-Hans": {"text": "每年都会摆放"}}},
        {"id": "q2", "start": 2.5, "end": 4.5, "type": "dialogue", "onscreen": False, "sources": ["c2"],
         "orig": {"lang": "ja", "text": "そうですか"}, "tr": {"zh-Hans": {"text": "是这样吗"}}},
        {"id": "q3", "start": 5.6, "end": 9.0, "type": "dialogue", "onscreen": True, "sources": ["o2"],
         "orig": {"lang": "ja", "text": "私がやるんです"}, "tr": {"zh-Hans": {"text": "是我来做的"}}},
        # 旁白 q4 遇中低位画面字 o3（下方有 ~226px 空位），应微沉落在下方而非翻越飞上半空
        {"id": "q4", "start": 10.0, "end": 15.0, "type": "narration", "onscreen": False, "sources": ["c4"],
         "orig": {"lang": "ja", "text": "江戸時代 昆布で結ばれた富山と北海道は\n人の行き来も盛んでした。"},
         "tr": {"zh-Hans": {"text": "江户时代 富山与北海道因昆布结缘\n人员往来也十分频繁"}}},
        # 竖排手动拖放接近顶边，必须钳制在画布内（y >= 8）
        {"id": "q5", "start": 20.0, "end": 25.0, "type": "info", "onscreen": True, "sources": ["o5"],
         "rect": [0.15, 0.05, 0.19, 0.74], "pos": [0.36, 0.35], "vertical": True,
         "orig": {"lang": "ja", "text": "冬潮の哭けととどろく夜の宿\nのうわれを霙うつなり打たれゆく"},
         "tr": {"zh-Hans": {"text": "冬潮轰鸣似催泣 夜宿旅舍\n雨雪打野亦打我 任其击打而去"}}},
    ]
    boxes = list(ocr_rects.values())
    items = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    by_cue = {}
    for it in items:
        by_cue.setdefault(it["cue"], []).append(it)
    # 1. q1 自动绑定 o1，不被 q2 截断，仅在 5.6s 处被同位置下一句 q3 修剪尾影
    assert by_cue["q1"][0]["telop_bound"] is True
    assert by_cue["q1"][0]["start"] == 1.0 and by_cue["q1"][0]["end"] == 5.6

    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, boxes)
    p_by = {p["item"]["cue"]: p for p in placed}
    # 2. q1 紧贴 o1 上方，q2 避让到 q1 之上，绝不插进 o1 与 q1 之间
    assert p_by["q1"]["y"] <= int(0.90 * py)
    assert p_by["q2"]["margin_v"] > p_by["q1"]["margin_v"]
    # 3. q4 利用 o3 下方空位微沉贴底，而不是翻到 mv > 300
    assert p_by["q4"]["margin_v"] < 46
    # 4. q5 竖排手动拖放被钳制在画布内
    assert p_by["q5"]["vbox"][1] >= 8


def test_stage_c_per_cue_style_override_and_height(tmp_path):
    """阶段 C：单条样式覆盖（字号缩放、颜色、底框、竖排单列最大字数、横排不自动折行）不污染全局样式表且正常导出 ASS。"""
    cfg = config.Config()
    prof = cfg.render.profiles[0]
    orig_styles = {k: v.model_copy() for k, v in cfg.render.styles.items()}
    cues = [
        # 横排：缩小字号 + 禁止自动折行 + 自定义颜色与底框
        {"id": "q1", "start": 1.0, "end": 4.0, "type": "dialogue", "onscreen": False, "sources": ["c1"],
         "orig": {"lang": "ja", "text": "とても長い台詞を一行のまま出したい"},
         "tr": {"zh-Hans": {"text": "这是一句本来会被自动折成两行但我希望保持单行显示的较长译文"}},
         "style_override": {"size_scale": 0.8, "no_wrap": True, "color": "#FFEE66", "box": True}},
        # 竖排：手动拉高 max_rows=18，使 14 字保持单列而非被强行拆成两列
        {"id": "q2", "start": 5.0, "end": 9.0, "type": "info", "onscreen": True, "sources": ["o2"],
         "rect": [0.05, 0.40, 0.09, 0.70], "vertical": True,
         "orig": {"lang": "ja", "text": "荘内の酒と肴 周平独言より"},
         "tr": {"zh-Hans": {"text": "庄内的酒与下酒菜摘自周平独言"}},
         "style_override": {"max_rows": 18, "size_scale": 0.9}},
    ]
    items = layout.build(cues, prof, cfg, "ja")
    # 1. no_wrap 生效：q1 译文层仅 1 行
    q1_item = next(it for it in items if it["cue"] == "q1")
    tr_layer = next(lines for ly, _, lines in q1_item["layers"] if ly.role == "translation")
    assert len(tr_layer) == 1

    # 2. place 派生临时样式，不污染全局 cfg.render.styles，且 q2 竖排按 max_rows=18 保持单列
    px, py, used, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, [])
    assert cfg.render.styles == orig_styles
    derived = [k for k in used if "_o" in k]
    assert len(derived) >= 2
    p_by = {p["item"]["cue"]: p for p in placed}
    # q2 单列：所有字符 x 坐标相同
    xs = {x for x, _, _ in p_by["q2"]["vchars"]}
    assert len(xs) == 1

    # 3. 导出 ASS 包含派生样式定义（含新颜色与 BorderStyle=3）
    out_ass = tmp_path / "ov.ass"
    ass.write(str(out_ass), items, prof, cfg.render.styles, 16 / 9, [])
    text = out_ass.read_text(encoding="utf-8")
    assert any(f"Style: {d}," in text for d in derived)
    assert "&H0066EEFF" in text  # #FFEE66 -> &H0066EEFF


def test_universal_tall_obstacle_and_fullscreen_credits_fallback():
    """通用几何规则：
    1. 侧边竖排/高瘦框擦到底部宽台词时，优先横向微挪，绝不把台词踢上天；
    2. 全屏通高演职员表占满所有纵向空间无处安放时，优雅回退默认底边（mv=46），不乱跳顶边。"""
    cfg = config.Config()
    prof = cfg.render.profiles[0]
    cues = [
        # 较宽的底部台词擦到左侧竖排框（x=0.18..0.24, y=0.10..0.95）
        {"id": "q1", "start": 1.0, "end": 5.0, "type": "narration", "onscreen": False, "sources": ["c1"],
         "orig": {"lang": "ja", "text": "日本海の荒波が育んだ豊かな恵みと人々の暮らし"},
         "tr": {"zh-Hans": {"text": "日本海惊涛骇浪孕育出的丰饶馈赠与人们的生活"}}},
        # 全屏被从底滚到顶的多段障碍物占满，无任何无碰撞空槽
        {"id": "q2", "start": 10.0, "end": 15.0, "type": "narration", "onscreen": False, "sources": ["c2"],
         "orig": {"lang": "ja", "text": "また来年もお会いしましょう"},
         "tr": {"zh-Hans": {"text": "愿来年我们还能再次相会"}}},
    ]
    boxes = [
        {"id": "o_vert", "start": 1.0, "end": 5.0, "rect": [0.30, 0.10, 0.36, 0.95], "vertical": True},
        # 模拟全屏滚屏演职员表塞满中路 0.0..1.0
        {"id": "o_c1", "start": 10.0, "end": 15.0, "rect": [0.10, 0.00, 0.90, 0.35], "vertical": False},
        {"id": "o_c2", "start": 10.0, "end": 15.0, "rect": [0.10, 0.34, 0.90, 0.68], "vertical": False},
        {"id": "o_c3", "start": 10.0, "end": 15.0, "rect": [0.10, 0.67, 0.90, 1.00], "vertical": False},
    ]
    items = layout.build(cues, prof, cfg, "ja")
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, boxes)
    p = {x["item"]["cue"]: x for x in placed}
    # 1. q1 保持底部高度，横向微挪到竖条右侧，不飞上天
    assert p["q1"]["margin_v"] <= 46 and (p["q1"].get("x") or 0) > px / 2
    # 2. q2 满屏无空槽时优雅回退默认底边（mv=46），不撞顶边
    assert p["q2"]["margin_v"] == 46 and p["q2"].get("an", 2) == 2


def test_dual_track_extend_short_and_cross_track_trim(tmp_path):
    """全局双轨时间边界：
    1. 短纯声道台词（< min_duration）后紧跟 telop_bound 硬字幕台词时，_extend_short 不得跨过硬字幕起点；
    2. 短纯声道台词后跟非主台词 info 说明标签时，仍可正常延长到 min_duration；
    3. 跨轨顺序交替（bottom ↔ telop_bound）的 <=0.8s 尾影重叠被修剪，但不误伤真并发插话；
    4. 用户手动改过时间的字幕（edits.apply 标记 manual_time）不被 _extend_short 静默拉长，SRT 导出也不再强行补 0.8s。"""
    from nyasub.core import edits as edits_mod

    cfg = config.Config()
    prof = cfg.render.profiles[0]  # min_duration = 1.0
    ocr_rects = {
        "o1": {"id": "o1", "start": 10.6, "end": 14.0, "rect": [0.25, 0.86, 0.75, 0.96], "vertical": False},
        "o2": {"id": "o2", "start": 20.0, "end": 23.0, "rect": [0.25, 0.86, 0.75, 0.96], "vertical": False},
        "o3": {"id": "o3", "start": 30.0, "end": 34.0, "rect": [0.25, 0.86, 0.75, 0.96], "vertical": False},
    }
    raw_cues = [
        # 场景 1：两条同时结束的短纯声道台词紧挨着后面的 telop_bound 硬字幕（o1 在 10.6 开始）
        {"id": "q1a", "start": 10.0, "end": 10.55, "type": "dialogue", "onscreen": False, "sources": ["c1"],
         "orig": {"lang": "ja", "text": "帰りたい？"}, "tr": {"zh-Hans": {"text": "想回去吗？"}}},
        {"id": "q1b", "start": 10.1, "end": 10.55, "type": "dialogue", "onscreen": False, "sources": ["c2"],
         "orig": {"lang": "ja", "text": "No."}, "tr": {"zh-Hans": {"text": "不想"}}},
        {"id": "q2", "start": 10.6, "end": 14.0, "type": "dialogue", "onscreen": True, "sources": ["o1"],
         "orig": {"lang": "ja", "text": "俺の人生はアメリカより…"}, "tr": {"zh-Hans": {"text": "我的人生比起在美国…"}}},
        # 场景 2：bottom → telop_bound 存在 0.4s 尾音重叠，telop_bound → bottom 存在 0.3s 尾影重叠
        {"id": "q3", "start": 18.0, "end": 20.4, "type": "dialogue", "onscreen": False, "sources": ["c3"],
         "orig": {"lang": "ja", "text": "前の台詞"}, "tr": {"zh-Hans": {"text": "前一句"}}},
        {"id": "q4", "start": 20.0, "end": 23.0, "type": "dialogue", "onscreen": True, "sources": ["o2"],
         "orig": {"lang": "ja", "text": "硬字幕の台詞"}, "tr": {"zh-Hans": {"text": "硬字幕台词"}}},
        {"id": "q5", "start": 22.7, "end": 25.0, "type": "dialogue", "onscreen": False, "sources": ["c5"],
         "orig": {"lang": "ja", "text": "次の台詞"}, "tr": {"zh-Hans": {"text": "下一句"}}},
        # 场景 3：短台词后仅跟 info 说明牌（非主台词流），应照常延长到 min_duration=1.0s
        {"id": "q6", "start": 30.0, "end": 30.4, "type": "dialogue", "onscreen": False, "sources": ["c6"],
         "orig": {"lang": "ja", "text": "はい"}, "tr": {"zh-Hans": {"text": "好的"}}},
        {"id": "q7", "start": 30.5, "end": 34.0, "type": "info", "onscreen": True, "sources": ["o3"],
         "rect": [0.10, 0.10, 0.30, 0.20],
         "orig": {"lang": "ja", "text": "東京"}, "tr": {"zh-Hans": {"text": "东京"}}},
        # 场景 4：用户手动把一条短字幕设为 40.0..40.45（后面无其他字幕）
        {"id": "q8", "start": 40.0, "end": 41.0, "type": "dialogue", "onscreen": False, "sources": ["c8"],
         "orig": {"lang": "ja", "text": "えっ"}, "tr": {"zh-Hans": {"text": "诶"}}},
    ]
    cues = edits_mod.apply(raw_cues, {"cues": {"q8": {"end": 40.45}}, "ops": []}, "ja")
    items = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    by = {it["cue"]: it for it in items}

    # 1. q1a / q1b 均被截停在 q2.start=10.6，绝不侵入 q2
    assert by["q1a"]["end"] <= 10.6
    assert by["q1b"]["end"] <= 10.6
    # 2. q3→q4 与 q4→q5 跨轨短尾影均被修剪，无重叠
    assert by["q3"]["end"] == 20.0
    assert by["q4"]["end"] == 22.7
    # 3. q6 不被 info 标签 q7 挡住，正常延长到 31.0
    assert by["q6"]["end"] == 31.0
    # 4. q8 手动改过结束时间：layout 与 SRT 均保持 40.45（所见即所得）
    assert by["q8"]["end"] == 40.45
    out_srt = tmp_path / "wysiwyg.srt"
    srt.write(out_srt, [by["q8"]])
    assert "00:00:40,000 --> 00:00:40,450" in out_srt.read_text(encoding="utf-8-sig")


def test_per_edge_manual_time_pos_speech_trim_and_sub_collision():
    """全局防重叠闭环：
    1. 只改过 start（即使历史记录同时带了未变的 end）或从机器候选（sources 非空）新建的字幕，manual_end=False，未动过的机器尾影照常修剪；
    2. 批量平移（_bulk_shifted=True）不锁死 manual_end；真正手动改过 end 或纯手工插入空字幕（无 sources）保留 manual_end=True；
    3. 下屏微调过 pos 的台词仍参与顺序台词修剪与 _extend_short 阻挡，而移到上屏的 pos 台词不被底边台词误剪；
    4. ass.place 对原画面硬字幕保持 200ms 尾影容差，但对已排中文字幕（含 pos 字幕）收紧到 20ms，杜绝可见短重叠同像素字压字。"""
    from nyasub.core import edits as edits_mod

    cfg = config.Config()
    prof = cfg.render.profiles[0]
    ocr_rects = {
        "o1": {"id": "o1", "start": 1.0, "end": 5.07, "rect": [0.25, 0.88, 0.75, 0.96], "vertical": False},
        "o2": {"id": "o2", "start": 5.0, "end": 8.0, "rect": [0.25, 0.88, 0.75, 0.96], "vertical": False},
        "o3": {"id": "o3", "start": 10.0, "end": 13.05, "rect": [0.25, 0.88, 0.75, 0.96], "vertical": False},
        "o4": {"id": "o4", "start": 13.0, "end": 16.0, "rect": [0.25, 0.88, 0.75, 0.96], "vertical": False},
        "o5": {"id": "o5", "start": 21.24, "end": 23.5, "rect": [0.30, 0.88, 0.70, 0.96], "vertical": False},
    }
    raw_cues = [
        # q1：历史编辑只改了 start（1.2 -> 1.0），end=5.07 未改；与 q2（5.0..8.0）的 70ms OCR 尾影应自动修剪
        {"id": "q1", "start": 1.2, "end": 5.07, "type": "dialogue", "onscreen": True, "sources": ["o1"],
          "orig": {"lang": "ja", "text": "先輩も教えてくれて"}, "tr": {"zh-Hans": {"text": "前辈也告诉了我"}}},
        {"id": "q2", "start": 5.0, "end": 8.0, "type": "dialogue", "onscreen": True, "sources": ["o2"],
          "orig": {"lang": "ja", "text": "通うようになりました"}, "tr": {"zh-Hans": {"text": "就常来这里了"}}},
        # q3：下屏微调过 pos=[0.5, 0.83]，与 q4 有 50ms 尾影重叠，应纳入顺序修剪；且前面的短句 q3_pre 不得延长穿过 q3
        {"id": "q3_pre", "start": 9.5, "end": 9.9, "type": "dialogue", "onscreen": False, "sources": ["c0"],
          "orig": {"lang": "ja", "text": "ほら"}, "tr": {"zh-Hans": {"text": "你看"}}},
        {"id": "q3", "start": 10.0, "end": 13.05, "type": "dialogue", "onscreen": True, "sources": ["o3"],
          "orig": {"lang": "ja", "text": "ママが怒るよ"}, "tr": {"zh-Hans": {"text": "妈妈会生气的"}}},
        {"id": "q4", "start": 13.0, "end": 16.0, "type": "dialogue", "onscreen": True, "sources": ["o4"],
          "orig": {"lang": "ja", "text": "本当にやりたいの？"}, "tr": {"zh-Hans": {"text": "你真的想做吗？"}}},
        # q5：对应硬字幕 o5（21.24..23.5）；前面将从语音候选 a1 新建 u1（20.5..21.48，仅拖过 start=20.4）
        {"id": "q5", "start": 21.24, "end": 23.5, "type": "dialogue", "onscreen": True, "sources": ["o5"],
          "orig": {"lang": "ja", "text": "数えました"}, "tr": {"zh-Hans": {"text": "我数过"}}},
        # q6 / q7：用户真手动把 q6.end 拉到 32.06，与 q7（32.0..34.0）产生 60ms 真实手工重叠
        {"id": "q6", "start": 30.0, "end": 31.8, "type": "dialogue", "onscreen": False, "sources": ["c6"],
          "orig": {"lang": "ja", "text": "それは大砲だよ"}, "tr": {"zh-Hans": {"text": "那是大炮哦"}}},
        {"id": "q7", "start": 32.0, "end": 34.0, "type": "dialogue", "onscreen": False, "sources": ["c7"],
          "orig": {"lang": "ja", "text": "大砲？"}, "tr": {"zh-Hans": {"text": "大炮？"}}},
    ]
    ed = {
        "cues": {
            "q1": {"start": 1.0, "end": 5.07},         # 仅 start 变了，end 与原值相同
            "q3": {"pos": [0.5, 0.83]},                # 下屏微调位置
            "u1": {"start": 20.4, "end": 21.48},       # 机器来源新建后仅改了 start
            "q6": {"end": 32.06},                      # 真正手动拉长了 end（重叠 60ms）
        },
        "ops": [
            {"op": "insert", "id": "u1", "start": 20.5, "end": 21.48, "type": "dialogue",
             "orig": "数えてた？", "tr": {"zh-Hans": "你数过吗？"}, "sources": ["a1"]},
        ],
    }
    cues = edits_mod.apply(raw_cues, ed, "ja")
    c_by = {c["id"]: c for c in cues}
    assert c_by["q1"]["manual_start"] is True and c_by["q1"]["manual_end"] is False
    assert c_by["u1"]["manual_start"] is True and c_by["u1"]["manual_end"] is False
    assert c_by["q6"]["manual_end"] is True

    items = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    by = {it["cue"]: it for it in items}
    # 1. 未改过 end 的机器尾影全部修剪干净
    assert by["q1"]["end"] == 5.0
    assert by["u1"]["end"] == 21.24
    # 2. 下屏 pos 台词 q3 阻挡 q3_pre 延长，且自身 50ms 尾影被 q4 修剪
    assert by["q3_pre"]["end"] <= 10.0
    assert by["q3"]["end"] == 13.0
    # 3. 真正手动调过的 q6.end=32.06 原样保留；但 ass.place 识别出 60ms (>20ms) 字幕重叠，自动 2D 避让（横移或错层）绝不字压字
    assert by["q6"]["end"] == 32.06
    px, py, used, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, list(ocr_rects.values()))
    p_by = {p["item"]["cue"]: p for p in placed}

    def box2d(p):
        rows = p["rows"]
        w = max((r["width"] for r in rows), default=0)
        h = sum(r["height"] for r in rows)
        an = p.get("an") or 2
        if p.get("x") is not None and p.get("y") is not None:
            x, y = p["x"], p["y"]
            x0 = x if an % 3 == 1 else (x - w / 2 if an % 3 == 2 else x - w)
            y0 = y - h if an <= 3 else (y - h / 2 if an <= 6 else y)
        else:
            mv = p.get("margin_v") or 46
            x0, y0 = px / 2 - w / 2, py - mv - h
        return x0, y0, x0 + w, y0 + h

    r6, r7 = box2d(p_by["q6"]), box2d(p_by["q7"])
    assert r6[2] <= r7[0] or r7[2] <= r6[0] or r6[3] <= r7[1] or r7[3] <= r6[1]


def test_avoid_zone_shifts_bottom_subtitle_and_keeps_inner_info_label():
    """手动避让区（如右下角地图图例）：底部旁白自动向左微挪让开地图（不顶飞到画面上方），
    地图内部自带的说明标签（八甲田山）仍留在原字旁不被外层避让区踢走。"""
    cfg = config.Config()
    cfg.render.styles["sub"].size = 55.0  # 与实际双语字幕一致，跨平台字体度量下均明确侵入右下角地图
    prof = cfg.render.profiles[0]
    cues = [
        {"id": "q47", "start": 252.0, "end": 266.7, "type": "info", "onscreen": True, "sources": ["o37"],
         "rect": [0.8102, 0.8444, 0.8695, 0.8847],
         "orig": {"lang": "ja", "text": "八甲田山"}, "tr": {"zh-Hans": {"text": "八甲田山"}}},
        {"id": "q49", "start": 260.55, "end": 265.75, "type": "narration", "onscreen": False, "sources": ["c34"],
         "orig": {"lang": "ja", "text": "春から夏は 太平洋から\n冷たい やませが流れ込み"},
         "tr": {"zh-Hans": {"text": "春夏之际 来自太平洋的\n寒冷山背风（偏东寒风）涌入"}}},
    ]
    hardsub = [
        {"id": "o37", "start": 252.0, "end": 266.7, "rect": [0.8102, 0.8444, 0.8695, 0.8847], "vertical": False},
        {"id": "z1", "start": 252.0, "end": 266.7, "rect": [0.684, 0.560, 0.975, 0.975], "vertical": False, "zone": True},
    ]
    items = layout.build(cues, prof, cfg, "ja")
    px, py, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, hardsub)
    p_by = {p["item"]["cue"]: p for p in placed}
    # 1. q49 向左横向微挪让开地图左边沿（0.684 * 1920 ≈ 1313），且仍贴近底边（没有飞到画面上方）
    p49 = p_by["q49"]
    assert p49.get("x") is not None and p49["x"] < px / 2
    w49 = max(r["width"] for r in p49["rows"]) + 12
    assert p49["x"] + w49 / 2 <= 0.684 * px + 2
    assert p49["margin_v"] <= 80
    # 2. 地图内部的 q47（八甲田山）仍留在地图右下区域附近，未被避让区踢到画面顶部正中
    p47 = p_by["q47"]
    assert p47["x"] > px * 0.65 and p47["y"] > py * 0.55


def test_vertical_dialogue_single_column_and_max_rows():
    """竖排画面台词（如 #16 雪中行軍）：默认按接近原框高度取整成单列，且支持 style_override.max_rows。"""
    cfg = config.Config()
    cfg.render.styles["main"].size = 60
    prof = cfg.render.profiles[0]
    ocr_rects = {
        "o16": {"id": "o16", "start": 78.25, "end": 80.71, "rect": [0.9023, 0.3875, 0.9375, 0.6097], "vertical": True},
    }
    cues = [
        {"id": "q16", "start": 78.25, "end": 80.71, "type": "dialogue", "onscreen": True, "sources": ["o16"],
         "orig": {"lang": "ja", "text": "雪中行軍"}, "tr": {"zh-Hans": {"text": "雪中行军"}}},
    ]
    items = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    _, _, _, placed = ass.place(items, prof, cfg.render.styles, 16 / 9, list(ocr_rects.values()))
    assert len(placed) == 1 and placed[0].get("vchars")
    # 4 字默认单列（不再因 3.70 向下取整为 3 而拆成 2×2）
    assert len({x for x, _, _ in placed[0]["vchars"]}) == 1
    # 手动设置 max_rows=2 时台词同样生效拆成 2 列
    cues[0]["style_override"] = {"max_rows": 2}
    items2 = layout.build(cues, prof, cfg, "ja", ocr_rects=ocr_rects)
    _, _, _, placed2 = ass.place(items2, prof, cfg.render.styles, 16 / 9, list(ocr_rects.values()))
    assert len({x for x, _, _ in placed2[0]["vchars"]}) == 2
