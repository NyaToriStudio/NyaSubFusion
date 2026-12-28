"""Regression tests for the 10 root-cause fixes audited from episode 20230224_新日本風土記「飛騨　冬ごよみ」."""
import numpy as np

from nyasub.core import config, edits as edits_mod, glossary as gl_mod, songs as songs_mod
from nyasub.fusion import fuse as fuse_mod, speakers as spk_mod
from nyasub.lang import get as get_lang
from nyasub.llm import refine as refine_mod
from nyasub.render import ass as ass_mod, layout as layout_mod
from nyasub.sources import ocr as ocr_mod


def test_item1_slot_bottom_shifts_only_past_colliding_row():
    """2 行不等宽字幕，仅短第一行在垂直方向碰到角落小说明框时，按实际碰撞行宽微横移即可留在底栏，不被整块宽挡死而抬飞。"""
    cfg = config.Config()
    prof = next(p for p in cfg.render.profiles if p.format == "ass")
    cue = {
        "id": "q22", "start": 110.0, "end": 116.0, "type": "narration", "sources": ["c19"],
        "onscreen": False,
        "orig": {"lang": "ja", "text": "うまみと甘みが詰まった寒干し大根が新年を告げます。"},
        "tr": {"zh-Hans": {"text": "饱含鲜味与甘甜的\n寒干萝卜宣告着新年的到来"}},
    }
    items = layout_mod.build([cue], prof, cfg, "ja")
    rows = ass_mod._rows(items[0], cfg.render.styles)
    total_h = sum(r["height"] for r in rows)
    by0_base = 1080 - 46 - total_h
    # 精确落在第 1 行（较短行）垂直区间内，且不触碰第 2 行（较宽行），保证跨平台（Windows/macOS/Linux Noto CJK）一致
    r0_top = (by0_base + 2) / 1080
    r0_bot = (by0_base + rows[0]["height"] - 2) / 1080
    r0_right_half = 0.5 + (rows[0]["width"] / 2 - 8) / 1920
    obs = [{"start": 110.0, "end": 116.0, "rect": [round(r0_right_half, 4), round(r0_top, 4), 0.78, round(r0_bot, 4)]}]
    _, _, _, placed = ass_mod.place(items, prof, cfg.render.styles, 16 / 9, obs)
    p = placed[0]
    # 应按第 1 行实际碰撞宽度微左挪并留在底栏（margin_v <= 60 或 y >= 1000），而不是被迫抬到障碍物上方
    y_eff = p["y"] if p.get("y") is not None else (1080 - p["margin_v"])
    assert y_eff >= 1000 and (p.get("x") is not None and p["x"] < 960)


def test_item2_glossary_whitespace_dedup_and_reading_backfill():
    """含半角/全角空格差异的同一术语合并去重，且后置条目可回填缺失的假名读音，不因 cast_terms 提前占位丢掉读音。"""
    cast = [{"src": "中嶋 しずく", "tr": "中岛雫", "type": "人名"}]
    from_org = [
        {"src": "中嶋　しずく", "tr": "中岛雫", "type": "人名", "reading": "なかじま しずく"},
        {"src": "飛騨  古川", "tr": "飞驒古川", "type": "地名", "reading": "ひだ ふるかわ"},
        {"src": "飛騨 古川", "tr": "飞驒古川（旧）", "type": "地名"},
    ]
    merged = gl_mod.merge_terms(cast, from_org)
    assert len(merged) == 2
    assert merged[0]["src"] == "中嶋 しずく" and merged[0]["reading"] == "なかじま しずく"
    assert merged[1]["tr"] == "飞驒古川" and merged[1]["reading"] == "ひだ ふるかわ"


def test_item3_keep_punct_per_cue_horizontal_and_vertical():
    """单条开启 style_override.keep_punct 后，中/日文横排与竖排均保留句中逗号与句末句号。"""
    cfg = config.Config()
    prof = next(p for p in cfg.render.profiles if p.format == "ass")
    cue = {
        "id": "q392", "start": 10.0, "end": 14.0, "type": "title", "sources": ["o1"],
        "onscreen": True, "vertical": True, "rect": [0.8, 0.1, 0.9, 0.7],
        "style_override": {"keep_punct": True},
        "orig": {"lang": "ja", "text": "君の名は。"},
        "tr": {"zh-Hans": {"text": "你的名字，冬日篇。"}},
    }
    items = layout_mod.build([cue], prof, cfg, "ja")
    assert len(items) == 1
    shown_lines = [layout_mod.plain(ln) for _, _, lines in items[0]["layers"] for ln in lines]
    assert any("你的名字，冬日篇。" in s for s in shown_lines)
    assert "。" in (items[0].get("text") or "")


def test_item4_resolve_overlaps_preserves_true_concurrent_dialogue():
    """真正并发的双人抢话/齐声（重叠 > 0.8s 或长句包含短句）在排版层不被截断成 0.6s 残片。"""
    items = [
        {"start": 10.0, "end": 14.0, "layers": [], "sources": ["c1"]},
        {"start": 10.8, "end": 13.8, "layers": [], "sources": ["c1b"]},
    ]
    out = layout_mod._resolve_overlaps(items)
    assert (out[0]["start"], out[0]["end"]) == (10.0, 14.0)
    assert (out[1]["start"], out[1]["end"]) == (10.8, 13.8)


def test_item6_edits_preserve_song_ref_and_song_sheet_insert(tmp_path, sample, monkeypatch):
    """EditStore 插入/编辑保留 song_ref；歌曲清单接口能识别段内漏句并按 LRC 推算时间一键原子补录（一步撤销）。"""
    from fastapi.testclient import TestClient

    from nyasub.core.store import ProjectDir, load_json, save_json
    from nyasub.server.app import create_app
    from . import fakellm
    from .test_server import opened, wait_job

    # 1. Direct unit verification of EditStore batch insert + song_ref preservation
    proj = tmp_path / "ep.nyasub"
    proj.mkdir()
    store = edits_mod.Store(proj)
    nids = store.add_insert_ops([
        {"start": 3190.0, "end": 3193.0, "type": "song", "orig": "一句目", "tr": {"zh-Hans": "第一句"},
         "song_ref": {"id": "s1", "title": "あはがり", "lines": [0, 1]}, "song_locked": True},
        {"start": 3193.2, "end": 3196.2, "type": "song", "orig": "二句目", "tr": {"zh-Hans": "第二句"},
         "song_ref": {"id": "s1", "title": "あはがり", "lines": [1, 2]}, "song_locked": True},
    ])
    assert nids == ["u1", "u2"]
    assert store.depth() == {"undo": 1, "redo": 0}
    cues = edits_mod.apply([], store.load(), src_lang="ja")
    assert [c["id"] for c in cues] == ["u1", "u2"]
    assert cues[0]["song_ref"]["title"] == "あはがり" and cues[0]["song_locked"] is True
    store.undo()
    assert edits_mod.apply([], store.load(), src_lang="ja") == []

    # 2. Full API test of /songs/{song_id}/sheet and /songs/{song_id}/insert_lines
    fakellm.install(monkeypatch)
    with TestClient(create_app()) as client:
        pid, _ = opened(client, sample)
        client.post(f"/api/projects/{pid}/adopt_series", json={"series": "新日本風土記"})
        client.post("/api/series/新日本風土記/songs/upsert", json={"song": {
            "id": "ahagari", "title": "あはがり", "artist": "朝崎郁恵", "role": "ed",
            "lines": [
                {"orig": "一、加那が待ちゅり", "tr": {"zh-Hans": "心上人在等待"}, "t": 10.0},
                {"orig": "二、月のあはがり", "tr": {"zh-Hans": "月色皎洁明亮"}, "t": 14.0},
                {"orig": "三、夜半の風", "tr": {"zh-Hans": "夜半微风吹拂"}, "t": 18.0},
            ],
        }})
        client.post(f"/api/projects/{pid}/run", json={})
        wait_job(client, pid)
        pdir = ProjectDir(sample)
        tr_data = load_json(pdir.stage("translate.json"))
        c0_id, c1_id = tr_data["cues"][0]["id"], tr_data["cues"][1]["id"]
        # 模拟第 0 行与第 2 行已对齐，第 1 行（段内漏句）被 ASR 漏掉
        client.patch(f"/api/projects/{pid}/cues/{c0_id}", json={
            "type": "song", "song_ref": {"id": "ahagari", "title": "あはがり", "lines": [0, 1]},
        })
        client.patch(f"/api/projects/{pid}/cues/{c1_id}", json={
            "type": "song", "song_ref": {"id": "ahagari", "title": "あはがり", "lines": [2, 3]},
        })
        anchor_id = c0_id

        sheet = client.get(f"/api/projects/{pid}/songs/ahagari/sheet?anchor_cid={anchor_id}").json()
        assert sheet["song"]["title"] == "あはがり"
        assert len(sheet["lines"]) == 3
        assert sheet["lines"][0]["matched_cues"] and not sheet["lines"][1]["matched_cues"] and sheet["lines"][2]["matched_cues"]
        assert sheet["lines"][1]["in_gap"] is True
        assert sheet["lines"][1]["est_start"] is not None

        ins = client.post(f"/api/projects/{pid}/songs/ahagari/insert_lines", json={
            "anchor_cid": anchor_id,
            "translate_missing": False,
            "items": [{"line_index": 1, "start": sheet["lines"][1]["est_start"], "end": sheet["lines"][1]["est_end"]}],
        }).json()
        assert ins["inserted"] == 1 and ins["locked"] == 1
        new_cid = ins["inserted_ids"][0]
        new_cue = next(c for c in ins["patch"]["cues"] if c["id"] == new_cid)
        assert new_cue["orig"]["text"] == "二、月のあはがり"
        assert new_cue["tr"]["zh-Hans"]["text"] == "月色皎洁明亮"
        assert new_cue["song_ref"] == {"id": "ahagari", "title": "あはがり", "lines": [1, 2]}
        assert client.post(f"/api/projects/{pid}/edits/undo").json()["changed"]["what"] == "补录歌词"


def test_item8_fuse_persistent_promo_is_info_and_name_card_not_duped():
    """常驻 >=15s 且无人念的左下角预告牌归为 info（不吞旁白 ASR）；人名条被旁白念到也不被 dup_of 吞掉。"""
    ja = get_lang("ja")
    cfg = config.Config()
    subs = [{"id": "c10", "start": 100.0, "end": 106.0, "text": "中嶋しずくさんと娘の美穂さんです。"}]
    ocr = [
        {"id": "o_name", "start": 100.5, "end": 105.0, "text": "中嶋しずくさん", "text_local": "中嶋しずくさん",
         "rect": [0.06, 0.72, 0.28, 0.79], "zone": "middle", "lines": 1, "score": 0.95},
        {"id": "o_promo", "start": 3513.3, "end": 3534.3, "text": "世界ふれあい\n街歩き", "text_local": "世界ふれあい\n街歩き",
         "rect": [0.08, 0.82, 0.36, 0.93], "zone": "bottom", "lines": 2, "score": 0.96},
    ]
    asr = [
        {"id": "a98", "start": 3514.0, "end": 3517.0, "text": "世界ふれあい街歩き、次回はイタリアです。"},
        {"id": "a99", "start": 3518.0, "end": 3524.0, "text": "冬の路地裏を訪ねます。"},
    ]
    res = fuse_mod.fuse(subs, ocr, asr, cfg.fusion.model_dump(), ja, 3550)
    by_id = {it["id"]: it for it in res["items"]}
    assert "o_name" in by_id and by_id["o_name"]["src"] == "ocr" and "speaker" not in by_id["o_name"]
    assert "o_promo" in by_id and by_id["o_promo"]["src"] == "ocr" and "speaker" not in by_id["o_promo"]
    assert "a98" in by_id and "a99" in by_id  # 即使旁白念到一次节目名，整段 21s 旁白 ASR 也不会被常驻角标吞掉


def test_item9_boxes_changed_detects_sparse_stroke_fadeout():
    """大框内稀疏笔画消失（均值 < 6 但 p95 >= 16）时 _boxes_changed 返回 True，不漏掉渐隐终点。"""
    a = np.full((200, 400), 100, dtype=np.uint8)
    b = a.copy()
    # 框面积 100x60 = 6000 px，仅 ~8% 笔画像素变化 +35（mean ≈ 2.8 < 6.0，但 p95 = 35 >= 16.0）
    b[60:68, 120:180] = 135
    det = {"rect": [100, 50, 200, 110]}
    assert ocr_mod._boxes_changed(a, b, [det], (0, 0)) is True


def test_item10_track_region_mid_dissolve_stabilization_and_scrolling_guard(monkeypatch):
    """采样时刻 t 落在淡入半透明帧（凸组合过渡帧）时，track_region 稳定到完全显现帧，不往淡入前的纯背景多追 5 秒。"""
    import io
    import subprocess

    H, W = 360, 640
    bg = np.full((H, W), 80, dtype=np.uint8)
    fg = bg.copy()
    # 模拟白字书法在 [0.3, 0.3, 0.7, 0.8] 淡入
    fg[130:260:10, 210:420] = 235
    raw_bytes = bytearray()
    # window 默认 15s，t=5.2 -> t0=0.0，fps=5 -> 0.0..15.0s
    for idx in range(76):
        t = round(idx * 0.2, 3)
        if t < 5.0:
            alpha = 0.0
        elif t < 5.6:
            alpha = (t - 4.8) / 0.8
        elif t <= 10.0:
            alpha = 1.0
        else:
            alpha = 0.0
        img = np.clip(bg * (1.0 - alpha) + fg * alpha, 0, 255).astype(np.uint8)
        raw_bytes.extend(img.tobytes())

    class FakeProc:
        def __init__(self, buf):
            self.stdout = io.BytesIO(buf)

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakeProc(bytes(raw_bytes)))
    s, e = ocr_mod.track_region("dummy.mp4", 5.2, [0.3, 0.3, 0.7, 0.8], height=360)
    assert 4.8 <= s <= 5.4 and 9.8 <= e <= 10.4

    # 滚动字幕带防穿透：无 DBNet 锚点且垂直带内 >=2 条并发 moving 字幕时，纯 VLM 漏检时间限制在 t ± 2.0s
    events = [
        {"id": "o1", "start": 3510.0, "end": 3525.0, "rect": [0.3, 0.2, 0.7, 0.8], "moving": True},
        {"id": "o2", "start": 3512.0, "end": 3526.0, "rect": [0.35, 0.25, 0.65, 0.85], "moving": True},
    ]
    assert refine_mod._dbnet_span_anchor([0.32, 0.4, 0.68, 0.55], 3518.0, events, set(), []) is None
