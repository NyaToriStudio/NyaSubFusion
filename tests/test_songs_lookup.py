"""统一歌曲四阶段查词、结构化、审校对齐闭环与强制作品归属/迁移测试。"""
import pytest

from nyasub.core import config as config_mod
from nyasub.core import songs as songs_mod
from nyasub.llm import research

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from nyasub.server.app import create_app  # noqa: E402

from . import fakellm  # noqa: E402


def _fake_cand(title: str, artist: str, lines: list[str], timed: list[dict] | None = None):
    return {
        "title": title,
        "artist": artist,
        "album": "OST",
        "duration": 240.0,
        "lines": lines,
        "timed_lines": timed or [],
        "source": "lrclib",
    }


def test_stage1_clean_and_exact_lookup(monkeypatch):
    calls = []

    def fake_lrclib(title="", artist="", query=""):
        calls.append((title, artist, query))
        if title == "God FATE" and artist == "飛蘭":
            return [_fake_cand("God FATE", "飛蘭", ["紅の空に", "誓った未来"],
                               [{"orig": "紅の空に", "t": 10.0}, {"orig": "誓った未来", "t": 14.0}])]
        return []

    monkeypatch.setattr(research, "fetch_lrclib", fake_lrclib)
    res = research.lookup_song_candidates("God FATE (TV Size)", "飛蘭 feat. Choir")
    assert res["stage"] == "lrclib_exact"
    assert len(res["candidates"]) == 1
    assert res["candidates"][0]["has_lrc"] is True
    assert res["candidates"][0]["lines"][0]["t"] == 10.0
    assert calls[0] == ("God FATE", "飛蘭", "")


def test_stage2_canonicalize_and_requery_lrclib(monkeypatch):
    calls = []

    def fake_lrclib(title="", artist="", query=""):
        calls.append((title, artist, query))
        if title == "ブルーバード" and artist == "いきものがかり":
            return [_fake_cand("ブルーバード", "いきものがかり", ["飛翔いたら 戻らないと言って"])]
        return []

    monkeypatch.setattr(research, "fetch_lrclib", fake_lrclib)
    monkeypatch.setattr(
        research, "canonicalize_song_name",
        lambda title, artist="", series="", **kw: {"title": "ブルーバード", "artist": "いきものがかり", "source": "llm:offline"},
    )
    res = research.lookup_song_candidates("青鸟", "生物股长", series="火影忍者")
    assert res["stage"] == "lrclib_canonical"
    assert res["canonical"]["title"] == "ブルーバード"
    assert res["candidates"][0]["title"] == "ブルーバード"
    assert ("ブルーバード", "いきものがかり", "") in calls


def test_stage3_fulltext_canonical_then_user_input_and_custom_query(monkeypatch):
    queries = []

    def fake_lrclib(title="", artist="", query=""):
        if query:
            queries.append(query)
            if query == "青鸟":
                return [_fake_cand("Blue Bird", "Ikimonogakari", ["Habataitara"])]
            if query == "custom keyword":
                return [_fake_cand("Custom Song", "Singer", ["Line 1", "Line 2"])]
        return []

    monkeypatch.setattr(research, "fetch_lrclib", fake_lrclib)
    monkeypatch.setattr(
        research, "canonicalize_song_name",
        lambda title, artist="", series="", **kw: {"title": "WrongGuess", "artist": "Nobody", "source": "llm:offline"},
    )
    res = research.lookup_song_candidates("青鸟", "")
    assert res["stage"] == "lrclib_fulltext"
    # 先用标准信息全文搜，搜不到再退回用户输入全文搜
    assert queries[0] == "WrongGuess Nobody"
    assert "WrongGuess" in queries
    assert "青鸟" in queries
    assert res["candidates"][0]["title"] == "Blue Bird"

    # 二次自定义全文搜索
    res2 = research.lookup_song_candidates(custom_query="custom keyword")
    assert res2["stage"] == "lrclib_fulltext"
    assert res2["candidates"][0]["title"] == "Custom Song"


def test_stage4_structure_local_lrc_and_bilingual():
    lrc = "[00:10.50]紅の空に || 绯红的天空\n[00:15.00]誓った未来"
    draft = research.structure_lyrics_text(lrc, title="God FATE", artist="飛蘭", use_llm=False)
    assert draft["source"] == "manual:lrc"
    assert len(draft["lines"]) == 2
    assert draft["lines"][0]["t"] == 10.5
    assert draft["lines"][0]["tr"]["zh-Hans"] == "绯红的天空"
    assert draft["lines"][1]["tr"] == {}

    plain = "行1 || 译1\n行2"
    draft2 = research.structure_lyrics_text(plain, title="T", use_llm=False)
    assert draft2["source"] == "manual"
    assert draft2["lines"][0]["orig"] == "行1"
    assert draft2["lines"][0]["tr"]["zh-Hans"] == "译1"
    assert draft2["lines"][1]["tr"] == {}


def test_upsert_song_preserves_existing_translations(tmp_path):
    sdir = tmp_path / "series_a"
    songs_mod.upsert_song(sdir, {
        "title": "TestSong",
        "artist": "Singer",
        "role": "OP",
        "lines": [
            {"orig": "花は咲く", "tr": {"zh-Hans": "花儿绽放"}},
            {"orig": "風は吹く", "tr": {}},
        ],
    })
    # 再次 upsert 同首歌（新草稿没有填译文），应自动保留相同原文行的已有译文
    saved = songs_mod.upsert_song(sdir, {
        "title": "TestSong",
        "artist": "Singer",
        "role": "OP",
        "lines": [
            {"orig": "花は咲く", "t": 12.0, "tr": {}},
            {"orig": "風は吹く", "t": 16.0, "tr": {"zh-Hans": "微风吹拂"}},
        ],
    })
    assert saved["lines"][0]["tr"]["zh-Hans"] == "花儿绽放"
    assert saved["lines"][0]["t"] == 12.0
    assert saved["lines"][1]["tr"]["zh-Hans"] == "微风吹拂"


def test_server_setup_forces_series_and_adopt_series(monkeypatch, sample):
    fakellm.install(monkeypatch)
    with TestClient(create_app()) as c:
        opened = c.post("/api/projects", json={"path": str(sample)}).json()
        pid = opened["id"]

        # 即使前端没传 series，setup 也自动兜底以视频名作为独立作品
        r = c.post(f"/api/projects/{pid}/setup", json={
            "preset": "documentary", "source": "ja", "targets": ["zh-Hans"], "series": "",
        })
        assert r.status_code == 200, r.text
        cfg = c.get(f"/api/projects/{pid}/config").json()
        assert cfg["effective"]["project"]["series"] == sample.stem

        # 模拟历史无作品项目 + 术语表 + 节目说明，然后测试 adopt_series 无损迁移
        raw = cfg["project"]
        raw.setdefault("project", {})["series"] = ""
        raw["project"]["context"] = "老项目的节目说明"
        c.put(f"/api/projects/{pid}/config", json={"project": raw})
        c.put(f"/api/projects/{pid}/glossary", json={"terms": [{"src": "山田", "tr": "山田", "type": "人名"}]})

        ad = c.post(f"/api/projects/{pid}/adopt_series", json={"series": "独立电影A"})
        assert ad.status_code == 200, ad.text
        assert ad.json()["series"] == "独立电影A"

        sdoc = c.get("/api/series/独立电影A").json()
        assert sdoc["raw"]["project"]["context"] == "老项目的节目说明"
        sgl = c.get("/api/series/独立电影A/glossary").json()
        assert any(t["src"] == "山田" for t in sgl["terms"])


def test_server_align_song_and_undo(monkeypatch, sample):
    fakellm.install(monkeypatch)
    with TestClient(create_app()) as c:
        opened = c.post("/api/projects", json={"path": str(sample)}).json()
        pid = opened["id"]
        c.post(f"/api/projects/{pid}/setup", json={
            "preset": "documentary", "source": "ja", "targets": ["zh-Hans"], "series": "测试番剧",
        })
        # 先写入可运行的精简配置（关闭 ASR/OCR，用 sample 内置字幕跑完 translate）
        proj_cfg = c.get(f"/api/projects/{pid}/config").json()["project"]
        proj_cfg["llm"] = {"mode": "api", "model": "fake", "api_key_env": "NYASUB_TEST_KEY"}
        proj_cfg["asr"] = {"enabled": False}
        proj_cfg["ocr"] = {"enabled": False}
        c.put(f"/api/projects/{pid}/config", json={"project": proj_cfg})

        with c.websocket_connect(f"/ws/projects/{pid}") as ws:
            ws.receive_json()
            c.post(f"/api/projects/{pid}/run", json={})
            while True:
                ev = ws.receive_json()
                if ev["type"] == "job":
                    assert ev["status"] == "done", ev
                    break

        data = c.get(f"/api/projects/{pid}/data").json()
        cues = data["cues"]
        assert len(cues) >= 2
        target_ids = [cues[0]["id"], cues[1]["id"]]
        orig_before = [cues[0]["orig"]["text"], cues[1]["orig"]["text"]]

        # 用与前两句高度匹配的官方歌词执行对齐歌曲（第一句已带锁译文，第二句走补译并沉淀）
        song_payload = {
            "title": "片头曲测试",
            "artist": "歌手A",
            "role": "OP",
            "lines": [
                {"orig": cues[0]["orig"]["text"], "tr": {"zh-Hans": "锁定译文一"}},
                {"orig": cues[1]["orig"]["text"], "tr": {}},
            ],
        }
        r = c.post(f"/api/projects/{pid}/cues/align_song", json={
            "ids": target_ids,
            "song": song_payload,
            "translate_missing": True,
            "save_to_library": True,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["matched"] == 2
        assert body["locked"] == 1
        assert body["translated"] == 1
        assert body["saved_to_library"] is True

        # 验证已沉淀回作品歌曲库（第二句译文也被沉淀）
        lib = c.get("/api/series/测试番剧/songs").json()["songs"]
        assert len(lib) == 1
        assert lib[0]["title"] == "片头曲测试"
        assert lib[0]["lines"][0]["tr"]["zh-Hans"] == "锁定译文一"
        assert lib[0]["lines"][1]["tr"].get("zh-Hans")

        # 验证单步撤销（Ctrl+Z）能完整还原改动
        after = c.get(f"/api/projects/{pid}/data").json()["cues"]
        assert after[0]["type"] == "song"
        assert after[0]["orig"]["text"].startswith("♪ ")

        u = c.post(f"/api/projects/{pid}/edits/undo")
        assert u.status_code == 200
        restored = c.get(f"/api/projects/{pid}/data").json()["cues"]
        assert restored[0]["orig"]["text"] == orig_before[0]
        assert restored[1]["orig"]["text"] == orig_before[1]


def test_song_sub_diff_flag_only_for_built_in_sub_changes():
    from nyasub.core import songs

    cues = [
        {"id": "q1", "start": 0.0, "end": 4.0, "type": "song", "sources": ["c1"], "orig": {"lang": "ja", "text": "♬｢うさぎ追いしかの山｣"}, "flags": []},
        {"id": "q2", "start": 4.0, "end": 8.0, "type": "song", "sources": ["c2"], "orig": {"lang": "ja", "text": "♬｢小鮒釣りしかの川｣"}, "flags": []},
        {"id": "q3", "start": 8.0, "end": 12.0, "type": "song", "sources": ["a1"], "orig": {"lang": "ja", "text": "ゆめはいまもめぐりて"}, "flags": ["asr_only"]},
    ]
    song = {
        "id": "furusato",
        "title": "故郷",
        "lines": [
            {"orig": "兎追いし かの山", "tr": {}},
            {"orig": "小鮒釣りし かの川", "tr": {}},
            {"orig": "夢は今も めぐりて", "tr": {}},
        ],
    }
    songs._apply_song_to_block(cues, [0, 1, 2], song, {0: (0, 1), 1: (1, 2), 2: (2, 3)}, cfg=None)

    assert "song_sub_diff" in cues[0]["flags"]
    assert cues[0]["song_ref"]["orig_before"] == "♬｢うさぎ追いしかの山｣"
    assert "song_sub_diff" not in cues[1]["flags"]
    assert "orig_before" not in cues[1]["song_ref"]
    assert "song_sub_diff" not in cues[2]["flags"]
    assert "orig_before" not in cues[2]["song_ref"]
