"""回归测试：
1. 跨对话打断的同曲前向续接对齐 + 剪辑感知 LRC 漏句时间推算；
2. 已使用歌词行允许再次补录（应对节目剪辑重复循环）并自动继承段落 ♪ 前缀风格；
3. 歌曲入库即整首统一翻译、保留锁定行、重复副歌强制同译、2对1 半句附带整句标准译文约束；
4. 慢歌拖长音碎词 K对1 吸收合并（严防误吞伴唱回声、即兴拟声或跨台词误并）。
"""
import pytest

from nyasub.core import config as config_mod, songs as songs_mod
from nyasub.llm import prompts

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from nyasub.server.app import create_app  # noqa: E402

from . import fakellm  # noqa: E402


def _sinatra_song(with_partial_tr: bool = True) -> dict:
    tr = (lambda s: {"zh-Hans": s}) if with_partial_tr else (lambda _: {})
    return {
        "id": "in-the-wee-small-hours",
        "title": "In the Wee Small Hours of the Morning",
        "artist": "Frank Sinatra",
        "role": "insert",
        "source": "lrclib",
        "lines": [
            {"orig": "In the wee small hours of the morning", "tr": tr("在夜深人静的凌晨时分"), "t": 14.46},
            {"orig": "While the whole wide world is fast asleep", "tr": tr("当整个广阔的世界都已沉睡"), "t": 23.52},
            {"orig": "You lie awake and you think about the girl", "tr": tr("你醒着躺着 思念着那个女孩"), "t": 30.77},
            {"orig": "And never ever think of counting sheep", "tr": tr("也从未想过去数绵羊"), "t": 39.72},
            {"orig": "When your lonely heart has learned its lesson", "tr": tr("当你孤独的心已记取教训"), "t": 48.86},
            {"orig": "You'd be hers if only she would call", "tr": tr("只要她肯来电 你愿属于她"), "t": 56.90},
            {"orig": "In the wee small hours of the morning", "tr": tr("在夜深人静的凌晨时分"), "t": 65.08},
            {"orig": "That's the time you miss her most of all", "tr": tr("那正是你最思念她的时候"), "t": 73.24},
            # 42s 器乐间奏后重唱（初始未译）
            {"orig": "When your lonely heart has learned its lesson", "tr": {}, "t": 115.26},
            {"orig": "You would be hers if only she would call", "tr": {}, "t": 125.26},
            {"orig": "In the wee small hours of the morning", "tr": {}, "t": 134.21},
            {"orig": "That's the time you miss her most of all", "tr": {}, "t": 143.39},
        ],
    }


def test_kto1_absorbs_dragged_tail_words_without_false_merges(tmp_path):
    """慢歌拖音拆成 4~5 段（That's the time / you miss her most / of / all.）时精确吸收尾音孤词；
    绝不误吞伴唱回声（已唱完 of all 后又多出一句 all）、即兴哼唱（yeah）或中间夹着的台词。"""
    sdir = tmp_path / "series_s"
    songs_mod.save_songs(sdir, [_sinatra_song(with_partial_tr=True)])
    cfg = config_mod.Config()

    cues = [
        # 第一段末尾（4 段碎词合对第 8 行）
        {"id": "q1", "start": 3157.02, "end": 3158.62, "type": "song", "sources": ["a1"],
         "orig": {"lang": "ja", "text": "in the wee"}, "tr": {}},
        {"id": "q2", "start": 3159.40, "end": 3163.42, "type": "song", "sources": ["a2"],
         "orig": {"lang": "ja", "text": "small hours of the morning."}, "tr": {}},
        {"id": "q3", "start": 3165.35, "end": 3166.63, "type": "song", "sources": ["a3"],
         "orig": {"lang": "ja", "text": "That's the time"}, "tr": {}},
        {"id": "q4", "start": 3168.21, "end": 3170.89, "type": "song", "sources": ["a4"],
         "orig": {"lang": "ja", "text": "you miss her most"}, "tr": {}},
        {"id": "q5", "start": 3173.03, "end": 3173.31, "type": "song", "sources": ["a5"],
         "orig": {"lang": "ja", "text": "of"}, "tr": {}},
        {"id": "q6", "start": 3176.07, "end": 3176.37, "type": "song", "sources": ["a6"],
         "orig": {"lang": "ja", "text": "all."}, "tr": {}},
        # 中间 40 秒日语采访对话（间奏被节目剪掉约 9.5 秒，且盖住了第 9、10 行）
        {"id": "q7", "start": 3189.17, "end": 3213.80, "type": "dialogue", "sources": ["c1"],
         "orig": {"lang": "ja", "text": "今年はまず健康第一で過ごしたいです。"}, "tr": {}},
        # 第二段重唱末尾（5 段碎词合对第 12 行，且应前向续接到 lines 10..12 而非错归到 6..8）
        {"id": "q8", "start": 3216.52, "end": 3220.16, "type": "song", "sources": ["a7"],
         "orig": {"lang": "ja", "text": "in the wee small hours"}, "tr": {}},
        {"id": "q9", "start": 3221.02, "end": 3222.72, "type": "song", "sources": ["a8"],
         "orig": {"lang": "ja", "text": "of the morning."}, "tr": {}},
        {"id": "q10", "start": 3225.88, "end": 3227.70, "type": "song", "sources": ["a9"],
         "orig": {"lang": "ja", "text": "That's the time"}, "tr": {}},
        {"id": "q11", "start": 3229.00, "end": 3230.46, "type": "song", "sources": ["a10"],
         "orig": {"lang": "ja", "text": "you miss her"}, "tr": {}},
        {"id": "q12", "start": 3231.88, "end": 3232.60, "type": "song", "sources": ["a11"],
         "orig": {"lang": "ja", "text": "most"}, "tr": {}},
        {"id": "q13", "start": 3234.92, "end": 3235.56, "type": "song", "sources": ["a12"],
         "orig": {"lang": "ja", "text": "of"}, "tr": {}},
        {"id": "q14", "start": 3238.32, "end": 3238.84, "type": "song", "sources": ["a13"],
         "orig": {"lang": "ja", "text": "all."}, "tr": {}},
    ]

    aligned = songs_mod.align_and_fill_songs(cues, sdir, cfg, tgt_code="zh-Hans")
    assert aligned == 8
    by_id = {c["id"]: c for c in cues}
    # 孤词 q5/q6 与 q12/q13/q14 已被吸收并移除，采访台词 q7 完好无损
    assert set(by_id) == {"q1", "q2", "q3", "q4", "q7", "q8", "q9", "q10", "q11"}
    assert by_id["q4"]["orig"]["text"] == "♪ you miss her most of all"
    assert by_id["q4"]["sources"] == ["a4", "a5", "a6"]
    assert by_id["q4"]["end"] >= 3176.36
    # 第二段准确续接到第 11、12 行（下标 [10, 11] 和 [11, 12]），不再错归到 [6, 7] / [7, 8]
    assert by_id["q8"]["song_ref"]["lines"] == [10, 11]
    assert by_id["q10"]["song_ref"]["lines"] == [11, 12]
    assert by_id["q11"]["orig"]["text"] == "♪ you miss her most of all"
    assert by_id["q11"]["sources"] == ["a10", "a11", "a12", "a13"]
    assert by_id["q11"]["end"] >= 3238.83
    # 2对1 半句携带整句标准译文提示，保证翻译阶段用词与词库整句一致
    note = prompts.song_split_note(by_id["q4"], "zh-Hans")
    assert "那正是你最思念她的时候" in note and "后半句" in note

    # 反向安全测试 1：已唱出完整 of all 后紧跟伴唱回声 "all" 或即兴 "yeah"，绝不能误吸进前句
    assert songs_mod._partition_line_for_cues(
        "That's the time you miss her most of all",
        ["That's the time", "you miss her most of all", "all"],
    ) is None
    assert songs_mod._partition_line_for_cues(
        "That's the time you miss her most of all",
        ["That's the time", "you miss her most of all", "yeah"],
    ) is None

    # 反向安全测试 2：两条 song 碎词中间隔着一条台词（block_idxs 不相邻）时，严禁跨台词 K对1/2对1 合并
    mixed = [
        {"id": "s1", "start": 10.0, "end": 11.5, "type": "song", "orig": {"lang": "en", "text": "That's the time"}},
        {"id": "d1", "start": 11.6, "end": 12.2, "type": "dialogue", "orig": {"lang": "ja", "text": "すごい"}},
        {"id": "s2", "start": 12.3, "end": 14.0, "type": "song", "orig": {"lang": "en", "text": "you miss her most"}},
        {"id": "s3", "start": 14.5, "end": 15.0, "type": "song", "orig": {"lang": "en", "text": "of"}},
        {"id": "s4", "start": 15.5, "end": 16.0, "type": "song", "orig": {"lang": "en", "text": "all"}},
    ]
    song_blk = [mixed[0], mixed[2], mixed[3], mixed[4]]
    m_non_adj, _ = songs_mod.align_block_to_lines(
        song_blk, [{"orig": "That's the time you miss her most of all"}], block_idxs=[0, 2, 3, 4],
    )
    assert 0 not in m_non_adj  # s1 绝不能跨过 d1 与后面的 s2..s4 合对同一行
    m_two_across_dlg, _ = songs_mod.align_block_to_lines(
        [mixed[0], mixed[2]], [{"orig": "That's the time you miss her most of all"}], block_idxs=[0, 2],
    )
    assert len(m_two_across_dlg) < 2  # 2对1 同样禁止跨台词合并


def test_whole_song_translation_cut_aware_sheet_and_repeat_insert(monkeypatch, sample):
    """验证：
    1. 入库/一键补译一次性整首翻完，保留已锁译行，且重复副歌行（第 5 行 == 第 9 行）译文 100% 一致；
    2. 节目剪掉 9.5 秒间奏时，段内漏句（第 9、10 行）按同一剪辑段 LRC 时间戳推算准确时间；
    3. 已匹配使用的歌词行同样允许再次勾选补录，且自动沿用本段 ♪ 前缀。
    """
    fakellm.install(monkeypatch)
    with TestClient(create_app()) as client:
        opened = client.post("/api/projects", json={"path": str(sample)}).json()
        pid = opened["id"]
        client.post(f"/api/projects/{pid}/setup", json={
            "preset": "documentary", "source": "ja", "targets": ["zh-Hans"], "series": "新日本風土記",
        })
        # 在作品默认设置与单集配置中开启测试 API 模型（关闭 ASR/OCR 快速生成基础字幕供审校补录测试）
        client.put("/api/series/新日本風土記", json={"raw": {
            "llm": {"mode": "api", "model": "fake", "api_key_env": "NYASUB_TEST_KEY"},
        }})
        proj_cfg = client.get(f"/api/projects/{pid}/config").json()["project"]
        proj_cfg["llm"] = {"mode": "api", "model": "fake", "api_key_env": "NYASUB_TEST_KEY"}
        proj_cfg["asr"] = {"enabled": False}
        proj_cfg["ocr"] = {"enabled": False}
        client.put(f"/api/projects/{pid}/config", json={"project": proj_cfg})
        with client.websocket_connect(f"/ws/projects/{pid}") as ws:
            ws.receive_json()
            client.post(f"/api/projects/{pid}/run", json={})
            while True:
                ev = ws.receive_json()
                if ev["type"] == "job":
                    assert ev["status"] == "done", ev
                    break

        # 入库时第 5 行已有人工锁定译文，第 9 行（同文重复副歌）与第 10 行空白 -> 入库即自动整首补齐且第 9 行复用第 5 行译文
        up = client.post("/api/series/新日本風土記/songs/upsert", json={"song": _sinatra_song(with_partial_tr=True)}).json()
        saved_lines = up["song"]["lines"]
        assert saved_lines[4]["tr"]["zh-Hans"] == "当你孤独的心已记取教训"
        assert saved_lines[8]["tr"]["zh-Hans"] == "当你孤独的心已记取教训"  # 重复副歌 100% 一致
        assert saved_lines[9]["tr"]["zh-Hans"].startswith("词译:You would be hers")  # 未译行已一次性补齐
        assert all(ln["tr"].get("zh-Hans") for ln in saved_lines)

        # 测试旧半截歌曲的一键「补齐整首译文」接口（PUT 写入未译版本 -> POST /translate 补齐）
        partial = _sinatra_song(with_partial_tr=True)
        client.put("/api/series/新日本風土記/songs", json={"songs": [partial]})
        tr_res = client.post("/api/series/新日本風土記/songs/in-the-wee-small-hours/translate", json={}).json()
        assert tr_res["translated"] >= 4
        assert tr_res["song"]["lines"][8]["tr"]["zh-Hans"] == "当你孤独的心已记取教训"
        assert all(ln["tr"].get("zh-Hans") for ln in tr_res["song"]["lines"])

        # 插入两条模拟已对齐锚点：第 8 行（剪辑前 offset=+3092s）与第 11 行（剪掉 9.5s 间奏后 offset=+3082.4s）
        r_a = client.post(f"/api/projects/{pid}/songs/in-the-wee-small-hours/insert_lines", json={
            "translate_missing": False,
            "items": [
                {"line_index": 7, "start": 3165.24, "end": 3176.36},
                {"line_index": 10, "start": 3216.61, "end": 3224.20},
            ],
        }).json()
        c8_id, c11_id = r_a["inserted_ids"]
        # 给锚点加上 ♪ 前缀，验证后续补录自动继承 ♪ 风格
        client.patch(f"/api/projects/{pid}/cues/{c8_id}", json={"orig": "♪ That's the time you miss her most of all"})

        sheet = client.get(f"/api/projects/{pid}/songs/in-the-wee-small-hours/sheet?anchor_cid={c8_id}").json()
        ln9, ln10 = sheet["lines"][8], sheet["lines"][9]
        assert ln9["in_gap"] is True and ln10["in_gap"] is True
        # 剪辑感知：第 9 行（t=115.26）距离第 11 行（t=134.21，差 18.95s）远近于第 8 行（t=73.24，差 42.02s），
        # 推算起点应为 3216.61 - 18.95 ≈ 3197.66s（53:17.7），而非旧版跨间奏算出的 3207.3s
        assert abs(ln9["est_start"] - 3197.66) < 0.5
        assert abs(ln10["est_start"] - 3207.66) < 0.5

        # 再次补录【已使用】的第 8 行（模拟节目剪辑重复循环唱了一遍），也完全放行并继承 ♪ 前缀与锁定译文
        ins_dup = client.post(f"/api/projects/{pid}/songs/in-the-wee-small-hours/insert_lines", json={
            "anchor_cid": c8_id,
            "translate_missing": False,
            "items": [{"line_index": 7, "start": 3240.0, "end": 3244.0}],
        }).json()
        assert ins_dup["inserted"] == 1 and ins_dup["locked"] == 1
        dup_cid = ins_dup["inserted_ids"][0]
        dup_cue = next(c for c in ins_dup["patch"]["cues"] if c["id"] == dup_cid)
        assert dup_cue["orig"]["text"] == "♪ That's the time you miss her most of all"
        assert dup_cue["tr"]["zh-Hans"]["text"] == "♪ 那正是你最思念她的时候"
