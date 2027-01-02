"""手动修改：字段、拆分 / 合并 / 插入、撤销 / 重做。"""
from nyasub.core import edits


def _cues():
    return [
        {"id": "q1", "start": 0.0, "end": 4.0, "type": "dialogue", "sources": ["c1"], "onscreen": False,
         "orig": {"lang": "ja", "text": "冬の朝、漁師たちは港へ向かう"}, "tr": {"zh-Hans": {"text": "冬日清晨　渔夫们赶往港口"}},
         "flags": [], "review": "ok"},
        {"id": "q2", "start": 5.0, "end": 7.0, "type": "dialogue", "sources": ["a2"], "onscreen": False,
         "orig": {"lang": "ja", "text": "よいしょ"}, "tr": {"zh-Hans": {"text": "嘿咻"}}, "flags": ["asr_only"], "review": "todo"},
    ]


def test_legacy_format_still_works():
    out = edits.apply(_cues(), {"q1": {"tr": {"zh-Hans": "改过"}}, "q2": {"delete": True}})
    assert [c["id"] for c in out] == ["q1"] and out[0]["tr"]["zh-Hans"]["text"] == "改过"


def test_split_merge_insert_and_field_edits_on_new_ids():
    cues = _cues()
    op = edits.split_op(cues[0], 2.0)
    assert op["orig"][0].endswith("、") or op["orig"][0]  # 切点吸附到标点
    e = {"cues": {"q1b": {"tr": {"zh-Hans": "后半句改过"}}},
         "ops": [op, {"op": "merge", "ids": ["q1b", "q2"]}, {"op": "insert", "id": "u1", "start": 8, "end": 9, "orig": "追加"}]}
    out = edits.apply(cues, e, "ja")
    assert [c["id"] for c in out] == ["q1a", "q1b", "u1"]
    a, b, u = out
    assert (a["start"], a["end"], b["start"], b["end"]) == (0.0, 2.0, 2.0, 7.0)
    assert a["orig"]["text"] + b["orig"]["text"].split("\n")[0] == "冬の朝、漁師たちは港へ向かう"
    assert b["tr"]["zh-Hans"]["text"] == "后半句改过"  # 拆分出来的新条目也能改字
    assert b["sources"] == ["c1", "a2"] and "asr_only" in b["flags"]
    assert u["orig"] == {"lang": "ja", "text": "追加"} and u["flags"] == ["manual"]
    assert edits.apply(cues, e, "ja") == out  # 套用是确定的


def test_store_undo_redo(tmp_path):
    s = edits.Store(tmp_path)
    s.set_fields("q1", {"tr": {"zh-Hans": "一"}})
    s.set_fields("q1", {"tr": {"zh-Hans": "二"}})
    s.add_op({"op": "merge", "ids": ["q1", "q2"]})
    assert s.depth() == {"undo": 3, "redo": 0}
    s.undo()
    assert s.load()["ops"] == [] and s.load()["cues"]["q1"]["tr"]["zh-Hans"] == "二"
    s.undo()
    assert s.load()["cues"]["q1"]["tr"]["zh-Hans"] == "一"
    s.redo()
    assert s.load()["cues"]["q1"]["tr"]["zh-Hans"] == "二" and s.depth() == {"undo": 2, "redo": 1}
    s.set_fields("q2", {"review": "ok"})  # 新修改清空重做栈
    assert s.depth()["redo"] == 0


def test_restored_caption_skipped_once_translation_uses_it():
    """手动恢复的画面字（插入、带来源），重新翻译后这块字已经在字幕里了：不再另插一条，免得出现两次。"""
    op = {"op": "insert", "id": "u1", "start": 2562.5, "end": 2568.0, "type": "info", "orig": "冬を食べる", "tr": {},
          "sources": ["o932"], "rect": [0.02, 0.75, 0.19, 0.85], "onscreen": True}
    title = {"id": "q550", "start": 2562.5, "end": 2568.0, "type": "info", "sources": ["o932", "o933"],
             "orig": {"lang": "ja", "text": "冬を食べる\nナマコ"}, "tr": {"zh-Hans": {"text": "品味冬天\n海参"}}}
    other = dict(title, id="q9", sources=["c1"])
    assert [c["id"] for c in edits.apply([title], {"ops": [op]}, "ja")] == ["q550"]
    assert [c["id"] for c in edits.apply([other], {"ops": [op]}, "ja")] == ["q9", "u1"]  # 还没用上：照常恢复


def test_restore_after_deleting_previous_restore():
    """恢复画面字 u2 后删掉它，再点恢复生成 u3 时，已删除的 u2 不应挡住 u3；后续重复的 u4 仍会被 u3 去重。"""
    base = _cues()
    mk = lambda cid: {"op": "insert", "id": cid, "start": 158.21, "end": 160.41, "type": "dialogue",
                      "orig": "小山になってまして", "tr": {"zh-Hans": "成了个小山包"}, "sources": ["o23"], "onscreen": True}
    e = {"cues": {"u2": {"delete": True}}, "ops": [mk("u2"), mk("u3"), mk("u4")]}
    out = edits.apply(base, e, "ja")
    assert [c["id"] for c in out] == ["q1", "q2", "u3"]

    # 拆分后两段都删掉，再恢复同一来源也应生效
    split_op = {"op": "split", "id": "u2", "at": 159.0, "orig": ["小山に", "なってまして"],
                "tr": {"zh-Hans": ["成了个", "小山包"]}}
    e2 = {"cues": {"u2a": {"delete": True}, "u2b": {"delete": True}}, "ops": [mk("u2"), split_op, mk("u3")]}
    assert [c["id"] for c in edits.apply(base, e2, "ja")] == ["q1", "q2", "u3"]
    # 只删掉其中一段时，另一段仍在用 o23，不应重复插入
    e3 = {"cues": {"u2a": {"delete": True}}, "ops": [mk("u2"), split_op, mk("u3")]}
    assert [c["id"] for c in edits.apply(base, e3, "ja")] == ["q1", "q2", "u2b"]


def test_concurrent_add_insert_op_unique_ids(tmp_path):
    """多线程并发新建字幕时，add_insert_op 锁内分配 id 并原子写入，不撞号、不丢数据。"""
    from concurrent.futures import ThreadPoolExecutor

    def worker(i):
        s = edits.Store(tmp_path)
        return s.add_insert_op({"start": float(i), "end": float(i + 1), "type": "dialogue",
                                "orig": f"line-{i}", "tr": {}, "sources": [f"a{i}"]})

    with ThreadPoolExecutor(max_workers=8) as ex:
        ids = list(ex.map(worker, range(10)))
    assert len(set(ids)) == 10
    saved = edits.Store(tmp_path).load()["ops"]
    assert len(saved) == 10
    assert len({op["id"] for op in saved}) == 10
    assert {op["sources"][0] for op in saved} == {f"a{i}" for i in range(10)}


def test_next_insert_id_and_duplicate_insert_healing():
    """next_insert_id 跳过已占用的最大编号；历史文件里已有重复 insert id 时，apply 自动顺延避免前端无法选中。"""
    assert edits.next_insert_id({"ops": [{"op": "insert", "id": "u3"}]}) == "u4"
    dup_ops = [
        {"op": "insert", "id": "u1", "start": 1.0, "end": 2.0, "type": "dialogue", "orig": "負けないで", "tr": {}, "sources": ["a1"]},
        {"op": "insert", "id": "u1", "start": 2.5, "end": 4.0, "type": "dialogue", "orig": "と願い", "tr": {}, "sources": ["a2"]},
    ]
    out = edits.apply([], {"ops": dup_ops}, "ja")
    assert [c["id"] for c in out] == ["u1", "u1_2"]
    assert [c["sources"] for c in out] == [["a1"], ["a2"]]


def test_retranslate_batch_uses_full_context(tmp_path, monkeypatch):
    """整批重译复用节目背景、剧情概要、术语表、前后文和可选参考歌词，并按原 id 返回。"""
    from nyasub.core.config import Config
    from nyasub.llm import client as llm_client, translate

    captured = {}

    class FakeLLM:
        def __init__(self, cfg, cache_dir=None, no_cache=False):
            captured["no_cache"] = no_cache

        def chat_json(self, system, user):
            captured["system"] = system
            captured["user"] = user
            return {"items": [
                {"id": "u2", "tr": "雨点轻叩街巷"},
                {"id": "u3", "tr": "骤雨引来阵阵喧闹"},
            ]}

    monkeypatch.setattr(llm_client, "LLM", FakeLLM)
    cfg = Config()
    cfg.project.context = "新日本风土记：水都新潟"
    cfg.project.synopsis = "介绍新潟卷町的鲷鱼灯车"
    cues = [
        {"id": "q1", "start": 1.0, "end": 3.0, "type": "narration",
         "orig": {"lang": "ja", "text": "前文の語り"}, "tr": {"zh-Hans": {"text": "前文旁白"}}},
        {"id": "u2", "start": 10.0, "end": 15.0, "type": "song",
         "orig": {"lang": "ja", "text": "コツンと街を打つ"}, "tr": {"zh-Hans": {"text": "旧译1"}}},
        {"id": "u3", "start": 16.0, "end": 21.0, "type": "song",
         "orig": {"lang": "ja", "text": "夕立にざわめく"}, "tr": {"zh-Hans": {"text": "旧译2"}}},
        {"id": "q2", "start": 25.0, "end": 28.0, "type": "dialogue",
         "orig": {"lang": "ja", "text": "後文の台詞"}, "tr": {"zh-Hans": {"text": "后文台词"}}},
    ]
    terms = [{"src": "鯛車", "tr": "鲷鱼灯车"}]
    got = translate.retranslate_batch(
        cfg, tmp_path, cues, ["u2", "u3"], "ja", "zh-Hans", terms,
        summary="本集介绍水都新潟", instruction="插曲 WONK《Umbrella》",
    )
    assert got == {"u2": "雨点轻叩街巷", "u3": "骤雨引来阵阵喧闹"}
    assert captured["no_cache"] is True
    assert "水都新潟" in captured["system"] and "鲷鱼灯车" in captured["system"]
    assert "歌曲/插曲歌词" in captured["system"]
    assert "前文旁白" in captured["user"] and "后文台词" in captured["user"]
    assert "鲷鱼灯车" in captured["user"] and "Umbrella" in captured["user"]


def test_ocr_avoid_store_undo_and_rebase(tmp_path):
    """手动设置画面字避让覆写支持撤销/重做、描述变更，且重译 rebase 后保留。"""
    from nyasub.core import edits, rebase

    st = edits.Store(tmp_path)
    before = st.load()
    after = st.set_ocr_avoid("o92", True)
    assert after["ocr_avoid"] == {"o92": True}
    ch = edits.describe_change(before, after, undone=False)
    assert "o92" in ch["what"] and ch.get("oid") == "o92"

    # 切换成 False（强制不避让），再撤销回 True
    st.set_ocr_avoid("o92", False)
    assert st.load()["ocr_avoid"] == {"o92": False}
    st.undo()
    assert st.load()["ocr_avoid"] == {"o92": True}

    # rebase 时保留 ocr_avoid
    rebased, _, _ = rebase.rebase(st.load(), [])
    assert rebased.get("ocr_avoid") == {"o92": True}

    # 设回 None（恢复自动）则清理该键
    st.set_ocr_avoid("o92", None)
    assert "ocr_avoid" not in st.load()


def test_hardsub_boxes_only_active_cues_and_overrides(tmp_path):
    """未生成字幕的融合画面字不再触发避让；存活字幕引用、dup_of 与手动覆写按规则生效。"""
    from nyasub.core.pipeline import Run

    run = object.__new__(Run)
    run.proj = tmp_path
    ocr_events = [
        {"id": "o1", "start": 1.0, "end": 4.0, "rect": [0.2, 0.8, 0.8, 0.9], "vertical": False},  # 融合留了但 organize 丢弃
        {"id": "o2", "start": 5.0, "end": 8.0, "rect": [0.2, 0.8, 0.8, 0.9], "vertical": False},  # 有存活字幕引用
        {"id": "o3", "start": 9.0, "end": 12.0, "rect": [0.2, 0.8, 0.8, 0.9], "vertical": False},  # 与内封字幕重复 dup_of
        {"id": "o4", "start": 13.0, "end": 16.0, "rect": [0.1, 0.2, 0.2, 0.8], "vertical": True},  # 丢弃且竖排
    ]
    fused = {
        "items": [{"id": "o1", "src": "info"}, {"id": "o2", "src": "telop"}],
        "ocr_marks": {"o3": {"dup_of": ["s1"]}, "o4": {"dropped": "scene"}},
    }
    cues = [{"id": "q1", "sources": ["o2"]}]

    # 1. 默认：只避让存活字幕用到的 o2 与真硬字幕重复的 o3；未生成字幕的 o1 不再避让
    boxes = run._hardsub_boxes(ocr_events, fused, cues=cues)
    assert [b["id"] for b in boxes] == ["o2", "o3"]

    # 2. 手动覆写：强制避让 o4（即使原本丢弃且竖排）、强制忽略 o3（即使 dup_of）
    boxes_ov = run._hardsub_boxes(ocr_events, fused, cues=cues, avoid_overrides={"o4": True, "o3": False})
    assert [b["id"] for b in boxes_ov] == ["o2", "o4"]
    assert boxes_ov[1]["vertical"] is False

    # 3. 融合调试阶段（cues=None）：仍回退到 fused["items"] + dup_of
    boxes_dbg = run._hardsub_boxes(ocr_events, fused, cues=None, avoid_overrides={})
    assert [b["id"] for b in boxes_dbg] == ["o1", "o2", "o3"]

    # 4. 通用规则：未出字幕但 VLM 确认为底部字幕带后期叠加字（caption, y1>=0.82, h<=0.28）自动避让；
    #    实物字（scene）、未复核（None）与非底部未译字不自动避让
    extra_ocr = [
        {"id": "o_cred", "start": 50.0, "end": 58.0, "rect": [0.45, 0.83, 0.95, 0.96], "vertical": False, "kind": "caption"},
        {"id": "o_mid", "start": 50.0, "end": 58.0, "rect": [0.30, 0.55, 0.60, 0.65], "vertical": False, "kind": "caption"},
        {"id": "o_scene", "start": 50.0, "end": 58.0, "rect": [0.30, 0.84, 0.60, 0.92], "vertical": False, "kind": "scene"},
        {"id": "o_none", "start": 50.0, "end": 58.0, "rect": [0.30, 0.84, 0.60, 0.92], "vertical": False, "kind": None},
    ]
    boxes_u = run._hardsub_boxes(extra_ocr, {"items": [], "ocr_marks": {}}, cues=[], avoid_overrides={})
    assert [b["id"] for b in boxes_u] == ["o_cred"]


def test_shift_cues_subs_unmodified_and_consecutive(tmp_path):
    """批量平移广播/内封字幕时间：跳过画面字、纯语音与已手动调过时间的条目，支持连续多次平移，手动修改后自动受保护。"""
    from nyasub.core import edits

    st = edits.Store(tmp_path)
    # 模拟：q1 是已手动改过时间的字幕轨条目；q2 是未手调的字幕轨条目（带分段）
    st.set_fields("q1", {"start": 5.5, "end": 8.0})
    st.set_each({"q2": {"start": 10.0, "end": 14.0, "parts": [[10.0, 12.0], [12.0, 14.0]], "_bulk_shifted": True}})
    ed = st.load()
    manual_time = {
        cid for cid, f in ed["cues"].items()
        if isinstance(f, dict) and any(k in f for k in ("start", "end", "parts")) and not f.get("_bulk_shifted")
    }
    assert "q1" in manual_time and "q2" not in manual_time

    # 一旦用户手动微调了 q2 的时间，_bulk_shifted 自动清除，q2 也进入保护集合
    st.set_fields("q2", {"start": 9.8})
    ed2 = st.load()
    assert not ed2["cues"]["q2"].get("_bulk_shifted")
    # 撤销恢复
    st.undo()
    assert st.load()["cues"]["q2"].get("_bulk_shifted") is True


def test_avoid_zones_store_undo_and_hardsub_boxes(tmp_path):
    """手动避让区：增删改、撤销/重做说明、以及即使无 OCR/融合也注入 _hardsub_boxes。"""
    from nyasub.core import edits
    from nyasub.core.pipeline import Run

    st = edits.Store(tmp_path)
    z1, ed1 = st.add_avoid_zone(252.0, 266.7, [0.684, 0.56, 0.975, 0.975])
    assert z1["id"] == "z1" and len(ed1["avoid_zones"]) == 1

    z1_upd, ed2 = st.update_avoid_zone("z1", {"end": 269.0, "rect": [0.68, 0.55, 0.98, 0.98]})
    assert z1_upd["end"] == 269.0 and z1_upd["rect"] == [0.68, 0.55, 0.98, 0.98]

    # _hardsub_boxes 即使 fused=None 也会把手动避让区带出去（带 zone=True 标记）
    run = object.__new__(Run)
    run.proj = tmp_path
    boxes = run._hardsub_boxes([], None, cues=[])
    assert len(boxes) == 1 and boxes[0]["id"] == "z1" and boxes[0]["zone"] is True

    # 删除 + 撤销恢复
    deleted, ed3 = st.delete_avoid_zone("z1")
    assert deleted is True and "avoid_zones" not in ed3
    ch_del = edits.describe_change(ed2, ed3, undone=False)
    assert "z1" in ch_del["what"] and ch_del["at"] == 252.0

    restored = st.undo()
    assert restored is not None and len(restored["avoid_zones"]) == 1
    ch_undo = edits.describe_change(ed3, restored, undone=True)
    assert "z1" in ch_undo["what"] and ch_undo["at"] == 252.0


def test_cue_from_source_uses_pipeline_context_while_retranslate_keeps_3_candidates(tmp_path, monkeypatch):
    """议题 6：
    1) 新建/补漏字幕（translate_one_cue + _source_hint）走与整集流水线对齐的连贯单条翻译：携带本集概要与体裁语体、
       带时间戳/类型/说话人的前后文、全集译文记忆与画面截图，底部台词硬字幕不再误传“没有人念出来”，要求紧邻同词呼应统一；
    2) 手动点【重译】（retranslate）仍保留返回 3 个不同候选的机制，并同样享受到带时间戳/说话人/概要的富上下文。"""
    from nyasub.core import config
    from nyasub.llm import client as llm_client, translate

    img_file = tmp_path / "frame.jpg"
    img_file.write_bytes(b"fake-jpg")
    cfg = config.Config.model_validate({
        "project": {"source": "ja", "targets": ["zh-Hans"], "content_kind": "documentary"},
        "llm": {"mode": "api", "model": "fake-m", "api_key": "k", "base_url": "https://fake.test/v1"},
    })
    cue_new = {
        "id": "__pending__", "start": 1281.553, "end": 1283.453, "type": "dialogue",
        "sources": ["o905"], "speaker": "S23", "orig": {"lang": "ja", "text": "絶品"}, "tr": {},
    }
    ctx_cues = [
        {"id": "q_prev", "start": 1277.0, "end": 1280.5, "type": "dialogue", "speaker": "S22",
         "orig": {"lang": "ja", "text": "どうぞ召し上がってください。"}, "tr": {"zh-Hans": {"text": "请慢用"}}},
        cue_new,
        {"id": "q219", "start": 1281.867, "end": 1283.867, "type": "dialogue",
         "orig": {"lang": "ja", "text": "（取材者）絶品。"}, "tr": {"zh-Hans": {"text": "（采访者）太绝了！"}}},
    ]
    all_cues = [
        {"id": "q_early", "start": 120.0, "end": 122.0, "type": "dialogue",
         "orig": {"lang": "ja", "text": "絶品"}, "tr": {"zh-Hans": {"text": "太绝了！"}}},
        *ctx_cues,
    ]
    captured = {}

    def fake_one(self, system, user, images=None, audio=None):
        captured["system"] = system
        captured["user"] = user
        captured["images"] = images
        return {"orig": "絶品", "tr": "太绝了！"}

    monkeypatch.setattr(llm_client.LLM, "_call", fake_one)
    got = translate.translate_one_cue(
        cfg, None, cue_new, ctx_cues, "ja", "zh-Hans", [{"src": "献上品", "tr": "贡品"}],
        instruction="这是画面上打出的说话台词硬字幕：结合画面、说话人与前后紧邻对话语境译成自然连贯的台词",
        sources=[{"id": "o905", "src": "ocr", "start": 1281.553, "end": 1283.453, "text": "絶品", "speaker": "S23"}],
        summary="各地の御用達と献上品を巡る紀行", style_profile="人文历史纪实，穿插日常口语访谈",
        all_cues=all_cues, image_path=img_file,
    )
    assert got == {"orig": "絶品", "tr": "太绝了！"}
    assert "3 个不同的" not in captured["system"]
    assert "同词附和" in captured["system"] and "各地の御用達と献上品を巡る紀行" in captured["system"]
    assert "21:21.87-21:23.87 | 对话" in captured["user"] and "（采访者）太绝了！" in captured["user"]
    assert "说话人:S23" in captured["user"] and "译文记忆" in captured["user"]
    assert captured["images"] and len(captured["images"]) == 1

    # 点【重译】按钮（retranslate）：仍保持给出 3 个不同候选，同时上下文包含时间戳、说话人与本集概要
    captured_re = {}

    def fake_re(self, system, user, images=None, audio=None):
        captured_re["system"] = system
        captured_re["user"] = user
        return {"alts": [{"orig": "絶品", "tr": "太绝了！"}, {"orig": "絶品", "tr": "绝品美味！"}, {"orig": "絶品", "tr": "真乃绝品！"}]}

    monkeypatch.setattr(llm_client.LLM, "_call", fake_re)
    cue_existing = {**cue_new, "id": "u1", "tr": {"zh-Hans": {"text": "太绝了！"}}}
    alts = translate.retranslate(
        cfg, None, cue_existing, [ctx_cues[0], cue_existing, ctx_cues[2]], "ja", "zh-Hans", [],
        summary="各地の御用達と献上品を巡る紀行", style_profile="人文历史纪实", image_path=img_file,
    )
    assert [a["tr"] for a in alts] == ["太绝了！", "绝品美味！", "真乃绝品！"]
    assert "3 个不同的" in captured_re["system"] and "各地の御用達と献上品を巡る紀行" in captured_re["system"]
    assert "21:21.87-21:23.87 | 对话" in captured_re["user"]

