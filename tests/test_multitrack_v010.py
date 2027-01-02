"""多轨 ASR 轴对齐、整理 3×3 画面拼图、精听人声轨优先与听音旁白语境回归测试。

覆盖尾道集审校发现的 6 类结构性场景：
- #118：半句字幕 + 半句画面字不再因段首吸附而语序倒挂，且互补覆盖的整句语音自动附为语序参考；
- #125：两人接话/附和（不同 ASR 语音段或不同说话人）绝不被规则层 dup_of 硬删；
- #205：短尾字幕不再借 partial_ratio 吞掉同段更长原声（尤其不同说话人或时间覆盖不足时）；
- o621：底部居中带年龄的人名卡（丹藤 美智子さん(94歳)）不被旁白念到名字就当成重复台词吞掉；
- #8 / #128：字幕与画面字继承 ASR 真实说话人标签并在 organize 提示词可见，听音窗口附相邻旁白只读语境；
- organize 3×3 画面拼图发送绝对时间戳并在不支持图片的接口上自动降级；精听优先使用 vocals.wav 并做响度均衡。
"""
import wave

from nyasub import lang
from nyasub.core import config
from nyasub.fusion.fuse import fuse
from nyasub.llm import client, listen, prompts, translate
from nyasub.sources import asr_api, asr_visual

FUSION = config.FusionCfg().model_dump()


def _ocr(id_, start, end, text, rect=(0.3, 0.88, 0.7, 0.98), zone="bottom", lines=1, score=0.98):
    return {
        "id": id_, "start": start, "end": end, "text": text,
        "rect": list(rect), "zone": zone, "lines": lines, "score": score, "vertical": False,
    }


def test_fuse_word_level_snap_prevents_order_inversion_and_attaches_order_hint():
    """#118：前半句字幕 (恒夫)そうそう｡ + 后半句画面字 個人です：
    画面字按词级时间戳安全吸附，不拉到字幕之前；两条均继承说话人 S11，且完整原声附为语序参考。"""
    ja = lang.get("ja")
    subs = [{"id": "c69", "start": 506.4, "end": 507.6, "text": "（恒夫）そうそう。"}]
    ocr = [_ocr("o443", 507.5, 509.1, "個人です")]
    asr = [{
        "id": "a153", "start": 506.0, "end": 509.0, "text": "そうそう、個人です。", "speaker": "S11",
        "words": [
            {"w": "そうそう", "s": 506.0, "e": 507.0},
            {"w": "個人", "s": 507.4, "e": 508.2},
            {"w": "です", "s": 508.2, "e": 508.9},
        ],
    }]
    out = fuse(subs, ocr, asr, FUSION, ja, 1000.0)
    by_id = {it["id"]: it for it in out["items"]}
    assert [it["id"] for it in out["items"]] == ["c69", "a153", "o443"]
    assert by_id["c69"]["start"] == 506.4 and by_id["o443"]["start"] == 507.4
    assert by_id["a153"]["text"] == "個人です" and by_id["a153"].get("ocr_overlap") is True
    assert by_id["c69"]["speaker"] == "S11" and by_id["o443"]["speaker"] == "S11"
    assert "そうそう、個人です" in (by_id["c69"].get("asr_hint", "") + by_id["o443"].get("asr_hint", ""))

    # 无逐词时间戳时，后半句画面字也不应吸附到整段语音开头（506.0）而倒挂到字幕之前
    asr_no_words = [{k: v for k, v in asr[0].items() if k != "words"}]
    out2 = fuse(subs, [dict(ocr[0])], asr_no_words, FUSION, ja, 1000.0)
    by_id2 = {it["id"]: it for it in out2["items"]}
    assert {"c69", "o443"} <= set(by_id2) and by_id2["o443"]["start"] == 507.5


def test_fuse_does_not_hard_drop_echo_with_different_asr_utterance_or_speaker():
    """#125：记者说「やめられないですね。」(a161, S11) 后受访者紧接着回应画面字「やめられんな」(a162, S14)：
    即使时间重叠 >= 0.3s 且文字相似，因各自对齐到不同语音段/说话人，绝不被 dup_of 硬删。"""
    ja = lang.get("ja")
    subs = [{"id": "c71", "start": 528.2, "end": 530.5, "text": "（取材者）やめられないですね。"}]
    ocr = [_ocr("o461", 529.6, 532.0, "やめられんな")]
    asr = [
        {"id": "a161", "start": 528.1, "end": 530.1, "text": "やめられないですね。", "speaker": "S11"},
        {"id": "a162", "start": 529.8, "end": 531.8, "text": "やめられんな。", "speaker": "S14"},
    ]
    out = fuse(subs, ocr, asr, FUSION, ja, 1000.0)
    by_id = {it["id"]: it for it in out["items"]}
    assert "c71" in by_id and "o461" in by_id
    assert not ocr[0].get("dup_of")
    assert by_id["c71"]["speaker"] == "S11" and by_id["o461"]["speaker"] == "S14"


def test_fuse_does_not_swallow_longer_asr_behind_short_tail_sub():
    """#205：19 字完整语音 a261（母亲）不能被末尾短字幕 c119（「いただきます」して。）借 partial_ratio 吞掉。"""
    ja = lang.get("ja")
    # 1) 真实 #205 时序：a261 仅末尾 0.48s 与 c119 重叠，旧版因 partial_ratio >= 70 误吞 a261
    subs = [{"id": "c119", "start": 872.49, "end": 875.29, "text": "｢いただきます｣して｡"}]
    asr = [{"id": "a261", "start": 869.53, "end": 872.97, "text": "ほら、合掌土偶さんもいただきますしてる。", "speaker": "S21"}]
    out = fuse(subs, [], asr, FUSION, ja, 1200.0)
    by_id = {it["id"]: it for it in out["items"]}
    assert "c119" in by_id and "a261" in by_id and by_id["a261"]["src"] == "asr"

    # 2) 即使不同说话人的短字幕覆盖了 >= asr_uncovered_ratio 时长，只要说话人不同且缺失大片原声内容，仍应单独放行 ASR
    subs_overlap = [{"id": "c119", "start": 869.8, "end": 872.6, "text": "（息子）いただきます。", "speaker": "S20"}]
    out2 = fuse(subs_overlap, [], asr, FUSION, ja, 1200.0)
    assert "a261" in {it["id"] for it in out2["items"]}


def test_fuse_keeps_centered_name_age_card_over_narration():
    """o621：底部居中的人名年龄卡「丹藤 美智子さん(94歳)」在旁白念到姓名时不被当成重复台词吞掉。"""
    ja = lang.get("ja")
    subs = [{"id": "c120", "start": 900.0, "end": 904.0, "text": "丹藤美智子さんです。"}]
    ocr = [_ocr("o621", 900.2, 904.2, "丹藤 美智子さん(94歳)", rect=(0.35, 0.88, 0.65, 0.96))]
    out = fuse(subs, ocr, [], FUSION, ja, 1200.0)
    by_id = {it["id"]: it for it in out["items"]}
    assert "o621" in by_id and not ocr[0].get("dup_of")
    assert by_id["o621"]["src"] == "ocr"


def test_item_line_prints_speaker_for_subs_and_ocr_without_role_guess():
    sub_plain = {"id": "c1", "src": "subs", "start": 10.0, "end": 12.0, "text": "ぴっぴ。"}
    sub_spk = {**sub_plain, "speaker": "S15"}
    ocr_spk = {
        "id": "o1", "src": "ocr", "start": 12.0, "end": 14.0, "text": "個人です",
        "zone": "bottom", "rect": [0.4, 0.88, 0.6, 0.96], "speaker": "S11",
    }
    assert prompts.item_line(sub_plain) == "[c1] 00:10.00-00:12.00 字幕：ぴっぴ。"
    assert prompts.item_line(sub_spk) == "[c1] 00:10.00-00:12.00 字幕（说话人：S15）：ぴっぴ。"
    line_t = prompts.item_line(ocr_spk)
    assert "说话人：S11" in line_t and "像台词" not in line_t and "像说明" not in line_t


def test_fuse_2a_unified_ocr_never_time_swallows_narration_or_dialogue():
    """仙台集 2A 回归：画面字统一为 src=ocr，人名条/地名牌/生卒年出处/报刊日期/预告节目卡/英文版权绝不吞噬旁白与台词。"""
    ja = lang.get("ja")
    ocr = [
        _ocr("o35", 66.25, 70.75, "伊達政宗", rect=(0.6937, 0.8375, 0.9586, 0.9625)),
        _ocr("o112", 273.25, 278.95, "伊達政宗\n(1567≈1636)", rect=(0.7293, 0.7917, 0.957, 0.9486), lines=2),
        _ocr("o271", 757.35, 762.75, "相原啓作さん", rect=(0.3992, 0.8778, 0.6008, 0.9569)),
        _ocr("o621", 1852.10, 1859.65, "河北新報(昭和3年7月31日)", rect=(0.6555, 0.8944, 0.9531, 0.9528)),
        _ocr("o2492", 3581.60, 3586.55, "夜9:00 刑事コロンボ", rect=(0.3110, 0.7960, 0.7710, 0.9500)),
        _ocr("o2496", 3586.25, 3588.05, "© 1973 Universal City Studios LLLP. All Rights Reserved.",
             rect=(0.6945, 0.9319, 0.9508, 0.9542)),
    ]
    asr = [
        {"id": "a15", "start": 65.92, "end": 67.92, "text": "独眼竜伊達政宗。", "speaker": "解说员"},
        {"id": "a57", "start": 272.27, "end": 274.33, "text": "関ヶ原の合戦の翌年、", "speaker": "解说员"},
        {"id": "a162", "start": 758.58, "end": 761.77, "text": "400年続く農家の相原啓作さんです。", "speaker": "解说员"},
        {"id": "a432", "start": 1851.63, "end": 1852.65, "text": "昭和3年、", "speaker": "解说员"},
        {"id": "a874", "start": 3581.55, "end": 3584.19, "text": "続く夜9時からは「刑事コロンボ」。", "speaker": "解说员"},
        {"id": "a875", "start": 3586.30, "end": 3587.80, "text": "いや、ちょっと待ってください。"},
    ]
    out = fuse([], ocr, asr, FUSION, ja, 3614.0)
    by_id = {it["id"]: it for it in out["items"]}
    assert {"a15", "a57", "a162", "a432", "a874", "a875"} <= set(by_id)
    assert all(by_id[oid]["src"] == "ocr" for oid in ("o35", "o112", "o271", "o621", "o2492", "o2496"))
    assert "speaker" not in by_id["o271"] and "speaker" not in by_id["o35"]

    # 若某条被词级吸附过的画面字在 organize 中被判为 info，make_cue 须还原其纯视觉在屏起点 visual_start
    snapped_item = {"id": "o99", "src": "ocr", "start": 10.1, "visual_start": 10.6, "end": 14.0,
                    "text": "仙台城跡", "rect": [0.4, 0.85, 0.6, 0.94]}
    info_cue = translate.make_cue([snapped_item], "仙台城跡", "仙台城遗址", "zh-Hans", "info", "ja")
    assert info_cue["start"] == 10.6 and info_cue["end"] == 14.0


def test_fuse_2b_2c_one_to_one_asr_axis_consumption_and_residual_slicing():
    """仙台集 2B+2C 回归（一对一单调额度核销）：
    1) 1 条广播字幕绝不抵消 2 句重复问候（即使无声纹标签、且字幕框略微拖尾重叠到第二句）；
    2) 已在 ASR 轴上由旁白认领核销的字幕（c7 ↔ a12），即使提前 0.7s 亮起压到前一句「始めます。」（a11），也绝不把 a11 吞入 asr_hint；
    3) 半句覆盖（#414 a483 / u13 a512 汉字假名异写 / u18 a752）按词素精确切出未覆盖半句且起止时间不与字幕撞车；
    4) 字幕末尾真有词但被 ASR 听错（「まき風呂？」↔「見てる？」）时识别为整句已覆盖，不误切出听错尾巴。"""
    ja = lang.get("ja")
    subs = [
        {"id": "c6", "start": 43.87, "end": 46.60, "text": "ごきげんさまでございます。"},
        {"id": "c7", "start": 48.70, "end": 53.47, "text": "始まったのは\nとある高校の作法の授業。"},
        {"id": "c150", "start": 2039.77, "end": 2043.67, "text": "こうやって着れるように\n祖母の代から➡"},
        {"id": "c157", "start": 2156.27, "end": 2158.73, "text": "七夕まつりです。"},
        {"id": "c237", "start": 3110.50, "end": 3114.00, "text": "周りにビルが建ち　水量は減りましたが➡"},
        {"id": "c477", "start": 3470.10, "end": 3473.50, "text": "英一郎くんは　生まれた時から　まき風呂？"},
    ]
    asr = [
        # 无声纹标签且 c6 拖尾至 46.60 轻微压到 a10：c6 只核销 a9，a10 必须存活
        {"id": "a9", "start": 44.66, "end": 45.96, "text": "ご機嫌様でございます。"},
        {"id": "a10", "start": 46.46, "end": 47.96, "text": "ご機嫌様でございます。"},
        # c7 被 a12 完整认领，a11「始めます。」虽与 c7 重叠 0.40s/0.54s=74%，仍必须独立保留
        {"id": "a11", "start": 48.56, "end": 49.10, "text": "始めます。"},
        {"id": "a12", "start": 49.40, "end": 52.84, "text": "始まったのは、とある高校の作法の授業。"},
        # #414：c150 核销 a482 与 a483 前半句「祖母の代から」，a483 精确切出后半句「こうやってこだわって」
        {"id": "a482", "start": 2040.18, "end": 2041.46, "text": "こうやって着れるように、"},
        {"id": "a483", "start": 2042.60, "end": 2045.12, "text": "祖母の代からこうやってこだわって",
         "words": [
             {"w": "祖母", "s": 2042.60, "e": 2043.17}, {"w": "の", "s": 2043.52, "e": 2043.70},
             {"w": "代", "s": 2043.70, "e": 2043.88}, {"w": "から", "s": 2043.88, "e": 2044.23},
             {"w": "こう", "s": 2044.23, "e": 2044.34}, {"w": "やって", "s": 2044.34, "e": 2044.52},
             {"w": "こだわって", "s": 2044.52, "e": 2045.12},
         ]},
        # u13：c157「七夕まつりです。」通过读音核销 a512 末尾「七夕祭りです。」，切出前半句
        {"id": "a512", "start": 2152.95, "end": 2158.28, "text": "仙台の人たちの静かな祈りを乗せてきた七夕祭りです。",
         "words": [
             {"w": "仙台の人たちの", "s": 2152.95, "e": 2154.28},
             {"w": "静かな祈りを乗せてきた", "s": 2154.41, "e": 2156.40},
             {"w": "七夕祭りです。", "s": 2156.78, "e": 2158.28},
         ]},
        # u18：c237 核销 a751 与 a752 前半句，切出「24時間かけ流しています。」（保留句末句号、去掉词首粘连顿号）
        {"id": "a751", "start": 3111.07, "end": 3112.39, "text": "周りにビルが建ち、"},
        {"id": "a752", "start": 3112.73, "end": 3116.95, "text": "水量は減りましたが、24時間かけ流しています。",
         "words": [
             {"w": "水量は減りましたが", "s": 3112.73, "e": 3114.23},
             {"w": "、24", "s": 3114.67, "e": 3115.31},
             {"w": "時間かけ流しています。", "s": 3115.31, "e": 3116.95},
         ]},
        # 听错尾巴保护：c477 末尾有未匹配词「まき風呂」，a850 末尾「見てる？」是同槽听错而非漏打半句，整条核销不乱切
        {"id": "a850", "start": 3470.30, "end": 3472.64, "text": "えいち君は生まれた時から見てる？",
         "words": [
             {"w": "えいち君は", "s": 3470.30, "e": 3471.10},
             {"w": "生まれた時から", "s": 3471.10, "e": 3472.10},
             {"w": "見てる？", "s": 3472.10, "e": 3472.64},
         ]},
    ]
    out = fuse(subs, [], asr, FUSION, ja, 3614.0)
    by_id = {it["id"]: it for it in out["items"]}
    assert "a9" not in by_id and "a10" in by_id and by_id["a10"]["text"] == "ご機嫌様でございます。"
    assert "a12" not in by_id and "a11" in by_id and by_id["a11"]["text"] == "始めます。"
    assert "a482" not in by_id and by_id["a483"]["text"] == "こうやってこだわって"
    assert by_id["a483"]["start"] == 2044.23 and by_id["a483"]["end"] == 2045.12
    assert by_id["a512"]["text"] == "仙台の人たちの静かな祈りを乗せてきた"
    assert by_id["a512"]["start"] == 2152.95 and by_id["a512"]["end"] == 2156.40
    assert "a751" not in by_id and by_id["a752"]["text"] == "24時間かけ流しています。"
    assert by_id["a752"]["start"] >= 3114.67 and by_id["a752"]["end"] == 3116.95
    assert "a850" not in by_id


def test_organize_api_sends_visual_grids_and_falls_back_on_400(tmp_path, monkeypatch):
    """organize_api 在提供视频和拼图目录时发送 3×3 画面拼图；遇到 400 不支持图片时自动降级并通知调用方。"""
    cfg = config.Config.model_validate({"llm": {"mode": "api", "model": "fake", "api_key": "k"}})
    vid = tmp_path / "demo.mp4"
    vid.write_bytes(b"fake-video")
    grid_img = tmp_path / "grid_01.jpg"
    grid_img.write_bytes(b"\xff\xd8\xff\xd9")

    monkeypatch.setattr(
        asr_visual,
        "extract_chunk_grids",
        lambda video, start, end, out_dir, interval=5.0, abs_time=False: [
            {"path": str(grid_img), "label": "参考画面拼图 1/1（视频 00:00–00:10）"}
        ] if abs_time else [],
    )
    items = [
        {"id": "c1", "src": "subs", "start": 1.0, "end": 3.0, "text": "ぴっぴ。", "speaker": "S15"},
        {"id": "c2", "src": "subs", "start": 4.0, "end": 6.0, "text": "あいにくの雨。", "speaker": "解说员"},
    ]

    # 1) 正常接收图片：整理请求携带拼图与 ORGANIZE_GRIDS_NOTE
    seen_imgs, seen_users = [], []

    def ok_call(self, system, user, images=None, audio=None):
        if "术语整理" in system:
            return {"summary": "概要", "terms": []}
        seen_imgs.append(images)
        seen_users.append(user)
        return {"cues": [
            {"src": ["c1"], "type": "dialogue", "orig": "ぴっぴ。"},
            {"src": ["c2"], "type": "narration", "orig": "あいにくの雨。"},
        ], "drop": []}

    monkeypatch.setattr(client.LLM, "_call", ok_call)
    cues, _ = translate.organize_api(
        items, cfg, tmp_path / "cache1", "ja", [], video=vid, grid_dir=tmp_path / "grids1",
    )
    assert len(cues) == 2
    assert len(seen_imgs) == 1 and len(seen_imgs[0]) == 1
    assert "参考画面拼图" in seen_users[0] and "说话人：S15" in seen_users[0]

    # 2) 接口不支持图片（400）：自动降级纯文本并触发 on_vision_unsupported 回调
    unsupported = []
    attempts = []

    def no_img_call(self, system, user, images=None, audio=None):
        if "术语整理" in system:
            return {"summary": "概要", "terms": []}
        attempts.append(bool(images))
        if images:
            err = client.FatalLLMError("400 image not supported")
            err.status = 400
            raise err
        return {"cues": [
            {"src": ["c1"], "type": "dialogue", "orig": "ぴっぴ。"},
            {"src": ["c2"], "type": "narration", "orig": "あいにくの雨。"},
        ], "drop": []}

    monkeypatch.setattr(client.LLM, "_call", no_img_call)
    cues2, _ = translate.organize_api(
        items, cfg, tmp_path / "cache2", "ja", [], video=vid, grid_dir=tmp_path / "grids2",
        on_vision_unsupported=lambda: unsupported.append(True),
    )
    assert len(cues2) == 2 and attempts == [True, False] and unsupported == [True]


def _make_wav(path, seconds=12):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000 * seconds)
    return path


def test_listen_annotate_includes_adjacent_narration_context_read_only(tmp_path, monkeypatch):
    """#128：听音窗口把相邻旁白「あいにくの雨。」作为只读语境附进提示词，且不为旁白写 listen 标注。"""
    wav = _make_wav(tmp_path / "audio.wav")
    cfg = config.Config.model_validate({"llm": {
        "translate": "p",
        "providers": [{"name": "p", "base_url": "https://x/v1", "model": "m", "listen_model": "gem", "api_key": "k"}],
    }})
    prompts_seen = []

    def fake(self, system, user, images=None, audio=None):
        prompts_seen.append(user)
        self.usage = {"prompt_tokens_details": {"audio_tokens": 120}}
        return {"notes": [
            {"id": "q126", "kind": "陈述", "tone": "随口咕哝"},
            {"id": "q125", "kind": "陈述"},  # 即使模型误输出旁白 id，也绝不写入旁白 cue
        ]}

    monkeypatch.setattr(client.LLM, "_call", fake)
    cues = [
        {"id": "q125", "start": 2.0, "end": 4.5, "type": "narration", "sources": ["c1"], "orig": {"text": "あいにくの雨。"}, "tr": {}},
        {"id": "q126", "start": 5.0, "end": 6.5, "type": "dialogue", "sources": ["c2"], "orig": {"text": "ぴっぴ。"}, "tr": {}},
    ]
    n = listen.annotate(cues, cfg, tmp_path / "cache", wav, tmp_path / "clips")
    assert n == 1
    assert "listen" in cues[1] and "listen" not in cues[0]
    assert "相邻旁白/画面说明" in prompts_seen[0] and "あいにくの雨。" in prompts_seen[0]


def test_relisten_one_prefers_vocals_wav_with_loudnorm(tmp_path, monkeypatch):
    """#205 精听：存在 vocals.wav 时优先使用人声分离音轨并应用响度均衡。"""
    audio_wav = _make_wav(tmp_path / "audio.wav")
    vocals_wav = _make_wav(tmp_path / "vocals.wav")
    cfg = config.Config.model_validate({"llm": {
        "translate": "p",
        "providers": [{"name": "p", "base_url": "https://x/v1", "model": "m", "listen_model": "gem", "api_key": "k"}],
    }})
    enc_calls = []
    real_encode = asr_api._encode

    def spy_encode(wav, a, b, out, fallback="flac", af=None):
        enc_calls.append((str(wav), af))
        return real_encode(wav, a, b, out, fallback=fallback, af=af)

    monkeypatch.setattr(asr_api, "_encode", spy_encode)
    seen_user = []

    def fake_llm(self, system, user, images=None, audio=None):
        seen_user.append(user)
        self.usage = {"prompt_tokens_details": {"audio_tokens": 120}}
        return {"orig": "ほら、合掌土偶さんもいただきますしてるじゃん。", "tr": "你看，合掌土偶也在说我开动了呢", "reason": "人声轨听清句尾じゃん"}

    monkeypatch.setattr(client.LLM, "_call", fake_llm)
    c = {"id": "u5", "start": 4.0, "end": 7.0, "type": "dialogue", "sources": ["a261"],
         "orig": {"text": "ほら、合掌土偶さんもいただきますしてる。"}, "tr": {}}
    # 即使未显式传 vocals_wav，也能自动探测同目录的 vocals.wav
    res = listen.relisten_one(
        c, [c], cfg, tmp_path / "cache", audio_wav, None, tmp_path / "clips",
        lang.get("ja"), lang.get("zh-Hans"),
    )
    assert res["orig"].endswith("してるじゃん。")
    assert enc_calls and enc_calls[0][0] == str(vocals_wav)
    assert enc_calls[0][1] and "loudnorm" in enc_calls[0][1]
    assert "人声分离音轨" in seen_user[0]


def test_multilingual_turn_containment_speaker_align_and_organize_repeat_boundary():
    """议题 4 回归（日/英/中/韩多语言通用）：
    1. 短回答字幕补充语法虚词（「大阪。」→「大阪から」、"Osaka."→"From Osaka"、「大阪。」→「从大阪」、"오사카."→"오사카에서"）且挂屏延续至下一轮说话时，
       _match_asr 按双向实词对等度 + 话轮落入包裹度绑定原说话人 S16，绝不被停留尾段接话复述的记者 S11 抢走说话人；
    2. 日语 fuse 实片场景（#375）：o990 绑定 S16 并一对一核销 a509（「大阪。」），记者接话 a510（「大阪から見に来る。」，S11）完整保留进 organize；
    3. organize / chunk 提示词明确区分“同人同轮被浓缩覆盖/口头叠词 -> drop”与“换人接话复述 & 同人停顿后另起一遍 -> 保留”。"""
    from nyasub.fusion.fuse import _match_asr, fuse
    from nyasub.llm import prompts

    # 1) 日/英/中/韩四语种统一通过 LanguagePack.content_key + 话轮包裹度命中首发回答者 S16
    cases = [
        ("ja", "大阪から", "大阪。", "大阪から見に来る。"),
        ("en", "From Osaka", "Osaka.", "You came all the way from Osaka."),
        ("zh-Hans", "从大阪", "大阪。", "从大阪专门过来看的。"),
        ("ko", "오사카에서", "오사카.", "오사카에서 보러 온다."),
    ]
    for code, sub_txt, ans_txt, echo_txt in cases:
        pk = lang.get(code)
        assert pk.content_key(sub_txt) == pk.content_key(ans_txt), code
        sub_it = {"id": "o1", "src": "ocr", "start": 10.25, "end": 11.75, "text": sub_txt}
        asr_segs = [
            {"id": "a1", "start": 10.32, "end": 10.74, "speaker": "S16", "text": ans_txt},
            {"id": "a2", "start": 11.06, "end": 12.06, "speaker": "S11", "text": echo_txt},
        ]
        _, spk, _ = _match_asr(sub_it, asr_segs, slack=0.5, pack=pk)
        assert spk == "S16", f"{code} misassigned speaker to {spk}"

    # 2) 仙台 #375 完整 fuse 链路回放
    cfg = config.Config()
    ja = lang.get("ja")
    ocr_evs = [
        {"id": "o989", "start": 2140.548, "end": 2142.248, "text": "毎年見に来る", "text_local": "毎年見に来る",
         "kind": "caption", "zone": "bottom", "rect": [0.4156, 0.8889, 0.5844, 0.9528], "score": 0.997},
        {"id": "o990", "start": 2142.248, "end": 2143.748, "text": "大阪から", "text_local": "大阪から",
         "kind": "caption", "zone": "bottom", "rect": [0.4414, 0.8889, 0.5578, 0.9542], "score": 1.0},
    ]
    asr_evs = [
        {"id": "a507", "start": 2140.679, "end": 2141.579, "speaker": "S16", "text": "毎年見に来る。"},
        {"id": "a508", "start": 2141.639, "end": 2142.179, "speaker": "S11", "text": "どちらから？"},
        {"id": "a509", "start": 2142.319, "end": 2142.739, "speaker": "S16", "text": "大阪。"},
        {"id": "a510", "start": 2143.059, "end": 2144.059, "speaker": "S11", "text": "大阪から見に来る。"},
    ]
    out = fuse([], ocr_evs, asr_evs, cfg.fusion.model_dump(), ja, 3600)
    by_id = {it["id"]: it for it in out["items"]}
    assert by_id["o990"]["speaker"] == "S16"
    assert by_id["a509"]["speaker"] == "S16" and by_id["a509"].get("ocr_overlap") is True
    assert "a508" in by_id and by_id["a508"]["speaker"] == "S11"
    assert "a510" in by_id and by_id["a510"]["speaker"] == "S11" and not by_id["a510"].get("ocr_overlap")

    # 3) organize 提示词同时护住跨人复述、同人另起一遍重复及 info 说明字与旁白共存
    org_sys = prompts.organize_system(ja, "")
    assert "另一位说话人紧接前文做出的反问、确认或感叹复述" in org_sys
    assert "同一说话人在前一句说完停顿后、时间错开另起一遍" in org_sys
    assert "同一说话人在同一轮发言内已被同期说话字幕（subs 或说话类画面硬字幕）覆盖/浓缩" in org_sys


def test_fuse_ocr_never_pre_deletes_asr_and_dialogue_merge_anchors_hardsub_timing():
    """议题 6 回归（#640『アニメ「ムーミン谷のなかまたち」。』及同类『仙台味噌です。』『…仙台七夕祭り。』）：
    1. fuse 规则层彻底取消凭画面字（ocr）预删语音（asr）：无论是 8.8s 预告标题卡 o2381、菜名卡 o1569，
       还是未完广播字幕 c217 后半句搭配的标题卡 o547，同期旁白语音均完整保留（或切出未完后半句）送入 organize；
    2. 同期有画面字字面重合的语音在 item_line 中标注客观「无自带字幕，同期有画面字」，不虚标「无字幕覆盖」；
    3. organize 将画面字判为 info 时与旁白共存；将画面硬字幕与同句语音合并为 dialogue（src=[o*, a*]）时，
       起止时间严格锚定画面硬字幕在屏时间（不被语音气音拉歪），而未完广播字幕补尾（src=[c*, a*]）则覆盖完整句时长。"""
    ja = lang.get("ja")
    subs = [
        {"id": "c217", "start": 1768.63, "end": 1771.90, "text": "この竹を飾りつけて行われるのが…"},
        {"id": "c377", "start": 2718.70, "end": 2723.07, "text": "日本三大味噌の一つに数えられる赤味噌…"},
    ]
    ocr = [
        _ocr("o547", 1768.15, 1774.55, "仙台七夕まつり", rect=(0.3875, 0.8778, 0.6141, 0.9458)),
        _ocr("o1569", 2720.45, 2725.75, "仙台味噌", rect=(0.4242, 0.875, 0.5742, 0.9486)),
        _ocr("o2381", 3588.75, 3597.55, "ムーミン谷の\nなかまたち", rect=(0.3984, 0.6486, 0.6641, 0.9069), lines=2),
    ]
    asr = [
        {"id": "a411", "start": 1769.19, "end": 1773.37, "speaker": "解说", "text": "この竹を飾り付けて行われるのが、仙台七夕祭り。"},
        {"id": "a667", "start": 2719.21, "end": 2722.33, "speaker": "解说", "text": "日本三大味噌の一つに数えられる赤味噌、"},
        {"id": "a668", "start": 2722.75, "end": 2724.21, "speaker": "解说", "text": "仙台味噌です。"},
        {"id": "a880", "start": 3588.95, "end": 3591.19, "speaker": "解说", "text": "そして日曜夜10時50分は、"},
        {"id": "a881", "start": 3591.51, "end": 3593.50, "speaker": "解说", "text": "アニメ「ムーミン谷のなかまたち」。"},
    ]
    out = fuse(subs, ocr, asr, FUSION, ja, 3615.0)
    by_id = {it["id"]: it for it in out["items"]}

    # 1) 三处旁白语音均未被画面说明字吞掉（a667 由广播字幕 c377 正常核销）
    assert "a667" not in by_id
    assert by_id["a411"]["text"] == "仙台七夕祭り。" and by_id["a411"].get("ocr_overlap") is True
    assert by_id["a668"]["text"] == "仙台味噌です。" and by_id["a668"].get("ocr_overlap") is True
    assert by_id["a880"]["text"] == "そして日曜夜10時50分は、"
    assert by_id["a881"]["text"] == "アニメ「ムーミン谷のなかまたち」。" and by_id["a881"].get("ocr_overlap") is True

    # 2) 提示词客观标签校验
    line_ov = prompts.item_line(by_id["a881"])
    assert "无自带字幕，同期有画面字" in line_ov and "无字幕覆盖" not in line_ov

    # 3) organize 合并结果校验：info 与 narration 共存；硬字幕合并锁硬字幕时间；未完广播字幕+尾音覆盖全句时间
    hard_o = _ocr("o632", 1378.7, 1385.6, "豆を煮た弁当も何も\n雪の中に迷い込んでしまった", lines=2)
    hard_o["src"] = "ocr"
    hard_a = {"id": "a281", "src": "asr", "start": 1378.1, "end": 1386.3,
              "text": "豆を煮た弁当もなにも雪の中さ舞い込んでしまって", "ocr_overlap": True}
    chunk = [hard_o, hard_a, by_id["c217"], by_id["o547"], by_id["a411"], by_id["o2381"], by_id["a881"]]
    res = {
        "cues": [
            {"src": ["o632", "a281"], "type": "dialogue", "orig": "豆を煮た弁当も何も / 雪の中に迷い込んでしまった"},
            {"src": ["o547"], "type": "info", "orig": "仙台七夕まつり"},
            {"src": ["c217", "a411"], "type": "narration", "orig": "この竹を飾りつけて行われるのが仙台七夕まつり。"},
            {"src": ["o2381"], "type": "info", "orig": "ムーミン谷の / なかまたち"},
            {"src": ["a881"], "type": "narration", "orig": "アニメ「ムーミン谷のなかまたち」。"},
        ],
        "drop": [],
    }
    cues, missing = translate.apply_result(chunk, res, "zh-Hans", "ja", has_visual=True)
    assert not missing
    by_src = {tuple(c["sources"]): c for c in cues}
    assert (by_src[("o632", "a281")]["start"], by_src[("o632", "a281")]["end"]) == (1378.7, 1385.6)
    assert "asr_only" not in by_src[("o632", "a281")]["flags"]
    assert (by_src[("c217", "a411")]["start"], by_src[("c217", "a411")]["end"]) == (1768.63, by_id["a411"]["end"])
    assert by_src[("o2381",)]["type"] == "info" and by_src[("a881",)]["type"] == "narration"


def test_fuse_and_organize_complete_sub_missing_tail_without_punctuation_reliance():
    """御用達と献上品集 #23 / #101 / #114 / #346 回归（广播字幕因画面已有字而缺字补全 + info 独立显示）：
    1. 不依赖「…」等标点规矩：无论广播字幕末尾带「…」还是无任何标点，只要 subs 自身末尾读音已耗尽、
       同句原声紧接着念出的未核销尾音被同期画面字（含单词卡、人名条、多行头衔名牌）读音印证，
       fuse 均能切出 2~3 字短尾词并标注 completes_sub（豁免该条 subs 自身的拉长挂屏覆盖，同时仍拦住被下一条 subs 覆盖的片段）；
    2. 真留白句（如「こちらは…。」原声自身停顿无连续尾词）不误触发；
    3. organize + apply_result：
       - 情况 A（subs 时间已覆盖整句音频，如 #23「御用達」）：补全为单屏完整句，info「御用達」独立共存；
       - 情况 B（subs 提前结束未覆盖尾音，如 #101「小八豆」3 字仅占 14%）：_timing 不因 >=80% 阈值误裁尾音，
         结束时间自然延续到尾词念完（588.22s，不被 info 挂屏拉到 590.25s），且自动清除模型残留的「…｜」断屏。"""
    ja = lang.get("ja")
    subs = [
        # 情况 A：c17 挂屏至 122.87s 覆盖了整句音频，句尾 3 字「御用達」被省掉（哪怕不带「…」也同样能检出）
        {"id": "c17", "start": 118.00, "end": 122.87, "text": "ちなみに\n金銭などと引き換えに納めるのが"},
        # 真留白反例：c23 原声只念了「こちらは、」，停顿 4 秒后下一条 c24 才揭晓
        {"id": "c23", "start": 166.27, "end": 168.73, "text": "こちらは…。"},
        {"id": "c24", "start": 170.93, "end": 173.47, "text": "「御ちまき司」。"},
        # 情况 B：c78 在念出 3 字「小八豆」前提前于 587.40s 结束
        {"id": "c78", "start": 583.13, "end": 587.40, "text": "もやしの品種は　大鰐在来\n風味豊かな…"},
        # 多行头衔名牌 + 逗号断段场景：c241 + a486a/a486b 紧接（间隔 0.34s），画面字为两行「初代藩主\n鍋島勝茂」
        {"id": "c241", "start": 1946.13, "end": 1950.40, "text": "関ヶ原の戦いで　反徳川方についた"},
    ]
    ocr = [
        _ocr("o110", 118.05, 124.15, "御用達", rect=(0.715, 0.818, 0.914, 0.933)),
        _ocr("o617", 586.75, 590.25, "小八豆", rect=(0.442, 0.884, 0.557, 0.954)),
        _ocr("o1304", 1945.95, 1953.85, "初代藩主\n鍋島勝茂", rect=(0.72, 0.78, 0.92, 0.93), lines=2),
    ]
    asr = [
        {
            "id": "a34", "start": 118.29, "end": 123.13, "speaker": "解说1",
            "text": "ちなみに、金銭などと引き換えに納めるのが御用達。",
            "words": [
                {"w": "ちなみに、金銭などと引き換えに納めるのが", "s": 118.29, "e": 121.85},
                {"w": "御用達。", "s": 122.21, "e": 123.13},
            ],
        },
        {"id": "a41", "start": 166.46, "end": 167.16, "speaker": "解说1", "text": "こちらは、"},
        {"id": "a42", "start": 171.18, "end": 172.52, "speaker": "解说1", "text": "御ちまき司。"},
        {
            "id": "a137", "start": 583.29, "end": 588.22, "speaker": "解说2",
            "text": "もやしの品種は大鰐在来、風味豊かな小八豆。",
            "words": [
                {"w": "もやしの品種は大鰐在来、風味豊かな", "s": 583.29, "e": 587.38},
                {"w": "小八豆。", "s": 587.54, "e": 588.22},
            ],
        },
        {"id": "a486a", "start": 1946.22, "end": 1950.00, "speaker": "解说2", "text": "関ヶ原の戦いで反徳川方についた、"},
        {"id": "a486b", "start": 1950.34, "end": 1951.36, "speaker": "解说2", "text": "鍋島勝茂。"},
    ]

    out = fuse(subs, ocr, asr, FUSION, ja, 3600.0)
    by_id = {it["id"]: it for it in out["items"]}

    # 1) 情况 A / 情况 B / 逗号断段多行名牌均精准切出缺字尾段并标 completes_sub；真留白句 a41/a42 完全核销不乱切
    assert "a41" not in by_id and "a42" not in by_id and "a486a" not in by_id
    assert by_id["a34"]["text"] == "御用達。" and by_id["a34"].get("completes_sub") == "c17"
    assert "御用達" in (by_id["c17"].get("asr_hint") or "")
    assert by_id["a137"]["text"] == "小八豆。" and by_id["a137"].get("completes_sub") == "c78"
    assert by_id["a486b"]["text"] == "鍋島勝茂。" and by_id["a486b"].get("completes_sub") == "c241"
    assert "接续前句缺字字幕 c17" in prompts.item_line(by_id["a34"])

    # 2) apply_result 校验：info 独立保留；说话字幕去「…｜」成完整单屏句，且情况 B 时间延长到 588.22s（而非 587.40s 或 590.25s）
    chunk = [by_id["c17"], by_id["o110"], by_id["a34"], by_id["c78"], by_id["o617"], by_id["a137"]]
    res = {
        "cues": [
            {"src": ["c17", "a34"], "type": "narration", "orig": "ちなみに / 金銭などと引き換えに納めるのが御用達。"},
            {"src": ["o110"], "type": "info", "orig": "御用達"},
            # 模拟模型仍残留「…｜」分屏：确定性后处理应清理为完整单屏句，保留句内正常换行
            {"src": ["c78", "a137"], "type": "narration", "orig": "もやしの品種は　大鰐在来 / 風味豊かな…｜小八豆。"},
            {"src": ["o617"], "type": "info", "orig": "小八豆"},
        ],
        "drop": [],
    }
    cues, missing = translate.apply_result(chunk, res, "zh-Hans", "ja", has_visual=True)
    assert not missing
    by_src = {tuple(c["sources"]): c for c in cues}

    q23 = by_src[("c17", "a34")]
    assert q23["orig"]["text"] == "ちなみに\n金銭などと引き換えに納めるのが御用達。"
    assert "｜" not in q23["orig"]["text"] and not q23["onscreen"]
    assert (q23["start"], q23["end"]) == (118.00, 123.13)
    assert by_src[("o110",)]["type"] == "info" and by_src[("o110",)]["orig"]["text"] == "御用達"

    q101 = by_src[("c78", "a137")]
    assert q101["orig"]["text"] == "もやしの品種は　大鰐在来\n風味豊かな小八豆。"
    assert "｜" not in q101["orig"]["text"] and "…" not in q101["orig"]["text"]
    assert (q101["start"], q101["end"]) == (583.13, 588.22)
    assert by_src[("o617",)]["type"] == "info" and by_src[("o617",)]["end"] == 590.25


def test_fuse_phoneme_stream_quota_keeps_second_utterance_and_handles_misaligned_splits():
    """#218：连续字音流一对一额度核销统一贯穿 dup_of：
    1) 两人先后说同词「絶品」（即使第 2 声极短无声纹标签、或两声被 ASR 连成一段），1 条广播字幕核销 1 遍后不能跨发声硬删画面字，并标 distinct_from_subs；
    2) 同一遍发言在字幕（abc, def）与声音（abcd, ef 或 ab, cd, ef）断句切法不一致时，跨段单音素交界核销归零，画面字照常判为 dup_of。"""
    ja = lang.get("ja")

    # 1a) 实片 #218：a316(S23) + a317(无 speaker)，广播字幕 c167 核销 a317 后额度耗尽，o905 对应未核销的 a316 完整保留
    subs_echo = [{"id": "c167", "start": 1281.867, "end": 1283.867, "text": "（取材者）絶品。"}]
    ocr_echo = [_ocr("o905", 1281.553, 1283.453, "絶品", rect=(0.457, 0.8764, 0.5437, 0.9625))]
    asr_echo = [
        {"id": "a316", "start": 1281.538, "end": 1282.018, "text": "絶品。", "speaker": "S23"},
        {"id": "a317", "start": 1282.338, "end": 1282.718, "text": "絶品。"},
    ]
    out1 = fuse(subs_echo, ocr_echo, asr_echo, FUSION, ja, 3600.0)
    by1 = {it["id"]: it for it in out1["items"]}
    assert {"a316", "o905", "c167"} <= set(by1) and "a317" not in by1
    assert not ocr_echo[0].get("dup_of")
    assert by1["o905"].get("distinct_from_subs") is True and by1["a316"].get("distinct_from_subs") is True
    assert "另一次独立发声" in prompts.item_line(by1["o905"])
    assert "另一次独立发声" in prompts.item_line(by1["a316"])

    # 1b) 即使 ASR 把先后两声连成同一段「絶品。絶品。」，字音流核销 1 遍后仍剩 1 遍未核销字音支撑 o905
    ocr_echo2 = [_ocr("o905", 1281.553, 1283.453, "絶品", rect=(0.457, 0.8764, 0.5437, 0.9625))]
    asr_merged = [{"id": "a316m", "start": 1281.538, "end": 1282.718, "text": "絶品。絶品。"}]
    out1b = fuse(subs_echo, ocr_echo2, asr_merged, FUSION, ja, 3600.0)
    by1b = {it["id"]: it for it in out1b["items"]}
    assert "o905" in by1b and not ocr_echo2[0].get("dup_of")

    # 2) 单次发言断句错位（字幕 abc, def vs 声音 abcd, ef 以及 ab, cd, ef）：字音全部核销归零，画面字照常 dup_of 去重
    subs_split = [
        {"id": "c1", "start": 10.0, "end": 11.4, "text": "これは美しい"},
        {"id": "c2", "start": 11.4, "end": 13.0, "text": "贈り物です。"},
    ]
    for asr_split in (
        [
            {"id": "a1", "start": 10.0, "end": 12.1, "text": "これは美しい贈り物"},
            {"id": "a2", "start": 12.1, "end": 12.9, "text": "です。"},
        ],
        [
            {"id": "a1", "start": 10.0, "end": 10.7, "text": "これは"},
            {"id": "a2", "start": 10.7, "end": 12.1, "text": "美しい贈り物"},
            {"id": "a3", "start": 12.1, "end": 12.9, "text": "です。"},
        ],
    ):
        ocr_single = [_ocr("o1", 10.0, 13.0, "これは美しい贈り物です")]
        out2 = fuse(subs_split, ocr_single, asr_split, FUSION, ja, 60.0)
        by2 = {it["id"]: it for it in out2["items"]}
        assert "o1" not in by2 and ocr_single[0].get("dup_of") == ["c1", "c2"]
        assert not [it for it in out2["items"] if it["src"] == "asr"]


def test_join_split_preserves_echoed_prefix_captions_while_merging_true_typewriter():
    """#283：前后紧接的两条同位屏幕字（「寒なった」→「寒なったね」）：
    1) 有语音且先后完整念出两遍（无论分两段还是连成一段逐词语音）时，绝不按 startswith 打字机残片吞并，前句保留配对屏幕字；
    2) 无语音时，稳定停留 >=1.0s 后左右对称外扩的居中重排新字幕卡同样不误吞；
    3) 真正起始边锚定、单句只念一遍的逐字渐显（「昆虫が」→「昆虫が 国とか世界を救っちゃう」）照常合并。"""
    ja = lang.get("ja")

    # 1a) 实片 #283：两段独立语音（说话人 B → C）
    ocr_pair = [
        _ocr("o1038", 1606.453, 1607.953, "寒なった", rect=(0.4289, 0.8792, 0.5727, 0.9597)),
        _ocr("o1039", 1607.953, 1610.153, "寒なったね", rect=(0.4102, 0.8792, 0.5891, 0.9583)),
    ]
    asr_pair = [
        {"id": "a405", "start": 1606.279, "end": 1606.959, "text": "寒なった。", "speaker": "B"},
        {"id": "a406", "start": 1607.979, "end": 1608.659, "text": "寒なったね。", "speaker": "C"},
    ]
    out1 = fuse([], [dict(x) for x in ocr_pair], asr_pair, FUSION, ja, 3600.0)
    by1 = {it["id"]: it for it in out1["items"]}
    assert {"o1038", "o1039", "a405", "a406"} <= set(by1)
    assert by1["o1038"]["end"] == 1607.953 and by1["o1038"]["speaker"] == "B"
    assert by1["o1039"]["start"] == 1607.953 and by1["o1039"]["speaker"] == "C"

    # 1b) 即使左对齐框（不触发居中外扩几何）、且 ASR 将两声连成一段带逐词时间，字音流检出重念第二遍仍不误吞
    ocr_left = [
        _ocr("o1", 10.0, 11.4, "寒なった", rect=(0.20, 0.88, 0.36, 0.96)),
        _ocr("o2", 11.4, 13.5, "寒なったね", rect=(0.20, 0.88, 0.40, 0.96)),
    ]
    asr_one_seg = [{
        "id": "a1", "start": 10.0, "end": 12.6, "text": "寒なった。寒なったね。",
        "words": [
            {"w": "寒なった。", "s": 10.0, "e": 10.8},
            {"w": "寒なったね。", "s": 11.5, "e": 12.5},
        ],
    }]
    out1b = fuse([], ocr_left, asr_one_seg, FUSION, ja, 60.0)
    assert {"o1", "o2"} <= {it["id"] for it in out1b["items"]}

    # 2) 无语音（asr=[]）时，稳定停留 1.5s 后左右对称外扩居中重排的新字幕卡不误吞
    out2 = fuse([], [dict(x) for x in ocr_pair], [], FUSION, ja, 3600.0)
    assert {"o1038", "o1039"} <= {it["id"] for it in out2["items"]}

    # 3) 真打字机逐字渐显（即使前半截已停留 >=1.0s，因左边界固定向右长、原声只念一遍整句，仍照常把前半截并入完整句）
    ocr_type = [
        _ocr("ot1", 20.0, 21.2, "昆虫が", rect=(0.18, 0.88, 0.30, 0.96)),
        _ocr("ot2", 21.2, 24.5, "昆虫が 国とか世界を救っちゃう", rect=(0.18, 0.88, 0.82, 0.96)),
    ]
    asr_type = [{
        "id": "at1", "start": 20.0, "end": 23.8, "text": "昆虫が国とか世界を救っちゃう。",
        "words": [
            {"w": "昆虫が", "s": 20.0, "e": 21.1},
            {"w": "国とか世界を救っちゃう。", "s": 21.2, "e": 23.8},
        ],
    }]
    out3 = fuse([], ocr_type, asr_type, FUSION, ja, 60.0)
    by3 = {it["id"]: it for it in out3["items"]}
    assert "ot1" not in by3 and "ot2" in by3 and by3["ot2"]["start"] == 20.0




