"""第二阶段测试：多引擎云端转写（MAI-Transcribe-2.5 / ElevenLabs Scribe v2-v3 / MOSS Pro）、
ONNX SaT-3L-SM + 文节保护 DP 智能断句、以及配置/管线指纹兼容性。
"""
import base64
import json
import wave

import httpx
import numpy as np
import pytest

from nyasub import env, secrets
from nyasub.core import config, pipeline
from nyasub.sources import asr_api, forced_align, segment

SR = 16000


def _make_wav(path, duration=30.0, active=((1.0, 4.0), (5.0, 22.0))):
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.002, int(SR * duration))
    for a, b in active:
        x[int(a * SR): int(b * SR)] += rng.normal(0, 0.25, int((b - a) * SR))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def _fake_encode(monkeypatch):
    def enc(wav, a, b, out, fallback="flac"):
        p = out.with_suffix(".flac")
        p.write_bytes(json.dumps({"a": a, "b": b}).encode())
        return p, "flac"

    monkeypatch.setattr(asr_api, "_encode", enc)
    monkeypatch.setattr(asr_api.time, "sleep", lambda s: None)


def _mock_http(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(asr_api, "_client", lambda: httpx.Client(transport=transport, timeout=10.0))


def _char_words(text: str, start: float, step: float = 0.14, speaker: str = "") -> list[dict]:
    out = []
    t = start
    for ch in text:
        item = {"w": ch, "s": round(t, 3), "e": round(t + step, 3)}
        if speaker:
            item["speaker"] = speaker
        out.append(item)
        t += step
    return out


# ─────────────────────────── 1. 智能断句（segment.py） ───────────────────────────


def test_segment_ja_bunsetsu_protection():
    """日语长台词重切时，严禁把助词（「に」「の」「は」「が」「を」「へ」等）切到下一行开头。"""
    text = "あの暗い森にいたよな本当に生命への神秘を感じる不思議な夜だったんだぜ"
    words = _char_words(text, 1.0, step=0.14)
    segs = segment.segment_word_stream(words, language="ja", mode="rules", max_chars=22, max_dur=5.5)
    assert len(segs) >= 2
    assert "".join(s["text"] for s in segs) == text
    assert all(len(s["text"]) <= 24 for s in segs)
    # 关键文节不得被腰斩，且每行开头不得落单在典型日语附着助词上
    bad_starts = ("に", "の", "は", "が", "を", "へ", "で", "と", "も", "よ", "な", "た", "んだ")
    for s in segs[1:]:
        assert not s["text"].startswith(bad_starts), f"断句切在了助词/附着词前：{s['text']!r}"
    joined = "|".join(s["text"] for s in segs)
    assert "森に" in joined
    assert "生命への" in joined or "生命へ" in joined


def test_segment_speaker_and_hard_pause_preserve_short_turns():
    """说话人切换与 >= 1.2s 长停顿必硬切；夹在停顿/换人之间的短感叹（「えっ？」「信乃！」）原样保留。"""
    w1 = _char_words("えっ？", 1.0, step=0.12, speaker="S1")
    w2 = _char_words("信乃！", 1.5, step=0.12, speaker="S2")  # 换人，间距仅 0.14s 也必切
    w3 = _char_words("今すぐ逃げるんだ。", 3.8, step=0.12, speaker="S2")  # 同人但停顿 > 1.2s 必切
    segs = segment.segment_word_stream(w1 + w2 + w3, language="ja", mode="rules")
    assert [(s["text"], s.get("speaker")) for s in segs] == [
        ("えっ？", "S1"),
        ("信乃！", "S2"),
        ("今すぐ逃げるんだ。", "S2"),
    ]


def test_segment_sbd_mock_and_graceful_fallback(monkeypatch):
    """开启 SBD 时利用句边界概率切分无标点长句；SBD 不可用时 auto 模式自动优雅回退到规则 DP。"""
    text = "今日はいい天気だ明日も晴れるといいな"
    words = _char_words(text, 0.0, step=0.14)
    boundary = len("今日はいい天気だ") - 1  # 「だ」处给出高句末概率

    def fake_sbd(t, c=None):
        p = [0.01] * len(t)
        if boundary < len(p):
            p[boundary] = 0.96
        return p

    monkeypatch.setattr(segment, "predict_sbd_probs", fake_sbd)
    segs = segment.segment_word_stream(words, language="ja", mode="sbd")
    assert [s["text"] for s in segs] == ["今日はいい天気だ", "明日も晴れるといいな"]

    # 离线 / 模型缺失异常 → auto 模式无缝回退规则 DP，不抛错
    monkeypatch.setattr(segment, "predict_sbd_probs", lambda t, c=None: (_ for _ in ()).throw(RuntimeError("offline")))
    segs_fb = segment.segment_word_stream(words, language="ja", mode="auto", max_chars=12)
    assert "".join(s["text"] for s in segs_fb) == text
    assert len(segs_fb) >= 2


def test_segment_english_and_chinese():
    """英文保留单词空格并按长句合理折行；中文无多余空格且在句读/词界切分。"""
    en_tokens = "We need to leave the village before sunrise, otherwise the guards will catch us immediately.".split()
    en_words = [{"w": tok, "s": round(i * 0.25, 3), "e": round((i + 1) * 0.25, 3)} for i, tok in enumerate(en_tokens)]
    en_segs = segment.segment_word_stream(en_words, language="en", mode="rules", max_chars=44, max_dur=5.5)
    assert len(en_segs) >= 2
    assert " ".join(s["text"] for s in en_segs) == " ".join(en_tokens)
    assert en_segs[0]["text"].endswith(",")

    zh_text = "我们必须在天亮之前离开这座村庄，否则巡逻的士兵很快就会追上来的。"
    zh_words = _char_words(zh_text, 0.0, step=0.15)
    zh_segs = segment.segment_word_stream(zh_words, language="zh", mode="rules", max_chars=20, max_dur=5.0)
    assert len(zh_segs) >= 2
    assert "".join(s["text"] for s in zh_segs) == zh_text
    assert zh_segs[0]["text"].endswith("，")


def test_resegment_preserves_native_segment_turns():
    """resegment_segments 只重切 timing=='word' 的逐词段，段级原样段（如 MOSS 短段）保持不变。"""
    segs = [
        {"id": "a1", "start": 0.0, "end": 1.2, "text": "短い台詞。", "words": [], "timing": "segment", "speaker": "S1"},
        {
            "id": "a2", "start": 2.0, "end": 5.0, "text": "ありがとう。また明日ね。",
            "words": _char_words("ありがとう。", 2.0, 0.14) + _char_words("また明日ね。", 3.2, 0.14),
            "timing": "word", "speaker": "S2",
        },
        {"id": "a3", "start": 6.0, "end": 7.5, "text": "わかった。", "words": [], "timing": "segment", "speaker": "S1"},
    ]
    out = segment.resegment_segments(segs, language="ja", mode="rules")
    assert out[0]["text"] == "短い台詞。" and out[0]["timing"] == "segment" and out[0]["speaker"] == "S1"
    assert out[-1]["text"] == "わかった。" and out[-1]["timing"] == "segment" and out[-1]["speaker"] == "S1"
    mid = out[1:-1]
    assert "".join(s["text"] for s in mid) == "ありがとう。また明日ね。"
    assert all(s["speaker"] == "S2" and s["timing"] == "word" for s in mid)


def test_segment_merges_short_comma_prefixes_with_hard_cap():
    """同说话人、短换气停顿下的逗号短呼唤/短起手自动接回主句；跨换人/句末标点/超上限/孤立短残片绝不乱合。"""
    # 1) 典型呼唤 + 0.66s 换气停顿 → 合并为自然整句
    w_mom = _char_words("母ちゃん、", 10.0, step=0.08, speaker="S1")  # 0.40s
    w_rest = _char_words("俺教会まで荘兄を送ってくる。", 11.06, step=0.13, speaker="S1")  # gap=0.66s
    segs = segment.segment_word_stream(w_mom + w_rest, language="ja", mode="rules")
    assert [s["text"] for s in segs] == ["母ちゃん、俺教会まで荘兄を送ってくる。"]

    # 2) 多层短起手从右向左优先贴合主句：
    #    「あ、」+「じいちゃん、」+「いつからそこに？」总长 16 字 <= 24 → 整句合并
    w_a = _char_words("あ、", 0.0, step=0.08, speaker="S1")
    w_ji = _char_words("じいちゃん、", 0.72, step=0.08, speaker="S1")
    w_q = _char_words("いつからそこに？", 1.76, step=0.10, speaker="S1")
    segs_chain = segment.segment_word_stream(w_a + w_ji + w_q, language="ja", mode="rules")
    assert [s["text"] for s in segs_chain] == ["あ、じいちゃん、いつからそこに？"]

    # 3) 超出 24 字硬上限时不滚雪球，且右向左确保内层短从句贴合主句而非和外层呼唤乱粘：
    #    「信乃、」(3) +「俺が戻るまで、」(7) +「ここで大人しくしていてくださいね。」(17) = 27 > 24
    w_shino = _char_words("信乃、", 0.0, step=0.08, speaker="S1")
    w_until = _char_words("俺が戻るまで、", 0.90, step=0.10, speaker="S1")
    w_stay = _char_words("ここで大人しくしていてくださいね。", 2.02, step=0.09, speaker="S1")
    segs_cap = segment.segment_word_stream(w_shino + w_until + w_stay, language="ja", mode="rules")
    assert [s["text"] for s in segs_cap] == [
        "信乃、",
        "俺が戻るまで、ここで大人しくしていてくださいね。",
    ]

    # 4) 保护边界：换人 / 长停顿(>0.80s) / 句末标点(！) / 孤立逗号残片(あ、) 均不合并
    w_spk1 = _char_words("母ちゃん、", 0.0, step=0.08, speaker="S1")
    w_spk2 = _char_words("行ってくるよ。", 0.60, step=0.12, speaker="S2")
    assert [s["text"] for s in segment.segment_word_stream(w_spk1 + w_spk2, language="ja", mode="rules")] == [
        "母ちゃん、", "行ってくるよ。"
    ]

    w_long_gap_a = _char_words("母ちゃん、", 0.0, step=0.08, speaker="S1")
    w_long_gap_b = _char_words("行ってくるよ。", 1.35, step=0.12, speaker="S1")  # gap=0.95s > 0.80s
    assert [s["text"] for s in segment.segment_word_stream(w_long_gap_a + w_long_gap_b, language="ja", mode="rules")] == [
        "母ちゃん、", "行ってくるよ。"
    ]

    w_end_a = _char_words("信乃！", 0.0, step=0.10, speaker="S1")
    w_end_b = _char_words("早く逃げて。", 0.85, step=0.12, speaker="S1")
    assert [s["text"] for s in segment.segment_word_stream(w_end_a + w_end_b, language="ja", mode="rules")] == [
        "信乃！", "早く逃げて。"
    ]

    w_stub_a = _char_words("信乃、", 0.0, step=0.10, speaker="S1")
    w_stub_b = _char_words("あ、", 0.90, step=0.08, speaker="S1")  # 后无主句，孤立短残片
    assert [s["text"] for s in segment.segment_word_stream(w_stub_a + w_stub_b, language="ja", mode="rules")] == [
        "信乃、", "あ、"
    ]

    # 5) 英文逗号短呼唤合并后正确保留空格
    en_w = [
        {"w": "Mom,", "s": 0.0, "e": 0.35, "speaker": "S1"},
        {"w": "I'm", "s": 0.90, "e": 1.15, "speaker": "S1"},
        {"w": "heading", "s": 1.16, "e": 1.50, "speaker": "S1"},
        {"w": "to", "s": 1.51, "e": 1.65, "speaker": "S1"},
        {"w": "the", "s": 1.66, "e": 1.80, "speaker": "S1"},
        {"w": "church.", "s": 1.81, "e": 2.20, "speaker": "S1"},
    ]
    en_segs = segment.segment_word_stream(en_w, language="en", mode="rules")
    assert [s["text"] for s in en_segs] == ["Mom, I'm heading to the church."]


# ─────────────────────────── 2. 云端多引擎（asr_api.py） ───────────────────────────


def test_openrouter_mai_25_json_payload_diarize_phrases_and_onset(tmp_path, monkeypatch):
    """OpenRouter 上 microsoft/mai-transcribe-2.5 走 JSON + input_audio，带 Azure diarization / phraseList / style，
    并对逐词时间应用 -40ms 开口补偿与说话人归一。"""
    wav = _make_wav(tmp_path / "ep.wav", duration=12.0, active=((1.0, 5.0),))
    _fake_encode(monkeypatch)
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        body = json.loads(req.content)
        assert body["model"] == "microsoft/mai-transcribe-2.5"
        assert body["input_audio"]["format"] == "flac"
        span = json.loads(base64.b64decode(body["input_audio"]["data"]).decode())
        assert span["a"] == 0.0
        az = body["provider"]["options"]["azure"]
        assert az["diarization"] == {"enabled": True}
        assert az["phraseList"] == {"phrases": ["犬塚信乃", "四白"]}
        assert az["enhancedMode"] == {"modelOptions": {"transcribeStyle": "clean"}}
        return httpx.Response(200, json={
            "language": "ja",
            "words": [
                {"word": "信乃", "start": 1.04, "end": 1.44, "speaker": "speaker_0"},
                {"word": "。", "start": 1.44, "end": 1.54, "speaker": "speaker_0"},
                {"word": "四白", "start": 2.04, "end": 2.44, "speaker": "speaker_1"},
                {"word": "！", "start": 2.44, "end": 2.54, "speaker": "speaker_1"},
            ],
        })

    _mock_http(monkeypatch, handler)
    ep = {"base_url": "https://openrouter.ai/api/v1", "model": "microsoft/mai-transcribe-2.5", "key": "sk-or"}
    c = {
        "api_kind": "transcribe", "api_diarize": True, "keep_fillers": False,
        "segment_mode": "off",
        "names": [{"src": "犬塚信乃", "reading": "いぬづかしの"}, {"src": "四白"}],
    }
    segs, detected = asr_api.transcribe(str(wav), c, ep, "ja")
    assert detected == "ja" and len(seen) == 1
    assert [(s["text"], s.get("speaker")) for s in segs] == [("信乃。", "S1"), ("四白！", "S2")]
    # -40ms 开口补偿（随后可能经 50ms 包络微调，但 word 起始应从 1.04 移到 1.00）
    assert segs[0]["words"][0]["s"] == pytest.approx(1.0, abs=0.01)
    assert segs[1]["words"][0]["s"] == pytest.approx(2.0, abs=0.01)


def test_openrouter_mai_falls_back_to_multipart_on_415(tmp_path, monkeypatch):
    """网关若对 JSON /audio/transcriptions 返回 415，应自动回退标准 multipart 并成功转写。"""
    wav = _make_wav(tmp_path / "ep.wav", duration=10.0, active=((1.0, 3.0),))
    _fake_encode(monkeypatch)
    cts = []

    def handler(req: httpx.Request):
        ct = req.headers.get("content-type", "")
        cts.append(ct)
        if "application/json" in ct:
            return httpx.Response(415, json={"error": {"message": "Unsupported Media Type"}})
        return httpx.Response(200, json={
            "language": "ja",
            "words": [{"word": "おはよう", "start": 1.04, "end": 1.84}],
        })

    _mock_http(monkeypatch, handler)
    ep = {"base_url": "https://openrouter.ai/api/v1", "model": "microsoft/mai-transcribe-2.5", "key": "sk-or"}
    segs, _ = asr_api.transcribe(str(wav), {"api_kind": "transcribe", "segment_mode": "off"}, ep, "ja")
    assert len(cts) == 2 and "application/json" in cts[0] and "multipart/form-data" in cts[1]
    assert [s["text"] for s in segs] == ["おはよう"]


def test_elevenlabs_scribe_payload_audio_events_keyterms_and_fallback(tmp_path, monkeypatch):
    """ElevenLabs Scribe：xi-api-key 鉴权、7 分钟默认切块、keyterms 偏置（422 自动回退）、
    audio_event 按 keep_fillers 过滤、speaker_id 归一与换行。"""
    wav = _make_wav(tmp_path / "ep.wav", duration=12.0, active=((1.0, 5.0),))
    _fake_encode(monkeypatch)
    assert asr_api.chunk_seconds({"api_kind": "elevenlabs"}, {"base_url": "https://api.elevenlabs.io/v1"}) == 420.0

    calls = []

    def handler(req: httpx.Request):
        calls.append((req.url.path, req.headers.get("xi-api-key"), req.content.decode("utf-8", "replace")))
        body = calls[-1][2]
        # 模拟第一次带 keyterms 收到 422 → 自动去掉 keyterms 重试
        if len(calls) == 1 and 'name="keyterms"' in body:
            return httpx.Response(422, json={"detail": "keyterms not supported on this plan"})
        return httpx.Response(200, json={
            "language_code": "jpn",
            "words": [
                {"text": "(laughter)", "start": 0.5, "end": 0.9, "type": "audio_event", "speaker_id": "speaker_0"},
                {"text": "おはよう", "start": 1.02, "end": 1.62, "type": "word", "speaker_id": "speaker_0"},
                {"text": " ", "start": 1.62, "end": 1.65, "type": "spacing", "speaker_id": "speaker_0"},
                {"text": "信乃", "start": 2.02, "end": 2.52, "type": "word", "speaker_id": "speaker_1"},
            ],
        })

    _mock_http(monkeypatch, handler)
    ep = {"base_url": "https://api.elevenlabs.io/v1", "model": "scribe_v2", "key": "xi-secret"}
    c = {"api_kind": "elevenlabs", "api_diarize": True, "keep_fillers": False, "segment_mode": "off", "names": [{"src": "信乃"}]}
    segs, detected = asr_api.transcribe(str(wav), c, ep, "ja")
    assert detected == "ja"
    assert len(calls) == 2
    assert calls[0][0].endswith("/speech-to-text") and calls[0][1] == "xi-secret"
    assert 'name="keyterms"' in calls[0][2] and 'name="keyterms"' not in calls[1][2]
    # keep_fillers=False 过滤掉 (laughter) audio_event，按 speaker_0 / speaker_1 拆两句
    assert [(s["text"], s.get("speaker")) for s in segs] == [("おはよう", "S1"), ("信乃", "S2")]
    assert segs[0]["words"][0]["s"] == pytest.approx(1.0, abs=0.01)

    # keep_fillers=True 保留 audio_event
    segs_keep = asr_api._from_elevenlabs({
        "words": [
            {"text": "(laughter)", "start": 0.5, "end": 0.9, "type": "audio_event", "speaker_id": "speaker_0"},
            {"text": "ははは", "start": 1.0, "end": 1.5, "type": "word", "speaker_id": "speaker_0"},
        ]
    }, 0.0, keep_fillers=True)
    assert "(laughter)" in segs_keep[0]["text"]


def test_elevenlabs_collapsed_words_repaired_via_forced_align(tmp_path, monkeypatch):
    """Scribe 接缝处若多个连续词时间戳坍塌成同一瞬间，自动标记并仅对该异常段调用本机强制对齐修复。"""
    wav = _make_wav(tmp_path / "ep.wav", duration=10.0, active=((1.0, 5.0),))
    segs = asr_api._from_elevenlabs({
        "words": [
            {"text": "あ", "start": 2.0, "end": 2.0, "type": "word", "speaker_id": "speaker_0"},
            {"text": "り", "start": 2.0, "end": 2.0, "type": "word", "speaker_id": "speaker_0"},
            {"text": "が", "start": 2.0, "end": 2.0, "type": "word", "speaker_id": "speaker_0"},
            {"text": "と", "start": 2.0, "end": 2.0, "type": "word", "speaker_id": "speaker_0"},
            {"text": "う", "start": 2.0, "end": 2.0, "type": "word", "speaker_id": "speaker_0"},
        ]
    }, 0.0)
    assert segs[0].get("_collapsed") is True

    called = []

    def fake_align_subset(target_segs, wav_path, language="", c=None, offset=0.0, **kw):
        called.append(len(target_segs))
        target_segs[0].update(start=1.5, end=2.5, timing="aligned", words=_char_words("ありがとう", 1.5, 0.2))
        return 1

    monkeypatch.setattr(forced_align, "align_subset", fake_align_subset)
    repaired = asr_api._repair_collapsed_spans(segs, str(wav), "ja", {"align_engine": "auto"}, 0.0)
    assert called == [1]
    assert "_collapsed" not in repaired[0]
    assert repaired[0]["start"] == 1.5 and repaired[0]["end"] == 2.5
    assert repaired[0]["timing"] == "word" and len(repaired[0]["words"]) == 5


def test_moss_pro_parsing_hallucination_retry_and_long_turn_subalignment(tmp_path, monkeypatch):
    """MOSS Pro：
    1) 解析 [0.00 - 3.50] [S01] 文本与 segments JSON；
    2) 目标日语输出纯中文幻觉时自动以 temperature=0.2 重转一次；
    3) 短段（<=7s）保留原生段级，超长段（>7s）按需用本机强制对齐细拆并保留说话人编号。"""
    wav = _make_wav(tmp_path / "ep.wav", duration=25.0, active=((1.0, 4.0), (5.0, 20.0)))
    _fake_encode(monkeypatch)

    # 直接测 inline text 解析
    parsed = asr_api._from_moss({"text": "[00:01.00 - 00:03.50] [S01] おはよう。\n[00:04.00 - 00:06.20] [S02] おはよう！"}, 0.0, 10.0)
    assert [(s["text"], s["speaker"], s["timing"]) for s in parsed] == [
        ("おはよう。", "S1", "segment"),
        ("おはよう！", "S2", "segment"),
    ]

    long_text = "あの暗い森の中でずっと待っていたんだ、早く一緒に村へ帰ろうぜ、みんな心配しているんだからな。"
    req_temps = []

    def handler(req: httpx.Request):
        body = req.content.decode("utf-8", "replace")
        req_temps.append(body)
        if len(req_temps) == 1:
            # 第一次故意返回纯简体中文（无假名）触发日语跨语种幻觉自检
            return httpx.Response(200, json={
                "segments": [{"start": 1.0, "end": 4.0, "text": "[S01] 这是一段跑偏的纯中文幻觉输出"}]
            })
        return httpx.Response(200, json={
            "language": "ja",
            "segments": [
                {"start": 1.0, "end": 3.8, "speaker": "S01", "text": "おはよう。"},
                {"start": 5.0, "end": 18.0, "speaker": "S02", "text": long_text},
            ],
        })

    _mock_http(monkeypatch, handler)

    align_calls = []

    def fake_align_subset(target_segs, wav_path, language="", c=None, offset=0.0, **kw):
        align_calls.append([s["text"] for s in target_segs])
        t0 = target_segs[0]["start"]
        target_segs[0].update(words=_char_words(target_segs[0]["text"], t0, step=0.25), timing="aligned")
        return 1

    monkeypatch.setattr(forced_align, "align_subset", fake_align_subset)

    ep = {"base_url": "https://studio.mosi.cn/v1", "model": "moss-transcribe-diarize", "key": "sk-moss"}
    c = {"api_kind": "moss", "moss_align_long": True, "segment_mode": "rules"}
    segs, detected = asr_api.transcribe(str(wav), c, ep, "ja")

    assert detected == "ja"
    assert len(req_temps) == 2  # 幻觉触发了一次 temperature=0.2 重转
    assert align_calls == [[long_text]]  # 只对超长段（13s）跑对齐，短段（2.8s）不动
    assert segs[0]["text"] == "おはよう。" and segs[0]["timing"] == "segment" and segs[0]["speaker"] == "S1"
    # 超长段已按文节 DP 细拆为多行字幕，且每行继承 S2 说话人编号
    rest = segs[1:]
    assert len(rest) >= 2
    assert "".join(s["text"] for s in rest) == long_text
    assert all(s.get("speaker") == "S2" and s["timing"] == "word" for s in rest)


def test_moss_long_turn_envelope_fallback_when_forced_align_fails(tmp_path, monkeypatch):
    """本机强制对齐不可用时，MOSS 超长段应退回人声包络权重均匀落词，仍能正常细拆。"""
    wav = _make_wav(tmp_path / "ep.wav", duration=20.0, active=((2.0, 14.0),))
    w = asr_api.Wav(str(wav))
    long_text = "あの森の奥にとても古い神社があって、昔から村の人たちが大切に守ってきたんだよ。"
    segs = [{"id": "a1", "start": 2.0, "end": 14.0, "text": long_text, "words": [], "timing": "segment", "speaker": "S1"}]

    monkeypatch.setattr(forced_align, "align_subset", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no model")))
    out = asr_api._align_long_moss_segments(segs, str(wav), w, "ja", {}, 0.0)
    assert out[0]["timing"] == "word" and len(out[0]["words"]) >= 10
    assert "".join(x["w"] for x in out[0]["words"]) == long_text
    split = segment.resegment_segments(out, language="ja", mode="rules")
    assert len(split) >= 2 and "".join(s["text"] for s in split) == long_text
    assert all(s.get("speaker") == "S1" for s in split)


# ─────────────────────────── 3. 配置与指纹兼容 ───────────────────────────


def test_config_and_pipeline_stage2_fingerprints(sample, tmp_path, monkeypatch):
    """Stage 2 新配置校验与指纹追踪：默认 OpenAI transcribe 与 local 指纹零破坏，新选项独立触发重跑。"""
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None
    secrets.set("or", "sk-or")
    secrets.set("el", "xi-key")
    secrets.set("moss", "sk-moss")

    providers = [
        {"name": "or", "base_url": "https://openrouter.ai/api/v1", "model": "google/gemini-2.5-flash"},
        {"name": "el", "base_url": "", "model": ""},
        {"name": "moss", "base_url": "https://studio.mosi.cn/v1", "model": "moss-transcribe-diarize"},
    ]
    base_llm = {"providers": providers, "translate": "or"}

    # ElevenLabs provider 留空 base_url 自动补官方默认地址
    cfg_el = config.Config.model_validate({
        "llm": base_llm,
        "asr": {"backend": "api", "separate": "off", "api_kind": "elevenlabs", "api_provider": "el", "api_model": ""},
    })
    ep_el = cfg_el.endpoint("asr")
    assert ep_el["base_url"] == "https://api.elevenlabs.io/v1" and ep_el["model"] == "scribe_v2" and ep_el["key"] == "xi-key"

    # 默认 local 指纹保持 None；显式开 segment_mode="rules" 记入指纹
    cfg_loc_def = config.load(None, None, {"project": {"source": "ja"}, "asr": {"separate": "off"}})[0]
    assert pipeline.Run(sample, cfg_loc_def, pipeline.Options())._extra("asr") is None
    cfg_loc_seg = config.load(None, None, {"project": {"source": "ja"}, "asr": {"separate": "off", "segment_mode": "rules"}})[0]
    assert pipeline.Run(sample, cfg_loc_seg, pipeline.Options())._extra("asr") == {"segment": "rules"}

    # OpenRouter MAI-2.5：跟踪 diarize / keep_fillers / segment_mode
    cfg_mai = config.load(None, None, {
        "llm": base_llm, "project": {"source": "ja"},
        "asr": {
            "backend": "api", "separate": "off", "api_kind": "transcribe", "api_provider": "or",
            "api_model": "microsoft/mai-transcribe-2.5", "api_diarize": False, "keep_fillers": True, "segment_mode": "rules",
        },
    })[0]
    fp_mai = pipeline.Run(sample, cfg_mai, pipeline.Options())._extra("asr")["api"]
    assert fp_mai["diarize"] is False and fp_mai["keep_fillers"] is True and fp_mai["segment"] == "rules"

    # ElevenLabs 指纹：chunk=420.0，diarize/keep_fillers 变动生效
    fp_el = pipeline.Run(sample, cfg_el, pipeline.Options())._extra("asr")["api"]
    assert fp_el["kind"] == "elevenlabs" and fp_el["chunk"] == 420.0

    # MOSS 指纹：关闭 moss_align_long 或指定 align_engine 独立记入
    cfg_moss = config.load(None, None, {
        "llm": base_llm, "project": {"source": "ja"},
        "asr": {"backend": "api", "separate": "off", "api_kind": "moss", "api_provider": "moss", "api_model": "", "moss_align_long": False},
    })[0]
    fp_moss = pipeline.Run(sample, cfg_moss, pipeline.Options())._extra("asr")["api"]
    assert fp_moss["kind"] == "moss" and fp_moss["model"] == "moss-transcribe-diarize" and fp_moss["moss_align_long"] is False


def test_leading_close_punct_on_itn_numbers_reattached_to_prev_word():
    """MAI-Transcribe-2.5 ITN 将顿号/句号粘在数字词首（'、400'、'。8'）时：
    剥离闭合标点归还到前词末尾，断句后绝不出现句首悬空顿号/句号，同时保留合法句首省略号（'…そう'）与小数点（'.5'）。"""
    resp = {
        "language": "ja",
        "segments": [{
            "id": 1, "start": 1.92, "end": 7.0,
            "text": "水を待ちわびていた、400年続く農家の相原啓作さんです。",
            "speaker": 1,
        }],
        "words": [
            *_char_words("水を待ちわびていた", 1.92, step=0.15, speaker="1"),
            {"word": "、400", "start": 3.84, "end": 4.28, "speaker": 1},
            *_char_words("年続く農家の相原啓作さんです。", 4.28, step=0.14, speaker="1"),
            {"word": "。8", "start": 9.10, "end": 9.50, "speaker": 1},
            *_char_words("月4日です。", 9.50, step=0.14, speaker="1"),
        ],
    }
    for w in resp["words"]:
        if "w" in w and "word" not in w:
            w["word"], w["start"], w["end"] = w.pop("w"), w.pop("s"), w.pop("e")
    segs = asr_api._from_verbose(resp, 754.775, onset_shift=-0.04)
    reseg = segment.resegment_segments(segs, language="ja", mode="rules", max_chars=22)
    texts = [s["text"] for s in reseg]
    assert texts[0] == "水を待ちわびていた、"
    assert texts[1].startswith("400年続く農家の")
    assert texts[-2].endswith("です。。") or texts[-2].endswith("です。")
    assert texts[-1] == "8月4日です。"
    assert not any(t.startswith(("、", "。", "，", ",")) for t in texts)

    # 合法句首省略号、左引号与英文小数点完全保留
    keep_ws = [
        {"w": "…そう", "s": 0.0, "e": 0.4},
        {"w": "「400」", "s": 0.5, "e": 0.9},
        {"w": ".5", "s": 1.0, "e": 1.3},
    ]
    assert [w["w"] for w in segment.normalize_word_punct(keep_ws)] == ["…そう", "「400」", ".5"]
