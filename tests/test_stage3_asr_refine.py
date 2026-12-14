"""第三阶段测试：人声能量空窗漏句召回（STFT 语音带检测 + 复听去重卡拍）、
多模态锚点联合精校（OpenAI / Antigravity CLI 兼容 + 音频到达校验 + 误删护栏）、以及配置/管线指纹联动。
"""
import json
import wave

import httpx
import numpy as np
import pytest

from nyasub import env, secrets
from nyasub.core import config, pipeline
from nyasub.llm import cli_backend
from nyasub.sources import asr_api, asr_refine, forced_align

SR = 16000


def _make_spectral_wav(path, duration=24.0):
    """构造含明确频谱差异的测试人声轨：
    - [1.0, 3.0] & [12.0, 14.0]：已被字幕覆盖的人声基频+泛音（450Hz + 1200Hz）
    - [5.0, 6.2] & [8.0, 8.35]：未覆盖的漏句/短喊叫人声（520Hz + 1500Hz）
    - [16.0, 17.5]：纯低频鼓点轰鸣（60Hz，非人声带，必须忽略）
    - [19.0, 20.5]：纯高频镲片嘶声（6200Hz，非人声带，必须忽略）
    """
    t = np.arange(int(SR * duration), dtype=np.float32) / SR
    x = np.random.default_rng(11).normal(0, 0.0005, len(t)).astype(np.float32)

    def add_tone(a, b, freqs, amp=0.18):
        ia, ib = int(a * SR), int(b * SR)
        tt = t[ia:ib]
        sig = sum(np.sin(2 * np.pi * f * tt) for f in freqs) / max(1, len(freqs))
        x[ia:ib] += amp * sig

    add_tone(1.0, 3.0, (450, 1200), 0.16)
    add_tone(12.0, 14.0, (480, 1100), 0.16)
    add_tone(5.0, 6.2, (520, 1500), 0.18)    # 漏句
    add_tone(8.0, 8.35, (600, 1600), 0.22)   # 短喊叫
    add_tone(16.0, 17.5, (60, 90), 0.25)     # 低频鼓点（应过滤）
    add_tone(19.0, 20.5, (6200, 7000), 0.25) # 高频镲片（应过滤）

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def _fake_encode(monkeypatch):
    def enc(wav, a, b, out, fallback="wav"):
        p = out.with_suffix(".wav")
        p.write_bytes(json.dumps({"a": round(a, 3), "b": round(b, 3)}).encode())
        return p, "wav"

    monkeypatch.setattr(asr_api, "_encode", enc)
    monkeypatch.setattr(asr_api.time, "sleep", lambda s: None)


def _mock_http(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(asr_api, "_client", lambda: httpx.Client(transport=transport, timeout=10.0))


# ─────────────────────────── 1. 频谱空窗检测与召回（3B） ───────────────────────────


def test_detect_vocal_gaps_filters_subbass_and_cymbals(tmp_path):
    """STFT 语音带（180-4000Hz）检测准确捕获未覆盖人声与短喊叫，完全过滤低频鼓点与高频镲片。"""
    wav = _make_spectral_wav(tmp_path / "vocals.wav")
    segs = [
        {"id": "a1", "start": 1.0, "end": 3.0, "text": "おはよう。", "words": [], "timing": "word"},
        {"id": "a2", "start": 12.0, "end": 14.0, "text": "また明日。", "words": [], "timing": "word"},
    ]
    wins = asr_refine.detect_vocal_gaps(segs, str(wav))
    # [5.0, 6.2] 和 [8.0, 8.35] 相距 1.8s <= 3.8s，合并为 1 个紧凑召回窗
    assert len(wins) == 1
    win = wins[0]
    assert len(win["gaps"]) == 2
    assert win["gaps"][0][0] == pytest.approx(5.0, abs=0.15) and win["gaps"][0][1] == pytest.approx(6.2, abs=0.15)
    assert win["gaps"][1][0] == pytest.approx(8.0, abs=0.15) and win["gaps"][1][1] == pytest.approx(8.35, abs=0.15)
    # 16s 鼓点与 19s 镲片不应被误判为人声空窗
    assert win["clip_b"] < 11.0


def test_recall_vocal_gaps_dedups_aligns_and_caches(tmp_path, monkeypatch):
    """人声空窗召回：传入前后文只读参考；接受窗内真漏句并局部强制对齐；
    拒绝重述相邻句、日语同音片假名重复、以及窗外编造句；第二次走缓存零请求。"""
    wav = _make_spectral_wav(tmp_path / "vocals.wav")
    _fake_encode(monkeypatch)
    segs = [
        {"id": "a1", "start": 1.0, "end": 3.0, "text": "信乃！", "words": [], "timing": "word"},
        {"id": "a2", "start": 12.0, "end": 14.0, "text": "また明日。", "words": [], "timing": "word"},
    ]

    seen_prompts = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        user_txt = body["messages"][1]["content"][0]["text"]
        seen_prompts.append(user_txt)
        # 返回 3 条：1 条真漏句（在 5.0-6.2 空窗内），1 条落在窗外，1 条与后文重复
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({
                "segments": [
                    {"start": "00:00.60", "end": "00:01.70", "text": "村雨、待って！", "speaker": "S2"},
                    {"start": "00:03.40", "end": "00:03.90", "text": "また明日。", "speaker": "S1"},  # 窗内重复前/后文
                    {"start": "00:00.00", "end": "00:00.15", "text": "窗外误报"},
                ]
            }, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 80, "prompt_tokens_details": {"audio_tokens": 400}},
        })

    _mock_http(monkeypatch, handler)
    aligned_calls = []

    def fake_align_subset(sub, wav_path, language="", c=None, offset=0.0, **kw):
        aligned_calls.append(sub[0]["text"])
        sub[0].update(start=5.02, end=6.15, timing="aligned", words=[{"w": "村雨", "s": 5.02, "e": 5.5}, {"w": "待って", "s": 5.5, "e": 6.15}])
        return 1

    monkeypatch.setattr(forced_align, "align_subset", fake_align_subset)

    ep = {"name": "or", "base_url": "https://openrouter.ai/api/v1", "model": "google/gemini-2.5-flash", "key": "sk-test"}
    cache_dir = tmp_path / "llm_cache"
    out = asr_refine.recall_vocal_gaps(
        segs, str(wav), ep, "ja",
        c={"context": "主人公：犬塚信乃", "names": [{"src": "村雨", "reading": "むらさめ"}]},
        cache_dir=cache_dir,
    )
    assert len(seen_prompts) == 1
    assert "前文" in seen_prompts[0] and "信乃！" in seen_prompts[0] and "村雨（むらさめ）" in seen_prompts[0]
    assert aligned_calls == ["村雨、待って！"]
    assert [s["text"] for s in out] == ["信乃！", "村雨、待って！", "また明日。"]
    assert out[1]["recalled"] is True and out[1]["speaker"] == "S2" and out[1]["timing"] == "aligned"
    # 标点应被无损挂回逐词表
    assert "".join(w["w"] for w in out[1]["words"]) == "村雨、待って！"

    # 再次调用应直接命中缓存（不再发 HTTP）
    out2 = asr_refine.recall_vocal_gaps(
        segs, str(wav), ep, "ja",
        c={"context": "主人公：犬塚信乃", "names": [{"src": "村雨", "reading": "むらさめ"}]},
        cache_dir=cache_dir,
    )
    assert len(seen_prompts) == 1 and [s["text"] for s in out2] == ["信乃！", "村雨、待って！", "また明日。"]


# ─────────────────────────── 2. 多模态锚点精校（3A） ───────────────────────────


def test_refine_multimodal_anchored_fix_drop_insert_and_agy(tmp_path, monkeypatch):
    """锚点精校：修正专名保留原精确时间轴、删除幻觉、插入窗口漏句，并验证 Antigravity CLI 路径。"""
    wav = _make_spectral_wav(tmp_path / "vocals.wav")
    _fake_encode(monkeypatch)
    segs = [
        {"id": "a1", "start": 1.05, "end": 2.95, "text": "犬塚志乃、犬川荘助。",
         "words": [{"w": "犬塚志乃、", "s": 1.05, "e": 1.9}, {"w": "犬川荘助。", "s": 1.9, "e": 2.95}],
         "timing": "word", "speaker": "S1"},
        {"id": "a2", "start": 3.5, "end": 4.2, "text": "視聴ありがとうございました", "words": [], "timing": "word"},
        {"id": "a3", "start": 12.0, "end": 13.8, "text": "また明日。", "words": [], "timing": "word", "speaker": "S2"},
    ]

    agy_calls = []

    def fake_agy(kind, cmd, model, system, user, images=None, audio=None, effort="", timeout=120.0):
        agy_calls.append((kind, model, audio[1], user))
        return json.dumps({
            "edits": [
                {"id": "a1", "action": "fix", "text": "犬塚信乃、犬川荘介。", "speaker": "信乃"},
                {"id": "a2", "action": "drop"},
            ],
            "inserts": [
                {"start": "00:04.55", "end": "00:05.75", "text": "村雨！", "speaker": "S2"},
            ],
        }, ensure_ascii=False), {"prompt_tokens": 500, "completion_tokens": 60}

    monkeypatch.setattr(cli_backend, "call_cli", fake_agy)
    monkeypatch.setattr(forced_align, "align_subset", lambda *a, **kw: 0)

    ep = {"name": "agy", "kind": "agy", "command": "", "base_url": "", "model": "gemini-4-argon-medium", "key": ""}
    out = asr_refine.refine_segments_multimodal(
        segs, str(wav), ep, "ja",
        c={"names": [{"src": "犬塚信乃", "reading": "いぬづかしの"}, {"src": "犬川荘介", "reading": "いぬかわそうすけ"}]},
    )
    assert len(agy_calls) == 1 and agy_calls[0][:3] == ("agy", "gemini-4-argon-medium", "wav")
    assert [s["text"] for s in out] == ["犬塚信乃、犬川荘介。", "村雨！", "また明日。"]
    # a1 精确时间轴保持原样，文字与说话人已更新，过时错词表已清理
    assert out[0]["start"] == 1.05 and out[0]["end"] == 2.95
    assert out[0]["speaker"] == "信乃" and out[0]["refined"] is True and out[0]["words"] == []
    # a2 幻觉已删，inserts 村雨！已插入
    assert out[1]["recalled"] is True and out[1]["speaker"] == "S2"


def test_refine_safety_guards_audio_token_and_mass_drop(tmp_path, monkeypatch):
    """安全护栏测试：
    1) 中转站 audio_tokens=0 时立即中止精校，原字幕毫发无损；
    2) 模型异常尝试删掉同窗 4/5 句子（>35% 且 >=3）时拒绝批量删除。"""
    wav = _make_spectral_wav(tmp_path / "vocals.wav")
    _fake_encode(monkeypatch)
    segs = [
        {"id": f"a{i + 1}", "start": 1.0 + i * 0.6, "end": 1.5 + i * 0.6, "text": f"台詞{i + 1}。", "words": [], "timing": "word"}
        for i in range(5)
    ]
    ep = {"name": "proxy", "base_url": "https://proxy.test/v1", "model": "gemini-fake", "key": "sk-x"}

    # 护栏 1：audio_tokens = 0
    _mock_http(monkeypatch, lambda req: httpx.Response(200, json={
        "choices": [{"message": {"content": '{"edits": [{"id": "a1", "action": "fix", "text": "脑补内容"}]}'}}],
        "usage": {"prompt_tokens": 300, "prompt_tokens_details": {"audio_tokens": 0}},
    }))
    out_guard = asr_refine.refine_segments_multimodal(segs, str(wav), ep, "ja")
    assert [s["text"] for s in out_guard] == [s["text"] for s in segs]

    # 护栏 2：批量误删 4/5 条被拦截，保留全部句子
    _mock_http(monkeypatch, lambda req: httpx.Response(200, json={
        "choices": [{"message": {"content": json.dumps({
            "edits": [{"id": f"a{i}", "action": "drop"} for i in range(1, 5)]
        })}}],
        "usage": {"prompt_tokens": 900, "prompt_tokens_details": {"audio_tokens": 500}},
    }))
    out_keep = asr_refine.refine_segments_multimodal(segs, str(wav), ep, "ja")
    assert len(out_keep) == 5


# ─────────────────────────── 3. 配置、指纹与管线联动 ───────────────────────────


def test_config_endpoint_and_pipeline_stage3_wiring(sample, tmp_path, monkeypatch):
    """endpoint('asr_refine') 优先级、默认指纹零破坏、启用精校/召回更新指纹并在 _run_asr 中按序串联。"""
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None
    secrets.set("or", "sk-or")
    providers = [
        {"name": "or", "base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o", "listen_model": "google/gemini-2.5-flash"},
        {"name": "agy", "kind": "agy", "model": "gemini-4-argon-medium"},
    ]

    # 未显式指定 refine_provider/refine_model 时，自动继承 listen_model
    cfg1 = config.Config.model_validate({"llm": {"providers": providers, "translate": "or"}, "asr": {"backend": "api"}})
    assert cfg1.endpoint("asr_refine")["model"] == "google/gemini-2.5-flash"

    # 显式指定 refine_provider="agy" + refine_model 覆盖
    cfg2 = config.Config.model_validate({
        "llm": {"providers": providers, "translate": "or"},
        "asr": {"backend": "api", "api_refine": True, "gap_recall": True,
                "refine_provider": "agy", "refine_model": "gemini-4-hydrogen-medium"},
    })
    ep2 = cfg2.endpoint("asr_refine")
    assert ep2["kind"] == "agy" and ep2["model"] == "gemini-4-hydrogen-medium"

    # 指纹：默认关时 local 仍为 None；开 api_refine/gap_recall 后独立记入指纹
    cfg_def = config.load(None, None, {"project": {"source": "ja"}, "asr": {"separate": "off"}})[0]
    assert pipeline.Run(sample, cfg_def, pipeline.Options())._extra("asr") is None

    cfg_s3 = config.load(None, None, {
        "llm": {"providers": providers, "translate": "or"},
        "project": {"source": "ja", "context": "角色表"},
        "ocr": {"enabled": False},
        "asr": {
            "backend": "api", "separate": "off", "api_kind": "transcribe", "api_model": "microsoft/mai-transcribe-2.5",
            "api_refine": True, "gap_recall": True, "refine_provider": "agy",
        },
    })[0]
    r = pipeline.Run(sample, cfg_s3, pipeline.Options(until="asr"))
    fp = r._extra("asr")
    assert fp["refine"]["backend"] == "agy" and fp["refine"]["model"] == "gemini-4-argon-medium" and fp["refine"]["context"]
    assert fp["gap_recall"]["backend"] == "agy" and fp["gap_recall"]["v"] == asr_refine.RECALL_V

    # 管线串联顺序：transcribe -> refine_segments_multimodal -> recall_vocal_gaps
    order = []
    monkeypatch.setattr(
        asr_api, "transcribe",
        lambda *a, **kw: (order.append("asr") or [{"id": "a1", "start": 0.5, "end": 1.5, "text": "志乃", "words": [], "timing": "word"}], "ja"),
    )

    def fake_refine(segs, wav, ep, lang, **kw):
        order.append(("refine", ep["kind"], ep["model"]))
        return [dict(segs[0], text="信乃")]

    def fake_recall(segs, wav, ep, lang, **kw):
        order.append(("recall", ep["kind"], ep["model"]))
        return segs + [{"id": "a2", "start": 2.0, "end": 2.8, "text": "村雨！", "words": [], "timing": "aligned", "recalled": True}]

    monkeypatch.setattr(asr_refine, "refine_segments_multimodal", fake_refine)
    monkeypatch.setattr(asr_refine, "recall_vocal_gaps", fake_recall)

    r.run()
    assert order == ["asr", ("refine", "agy", "gemini-4-argon-medium"), ("recall", "agy", "gemini-4-argon-medium")]
    saved = json.loads((sample.with_name("sample.nyasub") / "stages" / "asr.json").read_text(encoding="utf-8"))
    assert [s["text"] for s in saved["segments"]] == ["信乃", "村雨！"]
