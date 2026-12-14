"""第四阶段测试：离线 ONNX CAM++ 声纹分离与跨块全局统一、纯文本 LLM 说话人角色名归属、
编辑器双层人声波形 / Mel 频谱热力图接口、以及配置/管线指纹联动。
"""
import base64
import json
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nyasub import env, secrets
from nyasub.core import config, pipeline
from nyasub.llm import speakers as llm_speakers
from nyasub.server.app import create_app
from nyasub.sources import asr_api, diarize, media

SR = 16000


def _write_tone_wav(path, duration=4.0, freq=800.0, amp=0.25):
    t = np.arange(int(SR * duration), dtype=np.float32) / SR
    x = amp * np.sin(2.0 * np.pi * freq * t)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


# ─────────────────────────── 1. 声纹提取与跨块聚类 ───────────────────────────


def test_kaldi_fbank_shape_cmn_and_short_pad():
    """纯 NumPy Kaldi 80 维 Fbank：输出 (T, 80) float32、均值归零（CMN）、极短音频自动补零不崩溃。"""
    sig = np.random.default_rng(1).normal(0, 0.1, SR).astype(np.float32)
    fb = diarize.compute_kaldi_fbank(sig)
    assert fb.dtype == np.float32 and fb.ndim == 2 and fb.shape[1] == 80 and fb.shape[0] == 98
    assert np.isfinite(fb).all()
    assert np.max(np.abs(fb.mean(axis=0))) < 1e-4

    tiny = diarize.compute_kaldi_fbank(np.zeros(50, dtype=np.float32))
    assert tiny.shape == (1, 80) and np.isfinite(tiny).all()


def test_diarize_cross_chunk_unification_short_assign_and_named_preserve(tmp_path, monkeypatch):
    """跨块声纹统一：
    - 第 1 块云端标 S1=声纹A, S2=声纹B；第 2 块云端编号翻转 S1=声纹B, S2=声纹A, S3=声纹C；
    - 经 CAM++ 声纹聚类后全集统一为 A→S1, B→S2, C→S3；
    - 0.35s 短句自动回吸到最近声纹簇；已有明确具名角色「信乃」原样保留不被覆盖。"""
    wav = _write_tone_wav(tmp_path / "vocals.wav", duration=250.0, freq=500.0)
    rng = np.random.default_rng(42)
    base_vecs = {}
    for k in ("A", "B", "C"):
        v = rng.normal(0, 1, 512).astype(np.float32)
        base_vecs[k] = v / np.linalg.norm(v)

    segs = [
        # Chunk 1 (0–20s): A=S1, B=S2
        {"id": "a1", "start": 1.0, "end": 2.5, "text": "A第一句", "speaker": "S1"},
        {"id": "a2", "start": 3.0, "end": 4.5, "text": "B第一句", "speaker": "S2"},
        {"id": "a3", "start": 5.0, "end": 6.5, "text": "A第二句", "speaker": "S1"},
        {"id": "a4", "start": 7.0, "end": 8.5, "text": "B第二句", "speaker": "S2"},
        # 已有具名角色（应保留原名）
        {"id": "a5", "start": 9.0, "end": 10.5, "text": "已具名", "speaker": "信乃"},
        # 短句（0.35s < _SEED_MIN_DUR，应被回吸到 A→S1）
        {"id": "a6", "start": 11.0, "end": 11.35, "text": "えっ？"},
        # Chunk 2 (200–220s): 云端重切片导致 S1/S2 编号翻转（S1=B, S2=A, S3=C）
        {"id": "a7", "start": 200.0, "end": 201.5, "text": "B第三句", "speaker": "S1"},
        {"id": "a8", "start": 202.0, "end": 203.5, "text": "A第三句", "speaker": "S2"},
        {"id": "a9", "start": 204.0, "end": 205.5, "text": "C第一句", "speaker": "S3"},
        {"id": "a10", "start": 206.0, "end": 207.5, "text": "C第二句", "speaker": "S3"},
    ]
    truth = ["A", "B", "A", "B", "A", "A", "B", "A", "C", "C"]
    call_idx = {"i": 0}

    def fake_extract(_sess, _sig):
        who = truth[call_idx["i"]]
        call_idx["i"] += 1
        v = base_vecs[who] + rng.normal(0, 0.03, 512).astype(np.float32)
        return (v / np.linalg.norm(v)).astype(np.float32)

    monkeypatch.setattr(diarize, "_load_session", lambda c=None: object())
    monkeypatch.setattr(diarize, "_extract_emb", fake_extract)

    out = diarize.diarize_segments(segs, str(wav))
    assert out[0]["speaker"] == "S1" and out[2]["speaker"] == "S1" and out[7]["speaker"] == "S1"  # 跨块 A 全部统一为 S1
    assert out[1]["speaker"] == "S2" and out[3]["speaker"] == "S2" and out[6]["speaker"] == "S2"  # 跨块 B 全部统一为 S2
    assert out[8]["speaker"] == "S3" and out[9]["speaker"] == "S3"                                # C 统一为 S3
    assert out[5]["speaker"] == "S1"                                                              # 0.35s 短句回吸到 S1
    assert out[4]["speaker"] == "信乃"                                                            # 已具名角色不被覆盖


def test_diarize_graceful_fallback_when_offline(tmp_path, monkeypatch):
    wav = _write_tone_wav(tmp_path / "vocals.wav", duration=4.0)
    segs = [{"id": "a1", "start": 0.5, "end": 2.5, "text": "テスト"}]
    monkeypatch.setattr(diarize, "_load_session", lambda c=None: (_ for _ in ()).throw(RuntimeError("offline")))
    assert diarize.diarize_segments(segs, str(wav)) == segs


# ─────────────────────────── 2. 纯文本 LLM 角色名归属 ───────────────────────────


def test_attribute_speakers_conservative_confidence_guard():
    """纯文本 LLM 角色归属：
    - high 置信度直接采用；
    - medium 仅当名字出现在已知资料/术语表才采用（否则拒收）；
    - low 一律拒收，保留原匿名编号。"""
    segs = [
        {"id": "a1", "start": 1.0, "end": 3.0, "text": "荘兄！早く行こうぜ！", "speaker": "S1"},
        {"id": "a2", "start": 3.2, "end": 5.0, "text": "信乃、落ち着いてください。", "speaker": "S2"},
        {"id": "a3", "start": 5.5, "end": 7.0, "text": "俺、もう行くからな！", "speaker": "S1"},
        {"id": "a4", "start": 7.5, "end": 9.0, "text": "待ってください、信乃。", "speaker": "S2"},
        {"id": "a5", "start": 10.0, "end": 12.0, "text": "そこの君たち。", "speaker": "S3"},
        {"id": "a6", "start": 12.5, "end": 14.0, "text": "ちょっと止まりなさい。", "speaker": "S3"},
        {"id": "a7", "start": 15.0, "end": 16.5, "text": "お茶が入りましたよ。", "speaker": "S4"},
        {"id": "a8", "start": 17.0, "end": 18.5, "text": "信乃の分もあるわ。", "speaker": "S4"},
    ]
    seen = []

    class FakeLLM:
        def chat_json(self, system, user):
            seen.append(user)
            return {
                "mapping": {
                    "S1": {"name": "犬塚信乃", "confidence": "high", "reason": "自称俺、称呼荘兄"},
                    "S2": {"name": "犬川荘介", "confidence": "medium", "reason": "敬语、呼喊信乃"},
                    "S3": {"name": "巡逻兵甲", "confidence": "medium", "reason": "不在名单中"},
                    "S4": {"name": "浜路", "confidence": "low", "reason": "拿不准"},
                }
            }

    mapped = llm_speakers.attribute_speakers(
        FakeLLM(), segs,
        context="主人公是犬塚信乃，同伴犬川荘介。",
        terms=[{"src": "犬塚信乃", "reading": "いぬづかしの", "type": "人名"}, {"src": "犬川荘介", "type": "人名"}],
    )
    assert len(seen) == 1 and "连续对话摘录" in seen[0] and "犬塚信乃" in seen[0]
    assert mapped == {"S1": "犬塚信乃", "S2": "犬川荘介"}
    assert [s["speaker"] for s in segs] == ["犬塚信乃", "犬川荘介", "犬塚信乃", "犬川荘介", "S3", "S3", "S4", "S4"]


# ─────────────────────────── 3. 波形双轨 + Mel 频谱 API ───────────────────────────


def test_media_mel_spectrogram_and_server_endpoints(tmp_path, monkeypatch):
    """media.mel_spectrogram 返回有效 uint8 base64；
    服务端 /media/peaks 在存在 vocals.wav 时同步返回 vocal_peaks；/media/spectrogram 优先人声轨并落盘缓存。"""
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None

    wav = _write_tone_wav(tmp_path / "test.wav", duration=3.0, freq=1000.0, amp=0.3)
    sp = media.mel_spectrogram(wav, per_second=20, bins=36)
    assert sp["bins"] == 36 and sp["frames"] >= 55 and sp["per_second"] == pytest.approx(20.0, abs=0.5)
    raw = np.frombuffer(base64.b64decode(sp["data"]), dtype=np.uint8).reshape(sp["frames"], sp["bins"])
    # 1000 Hz 落在 36 个梅尔频带的中低部（约第 14~20 bin），应明显高于静音带
    peak_bin = int(raw.mean(axis=0).argmax())
    assert 10 <= peak_bin <= 24 and raw[:, peak_bin].mean() > 180

    # 测试 FastAPI 端点
    video = tmp_path / "ep.mp4"
    video.write_bytes(b"fake")
    proj_dir = tmp_path / "ep.nyasub"
    (proj_dir / "media").mkdir(parents=True)
    _write_tone_wav(proj_dir / "media" / "audio.wav", duration=2.0, freq=400.0, amp=0.3)
    _write_tone_wav(proj_dir / "media" / "vocals.wav", duration=2.0, freq=1200.0, amp=0.2)

    client = TestClient(create_app())
    r_open = client.post("/api/projects", json={"path": str(video)})
    assert r_open.status_code == 200
    pid = r_open.json()["id"]

    r_pk = client.get(f"/api/projects/{pid}/media/peaks")
    assert r_pk.status_code == 200
    pk = r_pk.json()
    assert len(pk["peaks"]) > 50 and len(pk.get("vocal_peaks") or []) == len(pk["peaks"])

    r_sp = client.get(f"/api/projects/{pid}/media/spectrogram")
    assert r_sp.status_code == 200
    sdata = r_sp.json()
    assert sdata["source"] == "vocals" and sdata["bins"] == 36 and sdata["frames"] > 30 and sdata["data"]
    assert (proj_dir / "media" / "spec.json").exists()


# ─────────────────────────── 4. 配置、指纹与管线联动 ───────────────────────────


def test_stage4_fingerprints_and_pipeline_order(sample, tmp_path, monkeypatch):
    """默认关闭时指纹不变；开启 diarize + speaker_names 更新指纹并在 _run_asr 中按序执行。"""
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None
    secrets.set("oai", "sk-oai")
    providers = [{"name": "oai", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"}]

    cfg_off = config.load(None, None, {"project": {"source": "ja"}, "asr": {"separate": "off"}})[0]
    assert pipeline.Run(sample, cfg_off, pipeline.Options())._extra("asr") is None

    cfg_on = config.load(None, None, {
        "llm": {"providers": providers, "translate": "oai"},
        "project": {"source": "ja", "context": "角色表：犬塚信乃"},
        "ocr": {"enabled": False},
        "asr": {"backend": "api", "separate": "off", "diarize": "auto", "speaker_names": True},
    })[0]
    r = pipeline.Run(sample, cfg_on, pipeline.Options(until="asr"))
    fp = r._extra("asr")
    assert fp["diarize"] == ["auto", diarize.DIARIZE_V]
    assert fp["speaker_names"]["model"] == "gpt-4o-mini" and fp["speaker_names"]["context"]

    order = []
    monkeypatch.setattr(
        asr_api, "transcribe",
        lambda *a, **kw: (order.append("asr") or [
            {"id": "a1", "start": 0.5, "end": 2.0, "text": "俺が行く！", "words": [], "timing": "word"},
            {"id": "a2", "start": 2.2, "end": 3.5, "text": "信乃！", "words": [], "timing": "word"},
        ], "ja"),
    )

    def fake_diarize(segs, wav, **kw):
        order.append("diarize")
        return [dict(segs[0], speaker="S1"), dict(segs[1], speaker="S2")]

    def fake_attr(llm, segs, **kw):
        order.append("attribute")
        segs[0]["speaker"] = "犬塚信乃"
        return {"S1": "犬塚信乃"}

    monkeypatch.setattr(diarize, "diarize_segments", fake_diarize)
    monkeypatch.setattr(llm_speakers, "attribute_speakers", fake_attr)

    r.run()
    assert order == ["asr", "diarize", "attribute"]
    saved = json.loads((sample.with_name("sample.nyasub") / "stages" / "asr.json").read_text(encoding="utf-8"))
    assert [s.get("speaker") for s in saved["segments"]] == ["犬塚信乃", "S2"]
