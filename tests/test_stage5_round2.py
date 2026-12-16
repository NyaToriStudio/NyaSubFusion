"""第二轮高价值功能回归测试：
1. 人声空窗召回叠加 Silero VAD ONNX（约 1.2 MB）二次门控（真实 ONNX 推理 + 器乐过滤 + 哭喊/歌唱兜底 + 配置指纹）；
2. 作品级跨集声纹库（series/voices.json）：增删改并、质心提取、跨集保守自动认人、LLM 呼称锚点、管线指纹、.nyaseries.zip 打包导入导出；
3. 审校页说话人单改/批量改名/一键合并/清除/撤销/重译 rebase + 一键录入作品声纹库；
4. 本地 AI 模型统一状态扫描、后台预下载与缓存清理接口（纯 ONNX/MLX，零 PyTorch）。
"""
import base64
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nyasub import env, local_models, secrets
from nyasub.core import config, edits, pipeline, rebase, voices
from nyasub.llm import speakers as llm_speakers
from nyasub.server.app import create_app
from nyasub.sources import asr_api, asr_refine, diarize, vad, vocals

SR = 16000


def _write_wav(path, samples: np.ndarray, sr: int = SR):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
    return path


def _make_vad_test_wav(path, duration=18.0):
    """构造含三段语音带能量的音频：
    - [1.0, 3.0]: 已覆盖台词
    - [5.0, 6.5]: 纯小提琴式颤音谐波（语音带能量强，但 Silero VAD 极低）
    - [9.0, 10.5]: 声门脉冲共振峰调制（类人声）
    - [13.0, 14.0]: 强能量长持续喊叫/歌唱
    """
    t = np.arange(int(SR * duration), dtype=np.float32) / SR
    x = np.random.default_rng(7).normal(0, 0.0004, len(t)).astype(np.float32)

    def add_seg(a, b, sig):
        ia, ib = int(a * SR), int(b * SR)
        x[ia:ib] += sig[: ib - ia]

    # 已覆盖段
    t1 = t[: int(2.0 * SR)]
    add_seg(1.0, 3.0, 0.16 * (np.sin(2 * np.pi * 450 * t1) + np.sin(2 * np.pi * 1200 * t1)) / 2)

    # 纯器乐颤音（小提琴模拟）
    t2 = t[: int(1.5 * SR)]
    ph = 2 * np.pi * 440 * t2 + 2.0 * np.sin(2 * np.pi * 5 * t2)
    add_seg(5.0, 6.5, 0.18 * (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)))

    # 类人声脉冲调制
    t3 = t[: int(1.5 * SR)]
    env_p = (np.sin(2 * np.pi * 3.5 * t3) > 0).astype(np.float32)
    f0 = 180.0 + 40.0 * np.sin(2 * np.pi * 2.0 * t3)
    p0 = np.cumsum(2 * np.pi * f0 / SR)
    add_seg(9.0, 10.5, 0.25 * env_p * (np.sin(p0) + 0.8 * np.sin(3 * p0) + 0.6 * np.sin(5 * p0) + 0.4 * np.sin(8 * p0)))

    # 强能量持续段
    t4 = t[: int(1.0 * SR)]
    add_seg(13.0, 14.0, 0.26 * (np.sin(2 * np.pi * 580 * t4) + np.sin(2 * np.pi * 1450 * t4)) / 2)
    return _write_wav(path, x)


# ─────────────────────────── 1. Silero VAD 二次门控 ───────────────────────────


def test_silero_vad_bundled_real_inference_and_gap_gating(tmp_path, monkeypatch):
    """验证真实内置 silero_vad_v6.onnx 推理 + 器乐过滤 + 强哭喊/歌唱兜底 + 离线容错。"""
    info = vad.model_info()
    assert info["installed"] is True and info["bundled"] is True and info["size_bytes"] > 500_000

    wav = _make_vad_test_wav(tmp_path / "vocals.wav")
    segs = [{"id": "a1", "start": 1.0, "end": 3.0, "text": "覆盖台词"}]

    # 真实 Silero VAD 推理：小提琴颤音 [5.0, 6.5] 得分应远低于 0.20，类人声 [9.0, 10.5] 应明显更高
    probs, hop_s = vad.speech_probs_wav(wav)
    assert len(probs) > 400 and hop_s == pytest.approx(0.032, abs=1e-4)
    v_violin, _ = vad.window_speech_score(probs, hop_s, 5.0, 6.5)
    v_speech, _ = vad.window_speech_score(probs, hop_s, 9.0, 10.5)
    assert v_violin < 0.12 and v_speech > v_violin

    # 关闭 VAD 时三处未覆盖能量区均被检出
    wins_raw = asr_refine.detect_vocal_gaps(segs, str(wav), vad_gate=False)
    all_gaps_raw = [g for w in wins_raw for g in w["gaps"]]
    assert len(all_gaps_raw) == 3

    # 模拟明确概率分布，精确校验三类行为：
    # [5.0, 6.5] 纯器乐 prob=0.04 -> 过滤；
    # [9.0, 10.5] 真台词 prob=0.68 -> 保留；
    # [13.0, 14.0] 强能量歌唱/哭喊 prob=0.14（>=0.12 且高响度+持续>=0.55s）-> 兜底保留！
    fake_probs = np.full(int(18.0 / 0.032) + 10, 0.01, dtype=np.float32)
    fake_probs[int(5.0 / 0.032): int(6.5 / 0.032)] = 0.04
    fake_probs[int(9.0 / 0.032): int(10.5 / 0.032)] = 0.68
    fake_probs[int(13.0 / 0.032): int(14.0 / 0.032)] = 0.14
    monkeypatch.setattr(vad, "speech_probs_wav", lambda p, c=None: (fake_probs, 0.032))

    wins_vad = asr_refine.detect_vocal_gaps(segs, str(wav), vad_gate=True)
    all_gaps_vad = [g for w in wins_vad for g in w["gaps"]]
    assert len(all_gaps_vad) == 2
    assert all(g[0] > 8.5 for g in all_gaps_vad)  # 5.0-6.5 纯器乐被干净过滤
    assert any(w.get("vad_max", 0) >= 0.65 for w in wins_vad)

    # 容错：VAD 不可用返回空数组时，自动回退纯 STFT 不丢空窗
    monkeypatch.setattr(vad, "speech_probs_wav", lambda p, c=None: (np.zeros(0, dtype=np.float32), 0.032))
    wins_fb = asr_refine.detect_vocal_gaps(segs, str(wav), vad_gate=True)
    assert len([g for w in wins_fb for g in w["gaps"]]) == 3


def test_gap_recall_vad_config_and_fingerprint(sample, tmp_path, monkeypatch):
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None
    secrets.set("or", "sk-test")
    providers = [{"name": "or", "base_url": "https://openrouter.ai/api/v1", "model": "google/gemini-2.5-flash"}]

    cfg_default = config.load(None, None, {"project": {"source": "ja"}, "asr": {"separate": "off"}})[0]
    assert cfg_default.asr.gap_recall_vad is True
    assert pipeline.Run(sample, cfg_default, pipeline.Options())._extra("asr") is None

    cfg_on = config.load(None, None, {
        "llm": {"providers": providers, "translate": "or"},
        "asr": {"backend": "api", "separate": "off", "gap_recall": True, "gap_recall_vad": True},
    })[0]
    cfg_off = config.load(None, None, {
        "llm": {"providers": providers, "translate": "or"},
        "asr": {"backend": "api", "separate": "off", "gap_recall": True, "gap_recall_vad": False},
    })[0]
    fp_on = pipeline.Run(sample, cfg_on, pipeline.Options())._extra("asr")
    fp_off = pipeline.Run(sample, cfg_off, pipeline.Options())._extra("asr")
    assert fp_on["gap_recall"]["vad"] is True and fp_off["gap_recall"]["vad"] is False
    assert fp_on != fp_off


# ─────────────────────────── 2. 作品级跨集声纹库与自动认人 ───────────────────────────


def _unit_vec(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(0, 1, 512).astype(np.float32)
    return v / np.linalg.norm(v)


def test_voices_store_upsert_merge_rename_delete_and_matching(tmp_path):
    sdir = tmp_path / "series_demo"
    assert voices.load_voices(sdir) == []
    assert voices.voices_digest(sdir) is None

    v_a = _unit_vec(101)
    v_b = _unit_vec(202)
    v_c = _unit_vec(303)

    saved_a = voices.upsert_voice(sdir, "犬塚信乃", v_a, samples=8, duration=16.0, source="ep01")
    assert saved_a["name"] == "犬塚信乃" and saved_a["samples"] == 8 and saved_a["duration"] == 16.0
    assert voices.voices_digest(sdir) is not None

    # 再次从第 2 集录入同一角色应加权融合并合并来源
    v_a2 = v_a + 0.05 * _unit_vec(105)
    v_a2 = v_a2 / np.linalg.norm(v_a2)
    merged_a = voices.upsert_voice(sdir, "犬塚信乃", v_a2, samples=6, duration=12.0, source="ep02", mode="merge")
    assert merged_a["samples"] == 14 and merged_a["duration"] == 28.0 and "ep02" in merged_a["source"]

    voices.upsert_voice(sdir, "犬川荘介", v_b, samples=5, duration=10.0, source="ep01")
    voices.upsert_voice(sdir, "旧名", v_c, samples=2, duration=4.0, source="ep01")

    # 重命名并碰撞合并
    after_ren = voices.rename_voice(sdir, "旧名", "浜路")
    assert {v["name"] for v in after_ren} == {"犬塚信乃", "犬川荘介", "浜路"}
    after_del = voices.delete_voice(sdir, "浜路")
    assert {v["name"] for v in after_del} == {"犬塚信乃", "犬川荘介"}

    # 保守匹配：清晰命中 A/B；含糊混合向量（A+B）因 margin 不足拒收；陌生声音 C 因低于 min_sim 拒收
    ambiguous = (v_a + v_b) / np.linalg.norm(v_a + v_b)
    matched = voices.match_centroids(
        {"S1": v_a, "S2": v_b, "S3": ambiguous, "S4": v_c},
        voices.load_voices(sdir),
    )
    assert matched["S1"][0] == "犬塚信乃" and matched["S1"][1] > 0.95
    assert matched["S2"][0] == "犬川荘介" and matched["S2"][1] > 0.95
    assert "S3" not in matched and "S4" not in matched


def test_diarize_extract_centroid_and_cross_episode_matching(tmp_path, monkeypatch):
    """验证：
    1) extract_speaker_centroid 自动剔除离群错标样本，算出干净质心；
    2) diarize_segments(..., known_voices=...) 自动将跨集命中角色替换为真名，陌生人保留 S3；
    3) attribute_speakers 在对话摘录中保留已具名主角，协助推断剩余匿名角色。"""
    wav = _write_wav(tmp_path / "vocals.wav", np.zeros(SR * 30, dtype=np.float32))
    v_shino = _unit_vec(11)
    v_sosuke = _unit_vec(22)
    v_stranger = _unit_vec(33)
    rng = np.random.default_rng(99)

    # 1) 质心提取：4 条正常信乃 + 1 条混入的陌生人噪声（应被离群剔除）
    segs_ep1 = [
        {"start": 1.0, "end": 2.5, "speaker": "犬塚信乃"},
        {"start": 3.0, "end": 4.5, "speaker": "犬塚信乃"},
        {"start": 5.0, "end": 6.5, "speaker": "犬塚信乃"},
        {"start": 7.0, "end": 8.5, "speaker": "犬塚信乃"},
        {"start": 9.0, "end": 10.5, "speaker": "犬塚信乃"},
    ]
    seq_ep1 = [v_shino, v_shino, v_shino, v_shino, v_stranger]
    idx1 = {"i": 0}
    monkeypatch.setattr(diarize, "_load_session", lambda c=None: object())
    monkeypatch.setattr(diarize, "_extract_emb", lambda _s, _x: seq_ep1[idx1["i"]] if (idx1.__setitem__("i", idx1["i"] + 1) or True) else None)
    # 用简洁闭包避免索引偏 1
    it1 = iter(seq_ep1)
    monkeypatch.setattr(diarize, "_extract_emb", lambda _s, _x: next(it1))

    ctr, used_n, dur = diarize.extract_speaker_centroid(wav, segs_ep1, "犬塚信乃")
    assert used_n == 4 and dur == pytest.approx(6.0, abs=0.1)
    assert float(np.dot(ctr, v_shino)) > 0.99

    # 2) 第 2 集声纹分离自动命中「犬塚信乃」，保留陌生人 S2
    known = [{"name": "犬塚信乃", "embedding": ctr.tolist(), "samples": 4, "duration": 6.0}]
    segs_ep2 = [
        {"id": "a1", "start": 1.0, "end": 2.5, "text": "荘兄！"},
        {"id": "a2", "start": 3.0, "end": 4.5, "text": "信乃、待って。"},
        {"id": "a3", "start": 5.0, "end": 6.5, "text": "行くぞ！"},
        {"id": "a4", "start": 7.0, "end": 8.5, "text": "落ち着いて。"},
    ]
    truth2 = [v_shino, v_sosuke, v_shino, v_sosuke]
    it2 = iter([(v + rng.normal(0, 0.02, 512).astype(np.float32)) for v in truth2])
    monkeypatch.setattr(diarize, "_extract_emb", lambda _s, _x: (lambda x: x / np.linalg.norm(x))(next(it2)))

    out2 = diarize.diarize_segments(segs_ep2, wav, known_voices=known)
    assert [s["speaker"] for s in out2] == ["犬塚信乃", "S2", "犬塚信乃", "S2"]

    # 3) attribute_speakers 对话摘录应包含已具名的 [犬塚信乃]，仅针对 S2 推断
    seen_prompts = []

    class FakeLLM:
        def chat_json(self, sys, usr):
            seen_prompts.append(usr)
            return {"mapping": {"S2": {"name": "犬川荘介", "confidence": "high", "reason": "与信乃互称"}}}

    mapped = llm_speakers.attribute_speakers(FakeLLM(), out2, context="犬塚信乃与犬川荘介")
    assert len(seen_prompts) == 1 and "[犬塚信乃]" in seen_prompts[0] and "[S2]" in seen_prompts[0]
    assert mapped == {"S2": "犬川荘介"}
    assert [s["speaker"] for s in out2] == ["犬塚信乃", "犬川荘介", "犬塚信乃", "犬川荘介"]


def test_pipeline_passes_series_voices_and_fingerprint(sample, tmp_path, monkeypatch):
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None
    secrets.set("oai", "sk-oai")
    providers = [{"name": "oai", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"}]

    cfg = config.load(None, None, {
        "llm": {"providers": providers, "translate": "oai"},
        "project": {"source": "ja", "series": "八犬传"},
        "ocr": {"enabled": False},
        "asr": {"backend": "api", "separate": "off", "diarize": "auto"},
    })[0]
    # 无声纹库时不应污染指纹
    fp_empty = pipeline.Run(sample, cfg, pipeline.Options(until="asr"))._extra("asr")
    assert fp_empty["diarize"] == ["auto", diarize.DIARIZE_V]
    assert "series_voices" not in fp_empty

    # 录入声纹后指纹带上 series_voices，且 _run_asr 将 known_voices 传给 diarize_segments
    voices.upsert_voice(config.series_dir("八犬传"), "犬塚信乃", _unit_vec(7), samples=5, duration=10.0, source="ep01")
    r = pipeline.Run(sample, cfg, pipeline.Options(until="asr"))
    fp_with = r._extra("asr")
    assert fp_with["diarize"] == ["auto", diarize.DIARIZE_V] and fp_with["series_voices"]

    got_known = []
    monkeypatch.setattr(asr_api, "transcribe", lambda *a, **kw: ([{"id": "a1", "start": 0.5, "end": 2.0, "text": "テスト"}], "ja"))

    def fake_diarize(segs, wav, **kw):
        got_known.append(kw.get("known_voices"))
        return [dict(segs[0], speaker="犬塚信乃")]

    monkeypatch.setattr(diarize, "diarize_segments", fake_diarize)
    r.run()
    assert len(got_known) == 1 and got_known[0][0]["name"] == "犬塚信乃"


# ─────────────────────────── 3. 编辑器说话人编辑/合并/声纹录入 & 作品包 ───────────────────────────


def test_edits_and_rebase_preserve_speaker():
    base_cues = [
        {"id": "q1", "start": 1.0, "end": 2.5, "type": "dialogue", "sources": ["a1"], "onscreen": False,
         "orig": {"lang": "ja", "text": "おはよう"}, "tr": {"zh-Hans": {"text": "早上好"}}, "flags": [], "review": "todo", "speaker": "S1"},
        {"id": "q2", "start": 3.0, "end": 4.5, "type": "dialogue", "sources": ["a2"], "onscreen": False,
         "orig": {"lang": "ja", "text": "こんにちは"}, "tr": {"zh-Hans": {"text": "你好"}}, "flags": [], "review": "todo", "speaker": "S2"},
    ]
    ed = {"cues": {"q1": {"speaker": "犬塚信乃"}, "q2": {"speaker": None}}, "ops": []}
    out = edits.apply(base_cues, ed, "ja")
    assert out[0]["speaker"] == "犬塚信乃" and "speaker" not in out[1]

    # 重译后编号改变（q1 -> q9），rebase 应准确保留说话人修改
    ed_with_anchor = {**ed, "anchors": {"q1": rebase.anchor(base_cues[0]), "q2": rebase.anchor(base_cues[1])}}
    new_cues = [dict(base_cues[0], id="q9"), dict(base_cues[1], id="q10")]
    rebased, moved, lost = rebase.rebase(ed_with_anchor, new_cues)
    assert moved == 2 and not lost and rebased["cues"]["q9"]["speaker"] == "犬塚信乃"


def test_server_speaker_rename_merge_enroll_and_series_bundle(tmp_path, monkeypatch):
    """端到端 FastAPI 测试：
    - 单改 / 批量改名合并 / 撤销（Ctrl+Z）；
    - 一键录入作品声纹库 & 作品声纹列表/改名/删除；
    - .nyaseries.zip 导出与导入（含 voices.json）。"""
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None

    video = tmp_path / "ep01.mp4"
    video.write_bytes(b"fake")
    proj = tmp_path / "ep01.nyasub"
    (proj / "stages").mkdir(parents=True)
    (proj / "media").mkdir(parents=True)
    (proj / "project.toml").write_text('version = 4\n[project]\nsource = "ja"\ntargets = ["zh-Hans"]\nseries = "八犬传"\n', encoding="utf-8")
    _write_wav(proj / "media" / "vocals.wav", np.zeros(SR * 10, dtype=np.float32))
    (proj / "stages" / "probe.json").write_text(json.dumps({"duration": 10.0, "has_audio": True, "video": {"width": 1920, "height": 1080, "aspect": 16 / 9}}), encoding="utf-8")
    tr_cues = [
        {"id": "q1", "start": 1.0, "end": 2.5, "type": "dialogue", "sources": ["a1"], "onscreen": False,
         "orig": {"lang": "ja", "text": "行くぞ"}, "tr": {"zh-Hans": {"text": "走吧"}}, "flags": [], "review": "todo", "speaker": "S1"},
        {"id": "q2", "start": 3.0, "end": 4.5, "type": "dialogue", "sources": ["a2"], "onscreen": False,
         "orig": {"lang": "ja", "text": "待って"}, "tr": {"zh-Hans": {"text": "等等"}}, "flags": [], "review": "todo", "speaker": "S2"},
        {"id": "q3", "start": 5.0, "end": 6.5, "type": "dialogue", "sources": ["a3"], "onscreen": False,
         "orig": {"lang": "ja", "text": "わかった"}, "tr": {"zh-Hans": {"text": "知道了"}}, "flags": [], "review": "todo", "speaker": "S1"},
    ]
    (proj / "stages" / "translate.json").write_text(json.dumps({"cues": tr_cues, "glossary": {"summary": "", "terms": []}}), encoding="utf-8")
    (proj / "stages" / "annotate.json").write_text(json.dumps({"cues": tr_cues, "tokens": {}, "rects": {}}), encoding="utf-8")

    v_shino = _unit_vec(55)
    monkeypatch.setattr(diarize, "_load_session", lambda c=None: object())
    monkeypatch.setattr(diarize, "_extract_emb", lambda _s, _x: v_shino)

    client = TestClient(create_app())
    pid = client.post("/api/projects", json={"path": str(video)}).json()["id"]

    # 1) 批量把全部 S1 改名为「犬塚信乃」并同时录入作品声纹库
    r_ren = client.post(f"/api/projects/{pid}/speakers/rename", json={
        "scope": "all", "old_speaker": "S1", "new_speaker": "犬塚信乃", "enroll_series": True,
    })
    assert r_ren.status_code == 200
    body = r_ren.json()
    assert body["changed"] == 2
    assert body["enrolled"]["series"] == "八犬传" and body["enrolled"]["voice"]["name"] == "犬塚信乃"
    assert body["enrolled"]["voice"]["samples"] == 2

    # 2) 单改 q2 后合并 S2 -> 犬塚信乃
    r_single = client.patch(f"/api/projects/{pid}/cues/q2", json={"speaker": "犬川荘介"})
    assert r_single.status_code == 200 and r_single.json()["cue"]["speaker"] == "犬川荘介"

    # 3) 撤销一步恢复 q2 为 S2
    r_undo = client.post(f"/api/projects/{pid}/edits/undo")
    assert r_undo.status_code == 200
    data_after = client.get(f"/api/projects/{pid}/data").json()
    spks = {c["id"]: c.get("speaker") for c in data_after["cues"]}
    assert spks == {"q1": "犬塚信乃", "q2": "S2", "q3": "犬塚信乃"}

    # 4) 作品声纹管理 CRUD
    r_vs = client.get("/api/series/八犬传/voices")
    assert r_vs.status_code == 200 and [v["name"] for v in r_vs.json()["voices"]] == ["犬塚信乃"]
    r_vren = client.patch("/api/series/八犬传/voices/犬塚信乃", json={"new_name": "信乃"})
    assert r_vren.status_code == 200 and [v["name"] for v in r_vren.json()["voices"]] == ["信乃"]

    # 5) 作品包导出/导入应包含 voices.json
    r_exp = client.get("/api/series/八犬传/export")
    assert r_exp.status_code == 200
    b64 = base64.b64encode(r_exp.content).decode("ascii")
    r_imp = client.post("/api/series/import", json={"data": b64, "name": "八犬传_副本", "mode": "replace"})
    assert r_imp.status_code == 200
    imp_j = r_imp.json()
    assert "voices.json" in imp_j["files"] and imp_j["voices"] == 1
    assert [v["name"] for v in client.get("/api/series/八犬传_副本/voices").json()["voices"]] == ["信乃"]

    # 删除声纹
    r_vdel = client.delete("/api/series/八犬传/voices/信乃")
    assert r_vdel.status_code == 200 and r_vdel.json()["voices"] == []


# ─────────────────────────── 4. 本地 AI 模型统一管理 ───────────────────────────


def test_local_models_status_and_api(tmp_path, monkeypatch):
    monkeypatch.setenv("NYASUB_HOME", str(tmp_path / "home"))
    env._cache = None

    # 伪造已下载的 Kim_Vocal_2 文件，其余 HF 模型用独立空缓存目录（零网络）
    empty_hf = tmp_path / "hf_cache"
    empty_hf.mkdir()
    kim_p = vocals.model_path("kim_vocal_2")
    kim_p.parent.mkdir(parents=True, exist_ok=True)
    kim_p.write_bytes(b"\x00" * 1024)
    monkeypatch.setitem(vocals.MODELS["kim_vocal_2"], "size", 1024)

    items = local_models.status(download_root=str(empty_hf))
    by_id = {m["id"]: m for m in items}
    assert {"qwen3_align", "mms_align", "mel_band_roformer", "kim_vocal_2", "sat_segment", "campp_diarize", "silero_vad"} <= set(by_id)
    assert by_id["silero_vad"]["installed"] is True and by_id["silero_vad"]["bundled"] is True and by_id["silero_vad"]["removable"] is False
    assert by_id["kim_vocal_2"]["installed"] is True and by_id["kim_vocal_2"]["removable"] is True
    assert by_id["campp_diarize"]["installed"] is False

    # FastAPI 接口测试
    client = TestClient(create_app())
    r_get = client.get("/api/models/local")
    assert r_get.status_code == 200 and len(r_get.json()["models"]) >= 7

    # 不可删除随包内置的 silero_vad
    r_del_vad = client.delete("/api/models/local/silero_vad")
    assert r_del_vad.status_code == 400

    # 可清理 kim_vocal_2 缓存
    r_del_kim = client.delete("/api/models/local/kim_vocal_2")
    assert r_del_kim.status_code == 200
    assert not kim_p.exists()

    # 未知模型返回 404
    r_404 = client.post("/api/models/local/nonexistent_model/download")
    assert r_404.status_code == 404


def test_int8_forced_aligners_always_use_cpu_provider(tmp_path, monkeypatch):
    """Qwen3-ForcedAligner (MatMulNBits bits=8) 与 MMS-300M INT8 面向 CPU MLAS 量化，
    即使系统存在 CUDAExecutionProvider 也必须走 CPUExecutionProvider，避免 Windows CUDA EP 原生崩溃。"""
    import onnxruntime as ort
    from nyasub import gpu as gpu_mod
    from nyasub.sources import forced_align, qwen3_align

    monkeypatch.setattr(gpu_mod, "ocr_ready", lambda: True)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])

    seen_providers: list[list[str]] = []

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            seen_providers.append(list(providers or []))

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    # 1) Qwen3-ForcedAligner
    q_dir = tmp_path / "qwen3"
    q_dir.mkdir()
    (q_dir / "forced_aligner.onnx").write_bytes(b"fake")
    (q_dir / "forced_aligner.onnx.data").write_bytes(b"fake")
    (q_dir / "vocab.json").write_text("{}", encoding="utf-8")
    (q_dir / "merges.txt").write_text("", encoding="utf-8")
    (q_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, fname, **kw: str(q_dir / Path(fname).name))
    monkeypatch.setattr(qwen3_align, "_build_tokenizer", lambda v, m: object())
    qwen3_align._SESSION_CACHE.clear()
    qwen3_align._load_model({"download_root": str(q_dir)})
    assert seen_providers[-1] == ["CPUExecutionProvider"]

    # 2) MMS-300M INT8
    m_dir = tmp_path / "mms"
    m_dir.mkdir()
    (m_dir / "vocab.json").write_text('{"<blank>": 0}', encoding="utf-8")
    (m_dir / "model_int8.onnx").write_bytes(b"fake")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, fname, **kw: str(m_dir / Path(fname).name))
    forced_align._SESSION_CACHE.clear()
    forced_align._load_model({"download_root": str(m_dir)})
    assert seen_providers[-1] == ["CPUExecutionProvider"]


def test_diarize_conservative_short_segments_and_solo_threshold(tmp_path, monkeypatch):
    """<0.75s 极短段在低置信度且无紧密邻居时应留空并清掉旧局部 S* 标签，
    高置信度(>=0.50)或紧邻(gap<=0.35s, sim>=0.36)可归并；<2.0s 孤立单句不开新说话人，>=2.0s 孤立长句允许开新编号。"""
    wav = tmp_path / "vocals.wav"
    _write_wav(wav, np.zeros(SR * 30, dtype=np.float32))

    # 构造正交单位向量：vA, vB, vNoise(与 vA 约 0.40 相似度), vSolo1, vSolo2
    vA = np.zeros(512, dtype=np.float32)
    vA[0] = 1.0
    vB = np.zeros(512, dtype=np.float32)
    vB[1] = 1.0
    v_med = 0.40 * vA + float(np.sqrt(1 - 0.40**2)) * (np.eye(512, dtype=np.float32)[2])
    v_med /= np.linalg.norm(v_med)
    v_hi = 0.65 * vA + float(np.sqrt(1 - 0.65**2)) * (np.eye(512, dtype=np.float32)[3])
    v_hi /= np.linalg.norm(v_hi)
    v_solo_short = np.eye(512, dtype=np.float32)[4]
    v_solo_long = np.eye(512, dtype=np.float32)[5]

    segs = [
        # 主角 A（两段 >=0.75s 形成簇 S1）
        {"id": "a1", "start": 1.0, "end": 2.5, "text": "浜路、お前もか", "speaker": "S1"},
        {"id": "a2", "start": 3.0, "end": 4.5, "text": "早く戻ろう", "speaker": "S1"},
        # 主角 B（两段 >=0.75s 形成簇 S2）
        {"id": "a3", "start": 6.0, "end": 7.5, "text": "分かった", "speaker": "S2"},
        {"id": "a4", "start": 8.0, "end": 9.5, "text": "急ごう", "speaker": "S2"},
        # 1) 极短段(0.50s) + 中等相似度(0.40) + 远离邻居(gap=2.0s) + 带旧局部 S2 → 应留空且剥离 S2
        {"id": "a5", "start": 11.5, "end": 12.0, "text": "浜路、", "speaker": "S2"},
        # 2) 极短段(0.50s) + 高相似度(0.65) → 直接归入 A (S1)
        {"id": "a6", "start": 14.0, "end": 14.5, "text": "荘介、", "speaker": "S2"},
        # 3) 极短段(0.50s) + 紧挨 a1 后的主句（gap=0.20s, sim=0.40, 无冲突标签）→ 继承邻居 A (S1)
        {"id": "a7", "start": 16.0, "end": 17.5, "text": "こっちだ", "speaker": "S1"},
        {"id": "a8", "start": 17.7, "end": 18.2, "text": "四白。", "speaker": "S1"},
        # 4) 孤立 1.2s 短喊叫（<2.0s）→ 不应新开 S3，且清掉旧局部 S9
        {"id": "a9", "start": 20.0, "end": 21.2, "text": "うわっ！", "speaker": "S9"},
        # 5) 孤立 2.5s 客串独白（>=2.0s）→ 允许新开 S3
        {"id": "a10", "start": 23.0, "end": 25.5, "text": "この村はもう終わりだ", "speaker": "S8"},
        # 6) 已具名极短段 → 保留角色名不被剥离
        {"id": "a11", "start": 27.0, "end": 27.5, "text": "信乃！", "speaker": "浜路"},
    ]
    embs_seq = iter([vA, vA, vB, vB, v_med, v_hi, vA, v_med, v_solo_short, v_solo_long, v_med])
    monkeypatch.setattr(diarize, "_load_session", lambda c=None: object())
    monkeypatch.setattr(diarize, "_extract_emb", lambda _s, _x: next(embs_seq))

    out = diarize.diarize_segments(segs, wav)
    by_id = {s["id"]: s.get("speaker") for s in out}
    assert by_id["a1"] == by_id["a2"] == by_id["a7"]
    spk_a = by_id["a1"]
    assert by_id["a3"] == by_id["a4"] and by_id["a3"] != spk_a
    # 不确定极短段留空（旧局部 S2 已剥离）
    assert by_id["a5"] is None
    # 高置信度极短段命中 A
    assert by_id["a6"] == spk_a
    # 紧邻耦合极短段命中 A
    assert by_id["a8"] == spk_a
    # <2.0s 孤立短段不开新编号且清掉旧 S9
    assert by_id["a9"] is None
    # >=2.0s 孤立客串保留新编号
    assert by_id["a10"] is not None and by_id["a10"] not in (spk_a, by_id["a3"])
    # 已具名角色保留
    assert by_id["a11"] == "浜路"


def test_asr_speech_primary_prompt_and_merged_speaker_preservation():
    """纯 ASR + 少量画面字 OCR（无 subs）启用语义合屏提示；有 subs 时严格保持旧非合屏规则；
    合并多来源 cue 时保留具名/主导说话人。"""
    from nyasub import lang
    from nyasub.llm import prompts, translate

    asr_plus_ocr = [
        {"id": "a1", "src": "asr", "start": 1.0, "end": 1.6, "text": "浜路、"},
        {"id": "o1", "src": "info", "start": 5.0, "end": 8.0, "text": "第一話"},
    ]
    with_subs = [
        {"id": "c1", "src": "subs", "start": 1.0, "end": 3.0, "text": "こんにちは"},
        {"id": "a1", "src": "asr", "start": 4.0, "end": 5.0, "text": "はい"},
    ]
    assert prompts.is_asr_only(asr_plus_ocr) is False
    assert prompts.is_asr_speech_primary(asr_plus_ocr) is True
    assert prompts.is_asr_speech_primary(with_subs) is False

    ja = lang.get("ja")
    sys_merge = prompts.organize_system(ja, "", merge_asr_speech=True)
    assert "保守合屏" in sys_merge and "纯语音合屏里不要塞“｜”" in sys_merge
    assert "就算连起来是一句话也不要合并" not in sys_merge

    sys_subs = prompts.organize_system(ja, "", merge_asr_speech=False)
    assert "就算连起来是一句话也不要合并" in sys_subs
    assert "保守合屏" not in sys_subs

    # make_cue：1 个具名 + 1 个匿名短段 → 保留具名角色
    cue_named = translate.make_cue(
        [
            {"id": "a1", "src": "asr", "start": 1.0, "end": 1.5, "text": "浜路、", "speaker": "S2"},
            {"id": "a2", "src": "asr", "start": 1.6, "end": 2.4, "text": "荘介、", "speaker": "犬塚信乃"},
            {"id": "a3", "src": "asr", "start": 2.5, "end": 3.0, "text": "四白。"},
        ],
        "浜路、荘介、四白。", "", "zh-Hans", "dialogue", "ja",
    )
    assert cue_named["speaker"] == "犬塚信乃"

    # make_cue：纯匿名说话人按时长 >=60% 保留主导说话人
    cue_dom = translate.make_cue(
        [
            {"id": "a1", "src": "asr", "start": 1.0, "end": 1.4, "text": "あの", "speaker": "S9"},
            {"id": "a2", "src": "asr", "start": 1.5, "end": 3.5, "text": "犬川ですが。", "speaker": "S1"},
        ],
        "あの、犬川ですが。", "", "zh-Hans", "dialogue", "ja",
    )
    assert cue_dom["speaker"] == "S1"

    # merge_cues：第一条无标签、第二条有标签 → 合并后保留第二条标签
    g0 = {"id": "q1", "start": 1.0, "end": 1.5, "type": "dialogue", "sources": ["a1"], "onscreen": False,
          "orig": {"lang": "ja", "text": "荘兄、"}, "flags": []}
    g1 = {"id": "q2", "start": 1.6, "end": 3.0, "type": "dialogue", "sources": ["a2"], "onscreen": False,
          "orig": {"lang": "ja", "text": "教会行ってもいい？"}, "flags": [], "speaker": "健太"}
    assert translate.can_merge([g0, g1]) is True
    merged = translate.merge_cues([g0, g1], "庄哥，能去教堂吗？", "zh-Hans")
    assert merged["speaker"] == "健太"


def test_multimodal_refine_records_window_mm_speaker(tmp_path, monkeypatch):
    """多模态精校应把 speakers 字段和 inserts 单字母 speaker 写入独立字段 mm_speaker（w1:A），不污染 speaker。"""
    from nyasub.sources import asr_refine

    wav = tmp_path / "vocals.wav"
    _write_wav(wav, np.zeros(SR * 12, dtype=np.float32))
    segs = [
        {"id": "a1", "start": 1.0, "end": 2.5, "text": "おはよう", "speaker": "S1"},
        {"id": "a2", "start": 3.0, "end": 3.4, "text": "森？", "speaker": "S2"},
        {"id": "a3", "start": 4.0, "end": 5.5, "text": "いや、違う"},
    ]
    monkeypatch.setattr(
        asr_refine,
        "_call_multimodal_json",
        lambda *a, **kw: {
            "edits": [],
            "inserts": [{"start": "00:07.00", "end": "00:08.50", "text": "待って！", "speaker": "B"}],
            "speakers": {"a1": "A", "a2": "", "a3": "b"},
        },
    )
    monkeypatch.setattr(asr_refine, "_align_recalled_items", lambda *a, **kw: 0)

    ep = {"name": "openrouter", "kind": "openai", "base_url": "https://example.test/v1", "key": "k", "model": "gemini"}
    out = asr_refine.refine_segments_multimodal(segs, wav, ep, "ja")
    by_txt = {s["text"]: s for s in out}
    assert by_txt["おはよう"]["mm_speaker"] == "w1:A" and by_txt["おはよう"]["speaker"] == "S1"
    assert "mm_speaker" not in by_txt["森？"]
    assert by_txt["いや、違う"]["mm_speaker"] == "w1:B" and "speaker" not in by_txt["いや、違う"]
    assert by_txt["待って！"]["mm_speaker"] == "w1:B" and "speaker" not in by_txt["待って！"]


def test_hybrid_mm_speaker_overlap_short_drift_and_lazy_guard(tmp_path, monkeypatch):
    """混合多模态窗内标签 + CAM++ 声纹交叉校验：
    1) 高度重叠双人叠音排除出质心，由多模态窗内标签分别还原为两位真实说话人（不产假 S3）；
    2) <0.28s 与 <0.75s 极短段通过校验后继承同窗角色；
    3) 情绪漂移（余弦 >=0.42）的小簇被同窗多模态标签拉回本尊；
    4) 二次质心合并遵守同窗异标约束（即使声纹余弦 0.60 > 0.56 也不误合）；
    5) 安全防线：大模型懒标把两位完全不同声纹的人标成同字母时，CAM++ 投票 <65% 自动拒绝该组。"""
    wav = tmp_path / "vocals.wav"
    _write_wav(wav, np.zeros(SR * 40, dtype=np.float32))

    # 构造受控单位向量
    e = np.eye(512, dtype=np.float32)
    vA = e[0]
    vB = e[1]
    # vB_close 与 vB 余弦 0.60（正常二次合并 0.56 会合，但同窗异标应阻止合并）
    vC_simB = 0.60 * vB + float(np.sqrt(1 - 0.60**2)) * e[2]
    vC_simB /= np.linalg.norm(vC_simB)
    # 混合叠音向量（既不像 vA 也不像 vB）
    vMix = e[3]
    # 情绪漂移向量：与 vA 余弦 0.48（高于 0.42 修复阈值，低于种子 0.43？设与 e[4] 组合，使种子阶段独立于 vA）
    vA_shout = 0.43 * vA + float(np.sqrt(1 - 0.43**2)) * e[4]
    vA_shout /= np.linalg.norm(vA_shout)
    # 极短段噪声向量
    vNoise = e[5]

    segs = [
        # 角色 A 干净种子（w1:A）
        {"id": "a1", "start": 1.0, "end": 2.5, "text": "A句1", "mm_speaker": "w1:A"},
        {"id": "a2", "start": 3.0, "end": 4.5, "text": "A句2", "mm_speaker": "w1:A"},
        # 角色 B 干净种子（w1:B）
        {"id": "a3", "start": 6.0, "end": 7.5, "text": "B句1", "mm_speaker": "w1:B"},
        {"id": "a4", "start": 8.0, "end": 9.5, "text": "B句2", "mm_speaker": "w1:B"},
        # 角色 C 与 B 声纹余弦 0.60，但同窗 w1 明确异标为 w1:C → 不可与 B 合并！
        {"id": "a5", "start": 11.0, "end": 12.5, "text": "C句1", "mm_speaker": "w1:C"},
        {"id": "a6", "start": 13.0, "end": 14.5, "text": "C句2", "mm_speaker": "w1:C"},
        # 双人 95% 叠音（同一段混合音 vMix），多模态分辨为 A 与 B → 分别还原为 A 和 B
        {"id": "a7", "start": 16.00, "end": 16.90, "text": "まあまあ。", "mm_speaker": "w1:A"},
        {"id": "a8", "start": 16.02, "end": 16.92, "text": "なんだ…", "mm_speaker": "w1:B"},
        # 极短段：0.18s（无法提声纹）与 0.40s（噪声声纹）→ 通过校验组 w1:A 补回 A
        {"id": "a9", "start": 18.00, "end": 18.18, "text": "いや、", "mm_speaker": "w1:A"},
        {"id": "a10", "start": 19.00, "end": 19.40, "text": "浜路、", "mm_speaker": "w1:A"},
        # 情绪激动漂移句（两句喊叫聚成小簇，但与 A 余弦 0.43 >= 0.42 且同标 w1:A）→ 拉回 A
        {"id": "a11", "start": 21.0, "end": 22.5, "text": "いや、俺入ってねえ！", "mm_speaker": "w1:A"},
        {"id": "a12", "start": 23.0, "end": 24.5, "text": "マジだ！", "mm_speaker": "w1:A"},
        # 懒标防线测试（w2:X 强行把 vA 2s 与 vB 2s 标成同一字母 X → 50%/50% < 65% 被拒绝，极短段 a15 不被错贴）
        {"id": "a13", "start": 28.0, "end": 30.0, "text": "w2A长句", "mm_speaker": "w2:X"},
        {"id": "a14", "start": 31.0, "end": 33.0, "text": "w2B长句", "mm_speaker": "w2:X"},
        {"id": "a15", "start": 34.0, "end": 34.4, "text": "w2极短", "mm_speaker": "w2:X"},
    ]
    # 注意 a9 只有 0.18s (<0.28s)，不会调 _extract_emb
    emb_map = {
        "a1": vA, "a2": vA, "a3": vB, "a4": vB, "a5": vC_simB, "a6": vC_simB,
        "a7": vMix, "a8": vMix, "a10": vNoise, "a11": vA_shout, "a12": vA_shout,
        "a13": vA, "a14": vB, "a15": vNoise,
    }
    order_ids = [s["id"] for s in segs if (s["end"] - s["start"]) >= diarize._EMB_MIN_DUR]
    it = iter([emb_map[sid] for sid in order_ids])
    monkeypatch.setattr(diarize, "_load_session", lambda c=None: object())
    monkeypatch.setattr(diarize, "_extract_emb", lambda _s, _x: next(it))

    out = diarize.diarize_segments(segs, wav)
    by_id = {s["id"]: s.get("speaker") for s in out}
    spk_a, spk_b, spk_c = by_id["a1"], by_id["a3"], by_id["a5"]
    assert len({spk_a, spk_b, spk_c}) == 3  # A, B, C 全部独立分开（含余弦 0.60 的 B/C）
    assert by_id["a7"] == spk_a and by_id["a8"] == spk_b  # 双人叠音精准分开还原
    assert by_id["a9"] == spk_a and by_id["a10"] == spk_a  # 0.18s 与 0.40s 极短段精准补位
    assert by_id["a11"] == spk_a and by_id["a12"] == spk_a  # 情绪漂移小簇拉回 A
    assert by_id["a13"] == spk_a and by_id["a14"] == spk_b  # 懒标组不破坏清晰长句声纹
    assert by_id["a15"] is None  # 被拒绝的懒标组不给极短段乱贴标签


