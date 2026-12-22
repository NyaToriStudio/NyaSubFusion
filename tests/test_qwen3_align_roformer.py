"""阶段 1 测试：Qwen3-ForcedAligner-0.6B（log-mel / 有序 DP 解码 / 亚 80ms 精修 / 引擎分派 / 混合补漏）
与 Mel-Band RoFormer ONNX 流式 COLA 重叠相加人声分离、配置指纹与前端构建兼容性。"""
import subprocess
import wave

import numpy as np
import pytest

from nyasub.core import config, pipeline
from nyasub.sources import asr_api, forced_align, qwen3_align, vocals


# ---------------- Qwen3-ForcedAligner 特征与长度公式 ----------------


def test_qwen3_log_mel_and_feat_output_len():
    # 与 valoomba export_metadata.json 里的上游数值逐项一致
    assert qwen3_align.feat_output_len(100) == 13
    assert qwen3_align.feat_output_len(101) == 14
    assert qwen3_align.feat_output_len(99) == 13
    assert qwen3_align.feat_output_len(2000) == 260

    t = np.arange(16000, dtype=np.float32) / 16000.0
    sig = 0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    mel = qwen3_align.extract_log_mel(sig)
    assert mel.shape == (128, 100)
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()
    # Whisper log-mel 归一化范围：max 附近不超过 2.0，最小不超过 max - 2.0（因为 log10 截断 8.0 再除 4.0）
    assert float(mel.max() - mel.min()) <= 2.0 + 1e-4

    mel20 = qwen3_align.extract_log_mel(np.zeros(320000, dtype=np.float32))
    assert mel20.shape == (128, 2000)


def test_qwen3_segment_units_multilingual():
    ja_units = qwen3_align.segment_units("♪ おはよう（笑）信乃！", "ja")
    assert "信乃" in "".join(ja_units)
    assert "笑" not in "".join(ja_units)
    assert all("♪" not in u and "！" not in u for u in ja_units)

    zh_units = qwen3_align.segment_units("甚至出现AI交易。", "zh")
    assert zh_units == ["甚", "至", "出", "现", "AI", "交", "易"]

    en_units = qwen3_align.segment_units("Don't stop, go!", "en")
    assert en_units == ["Don't", "stop", "go"]


# ---------------- 单调有序 DP 解码与亚 80ms 精修 ----------------


def test_decode_ordered_timestamps_fixes_inversion_and_zero_length():
    # 3 个词 = 6 个时间戳位置，音频长 4.0s（51 个 80ms 槽位）
    V = 60
    logits = np.full((6, V), -12.0, dtype=np.float32)
    # 词 0：真位置在槽位 5..9（0.40s..0.72s），其中终点在 9 有主峰、10 有次峰（亚 80ms 应略高于 0.72）
    logits[0, 5] = 4.0
    logits[1, 9] = 4.0
    logits[1, 10] = 3.0
    # 词 1：故意制造一个 argmax 倒退噪声（在槽 3 打 4.0，真位置槽 12..16 打 3.5）
    # 以及在槽 12 制造起点=终点的局部诱惑，验证有序 DP 能保序并给出非零时长
    logits[2, 3] = 4.0
    logits[2, 12] = 3.5
    logits[3, 12] = 2.0
    logits[3, 16] = 3.6
    # 词 2：真位置槽 25..30
    logits[4, 25] = 5.0
    logits[5, 30] = 5.0

    res = qwen3_align.decode_ordered_timestamps(logits, audio_dur=4.0)
    assert len(res) == 3
    # 全局单调且无零时长坍缩
    for i, (s, e, conf) in enumerate(res):
        assert 0.0 <= s < e <= 4.0
        assert 0.0 <= conf <= 1.0
        if i > 0:
            assert s >= res[i - 1][1]
    # 词 0 起点 ~0.40s，终点受 9/10 双峰亚 80ms 精修落在 (0.72, 0.78)
    assert abs(res[0][0] - 0.40) < 0.04
    assert 0.72 < res[0][1] < 0.78
    # 词 1 不受槽 3 倒退干扰，落到 ~0.96s..1.28s
    assert 0.90 <= res[1][0] <= 1.02
    assert 1.22 <= res[1][1] <= 1.34
    # 词 2 落到 ~2.00s..2.40s
    assert abs(res[2][0] - 2.00) < 0.04
    assert abs(res[2][1] - 2.40) < 0.04


def test_decode_ordered_low_conf_not_dragged_by_long_silence():
    # 音频 100s（1251 槽），真正说话在 50.0s（槽 625..630），起点概率较平坦（峰值 ~0.35 < 0.6）
    # 验证长静音底噪不会把起点往 0s 方向拽飞
    V = 1300
    logits = np.full((2, V), -10.0, dtype=np.float32)
    logits[0, 624:627] = 1.0   # 3 格平峰，中心 625（50.0s），peak_p ≈ 0.33
    logits[1, 630] = 5.0       # 终点明确在 630（50.4s）

    res = qwen3_align.decode_ordered_timestamps(logits, audio_dur=100.0)
    assert len(res) == 1
    s, e, _ = res[0]
    assert 49.8 <= s <= 50.2
    assert 50.3 <= e <= 50.5


# ---------------- 引擎分派、回退与整段端到端 Mock 对齐 ----------------


class _FakeEnc:
    def __init__(self, ids):
        self.ids = ids


class _FakeTok:
    def encode(self, text, add_special_tokens=False):
        return _FakeEnc([100 + (ord(ch) % 50) for ch in text])


class _FakeQwenSession:
    def __init__(self, target_slots):
        self.target_slots = target_slots
        self.calls = 0

    def run(self, _, feeds):
        self.calls += 1
        ids = feeds["input_ids"][0]
        seq_len = len(ids)
        logits = np.full((1, seq_len, 500), -10.0, dtype=np.float32)
        ts_pos = np.nonzero(ids == qwen3_align.TIMESTAMP_ID)[0]
        for k, pos in enumerate(ts_pos):
            slot = self.target_slots[min(k, len(self.target_slots) - 1)]
            logits[0, pos, slot] = 6.0
        return [logits]


def _write_test_wav(path, dur_s=10.0, voiced_spans=((1.0, 2.5), (5.0, 7.0))):
    sr = 16000
    n = int(sr * dur_s)
    x = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    for a, b in voiced_spans:
        i, j = int(a * sr), int(b * sr)
        x[i:j] = 0.25 * np.sin(2 * np.pi * 440.0 * t[i:j])
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_forced_align_dispatches_qwen3_and_populates_words(tmp_path, monkeypatch):
    wav = tmp_path / "v.wav"
    _write_test_wav(wav, dur_s=10.0, voiced_spans=((1.2, 2.0), (5.2, 6.4)))

    # 2 句中文：共 4 个字 → 8 个 timestamp 槽位（1.20s=15, 1.60s=20, 1.60s=20, 2.00s=25; 5.20s=65, 5.80s=72, 5.80s=72, 6.40s=80）
    fake_sess = _FakeQwenSession([15, 20, 20, 25, 65, 72, 72, 80])
    monkeypatch.setattr(qwen3_align, "_load_model", lambda c=None: (fake_sess, _FakeTok(), qwen3_align.TIMESTAMP_ID, 0.08))

    segs = [
        {"id": "a1", "start": 3.0, "end": 4.0, "text": "你好", "words": [], "timing": "segment", "_chunk": 0},
        {"id": "a2", "start": 8.0, "end": 9.0, "text": "世界", "words": [], "timing": "segment", "_chunk": 0},
    ]
    out = forced_align.align_segments(segs, wav, language="zh", c={"align_engine": "auto"}, chunk_spans=[(0.0, 10.0)])
    assert fake_sess.calls == 1
    assert out[0]["timing"] == "aligned" and out[1]["timing"] == "aligned"
    assert abs(out[0]["start"] - 1.2) < 0.06 and abs(out[0]["end"] - 2.0) < 0.06
    assert abs(out[1]["start"] - 5.2) < 0.06 and abs(out[1]["end"] - 6.4) < 0.06
    assert [w["w"] for w in out[0]["words"]] == ["你", "好"]
    assert [w["w"] for w in out[1]["words"]] == ["世", "界"]
    assert "_chunk" not in out[0]


def test_resolve_engine_and_auto_fallback_to_mms(tmp_path, monkeypatch):
    assert forced_align.resolve_engine({"align_engine": "auto"}, "ja") == "qwen3"
    assert forced_align.resolve_engine({"align_engine": "auto"}, "zh-Hans") == "qwen3"
    assert forced_align.resolve_engine({"align_engine": "auto"}, "th") == "mms"  # 泰语不在 Qwen3 11 语种内 → 回退 MMS
    assert forced_align.resolve_engine({"align_engine": "mms"}, "ja") == "mms"
    assert forced_align.resolve_engine({"align_engine": "qwen3"}, "th") == "qwen3"

    # auto 模式下若 Qwen3 加载异常，自动回退到 MMS；显式选 qwen3 则如实报错
    mms_called = []
    monkeypatch.setattr(qwen3_align, "align_segments", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(forced_align, "_align_segments_mms", lambda segs, *a, **k: (mms_called.append(True) or segs))
    segs = [{"id": "a1", "start": 1.0, "end": 2.0, "text": "テスト"}]
    forced_align.align_segments(segs, tmp_path / "x.wav", language="ja", c={"align_engine": "auto"})
    assert mms_called == [True]
    with pytest.raises(RuntimeError, match="boom"):
        forced_align.align_segments(segs, tmp_path / "x.wav", language="ja", c={"align_engine": "qwen3"})


# ---------------- 混合对时补漏（借转写时间 + 漏句局部强制对齐） ----------------


def test_fallback_align_unaligned_bounds_drifted_middle_segment(tmp_path, monkeypatch):
    wav = tmp_path / "v.wav"
    _write_test_wav(wav, dur_s=30.0)

    captured = []

    def fake_align_subset(sub, wav_path, language="", c=None, offset=0.0, min_start_s=None, max_end_s=None, strict_bounds=False):
        captured.append((len(sub), min_start_s, max_end_s, strict_bounds))
        sub[0]["start"] = 12.0
        sub[0]["end"] = 13.5
        sub[0]["timing"] = "aligned"
        return 1

    monkeypatch.setattr(forced_align, "align_subset", fake_align_subset)
    segs = [
        {"id": "a1", "start": 5.0, "end": 10.0, "text": "前句", "timing": "aligned", "words": []},
        {"id": "a2", "start": 22.0, "end": 24.0, "text": "いやあああ！", "timing": "segment", "words": []},  # 漂移且转写漏听
        {"id": "a3", "start": 16.0, "end": 18.0, "text": "后句", "timing": "aligned", "words": []},
    ]
    out = asr_api.fallback_align_unaligned(segs, wav, language="ja", c={"align_engine": "qwen3"}, total_dur=30.0)
    assert captured == [(1, 10.0, 16.0, True)]
    assert out[1]["timing"] == "aligned" and out[1]["start"] == 12.0 and out[1]["end"] == 13.5


# ---------------- Mel-Band RoFormer 流式 COLA 重叠相加 ----------------


class _IdentityRoFormer:
    def __init__(self, *a, **k):
        pass

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        class _Inp:
            name = "mix"
        return [_Inp()]

    def run(self, _, feeds):
        x = feeds["mix"]  # [1, 2, chunk]
        # 输出 [1, 2(vocals, other), 2(ch), chunk]，把原信号原样当人声返回
        zeros = np.zeros_like(x)
        return [np.stack([x, zeros], axis=1)]


@pytest.mark.parametrize("dur", [3.0, 8.0, 13.0])
def test_roformer_streams_without_seams_or_edge_attenuation(tmp_path, monkeypatch, dur):
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "InferenceSession", _IdentityRoFormer)
    fake_onnx = tmp_path / "Mel_Band_RoFormer.onnx"
    fake_onnx.write_bytes(b"x")
    monkeypatch.setattr(vocals, "ensure_model", lambda *a, **k: fake_onnx)

    src = tmp_path / f"in_{dur}.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=880:duration={dur}:sample_rate=44100",
         "-ac", "2", str(src)],
        check=True,
    )
    out = tmp_path / f"vocals_{dur}.wav"
    on_gpu, _ = vocals.separate(src, out, dur, gpu=False, model_id="mel_band_roformer")
    assert not on_gpu
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels()) == (16000, 1)
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    assert abs(len(data) / 16000.0 - dur) < 0.05
    # 每 0.25s 区间（含开头和接缝 6s / 8s）音量完全平稳，无首尾衰减或接缝跳变
    rms = [float(np.sqrt(np.mean(data[i:i + 4000] ** 2))) for i in range(0, len(data) - 4000, 4000)]
    assert min(rms) > 0.92 * max(rms) and max(rms) > 0.05


def test_roformer_disables_ort_mem_pattern(monkeypatch):
    import onnxruntime

    from nyasub import gpu as gpu_mod

    seen = []

    class _CapSess:
        def __init__(self, path, providers=None, sess_options=None):
            seen.append((providers, sess_options))

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            class _Inp:
                name = "mix"
            return [_Inp()]

    monkeypatch.setattr(gpu_mod, "ocr_ready", lambda: True)
    monkeypatch.setattr(onnxruntime, "InferenceSession", _CapSess)
    rf = vocals._RoFormer("Mel_Band_RoFormer.onnx", gpu=True)
    assert rf.backend == "CUDA" and rf.on_gpu is True
    assert len(seen) == 1
    providers, so = seen[0]
    assert isinstance(providers[0], tuple) and providers[0][0] == "CUDAExecutionProvider"
    assert so is not None and so.enable_mem_pattern is False


def test_roformer_spec_uses_fused_fp16_with_mirror_and_github_fallback():
    spec = vocals.model_spec("mel_band_roformer")
    assert spec["size"] == 494813618
    assert spec["hf_repo"] == "nyatori/mel-band-roformer-vocals-onnx"
    assert spec["hf_file"] == "melband_roformer_vocals_fp16_fused.onnx"
    urls = vocals._candidate_urls(spec, hf_endpoint="https://custom-hf.example/")
    assert urls[0] == "https://custom-hf.example/nyatori/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals_fp16_fused.onnx"
    assert any("hf-mirror.com" in u for u in urls)
    assert any("huggingface.co" in u for u in urls)
    assert any("github.com/NyaToriStudio/NyaSubFusion/releases/download/models-v1/" in u for u in urls)


# ---------------- 配置指纹兼容性与切换生效 ----------------


def test_stage1_fingerprints_preserve_legacy_and_track_switches(sample):
    # 默认 kim_vocal_2 保持与历史指纹一致
    r_def = pipeline.Run(sample, config.load(None, None, {"asr": {"separate": "on"}})[0], pipeline.Options())
    assert r_def._extra("asr") == {"vocals": "Kim_Vocal_2", "fill_gaps": 1, "v": 2}

    # 切到 mel_band_roformer 改变指纹
    r_rf = pipeline.Run(sample, config.load(None, None, {"asr": {"separate": "on", "separate_model": "mel_band_roformer"}})[0], pipeline.Options())
    assert r_rf._extra("asr")["vocals"] == "Mel_Band_RoFormer"

    # forced_align 切换 qwen3 / mms 改变指纹（可零成本复用 Gemini 缓存同片对照）
    base = {"project": {"source": "ja"}, "ocr": {"enabled": False},
            "asr": {"backend": "api", "separate": "off", "api_kind": "gemini", "api_timing_provider": "forced_align"}}
    r_q3 = pipeline.Run(sample, config.load(None, None, {**base, "asr": {**base["asr"], "align_engine": "qwen3"}})[0], pipeline.Options())
    r_mms = pipeline.Run(sample, config.load(None, None, {**base, "asr": {**base["asr"], "align_engine": "mms"}})[0], pipeline.Options())
    assert r_q3._extra("asr")["api"]["timing"] != r_mms._extra("asr")["api"]["timing"]

    # align_fallback=False 时保持与旧 MAI 指纹完全一致；开启时进入指纹
    base_mai = {"project": {"source": "ja"}, "ocr": {"enabled": False},
                "asr": {"backend": "api", "separate": "off", "api_kind": "gemini", "api_timing_model": "microsoft/mai-transcribe-2"}}
    r_off = pipeline.Run(sample, config.load(None, None, base_mai)[0], pipeline.Options())
    r_on = pipeline.Run(sample, config.load(None, None, {**base_mai, "asr": {**base_mai["asr"], "align_fallback": True}})[0], pipeline.Options())
    assert r_off._extra("asr")["api"]["timing"] == ["microsoft/mai-transcribe-2", asr_api.ALIGN_V]
    assert r_on._extra("asr")["api"]["timing"] == ["microsoft/mai-transcribe-2", asr_api.ALIGN_V, "fallback", "auto", forced_align.FORCED_ALIGN_V]


# ---------------- 阶段 1 加固：紧窗二修、低置信回退 MMS-CTC 与日语读音对齐 ----------------


def test_qwen3_local_tight_window_repairs_silence_stretch(tmp_path, monkeypatch):
    """大窗中因 30s 长静音导致句首词往前粘连（单字超长/词间大空洞），
    Pass 2A 自动围绕高置信尾词切局部小窗重跑 Qwen3 并恢复精准时间且保留逐词时间。"""
    wav = tmp_path / "gap.wav"
    _write_test_wav(wav, dur_s=50.0, voiced_spans=((1.0, 3.0), (42.0, 45.0)))

    call_durs: list[float] = []

    def fake_align_window(samples, units, sess, tokenizer, ts_id=qwen3_align.TIMESTAMP_ID, slot_sec=0.08):
        dur = len(samples) / 16000.0
        call_durs.append(dur)
        if dur > 30.0:
            # 第一遍 50s 大窗：第 0 句正常 [1.0..2.6]；第 1 句句首词「世」粘连到 4.0s，尾词「界」高置信在 43.0..44.0s
            return [
                (1.0, 1.8, 0.90), (1.8, 2.6, 0.90),
                (4.0, 4.4, 0.10), (43.0, 44.0, 0.92),
            ]
        # 第二遍紧窗（约 12~16s）：音频切片从 ~35s 开始，第 1 句两个词干净对齐在切片末尾前 ~1.5s
        offset_end = max(2.0, dur - 2.0)
        return [(offset_end - 1.2, offset_end - 0.6, 0.88), (offset_end - 0.6, offset_end, 0.91)]

    monkeypatch.setattr(qwen3_align, "_load_model", lambda c=None: (object(), _FakeTok(), qwen3_align.TIMESTAMP_ID, 0.08))
    monkeypatch.setattr(qwen3_align, "align_window_samples", fake_align_window)

    segs = [
        {"id": "a1", "start": 1.0, "end": 3.0, "text": "你好", "words": [], "timing": "segment", "_chunk": 0},
        {"id": "a2", "start": 40.0, "end": 44.0, "text": "世界", "words": [], "timing": "segment", "_chunk": 0},
    ]
    out = forced_align.align_segments(segs, wav, language="zh", c={"align_engine": "qwen3"}, chunk_spans=[(0.0, 50.0)])
    assert len(call_durs) == 2 and call_durs[0] > 45.0 and call_durs[1] < 20.0
    assert out[1]["timing"] == "aligned"
    assert out[1]["start"] > 35.0 and out[1]["end"] - out[1]["start"] < 3.0
    assert out[1]["align_conf"] > 0.8
    assert [w["w"] for w in out[1]["words"]] == ["世", "界"]


def test_qwen3_auto_falls_back_low_conf_run_to_mms_ctc(tmp_path, monkeypatch):
    """auto 模式下二修后仍低置信的歌曲/哭喊段自动回退 MMS-CTC；显式 qwen3 模式不触发 MMS。"""
    wav = tmp_path / "song.wav"
    _write_test_wav(wav, dur_s=30.0, voiced_spans=((1.0, 3.0), (11.0, 18.0), (24.0, 26.0)))

    def fake_align_window(samples, units, sess, tokenizer, ts_id=qwen3_align.TIMESTAMP_ID, slot_sec=0.08):
        if len(units) == 6:
            # 3 句各 2 字：中间句坍缩（conf=0.02）
            return [
                (1.0, 2.0, 0.90), (2.0, 3.0, 0.90),
                (4.0, 4.5, 0.02), (4.5, 5.0, 0.02),
                (24.0, 25.0, 0.90), (25.0, 26.0, 0.90),
            ]
        # 紧窗二修后仍低置信（模拟慢唱/哭喊）
        return [(1.0, 1.5, 0.03), (1.5, 2.0, 0.03)]

    mms_calls: list[tuple[float, float, bool]] = []

    def fake_mms_subset(items, wav_path, language="", c=None, offset=0.0,
                        min_start_s=None, max_end_s=None, strict_bounds=False, refine=True):
        mms_calls.append((min_start_s, max_end_s, strict_bounds))
        items[0]["start"] = 11.0
        items[0]["end"] = 18.0
        items[0]["timing"] = "aligned"
        return 1

    monkeypatch.setattr(qwen3_align, "_load_model", lambda c=None: (object(), _FakeTok(), qwen3_align.TIMESTAMP_ID, 0.08))
    monkeypatch.setattr(qwen3_align, "align_window_samples", fake_align_window)
    monkeypatch.setattr(forced_align, "_align_subset_mms", fake_mms_subset)

    base_segs = [
        {"id": "a1", "start": 1.0, "end": 3.0, "text": "前句", "words": [], "timing": "segment", "_chunk": 0},
        {"id": "a2", "start": 12.0, "end": 18.0, "text": "长唱", "words": [], "timing": "segment", "_chunk": 0},
        {"id": "a3", "start": 24.0, "end": 26.0, "text": "后句", "words": [], "timing": "segment", "_chunk": 0},
    ]

    # auto 模式：中间低置信段局部回退 MMS-CTC，且锚点边界严格夹在 [3.0, 24.0]
    out_auto = forced_align.align_segments([dict(s) for s in base_segs], wav, language="zh",
                                           c={"align_engine": "auto"}, chunk_spans=[(0.0, 30.0)])
    assert len(mms_calls) == 1
    assert mms_calls[0][0] == pytest.approx(3.0, abs=0.1)
    assert mms_calls[0][1] == pytest.approx(24.0, abs=0.1)
    assert mms_calls[0][2] is True
    assert out_auto[1]["start"] == pytest.approx(11.0, abs=0.2) and out_auto[1]["end"] == pytest.approx(18.0, abs=0.2)
    assert out_auto[1]["words"] == [] and "align_conf" not in out_auto[1]
    assert len(out_auto[0]["words"]) == 2 and len(out_auto[2]["words"]) == 2  # 健康句仍保留 Qwen3 逐词时间

    # 显式 qwen3 模式：不调用 MMS
    mms_calls.clear()
    forced_align.align_segments([dict(s) for s in base_segs], wav, language="zh",
                                c={"align_engine": "qwen3"}, chunk_spans=[(0.0, 30.0)])
    assert mms_calls == []


def test_align_to_reference_japanese_phonetic_fallback_avoids_duplicate():
    """日语同音异写人名（信乃↔シノ/志ノ、浜路↔ハマジ）经读音回退正确对准时间，且不被重复召回。"""
    def _mk_ref(items):
        out = []
        for k, (t0, txt, step) in enumerate(items):
            ws, t = [], t0
            for ch in txt:
                ws.append({"w": ch, "s": round(t, 3), "e": round(t + step, 3)})
                t += step
            out.append({"id": f"m{k + 1}", "start": t0, "end": round(t, 3), "text": txt, "words": ws})
        return out

    ref = _mk_ref([
        (10.0, "何、その格好？", 0.15),
        (15.0, "志ノ！", 0.15),
        (20.0, "おい、シノ！", 0.15),
        (25.0, "シノ。", 0.15),
        (28.0, "ハマジはどこだ？", 0.15),
    ])
    gem = [
        {"id": "a1", "start": 10.2, "end": 11.2, "text": "何、その格好？", "words": [], "timing": "segment"},
        {"id": "a2", "start": 14.5, "end": 15.2, "text": "信乃？", "words": [], "timing": "segment"},
        {"id": "a3", "start": 19.8, "end": 21.0, "text": "おい！信乃！", "words": [], "timing": "segment"},
        {"id": "a4", "start": 24.5, "end": 25.3, "text": "信乃。", "words": [], "timing": "segment"},
        {"id": "a5", "start": 28.1, "end": 29.4, "text": "浜路はどこだ？", "words": [], "timing": "segment"},
    ]
    out = asr_api.align_to_reference(gem, ref)
    assert len(out) == 5  # 不出现重复召回的「志ノ！」「シノ。」
    assert all(s["timing"] == "aligned" for s in out)
    assert out[1]["text"] == "信乃？" and out[1]["start"] == pytest.approx(15.0, abs=0.05)
    assert out[3]["text"] == "信乃。" and out[3]["start"] == pytest.approx(25.0, abs=0.05)


def test_stitch_dedups_cross_chunk_cut_overlap_variants():
    """切口处两块重叠把同一句话听成近似异写（「そっかよ。」vs「またそれかよ！」）时去重留更完整那句；
    同块内两条不同对白绝不误删。"""
    p0 = [{"start": 500.18, "end": 501.23, "text": "またそれかよ！", "words": [], "timing": "segment"}]
    p1 = [{"start": 499.50, "end": 501.38, "text": "そっかよ。", "words": [], "timing": "segment"},
          {"start": 503.40, "end": 504.20, "text": "何これ？", "words": [], "timing": "segment"}]
    out = asr_api.stitch([(325.0, 500.23, p0), (500.23, 671.0, p1)])
    assert [s["text"] for s in out] == ["またそれかよ！", "何これ？"]

    # 同一块内两条完全不同的句子即便时间靠得很近也不误删
    same_chunk = [
        {"start": 500.0, "end": 501.0, "text": "そっかよ。", "words": [], "timing": "segment"},
        {"start": 500.2, "end": 501.1, "text": "またそれかよ！", "words": [], "timing": "segment"},
    ]
    out2 = asr_api.stitch([(0.0, 500.23, []), (500.23, 671.0, same_chunk)])
    assert len(out2) == 2


def test_qwen3_split_large_window_splits_oversized_chunk_with_drift_guard():
    """超过 MAX_WINDOW_S（180s）的超长块在自然停顿/中段安全拆成子窗，且保留充足漂移护栏。"""
    segs = [{"start": i * 5.0, "end": i * 5.0 + 3.0, "text": "テスト文"} for i in range(44)]  # 0..218s
    uc = {i: 4 for i in range(len(segs))}
    wins = qwen3_align._split_large_window(0.0, 225.0, list(range(len(segs))), segs, uc, 0.0)
    assert len(wins) >= 2
    assert sum(len(g) for _, _, g in wins) == len(segs)
    assert all((hi - lo) <= qwen3_align.MAX_WINDOW_S + 20.1 for lo, hi, _ in wins)
    # 相邻子窗存在漂移护栏重叠（前窗末尾留出护栏、后窗起点也留护栏）
    assert wins[0][1] > wins[1][0]


# ---------------- Apple Silicon MLX Mel-Band RoFormer 引擎与分派 ----------------


def test_roformer_mlx_mel_band_ranges_and_dispatch(tmp_path, monkeypatch):
    from nyasub.sources import roformer_mlx

    # 验证 60 Mel 频带划分与 KimberleyJSN/melbandroformer 1979 频点总宽完全一致
    ranges, counts = roformer_mlx.mel_band_ranges(sample_rate=44100, n_fft=2048, num_bands=60)
    assert len(ranges) == 60
    assert ranges[0][0] == 0 and ranges[-1][1] == 1025
    assert sum(b - a for a, b in ranges) == 1979
    assert counts.shape == (1025,) and float(counts.min()) >= 1.0

    # 验证 gpu=True 且 MLX 可用时，vocals.separate 直接走 RoFormerMlx（不下载 953 MB ONNX）
    called = {"mlx": 0, "onnx_dl": 0}

    class _FakeMlxRunner:
        def __init__(self, spec=None, hf_endpoint=""):
            called["mlx"] += 1
            self.chunk = 352800
            self.fade = 88200
            self.hop = self.chunk - self.fade
            self.on_gpu = True
            self.backend = "MLX"
            t = np.linspace(0.0, 0.5 * np.pi, self.fade, endpoint=False, dtype=np.float32)
            self.fade_in = np.sin(t) ** 2
            self.fade_out = np.cos(t) ** 2

        def window(self, is_first, is_last):
            w = np.ones(self.chunk, dtype=np.float32)
            if not is_first:
                w[:self.fade] = self.fade_in
            if not is_last:
                w[self.chunk - self.fade:] = self.fade_out
            return w

        def run(self, x):
            return x.astype(np.float32, copy=False)

    monkeypatch.setattr(roformer_mlx, "available", lambda: True)
    monkeypatch.setattr(roformer_mlx, "RoFormerMlx", _FakeMlxRunner)
    monkeypatch.setattr(vocals, "ensure_model", lambda *a, **k: called.__setitem__("onnx_dl", called["onnx_dl"] + 1))

    src = tmp_path / "mlx_in.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0:sample_rate=44100",
         "-ac", "2", str(src)],
        check=True,
    )
    out = tmp_path / "mlx_out.wav"
    on_gpu, _ = vocals.separate(src, out, 2.0, gpu=True, model_id="mel_band_roformer")
    assert on_gpu is True
    assert called == {"mlx": 1, "onnx_dl": 0}
    assert out.exists() and out.stat().st_size > 1000

    # 若 MLX 初始化抛异常，自动回退 ONNX _RoFormer 而不崩溃
    import onnxruntime

    monkeypatch.setattr(roformer_mlx, "RoFormerMlx", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mlx boom")))
    monkeypatch.setattr(onnxruntime, "InferenceSession", _IdentityRoFormer)
    fake_onnx = tmp_path / "Mel_Band_RoFormer.onnx"
    fake_onnx.write_bytes(b"x")
    monkeypatch.setattr(vocals, "ensure_model", lambda *a, **k: fake_onnx)
    out2 = tmp_path / "mlx_fallback.wav"
    on_gpu2, _ = vocals.separate(src, out2, 2.0, gpu=True, model_id="mel_band_roformer")
    assert on_gpu2 is False  # _IdentityRoFormer reports CPUExecutionProvider
    assert out2.exists() and out2.stat().st_size > 1000
