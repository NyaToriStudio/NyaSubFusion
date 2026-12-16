"""第三阶段：人声能量空窗漏句自动召回 + 多模态大模型（Gemini 等）锚点联合精校。

两种机制完全解耦、可由用户独立开关或组合串联，且同时兼容所有主识别引擎（MAI-2.5 / Scribe / MOSS / Gemini / 本机 Whisper）
以及所有支持音频的多模态接口（OpenAI 兼容接口如 OpenRouter / Google AI Studio，以及本机 Antigravity CLI）：

1. 多模态锚点精校（refine_segments_multimodal）：
   - 将主识别引擎产出的精确时间轴字幕按 ~65s 窗口打包，附带对应原声（及可选画面参考拼图）、节目资料与人工术语表；
   - 让多模态大模型对照原声输出紧凑 JSON 补丁（edits / inserts），仅修正错字/专名/幻觉与窗口内漏句；
   - 保留原有毫秒级物理时间轴，不产生多模态长段漂移，且通过音频 token 校验防止中转站静默丢音频。

2. 人声能量空窗漏句召回（detect_vocal_gaps + recall_vocal_gaps）：
   - 纯 NumPy 在人声轨（或原声轨）做 50ms STFT 语音带（180–4000 Hz）能量与频谱占比分析，按本集真实人声中位响度自适应定阈；
   - 定位未被现有字幕覆盖的哭喊、低语、呼喊、叠声与歌曲能量空窗，合并邻近空窗为紧凑切片；
   - 带前后邻句只读上下文送多模态补听，经严格去重 + 本机 ONNX 强制对齐（Qwen3/MMS）与人声包络卡准时间戳后回填。
"""
from __future__ import annotations

import base64
import hashlib
import re
import tempfile
import threading
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from ..env import Cancelled, check_cancel, log, progress
from ..textutil import fmt_time
from . import asr_api

REFINE_V = 2
RECALL_V = 1

# 锚点精校分窗参数
REFINE_MAX_SECONDS = 65.0
REFINE_MAX_ITEMS = 25
REFINE_MAX_GAP = 10.0
REFINE_PAD = 0.6

# 空窗召回参数
GAP_HOP = 0.05               # 50ms 帧移（20 Hz）
GAP_SPEECH_LO = 180.0        # 人声/歌声主频带下限（Hz，排除鼓点与低频轰鸣）
GAP_SPEECH_HI = 4000.0       # 人声/歌声主频带上限（Hz，排除镲片与高频嘶声）
GAP_SPEECH_RATIO = 0.48      # 语音带能量占总能量比例门槛
GAP_GUARD_PAD = 0.25         # 现有字幕前后保护边（秒），避免把已转写句尾混响当成漏句
GAP_BRIDGE_FRAMES = 9        # 同一漏句内部允许桥接的短暂停顿（0.45s）
GAP_MERGE_SEC = 3.8          # 邻近未覆盖空窗合并为一个召回切片的最大间距（秒）
GAP_MAX_WIN_SEC = 25.0       # 单个召回切片上限（秒）
GAP_CLIP_PAD = 0.6           # 召回切片前后上下文留白（秒）
GAP_MAX_WINDOWS = 24         # 单集最大召回切片数（防止底噪/识别失败导致费用失控）
GAP_MAX_TOTAL_RATIO = 0.25   # 单集召回总时长占全片比例上限

REFINE_SYSTEM = """你在做影视剧/动画的高精度多模态语音字幕精校。
你会收到一段原声音频（可能附带几张参考画面拼图），以及这段时间里由专业语音转写引擎已经对齐好时间轴的参考字幕（带条目编号、相对本段开头的起止时间和可选说话人编号）。

你的核心原则：
1. 参考字幕的时间轴已经非常精准，绝大多数句子文字也基本正确。你**只输出确实需要修改、删除或补充的条目**，完全正确或仅有轻微标点差异的句子不要出现在 edits 中。
2. 逐条对照原声听写，重点修正：
   - 专有名词、人名、地名、招式名错听（结合节目说明与术语表，但绝对不要把音频里没说出的名字硬塞进去）；
   - 同音错字、漏听半句、助词/否定听反、中英日混说错字、哭喊或歌曲歌词错听；
   - 明显是背景音乐/噪音产生的纯幻觉条目标记 action="drop"；若确实有说话或唱歌则绝不可删除。
3. 如果这段原声里存在**完全没有被任何参考条目覆盖**的清晰台词、呼喊、低语或歌词，才写入 inserts（给出相对本段音频开头的 start/end，格式 MM:SS.ss）；已被参考条目覆盖或与参考条目重复的内容不要写入 inserts。
4. 保持原文语言，不要翻译；日文不要在汉字和假名之间乱插空格。
5. 请同时仔细聆听真实音色、性别、年龄感与语调（结合画面参考），在 speakers 字段里为本段每条有效字幕分配【本段局部说话人编号】（A、B、C、D…，按本段首次出场顺序编号）：
   - 同一人在本段内（即使语气激动、喊叫、哭泣或中间被别人打断后再说话）尽量保持同一个字母编号；
   - 如果两条字幕时间重叠、是两个人同时开口说话，请仔细分辨各自音色并标成不同字母；
   - 拿不准、极短且像第三方路过插话、或纯背景噪音声源不明的条目标成 ""（空字符串），宁缺毋滥，不要硬猜；
   - inserts 中补回的漏句，也可以在 speaker 字段填本段对应的字母编号（如 "A"）或留空。

只输出 JSON：
{"edits": [{"id": "条目id", "action": "fix", "text": "修正后的完整原文", "speaker": "可选，不改可省略"}], "inserts": [{"start": "00:08.20", "end": "00:10.10", "text": "漏掉的台词或歌词", "speaker": "可选，本段字母编号如 A"}], "speakers": {"条目id": "A"}}
如果没有任何需要修改或补充的内容，edits 与 inserts 留空数组，仅按需输出 speakers。"""

RECALL_SYSTEM = """你在做影视剧/动画的语音漏句召回。
声学检测在这段音频的指定未覆盖区间内发现了人声/歌声能量，请仔细聆听这段音频，重点辨别小声低语、哭泣哽咽、喊叫、叠声插话或背景伴奏下的歌词。

严格遵守：
1. 上下文里会给出该区间前后的【已有字幕】仅供参考（帮你理解人名与语境），**绝对不要重复输出已有字幕里的任何句子或半句**。
2. 只转写**实际发生在标注的【待检查空窗】时间内**的清晰人声台词、呼喊或歌词，给出相对这段音频开头的起止时间（MM:SS.ss）。
3. 如果空窗里只是纯呼吸/抽泣气声（无词义）、动物叫声、音效、纯乐器伴奏，或声音其实就是前后已有字幕的延续，请直接输出 {"segments": []}，绝不编造。
4. 保持原文语言，不要翻译；日文不要在字之间加空格。

只输出 JSON：
{"segments": [{"start": "00:01.20", "end": "00:03.40", "text": "听到的原文", "speaker": "可选"}]}"""


def _format_terms_block(context: str = "", names=None) -> str:
    ctx = (context or "").strip()
    parts: list[str] = []
    if ctx:
        parts.append(ctx)
    if names:
        items = []
        for t in names:
            if not isinstance(t, dict):
                s = str(t).strip()
                if s:
                    items.append(s)
                continue
            src = (t.get("src") or "").strip()
            if not src:
                continue
            rd = (t.get("reading") or "").strip()
            items.append(f"{src}（{rd}）" if rd and rd != src else src)
        if items:
            parts.append("已知专名与读音（仅供参考，音频没说到绝不要硬塞）：" + "、".join(items))
    if not parts:
        return ""
    return "\n\n【节目资料与专名参考】\n" + "\n".join(parts)


def _call_multimodal_json(
    ep: dict,
    path: str | Path,
    fmt: str,
    seconds: float,
    system: str,
    user: str,
    *,
    effort: str = "",
    images=None,
    usage_dir=None,
    usage_purpose: str = "asr_refine",
) -> dict:
    """调用支持音频的多模态模型（OpenAI 兼容接口或本机 Antigravity CLI），返回解析后的 JSON 对象。"""
    from ..core import usage as usage_mod
    from ..llm.client import FatalLLMError, parse_json

    if ep.get("kind") == "agy":
        from ..llm import cli_backend

        eff = (effort or "").strip()
        last_err = None
        text, u = "", None
        for attempt in range(asr_api.RETRIES + 1):
            check_cancel()
            try:
                text, u = cli_backend.call_cli(
                    "agy",
                    ep.get("command") or "",
                    ep["model"],
                    system,
                    user,
                    images=images or None,
                    audio=(path, fmt),
                    effort=eff,
                    timeout=max(120.0, float(seconds) * 2.5),
                )
                break
            except Cancelled:
                raise
            except FatalLLMError as e:
                msg = str(e)
                if eff and any(w in msg.lower() for w in ("effort", "reasoning")) and getattr(e, "status", None) in (400, 422):
                    log(f"  本机 CLI 不接受思考程度「{eff}」，改为不设")
                    eff = ""
                    continue
                raise asr_api.AsrApiError(msg) from e
            except Exception as e:
                last_err = e
                if attempt == asr_api.RETRIES:
                    raise asr_api.AsrApiError(f"Antigravity CLI 精校/召回多次失败：{last_err}") from last_err
                for _ in range(int(min(30, 2 * 2 ** attempt) * 4)):
                    check_cancel()
                    time.sleep(0.25)
        usage_mod.record(usage_dir, purpose=usage_purpose, kind="agy", provider=ep.get("name") or "",
                         model=ep.get("model") or "", usage=u, images=len(images or []), audio=1)
        return parse_json(text or "{}")

    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    user_content: list[dict] = [{"type": "text", "text": user}]
    for img in images or []:
        if img.get("label"):
            user_content.append({"type": "text", "text": img["label"]})
        ib64 = base64.b64encode(Path(img["path"]).read_bytes()).decode("ascii")
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ib64}"}})
    user_content.append({"type": "input_audio", "input_audio": {"data": b64, "format": fmt}})
    body: dict = {
        "model": ep["model"],
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "max_tokens": max(1200, asr_api.max_out(seconds)),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    }
    if (effort or "").strip():
        body["reasoning_effort"] = effort.strip()

    def call():
        with asr_api._client() as cli:
            r = cli.post(
                asr_api._url(ep, "/chat/completions"),
                headers={"Authorization": f"Bearer {ep['key']}"},
                json=body,
            )
        if r.status_code == 400 and "response_format" in r.text and "response_format" in body:
            body.pop("response_format")
            raise asr_api._Retry("不支持 JSON 模式，去掉再试")
        if r.status_code == 400 and "max_tokens" in r.text and "max_tokens" in body:
            body.pop("max_tokens")
            raise asr_api._Retry("不支持 max_tokens，去掉再试")
        if r.status_code in (400, 422) and "reasoning" in r.text.lower() and "reasoning_effort" in body:
            body.pop("reasoning_effort")
            raise asr_api._Retry("不支持 reasoning_effort，去掉再试")
        asr_api._check(r)
        return r.json()

    resp = asr_api._with_retry(call)
    usage_mod.record(usage_dir, purpose=usage_purpose, kind=ep.get("kind") or "openai",
                     provider=ep.get("name") or "", model=ep.get("model") or "",
                     usage=resp.get("usage"), images=len(images or []), audio=1)
    # 音频到达校验：避免不支持音频的中转站返回空脑补污染精确转写结果
    used = (resp.get("usage") or {}).get("prompt_tokens")
    det = (resp.get("usage") or {}).get("prompt_tokens_details") or {}
    if "audio_tokens" in det and seconds >= 3.0 and not det.get("audio_tokens"):
        raise asr_api.AsrApiError(f"精校/召回接口没有收到音频（audio_tokens=0）：{ep.get('model')} 不支持音频输入或中转站未转发音频")
    text_tokens = (len(system) + len(user)) * 1.5
    if used is not None and seconds >= asr_api.GUARD_SECONDS and used < text_tokens + seconds * asr_api.MIN_AUDIO_TOKENS:
        raise asr_api.AsrApiError(
            f"精校/召回接口没有收到音频（{seconds:.0f} 秒音频 + 提示词仅计 {used} token），已中止以防幻觉污染字幕"
        )
    choice = (resp.get("choices") or [{}])[0]
    raw_text = (choice.get("message") or {}).get("content") or "{}"
    return parse_json(raw_text)


def _norm_cmp_text(text: str) -> str:
    return re.sub(r"[\s。、，,.!！?？「」『』()（）…—\-・~～]", "", text or "").lower()


def _text_similar(a: str, b: str, language: str = "") -> float:
    na, nb = _norm_cmp_text(a), _norm_cmp_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    sim = SequenceMatcher(None, na, nb).ratio()
    if len(na) >= 2 and (na in nb or nb in na):
        sim = max(sim, min(len(na), len(nb)) / max(len(na), len(nb)))
    if (language or "").lower().startswith("ja") or asr_api._JA_KANA_RE.search(na + nb):
        ka = asr_api._ja_hira_reading(na)
        kb = asr_api._ja_hira_reading(nb)
        if ka and kb:
            sim = max(sim, SequenceMatcher(None, ka, kb).ratio())
    return sim


def _is_duplicate_insert(cand: dict, existing: list[dict], language: str = "", neighbor_texts: list[str] | None = None) -> bool:
    """判断候补/召回片段是否与已有片段在时间上严重重叠，或在邻近时间窗内文字高度重复。"""
    cs, ce = float(cand["start"]), float(cand["end"])
    cdur = max(0.05, ce - cs)
    ctext = cand.get("text") or ""
    for ex in existing:
        es, ee = float(ex["start"]), float(ex["end"])
        ov = min(ce, ee) - max(cs, es)
        if ov > 0:
            edur = max(0.05, ee - es)
            if (ov / cdur) >= 0.45 or (ov / edur) >= 0.55:
                return True
        if abs(cs - es) <= 2.5 or abs(ce - ee) <= 2.5 or ov > -1.2:
            if _text_similar(ctext, ex.get("text") or "", language=language) >= 0.65:
                return True
    for nt in neighbor_texts or ():
        if _text_similar(ctext, nt, language=language) >= 0.72:
            return True
    return False


def _align_recalled_items(items: list[dict], wav_path, w: asr_api.Wav, language: str, c: dict, offset: float, bounds: list[tuple[float, float]]) -> int:
    """对多模态补回/召回的少量片段就地运行本机强制对齐（严格限定在目标窗口内），随后做人声包络收紧。"""
    if not items:
        return 0
    from . import forced_align

    aligned_n = 0
    aligner_dead = False
    for item, (lo, hi) in zip(items, bounds):
        if aligner_dead or hi - lo < 0.3:
            continue
        sub = [dict(item)]
        try:
            n_al = forced_align.align_subset(
                sub, wav_path, language=language, c=c, offset=offset,
                min_start_s=lo, max_end_s=hi, strict_bounds=True,
            )
            al_dur = float(sub[0]["end"]) - float(sub[0]["start"])
            min_sane = max(0.16, min(0.6, len(_norm_cmp_text(item["text"])) * 0.055))
            if n_al and sub[0].get("timing") == "aligned" and al_dur >= min_sane:
                item["start"] = sub[0]["start"]
                item["end"] = sub[0]["end"]
                if sub[0].get("words"):
                    item["words"] = asr_api._reattach_punct_to_words(item["text"], sub[0]["words"])
                item["timing"] = "aligned"
                aligned_n += 1
        except Exception:
            aligner_dead = True
    snapped = asr_api.snap_to_vocal_envelope(items, w, offset=offset)
    for dst, src in zip(items, snapped):
        dst["start"], dst["end"] = src["start"], src["end"]
    return aligned_n


def _endpoint_ok(ep: dict | None) -> bool:
    if not ep:
        return False
    kind = ep.get("kind", "openai")
    if kind == "agy":
        return bool(ep.get("model"))
    if kind != "openai":
        return False
    return bool(ep.get("base_url") and ep.get("key") and ep.get("model"))


# ─────────────────────── 1. 多模态锚点联合精校（3A） ───────────────────────


def _plan_refine_windows(segs: list[dict], total_dur: float, offset: float) -> list[tuple[float, float, list[int]]]:
    """将已有字幕按时间聚成 ~65s / <=25 条的精校窗口，返回 [(rel_a, rel_b, [seg_indices])]。"""
    if not segs:
        return []
    groups: list[list[int]] = []
    cur: list[int] = []
    for idx, s in enumerate(segs):
        if cur:
            prev_end = max(segs[k]["end"] for k in cur)
            first_start = segs[cur[0]]["start"]
            if (s["start"] - prev_end > REFINE_MAX_GAP
                    or s["end"] - first_start > REFINE_MAX_SECONDS
                    or len(cur) >= REFINE_MAX_ITEMS):
                groups.append(cur)
                cur = []
        cur.append(idx)
    if cur:
        groups.append(cur)

    wins: list[tuple[float, float, list[int]]] = []
    for g in groups:
        a_rel = max(0.0, segs[g[0]]["start"] - offset - REFINE_PAD)
        b_rel = min(total_dur, max(segs[k]["end"] for k in g) - offset + REFINE_PAD)
        if b_rel > a_rel + 0.15:
            wins.append((a_rel, b_rel, g))
    return wins


def refine_segments_multimodal(
    segs: list[dict],
    wav_path,
    ep: dict,
    language: str = "",
    *,
    c: dict | None = None,
    offset: float = 0.0,
    orig_wav=None,
    video_path=None,
    cache_dir=None,
) -> list[dict]:
    """用多模态大模型对照原声对精确时间轴的 ASR 结果做锚点精校（修错字/专名/幻觉 + 窗口补漏）。"""
    c = c or {}
    if not segs:
        return segs
    if not _endpoint_ok(ep):
        log("多模态锚点精校：未配置支持音频的精校接口或模型（需 OpenAI 兼容接口或 Antigravity CLI），已跳过")
        return segs

    w = asr_api.Wav(wav_path)
    orig_w = asr_api.Wav(orig_wav) if orig_wav and Path(orig_wav).exists() else None
    wins = _plan_refine_windows(segs, w.duration, offset)
    if not wins:
        return segs

    context_block = _format_terms_block(c.get("context") or "", c.get("names"))
    effort = (c.get("api_effort") or "").strip()
    keep_fillers = bool(c.get("keep_fillers", False))
    use_visual = bool(c.get("api_visual")) and bool(video_path)
    vis_interval = float(c.get("api_visual_interval") or 5.0)
    usage_dir = Path(cache_dir).parent if cache_dir and Path(cache_dir).name == "llm_cache" else None
    is_agy = ep.get("kind") == "agy"

    out = [dict(s) for s in segs]
    for i, s in enumerate(out):
        if not s.get("id"):
            s["id"] = f"a{i + 1}"

    log(f"多模态锚点精校：{ep.get('name') or ep.get('base_url') or 'agy'} · {ep['model']}，"
        f"{len(wins)} 个音频窗（覆盖 {len(out)} 句）" + (f"（附画面参考，每 {vis_interval:g}s 一帧）" if use_visual else ""))

    tmp = tempfile.TemporaryDirectory(prefix="nyasub_refine_")
    lock = threading.Lock()
    state = {"calls": 0, "hits": 0, "done": 0, "fatal": None}
    win_patches: dict[int, dict] = {}

    def key_of(path, extra):
        h = hashlib.sha1(Path(path).read_bytes())
        for x in (ep.get("kind", "openai"), ep.get("base_url", ""), ep["model"], language or "", *extra):
            h.update(f"\0{x}".encode("utf-8", "ignore"))
        return h.hexdigest()

    def run_one(wi_win):
        wi, (a_rel, b_rel, idxs) = wi_win
        with lock:
            if state["fatal"] is not None:
                return wi, None
        chosen_wav = wav_path
        vocals_sep = orig_w is not None
        if orig_w is not None:
            pick = asr_api.choose_hybrid_track(orig_w, w, a_rel, b_rel)
            chosen_wav = orig_wav if pick == "orig" else wav_path
            vocals_sep = (pick == "vocals")
        clip_path, fmt = asr_api._encode(chosen_wav, a_rel, b_rel, Path(tmp.name) / f"ref_{wi:04d}", "wav")
        grids = []
        if use_visual:
            from . import asr_visual

            grids = asr_visual.extract_chunk_grids(video_path, a_rel + offset, b_rel + offset,
                                                   Path(tmp.name) / f"rvis_{wi:04d}", interval=vis_interval)
        anchor_lines = []
        for idx in idxs:
            s = out[idx]
            rs = fmt_time(max(0.0, s["start"] - offset - a_rel))
            re_ = fmt_time(max(0.0, s["end"] - offset - a_rel))
            spk = f"[{s['speaker']}] " if s.get("speaker") else ""
            anchor_lines.append(f"[{s['id']}] {rs}-{re_} {spk}{s['text']}")
        anchor_blob = "\n".join(anchor_lines)
        user = (
            f"这段原声长 {b_rel - a_rel:.1f} 秒。语言：{language or '请自动判断'}。\n"
            + (asr_api.VERBATIM_FILLER_NOTE if keep_fillers else asr_api.SUBTITLE_CLEAN_NOTE)
            + ("\n（说明：本段已先人声分离去伴奏；歌声/歌词请正常精校或补全。）" if vocals_sep else "")
            + (asr_api.VISUAL_NOTE if grids else "")
            + context_block
            + f"\n\n【参考字幕（时间相对本段音频开头）】\n{anchor_blob}\n\n请只针对需要修正/删除/补充的条目输出 edits / inserts，并在 speakers 中给出本段局部说话人字母编号（拿不准的留空），输出 JSON。"
        )
        extra = [
            "refine", f"v{REFINE_V}", f"f:{int(keep_fillers)}",
            hashlib.sha1((anchor_blob + context_block).encode()).hexdigest()[:16],
        ]
        if effort:
            extra.append(f"eff:{effort}")
        if grids:
            extra.append(f"vis:{vis_interval:g}:{len(grids)}")
        try:
            resp, hit = asr_api._cached(
                cache_dir, key_of(clip_path, extra),
                lambda: _call_multimodal_json(
                    ep, clip_path, fmt, b_rel - a_rel, REFINE_SYSTEM, user,
                    effort=effort, images=grids, usage_dir=usage_dir, usage_purpose="asr_refine",
                ),
            )
            with lock:
                state["hits" if hit else "calls"] += 1
            return wi, resp
        except Cancelled:
            raise
        except asr_api.AsrApiError as e:
            if any(tok in str(e) for tok in ("没有收到音频", "API Key 不对", "401", "402", "403")):
                with lock:
                    state["fatal"] = e
            else:
                log(f"  精校第 {wi + 1} 窗（{fmt_time(a_rel + offset)}）跳过：{str(e)[:150]}")
            return wi, None
        except Exception as e:
            log(f"  精校第 {wi + 1} 窗（{fmt_time(a_rel + offset)}）跳过：{str(e)[:150]}")
            return wi, None
        finally:
            Path(clip_path).unlink(missing_ok=True)
            for g in grids:
                Path(g["path"]).unlink(missing_ok=True)

    def on_done(_item, res):
        wi, patch = res
        if patch is not None:
            win_patches[wi] = patch
        state["done"] += 1
        progress(state["done"], len(wins), "多模态精校")

    progress(0, len(wins), "多模态精校")
    try:
        items = list(enumerate(wins))
        # 先跑第 1 窗探测接口音频连通性；agy 本机 CLI 保持串行
        on_done(items[0], run_one(items[0]))
        if state["fatal"] is not None:
            log(f"多模态锚点精校中止：{state['fatal']}（保留原始转写结果）")
            return segs
        if is_agy:
            for it in items[1:]:
                check_cancel()
                on_done(it, run_one(it))
                if state["fatal"] is not None:
                    break
        else:
            asr_api._run_parallel(items[1:], run_one, on_done)
    finally:
        tmp.cleanup()

    if state["fatal"] is not None and not win_patches:
        log(f"多模态锚点精校中止：{state['fatal']}（保留原始转写结果）")
        return segs

    id_to_idx = {s["id"]: i for i, s in enumerate(out)}
    dropped_idxs: set[int] = set()
    fixed_n = 0
    mm_spk_n = 0
    mm_spk_re = re.compile(r"^[A-Z]$")
    realign_targets: list[tuple[int, float, float]] = []
    new_inserts: list[dict] = []
    insert_bounds: list[tuple[float, float]] = []

    for wi, (a_rel, b_rel, idxs) in enumerate(wins):
        patch = win_patches.get(wi)
        if not isinstance(patch, dict):
            continue
        win_tag = f"w{wi + 1}"
        win_id_set = {out[i]["id"] for i in idxs}
        edits = patch.get("edits") if isinstance(patch.get("edits"), list) else []
        # 窗内多模态局部说话人编号（存入独立字段 mm_speaker，供下游 CAM++ 混合校验与盲区补位，不覆盖原 speaker）
        raw_spks = patch.get("speakers") if isinstance(patch.get("speakers"), dict) else {}
        for sid_k, lbl_v in raw_spks.items():
            sid_s = str(sid_k or "").strip()
            lbl_s = str(lbl_v or "").strip().upper()
            if sid_s in win_id_set and sid_s in id_to_idx and mm_spk_re.match(lbl_s):
                out[id_to_idx[sid_s]]["mm_speaker"] = f"{win_tag}:{lbl_s}"
                mm_spk_n += 1
        # 安全护栏：防止异常输出一次性把整个窗口删掉大半
        cand_drops = [
            e for e in edits
            if isinstance(e, dict) and str(e.get("id") or "") in win_id_set
            and (str(e.get("action") or "").strip().lower() == "drop" or (str(e.get("action") or "").strip().lower() == "fix" and not str(e.get("text") or "").strip()))
        ]
        allow_drops = not (len(cand_drops) >= 3 and len(cand_drops) > len(idxs) * 0.35)

        for e in edits:
            if not isinstance(e, dict):
                continue
            sid = str(e.get("id") or "").strip()
            if sid not in win_id_set or sid not in id_to_idx:
                continue
            idx = id_to_idx[sid]
            action = str(e.get("action") or "fix").strip().lower()
            new_text = asr_api._CJK_SPACE.sub("", str(e.get("text") or "").strip())
            new_spk = asr_api._norm_speaker(e.get("speaker")) if e.get("speaker") else ""
            if action == "drop" or (action == "fix" and not new_text and "text" in e):
                if allow_drops:
                    dropped_idxs.add(idx)
                continue
            if action == "keep":
                continue
            changed = False
            old_text = out[idx]["text"]
            if new_text and new_text != old_text:
                out[idx]["text"] = new_text
                out[idx]["refined"] = True
                changed = True
                if out[idx].get("words"):
                    old_len = max(1, len(_norm_cmp_text(old_text)))
                    new_len = max(1, len(_norm_cmp_text(new_text)))
                    ratio = new_len / old_len
                    # 文字改动显著时清理过时词表并视情况局部重对齐，始终保持精确物理段起止
                    out[idx]["words"] = []
                    out[idx]["timing"] = "aligned"
                    if ratio < 0.72 or ratio > 1.38:
                        realign_targets.append((idx, max(offset, out[idx]["start"] - 0.15), out[idx]["end"] + 0.15))
            if new_spk and new_spk != out[idx].get("speaker"):
                out[idx]["speaker"] = new_spk
                changed = True
            if changed:
                fixed_n += 1

        inserts = patch.get("inserts") if isinstance(patch.get("inserts"), list) else []
        win_existing = [out[i] for i in idxs if i not in dropped_idxs]
        for ins in inserts:
            if not isinstance(ins, dict):
                continue
            txt = asr_api._CJK_SPACE.sub("", str(ins.get("text") or "").strip())
            if not txt:
                continue
            ra = asr_api._ts(ins.get("start"))
            rb = asr_api._ts(ins.get("end"))
            if ra is None or rb is None:
                continue
            ra = max(0.0, min(b_rel - a_rel, ra))
            rb = max(ra + 0.15, min(b_rel - a_rel, rb))
            abs_a = round(a_rel + offset + ra, 3)
            abs_b = round(a_rel + offset + rb, 3)
            cand: dict = {"start": abs_a, "end": abs_b, "text": txt, "words": [], "timing": "segment", "recalled": True}
            raw_ins_spk = str(ins.get("speaker") or "").strip()
            if mm_spk_re.match(raw_ins_spk.upper()):
                cand["mm_speaker"] = f"{win_tag}:{raw_ins_spk.upper()}"
                mm_spk_n += 1
            else:
                spk = asr_api._norm_speaker(raw_ins_spk) if raw_ins_spk else ""
                if spk:
                    cand["speaker"] = spk
            if _is_duplicate_insert(cand, win_existing + new_inserts, language=language):
                continue
            new_inserts.append(cand)
            insert_bounds.append((max(offset, abs_a - 0.5), min(offset + w.duration, abs_b + 0.5)))

    if new_inserts:
        _align_recalled_items(new_inserts, wav_path, w, language, c, offset, insert_bounds)

    # 对文字长度改动较大的极少数修正句按原严格边界局部补齐逐词时间（失败不影响原精确起止）
    if realign_targets:
        from . import forced_align

        for idx, lo, hi in realign_targets:
            if idx in dropped_idxs:
                continue
            sub = [dict(out[idx])]
            try:
                if forced_align.align_subset(sub, wav_path, language=language, c=c, offset=offset,
                                             min_start_s=lo, max_end_s=hi, strict_bounds=True) and sub[0].get("words"):
                    out[idx]["words"] = asr_api._reattach_punct_to_words(out[idx]["text"], sub[0]["words"])
            except Exception:
                break

    merged = [s for i, s in enumerate(out) if i not in dropped_idxs] + new_inserts
    merged.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    for k, s in enumerate(merged):
        s["id"] = f"a{k + 1}"

    spk_note = f"，窗内说话人标注 {mm_spk_n} 句" if mm_spk_n else ""
    log(f"多模态锚点精校完成：修正 {fixed_n} 句，删幻觉 {len(dropped_idxs)} 句，窗口补回 {len(new_inserts)} 句{spk_note}，"
        f"请求 {state['calls']} 次，复用缓存 {state['hits']} 次")
    return merged


# ─────────────────────── 2. 人声能量空窗漏句召回（3B） ───────────────────────


def _speech_band_profile(wav_path) -> tuple[np.ndarray, np.ndarray, float]:
    """纯 NumPy 50ms STFT 语音带（180–4000 Hz）分析，返回 (speech_db, speech_ratio, duration_s)。"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2 or n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    hop = max(1, int(round(sr * GAP_HOP)))
    n_frames = len(x) // hop
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), len(x) / sr
    frames = x[:n_frames * hop].reshape(n_frames, hop)
    win = np.hanning(hop).astype(np.float32)
    win_energy = float((win ** 2).sum()) or 1.0
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(hop, 1.0 / sr)
    sp_mask = (freqs >= GAP_SPEECH_LO) & (freqs <= GAP_SPEECH_HI)
    tot_e = spec.sum(axis=1) + 1e-12
    sp_e = spec[:, sp_mask].sum(axis=1)
    sp_ratio = (sp_e / tot_e).astype(np.float32)
    rms_sp = np.sqrt(np.maximum(sp_e / (hop * win_energy), 1e-12))
    sp_db = (20.0 * np.log10(rms_sp)).astype(np.float32)
    return sp_db, sp_ratio, len(x) / sr


def detect_vocal_gaps(
    segs: list[dict],
    wav_path,
    *,
    offset: float = 0.0,
    duration: float = 0.0,
    max_windows: int = GAP_MAX_WINDOWS,
    max_total_ratio: float = GAP_MAX_TOTAL_RATIO,
    vad_gate: bool = False,
    vad_threshold: float = 0.20,
    c: dict | None = None,
) -> list[dict]:
    """扫描人声轨未被现有字幕覆盖的语音能量孤岛，合并为紧凑召回窗口列表。
    每个窗口为 {"clip_a": float, "clip_b": float, "gaps": [(ga, gb), ...], "peak_db": float, "active_s": float}（均为相对 wav 0 点秒数）。
    当 vad_gate=True 时，叠加纯 ONNX Silero VAD 二次门控过滤纯器乐独奏（小提琴/吉他/萨克斯），同时对强能量哭喊/歌唱保留宽容兜底。"""
    sp_db, sp_ratio, wav_dur = _speech_band_profile(wav_path)
    n_frames = len(sp_db)
    if n_frames < 10:
        return []
    total_dur = duration or wav_dur

    cov_guard = np.zeros(n_frames, dtype=bool)
    cov_strict = np.zeros(n_frames, dtype=bool)
    for s in segs:
        a = float(s["start"]) - offset
        b = float(s["end"]) - offset
        ga = max(0, int((a - GAP_GUARD_PAD) / GAP_HOP))
        gb = min(n_frames, int((b + GAP_GUARD_PAD) / GAP_HOP) + 1)
        if gb > ga:
            cov_guard[ga:gb] = True
        sa = max(0, int(a / GAP_HOP))
        sb = min(n_frames, int(b / GAP_HOP) + 1)
        if sb > sa:
            cov_strict[sa:sb] = True

    in_speech = sp_db[cov_strict & (sp_db > -55.0)]
    ref_db = float(np.median(in_speech)) if len(in_speech) >= 6 else -26.0
    floor_db = float(np.percentile(sp_db, 15))
    thr = min(-20.0, max(floor_db + 11.0, ref_db - 16.0, -40.0))

    active = (~cov_guard) & (sp_db >= thr) & (sp_ratio >= GAP_SPEECH_RATIO)
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return []

    # 桥接同一漏句内部短暂停顿
    raw_islands: list[tuple[int, int, int]] = []
    s_i = p_i = int(idx[0])
    cnt = 1
    for k_raw in idx[1:]:
        k = int(k_raw)
        if k - p_i <= GAP_BRIDGE_FRAMES:
            p_i = k
            cnt += 1
        else:
            raw_islands.append((s_i, p_i, cnt))
            s_i = p_i = k
            cnt = 1
    raw_islands.append((s_i, p_i, cnt))

    islands: list[tuple[float, float, float, float]] = []
    for a_i, b_i, c_n in raw_islands:
        act_s = c_n * GAP_HOP
        pk = float(sp_db[a_i:b_i + 1].max())
        # 保留 >=0.35s 的人声孤岛，以及 >=0.25s 且高响度的短喊叫（如「村雨！」「えっ！？」）
        if act_s >= 0.35 or (act_s >= 0.25 and pk >= ref_db - 5.0):
            islands.append((round(a_i * GAP_HOP, 3), round((b_i + 1) * GAP_HOP, 3), round(act_s, 3), round(pk, 2)))
    if not islands:
        return []

    # 可选二次门控：Silero VAD ONNX（约 1.2 MB）过滤落入 180–4000 Hz 语音带的纯器乐独奏
    vad_scores: dict[tuple[float, float], float] = {}
    if vad_gate:
        from . import vad as vad_mod

        probs, hop_s = vad_mod.speech_probs_wav(wav_path, c=c)
        if len(probs) > 0:
            filtered: list[tuple[float, float, float, float]] = []
            dropped_vad = 0
            for ga, gb, act_s, pk in islands:
                vmax, vp90 = vad_mod.window_speech_score(probs, hop_s, ga, gb)
                # 常规对白/低语：vmax >= vad_threshold 或 p90 持续活跃；
                # 强烈哭喊/高音歌唱兜底：能量接近或超过正常说话且持续 >=0.55s、VAD 存在明显非零响应（>=0.12）时保留，
                # 而纯小提琴/木吉他/萨克斯独奏通常 < 0.06 会被干净过滤。
                keep = (
                    vmax >= vad_threshold
                    or vp90 >= vad_threshold * 0.72
                    or (pk >= ref_db - 4.0 and act_s >= 0.55 and vmax >= 0.12)
                )
                if keep:
                    filtered.append((ga, gb, act_s, pk))
                    vad_scores[(ga, gb)] = round(vmax, 3)
                else:
                    dropped_vad += 1
            if dropped_vad:
                log(f"人声空窗检测：Silero VAD 二次门控过滤 {dropped_vad} 处疑似纯器乐/非人声空窗（保留 {len(filtered)} 处）")
            islands = filtered
            if not islands:
                return []

    # 将邻近孤岛合并为紧凑召回窗口（<= GAP_MAX_WIN_SEC）
    grouped: list[list[tuple[float, float, float, float]]] = [[islands[0]]]
    for isl in islands[1:]:
        cur = grouped[-1]
        if (isl[0] - cur[-1][1] <= GAP_MERGE_SEC) and (isl[1] - cur[0][0] <= GAP_MAX_WIN_SEC - 2 * GAP_CLIP_PAD):
            cur.append(isl)
        else:
            grouped.append([isl])

    windows: list[dict] = []
    for g in grouped:
        ga_min = g[0][0]
        gb_max = g[-1][1]
        clip_a = round(max(0.0, ga_min - GAP_CLIP_PAD), 3)
        clip_b = round(min(wav_dur, gb_max + GAP_CLIP_PAD), 3)
        if clip_b - clip_a < 0.35:
            continue
        win_item = {
            "clip_a": clip_a,
            "clip_b": clip_b,
            "gaps": [(x[0], x[1]) for x in g],
            "active_s": round(sum(x[2] for x in g), 3),
            "peak_db": round(max(x[3] for x in g), 2),
        }
        if vad_scores:
            win_item["vad_max"] = round(max((vad_scores.get((x[0], x[1]), 0.0) for x in g), default=0.0), 3)
        windows.append(win_item)

    # 安全预算截断：若异常底噪触发过多窗口，按人声显著度（响度 + 活跃时长）优先保留前 max_windows 个
    if max_windows > 0 and len(windows) > max_windows:
        ranked = sorted(windows, key=lambda item: (item["peak_db"] + 4.0 * min(item["active_s"], 3.0)), reverse=True)
        windows = sorted(ranked[:max_windows], key=lambda item: item["clip_a"])
    max_total_s = total_dur * max_total_ratio
    if max_total_s > 0:
        kept_w: list[dict] = []
        acc_s = 0.0
        for item in sorted(windows, key=lambda it: (it["peak_db"] + 4.0 * min(it["active_s"], 3.0)), reverse=True):
            dur_w = item["clip_b"] - item["clip_a"]
            if kept_w and acc_s + dur_w > max_total_s:
                continue
            kept_w.append(item)
            acc_s += dur_w
        windows = sorted(kept_w, key=lambda it: it["clip_a"])
    return windows


def recall_vocal_gaps(
    segs: list[dict],
    wav_path,
    ep: dict,
    language: str = "",
    *,
    c: dict | None = None,
    offset: float = 0.0,
    duration: float = 0.0,
    orig_wav=None,
    video_path=None,
    cache_dir=None,
) -> list[dict]:
    """检测人声轨未覆盖的能量空窗并送多模态大模型补听召回，随后用本机强制对齐卡准时间轴。"""
    c = c or {}
    if not _endpoint_ok(ep):
        log("人声空窗召回：未配置支持音频的多模态接口或模型（需 OpenAI 兼容接口或 Antigravity CLI），已跳过")
        return segs

    use_vad = bool(c.get("gap_recall_vad", False))
    windows = detect_vocal_gaps(segs, wav_path, offset=offset, duration=duration, vad_gate=use_vad, c=c)
    if not windows:
        log("人声空窗召回：全片人声能量区间均已被字幕覆盖，无需补听")
        return segs

    w = asr_api.Wav(wav_path)
    orig_w = asr_api.Wav(orig_wav) if orig_wav and Path(orig_wav).exists() else None
    context_block = _format_terms_block(c.get("context") or "", c.get("names"))
    effort = (c.get("api_effort") or "").strip()
    keep_fillers = bool(c.get("keep_fillers", False))
    use_visual = bool(c.get("api_visual")) and bool(video_path)
    vis_interval = float(c.get("api_visual_interval") or 5.0)
    usage_dir = Path(cache_dir).parent if cache_dir and Path(cache_dir).name == "llm_cache" else None
    is_agy = ep.get("kind") == "agy"

    tot_clip_s = sum(win["clip_b"] - win["clip_a"] for win in windows)
    log(f"人声空窗召回：检测到 {len(windows)} 处未覆盖人声区间（合计 {tot_clip_s:.1f}s），交给 {ep['model']} 复听补漏")

    tmp = tempfile.TemporaryDirectory(prefix="nyasub_recall_")
    lock = threading.Lock()
    state = {"calls": 0, "hits": 0, "done": 0, "fatal": None}
    win_results: dict[int, list[dict]] = {}

    def key_of(path, extra):
        h = hashlib.sha1(Path(path).read_bytes())
        for x in (ep.get("kind", "openai"), ep.get("base_url", ""), ep["model"], language or "", *extra):
            h.update(f"\0{x}".encode("utf-8", "ignore"))
        return h.hexdigest()

    def neighbors_of(clip_a: float, clip_b: float) -> list[dict]:
        abs_a, abs_b = clip_a + offset, clip_b + offset
        before = [s for s in segs if s["end"] <= abs_a + 1.0][-2:]
        after = [s for s in segs if s["start"] >= abs_b - 1.0][:2]
        return before + after

    def neighbors_text(clip_a: float, clip_b: float) -> str:
        abs_a, abs_b = clip_a + offset, clip_b + offset
        before = [s for s in segs if s["end"] <= abs_a + 1.0][-2:]
        after = [s for s in segs if s["start"] >= abs_b - 1.0][:2]
        lines = []
        for s in before:
            lines.append(f"  [前文 {fmt_time(s['start'])}-{fmt_time(s['end'])}] {s['text']}")
        for s in after:
            lines.append(f"  [后文 {fmt_time(s['start'])}-{fmt_time(s['end'])}] {s['text']}")
        return "\n".join(lines)

    def run_one(wi_win):
        wi, win = wi_win
        with lock:
            if state["fatal"] is not None:
                return wi, []
        ca, cb = win["clip_a"], win["clip_b"]
        chosen_wav = wav_path
        vocals_sep = orig_w is not None
        if orig_w is not None:
            pick = asr_api.choose_hybrid_track(orig_w, w, ca, cb)
            chosen_wav = orig_wav if pick == "orig" else wav_path
            vocals_sep = (pick == "vocals")
        clip_path, fmt = asr_api._encode(chosen_wav, ca, cb, Path(tmp.name) / f"gap_{wi:04d}", "wav")
        grids = []
        if use_visual:
            from . import asr_visual

            grids = asr_visual.extract_chunk_grids(video_path, ca + offset, cb + offset,
                                                   Path(tmp.name) / f"gvis_{wi:04d}", interval=vis_interval)
        gap_desc = "、".join(
            f"{fmt_time(max(0.0, ga - ca))}-{fmt_time(max(0.0, gb - ca))}"
            for ga, gb in win["gaps"]
        )
        nb_blob = neighbors_text(ca, cb)
        user = (
            f"这段音频长 {cb - ca:.1f} 秒。语言：{language or '请自动判断'}。\n"
            f"【待检查空窗（相对本段音频开头）】：{gap_desc}\n"
            + (asr_api.VERBATIM_FILLER_NOTE if keep_fillers else asr_api.SUBTITLE_CLEAN_NOTE)
            + ("\n（说明：本段已做人声分离；若有歌声/哭喊请正常听写。）" if vocals_sep else "")
            + (asr_api.VISUAL_NOTE if grids else "")
            + (f"\n\n【前后已有字幕（只读参考，禁止重复输出）】\n{nb_blob}" if nb_blob else "")
            + context_block
            + "\n\n请只转写发生在【待检查空窗】内的新台词/歌词，输出 JSON。"
        )
        extra = [
            "recall", f"v{RECALL_V}", f"f:{int(keep_fillers)}",
            hashlib.sha1((gap_desc + nb_blob + context_block).encode()).hexdigest()[:16],
        ]
        if effort:
            extra.append(f"eff:{effort}")
        if grids:
            extra.append(f"vis:{vis_interval:g}:{len(grids)}")
        try:
            resp, hit = asr_api._cached(
                cache_dir, key_of(clip_path, extra),
                lambda: _call_multimodal_json(
                    ep, clip_path, fmt, cb - ca, RECALL_SYSTEM, user,
                    effort=effort, images=grids, usage_dir=usage_dir, usage_purpose="asr_recall",
                ),
            )
            with lock:
                state["hits" if hit else "calls"] += 1
            raw_segs = resp.get("segments") if isinstance(resp, dict) else []
            return wi, raw_segs if isinstance(raw_segs, list) else []
        except Cancelled:
            raise
        except asr_api.AsrApiError as e:
            if any(tok in str(e) for tok in ("没有收到音频", "API Key 不对", "401", "402", "403")):
                with lock:
                    state["fatal"] = e
            else:
                log(f"  空窗召回第 {wi + 1} 处（{fmt_time(ca + offset)}）跳过：{str(e)[:150]}")
            return wi, []
        except Exception as e:
            log(f"  空窗召回第 {wi + 1} 处（{fmt_time(ca + offset)}）跳过：{str(e)[:150]}")
            return wi, []
        finally:
            Path(clip_path).unlink(missing_ok=True)
            for g in grids:
                Path(g["path"]).unlink(missing_ok=True)

    def on_done(_item, res):
        wi, raw_list = res
        win_results[wi] = raw_list
        state["done"] += 1
        progress(state["done"], len(windows), "人声空窗召回")

    progress(0, len(windows), "人声空窗召回")
    try:
        items = list(enumerate(windows))
        on_done(items[0], run_one(items[0]))
        if state["fatal"] is not None:
            log(f"人声空窗召回中止：{state['fatal']}")
            return segs
        if is_agy:
            for it in items[1:]:
                check_cancel()
                on_done(it, run_one(it))
                if state["fatal"] is not None:
                    break
        else:
            asr_api._run_parallel(items[1:], run_one, on_done)
    finally:
        tmp.cleanup()

    recalled: list[dict] = []
    recalled_bounds: list[tuple[float, float]] = []
    for wi, win in enumerate(windows):
        ca, cb = win["clip_a"], win["clip_b"]
        clip_dur = cb - ca
        nb_texts = [s["text"] for s in neighbors_of(ca, cb)]
        for raw in win_results.get(wi) or []:
            if not isinstance(raw, dict):
                continue
            txt = asr_api._CJK_SPACE.sub("", str(raw.get("text") or "").strip())
            if not txt:
                continue
            ra = asr_api._ts(raw.get("start"))
            rb = asr_api._ts(raw.get("end"))
            if ra is None or rb is None:
                continue
            ra = max(0.0, min(clip_dur, ra))
            rb = max(ra + 0.12, min(clip_dur, rb))
            rel_mid = ca + 0.5 * (ra + rb)
            # 确认召回句确实落在标记的空窗附近，避免模型重述前后已有字幕
            if not any(ga - 0.35 <= rel_mid <= gb + 0.35 for ga, gb in win["gaps"]):
                continue
            abs_a = round(ca + offset + ra, 3)
            abs_b = round(ca + offset + rb, 3)
            cand: dict = {"start": abs_a, "end": abs_b, "text": txt, "words": [], "timing": "segment", "recalled": True}
            spk = asr_api._norm_speaker(raw.get("speaker")) if raw.get("speaker") else ""
            if spk:
                cand["speaker"] = spk
            if _is_duplicate_insert(cand, segs + recalled, language=language, neighbor_texts=nb_texts):
                continue
            recalled.append(cand)
            recalled_bounds.append((max(offset, ca + offset), min(offset + w.duration, cb + offset)))

    aligned_n = _align_recalled_items(recalled, wav_path, w, language, c, offset, recalled_bounds) if recalled else 0
    if not recalled:
        log(f"人声空窗召回完成：检查 {len(windows)} 处空窗，均无漏句（请求 {state['calls']} 次，复用缓存 {state['hits']} 次）")
        return segs

    merged = [dict(s) for s in segs] + recalled
    merged.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    for k, s in enumerate(merged):
        s["id"] = f"a{k + 1}"
    log(f"人声空窗召回完成：检查 {len(windows)} 处空窗，召回 {len(recalled)} 句（本机对齐 {aligned_n} 句），"
        f"请求 {state['calls']} 次，复用缓存 {state['hits']} 次")
    return merged
