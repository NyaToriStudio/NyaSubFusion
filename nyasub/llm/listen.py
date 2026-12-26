"""参考语音（听音标注）：翻译前把对话的原声一段段发给能听音频的大模型（比如 Gemini），逐条标出
- 问句还是陈述（光看文字分不出来：「…あれなの」句尾下降是在讲解，上扬才是问）；
- 语气（生气地骂、开玩笑、自言自语……）；
- 只有语音识别听到的句子（没有字幕、画面字对照）实际听到的是什么（「歯ないよ」其实是「（足袋）は ないよ」）。
标注记在字幕的 "listen" 里，翻译时附在每条后面作参考。原文文字以字幕 / 画面字为准，模型只管听语调和语气。

翻译用的模型（比如 gpt-6-luna）多半听不了音频，所以听音单独用一个接口 / 模型（设置里的“听音模型”）。
中转站不转发音频时模型会凭空编：按用量里的音频 token 判断，收不到就这一集不再听。
"""
from pathlib import Path

from ..env import Cancelled, log, op_stage, progress
from ..textutil import fmt_time

SPEECH = ("dialogue", "monologue", "song")  # 听对话、独白与歌曲（可辨语调与多音字读音）；客观旁白一般无歧义
MAX_SECONDS = 45          # 一段原声最长多少秒
MAX_ITEMS = 15            # 一段最多几条字幕
MAX_GAP = 6.0             # 前后两条对话隔得比这久就另起一段
PAD = 0.4                 # 前后多切一点，句尾的语调不被切掉
KINDS = ("问句", "陈述", "感叹", "呼唤", "命令")

SYSTEM = """你在帮字幕译者听原声。给你一段影视节目的原声，和这段时间里说的话的字幕原文（带相对这段原声的时间、来源）。
字幕原文来自字幕 / 画面字 / 语音识别；你的任务不是重新转写，而是听出光看文字分不出来的东西。
文字会误导你：「〜の」「〜か」「〜って」结尾的句子很多是在讲解、自言自语，不是在问。所以一定先按时间找到这句，听它的句尾，再下判断。逐条给出：
- end：这句最后几个音的音高：上扬 / 下降 / 平。只凭耳朵，不看文字。
- kind：问句 / 陈述 / 感叹 / 呼唤 / 命令。end 是上扬的才可能是问句；end 下降或平的，除非句子里有疑问词（いつ、何、どう、誰、どこ、どれ…）在问对方，否则不是问句（是讲解、确认、感叹）。
- tone：说话的语气、情绪，几个字（平静地讲解、生气地骂、心疼地责怪、开玩笑、自言自语、对着动物说……）；没有特别的语气就写空。
- heard：只看来源是“语音识别”的条目（没有字幕、画面字对照，可能听错）：你听到的和原文明显不同时，写你听到的原文；相同、或者听不清就写空。其他来源的条目 heard 一律写空。
- readings：可选，只在这句里出现了多音字、异读词、人名地名、歌词特殊读法或实际发音与词典常见读音不同的词时填写（例如「明日」读作「あす」、「今日」读作「こんにち」、「生命」唱作「いのち」、「私」读作「わたくし」），格式为 [{"src": "原文里的词", "reading": "实际听到的读音（日语用平假名）"}]；都是常见默认读音就写 []。
听不到某句（没声音、被音乐或别人的话盖住）就 end、kind、tone 都写空，不要猜。
只输出 JSON：{"notes": [{"id": "条目 id", "end": "…", "kind": "…", "tone": "…", "heard": "…", "readings": []}]}"""


def _origin(c):
    srcs = c.get("sources") or []
    if srcs and all(str(s).startswith("a") for s in srcs):
        return "语音识别"
    if any(str(s).startswith(("o", "v")) for s in srcs):
        return "画面字"
    return "字幕"


def windows(cues):
    """要听的对话按时间分成几段：[(开始, 结束, [字幕])]。"""
    out, cur = [], []
    for c in sorted((c for c in cues if c.get("type") in SPEECH), key=lambda c: c["start"]):
        if cur and (c["start"] - max(x["end"] for x in cur) > MAX_GAP or c["end"] - cur[0]["start"] > MAX_SECONDS
                    or len(cur) >= MAX_ITEMS):
            out.append(cur)
            cur = []
        cur.append(c)
    if cur:
        out.append(cur)
    return [(max(0.0, w[0]["start"] - PAD), max(c["end"] for c in w) + PAD, w) for w in out]


def window_prompt(a, b, cues, context_cues=()):
    rel = lambda t: fmt_time(max(0.0, t - a))
    parts = [
        f"这段原声长 {b - a:.1f} 秒。字幕（时间相对这段原声的开头）：\n"
        + "\n".join(f"[{c['id']}] {rel(c['start'])}-{rel(c['end'])}（{_origin(c)}）{c['orig']['text'].replace(chr(10), ' / ')}"
                    for c in cues)
    ]
    if context_cues:
        ctx_kind = {"narration": "旁白", "info": "画面说明", "sfx": "音效"}
        ctx_lines = [
            f"- {fmt_time(c['start'])}-{fmt_time(c['end'])}（{ctx_kind.get(c.get('type'), c.get('type') or '背景')}）"
            f"{(c.get('orig') or {}).get('text', '').replace(chr(10), ' / ')}"
            for c in context_cues
        ]
        parts.append("相邻旁白/画面说明（仅供理解场景与语境，不要在 notes 中输出这些内容）：\n" + "\n".join(ctx_lines))
    parts.append("请按要求输出 JSON。")
    return "\n\n".join(parts)


def _received(usage, seconds):
    """接口收到音频没有：用量里有音频 token 数就看它；没有这一项就当收到了（看不出来）。"""
    det = (usage or {}).get("prompt_tokens_details") or {}
    if "audio_tokens" in det and seconds >= 3:
        return bool(det.get("audio_tokens"))
    return True


def clean_note(n, c):
    kind = str(n.get("kind") or "").strip()
    kind = next((k for k in KINDS if k in kind), "")
    tone = str(n.get("tone") or "").strip()[:20]
    heard = str(n.get("heard") or "").strip() if _origin(c) == "语音识别" else ""
    orig = c["orig"]["text"]
    if heard and heard.replace(" ", "").rstrip("。.!！?？") == orig.replace(" ", "").rstrip("。.!！?？"):
        heard = ""
    readings = []
    seen_r = set()
    for r in n.get("readings") or []:
        if not isinstance(r, dict):
            continue
        src = str(r.get("src") or "").strip()
        rd = str(r.get("reading") or "").strip()
        if src and rd and src in orig and src != rd and src not in seen_r:
            seen_r.add(src)
            readings.append({"src": src, "reading": rd})
    out = {k: v for k, v in (("kind", kind), ("tone", tone), ("heard", heard[:80])) if v}
    if readings:
        out["readings"] = readings
    return out


def annotate(cues, cfg, cache_dir, wav, clip_dir):
    """给对话逐条标注（就地写进 cue["listen"]），返回标了几条。没设听音模型、接口收不到音频时跳过。"""
    from ..sources.asr_api import _encode
    from .client import LLM, FatalLLMError

    ep = cfg.endpoint("listen")
    kind = ep.get("kind", "openai")
    if kind not in ("openai", "agy"):
        log(f"参考语音：接口「{ep['name']}」是本机 CLI（{kind}），不支持音频输入，请选择 OpenAI 兼容接口或 Antigravity CLI")
        return 0
    if not ep["model"] or (kind == "openai" and not ep["key"]):
        log("参考语音：没有设置听音模型（「设置」里给接口填“听音模型”，比如 Gemini），这次不听")
        return 0
    if not wav or not Path(wav).exists():
        log("参考语音：没有提取出音频，这次不听")
        return 0
    wins = windows(cues)
    if not wins:
        return 0
    non_speech = sorted(
        (c for c in cues if c.get("type") not in SPEECH and ((c.get("orig") or {}).get("text") or "").strip()),
        key=lambda c: c["start"],
    )
    llm = LLM(cfg, cache_dir=cache_dir, effort=cfg.effort("listen"), purpose="listen")
    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    log(f"参考语音：{len(wins)} 段原声（{sum(b - a for a, b, _ in wins) / 60:.0f} 分钟）交给 {ep['model']} 听")
    marked = 0
    for i, (a, b, w) in enumerate(wins):
        progress(i, len(wins), f"听原声 {i + 1}/{len(wins)} 段", every=0)
        ctx = [c for c in non_speech if c["end"] >= a - 5.0 and c["start"] <= b + 5.0][:6]
        try:
            path, fmt = _encode(wav, a, b, clip_dir / f"{round(a * 100)}-{round(b * 100)}", fallback="wav")
            res = llm.chat_json(SYSTEM, window_prompt(a, b, w, context_cues=ctx), audio=(path, fmt))
        except Cancelled:
            raise
        except FatalLLMError as e:
            if e.status in (401, 403):
                raise
            log(f"  听音接口报错，这一集不再听：{str(e)[:200]}")
            break
        except Exception as e:
            log(f"  第 {i + 1} 段（{fmt_time(a)} 起）没听成：{str(e)[:150]}")
            continue
        if llm.usage is not None and not _received(llm.usage, b - a):
            log(f"  接口没有收到音频（用量里音频 token 是 0）：{ep['model']} 不能听音频，或者中转站不转发音频。这一集不再听")
            for c in w:  # 这一段的结果是模型凭空编的，不用
                c.pop("listen", None)
            break
        by_id = {c["id"]: c for c in w}
        for n in (res or {}).get("notes") or []:
            c = by_id.get(str(n.get("id"))) if isinstance(n, dict) else None
            note = clean_note(n, c) if c else None
            if note:
                c["listen"] = note
                marked += 1
    progress(len(wins), len(wins), "听原声", every=0)
    log(f"参考语音：标注了 {marked} 条对话")
    return marked


def note_text(c):
    """附在字幕后面给译者看的标注：〔听：问句，生气地骂；语音识别可能听错，听到「…」〕"""
    n = c.get("listen") or {}
    parts = [x for x in (n.get("kind"), n.get("tone")) if x]
    if n.get("heard"):
        parts.append(f"这句只有语音识别、可能听错，原声听着像「{n['heard']}」")
    return f"　〔听原声：{'，'.join(parts)}〕" if parts else ""


NOTE = """

## 听原声的标注
有些对话后面附了〔听原声：…〕，是另一个模型听了原声标的：问句还是陈述、说话的语气，只有语音识别来源的句子还附了它听到的说法。
原文带「？」的照原文是问句；没有「？」、光看文字分不出问句和陈述、看不出语气时以标注为准
（比如句尾「〜の」标了陈述，就不要译成问句；标了生气地骂，就不要译成逗着玩）。
“原声听着像”只在原文读不通时参考。标注只帮你理解，不要把它写进译文。"""


RELISTEN_SYSTEM = """你是影视字幕精听与校对专家。给你一小段节目原声（前后各多留约 3 秒方便听清上下文）、可选的当前画面帧、前后几句上下文以及本集术语表。
用户怀疑目标字幕的原文可能听错了（例如方言口音、多人同时说话、专有名词近音错字等）。
你的任务：
1. 仔细听原声中目标时间段真正说的话，结合画面细节（服装文字、物品、动作等）与本集术语表判断真实原文；
2. 给出对应的自然流畅的目标语言译文；
3. 用简短的一句话（25 字以内）说明你听到了什么、与原识别有何不同（若原识别本身没错也如实说明）。
只输出 JSON：{"orig": "听清后的准确原文", "tr": "对应的目标语言译文", "reason": "简短说明"}"""


def relisten_system(tgt_pack=None, tgt_opts: dict | None = None) -> str:
    if tgt_pack is None:
        return RELISTEN_SYSTEM
    return f"{RELISTEN_SYSTEM}\n目标语言（{tgt_pack.name}）译文规范：{tgt_pack.prompt_target_rules(tgt_opts or {})}"


def _pick_audio_purpose(cfg):
    """挑一个能听音频的用途：优先 listen，未配置时回退 asr。返回 (purpose, ep) 或 (None, None)。"""
    for purpose in ("listen", "asr"):
        ep = cfg.endpoint(purpose)
        kind = ep.get("kind", "openai")
        if kind in ("openai", "agy") and ep.get("model") and (kind == "agy" or ep.get("key")):
            return purpose, ep
    return None, None


def _extract_frame(video, t, out_path):
    """截取 t 秒处的 960px 画面帧，失败返回 None。"""
    import subprocess

    if not video or not Path(video).exists():
        return None
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, float(t)):.3f}", "-i", str(video),
             "-frames:v", "1", "-vf", "scale=960:-1", str(out_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        return out_path if Path(out_path).exists() and Path(out_path).stat().st_size > 0 else None
    except Exception:
        return None


def relisten_one(cue, context_cues, cfg, cache_dir, wav, video, clip_dir, src_pack, tgt_pack,
                 terms=(), instruction="", audio_offset=0.0, vocals_wav=None):
    """审校页单条精听：优先使用人声分离音轨（vocals.wav）并做温和响度均衡，切取该句前后 ±3 秒 + 1 张画面帧 + 术语表发给多模态大模型，
    返回 {"orig", "tr", "reason"}。"""
    from ..sources.asr_api import _encode
    from .client import LLM

    purpose, ep = _pick_audio_purpose(cfg)
    if not purpose:
        raise RuntimeError("没有配置支持听音频的模型（请在「设置」里为「听音」或「语音识别」配置 Gemini 等多模态模型）")
    src_wav = Path(wav) if wav else None
    voc_cand = Path(vocals_wav) if vocals_wav else (src_wav.with_name("vocals.wav") if src_wav else None)
    use_vocals = bool(voc_cand and voc_cand.is_file() and voc_cand.stat().st_size > 44)
    chosen_wav = voc_cand if use_vocals else src_wav
    if not chosen_wav or not chosen_wav.exists():
        raise RuntimeError("找不到项目音频文件（audio.wav），无法重听")

    op_stage("截取人声与画面…" if use_vocals else "截取原声与画面…")
    a = max(0.0, float(cue["start"]) - float(audio_offset) - 3.0)
    b = max(a + 0.5, float(cue["end"]) - float(audio_offset) + 3.0)
    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    tag = f"relisten_{cue['id']}_{round(a * 100)}" + ("_voc" if use_vocals else "")
    audio_path, fmt = _encode(
        chosen_wav, a, b, clip_dir / tag, fallback="wav",
        af="loudnorm=I=-16:TP=-1.5:LRA=11",
    )
    mid = (float(cue["start"]) + float(cue["end"])) / 2.0
    frame_path = _extract_frame(video, mid, clip_dir / f"{tag}.jpg")

    rel = lambda t: fmt_time(max(0.0, float(t) - float(audio_offset) - a))
    track_note = "（已采用人声分离音轨并增强响度，背景音乐已减弱）" if use_vocals else ""
    lines = [
        f"这段原声长 {b - a:.1f} 秒{track_note}；源语言：{src_pack.name}，目标语言：{tgt_pack.name}。",
        f"目标句在原声中的大致时段：{rel(cue['start'])} – {rel(cue['end'])}",
        f"当前原文：{cue['orig']['text'].replace(chr(10), ' / ')}",
    ]
    cur_tr = ((cue.get("tr") or {}).get(tgt_pack.code) or {}).get("text", "")
    if cur_tr:
        lines.append(f"当前译文：{cur_tr.replace(chr(10), ' / ')}")
    if context_cues:
        ctx_rows = []
        for c in context_cues:
            mark = "▶" if c["id"] == cue["id"] else " "
            tr_t = ((c.get("tr") or {}).get(tgt_pack.code) or {}).get("text", "")
            ctx_rows.append(
                f"{mark} [{c['id']}] {fmt_time(c['start'])}-{fmt_time(c['end'])} "
                f"{c['orig']['text'].replace(chr(10), ' / ')}"
                + (f" → {tr_t.replace(chr(10), ' / ')}" if tr_t else "")
            )
        lines.append("\n前后文：\n" + "\n".join(ctx_rows))
    if terms:
        t_rows = []
        for t in terms[:80]:
            s = (t.get("src") or "").strip()
            if not s:
                continue
            rd = f"（{t['reading'].strip()}）" if (t.get("reading") or "").strip() else ""
            tr_v = f" → {t['tr'].strip()}" if (t.get("tr") or "").strip() else ""
            note = f"（{t['note'].strip()[:30]}）" if (t.get("note") or "").strip() else ""
            t_rows.append(f"- {s}{rd}{tr_v}{note}")
        if t_rows:
            lines.append("\n本集术语表（注意当地地名、人名、团体与方言读音）：\n" + "\n".join(t_rows))
    if instruction and instruction.strip():
        lines.append(f"\n用户补充提示：{instruction.strip()}")
    lines.append("\n请仔细听音频并输出 JSON。")

    op_stage(f"请 {ep['model']} 精听原声…")
    llm = LLM(cfg, cache_dir=cache_dir, no_cache=True, effort=cfg.effort(purpose), purpose=purpose)
    images = [{"path": str(frame_path), "label": "当前画面"}] if frame_path else None
    tgt_opts = cfg.render.lang_options.get(tgt_pack.code, {})
    res = llm.chat_json(relisten_system(tgt_pack, tgt_opts), "\n".join(lines), images=images, audio=(audio_path, fmt))
    if llm.usage is not None and not _received(llm.usage, b - a):
        raise RuntimeError(f"接口没有收到音频（{ep['model']} 或当前中转不支持音频输入）")
    orig = src_pack.normalize_orthography(str((res or {}).get("orig") or "").strip())
    tr = tgt_pack.normalize_orthography(str((res or {}).get("tr") or "").strip())
    reason = str((res or {}).get("reason") or "").strip()
    if not orig:
        raise RuntimeError("模型没有返回有效原文，请稍后重试")
    return {"orig": orig, "tr": tr, "reason": reason}
