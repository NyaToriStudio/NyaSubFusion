"""语音识别：云端接口（可选后端，代替本地 faster-whisper；按音频时长付费）。

两种接口（asr.api_kind）：
- transcribe：OpenAI 兼容的 /v1/audio/transcriptions（gpt-transcribe、whisper-1 和各家兼容实现）。
  先要 verbose_json + 逐词 / 逐句时间；接口只肯给文字时，改成在安静处切成 ≤25 秒的小段逐段识别，
  这时一段的时间就是那一小段里有声音的部分。
- gemini：多模态大模型（Gemini 等）听音频，走 OpenAI 兼容的 chat/completions + input_audio，让它按句给时间。
  有的中转会悄悄丢掉音频、让模型凭空编一段（只计了几十个输入 token），按输入 token 数检查出来就报错。

产出的段和本地 Whisper 一样：{"id","start","end","text","words":[{"w","s","e"}]}，后处理（asr.repair 等）照常用。
接口不给逐词时间时 words 为空，并在段上记 timing："word"（有逐词时间）/ "segment"（接口给的句子时间）/
"clip"（只知道在哪一小段里）。不编造逐词时间。

音频按 10 分钟左右切块（在切点附近找最安静的地方），块之间重叠 2 秒；拼接时以切点为界，
每段 / 每个字按中点归到前后某一块，再把切点附近文字几乎一样的重复段去掉。
每块的结果按内容缓存在项目的 llm_cache/ 里：中途失败重跑时，已识别的块不再花钱。
"""
import base64
import bisect
import hashlib
import json
import re
import subprocess
import tempfile
import threading
import time
import wave
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from .. import env
from ..env import Cancelled, check_cancel, log, progress

CHUNK = 600.0            # 每块大约这么长（接口有文件大小上限：OpenAI 25 MB，10 分钟 64 kbps 的 mp3 不到 5 MB）
CHUNK_SHORT = 180.0      # 处理时间有上限的接口（OpenRouter：上游 60 秒超时）默认切短一些
CHUNK_ELEVENLABS = 420.0  # ElevenLabs Scribe 超过 8 分钟会在服务端切分并偶发接缝坍缩，默认 7 分钟一块避开接缝
CHUNK_RANGE = (30.0, 1500.0)
OVERLAP = 2.0            # 相邻两块重叠这么长
SEARCH = 30.0            # 切点在 [目标 - SEARCH, 目标] 里找最安静的地方，免得切在一个字中间
CLIP = 25.0              # 只给文字的接口：切成不超过这么长的小段
PARALLEL = 3             # 同时上传几块
RETRIES = 4
TIMEOUT = 600.0
HOP = 0.05               # 音量按 50 毫秒一帧算
PAUSE = 0.8              # 只有逐词时间时：字和字之间停顿超过这么久就断句
DEFAULT_MODEL = {
    "transcribe": "gpt-transcribe",
    "gemini": "gemini-2.5-flash",
    "elevenlabs": "scribe_v2",
    "moss": "moss-transcribe-diarize",
}
KIND_LABELS = {
    "transcribe": "转写接口",
    "gemini": "多模态大模型",
    "elevenlabs": "ElevenLabs Scribe",
    "moss": "MOSS 一体转写",
}
# 多模态接口：每秒音频至少该计这么多输入 token（Gemini 32 / GPT 约 10）。输入 token 只比提示词本身（按每字 1.5 token 估）
# 多出这么一点，说明音频被中转丢了（实测：40 秒音频 + 350 字提示只计了 409 个）。太短的块不查，免得误报
MIN_AUDIO_TOKENS = 2.0
GUARD_SECONDS = 30.0
# 多模态大模型的输出上限（max_tokens）：基数 + 每秒音频这么多。不给上限时 OpenRouter 按模型的最大输出预扣费用
# （gemini-4-argon 约 94 万 token ≈ 9 美元一次），几块同时传就报 402 in_flight_budget_exhausted。
# 实测对话最密的 3 分钟输出 2532 token（每秒 14 个），这个上限留了 5 倍以上（会先思考的模型，思考也算在里面）；
# 只按实际输出收费，上限只影响预扣。万一还是写满被截断，这一块对半切开重新识别
OUT_BASE = 8000
OUT_PER_SEC = 80
SPLIT_MIN = 20.0    # 被截断的块短于这么长就不再切，报错
LANG_NAMES = {"japanese": "ja", "chinese": "zh", "english": "en", "korean": "ko", "french": "fr", "german": "de",
              "spanish": "es", "russian": "ru", "italian": "it", "portuguese": "pt", "thai": "th", "vietnamese": "vi",
              "cantonese": "yue", "indonesian": "id"}
PROMPT_V = 1


class AsrApiError(RuntimeError):
    """接口配置 / 调用错误（不重试）。"""


class _NoTimestamps(Exception):
    """接口不支持 verbose_json / 时间戳，只肯给文字。"""


class _Truncated(Exception):
    """多模态大模型写到输出上限被截断（finish_reason = length）：这一块切短重新识别。"""


class _Retry(Exception):
    """临时错误（限流、服务端错误、网络），等一会儿重试。"""


class _Rejected(AsrApiError):
    """400 但没说原因（OpenRouter 转发上游错误时只有“Provider returned 400”）：可能是某个参数上游不支持，换一种请求再试。"""


# 逐字时间不是每家都支持（Mistral Voxtral 只给逐句时间，要 word 就 400）：按顺序试，试出能用的记住，后面的块直接用
GRANULARITIES = (["word", "segment"], ["segment"])
_gran_ok: dict = {}


# ---------------- 音量包络：找切点、找小段里有声音的部分 ----------------
class Wav:
    def __init__(self, path):
        with wave.open(str(path)) as w:
            if w.getsampwidth() != 2:
                raise AsrApiError(f"只支持 16 位 WAV：{path}")
            self.sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
            hop = int(self.sr * HOP)
            parts = []
            while True:
                buf = w.readframes(hop * 400)
                if not buf:
                    break
                x = np.frombuffer(buf, np.int16).astype(np.float32) / 32768
                if ch > 1:
                    x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
                m = len(x) // hop
                if m:
                    parts.append(np.sqrt(np.mean(x[: m * hop].reshape(m, hop) ** 2, axis=1) + 1e-12))
        self.duration = n / self.sr
        self.db = 20 * np.log10(np.concatenate(parts)) if parts else np.full(1, -120.0)
        self.floor = float(np.percentile(self.db, 20))

    def _range(self, lo, hi):
        return max(0, int(lo / HOP)), min(len(self.db), max(int(hi / HOP), int(lo / HOP) + 1))

    def quiet(self, lo, hi):
        """[lo, hi] 里最安静的时间点（按 0.3 秒平滑，找的是一小段安静，不是一帧）。"""
        i, j = self._range(lo, hi)
        if j - i < 2:
            return hi
        seg = self.db[i:j]
        k = min(6, len(seg))
        smooth = np.convolve(seg, np.ones(k) / k, mode="same")
        return round((i + int(np.argmin(smooth)) + 0.5) * HOP, 3)

    def active(self, lo, hi):
        """[lo, hi] 里有声音的部分 (开始, 结束)；几乎没声音时返回 None（这一小段不用花钱识别）。"""
        i, j = self._range(lo, hi)
        loud = np.nonzero(self.db[i:j] > max(-50.0, self.floor + 12))[0]
        if len(loud) * HOP < 0.3:
            return None
        return round((i + loud[0]) * HOP, 3), round((i + loud[-1] + 1) * HOP, 3)


def plan_chunks(duration, quiet, chunk=None, overlap=None, search=None):
    """切块：[(上传的开始, 上传的结束, 归这块的开始, 归这块的结束)]。切点选在安静处，块之间重叠 overlap 秒。"""
    chunk, overlap, search = chunk or CHUNK, OVERLAP if overlap is None else overlap, search or SEARCH
    cuts = [0.0]
    while duration - cuts[-1] > chunk:
        target = cuts[-1] + chunk
        c = quiet(max(cuts[-1] + chunk / 2, target - search), target)
        cuts.append(c if cuts[-1] < c < duration else target)
    cuts.append(duration)
    h = overlap / 2
    return [(round(max(0.0, a - h), 3), round(min(duration, b + h), 3), a, b) for a, b in zip(cuts, cuts[1:])]


# ---------------- 切音频 ----------------
def _encode(wav, a, b, out, fallback="flac", af=None):
    """把 [a, b] 这段编码成 mp3（小）；没有 mp3 编码器时用 fallback（flac / wav）。
    可选 af 指定 ffmpeg 音频滤镜（如响度均衡）；滤镜失败时自动回退无滤镜编码。返回 (文件, 格式)。"""
    af_tries = (["-af", af], []) if af else ([],)
    last_err = b""
    for af_args in af_tries:
        for f, args in (("mp3", ["-c:a", "libmp3lame", "-b:a", "64k"]), (fallback, [])):
            path = Path(out).with_suffix("." + f)
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(wav),
                                *af_args, "-ac", "1", "-ar", "16000", *args, str(path)], capture_output=True, timeout=30)
            if r.returncode == 0:
                return path, f
            last_err = r.stderr
    raise AsrApiError(f"切音频失败：{last_err.decode(errors='replace')[-300:]}")


# ---------------- 接口调用 ----------------
def _client():
    import httpx

    return httpx.Client(timeout=TIMEOUT)


def _url(ep, path):
    return ep["base_url"].rstrip("/") + path


def _check(r):
    """按状态码分类：可重试 / 不支持时间戳 / 致命错误。"""
    if r.status_code < 400:
        return
    msg = r.text[:400].replace("\n", " ")
    if r.status_code in (408, 409, 429) or r.status_code >= 500:
        raise _Retry(f"{r.status_code} {msg}")
    if r.status_code == 402 and "in_flight" in msg:
        # OpenRouter：同时在处理的几个请求预扣的费用加起来超过余额（不是余额用完了），等前面的处理完再试
        raise _Retry(f"{r.status_code} {msg}")
    if r.status_code == 400 and re.search(r"response_format|timestamp|verbose_json|granularit", msg, re.I):
        raise _NoTimestamps(msg)
    hint = {401: "API Key 不对", 402: "账户余额不足，到接口网站充值后再运行", 403: "没有权限", 404: "接口地址或模型不存在（这个接口可能不支持音频转写）",
            413: "音频太大"}.get(r.status_code, "请求被拒绝")
    err = _Rejected if r.status_code == 400 else AsrApiError
    raise err(f"语音识别接口报错（{r.status_code}，{hint}）：{msg}")


def _with_retry(fn):
    import httpx

    for attempt in range(RETRIES + 1):
        check_cancel()
        try:
            return fn()
        except (_Retry, httpx.TransportError) as e:
            if attempt == RETRIES:
                why = "（账户余额不够，到接口网站充值后再运行）" if str(e).startswith("402") else ""
                raise AsrApiError(f"语音识别接口多次失败{why}：{e}") from e
            for _ in range(int(min(60, 3 * 2 ** attempt) * 4)):  # 等的时候也能取消
                check_cancel()
                time.sleep(0.25)


def _norm_speaker(raw) -> str:
    """将各家引擎返回的说话人编号归一化（speaker_0 / S01 / 0 → S1；具名角色原样保留）。"""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    s = re.sub(r"^\[|\]$|^<\||\|>$", "", s).strip()
    m = re.match(r"^(?:speaker|spk|说话人)[_\s-]*(\d+)$", s, re.I)
    if m:
        num = int(m.group(1))
        # speaker_0 为 0-based → S1；S01 在下面 1-based 处理
        return f"S{num + 1}" if s.lower().startswith(("speaker", "spk")) else f"S{max(1, num)}"
    m2 = re.match(r"^S0*(\d+)$", s, re.I)
    if m2:
        n = int(m2.group(1))
        return f"S{n if n > 0 else 1}"
    if s.isdigit():
        return f"S{int(s) + 1}"
    return s


def _glossary_phrases(names, limit: int = 1000) -> list[str]:
    """从人工/导入术语表提取去重后的词表列表，供 MAI-Transcribe-2.5 phraseList / ElevenLabs Scribe keyterms 偏置用。"""
    seen: set[str] = set()
    out: list[str] = []
    for t in names or []:
        src = (t.get("src") or "").strip() if isinstance(t, dict) else str(t).strip()
        if src and src not in seen:
            seen.add(src)
            out.append(src)
            if len(out) >= limit:
                break
    return out


def _is_openrouter_mai(ep: dict) -> bool:
    url = (ep.get("base_url") or "").lower()
    model = (ep.get("model") or "").lower()
    return "openrouter.ai" in url and "mai-transcribe" in model


def _transcribe_openrouter_mai(ep, path, fmt, language, timed, diarize=True, phrases=(), keep_fillers=False):
    """OpenRouter 上的 Microsoft MAI-Transcribe-2 / 2.5：走 JSON + input_audio，启用 Azure diarization / phraseList / style。"""
    audio_b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    body: dict = {
        "model": ep["model"],
        "input_audio": {"data": audio_b64, "format": fmt},
        "response_format": "verbose_json" if timed else "json",
    }
    if timed:
        body["timestamp_granularities"] = ["word"]
    if language:
        body["language"] = language
    azure_opts: dict = {}
    if diarize:
        azure_opts["diarization"] = {"enabled": True}
    if phrases:
        azure_opts["phraseList"] = {"phrases": list(phrases)[:10000]}
    if "2.5" in (ep.get("model") or ""):
        azure_opts["enhancedMode"] = {"modelOptions": {"transcribeStyle": "verbatim" if keep_fillers else "clean"}}
    if azure_opts:
        body["provider"] = {"options": {"azure": azure_opts}}

    def call():
        with _client() as c:
            r = c.post(
                _url(ep, "/audio/transcriptions"),
                headers={"Authorization": f"Bearer {ep['key']}", "Content-Type": "application/json"},
                json=body,
            )
        _check(r)
        return r.json() if r.content.strip()[:1] in (b"{", b"[") else {"text": r.text}

    return _with_retry(call)


def _transcribe_elevenlabs(ep, path, fmt, language, diarize=True, phrases=()):
    """ElevenLabs Speech-to-Text（Scribe v2 / v3）：POST /v1/speech-to-text，原生支持逐词时间、说话人分离与 keyterms。"""
    mime = {"mp3": "audio/mpeg", "flac": "audio/flac", "wav": "audio/wav"}[fmt]
    base = (ep.get("base_url") or "https://api.elevenlabs.io/v1").rstrip("/")
    url = base if base.endswith("/speech-to-text") else (base + "/speech-to-text")
    model_id = (ep.get("model") or "scribe_v2").strip()
    term_limit = 1000 if "v3" in model_id.lower() else 100
    terms = list(phrases)[:term_limit]

    def call(use_terms: bool):
        fields: dict[str, object] = {
            "model_id": model_id,
            "timestamps_granularity": "word",
            "diarize": "true" if diarize else "false",
            "tag_audio_events": "true",
        }
        if language:
            fields["language_code"] = language
        if use_terms and terms:
            fields["keyterms"] = terms
        with _client() as c, open(path, "rb") as f:
            r = c.post(
                url,
                headers={"xi-api-key": ep["key"]},
                data=fields,
                files={"file": (Path(path).name, f, mime)},
            )
        _check(r)
        return r.json() if r.content.strip()[:1] in (b"{", b"[") else {"text": r.text}

    try:
        return _with_retry(lambda: call(bool(terms)))
    except (_Rejected, AsrApiError) as e:
        if terms and (isinstance(e, _Rejected) or "422" in str(e)):
            log(f"  {model_id} 拒绝了 keyterms 参数，改为不带术语偏置重试")
            return _with_retry(lambda: call(False))
        raise


def _transcribe_moss(ep, path, fmt, language, temperature=0.0):
    """MOSS Pro / MOSS-Transcribe-Diarize（OpenAI 兼容 /v1/audio/transcriptions，一体输出段级时间戳与 [S01] 说话人）。"""
    mime = {"mp3": "audio/mpeg", "flac": "audio/flac", "wav": "audio/wav"}[fmt]

    def call(resp_fmt: str):
        data = {"model": ep["model"], "response_format": resp_fmt, "temperature": str(temperature)}
        if language:
            data["language"] = language
        with _client() as c, open(path, "rb") as f:
            r = c.post(
                _url(ep, "/audio/transcriptions"),
                headers={"Authorization": f"Bearer {ep['key']}"},
                data=data,
                files={"file": (Path(path).name, f, mime)},
            )
        _check(r)
        return r.json() if r.content.strip()[:1] in (b"{", b"[") else {"text": r.text}

    last = None
    for rf in ("verbose_json", "json"):
        try:
            return _with_retry(lambda f_opt=rf: call(f_opt))
        except (_Rejected, _NoTimestamps) as e:
            last = e
            continue
    raise AsrApiError(f"MOSS 转写接口不支持 verbose_json/json：{last}")


def _transcribe_file(ep, path, fmt, language, timed):
    """/audio/transcriptions：返回接口的 JSON。timed=False 时只要文字。
    要时间时先要逐字 + 逐句，被拒（400）就只要逐句；都被拒才当成不给时间（_NoTimestamps，改成切小段只要文字）。"""
    mime = {"mp3": "audio/mpeg", "flac": "audio/flac", "wav": "audio/wav"}[fmt]

    def call(gran):
        data = {"model": ep["model"], "response_format": "verbose_json" if timed else "json", "temperature": "0"}
        if gran:
            data["timestamp_granularities[]"] = gran
        if language:
            data["language"] = language
        with _client() as c, open(path, "rb") as f:
            r = c.post(_url(ep, "/audio/transcriptions"), headers={"Authorization": f"Bearer {ep['key']}"},
                       data=data, files={"file": (Path(path).name, f, mime)})
        _check(r)
        return r.json() if r.content.strip()[:1] in (b"{", b"[") else {"text": r.text}

    if not timed:
        return _with_retry(lambda: call(None))
    who = (ep["base_url"], ep["model"])
    tries = [_gran_ok[who]] if who in _gran_ok else list(GRANULARITIES)
    last = None
    for gran in tries:
        try:
            resp = _with_retry(lambda g=gran: call(g))
        except _Rejected as e:
            if who in _gran_ok:  # 已经试出能用的请求方式了，这次被拒是别的原因（比如这段音频有问题）：照实报错
                raise
            last = e
            continue
        if who not in _gran_ok:
            _gran_ok[who] = gran
            if gran != list(GRANULARITIES[0]):
                log(f"  {ep['model']} 不支持逐字时间，改用逐句时间")
        return resp
    raise _NoTimestamps(str(last))


SYSTEM = """你是逐字转写员。把音频里说出来的每一句话按原语言逐字写下来：不翻译、不总结、不润色，口语、方言照原样写；
不写音乐、音效、笑声之类的说明；听不清的地方按听到的写，不要编。日语、中文照常写，词和词之间不加空格，句末照常加标点。
按句子分段（一句话一段，长句在停顿处断开，每段不超过 8 秒；换人说话必须另起一段，不要把两个人的话合在同一段），每段给出开始和结束时间（相对这段音频开头，格式 MM:SS.ss）。
如果能分辨说话人，可选填 speaker（优先填节目信息里的角色名，认不出就填简短编号如「男1」「女1」「旁白」，拿不准可省略）。
只输出 JSON：{"language": "ISO 639-1 语言代码", "segments": [{"start": "MM:SS.ss", "end": "MM:SS.ss", "text": "...", "speaker": "可选"}]}
没有人说话就输出 {"language": "", "segments": []}。"""

SUBTITLE_CLEAN_NOTE = (
    "\n\n字幕习惯要求：\n"
    "- 只省略不含任何实际词汇的纯非语言发声（如无字拖长叫声「うわあああ」、纯喘气/舒气「ぷはぁー」、非对话应答的孤立哼声「ん？」），"
    "以及句首无词义的单音气声/惊叹（如「あっ」「おっ」「うわっ」后紧跟正句时只写正句，例如「あっ、うわっ！村雨！」只写「村雨！」）；\n"
    "- 绝对不要省略或改写任何带有实际词义的台词、呼救、哭喊、对话应答（如「うん」「ええ」「えっ？」）和歌词——"
    "哪怕是声嘶力竭哭着喊出来的或一闪而过的歌词喊声，也必须一字不差完整转写。"
)

VERBATIM_FILLER_NOTE = "\n\n逐字要求：口语、语气词、感叹词（如「あっ」「ん？」「うわっ」）均按实际听到的原样保留。"


VISUAL_NOTE = ("\n\n附有本段音频对应的参考画面拼图（按时间顺序排列）："
               "请结合画面分辨说话人的性别/年龄/形象、称呼（如姐姐/哥哥）、画面人名条/标题与是否在播 OP/ED；"
               "只转写实际听到的语音和歌词，不要把没人念出来的画面文字写进转写。")


CONTEXT_NOTE = ("\n\n节目信息（只用来写对人名、地名、专有名词的汉字写法：听到的名字照这里的写法写；"
                "具体称呼如姐姐/哥哥、人称和台词内容必须严格按实际听到的发音转写，不要受简介或后期设定影响改写听到的词；"
                "这里有、但音频里没说的名字不要加进去，听不清的照听到的写）：\n{context}")


def names_text(terms):
    """术语表里人工给的名字（手动加的、导入的）→ 给多模态大模型的名单：一行一个「原文（读音）」。
    只给原文和读音：译法、类型、备注是翻译用的，识别用不上，不占提示词。"""
    rows = []
    for t in terms or []:
        src = (t.get("src") or "").strip()
        if src:
            rows.append(src + (f"（{t['reading'].strip()}）" if (t.get("reading") or "").strip() else ""))
    return "\n".join(rows)


def _chat_audio_agy(ep, path, fmt, seconds, user, effort="", images=None):
    """通过本机 Antigravity CLI（agy acp）读取临时音频文件（及可选参考画面拼图）完成多模态语音识别。"""
    from ..llm import cli_backend
    from ..llm.client import FatalLLMError

    last_err = None
    for attempt in range(RETRIES + 1):
        check_cancel()
        try:
            text, u = cli_backend.call_cli(
                "agy",
                ep.get("command") or "",
                ep["model"],
                SYSTEM,
                user,
                images=images or None,
                audio=(path, fmt),
                effort=effort,
                timeout=max(180.0, float(seconds) * 2.5),
            )
            return text or "", u
        except Cancelled:
            raise
        except FatalLLMError as e:
            msg = str(e)
            if effort and any(w in msg.lower() for w in ("effort", "reasoning")) and getattr(e, "status", None) in (400, 422):
                log(f"  本机 CLI 不接受思考程度「{effort}」（{msg[:150]}），改为不设")
                effort = ""
                continue
            raise AsrApiError(msg) from e
        except Exception as e:
            last_err = e
            if attempt == RETRIES:
                break
            for _ in range(int(min(60, 3 * 2 ** attempt) * 4)):
                check_cancel()
                time.sleep(0.25)
    raise AsrApiError(f"Antigravity CLI 语音识别多次失败：{last_err}") from last_err


def _chat_audio(ep, path, fmt, language, seconds, context="", effort="", images=None, vocals_separated: bool = False, keep_fillers: bool = False, usage_dir=None):
    """多模态大模型（chat/completions + input_audio，或本机 Antigravity CLI）：返回 {"language", "segments": [...]}。
    context：节目说明（「资料」里填的，比如从网上贴的角色表），让模型写对人名（「犬川」不写成同一部剧里另一个人的「犬飼」）。
    images：可选参考画面拼图列表 [{"path", "label"}]。"""
    from ..core import usage as usage_mod
    from ..llm.client import parse_json

    user = f"这段音频长 {seconds:.1f} 秒（{int(seconds // 60):02d}:{seconds % 60:05.2f}）。语言：{language or '请自动判断'}。"
    user += VERBATIM_FILLER_NOTE if keep_fillers else SUBTITLE_CLEAN_NOTE
    if vocals_separated:
        user += "\n（说明：本段原声伴奏较强，已先去除背景音乐；若为歌声、OP/ED 或说唱请正常转写歌词。）"
    if images:
        user += VISUAL_NOTE
    if context.strip():
        user += CONTEXT_NOTE.format(context=context.strip())
    if ep.get("kind") == "agy":
        text, u = _chat_audio_agy(ep, path, fmt, seconds, user, effort=effort, images=images)
        usage_mod.record(usage_dir, purpose="asr", kind="agy", provider=ep.get("name") or "", model=ep.get("model") or "",
                         usage=u, images=len(images or []), audio=1)
    else:
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
        user_content: list[dict] = [{"type": "text", "text": user}]
        for img in images or []:
            if img.get("label"):
                user_content.append({"type": "text", "text": img["label"]})
            ib64 = base64.b64encode(Path(img["path"]).read_bytes()).decode()
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ib64}"}})
        user_content.append({"type": "input_audio", "input_audio": {"data": b64, "format": fmt}})
        body = {"model": ep["model"], "temperature": 0, "response_format": {"type": "json_object"},
                "max_tokens": max_out(seconds),
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": user_content}]}
        if (effort or "").strip():
            body["reasoning_effort"] = effort.strip()

        def call():
            with _client() as c:
                r = c.post(_url(ep, "/chat/completions"), headers={"Authorization": f"Bearer {ep['key']}"}, json=body)
            if r.status_code == 400 and "response_format" in r.text and "response_format" in body:
                body.pop("response_format")  # 有的接口不支持 JSON 模式
                raise _Retry("不支持 JSON 模式，去掉再试")
            if r.status_code == 400 and "max_tokens" in r.text and "max_tokens" in body:
                body.pop("max_tokens")
                raise _Retry("不支持 max_tokens，去掉再试")
            if r.status_code in (400, 422) and "reasoning" in r.text.lower() and "reasoning_effort" in body:
                body.pop("reasoning_effort")
                raise _Retry("不支持 reasoning_effort，去掉再试")
            _check(r)
            return r.json()
        try:
            resp = _with_retry(call)
        except _NoTimestamps as e:
            raise AsrApiError(f"语音识别接口报错：{e}") from e
        usage_mod.record(usage_dir, purpose="asr", kind=ep.get("kind") or "openai", provider=ep.get("name") or "",
                         model=ep.get("model") or "", usage=resp.get("usage"), images=len(images or []), audio=1)
        used = (resp.get("usage") or {}).get("prompt_tokens")
        text_tokens = (len(SYSTEM) + len(user)) * 1.5
        if used is not None and seconds >= GUARD_SECONDS and used < text_tokens + seconds * MIN_AUDIO_TOKENS:
            raise AsrApiError(f"接口没有收到音频（{seconds:.0f} 秒音频 + 提示词只计了 {used} 个输入 token）：这个接口 / 中转不支持音频输入，"
                              "模型会凭空编一段话或者什么也不给。请换支持音频的接口（例如 Gemini 官方接口）")
        choice = (resp.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") == "length":
            raise _Truncated(f"{seconds:.0f} 秒的音频写到输出上限（{body.get('max_tokens')} token）被截断")
    try:
        return parse_json(text)
    except Exception as e:
        raise AsrApiError(f"模型返回的不是 JSON：{text[:200]}") from e


def max_out(seconds):
    """多模态大模型识别这么长的音频，输出上限（max_tokens）设多少。"""
    return int(OUT_BASE + seconds * OUT_PER_SEC)


def _ts(v):
    """时间：数字（秒）或 “MM:SS.ss” / “HH:MM:SS.ss”。"""
    if isinstance(v, (int, float)):
        return float(v)
    parts = str(v).strip().replace("：", ":").split(":")
    try:
        sec = 0.0
        for p in parts:
            sec = sec * 60 + float(p)
        return sec
    except ValueError:
        return None


# ---------------- 一块的结果 → 段（绝对时间） ----------------
def _lang_code(name):
    if not name:
        return None
    name = str(name).strip().lower()
    return LANG_NAMES.get(name, name if len(name) <= 3 else None)


def _apply_onset_shift(words: list[dict], shift_s: float, floor_t: float) -> None:
    """对存在系统性开口滞后的云端转写模型做温和边沿前移补偿（绝不越过前词结尾或倒置起止）。"""
    if not words or abs(shift_s) < 1e-4:
        return
    prev_e = floor_t
    for w in words:
        ns = max(prev_e, float(w["s"]) + shift_s)
        if ns < float(w["e"]) - 0.015:
            w["s"] = round(ns, 3)
        prev_e = float(w["e"])


def _repair_collapsed_words_local(words: list[dict]) -> bool:
    """检测并修补单段内的词级时间戳坍缩（连续 >=4 词起止相同或时长近 0，常见于云端切片接缝）。
    若发现严重坍缩且可按两端锚点线性插值则就地修补，返回是否存在坍缩。"""
    n = len(words)
    if n < 4:
        return False
    collapsed_any = False
    i = 0
    while i < n:
        if float(words[i]["e"]) - float(words[i]["s"]) > 0.005:
            i += 1
            continue
        j = i
        while j + 1 < n and (
            float(words[j + 1]["e"]) - float(words[j + 1]["s"]) <= 0.005
            or abs(float(words[j + 1]["s"]) - float(words[i]["s"])) <= 0.005
        ):
            j += 1
        if j - i + 1 >= 4:
            collapsed_any = True
            lo_t = float(words[i - 1]["e"]) if i > 0 else float(words[i]["s"])
            hi_t = float(words[j + 1]["s"]) if (j + 1) < n else max(lo_t + 0.12 * (j - i + 1), float(words[j]["e"]))
            if hi_t > lo_t + 0.05:
                weights = [max(1, len(str(words[k].get("w") or "").strip())) for k in range(i, j + 1)]
                tot = sum(weights)
                cur = lo_t
                for k, wt in zip(range(i, j + 1), weights):
                    nxt = cur + (hi_t - lo_t) * (wt / tot)
                    words[k]["s"] = round(cur, 3)
                    words[k]["e"] = round(nxt, 3)
                    cur = nxt
        i = j + 1
    return collapsed_any


def _from_verbose(resp, t0, onset_shift: float = 0.0):
    """verbose_json：逐句时间 + （有的话）逐词时间与说话人。词按中点分到句子里。"""
    segs = []
    for s in resp.get("segments") or []:
        text = (s.get("text") or "").strip()
        if text:
            seg = {"start": round(float(s["start"]) + t0, 3), "end": round(float(s["end"]) + t0, 3),
                   "text": text, "words": [], "timing": "segment"}
            spk = _norm_speaker(s.get("speaker") if s.get("speaker") is not None else (s.get("speaker_id") or s.get("speakerId")))
            if spk:
                seg["speaker"] = spk
            segs.append(seg)
    words = []
    for w in resp.get("words") or []:
        wt = w.get("word") if w.get("word") is not None else w.get("text", "")
        if not str(wt).strip():
            continue
        item = {"w": str(wt), "s": round(float(w["start"]) + t0, 3), "e": round(float(w["end"]) + t0, 3)}
        spk = _norm_speaker(w.get("speaker") if w.get("speaker") is not None else (w.get("speaker_id") or w.get("speakerId")))
        if spk:
            item["speaker"] = spk
        words.append(item)
    if onset_shift and words:
        _apply_onset_shift(words, onset_shift, t0)
    if words:
        from . import segment

        _repair_collapsed_words_local(words)
        words = segment.normalize_word_punct(words)
    if not segs and words:  # 只有逐词时间：在说话人切换、停顿或句末标点处断句
        groups = [[words[0]]]
        for prev, w in zip(words, words[1:]):
            p_spk, c_spk = prev.get("speaker", ""), w.get("speaker", "")
            spk_change = bool(p_spk and c_spk and p_spk != c_spk)
            if spk_change or w["s"] - prev["e"] > PAUSE or prev["w"].strip()[-1:] in "。！？!?.":
                groups.append([])
            groups[-1].append(w)
        out_segs = []
        for g in groups:
            spk = next((x.get("speaker", "") for x in g if x.get("speaker")), "")
            clean_g = [{"w": x["w"], "s": x["s"], "e": x["e"]} for x in g]
            seg = {"start": clean_g[0]["s"], "end": clean_g[-1]["e"],
                   "text": _join([x["w"] for x in clean_g]), "words": clean_g, "timing": "word"}
            if spk:
                seg["speaker"] = spk
            out_segs.append(seg)
        return out_segs
    for w in words:
        m = (w["s"] + w["e"]) / 2
        best = min(segs, key=lambda s: 0 if s["start"] <= m <= s["end"] else min(abs(m - s["start"]), abs(m - s["end"])))
        best["words"].append(w)
    for si, s in enumerate(segs):
        if s["words"]:
            s["timing"] = "word"
            if not s.get("speaker"):
                spk = next((w.get("speaker", "") for w in s["words"] if w.get("speaker")), "")
                if spk:
                    s["speaker"] = spk
            s["words"] = [{"w": w["w"], "s": w["s"], "e": w["e"]} for w in s["words"]]
            if not s["text"]:
                s["text"] = _join([w["w"] for w in s["words"]])
        if s.get("text"):
            from . import segment

            m_lead = segment._LEAD_CLOSE_PUNCT.match(s["text"])
            if m_lead and m_lead.group(3).strip():
                if si > 0 and segs[si - 1].get("text") and segs[si - 1]["text"][-1:] not in "、。，,;!！？?；：":
                    segs[si - 1]["text"] += m_lead.group(2)
                s["text"] = m_lead.group(3).lstrip()
    return segs


def _from_elevenlabs(resp, t0, keep_fillers: bool = False):
    """解析 ElevenLabs Scribe v2/v3 返回的 words[]（含 type: word/spacing/audio_event 与 speaker_id）。"""
    raw_words = resp.get("words") or []
    words: list[dict] = []
    pending_space = False
    for item in raw_words:
        wtype = (item.get("type") or "word").strip().lower()
        txt = str(item.get("text") if item.get("text") is not None else item.get("word", ""))
        if wtype == "spacing":
            pending_space = True
            continue
        if wtype == "audio_event":
            if not keep_fillers:
                continue
        txt_s = txt.strip()
        if not txt_s:
            continue
        s_t = round(float(item.get("start", 0.0)) + t0, 3)
        e_t = round(float(item.get("end", s_t)) + t0, 3)
        spk = _norm_speaker(item.get("speaker_id") or item.get("speaker"))
        # 孤立标点粘回前一个词
        if words and re.fullmatch(r"[。、！？!?….,;:」』）\])]+", txt_s) and s_t - words[-1]["e"] < PUNCT_GAP:
            words[-1]["w"] += txt_s
            words[-1]["e"] = max(words[-1]["e"], e_t)
            pending_space = False
            continue
        w_text = (" " + txt_s) if (pending_space and words and re.match(r"[A-Za-z0-9]", txt_s[:1])) else txt_s
        pending_space = False
        w_obj = {"w": w_text, "s": s_t, "e": max(s_t, e_t)}
        if spk:
            w_obj["speaker"] = spk
        words.append(w_obj)

    if not words:
        txt_all = (resp.get("text") or "").strip()
        return [{"start": round(t0, 3), "end": round(t0 + 1.0, 3), "text": txt_all, "words": [], "timing": "segment"}] if txt_all else []

    _apply_onset_shift(words, -0.02, t0)
    collapsed = _repair_collapsed_words_local(words)

    groups = [[words[0]]]
    for prev, w in zip(words, words[1:]):
        p_spk, c_spk = prev.get("speaker", ""), w.get("speaker", "")
        spk_change = bool(p_spk and c_spk and p_spk != c_spk)
        if spk_change or w["s"] - prev["e"] > PAUSE or prev["w"].strip()[-1:] in "。！？!?.":
            groups.append([])
        groups[-1].append(w)

    segs = []
    for g in groups:
        spk = next((x.get("speaker", "") for x in g if x.get("speaker")), "")
        clean_g = [{"w": x["w"], "s": x["s"], "e": x["e"]} for x in g]
        seg = {
            "start": clean_g[0]["s"],
            "end": clean_g[-1]["e"],
            "text": _join([x["w"] for x in clean_g]),
            "words": clean_g,
            "timing": "word",
        }
        if spk:
            seg["speaker"] = spk
        if collapsed:
            seg["_collapsed"] = True
        segs.append(seg)
    return segs


_MOSS_SPK_PREFIX_RE = re.compile(
    r"^\s*(?:\[\s*(S\d+|SPEAKER[_\s-]*\d+)\s*\]|<\|(S\d+)\|>|(?:Speaker|说话人)\s*(\d+)\s*[:：])\s*",
    re.I,
)
_MOSS_LINE_RE = re.compile(
    r"^\s*\[\s*(\d+(?::\d{2})*(?:\.\d+)?)\s*[-–~]\s*(\d+(?::\d{2})*(?:\.\d+)?)\s*\]\s*(.+?)\s*$"
)


def _strip_moss_speaker(text: str) -> tuple[str, str]:
    """从 MOSS 文本开头剥离内联说话人标记（如 [S01] / <|S01|>），返回 (speaker, clean_text)。"""
    m = _MOSS_SPK_PREFIX_RE.match(text or "")
    if not m:
        return "", (text or "").strip()
    raw_spk = next((g for g in m.groups() if g), "")
    return _norm_speaker(raw_spk), (text[m.end():]).strip()


def _from_moss(resp, t0: float, chunk_dur: float):
    """解析 MOSS Pro / MOSS-Transcribe-Diarize 的 verbose_json（segments）或内联时间戳文本。"""
    segs = []
    raw_segs = resp.get("segments") or []
    if raw_segs:
        for s in raw_segs:
            raw_txt = (s.get("text") or "").strip()
            spk_inline, clean_txt = _strip_moss_speaker(raw_txt)
            if not clean_txt:
                continue
            spk = _norm_speaker(s.get("speaker") or s.get("speaker_id") or spk_inline)
            a = max(0.0, float(s.get("start", 0.0)))
            b = min(chunk_dur, max(a + 0.1, float(s.get("end", a + 1.0))))
            seg = {"start": round(t0 + a, 3), "end": round(t0 + b, 3), "text": clean_txt, "words": [], "timing": "segment"}
            if spk:
                seg["speaker"] = spk
            segs.append(seg)
        return segs

    # 仅返回 text（例如 "[0.00 - 4.25] [S01] ..."）
    raw_text = (resp.get("text") or "").strip()
    if not raw_text:
        return []
    for line in raw_text.splitlines():
        m = _MOSS_LINE_RE.match(line)
        if not m:
            continue
        a = _ts(m.group(1))
        b = _ts(m.group(2))
        if a is None or b is None or a > chunk_dur + 2:
            continue
        spk, clean_txt = _strip_moss_speaker(m.group(3))
        if not clean_txt:
            continue
        b = min(chunk_dur, max(a + 0.1, b))
        seg = {"start": round(t0 + max(0.0, a), 3), "end": round(t0 + b, 3), "text": clean_txt, "words": [], "timing": "segment"}
        if spk:
            seg["speaker"] = spk
        segs.append(seg)
    if segs:
        return segs
    spk, clean_txt = _strip_moss_speaker(raw_text)
    if not clean_txt:
        return []
    seg = {"start": round(t0, 3), "end": round(t0 + chunk_dur, 3), "text": clean_txt, "words": [], "timing": "segment"}
    if spk:
        seg["speaker"] = spk
    return [seg]


def _script_mismatch(segs: list[dict], language: str | None) -> bool:
    """检测 MOSS 跨语种错译幻觉（如英文素材被错转成日语假名/汉字，或日语素材被错转成纯韩文）。"""
    code = (language or "").strip().lower().split("-")[0]
    if not code or code == "auto":
        return False
    text = "".join(re.sub(r"\s+", "", s.get("text") or "") for s in segs)
    if len(text) < 12:
        return False
    n = len(text)
    cjk_kana = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", text))
    kana = len(re.findall(r"[\u3040-\u30ff]", text))
    hangul = len(re.findall(r"[\uac00-\ud7af]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if code in ("en", "de", "fr", "es", "it", "pt"):
        return (cjk_kana / n) > 0.45
    if code == "ja":
        # 目标日语但整块输出纯韩文、纯拉丁文，或超过 14 字纯汉字且完全不含任何假名（常见中译幻觉）
        return (hangul / n) > 0.35 or (latin / n > 0.85 and cjk_kana == 0) or (n >= 14 and kana == 0 and (cjk_kana / n) > 0.7)
    if code in ("zh", "yue"):
        return ((kana + hangul) / n) > 0.35
    return False


_OPEN_PUNCT = frozenset("「『（([{\"“‘《〈【〔")


def _reattach_punct_to_words(text: str, words: list[dict]) -> list[dict]:
    """将原文中的标点（、。！？「」,.!? 等）无损挂回对齐/合成后的词序列上，
    使后续 SBD + 文节 DP 既保留完整标点又能利用标点边界断句。"""
    if not text or not words:
        return words
    out = [dict(w) for w in words]
    pos = 0
    low_text = text.lower()
    for i, item in enumerate(out):
        tok = str(item.get("w") or "")
        if not tok:
            continue
        idx = text.find(tok, pos)
        if idx < 0:
            idx = low_text.find(tok.lower(), pos)
        if idx < 0:
            continue
        gap = text[pos:idx]
        if gap:
            # 跳过纯空白，按开/闭标点分别挂到后词前缀或前词后缀
            stripped = "".join(ch for ch in gap if not ch.isspace())
            if stripped:
                # 找到连续后缀闭标点与前缀开标点的分界
                split_k = len(stripped)
                while split_k > 0 and stripped[split_k - 1] in _OPEN_PUNCT:
                    split_k -= 1
                tail_p, head_p = stripped[:split_k], stripped[split_k:]
                if tail_p:
                    if i > 0:
                        out[i - 1]["w"] = str(out[i - 1]["w"]) + tail_p
                    else:
                        item["w"] = tail_p + str(item["w"])
                if head_p:
                    item["w"] = head_p + str(item["w"])
        pos = idx + len(tok)
    tail = "".join(ch for ch in text[pos:] if not ch.isspace())
    if tail and out:
        out[-1]["w"] = str(out[-1]["w"]) + tail
    return out


def _synth_words_from_envelope(seg: dict, w: Wav, language: str, offset: float) -> list[dict]:
    """当本机强制对齐不可用时，按人声轨 50ms 能量分布为超长 MOSS 段生成加权词级时间戳，
    使 SBD + 文节 DP 仍能把段内停顿准确切开。"""
    from . import qwen3_align

    text = (seg.get("text") or "").strip()
    units = qwen3_align.segment_units(text, language)
    if not units:
        return []
    a_rel = max(0.0, float(seg["start"]) - offset)
    b_rel = max(a_rel + 0.1, float(seg["end"]) - offset)
    i0, j0 = w._range(a_rel, b_rel)
    seg_db = w.db[i0:j0]
    thr = max(-45.0, w.floor + 12.0)
    active_f = [i0 + k for k in range(len(seg_db)) if seg_db[k] > thr]
    weights = [max(1, len(u)) for u in units]
    tot_w = sum(weights)
    words = []
    if len(active_f) >= len(units):
        # 将活跃人声帧按字数比例分配给各词，静音帧自然变成词间停顿！
        acc = 0
        for u, wt in zip(units, weights):
            f_a = active_f[min(len(active_f) - 1, int(acc * len(active_f) / tot_w))]
            acc += wt
            f_b = active_f[min(len(active_f) - 1, max(0, int(acc * len(active_f) / tot_w) - 1))] + 1
            words.append({"w": u, "s": round(f_a * HOP + offset, 3), "e": round(f_b * HOP + offset, 3)})
    else:
        cur = float(seg["start"])
        span = float(seg["end"]) - cur
        for u, wt in zip(units, weights):
            nxt = cur + span * (wt / tot_w)
            words.append({"w": u, "s": round(cur, 3), "e": round(nxt, 3)})
            cur = nxt
    return words


def _align_long_moss_segments(segs: list[dict], wav_path, w: Wav, language: str, c: dict, offset: float) -> list[dict]:
    """MOSS 段级保留 + 长段按需局部对齐：
    - 正常短段（<=7.0s 且字数合规）直接保留 MOSS 原生段级时间与说话人；
    - 超过字幕上限的长段仅对该段局部运行本机 Qwen3 强制对齐（不可用时退回人声包络分配词时），
      拿到逐词时间后交由后续 SBD + 文节 DP 拆成自然字幕句并继承说话人标签。"""
    from . import forced_align

    cjk = (language or "").lower().split("-")[0] in ("ja", "zh", "yue", "ko") or bool(_JA_KANA_RE.search("".join(s["text"] for s in segs[:20])))
    lim_dur = 7.0
    lim_chars = 32 if cjk else 85

    out = [dict(s) for s in segs]
    long_idxs = [
        i for i, s in enumerate(out)
        if not s.get("words") and ((s["end"] - s["start"]) > lim_dur or len(s["text"]) > lim_chars)
    ]
    if not long_idxs:
        return out

    qwen_ok = 0
    env_ok = 0
    aligner_dead = False
    for idx in long_idxs:
        s = out[idx]
        lo = max(offset, s["start"] - 0.3)
        hi = min(offset + w.duration, s["end"] + 0.3)
        got_words = False
        if not aligner_dead:
            sub = [dict(s)]
            try:
                n_al = forced_align.align_subset(
                    sub, wav_path, language=language, c=c, offset=offset,
                    min_start_s=lo, max_end_s=hi, strict_bounds=True,
                )
                if n_al and sub[0].get("words"):
                    out[idx]["start"] = sub[0]["start"]
                    out[idx]["end"] = sub[0]["end"]
                    out[idx]["words"] = _reattach_punct_to_words(s["text"], sub[0]["words"])
                    out[idx]["timing"] = "word"
                    qwen_ok += 1
                    got_words = True
            except Exception as e:
                aligner_dead = True
                log(f"MOSS 长段本机对齐不可用（{e}），改用人声能量包络切词")
        if not got_words:
            ws = _synth_words_from_envelope(s, w, language, offset)
            if ws:
                out[idx]["words"] = _reattach_punct_to_words(s["text"], ws)
                out[idx]["timing"] = "word"
                env_ok += 1
    if qwen_ok or env_ok:
        log(f"MOSS 长段按需拆解：保留 {len(out) - len(long_idxs)} 段原生段级，长段补逐词 {len(long_idxs)} 段"
            f"（本机强制对齐 {qwen_ok}，包络估算 {env_ok}）")
    return out


def _repair_collapsed_spans(segs: list[dict], wav_path, language: str, c: dict, offset: float) -> list[dict]:
    """若云端转写（如 ElevenLabs Scribe 接缝处）出现被标记 _collapsed 的词级时间戳坍缩段，
    用本机强制对齐就地修复该段逐词时间。"""
    out = [dict(s) for s in segs]
    bad_idxs = [i for i, s in enumerate(out) if s.pop("_collapsed", False)]
    if not bad_idxs:
        return out
    from . import forced_align

    fixed = 0
    for idx in bad_idxs:
        s = out[idx]
        lo = max(offset, (out[idx - 1]["end"] if idx > 0 else s["start"] - 2.0))
        hi = (out[idx + 1]["start"] if idx + 1 < len(out) else s["end"] + 2.0)
        if hi - lo < 0.35:
            continue
        sub = [dict(s)]
        try:
            if forced_align.align_subset(sub, wav_path, language=language, c=c, offset=offset,
                                         min_start_s=lo, max_end_s=hi, strict_bounds=True) and sub[0].get("words"):
                out[idx]["start"] = sub[0]["start"]
                out[idx]["end"] = sub[0]["end"]
                out[idx]["words"] = _reattach_punct_to_words(s["text"], sub[0]["words"])
                out[idx]["timing"] = "word"
                fixed += 1
        except Exception:
            break
    if fixed:
        log(f"接缝坍缩修补：用本机强制对齐修复 {fixed}/{len(bad_idxs)} 段云端词级时间")
    return out


def _join(ws):
    """字连成句：拉丁文字之间加空格，日文 / 中文直接连。"""
    out = ""
    for w in ws:
        w = w.strip() if not w.startswith(" ") else w
        if out and re.match(r"[A-Za-z0-9]", w[:1] or "") and re.search(r"[A-Za-z0-9,.!?]$", out):
            out += " "
        out += w
    return out.strip()


_CJK = "々぀-ヿ㐀-鿿！-～、。"
_CJK_SPACE = re.compile(f"(?<=[{_CJK}]) +(?=[{_CJK}])")


def _from_chat(resp, t0, seconds):
    segs = []
    for s in resp.get("segments") or []:
        a, b, text = _ts(s.get("start")), _ts(s.get("end")), (s.get("text") or "").strip()
        text = _CJK_SPACE.sub("", text)  # 模型偶尔把日语按词分开写（「見 た とこ 普通 の ガキ」）：字之间的空格去掉，英文单词之间的照留
        if a is None or not text or a > seconds + 2:
            continue
        b = b if b is not None and b > a else a + max(0.5, len(text) * 0.12)
        seg = {"start": round(t0 + max(0.0, a), 3), "end": round(t0 + min(seconds, b), 3), "text": text,
               "words": [], "timing": "segment"}
        spk = (s.get("speaker") or "").strip()
        if spk:
            seg["speaker"] = spk
        segs.append(seg)
    return segs


def _clip_to(seg, lo, hi):
    """只留归这块的部分：有逐词时间时按每个字的中点切开；只有整句时间时，和这块沾边就留下
    （两块对同一句的时间估计会有出入，按中点分可能两边都不要它；两边都留下的，由 stitch 按文字去重）。"""
    if seg["words"]:
        ws = [w for w in seg["words"] if lo <= (w["s"] + w["e"]) / 2 < hi]
        if not ws:
            return None
        if len(ws) == len(seg["words"]):
            return seg
        return dict(seg, start=ws[0]["s"], end=ws[-1]["e"], text=_join([w["w"] for w in ws]), words=ws)
    return seg if seg["start"] < hi and seg["end"] > lo else None


def stitch(parts):
    """parts：[(归这块的开始, 归这块的结束, 段列表)]，按时间拼起来，去掉切点附近重复的段。"""
    from rapidfuzz import fuzz

    from ..textutil import norm

    cuts = [lo for lo, _, _ in parts[1:]]
    out = []  # [(part_idx, seg)]
    for k, (lo, hi, segs) in enumerate(parts):
        lo = -1e9 if k == 0 else lo
        hi = 1e9 if k == len(parts) - 1 else hi
        out += [(k, s) for s in (_clip_to(s, lo, hi) for s in segs) if s]
    out.sort(key=lambda item: (item[1]["start"], item[1]["end"]))
    kept = []  # [(part_idx, seg)]
    for k, s in out:
        pk, p = kept[-1] if kept else (-1, None)
        near = any(abs(s["start"] - c) < OVERLAP + 3 for c in cuts)
        a, b = norm(p["text"]) if p else "", norm(s["text"])
        same = a and b and (fuzz.ratio(a, b) >= 80 or (min(len(a), len(b)) >= 2 and fuzz.partial_ratio(a, b) >= 90))
        if not same and p and near and pk != k and a and b:
            # 跨切口重叠区的异写重复（如一块听成「そっかよ。」、另一块听成「またそれかよ！」）：
            # 仅当来自不同切片、时间显著重叠（>=50% 且 >=0.4s）且字面或日语读音较接近时去重
            ov = min(p["end"], s["end"]) - max(p["start"], s["start"])
            min_dur = min(p["end"] - p["start"], s["end"] - s["start"])
            if ov >= 0.4 and min_dur > 0 and ov >= 0.5 * min_dur:
                if fuzz.ratio(a, b) >= 55 or (min(len(a), len(b)) >= 3 and fuzz.partial_ratio(a, b) >= 75):
                    same = True
                elif _JA_KANA_RE.search(p["text"]) or _JA_KANA_RE.search(s["text"]):
                    ra, rb = _ja_hira_reading(a), _ja_hira_reading(b)
                    if ra and rb and (fuzz.ratio(ra, rb) >= 60 or (min(len(ra), len(rb)) >= 3 and fuzz.partial_ratio(ra, rb) >= 80)):
                        same = True
        if p and near and s["start"] < p["end"] + 0.5 and same:
            if len(norm(s["text"])) > len(norm(p["text"])):
                kept[-1] = (k, s)
            continue
        kept.append((k, s))
    return [s for _, s in kept]


# ---------------- 入口 ----------------
def _cached(cache_dir, key, fn):
    path = Path(cache_dir) / "asr_api" / f"{key}.json" if cache_dir else None
    if path and env.cache_valid(path):
        return json.loads(path.read_text(encoding="utf-8")), True
    out = fn()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out, False


def _run_parallel(jobs, fn, on_done):
    """并发跑 jobs（每个 fn(job) 在工作线程里），主线程每 0.25 秒检查一次取消；on_done(job, 结果) 在主线程里调用。
    取消或出错时，工作线程在下一次检查时停下（正在传的那一块传完为止），排队的不再开始。"""
    user = env.cancel_event()
    stop = threading.Event()
    fresh = env.fresh()

    def work(job):
        env.set_cancel(stop)
        env.set_fresh(fresh)
        return fn(job)

    pool = ThreadPoolExecutor(max_workers=PARALLEL)
    futs = {pool.submit(work, j): j for j in jobs}
    try:
        pending = set(futs)
        while pending:
            if user is not None and user.is_set():
                raise Cancelled()
            done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            for f in done:
                on_done(futs[f], f.result())
    except BaseException:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)


def chunk_seconds(c: dict, ep: dict) -> float:
    """每块上传多长：设置里填了就用（限制在 30 秒 ~ 25 分钟）；没填（0）按接口自动选。"""
    v = float(c.get("api_chunk_seconds") or 0)
    if v > 0:
        return min(max(v, CHUNK_RANGE[0]), CHUNK_RANGE[1])
    kind = (c.get("api_kind") or "transcribe").strip().lower()
    if kind == "elevenlabs":
        return CHUNK_ELEVENLABS
    return CHUNK_SHORT if ("openrouter.ai" in (ep.get("base_url") or "") or ep.get("kind") == "agy") else CHUNK


def choose_hybrid_track(orig_w: Wav, vocal_w: Wav, a: float, b: float, bgm_db_threshold: float = 4.5) -> str:
    """自适应双轨选择：比较 [a, b] 内原声与人声分离轨的能量差。
    若原声能量显著高于人声轨（平均高出 bgm_db_threshold dB 以上），说明 BGM/音效/歌声干扰重，选用人声轨（'vocals'）；
    否则人声本身清晰，优先用原声（'orig'）以保留自然音色、气声与哭喊细节。"""
    i0, j0 = orig_w._range(a, b)
    i1, j1 = vocal_w._range(a, b)
    o_seg = orig_w.db[i0:j0]
    v_seg = vocal_w.db[i1:j1]
    n = min(len(o_seg), len(v_seg))
    if n < 4:
        return "vocals"
    # 仅在有声音的帧（原声高于 -45 dB）上统计原声与人声的能量差
    mask = o_seg[:n] > -45.0
    if not mask.any():
        return "orig"
    diff = float(np.median(o_seg[:n][mask] - v_seg[:n][mask]))
    return "vocals" if diff >= bgm_db_threshold else "orig"


def transcribe(wav, c: dict, ep: dict, language=None, offset=0.0, duration=0.0, junk=(), cache_dir=None,
               timing_ep=None, local_ref=None, video_path=None, orig_wav=None):
    """c 是 AsrCfg 的 dict，ep 是 Config.endpoint("asr")。返回 (语音段列表, 检测到的语言)，和 asr.transcribe 一样。
    duration 只为和本地后端同样的签名（进度按 wav 实际长度算）。
    video_path：开启 api_visual 时用于抽取低帧率画面拼图；orig_wav：hybrid 模式下用于按块自适应选择原声或人声轨。"""
    kind = c.get("api_kind", "transcribe")
    context = (c.get("context") or "").strip() if kind == "gemini" else ""  # 节目说明 + 术语表里的名字：多模态大模型用
    names = names_text(c.get("names")) if kind == "gemini" else ""
    if names:
        context = (context + "\n\n" if context else "") + "人名、地名、专有名词（原文（读音））：\n" + names
    phrases = _glossary_phrases(c.get("names"), limit=10000) if kind in ("transcribe", "elevenlabs") else []
    diarize = bool(c.get("api_diarize", True))
    keep_fillers = bool(c.get("keep_fillers", False))
    ep_kind = ep.get("kind", "openai")
    if ep_kind not in ("openai", "agy"):
        raise AsrApiError(f"云端语音识别不支持本机 CLI（{ep_kind}），请选择 OpenAI 兼容接口或 Antigravity CLI")
    if ep_kind == "agy":
        if kind != "gemini":
            raise AsrApiError("Antigravity CLI 仅支持「多模态大模型」模式的语音识别，不支持其它转写接口；请切换为多模态大模型，或选择 OpenAI 兼容接口")
        if not ep.get("model"):
            raise AsrApiError("云端语音识别缺少模型名：请填写可用的 Gemini 模型")
    else:
        if not ep.get("key") or not ep.get("model"):
            raise AsrApiError("云端语音识别没有可用的接口：请在「设置」里添加接口并设置 API Key，再在流程页选它")
        _gran_ok.pop((ep["base_url"], ep["model"]), None)  # 每次运行重新试一下支持哪种时间（接口可能升级了）
    w = Wav(wav)
    orig_w = Wav(orig_wav) if (kind == "gemini" and orig_wav and str(orig_wav) != str(wav)) else None
    use_visual = bool(c.get("api_visual")) and kind == "gemini" and bool(video_path)
    vis_interval = float(c.get("api_visual_interval") or 5.0)
    total = w.duration
    size = chunk_seconds(c, ep)
    chunks = plan_chunks(total, w.quiet, size, None, min(SEARCH, size / 4))
    mode_notes = []
    if use_visual:
        mode_notes.append(f"附画面参考/{vis_interval:g}s")
    if orig_w is not None:
        mode_notes.append("原声+人声自适应双轨")
    if kind in ("elevenlabs", "moss") or (kind == "transcribe" and _is_openrouter_mai(ep)):
        if diarize:
            mode_notes.append("说话人分离")
        if phrases and kind in ("transcribe", "elevenlabs"):
            mode_notes.append(f"术语偏置/{len(phrases)}词")
    note_s = f"，{'，'.join(mode_notes)}" if mode_notes else ""
    kind_lbl = KIND_LABELS.get(kind, kind)
    log(f"云端语音识别：{ep.get('name') or ep.get('base_url') or ep_kind} · {ep['model']}（{kind_lbl}{note_s}），"
        f"{total / 60:.1f} 分钟切成 {len(chunks)} 块{'识别' if ep_kind == 'agy' else '上传'}（每块约 {size / 60:g} 分钟）")
    # 取消时还在上传的工作线程可能开着块文件（Windows 删不掉）：清理失败不报错，留给系统临时目录
    tmp = tempfile.TemporaryDirectory(prefix="nyasub-asr-", ignore_cleanup_errors=True)
    state = {"timed": True, "lang": None, "done": 0.0, "hits": 0, "calls": 0, "orig_chunks": 0, "vocal_chunks": 0}
    lock = threading.Lock()
    effort = (c.get("api_effort") or "").strip() if kind == "gemini" else ""
    ep_id = ep["base_url"] if ep_kind == "openai" else f"cli:{ep_kind}"

    def key_of(path, extra):
        h = hashlib.sha1(Path(path).read_bytes()).hexdigest()
        return hashlib.sha1(json.dumps([PROMPT_V, kind, ep_id, ep["model"], language, extra, h]).encode()).hexdigest()

    def one(a, b, timed):
        """识别 [a, b] 这一段（相对 wav 开头），返回 (段列表（相对 wav 开头）, 语言)。"""
        chosen_wav = wav
        vocals_sep = False
        if orig_w is not None:
            pick = choose_hybrid_track(orig_w, w, a, b)
            chosen_wav = orig_wav if pick == "orig" else wav
            vocals_sep = (pick == "vocals")
            with lock:
                state["orig_chunks" if pick == "orig" else "vocal_chunks"] += 1
        path, f = _encode(chosen_wav, a, b, Path(tmp.name) / f"{a:09.3f}", "wav" if kind == "gemini" else "flac")
        grids = []
        if use_visual:
            from . import asr_visual

            grids = asr_visual.extract_chunk_grids(video_path, a + offset, b + offset,
                                                   Path(tmp.name) / f"vis_{a:09.3f}", interval=vis_interval)
        try:
            if kind == "gemini":
                extra = ["chat", "fillers:1" if keep_fillers else "fillers:0v2"]
                if context:
                    extra.append(hashlib.sha1(context.encode()).hexdigest())
                if effort:
                    extra.append(f"effort:{effort}")
                if grids:
                    extra.append(f"vis:{vis_interval:g}:{len(grids)}")
                try:
                    resp, hit = _cached(cache_dir, key_of(path, extra),
                                        lambda: _chat_audio(ep, path, f, language, b - a, context, effort=effort,
                                                            images=grids, vocals_separated=vocals_sep, keep_fillers=keep_fillers,
                                                            usage_dir=Path(cache_dir).parent if cache_dir and Path(cache_dir).name == "llm_cache" else None))
                except _Truncated as e:
                    if b - a < SPLIT_MIN * 2:
                        raise AsrApiError(f"语音识别：{e}，这一块已经很短，没法再切") from e
                    m = w.quiet(a + (b - a) * 0.4, a + (b - a) * 0.6)  # 切在中间附近最安静的地方
                    log(f"{a:.0f}–{b:.0f} 秒：{e}，切成两块重新识别")
                    s1, l1 = one(a, m, timed)
                    s2, l2 = one(m, b, timed)
                    return s1 + s2, l1 or l2
                segs, lang = _from_chat(resp, a, b - a), resp.get("language")
            elif kind == "elevenlabs":
                extra = ["elevenlabs", f"d:{int(diarize)}"]
                if phrases:
                    extra.append("p:" + hashlib.sha1("\n".join(phrases).encode()).hexdigest()[:12])
                resp, hit = _cached(
                    cache_dir, key_of(path, extra),
                    lambda: _transcribe_elevenlabs(ep, path, f, language, diarize=diarize, phrases=phrases),
                )
                segs = _from_elevenlabs(resp, a, keep_fillers=keep_fillers)
                lang = resp.get("language_code") or resp.get("language")
            elif kind == "moss":
                extra = ["moss", "v1"]
                resp, hit = _cached(
                    cache_dir, key_of(path, extra),
                    lambda: _transcribe_moss(ep, path, f, language, temperature=0.0),
                )
                segs = _from_moss(resp, a, b - a)
                if language and _script_mismatch(segs, language):
                    log(f"{a:.0f}–{b:.0f} 秒：MOSS 输出文字与目标语言「{language}」不符，自动重转一次…")
                    resp2, hit2 = _cached(
                        cache_dir, key_of(path, extra + ["retry1"]),
                        lambda: _transcribe_moss(ep, path, f, language, temperature=0.2),
                    )
                    segs2 = _from_moss(resp2, a, b - a)
                    if not _script_mismatch(segs2, language):
                        segs, resp, hit = segs2, resp2, hit2
                    else:
                        log(f"{a:.0f}–{b:.0f} 秒：MOSS 重转后文字仍偏离目标语言「{language}」，已保留较完整结果")
                lang = resp.get("language") or language
            else:
                use_or_mai = _is_openrouter_mai(ep)
                if use_or_mai:
                    extra = ["or_mai", int(timed), f"d:{int(diarize)}", f"f:{int(keep_fillers)}"]
                    if phrases:
                        extra.append("p:" + hashlib.sha1("\n".join(phrases).encode()).hexdigest()[:12])
                    try:
                        resp, hit = _cached(
                            cache_dir, key_of(path, extra),
                            lambda: _transcribe_openrouter_mai(
                                ep, path, f, language, timed, diarize=diarize,
                                phrases=phrases, keep_fillers=keep_fillers,
                            ),
                        )
                    except (_Rejected, AsrApiError) as e:
                        # 旧网关或非 JSON 转发路径自动回退标准 multipart
                        if not isinstance(e, _Rejected) and "415" not in str(e) and "422" not in str(e):
                            raise
                        resp, hit = _cached(cache_dir, key_of(path, timed),
                                            lambda: _transcribe_file(ep, path, f, language, timed))
                else:
                    resp, hit = _cached(cache_dir, key_of(path, timed),
                                        lambda: _transcribe_file(ep, path, f, language, timed))
                onset = -0.04 if "mai-transcribe" in (ep.get("model") or "").lower() else 0.0
                segs, lang = (_from_verbose(resp, a, onset_shift=onset) if timed else []), resp.get("language")
                if not timed and (resp.get("text") or "").strip():
                    segs = [{"start": a, "end": b, "text": resp["text"].strip(), "words": [], "timing": "clip"}]
        finally:
            Path(path).unlink(missing_ok=True)
            for g in grids:
                Path(g["path"]).unlink(missing_ok=True)
        with lock:
            state["hits" if hit else "calls"] += 1
        return segs, _lang_code(lang)

    def clips_of(a, b):
        """只给文字的接口：一块再切成 ≤ CLIP 秒的小段，只识别有声音的部分。"""
        out = []
        for _, _, x, y in plan_chunks(b - a, lambda lo, hi: w.quiet(lo + a, hi + a) - a, CLIP, 0.0, CLIP * 0.4):
            act = w.active(a + x, a + y)
            if act:
                out.append((max(a + x, act[0] - 0.2), min(a + y, act[1] + 0.2)))
        return out

    def chunk_job(ch):
        a, b, lo, hi = ch
        if state["timed"]:
            try:
                segs, lang = one(a, b, True)
                return segs, lang, "timed"
            except _NoTimestamps:
                state["timed"] = False
        segs, lang = [], None
        for x, y in clips_of(a, b):
            s, l2 = one(x, y, False)
            segs += s
            lang = lang or l2
        return segs, lang, "clip"

    results = {}

    def done(ch, res):
        results[ch] = res
        state["lang"] = state["lang"] or res[1]
        state["done"] += ch[3] - ch[2]
        progress(state["done"], total, "识别")

    progress(0, total, "识别")
    try:
        # 先单独跑第一块：Key 不对、接口不支持时间戳这些情况第一块就知道，不会同时白传好几块
        first = chunks[0]
        done(first, chunk_job(first))
        if results[first][2] == "clip":
            log("这个接口只给文字、不给时间：改成切成小段逐段识别（段的时间精确到小段，没有逐字时间）")
        _run_parallel(chunks[1:], chunk_job, done)
    finally:
        tmp.cleanup()
    parts = [(lo, hi, [dict(s, _chunk=ci) for s in results[(a, b, lo, hi)][0]]) for ci, (a, b, lo, hi) in enumerate(chunks)]
    chunk_spans = [(a, b) for a, b, _, _ in chunks]
    segs = stitch(parts)
    junk = tuple(junk)
    out = []
    for s in segs:
        if junk and any(j in s["text"] for j in junk):
            continue
        s = dict(s, start=round(s["start"] + offset, 3), end=round(s["end"] + offset, 3),
                 words=[dict(x, s=round(x["s"] + offset, 3), e=round(x["e"] + offset, 3)) for x in s["words"]])
        item = {"id": f"a{len(out) + 1}", "start": s["start"], "end": s["end"], "text": s["text"],
                "words": s["words"], "timing": s["timing"]}
        if "_chunk" in s:
            item["_chunk"] = s["_chunk"]
        if s.get("_collapsed"):
            item["_collapsed"] = True
        if s.get("speaker"):
            item["speaker"] = s["speaker"]
        out.append(item)
    eff_lang = language or state["lang"] or ""
    if kind == "moss" and c.get("moss_align_long", True):
        out = _align_long_moss_segments(out, wav, w, eff_lang, c, offset)
    if kind in ("elevenlabs", "transcribe"):
        out = _repair_collapsed_spans(out, wav, eff_lang, c, offset)
    seg_mode = (c.get("segment_mode") or "off").strip().lower()
    if kind in ("transcribe", "elevenlabs", "moss") and seg_mode != "off" and any(s.get("timing") == "word" and s.get("words") for s in out):
        from . import segment

        before_n = len(out)
        out = segment.resegment_segments(out, language=eff_lang, mode=seg_mode, c=c)
        if len(out) != before_n:
            log(f"智能断句（{'SaT-3L-SM + 文节 DP' if seg_mode in ('auto', 'sbd') else '规则 + 文节 DP'}）：{before_n} 段 → {len(out)} 段")
    timing_provider = (c.get("api_timing_provider") or "").strip() if kind == "gemini" else ""
    timing_model = (c.get("api_timing_model") or "").strip() if kind == "gemini" else ""
    if timing_provider == "forced_align":
        from . import forced_align

        eff_lang = language or state["lang"] or ""
        eng_name = "Qwen3-ForcedAligner-0.6B" if forced_align.resolve_engine(c, eff_lang) == "qwen3" else "MMS-300M"
        log(f"对时：使用本机 ONNX 强制对齐（{eng_name}）按上传音频块整块联合卡准物理发声时间")
        out = forced_align.align_segments(out, wav, language=eff_lang, c=c, offset=offset,
                                          chunk_spans=chunk_spans)
    elif timing_provider == "local":
        for s in out:
            s.pop("_chunk", None)
        if local_ref:
            log(f"对时：再用本机 faster-whisper（{c.get('model') or 'default'}）跑逐字时间，对齐大模型文字")
            out = align_to_reference(out, local_ref())
            if c.get("align_fallback"):
                out = fallback_align_unaligned(out, wav, language or state["lang"] or "", c=c, offset=offset, total_dur=total)
        else:
            log("对时：指定了本机 faster-whisper 对时，但未传入本地识别回调，已跳过")
    elif timing_model:
        tep = timing_ep or dict(ep, model=timing_model)
        if tep.get("kind", "openai") != "openai":
            log(f"对时：接口「{tep.get('name') or tep.get('kind')}」不支持转写对时，已跳过（可将「对时接口」选为「本机强制对齐」或 OpenAI 兼容接口）")
        else:
            log(f"对时：再用 {tep.get('name') or tep['base_url']} · {timing_model} 识别一遍，句子的起止对到它的时间上")
            ref, _ = transcribe(wav, dict(c, api_kind="transcribe", api_model=timing_model, api_timing_model="", api_timing_provider="", context="", names=c.get("names") or [], segment_mode="off"),
                                dict(tep, model=timing_model), language, offset, duration, junk, cache_dir)
            out = align_to_reference(out, ref)
            if c.get("align_fallback"):
                out = fallback_align_unaligned(out, wav, language or state["lang"] or "", c=c, offset=offset, total_dur=total)
    # 清理内部块标记；若未走 forced_align（它已自带精细人声包络精修），再做 50ms 音量包络收紧静音边界
    for s in out:
        s.pop("_chunk", None)
    if timing_provider != "forced_align":
        out = snap_to_vocal_envelope(out, w, offset=offset)
    timing = {t: sum(1 for s in out if s["timing"] == t) for t in ("word", "aligned", "segment", "clip")}
    aligned_lbl = "逐句、本机强制对齐" if timing_provider == "forced_align" else "逐句、借转写模型的时间"
    log(f"云端识别：{len(out)} 段（时间精度：" + "，".join(f"{n} {k}" for k, n in
        (("逐字", timing["word"]), (aligned_lbl, timing["aligned"]), ("逐句", timing["segment"]),
         ("小段", timing["clip"])) if n) + f"），请求 {state['calls']} 次，复用缓存 {state['hits']} 次")
    if timing["segment"] + timing["clip"] and not timing["word"] and not timing["aligned"]:
        log("接口没给逐字时间：字幕自动对时改按逐句时间估计（误差大约 0.2 秒）")
    return out, language or state["lang"]


ALIGN_V = 4          # 对时的做法改了就加一（v4：日语未匹配段增加 Sudachi 假名读音回退匹配，避免同音人名漏配与重复召回）
_JA_KANA_RE = re.compile(r"[\u3040-\u30ff]")
DRIFT = 3.0         # 局部对齐允许的偏差：在一个锚点附近，对上的字在这个范围外当成对错了位置
MAX_DRIFT = 20.0    # 长句锚点允许的整块时间漂移上限（多模态长切片经常整段偏几秒到十几秒）
ANCHOR_CHARS = 5    # 漂移超过 DRIFT 时，至少连续对上这么多字才认作高可信锚点（避免短词跨 10 秒误吸）
ANCHOR_SPAN = 60.0  # 相邻锚点超过这么久就不借用它的漂移
MIN_HIT = 0.4       # 一句里至少这么多字（而且至少 2 个）对上了转写模型的字，才用它的时间
PUNCT_GAP = 0.5     # 标点离前一个字不超过这么远，才算这个字的一部分
CHAR_SEC = 0.12     # 句首 / 句尾几个字没对上（名字写法不同）时，按每个字这么长往外推
SHORT = 4           # 大模型漏掉、转写模型听到的这么短的话（「え？」「うわあ！」）补进来
SHORT_GAP = 0.6     # 补的短话离大模型的句子（原来的时间、对过的时间都算）至少这么远


def align_to_reference(segs, ref):
    """大模型的句子（字准，时间是估的）按文字对到转写模型上（逐字时间准，字常常错）：两边的字大多一样，
    整集按字对齐，每句的起止用对上的第一个 / 最后一个字在转写模型里的时间。
    分两遍对：
      1) 先找高可信长句锚点（允许整块漂移到 MAX_DRIFT，并要求同漂移簇一致）；
      2) 再按前后最近锚点的局部漂移和顺序范围对齐其余句子（对上的短句拿准时间，没对上但在稳定漂移区内的短句也顺手平移）。
    转写模型听到、大模型那个时间什么也没有的短话补进来。"""
    from difflib import SequenceMatcher

    from ..textutil import norm
    from .asr import repair

    ref = repair(ref)
    chars = []  # 转写模型的每个字：(字, 开始, 结束)；字后面紧跟的标点（「。」也有时间）算进结束，句尾才不会收得太早
    spans = []  # 转写模型每句的字在 chars 里的范围
    for r in ref:
        first = len(chars)
        for w in r.get("words") or []:
            t = norm(w["w"])
            if not t:
                if chars and w["s"] - chars[-1][2] < PUNCT_GAP:
                    chars[-1] = (chars[-1][0], chars[-1][1], max(chars[-1][2], w["e"]))
                continue
            for k, ch in enumerate(t):
                d = (w["e"] - w["s"]) / len(t)
                chars.append((ch, w["s"] + k * d, w["s"] + (k + 1) * d))
        spans.append(range(first, len(chars)))
    if not chars:
        return segs
    texts = [norm(s["text"]) for s in segs]
    hit = {}  # 大模型第几个字 → 转写模型第几个字
    for a, b, n in SequenceMatcher(None, "".join(texts), "".join(c[0] for c in chars), autojunk=False).get_matching_blocks():
        for k in range(n):
            hit[a + k] = b + k

    raw_hits = []
    pos = 0
    for i, s in enumerate(segs):
        n = len(texts[i])
        raw_hits.append([(k, hit[pos + k]) for k in range(n) if pos + k in hit])
        pos += n

    def _fit(n, got):
        (k0, m0), (k1, m1) = got[0], got[-1]
        a = chars[m0][1] - k0 * CHAR_SEC
        b = chars[m1][2] + (n - 1 - k1) * CHAR_SEC
        return (round(a, 3), round(b, 3)) if b > a else None

    def _off(s, n, k, m):
        exp = s["start"] + (k / max(1, n)) * (s["end"] - s["start"])
        return chars[m][1] - exp

    # 第 1 遍：锚点（漂移在 DRIFT 以内按原门槛；大漂移必须 ≥ ANCHOR_CHARS 且处于同一漂移簇）
    aligned = [None] * len(segs)
    anchors = {}  # i → (gemini_mid, drift, aligned_start, aligned_end)
    for i, s in enumerate(segs):
        n = len(texts[i])
        if n == 0:
            continue
        wide = [(k, m) for k, m in raw_hits[i] if s["start"] - MAX_DRIFT <= chars[m][1] <= s["end"] + MAX_DRIFT]
        if not wide:
            continue
        offs = sorted(_off(s, n, k, m) for k, m in wide)
        med = offs[len(offs) // 2]
        cluster = [(k, m) for k, m in wide if abs(_off(s, n, k, m) - med) <= DRIFT]
        need = max(2, MIN_HIT * n) if abs(med) <= DRIFT else max(ANCHOR_CHARS, MIN_HIT * n)
        if len(cluster) >= need:
            ab = _fit(n, cluster)
            if ab:
                aligned[i] = dict(s, start=ab[0], end=ab[1], timing="aligned")
                t_mid = (s["start"] + s["end"]) / 2
                anchors[i] = (t_mid, (ab[0] + ab[1]) / 2 - t_mid, ab[0], ab[1])

    # 第 2 遍：按相邻锚点估算局部漂移，并把搜字时间限制在前后锚点之间（防短词跨段误吸）
    anchor_idxs = sorted(anchors)
    for i, s in enumerate(segs):
        if aligned[i] is not None:
            continue
        n = len(texts[i])
        t_mid = (s["start"] + s["end"]) / 2
        idx = bisect.bisect_left(anchor_idxs, i)
        pa = anchors[anchor_idxs[idx - 1]] if idx > 0 else None
        na = anchors[anchor_idxs[idx]] if idx < len(anchor_idxs) else None
        if pa and t_mid - pa[0] > ANCHOR_SPAN:
            pa = None
        if na and na[0] - t_mid > ANCHOR_SPAN:
            na = None

        cands = []
        if pa and na:
            if abs(pa[1] - na[1]) <= 4.0:
                w = (t_mid - pa[0]) / max(1e-6, na[0] - pa[0])
                cands.append(pa[1] + w * (na[1] - pa[1]))
            else:
                cands.extend([pa[1], na[1]])
        elif pa:
            cands.append(pa[1])
        elif na:
            cands.append(na[1])
        else:
            cands.append(0.0)

        lo_t = pa[3] - 1.0 if pa else -1e9
        hi_t = na[2] + 1.0 if na else 1e9

        best = None
        for d in cands:
            got = [(k, m) for k, m in raw_hits[i]
                   if s["start"] + d - DRIFT <= chars[m][1] <= s["end"] + d + DRIFT
                   and lo_t <= chars[m][1] <= hi_t]
            if n > 0 and len(got) >= max(2, MIN_HIT * n):
                if best is None or len(got) > len(best):
                    best = got
        if best:
            ab = _fit(n, best)
            if ab:
                aligned[i] = dict(s, start=ab[0], end=ab[1], timing="aligned")
                continue

        # 夹在漂移一致的前后锚点之间但没对上字：跟着插值漂移平移，并卡在前锚结束 ~ 后锚开始之间
        if pa and na and abs(pa[1] - na[1]) <= 3.0 and na[0] - pa[0] <= 30.0:
            w = (t_mid - pa[0]) / max(1e-6, na[0] - pa[0])
            d = pa[1] + w * (na[1] - pa[1])
            if abs(d) > 1.5:
                a = max(pa[3], round(s["start"] + d, 3))
                b = min(na[2], round(s["end"] + d, 3))
                if b > a + 0.1:
                    aligned[i] = dict(s, start=a, end=b)
                    continue
        aligned[i] = s

    out = aligned
    used = set(hit.values())

    # 第 2b 遍（日语假名读音回退）：修复汉字/片假名同音异写（如 信乃↔シノ/志ノ、健太↔ケンタ、浜路↔ハマジ）
    # 导致既没对上时间、又被下方短句召回误当成漏句重复插入的问题。
    unaligned_idxs = [i for i, s in enumerate(out) if s.get("timing") != "aligned" and texts[i]]
    if unaligned_idxs and any(_JA_KANA_RE.search(s["text"]) for s in segs + ref):
        _align_ja_phonetic_fallback(segs, out, ref, chars, spans, texts, used)

    near = [(s["start"], s["end"]) for s in segs] + [(s["start"], s["end"]) for s in out]
    for r, span in zip(ref, spans):
        # 大模型漏掉的短话：字一个也没对上，附近大模型也什么都没写（「ケンタ」旁边有「健太！」、「ソニー」是听错的「荘兄」，不补）
        if (len(norm(r["text"])) <= SHORT and not any(m in used for m in span)
                and not any(min(r["end"] + SHORT_GAP, b) - max(r["start"] - SHORT_GAP, a) > 0 for a, b in near)
                and not (out and out[-1]["timing"] == "word" and norm(out[-1]["text"]) == norm(r["text"])
                         and r["start"] - out[-1]["end"] < SHORT_GAP)):  # 转写模型把一声「ん？」写成了挨着的两条
            out.append(dict(r, timing="word"))
    out.sort(key=lambda s: s["start"])
    return [dict(s, id=f"a{k + 1}") for k, s in enumerate(out)]


def _ja_hira_reading(text: str) -> str:
    """将日语文本转为归一化平假名读音串（依赖 Sudachi，不可用时退回直接片假名→平假名）。"""
    from ..lang import ruby
    from ..textutil import norm

    clean = norm(text)
    if not clean:
        return ""
    try:
        from sudachipy import SplitMode

        from ..lang import ja as ja_mod

        parts = []
        for m in ja_mod._tok().tokenize(clean, SplitMode.C):
            r = m.reading_form()
            parts.append(ruby.to_hira(r) if r and r != "*" else ruby.to_hira(m.surface()))
        return norm("".join(parts))
    except Exception:
        return norm(ruby.to_hira(clean))


def _ja_slice_reading_chars(chars: list[tuple], m_lo: int, m_hi: int) -> tuple[str, list[tuple[float, float, int]]]:
    """把 chars[m_lo:m_hi] 的字面序列按 Sudachi 词素映射为平假名读音字符及其对应物理时间 [(s, e, surface_idx)]。"""
    from ..lang import ruby
    from ..textutil import norm

    surf = "".join(chars[m][0] for m in range(m_lo, m_hi))
    if not surf:
        return "", []
    rd_chars: list[str] = []
    rd_meta: list[tuple[float, float, int]] = []
    try:
        from sudachipy import SplitMode

        from ..lang import ja as ja_mod

        for m in ja_mod._tok().tokenize(surf, SplitMode.C):
            mb, me = m.begin(), m.end()
            if me <= mb or m_lo + me > m_hi:
                continue
            r = m.reading_form()
            rd = norm(ruby.to_hira(r) if r and r != "*" else ruby.to_hira(m.surface()))
            if not rd:
                continue
            s_t = chars[m_lo + mb][1]
            e_t = chars[m_lo + me - 1][2]
            step = (e_t - s_t) / len(rd)
            for k, ch in enumerate(rd):
                src_m = m_lo + mb + min(me - mb - 1, int(k * (me - mb) / len(rd)))
                rd_chars.append(ch)
                rd_meta.append((s_t + k * step, s_t + (k + 1) * step, src_m))
        if rd_chars:
            return "".join(rd_chars), rd_meta
    except Exception:
        pass
    for idx in range(m_lo, m_hi):
        ch = norm(ruby.to_hira(chars[idx][0]))
        if ch:
            rd_chars.append(ch)
            rd_meta.append((chars[idx][1], chars[idx][2], idx))
    return "".join(rd_chars), rd_meta


def _align_ja_phonetic_fallback(segs, out, ref, chars, spans, texts, used):
    """在 Pass 1/2 字面对齐之后，仅针对未对齐的日语段，在相邻已对齐锚点区间内用平假名读音匹配未使用的 ref 片段，
    命中后更新 out[i] 并标记对应表面字符索引进入 used（避免下方短句召回产生重复台词）。"""
    import math
    from difflib import SequenceMatcher

    from ..textutil import norm

    # 收集所有尚未使用到的连续 ref 表面片段 [(r_idx, m_lo, m_hi, seg_start, seg_end, rd_str, rd_meta)]
    unused_slices: list[tuple[int, int, int, float, float, str, list[tuple[float, float, int]]]] = []
    for r_idx, (r, sp) in enumerate(zip(ref, spans)):
        cur_lo = None
        for m in sp:
            if m not in used:
                if cur_lo is None:
                    cur_lo = m
            elif cur_lo is not None:
                rd_str, rd_meta = _ja_slice_reading_chars(chars, cur_lo, m)
                if len(rd_str) >= 2:
                    unused_slices.append((r_idx, cur_lo, m, chars[cur_lo][1], chars[m - 1][2], rd_str, rd_meta))
                cur_lo = None
        if cur_lo is not None:
            m_end = sp.stop
            rd_str, rd_meta = _ja_slice_reading_chars(chars, cur_lo, m_end)
            if len(rd_str) >= 2:
                unused_slices.append((r_idx, cur_lo, m_end, chars[cur_lo][1], chars[m_end - 1][2], rd_str, rd_meta))

    if not unused_slices:
        return

    # 收集全部已对齐锚点（Pass 1 + Pass 2）以收紧局部边界与漂移估计
    all_anchors: dict[int, tuple[float, float, float, float]] = {}
    for i, s in enumerate(out):
        if s.get("timing") == "aligned":
            g_mid = (segs[i]["start"] + segs[i]["end"]) / 2.0
            a_mid = (s["start"] + s["end"]) / 2.0
            all_anchors[i] = (g_mid, a_mid - g_mid, s["start"], s["end"])
    anchor_idxs = sorted(all_anchors)

    for i, s in enumerate(segs):
        if out[i].get("timing") == "aligned" or not texts[i]:
            continue
        q_rd = _ja_hira_reading(texts[i])
        if len(q_rd) < 2:
            continue

        t_mid = (s["start"] + s["end"]) / 2.0
        pos_a = bisect.bisect_left(anchor_idxs, i)
        pa = all_anchors[anchor_idxs[pos_a - 1]] if pos_a > 0 else None
        na = all_anchors[anchor_idxs[pos_a]] if pos_a < len(anchor_idxs) else None
        if pa and t_mid - pa[0] > ANCHOR_SPAN:
            pa = None
        if na and na[0] - t_mid > ANCHOR_SPAN:
            na = None

        cands_d = []
        if pa and na:
            if abs(pa[1] - na[1]) <= 4.0:
                w = (t_mid - pa[0]) / max(1e-6, na[0] - pa[0])
                cands_d.append(pa[1] + w * (na[1] - pa[1]))
            else:
                cands_d.extend([pa[1], na[1]])
        elif pa:
            cands_d.append(pa[1])
        elif na:
            cands_d.append(na[1])
        else:
            cands_d.append(0.0)

        lo_t = pa[3] - 0.05 if pa else -1e9
        hi_t = na[2] + 0.05 if na else 1e9
        tight_bracket = (pa is not None and na is not None and (hi_t - lo_t) <= 15.0)

        best_choice = None  # (score, ab, cover_surface_indices)
        min_match = max(2, math.ceil(0.5 * len(q_rd)))
        for sl in unused_slices:
            r_idx, m_lo, m_hi, sl_s, sl_e, rd_str, rd_meta = sl
            if any(m in used for m in range(m_lo, m_hi)):
                continue
            if sl_e < lo_t or sl_s > hi_t:
                continue
            exp_dists = [abs(sl_s - (s["start"] + d)) for d in cands_d]
            min_dist = min(exp_dists)
            in_drift = any(s["start"] + d - DRIFT <= sl_s <= s["end"] + d + DRIFT for d in cands_d)
            if not in_drift and not tight_bracket:
                continue

            blocks = SequenceMatcher(None, q_rd, rd_str, autojunk=False).get_matching_blocks()
            matched = [(a + k, b + k) for a, b, n in blocks for k in range(n)]
            if len(matched) < min_match:
                continue
            cov_cand = len(matched) / max(1, len(rd_str))
            if len(matched) < 3 and cov_cand < 0.30:
                continue

            # 若整段短 ref 几乎就是这句的同音异写（如 信乃？↔シノ。/志ノ！、健太！↔ケンタ。），直接用整段边界
            ref_len = len(norm(ref[r_idx]["text"]))
            full_short_ref = (
                m_lo == spans[r_idx].start
                and m_hi == spans[r_idx].stop
                and ref_len <= len(texts[i]) + 2
                and len(matched) >= math.ceil(0.75 * len(q_rd))
            )
            if full_short_ref:
                a_t = round(sl_s, 3)
                b_t = round(sl_e, 3)
                cover = range(m_lo, m_hi)
            else:
                (k0, b0), (k1, b1) = matched[0], matched[-1]
                a_t = round(rd_meta[b0][0] - k0 * (CHAR_SEC * 0.7), 3)
                b_t = round(rd_meta[b1][1] + (len(q_rd) - 1 - k1) * (CHAR_SEC * 0.7), 3)
                c_lo = rd_meta[b0][2]
                c_hi = rd_meta[b1][2] + 1
                cover = range(c_lo, c_hi)

            if b_t <= a_t:
                continue
            score = (1 if in_drift else 0, round(len(matched) / len(q_rd), 3), -min_dist, cov_cand)
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, (a_t, b_t), cover)

        if best_choice is not None:
            _, ab, cover = best_choice
            out[i] = dict(s, start=ab[0], end=ab[1], timing="aligned")
            used.update(cover)
            # 更新锚点表，帮助紧随其后的未对齐段收紧边界
            all_anchors[i] = (t_mid, (ab[0] + ab[1]) / 2.0 - t_mid, ab[0], ab[1])
            anchor_idxs = sorted(all_anchors)


def fallback_align_unaligned(
    segs: list[dict],
    wav_path: str | Path,
    language: str = "",
    c: dict | None = None,
    offset: float = 0.0,
    total_dur: float | None = None,
) -> list[dict]:
    """混合对时补漏：在借转写模型对时（align_to_reference）后，对未能匹配上转写词轴的连续漏句/哭喊/歌词段
    （timing == 'segment'），夹在前后已对齐锚点之间用本机强制对齐（Qwen3 / MMS）做局部精准卡拍。"""
    if not segs or not wav_path or not Path(wav_path).exists():
        return segs
    unaligned_idxs = [i for i, s in enumerate(segs) if s.get("timing") == "segment"]
    if not unaligned_idxs:
        return segs

    from . import forced_align

    out = [dict(s) for s in segs]
    # 将连续未对齐段合并成局部组，每组用前后紧邻的已对齐锚点定出精确物理边界
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(out)
    while i < n:
        if out[i].get("timing") != "segment":
            i += 1
            continue
        j = i
        while j + 1 < n and out[j + 1].get("timing") == "segment":
            j += 1
        runs.append((i, j))
        i = j + 1

    dur_hi = (offset + total_dur) if total_dur is not None else None
    fixed_total = 0
    for a, b in runs:
        has_prev = a > 0 and out[a - 1].get("timing") in ("aligned", "word")
        has_next = (b + 1) < n and out[b + 1].get("timing") in ("aligned", "word")
        lo = out[a - 1]["end"] if has_prev else max(offset, out[a]["start"] - 12.0)
        hi = out[b + 1]["start"] if has_next else (out[b]["end"] + 12.0)
        if dur_hi is not None:
            hi = min(hi, dur_hi)
        if hi - lo < 0.35 or hi - lo > 180.0:
            continue
        sub = out[a:b + 1]
        try:
            got = forced_align.align_subset(
                sub, wav_path, language=language, c=c, offset=offset,
                min_start_s=lo, max_end_s=hi, strict_bounds=(has_prev and has_next),
            )
            fixed_total += got
        except Exception as e:
            log(f"混合对时补漏跳过（{e}）")
            break
    if fixed_total:
        eng_name = "Qwen3-ForcedAligner-0.6B" if forced_align.resolve_engine(c, language) == "qwen3" else "MMS-300M"
        log(f"混合对时补漏（{eng_name}）：为 {fixed_total}/{len(unaligned_idxs)} 段转写未命中的句子补齐了物理声学时间")
    return out


def snap_to_vocal_envelope(segs: list[dict], w: Wav, offset: float = 0.0) -> list[dict]:
    """用人声轨 50ms 音量包络收紧静音边界（全语言通用）：
    解决对齐外推或模型估时把字幕起点拉进长达 1~2 秒纯静音空档（如句首提前亮字）或句尾长静音拖尾的问题。
    只在段内确实存在清晰人声、且超前/滞后静音超过 0.35 秒时收紧，绝不把整句裁空。"""
    if not segs or len(w.db) < 4:
        return segs
    thr = max(-45.0, w.floor + 12.0)
    out = []
    for s in segs:
        a_rel = max(0.0, s["start"] - offset)
        b_rel = max(a_rel, s["end"] - offset)
        if b_rel - a_rel < 0.6:
            out.append(s)
            continue
        i0, j0 = w._range(a_rel, b_rel)
        seg_db = w.db[i0:j0]
        if len(seg_db) == 0:
            out.append(s)
            continue
        seg_thr = max(thr, float(np.percentile(seg_db, 90)) - 18.0)
        loud = np.nonzero(seg_db > seg_thr)[0]
        if len(loud) * HOP < 0.25:
            out.append(s)
            continue
        v_start = round((i0 + int(loud[0])) * HOP, 3)
        v_end = round((i0 + int(loud[-1]) + 1) * HOP, 3)
        na, nb = a_rel, b_rel
        # 句首存在明显纯静音（>0.35s）才往后收到人声开口前 0.1s
        if v_start - a_rel > 0.35:
            na = max(a_rel, round(v_start - 0.1, 3))
        # 句尾存在明显纯静音（>0.45s）才往前收到人声结束后 0.15s
        if b_rel - v_end > 0.45:
            nb = min(b_rel, round(v_end + 0.15, 3))
        if nb > na + 0.25 and (na != a_rel or nb != b_rel):
            out.append(dict(s, start=round(na + offset, 3), end=round(nb + offset, 3)))
        else:
            out.append(s)
    return out

