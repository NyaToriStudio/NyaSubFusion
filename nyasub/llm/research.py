"""三层可信度联网检索模块（作品建档、单集简介、官方歌词原文）：

1. 第一层（优先，高可信结构化 API，免费免幻觉）：
   - 歌曲歌词：LRCLIB API（https://lrclib.net/api/search）
   - 番剧/动画：Bangumi API（https://api.bgm.tv）
   - 通用/纪录片/单集：Wikipedia MediaWiki API（ja / zh）
   - 可选：TMDB API（用户填写 tmdb_api_key 时启用）
2. 第二层（补充/补缺）：带联网能力的 AI（OpenRouter :online 等），优先引导查阅可信源，仅补充第一层缺失字段。
3. 第三层（最后兜底）：普通网页搜索摘要提取 → 交由任意已配置 LLM 整理为结构化 JSON，并标明来源提醒人工复核。

所有检索结果均返回草稿结构，交由用户确认后再落盘，不静默污染工程。
"""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from ..env import log

UA = "NyaSubFusion/0.7 (https://github.com/NyaToriStudio/NyaSubFusion)"
TIMEOUT = 15.0


def _get_json(url: str, headers: dict | None = None, timeout: float = TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = TIMEOUT):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"User-Agent": UA, "Content-Type": "application/json", "Accept": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# ---------------- 第一层：高可信结构化 API ----------------

_LRC_LINE = re.compile(r"^((?:\[\d{1,2}:\d{2}(?:\.\d+)?\])+)\s*(.*)$")
_LRC_TS = re.compile(r"\[(\d{1,2}):(\d{2}(?:\.\d+)?)\]")


def parse_lrc(synced: str) -> list[dict]:
    """解析带时间戳的 LRC 歌词：返回 [{"orig": str, "t": float}, ...]（按时间排序）。"""
    rows = []
    for raw in (synced or "").splitlines():
        m = _LRC_LINE.match(raw.strip())
        if not m:
            continue
        text = m.group(2).strip()
        if not text:
            continue
        for tm in _LRC_TS.finditer(m.group(1)):
            sec = int(tm.group(1)) * 60 + float(tm.group(2))
            rows.append({"orig": text, "t": round(sec, 3)})
    rows.sort(key=lambda r: r["t"])
    return rows


_SONG_NOISE_RE = re.compile(
    r"(?i)[\(\[（【][^)\]）】]*(?:tv\s*size|full\s*ver\.?|full\s*version|short\s*ver\.?|off\s*vocal|instrumental|karaoke|ver\.|remix|edit|live|op\d*|ed\d*)[^)\]）】]*[\)\]）】]"
)
_SONG_FEAT_RE = re.compile(r"(?i)\s*(?:feat\.?|ft\.?|cv[:：.\s]).*$")


def _clean_song_query(text: str) -> str:
    """去掉常见版本后缀/括号噪声，仅用于提高 LRCLIB 检索命中率，不改变显示名称。"""
    s = (text or "").strip()
    s = _SONG_NOISE_RE.sub(" ", s)
    s = _SONG_FEAT_RE.sub("", s)
    s = re.sub(r"[～〜~]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fetch_lrclib(title: str = "", artist: str = "", query: str = "") -> list[dict]:
    """从免费公开歌词库 LRCLIB 检索准确歌词原文（优先保留 syncedLyrics 的精确逐句时间戳）。
    - 传入 query 时走全文模糊检索（q=）；否则走结构化字段检索（track_name / artist_name）。
    返回 [{"title", "artist", "album", "duration", "lines": [str, ...], "timed_lines": [{"orig", "t"}], "source": "lrclib"}]。"""
    params = {}
    if query.strip():
        params["q"] = query.strip()
    else:
        if title.strip():
            params["track_name"] = title.strip()
        if artist.strip():
            params["artist_name"] = artist.strip()
    if not params:
        return []
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode(params)
    try:
        items = _get_json(url)
    except Exception:
        return []
    if not isinstance(items, list):
        return []
    out = []
    for it in items[:10]:
        synced = (it.get("syncedLyrics") or "").strip()
        timed = parse_lrc(synced) if synced else []
        plain = (it.get("plainLyrics") or "").strip()
        if timed:
            lines = [r["orig"] for r in timed]
        elif plain:
            lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
        else:
            continue
        if not lines:
            continue
        out.append({
            "title": (it.get("trackName") or title).strip(),
            "artist": (it.get("artistName") or artist).strip(),
            "album": (it.get("albumName") or "").strip(),
            "duration": float(it.get("duration") or 0),
            "lines": lines,
            "timed_lines": timed,
            "source": "lrclib",
        })
    # 优先排带精确 LRC 时间戳的候选
    out.sort(key=lambda x: (not bool(x["timed_lines"]), -len(x["lines"])))
    return out


def format_lrc_candidate(cand: dict) -> dict:
    """将 LRCLIB 原始候选转为统一的歌曲候选结构（含预览与完整 lines）。"""
    timed = cand.get("timed_lines") or []
    if timed:
        lines = [{"orig": r["orig"], "t": r["t"], "tr": {}} for r in timed]
    else:
        lines = [{"orig": ln, "tr": {}} for ln in (cand.get("lines") or [])]
    return {
        "title": (cand.get("title") or "").strip(),
        "artist": (cand.get("artist") or "").strip(),
        "album": (cand.get("album") or "").strip(),
        "duration": float(cand.get("duration") or 0),
        "has_lrc": bool(timed),
        "line_count": len(lines),
        "preview": [ln["orig"] for ln in lines[:4]],
        "lines": lines,
        "source": cand.get("source") or "lrclib",
    }


def _clean_query(q: str) -> str:
    return re.sub(r"[\-－―—–·•:：/\\]+", " ", (q or "")).strip()


def _best_title_hit(query: str, items: list[dict], title_fn):
    from rapidfuzz import fuzz

    from ..textutil import norm

    nq = norm(query)
    if not items or not nq:
        return items[0] if items else None

    def score(it):
        cands = [norm(t) for t in title_fn(it) if t]
        return max((fuzz.ratio(nq, c) for c in cands), default=0.0)

    return max(items, key=score)


def fetch_bangumi(query: str, limit: int = 10) -> dict | None:
    """从 Bangumi API 检索番剧/动画的官方简介与角色表（含日文原名、中文译名、CV）。"""
    q = _clean_query(query)
    if not q:
        return None
    try:
        res = _post_json(
            f"https://api.bgm.tv/v0/search/subjects?limit={limit}",
            {"keyword": q, "filter": {"type": [2, 6]}},  # 2=动画, 6=三次元剧集
        )
    except Exception:
        return None
    data = (res or {}).get("data") or []
    if not data:
        return None
    subj = _best_title_hit(query, data, lambda x: (x.get("name") or "", x.get("name_cn") or ""))
    sid = subj.get("id")
    chars = []
    if sid:
        try:
            raw_chars = _get_json(f"https://api.bgm.tv/v0/subjects/{sid}/characters")
            for ch in (raw_chars or [])[:40]:
                name = (ch.get("name") or "").strip()
                name_cn = (ch.get("name_cn") or "").strip() or name
                rel = (ch.get("relation") or "").strip()
                actors = [a.get("name_cn") or a.get("name") for a in (ch.get("actors") or []) if a.get("name")]
                if name and name not in ("モブキャラクター", "モブ", "路人"):
                    chars.append({
                        "src": name,
                        "tr": name_cn,
                        "type": "人名",
                        "note": " / ".join(x for x in (rel, f"CV {', '.join(actors[:2])}" if actors else "") if x),
                        "from": "import",
                        "scope": "series",
                    })
        except Exception:
            pass
    return {
        "source": "bangumi",
        "title": subj.get("name") or q,
        "title_cn": subj.get("name_cn") or "",
        "summary": (subj.get("summary") or "").strip(),
        "terms": chars,
    }


def fetch_wikipedia(query: str, langs: tuple[str, ...] = ("ja", "zh")) -> list[dict]:
    """从 Wikipedia MediaWiki API 获取高可信百科条目摘要（支持日语/中文双语）。"""
    q = _clean_query(query)
    if not q:
        return []
    out = []
    for lg in langs:
        try:
            search_url = (f"https://{lg}.wikipedia.org/w/api.php?"
                          + urllib.parse.urlencode({
                              "action": "query", "list": "search", "srsearch": q,
                              "srlimit": 5, "format": "json", "utf8": 1,
                          }))
            sr = _get_json(search_url)
            hits = ((sr or {}).get("query") or {}).get("search") or []
            if not hits:
                continue
            best = _best_title_hit(query, hits, lambda x: (x.get("title") or "",))
            title = (best or {}).get("title") or ""
            if not title:
                continue
            ext_url = (f"https://{lg}.wikipedia.org/w/api.php?"
                       + urllib.parse.urlencode({
                           "action": "query", "prop": "extracts", "exintro": 0, "explaintext": 1,
                           "exchars": 3500, "titles": title, "format": "json", "utf8": 1,
                       }))
            ext = _get_json(ext_url)
            pages = ((ext or {}).get("query") or {}).get("pages") or {}
            page = next(iter(pages.values()), {})
            text = (page.get("extract") or "").strip()
            if text:
                out.append({"source": f"wikipedia:{lg}", "title": title, "text": text})
        except Exception:
            continue
    return out


# ---------------- 统一结构化整理（任意 LLM 均可用） ----------------

RESEARCH_SYSTEM = """你是影视字幕翻译的资料整理助手。
下面给出从公开权威数据库（Bangumi、Wikipedia 等）检索到的参考资料。
请基于这些资料整理出供字幕翻译使用的结构化背景 JSON（绝不编造资料中没有的事实）：
{
  "context": "精简的作品/单集背景说明（中文，150~400字，交代时代、地点、主线、关键人物关系与称呼习惯）",
  "terms": [
    {"src": "日文/原文专有名词", "reading": "读音（知道才填）", "tr": "目标语言官方/权威标准译名",
     "type": "人名|地名|团体|场所|物品|其他", "aliases": ["常见简称或昵称"],
     "relations": "人物关系或前后期称呼变化（可选）", "note": "简短备注（可选）"}
  ],
  "songs": [
    {"title": "歌名", "artist": "歌手（知道才填）", "role": "OP|ED|insert"}
  ]
}
要求：只输出纯 JSON；专有名词不超过 60 条，优先收核心角色、地名和世界观专词。"""


def research_system(tgt_pack=None) -> str:
    if tgt_pack is None:
        from .. import lang as lang_mod

        tgt_pack = lang_mod.get("zh-Hans")
    return (f"{RESEARCH_SYSTEM}\n"
            f"专名与正字法要求：整理出的 context 与 terms[i].tr 必须采用{tgt_pack.name}官方或权威通行的标准译名与规范用字，"
            f"严禁照抄源语言独有异体字或网传俗讹别字。{tgt_pack.prompt_lexicon_rules()}")


ONLINE_SUPPLEMENT_HINT = (
    "\n\n如果上面提供的结构化资料缺失、或缺少核心角色称呼关系/OP和ED歌名，"
    "请优先查阅高可信源（Bangumi、日文/中文 Wikipedia、NHK 官网、萌娘百科、Uta-Net 等）补全缺失信息，绝不编造。"
)

LYRICS_ONLINE_SYSTEM = """你是歌词核对助手。请联网查询指定歌曲的官方标准歌词原文（不要翻译，不要加时间轴，不要编造未查到的词）。
如果查不到确切官方歌词，lines 返回空数组 []。
只输出 JSON：{"title": "官方标准歌名", "artist": "官方歌手名", "lines": ["第一句", "第二句"]}"""

CANONICAL_SONG_SYSTEM = """你是音乐曲目标准化助手。
给你用户输入的歌名、歌手（可能含中文译名、罗马音、别名、版本后缀或小拼错）以及所属影视作品名。
请给出这首歌在音乐平台（Spotify / Apple Music / LRCLIB）上最常用的**官方原名**和**官方歌手名**。
严格规则：
- 只还原你确信知道的歌曲；拿不准或没听过的新歌，title 和 artist 一律返回空字符串 ""，绝不要瞎猜！
- 绝不要输出歌词。
只输出 JSON：{"title": "官方原名", "artist": "官方歌手名"}"""

STRUCTURE_LYRICS_SYSTEM = """你是歌词文本整理助手。
给你一段用户粘贴的原始歌词文本（可能是纯原文、中日/中英交替双语、带 LRC 时间轴、或包含作词作曲/标题/空行等杂项）。
请将其清洗并整理为逐句结构化 JSON：
{
  "title": "歌名（文本里有且用户未提供时提取，否则沿用用户提供的）",
  "artist": "歌手（同上，没有可留空）",
  "lines": [
    {"orig": "第一句歌词原文", "tr": "对应译文（仅当粘贴文本里确实包含译文时填写，否则留空字符串，绝不要自己翻译或编造）"}
  ]
}
要求：
- 去除作词/作曲/编曲/演唱/标题等非歌词元信息行；
- 若文本为双语对照（交替行、同行用 || / / 分隔、或分段对照），准确配对到同一条的 orig 和 tr；
- 保留重复副歌，绝不删减或改写原词；
- 只输出纯 JSON。"""


def _resolve_research_cfg(cfg, provider: str = ""):
    if cfg is None or not (provider or "").strip():
        return cfg
    c2 = cfg.model_copy(deep=True)
    c2.llm.organize = provider.strip()
    c2.llm.organize_model = ""
    return c2


def _call_online_llm(cfg, system: str, prompt: str, cache_dir=None) -> tuple[dict | None, str]:
    """使用带联网能力的接口（agy/codex 只读搜索，或 OpenRouter :online）请求 JSON。返回 (parsed_dict, source_tag)。"""
    from .client import LLM, parse_json

    ep = cfg.endpoint("organize")
    ep_kind = ep.get("kind", "openai")
    if ep_kind in ("agy", "codex") and ep.get("model"):
        from ..core import usage as usage_mod
        from . import cli_backend

        text, u = cli_backend.call_cli(
            ep_kind, ep.get("command") or "", ep["model"], system, prompt, timeout=180.0, allow_web=True,
        )
        proj_dir = Path(cache_dir).parent if cache_dir and Path(cache_dir).name == "llm_cache" else None
        usage_mod.record(proj_dir, purpose="research", kind=ep_kind, provider=ep.get("name") or "", model=ep["model"], usage=u)
        return parse_json(text or ""), f"agent:{ep_kind}"
    if ep_kind == "openai" and "openrouter.ai" in (ep.get("base_url") or "") and ep.get("model"):
        c2 = cfg.model_copy(deep=True)
        model = ep["model"]
        if not model.endswith(":online"):
            c2.llm.organize_model = model + ":online"
        llm = LLM(c2, cache_dir=cache_dir, purpose="organize")
        return llm.chat_json(system, prompt), "openrouter:online"
    return None, ""


def canonicalize_song_name(title: str, artist: str = "", series: str = "",
                           cfg=None, cache_dir=None, provider: str = "") -> dict:
    """阶段 2：通过模型（优先联网接口，其次离线 LLM 仅还原已知曲目）将歌名/歌手名标准化，用于回查 LRCLIB。
    返回 {"title": str, "artist": str, "source": str}；未命中或未配置模型时 title 为空。"""
    empty = {"title": "", "artist": "", "source": ""}
    if cfg is None or cfg.llm_mode() != "api" or not (title or "").strip():
        return empty
    rcfg = _resolve_research_cfg(cfg, provider)
    prompt = (
        f"用户输入歌名：{title.strip()}\n"
        f"用户输入歌手：{(artist or '（未填）').strip()}\n"
        f"所属作品：{(series or '（未知）').strip()}\n\n"
        "请给出官方标准原名和歌手名。"
    )
    try:
        parsed, src_tag = _call_online_llm(rcfg, CANONICAL_SONG_SYSTEM, prompt, cache_dir=cache_dir)
        if not src_tag:
            from .client import LLM

            llm = LLM(rcfg, cache_dir=cache_dir, purpose="organize")
            parsed = llm.chat_json(CANONICAL_SONG_SYSTEM, prompt)
            src_tag = "llm:offline"
        if isinstance(parsed, dict) and (parsed.get("title") or "").strip():
            return {
                "title": str(parsed["title"]).strip(),
                "artist": str(parsed.get("artist") or "").strip(),
                "source": src_tag,
            }
    except Exception as e:
        log(f"歌曲标准名还原跳过：{e}")
    return empty


def lookup_song_candidates(title: str = "", artist: str = "", series: str = "",
                           cfg=None, cache_dir=None, provider: str = "",
                           custom_query: str = "") -> dict:
    """统一歌曲检索原语（阶段 1~3，绝不落盘、交由调用方或用户点选确认）：
    - 若提供 custom_query：直接走 LRCLIB 全文模糊搜索（用于用户二次改词重搜）。
    - 否则按三阶段递进：
      1. LRCLIB 阶梯直查（去噪后 track_name+artist_name -> track_name）；
      2. 模型标准化歌名/歌手（联网优先，离线仅还原已知名）-> 回查 LRCLIB 严格字段；
      3. LRCLIB 全文模糊搜索 q=（先用标准信息搜 -> 搜不到再用用户输入搜）。
    返回 {"stage", "canonical", "searched_queries", "candidates"}。"""
    searched: list[str] = []
    canonical = {"title": "", "artist": "", "source": ""}

    def _dedup_key(c: dict) -> tuple:
        return (c["title"].lower(), c["artist"].lower(), c["line_count"], c["has_lrc"])

    def _pack(raw_items: list[dict], stage: str) -> dict:
        seen = set()
        cands = []
        for it in raw_items:
            fc = format_lrc_candidate(it)
            k = _dedup_key(fc)
            if k not in seen:
                seen.add(k)
                cands.append(fc)
        return {
            "stage": stage if cands else "empty",
            "canonical": canonical,
            "searched_queries": searched,
            "candidates": cands,
        }

    cq = (custom_query or "").strip()
    if cq:
        searched.append(f"q:{cq}")
        return _pack(fetch_lrclib(query=cq), "lrclib_fulltext")

    raw_t = (title or "").strip()
    raw_a = (artist or "").strip()
    ct = _clean_song_query(raw_t) or raw_t
    ca = _clean_song_query(raw_a) or raw_a

    # 阶段 1：LRCLIB 阶梯直查
    tried_exact: set[tuple[str, str]] = set()

    def _try_exact(t: str, a: str) -> list[dict]:
        t, a = t.strip(), a.strip()
        if not t or (t, a) in tried_exact:
            return []
        tried_exact.add((t, a))
        searched.append(f"exact:{t}" + (f" / {a}" if a else ""))
        return fetch_lrclib(title=t, artist=a)

    for t_arg, a_arg in ((ct, ca), (ct, ""), (raw_t, raw_a)):
        hits = _try_exact(t_arg, a_arg)
        if hits:
            return _pack(hits, "lrclib_exact")

    # 阶段 2：模型标准化歌名/歌手 -> 回查 LRCLIB
    canonical = canonicalize_song_name(raw_t, raw_a, series=series, cfg=cfg, cache_dir=cache_dir, provider=provider)
    cn_t = _clean_song_query(canonical["title"]) or canonical["title"]
    cn_a = _clean_song_query(canonical["artist"]) or canonical["artist"]
    if cn_t:
        for t_arg, a_arg in ((cn_t, cn_a), (cn_t, ""), (canonical["title"], canonical["artist"])):
            hits = _try_exact(t_arg, a_arg)
            if hits:
                return _pack(hits, "lrclib_canonical")

    # 阶段 3：LRCLIB 全文模糊搜索 q=（先用标准信息 -> 搜不到用用户输入）
    tried_q: set[str] = set()
    q_list: list[str] = []
    if cn_t:
        if cn_a:
            q_list.append(f"{cn_t} {cn_a}")
        q_list.append(cn_t)
    if ct:
        if ca:
            q_list.append(f"{ct} {ca}")
        q_list.append(ct)
    if raw_t and raw_t != ct:
        q_list.append(f"{raw_t} {raw_a}".strip())

    for q in q_list:
        q = q.strip()
        if not q or q in tried_q:
            continue
        tried_q.add(q)
        searched.append(f"q:{q}")
        hits = fetch_lrclib(query=q)
        if hits:
            return _pack(hits, "lrclib_fulltext")

    return _pack([], "empty")


def fetch_lyrics_online_draft(title: str, artist: str = "", series: str = "",
                              cfg=None, cache_dir=None, provider: str = "") -> dict | None:
    """阶段 4a 兜底：当 LRCLIB 查不到冷门歌时，使用带联网能力的接口查官方歌词原文（带上作品名消歧）。
    返回 {"title", "artist", "lines": [{"orig", "tr": {}}], "source"} 或 None。"""
    if cfg is None or cfg.llm_mode() != "api" or not (title or "").strip():
        return None
    rcfg = _resolve_research_cfg(cfg, provider)
    try:
        prompt = (
            f"请查询歌曲官方歌词原文：\n"
            f"歌名：{title.strip()}\n"
            f"歌手：{(artist or '未知').strip()}\n"
            f"所属作品：{(series or '未知').strip()}"
        )
        parsed, src_tag = _call_online_llm(rcfg, LYRICS_ONLINE_SYSTEM, prompt, cache_dir=cache_dir)
        if isinstance(parsed, dict) and parsed.get("lines"):
            lines = [str(x).strip() for x in parsed["lines"] if str(x).strip()]
            if lines:
                out_title = str(parsed.get("title") or title).strip()
                out_artist = str(parsed.get("artist") or artist).strip()
                log(f"歌词联网兜底（{src_tag}）：获取到《{out_title}》{len(lines)} 句歌词")
                return {
                    "title": out_title,
                    "artist": out_artist,
                    "lines": [{"orig": ln, "tr": {}} for ln in lines],
                    "source": src_tag or "online",
                }
    except Exception as e:
        log(f"歌词联网兜底跳过：{e}")
    return None


def fetch_lyrics_online(title: str, artist: str = "", series: str = "",
                        cfg=None, cache_dir=None, provider: str = "") -> list[str]:
    """兼容旧调用：返回纯原文句子列表。"""
    draft = fetch_lyrics_online_draft(title, artist, series=series, cfg=cfg, cache_dir=cache_dir, provider=provider)
    return [ln["orig"] for ln in (draft or {}).get("lines", [])]


def _parse_lyrics_local(raw_text: str, tgt_code: str = "zh-Hans") -> list[dict]:
    """本地确定性歌词解析：兼容 LRC 时间轴、原文 || 译文、纯逐行文本。"""
    text = (raw_text or "").strip()
    if not text:
        return []
    lrc_rows = parse_lrc(text)
    if lrc_rows and len(lrc_rows) >= max(2, len([x for x in text.splitlines() if x.strip()]) // 2):
        out = []
        for r in lrc_rows:
            parts = r["orig"].split("||", 1)
            orig = parts[0].strip()
            tr_txt = parts[1].strip() if len(parts) > 1 else ""
            if orig:
                out.append({"orig": orig, "t": r["t"], "tr": {tgt_code: tr_txt} if tr_txt else {}})
        return out
    out = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        parts = ln.split("||", 1)
        orig = parts[0].strip()
        tr_txt = parts[1].strip() if len(parts) > 1 else ""
        if orig:
            out.append({"orig": orig, "tr": {tgt_code: tr_txt} if tr_txt else {}})
    return out


def structure_lyrics_text(raw_text: str, title: str = "", artist: str = "",
                          tgt_code: str = "zh-Hans", cfg=None, cache_dir=None,
                          provider: str = "", use_llm: bool = True) -> dict:
    """阶段 4b 兜底：将用户粘贴的任意格式歌词（纯原文 / 双语对照 / 带杂项网抄文本 / LRC）结构化为标准歌曲草稿。"""
    text = (raw_text or "").strip()
    out_title = (title or "").strip()
    out_artist = (artist or "").strip()
    if not text:
        return {"title": out_title, "artist": out_artist, "lines": [], "source": "manual"}

    # 如果已经是标准 LRC 时间轴文本，优先本地无损保留精确时间戳 t
    lrc_rows = parse_lrc(text)
    non_empty = [x for x in text.splitlines() if x.strip()]
    if lrc_rows and len(lrc_rows) >= max(2, len(non_empty) // 2):
        return {
            "title": out_title,
            "artist": out_artist,
            "lines": _parse_lyrics_local(text, tgt_code=tgt_code),
            "source": "manual:lrc",
        }

    rcfg = _resolve_research_cfg(cfg, provider)
    if use_llm and rcfg is not None and rcfg.llm_mode() == "api":
        try:
            from .client import LLM

            llm = LLM(rcfg, cache_dir=cache_dir, purpose="organize")
            prompt = (
                f"参考歌名：{out_title or '（未提供，可从文本提取）'}\n"
                f"参考歌手：{out_artist or '（未提供，可从文本提取）'}\n\n"
                f"用户粘贴的原始歌词文本：\n{text[:15000]}"
            )
            parsed = llm.chat_json(STRUCTURE_LYRICS_SYSTEM, prompt)
            if isinstance(parsed, dict) and isinstance(parsed.get("lines"), list):
                lines = []
                for item in parsed["lines"]:
                    if isinstance(item, str) and item.strip():
                        lines.append({"orig": item.strip(), "tr": {}})
                    elif isinstance(item, dict) and (item.get("orig") or "").strip():
                        tr_txt = str(item.get("tr") or "").strip()
                        lines.append({
                            "orig": str(item["orig"]).strip(),
                            "tr": {tgt_code: tr_txt} if tr_txt else {},
                        })
                if lines:
                    return {
                        "title": out_title or str(parsed.get("title") or "").strip(),
                        "artist": out_artist or str(parsed.get("artist") or "").strip(),
                        "lines": lines,
                        "source": "manual:ai",
                    }
        except Exception as e:
            log(f"歌词文本 AI 结构化失败，回退本地逐行解析：{e}")

    return {
        "title": out_title,
        "artist": out_artist,
        "lines": _parse_lyrics_local(text, tgt_code=tgt_code),
        "source": "manual",
    }


def research_work(query: str, content_kind: str = "auto", cfg=None, cache_dir=None,
                  episode_title: str = "", pasted_text: str = "",
                  provider: str = "", online_fallback: bool = True) -> dict:
    """按三层策略检索或整理作品/单集资料：
    - 若用户提供了 pasted_text：直接以粘贴文本作为权威输入，交由所选 LLM 提炼结构化背景、人物卡与歌曲列表；
    - 否则先查第一层高可信 API（Bangumi + Wikipedia 中日双语）；
    - 若第一层未命中或开启 online_fallback 且所选接口支持联网（agy / codex / OpenRouter :online），
      走第二层联网补缺；否则由普通 LLM 整理第一层资料。
    返回 {"context", "terms", "songs", "sources"}。"""
    rcfg = _resolve_research_cfg(cfg, provider)
    sources = []
    raw_blocks = []
    direct_terms = []
    fallback_context = ""
    is_pasted = bool((pasted_text or "").strip())

    if is_pasted:
        sources.append("pasted")
        raw_blocks.append(f"## 用户粘贴的参考资料\n{pasted_text.strip()[:12000]}")
        fallback_context = pasted_text.strip()[:600]
    else:
        # 第一层：高可信 API
        if content_kind in ("auto", "anime", "drama"):
            bgm = fetch_bangumi(query)
            if bgm:
                sources.append("bangumi")
                direct_terms.extend(bgm.get("terms") or [])
                fallback_context = bgm.get("summary") or ""
                raw_blocks.append(f"## Bangumi：{bgm['title']}（{bgm['title_cn']}）\n{bgm['summary']}")
                if bgm.get("terms"):
                    char_lines = "\n".join(f"- {t['src']} → {t['tr']}（{t.get('note', '')}）" for t in bgm["terms"][:30])
                    raw_blocks.append(f"## Bangumi 角色表\n{char_lines}")

        wiki_q = f"{query} {episode_title}".strip() if episode_title else query
        wikis = fetch_wikipedia(wiki_q)
        if not wikis and episode_title:
            wikis = fetch_wikipedia(query)
        for wk in wikis:
            sources.append(wk["source"])
            raw_blocks.append(f"## {wk['source']}：{wk['title']}\n{wk['text'][:2500]}")
            if not fallback_context:
                fallback_context = wk["text"][:600]

    result = {
        "context": fallback_context,
        "terms": direct_terms,
        "songs": [],
        "sources": sources,
    }

    from .. import lang as lang_mod
    from .translate import normalize_terms_orthography

    raw_tgts = getattr(getattr(rcfg, "project", None), "targets", None) or ["zh-Hans"]
    primary_tgt_pack = lang_mod.get(lang_mod.canonical(raw_tgts[0]))
    sys_prompt = research_system(primary_tgt_pack)

    # 若有配置 LLM：无第一层结果且允许联网补缺 → 第二层主动联网；有第一层结果 → 整理（若开启联网补缺且支持联网，可顺带补缺）
    if rcfg is not None and rcfg.llm_mode() == "api":
        base_prompt = (f"检索目标：{query}"
                       + (f"（单集：{episode_title}）" if episode_title else "")
                       + f"\n节目类型：{content_kind}\n\n"
                       + ("\n\n".join(raw_blocks) if raw_blocks else "（第一层结构化数据库未检索到条目）"))
        parsed = None
        if not is_pasted and online_fallback and (not raw_blocks or not direct_terms):
            try:
                parsed, online_tag = _call_online_llm(rcfg, sys_prompt, base_prompt + ONLINE_SUPPLEMENT_HINT, cache_dir=cache_dir)
                if parsed and online_tag:
                    sources.append(online_tag)
            except Exception as e:
                log(f"联网补缺跳过（回退普通整理）：{e}")
        if parsed is None and raw_blocks:
            try:
                from .client import LLM

                llm = LLM(rcfg, cache_dir=cache_dir, purpose="organize")
                parsed = llm.chat_json(sys_prompt, base_prompt)
            except Exception as e:
                log(f"联网资料 LLM 整理失败，返回原始检索结果：{e}")
        if isinstance(parsed, dict):
            if (parsed.get("context") or "").strip():
                result["context"] = parsed["context"].strip()
            if parsed.get("terms"):
                by_src = {t["src"]: dict(t) for t in direct_terms if t.get("src")}
                for t in parsed["terms"]:
                    if isinstance(t, dict) and (t.get("src") or "").strip():
                        src = t["src"].strip()
                        merged = dict(by_src.get(src, {}), **t)
                        merged["from"] = "import"
                        merged["scope"] = "series" if content_kind in ("auto", "anime", "drama") else "episode"
                        by_src[src] = merged
                result["terms"] = list(by_src.values())
            if parsed.get("songs"):
                result["songs"] = [s for s in parsed["songs"] if isinstance(s, dict) and (s.get("title") or "").strip()]
    if result.get("context") and primary_tgt_pack.code.startswith("zh"):
        result["context"] = primary_tgt_pack.normalize_orthography(result["context"])
    if result.get("terms"):
        normalize_terms_orthography(result["terms"], primary_tgt_pack)
    return result
