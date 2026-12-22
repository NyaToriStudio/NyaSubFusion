"""作品级歌曲库（<series>/songs.json）与内容驱动歌词对齐。

设计原则：
- 不按集数写死 OP/ED：作品级歌曲库存每首歌的完整歌词（lines: [{orig, tr: {lang: str}}]）；
- 任意一集出现连续的 type == "song" 区间（含 OP、ED、剧中插曲/哼唱）时：
  1. 先按内容模糊子序列匹配作品歌曲库 → 命中则直接替换为标准原文并锁定已有译文（保证十几集一字不差，
     且兼容单集剪辑、换 2 番、副歌切入、提前/延后换 OP/ED）；
  2. 未命中时，切**完整原声（带伴奏，非去伴奏人声轨）** + 作品名交由多模态模型辨认歌名与歌手，
     再优先通过 LRCLIB（免费高可信歌词库）获取官方完整歌词并做子序列模糊对齐；
  3. 匹配度不够高（如即兴哼唱、查不到词）时保留原听写，绝不强行乱替换；
- 翻译完成后将本集已对齐歌曲的译文沉淀回 series/songs.json，供后续集数复用。
"""
import functools
import re
import tempfile
from pathlib import Path

from rapidfuzz import fuzz

from .. import lang
from ..env import Cancelled, log
from ..llm import autoedit
from ..textutil import norm, ws_norm
from .store import load_json, save_json

SCHEMA_VERSION = 1
MIN_LINE_SIM = 48.0       # 单句模糊匹配最低相似度（兼容日式英语听错如 Shadow <-> Shall）
MIN_BLOCK_AVG_SIM = 52.0  # 整段平均相似度门槛（防止把即兴哼唱误套到别的歌）
MIN_MATCH_RATIO = 0.5     # 一段里至少这么多比例的句子对上才认定命中


def songs_path(series_dir: Path | None) -> Path | None:
    return (series_dir / "songs.json") if series_dir else None


def load_songs(series_dir: Path | None) -> list[dict]:
    p = songs_path(series_dir)
    if not p or not p.exists():
        return []
    return list(load_json(p, {"songs": []}).get("songs") or [])


def save_songs(series_dir: Path, songs: list[dict]) -> None:
    p = songs_path(series_dir)
    if p:
        save_json(p, {"version": SCHEMA_VERSION, "songs": songs})


def _song_id(title: str, artist: str = "") -> str:
    raw = f"{title}-{artist}".strip().lower()
    slug = re.sub(r"[^a-z0-9\u3040-\u30ff\u4e00-\u9fff]+", "-", raw).strip("-")
    return slug or "song"


def normalize_song(item: dict) -> dict | None:
    """规范化单首歌曲数据结构，确保 id/title/lines 字段干净一致。"""
    if not isinstance(item, dict):
        return None
    title = str(item.get("title") or "").strip()
    if not title:
        return None
    artist = str(item.get("artist") or "").strip()
    role = str(item.get("role") or "insert").strip() or "insert"
    source = str(item.get("source") or "manual").strip() or "manual"
    sid = str(item.get("id") or "").strip() or _song_id(title, artist)
    norm_lines = []
    for ln in (item.get("lines") or []):
        if isinstance(ln, str):
            orig = ln.strip()
            if orig:
                norm_lines.append({"orig": orig, "tr": {}})
        elif isinstance(ln, dict):
            orig = str(ln.get("orig") or "").strip()
            if not orig:
                continue
            tr_raw = ln.get("tr")
            tr_map = {str(k): str(v).strip() for k, v in tr_raw.items() if str(v).strip()} if isinstance(tr_raw, dict) else {}
            row: dict = {"orig": orig, "tr": tr_map}
            if ln.get("t") is not None:
                try:
                    row["t"] = round(float(ln["t"]), 3)
                except (TypeError, ValueError):
                    pass
            norm_lines.append(row)
    if not norm_lines:
        return None
    return {
        "id": sid,
        "title": title,
        "artist": artist,
        "role": role,
        "source": source,
        "lines": norm_lines,
    }


def _line_norm_key(text: str) -> str:
    return ws_norm(_strip_music(text)).casefold()


def sync_identical_line_translations(song: dict) -> int:
    """同一首歌内原文完全相同（忽略首尾音符、多余空白与英文大小写）的重复副歌行，自动向空白行同步已有译文。
    绝不覆盖用户已经填了不同译文的非空行。返回补齐的单元格数。"""
    lines = song.get("lines") or []
    known: dict[tuple[str, str], str] = {}
    langs: set[str] = set()
    for ln in lines:
        key = _line_norm_key(ln.get("orig", ""))
        if not key:
            continue
        for code, val in (ln.get("tr") or {}).items():
            v = str(val or "").strip()
            if v:
                langs.add(code)
                known.setdefault((key, code), v)
    filled = 0
    for ln in lines:
        key = _line_norm_key(ln.get("orig", ""))
        if not key:
            continue
        tr_map = ln.setdefault("tr", {})
        for code in langs:
            if not str(tr_map.get(code) or "").strip() and (key, code) in known:
                tr_map[code] = known[(key, code)]
                filled += 1
    return filled


def upsert_song(series_dir: Path, song_item: dict) -> dict:
    """新增或更新作品歌曲库中的单首歌曲；若同 id 已存在，自动保留相同原文行的既有译文，并同步同曲重复副歌行。"""
    clean = normalize_song(song_item)
    if not clean:
        raise ValueError("歌曲标题和歌词不能为空")
    songs = load_songs(series_dir)
    existing = next((s for s in songs if s.get("id") == clean["id"]), None)
    if existing:
        old_tr_by_orig = {}
        for ln in existing.get("lines") or []:
            key = _line_norm_key(ln.get("orig", ""))
            tr = ln.get("tr") or {}
            if key and tr:
                old_tr_by_orig[key] = dict(tr)
        for ln in clean["lines"]:
            key = _line_norm_key(ln.get("orig", ""))
            if key in old_tr_by_orig:
                merged = dict(old_tr_by_orig[key])
                merged.update(ln.get("tr") or {})
                ln["tr"] = merged
        sync_identical_line_translations(clean)
        songs = [clean if s.get("id") == clean["id"] else s for s in songs]
    else:
        sync_identical_line_translations(clean)
        songs.append(clean)
    save_songs(series_dir, songs)
    return clean


def translate_whole_song(song: dict, cfg, tgt_codes: list[str] | tuple[str, ...] = ("zh-Hans",),
                         cache_dir=None, src_code: str = "") -> int:
    """将一首歌词作为一个完整作品一次性连贯翻译（保留已有锁定行文风，重复副歌行强制同译）。
    - 若所有行在目标语言均已有译文，或未配置 API 大模型，直接返回 0（绝不抛错阻断入库）；
    - 返回新填入译文的歌词行计数（按首个目标语言或总填补行数计）。"""
    if not song or not song.get("lines"):
        return 0
    lines = song["lines"]
    total_filled = sync_identical_line_translations(song)
    targets = [lang.canonical(t) for t in (tgt_codes or ()) if t]
    if not targets:
        return total_filled
    need_targets = [t for t in targets if any(not str((ln.get("tr") or {}).get(t) or "").strip() for ln in lines)]
    if not need_targets or cfg is None or getattr(cfg, "llm_mode", lambda: "none")() != "api":
        return total_filled

    from ..llm.client import LLM

    # 自动判定歌词源语言：优先含日文假名/汉字判 ja，纯西文判 en，否则回退项目源语言
    joined_orig = "\n".join(ln.get("orig", "") for ln in lines)
    eff_src = src_code or getattr(getattr(cfg, "project", None), "source", "") or "ja"
    if not _JA_RE.search(joined_orig) and re.search(r"[A-Za-z]{2,}", joined_orig):
        eff_src = "en"
    try:
        src_pack = lang.get(eff_src)
    except Exception:
        src_pack = lang.get("ja")

    series_name = getattr(getattr(cfg, "project", None), "series", "") or ""
    ep_context = (getattr(getattr(cfg, "project", None), "context", "") or "")[:400]
    llm = LLM(cfg, cache_dir=cache_dir)

    for tgt_code in need_targets:
        missing_idxs = [idx for idx, ln in enumerate(lines) if not str((ln.get("tr") or {}).get(tgt_code) or "").strip()]
        if not missing_idxs:
            continue
        tgt_pack = lang.get(tgt_code)
        tgt_opts = getattr(getattr(cfg, "render", None), "lang_options", {}).get(tgt_code, {})
        system = (
            f"你是资深影视音乐与文学歌词译者（{src_pack.name}→{tgt_pack.name}）。\n"
            "你会收到一首歌曲的完整官方歌词（部分行可能已附带人工确认的锁定译文）。\n"
            "请先从头到尾通读整首歌词，把握整体意境、跨行句法与抒情韵律，再为所有未译行补齐自然优美、前后连贯的译文：\n"
            "- 已标「锁定译文」的行严禁修改，未译行的用词、人称、意象与句式风格须与锁定译文自然衔接；\n"
            "- 原文完全相同的重复副歌/叠句，必须采用完全一致的译文；\n"
            "- 只输出纯歌词译文内容，开头不要加 ♪/♬ 音符，不要加多余解释；\n"
            f"- {tgt_pack.prompt_target_rules(tgt_opts)}\n"
            '只输出 JSON：{"lines": [{"i": 行号整数, "tr": "该行译文"}]}，所有待译行号都必须输出。'
        )
        meta_rows = [f"歌曲：《{song.get('title') or ''}》" + (f"（歌手：{song['artist']}）" if song.get("artist") else "")]
        if series_name:
            meta_rows.append(f"所属作品：{series_name}")
        if ep_context:
            meta_rows.append(f"背景说明：{ep_context}")
        lyric_rows = []
        for idx, ln in enumerate(lines):
            existing_tr = str((ln.get("tr") or {}).get(tgt_code) or "").strip()
            tag = f"　〔锁定译文：{existing_tr}〕" if existing_tr else "　〔待译〕"
            lyric_rows.append(f"[{idx}] {ln.get('orig', '')}{tag}")
        user = "\n".join(meta_rows) + "\n\n## 完整歌词\n" + "\n".join(lyric_rows)
        try:
            log(f"歌曲整首翻译：正在统一翻译《{song.get('title')}》缺失的 {len(missing_idxs)}/{len(lines)} 行歌词（{tgt_code}）…")
            res = llm.chat_json(system, user)
        except Cancelled:
            raise
        except Exception as e:
            log(f"  歌曲整首翻译跳过（{e}），稍后按常规字幕翻译兜底")
            continue
        got_items = (res.get("lines") or res.get("items") or []) if isinstance(res, dict) else []
        if not isinstance(got_items, list):
            got_items = []
        for x in got_items:
            if not isinstance(x, dict):
                continue
            try:
                li = int(x.get("i") if x.get("i") is not None else x.get("index"))
            except (TypeError, ValueError):
                continue
            tr_val = tgt_pack.normalize_orthography(_strip_music(str(x.get("tr") or "").strip()).replace(" / ", " "))
            if 0 <= li < len(lines) and tr_val and not str((lines[li].get("tr") or {}).get(tgt_code) or "").strip():
                lines[li].setdefault("tr", {})[tgt_code] = tr_val
                total_filled += 1
        total_filled += sync_identical_line_translations(song)
    return total_filled


_PARENS_RE = re.compile(r"[（(\[][^）)\]]{1,24}[）)\]]")
_JA_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _strip_music(text: str) -> str:
    return re.sub(r"^[♪♬♫♩\s]+|[♪♬♫♩\s]+$", "", (text or "").strip())


def _strip_parens(text: str) -> str:
    """仅用于相似度比较：忽略任意语言歌词中的括号内容（和声 (yeah)、标注（合）、注音(はにゅう)等），绝不修改输出原文。"""
    return _PARENS_RE.sub("", text or "")


@functools.lru_cache(maxsize=2048)
def _ja_reading(text: str) -> str:
    """把含日语汉字/假名的歌词转为纯平假名读音（用于解决「玉の装い」vs「玉のよそおい」、「羨まじ」vs「うらやまじ」等汉字假名写法差异）。"""
    if not text or not _JA_RE.search(text):
        return ""
    try:
        ja = lang.get("ja")
        words = ja.annotate(text)
        parts = []
        for w in words:
            for seg in w.get("segs") or []:
                parts.append(seg[1] if len(seg) > 1 and seg[1] else seg[0])
        return norm("".join(parts))
    except Exception:
        return ""


MAX_SPAN_LINES = 4        # 单条 ASR 歌词最多合并对应歌词库中连续 4 行（防止截断丢半句）
MAX_K_TO_1 = 6            # 单行慢唱拖音最多由连续 6 条短语音碎段合对 1 行官方歌词
MAX_LOCAL_SKIP = 4        # 连续两句时间间隔 < 5s 时最多允许跳过这么多行歌词（禁止跨 30 行跳到歌名或跳进 2 番）
GAP_LINE_PENALTY = 12.0   # 匹配开始后，每跳过 1 行歌词的惩罚分（防无故跨行跳配）
CUE_SKIP_PENALTY = 6.0    # 匹配开始后，每跳过 1 条 ASR 句子的轻微惩罚分
RESUME_WINDOW_S = 90.0    # 同一集内被旁白/采访短暂盖住后同曲往后续接的最大间隔（秒）


def _pair_sim(a: str, b: str) -> float:
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    sim = float(fuzz.ratio(na, nb))
    if sim < 92.0 and (_JA_RE.search(a) or _JA_RE.search(b)):
        ra, rb = _ja_reading(a), _ja_reading(b)
        if ra and rb:
            sim = max(sim, float(fuzz.ratio(ra, rb)))
    return sim


def _line_sim(a: str, b: str) -> float:
    """整句覆盖相似度（全语言通用、无损）：
    同时比较保留括号与忽略括号内容（和声/标注/注音）的相似度取高值；含日语时兼顾读音相似度。"""
    ca, cb = _strip_music(a), _strip_music(b)
    sim = _pair_sim(ca, cb)
    if sim < 95.0 and (_PARENS_RE.search(ca) or _PARENS_RE.search(cb)):
        pa, pb = _strip_parens(ca), _strip_parens(cb)
        if pa and pb:
            sim = max(sim, _pair_sim(pa, pb))
    return sim


def _join_orig(lines: list[dict], j0: int, j1: int) -> str:
    parts = [ln.get("orig", "").strip() for ln in lines[j0:j1] if ln.get("orig", "").strip()]
    return " ".join(parts)


def _is_tiny_lyric_frag(text: str) -> bool:
    """判断一段歌词碎词是否为无法独立成屏的拖音单字/单词尾巴（如慢歌尾音拆出的 of / all / most 或日语单拍助词）。"""
    clean = _strip_music(text).strip()
    n_chars = len(norm(clean))
    if not n_chars:
        return True
    if _JA_RE.search(clean):
        return n_chars <= 2
    words = [w for w in re.split(r"\s+", clean) if norm(w)]
    return len(words) <= 1 or n_chars <= 5


def _split_line_for_two_cues(line_text: str, c1: str, c2: str) -> tuple[str, str, float] | None:
    """尝试把带空格/停顿标点的一行官方歌词拆成前后两半，分别对齐到相邻两条短 ASR 句（如「花はあるじ 鳥は友」->「花は主」+「鳥は友」）。
    返回 (part1, part2, avg_sim) 或 None。"""
    s = _strip_music(line_text)
    # 找出所有合理的空白/全角空格/顿号切分点
    seps = [m.span() for m in re.finditer(r"[\s　、，,/]+", s)]
    if not seps:
        return None
    best: tuple[str, str, float] | None = None
    for a, b in seps:
        p1, p2 = s[:a].strip(), s[b:].strip()
        if not p1 or not p2:
            continue
        sc1, sc2 = _line_sim(c1, p1), _line_sim(c2, p2)
        if sc1 >= 45.0 and sc2 >= 45.0:
            avg = (sc1 + sc2) / 2.0
            if avg >= MIN_LINE_SIM + 4.0 and (best is None or avg > best[2]):
                best = (p1, p2, avg)
    return best


def _partition_line_for_cues(line_text: str, cue_texts: list[str]) -> tuple[str, list[tuple[int, int]], float] | None:
    """将单行官方歌词 `line_text` 按词边界严格单调切分为 `K = len(cue_texts)` 段（2 <= K <= MAX_K_TO_1）。
    - K == 2：兼容既有双半句拆分；
    - K >= 3：专用于慢歌拖音拆碎（如 That's the time / you miss her most / of / all.），要求：
      1. 累积拼合与整行官方歌词的相似度必须随每条碎词严格单调递增（防误吞伴唱回声、即兴哼唱或下一句歌词）；
      2. 每条碎词与自己分到的词段相似度均达标，且后段确实含拖音短碎词。
    返回 (去音符后的官方整行 s, [(char_start, char_end), ...], score_per_cue) 或 None。"""
    k_cues = len(cue_texts)
    s = _strip_music(line_text)
    if not s or k_cues < 2 or k_cues > MAX_K_TO_1:
        return None
    seps = [m.span() for m in re.finditer(r"[\s　、，,/]+", s)]
    if not seps:
        return None

    if k_cues == 2:
        best2: tuple[tuple[int, int], tuple[int, int], float] | None = None
        for a, b in seps:
            p1, p2 = s[:a].strip(), s[b:].strip()
            if not p1 or not p2:
                continue
            sc1, sc2 = _line_sim(cue_texts[0], p1), _line_sim(cue_texts[1], p2)
            if sc1 >= 45.0 and sc2 >= 45.0:
                avg = (sc1 + sc2) / 2.0
                if avg >= MIN_LINE_SIM + 4.0 and (best2 is None or avg > best2[2]):
                    best2 = ((0, a), (b, len(s)), avg)
        if best2 is None:
            return None
        return s, [best2[0], best2[1]], best2[2]

    # K >= 3：先做累积整行相似度严格单调递增校验
    clean_cues = [_strip_music(x).strip() for x in cue_texts]
    if any(not norm(x) for x in clean_cues):
        return None
    if not any(_is_tiny_lyric_frag(x) for x in clean_cues[1:]):
        return None
    cum_sims = [_line_sim(" ".join(clean_cues[:m + 1]), s) for m in range(k_cues)]
    if cum_sims[-1] < 72.0:
        return None
    for m in range(1, k_cues):
        min_gain = 3.0 if m == k_cues - 1 else 2.5
        if cum_sims[m] < cum_sims[m - 1] + min_gain:
            return None

    tok_spans: list[tuple[int, int]] = []
    prev_e = 0
    for a, b in seps:
        if a > prev_e:
            tok_spans.append((prev_e, a))
        prev_e = b
    if prev_e < len(s):
        tok_spans.append((prev_e, len(s)))
    n_tok = len(tok_spans)
    if n_tok < k_cues or n_tok > 24:
        return None

    # 精确词边界 DP：把 n_tok 个词划分为 k_cues 段连续非空区间
    neg_inf = -1e9
    dp_tok = [[neg_inf] * (n_tok + 1) for _ in range(k_cues + 1)]
    back_tok = [[-1] * (n_tok + 1) for _ in range(k_cues + 1)]
    dp_tok[0][0] = 0.0
    for r in range(k_cues):
        min_sc = 50.0 if r < k_cues - 1 else 60.0
        for t_start in range(r, n_tok - (k_cues - r - 1)):
            if dp_tok[r][t_start] <= neg_inf / 2:
                continue
            c_start = tok_spans[t_start][0]
            for t_end in range(t_start + 1, n_tok - (k_cues - r - 1) + 1):
                piece = s[c_start:tok_spans[t_end - 1][1]].strip()
                if not piece:
                    continue
                sc = _line_sim(clean_cues[r], piece)
                if sc < min_sc:
                    continue
                cand_val = dp_tok[r][t_start] + sc
                if cand_val > dp_tok[r + 1][t_end]:
                    dp_tok[r + 1][t_end] = cand_val
                    back_tok[r + 1][t_end] = t_start

    if dp_tok[k_cues][n_tok] <= neg_inf / 2:
        return None
    avg_piece = dp_tok[k_cues][n_tok] / k_cues
    if avg_piece < 65.0:
        return None

    spans_out: list[tuple[int, int]] = []
    cur_t = n_tok
    for r in range(k_cues, 0, -1):
        prev_t = back_tok[r][cur_t]
        spans_out.append((tok_spans[prev_t][0], tok_spans[cur_t - 1][1]))
        cur_t = prev_t
    spans_out.reverse()
    return s, spans_out, max(avg_piece, cum_sims[-1])


def _collapse_kto1_clauses(run_bis: list[int], s: str, char_spans: list[tuple[int, int]]) -> list[tuple[int, str, list[int]]]:
    """将同一行官方歌词匹配的 K 条连续碎段折叠为 1 条整句或 2 条均衡半句：
    - 无法独立成屏的拖音单字/单词（如 most / of / all.）自动并入紧邻分句并顺延时间轴；
    - 最多保留 2 个分句（first / second），若合并后只剩 1 个分句则直接作为整行 1 对 1 锁译。
    返回 [(保留的主 cue block 索引, 官方原文片段, [被吸收进该主 cue 的后续 block 索引列表]), ...]。"""
    groups: list[list[int]] = []
    for idx_in_run in range(len(run_bis)):
        piece = s[char_spans[idx_in_run][0]:char_spans[idx_in_run][1]].strip()
        if groups and _is_tiny_lyric_frag(piece):
            groups[-1].append(idx_in_run)
        else:
            groups.append([idx_in_run])
    # 若首段本身也是极短单字碎词（如句首拖音 "Oh"），向后并入第二段
    if len(groups) >= 2:
        first_piece = s[char_spans[groups[0][0]][0]:char_spans[groups[0][-1]][1]].strip()
        if _is_tiny_lyric_frag(first_piece):
            groups[1] = groups[0] + groups[1]
            groups.pop(0)
    # 单行官方歌词最多拆为前后两半（避免 1 行拆成 3~4 屏影响阅读与词库对齐）
    while len(groups) > 2:
        lens = [len(norm(s[char_spans[g[0]][0]:char_spans[g[-1]][1]])) for g in groups]
        merge_at = min(range(len(groups) - 1), key=lambda r: lens[r] + lens[r + 1])
        groups[merge_at] = groups[merge_at] + groups[merge_at + 1]
        groups.pop(merge_at + 1)

    out: list[tuple[int, str, list[int]]] = []
    for g in groups:
        head_bi = run_bis[g[0]]
        text_slice = s[char_spans[g[0]][0]:char_spans[g[-1]][1]].strip()
        absorbed_bis = [run_bis[r] for r in g[1:]]
        out.append((head_bi, text_slice, absorbed_bis))
    return out


def find_song_blocks(cues: list[dict], max_gap: float = 12.0) -> list[list[int]]:
    """找出 cues 中连续的 type == 'song' 区间（返回索引列表的列表）。"""
    blocks: list[list[int]] = []
    cur: list[int] = []
    for i, c in enumerate(cues):
        if c.get("type") == "song":
            if cur and c["start"] - cues[cur[-1]]["end"] > max_gap:
                blocks.append(cur)
                cur = []
            cur.append(i)
        else:
            if cur and (i + 1 >= len(cues) or cues[i + 1].get("type") != "song"
                        or cues[i + 1]["start"] - cues[cur[-1]]["end"] > max_gap):
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)
    return blocks


def align_block_to_lines(block_cues: list[dict], song_lines: list[dict],
                         block_idxs: list[int] | None = None,
                         resume_after_line: int | None = None) -> tuple[dict[int, tuple[int, int]], float]:
    """将本集一段 song cues 做带局部连续性约束的 **N 对 M（1 对 1~4 + 2~6 对 1 拖音拆分）** 序列对齐到完整歌词 song_lines。
    - 自由入场：首条匹配可从任意歌词行开始（0 惩罚，完美支持 1 番 / 2 番 / 副歌切入）；
      若提供 resume_after_line（同一首歌被旁白/采访短暂盖住后的下一段），对往后顺延的行号给予温和同分优先加分；
    - 内部连续性约束：匹配开始后跳行扣分，且短时间间隔（<5s）内禁止跨越 > MAX_LOCAL_SKIP 行（彻底杜绝末尾词跨 30 行误吸歌名、或插曲跳到第 2 番）；
    - K 对 1 拆分：支持相邻 2~6 条纯 song 短句（如慢歌拖长音拆出的 That's the time / you miss her most / of / all.）精确合对单行官方歌词。
    返回 ({block内索引: (j0, j1) 半开区间}, 平均匹配相似度)。"""
    if not block_cues or not song_lines:
        return {}, 0.0
    n, m = len(block_cues), len(song_lines)
    texts = [c["orig"]["text"] for c in block_cues]
    eff_idxs = list(block_idxs) if (block_idxs and len(block_idxs) == n) else list(range(n))

    def _can_chain_kto1(i0: int, k_len: int) -> bool:
        if i0 + k_len > n:
            return False
        if k_len >= 3:
            if any(block_cues[r].get("type", "song") != "song" or block_cues[r].get("onscreen") for r in range(i0, i0 + k_len)):
                return False
            if block_cues[i0 + k_len - 1]["end"] - block_cues[i0]["start"] > 20.0:
                return False
        max_g = 6.0 if k_len == 2 else 4.5
        for r in range(i0 + 1, i0 + k_len):
            if eff_idxs[r] != eff_idxs[r - 1] + 1:
                return False
            if block_cues[r]["start"] - block_cues[r - 1]["end"] >= max_g:
                return False
        return True

    # 预计算所有合法匹配动作：(kind, i_start, i_end, j_start, j_end, score)
    # kind: "1toK" (i_end = i_start + 1) 或 "Kto1" (i_end = i_start + K, j_end = j_start + 1)
    by_end: dict[int, list[tuple[str, int, int, int, int, float]]] = {}
    for i in range(n):
        c_txt = texts[i]
        for j in range(m):
            for k in range(1, min(MAX_SPAN_LINES, m - j) + 1):
                sc = _line_sim(c_txt, _join_orig(song_lines, j, j + k))
                if sc >= MIN_LINE_SIM:
                    by_end.setdefault(i + 1, []).append(("1toK", i, i + 1, j, j + k, sc))
        # K 对 1 拆分（含 2 对 1 与 3~6 对 1 慢歌拖音碎词）
        for k_len in range(2, min(MAX_K_TO_1, n - i) + 1):
            if not _can_chain_kto1(i, k_len):
                break
            sub_texts = texts[i:i + k_len]
            for j in range(m):
                part = _partition_line_for_cues(song_lines[j].get("orig", ""), sub_texts)
                if part is not None:
                    _, _, avg_sc = part
                    bonus = 6.0 + 1.5 * (k_len - 2)
                    by_end.setdefault(i + k_len, []).append(("Kto1", i, i + k_len, j, j + 1, avg_sc * k_len + bonus))

    # 基于动作列表做局部最优序列 DP（动作数很小，O(A^2) 毫秒级且允许精确控制时间间隔与跳行上限）
    actions: list[tuple[str, int, int, int, int, float]] = []
    for i_end in sorted(by_end):
        actions.extend(by_end[i_end])
    if not actions:
        return {}, 0.0

    # 按 (i_start, j_start, i_end, j_end) 排序，保证前驱一定在前面
    actions.sort(key=lambda a: (a[1], a[3], a[2], a[4]))
    num_a = len(actions)

    def _entry_bonus(cj0: int) -> float:
        if resume_after_line is not None and 0 < resume_after_line <= cj0:
            return max(1.0, 4.0 - 0.15 * min(20, cj0 - resume_after_line))
        return 0.0

    dp = [a[5] + _entry_bonus(a[3]) for a in actions]   # 自由入场（带可选同曲前向续接微加分）
    prev_idx = [-1] * num_a

    for cur in range(num_a):
        _, ci0, ci1, cj0, cj1, c_sc = actions[cur]
        best_val = dp[cur]
        best_p = -1
        for p in range(cur):
            _, pi0, pi1, pj0, pj1, _ = actions[p]
            if pi1 > ci0 or pj1 > cj0:
                continue
            skip_lines = cj0 - pj1
            skip_cues = ci0 - pi1
            time_gap = max(0.0, block_cues[ci0]["start"] - block_cues[pi1 - 1]["end"])
            # 硬约束：时间紧凑（<5s）时禁止大幅跳行（如 Fate 跳 30 行到歌名、鳥は友跳 5 行到 2 番）
            max_skip = MAX_LOCAL_SKIP if time_gap < 5.0 else max(MAX_LOCAL_SKIP + 2, int(time_gap * 1.5))
            if skip_lines > max_skip:
                continue
            line_pen = GAP_LINE_PENALTY * min(skip_lines, 6) + 2.5 * max(0, skip_lines - 6)
            cue_pen = CUE_SKIP_PENALTY * skip_cues
            val = dp[p] + c_sc - line_pen - cue_pen
            if val > best_val:
                best_val = val
                best_p = p
        dp[cur] = best_val
        prev_idx[cur] = best_p

    best_end = max(range(num_a), key=lambda idx: dp[idx])
    chosen = []
    cur = best_end
    while cur >= 0:
        chosen.append(actions[cur])
        cur = prev_idx[cur]
    chosen.reverse()

    mapping: dict[int, tuple[int, int]] = {}
    scores: list[float] = []
    for kind, i0, i1, j0, j1, sc in chosen:
        if kind == "Kto1":
            k_len = i1 - i0
            bonus = 6.0 + 1.5 * (k_len - 2)
            per_sc = (sc - bonus) / max(1, k_len)
            for bi in range(i0, i1):
                mapping[bi] = (j0, j1)
                scores.append(per_sc)
        else:
            mapping[i0] = (j0, j1)
            scores.append(sc)

    if not mapping:
        return {}, 0.0

    # 通用 K 对 M 夹心桥接：当左右两个相邻锚点均高置信命中（>=60%），且中间夹着 K 条未匹配歌曲句（1<=K<=4）
    # 与 M 行未用官方歌词（1<=M<=4，且时间跨度合理），按顺序/时长比例桥接补全（救回日式英语、快说唱、失真唱腔等）。
    anchor_bis = sorted(mapping)
    for idx_a in range(len(anchor_bis) - 1):
        b_left, b_right = anchor_bis[idx_a], anchor_bis[idx_a + 1]
        k_cues = b_right - b_left - 1
        if not (1 <= k_cues <= 4):
            continue
        j_left_end = mapping[b_left][1]
        j_right_start = mapping[b_right][0]
        m_lines = j_right_start - j_left_end
        if not (1 <= m_lines <= 4):
            continue
        # 两侧锚点均需高置信，避免低置信错配引发连锁误桥接
        sc_left = _line_sim(texts[b_left], _join_orig(song_lines, *mapping[b_left]))
        sc_right = _line_sim(texts[b_right], _join_orig(song_lines, *mapping[b_right]))
        if sc_left < 60.0 or sc_right < 60.0:
            continue
        span_s = max(0.0, block_cues[b_right]["start"] - block_cues[b_left]["end"])
        if span_s < 0.5 * m_lines or span_s > 12.0 * m_lines:
            continue
        mid_bis = list(range(b_left + 1, b_right))
        if k_cues == m_lines:
            # 精确 1 对 1 顺序对应（1对1 日式英语、2对2 / 3对3 快说唱）
            for r, bi in enumerate(mid_bis):
                mapping[bi] = (j_left_end + r, j_left_end + r + 1)
        elif k_cues == 1:
            # 1 条长句涵盖 M 行（1 对 2~4 行说唱/快唱）
            mapping[mid_bis[0]] = (j_left_end, j_right_start)
        elif k_cues < m_lines:
            # K < M：按各 cue 时长比例把 M 行单调切分给 K 条 cue（每条至少分 1 行）
            durs = [max(0.2, block_cues[bi]["end"] - block_cues[bi]["start"]) for bi in mid_bis]
            tot_d = sum(durs)
            cur_j = j_left_end
            acc = 0.0
            for r, (bi, d) in enumerate(zip(mid_bis, durs)):
                rem_cues = k_cues - r - 1
                acc += d
                if rem_cues == 0:
                    nxt_j = j_right_start
                else:
                    target_j = j_left_end + int(round(m_lines * acc / tot_d))
                    nxt_j = max(cur_j + 1, min(j_right_start - rem_cues, target_j))
                mapping[bi] = (cur_j, nxt_j)
                cur_j = nxt_j

    avg = sum(scores) / len(scores)
    min_need = 1 if n == 1 else max(2, int(n * MIN_MATCH_RATIO + 0.5))
    if len(mapping) < min_need or avg < MIN_BLOCK_AVG_SIM or (n == 1 and avg < 70.0):
        return {}, 0.0
    return mapping, avg


def _calibrate_block_timing_with_lrc(block: list[dict], mapping: dict[int, tuple[int, int]], song_lines: list[dict]) -> None:
    """当歌曲带有精确 LRC 时间戳 `t` 时，用高置信锚点计算整首歌的全局时间偏移 offset，
    校准本段每条已对齐 cue 的起止时间（修正前奏后漂移 5~6 秒等大模型估时偏差）。"""
    anchors = []
    for bi, (j0, j1) in sorted(mapping.items()):
        c = block[bi]
        if c.get("_song_absorbed_into"):
            continue
        sp_role = (c.get("song_ref") or {}).get("split")
        if sp_role == "second":
            continue  # 后半句起点位于句中，不能拿来减整行句首 LRC 时间戳 t
        t_lrc = song_lines[j0].get("t")
        if t_lrc is None:
            continue
        if sp_role == "first" or _line_sim(c["orig"]["text"], _join_orig(song_lines, j0, j1)) >= 65.0:
            anchors.append((bi, c["start"] - float(t_lrc)))
    if len(anchors) < 2:
        return
    offs = sorted(d for _, d in anchors)
    med = offs[len(offs) // 2]
    # 剔除偏离中位数 > 2.5s 的离群锚点再取中位数
    inliers = [d for d in offs if abs(d - med) <= 2.5]
    if len(inliers) < 2:
        return
    offset = inliers[len(inliers) // 2]

    ordered = sorted(mapping.items())
    for idx, (bi, (j0, j1)) in enumerate(ordered):
        if block[bi].get("_song_absorbed_into"):
            continue
        is_second_half = (block[bi].get("song_ref") or {}).get("split") == "second"
        t0 = song_lines[j0].get("t")
        if t0 is None:
            continue
        if is_second_half:
            new_start = block[bi]["start"]
        else:
            new_start = round(max(0.0, float(t0) + offset), 3)
            # 若与本条已对准的时间相差过大（>4.5s）且本条本身已是 aligned（如 TV Size 剪短了 Full Ver. 的前奏/间奏），不强行拉偏
            if abs(new_start - block[bi]["start"]) > 4.5 and block[bi].get("timing") == "aligned":
                continue
        next_has_second = (
            idx + 1 < len(ordered)
            and ordered[idx + 1][1] == (j0, j1)
            and (block[ordered[idx + 1][0]].get("song_ref") or {}).get("split") == "second"
        )
        if next_has_second:
            sec_c = block[ordered[idx + 1][0]]
            new_end = round(max(new_start + 0.3, sec_c["start"] - 0.05), 3)
        else:
            next_t = song_lines[j1].get("t") if j1 < len(song_lines) else None
            if next_t is not None and float(next_t) > float(t0) and float(next_t) - float(t0) <= 12.0:
                new_end = round(float(next_t) + offset - 0.08, 3)
            else:
                dur = max(1.5, block[bi]["end"] - block[bi]["start"])
                new_end = round(new_start + dur, 3)
        if new_end <= new_start + 0.3:
            new_end = round(new_start + 1.5, 3)
        # 单句时长异常拉长（>10s，通常是 Full Ver. 间奏）时收紧为原时长（但保留吸收尾音后的真实原时长）
        orig_dur = max(2.0, block[bi]["end"] - block[bi]["start"])
        if new_end - new_start > max(10.0, orig_dur + 1.0):
            new_end = round(new_start + min(12.0, orig_dur), 3)
        block[bi]["start"] = new_start
        block[bi]["end"] = new_end
        if idx > 0:
            prev_c = block[ordered[idx - 1][0]]
            if not prev_c.get("_song_absorbed_into") and prev_c["end"] > new_start:
                prev_c["end"] = round(max(prev_c["start"] + 0.3, new_start - 0.05), 3)


def match_song_library(block_cues: list[dict], songs: list[dict],
                       block_idxs: list[int] | None = None,
                       resume_state: tuple[str, int, float] | None = None) -> tuple[dict | None, dict[int, tuple[int, int]], float]:
    """在作品歌曲库中找最匹配的歌及其行映射。
    resume_state: (prev_song_id, prev_max_line_end, prev_end_time)，用于在相隔 <= RESUME_WINDOW_S 时为同曲提供往后续接先验。"""
    best_song, best_map, best_score = None, {}, 0.0
    block_start = block_cues[0]["start"] if block_cues else 0.0
    for song in songs:
        lines = song.get("lines") or []
        resume_j = None
        if (resume_state and song.get("id") == resume_state[0]
                and 0.0 <= block_start - resume_state[2] <= RESUME_WINDOW_S):
            resume_j = resume_state[1]
        mapping, avg = align_block_to_lines(block_cues, lines, block_idxs=block_idxs, resume_after_line=resume_j)
        if not mapping:
            continue
        score = avg * (len(mapping) / max(1, len(block_cues)))
        if score > best_score:
            best_song, best_map, best_score = song, mapping, score
    return best_song, best_map, best_score


IDENTIFY_SYSTEM = """你是影视音乐与动漫歌曲识别助手。
给你一段影视作品里的歌曲完整原声（含伴奏或角色哼唱），以及听写出来的几句参考歌词和作品信息。
请辨认这首歌的准确歌名、歌手和类型（OP / ED / insert 剧中插曲或童谣）。
拿不准或只是无名即兴哼唱时，title 留空字符串，绝不要瞎猜。
只输出 JSON：{"title": "歌名", "artist": "歌手（知道才填）", "role": "OP|ED|insert"}"""


def identify_song_from_audio(orig_wav, a: float, b: float, block_cues: list[dict], cfg, cache_dir=None) -> dict | None:
    """切完整原声（带伴奏）交由支持音频的多模态模型辨认歌名与歌手。"""
    if not orig_wav or not Path(orig_wav).exists():
        return None
    ep = cfg.endpoint("listen")
    if ep.get("kind", "openai") not in ("openai", "agy") or not ep.get("model"):
        ep = cfg.endpoint("asr")
        if ep.get("kind", "openai") not in ("openai", "agy") or not ep.get("model"):
            return None
        purpose = "asr"
    else:
        purpose = "listen"

    from ..sources.asr_api import _encode
    from ..llm.client import LLM

    # 取前 45 秒完整原声（含前奏与主歌/副歌，足够辨认歌名）
    clip_end = min(b, a + 45.0)
    tmp = tempfile.TemporaryDirectory(prefix="nyasub-song-", ignore_cleanup_errors=True)
    try:
        path, fmt = _encode(orig_wav, max(0.0, a - 1.0), clip_end, Path(tmp.name) / "song", fallback="wav")
        sample_lines = "\n".join(_strip_music(c["orig"]["text"]) for c in block_cues[:8])
        user = (f"所属作品：{cfg.project.series or '（未知）'}\n"
                f"节目说明：{(cfg.project.context or '')[:300]}\n"
                f"这段音频长 {clip_end - a:.1f} 秒，参考听写歌词：\n{sample_lines}\n\n请辨认歌名和歌手。")
        llm = LLM(cfg, cache_dir=cache_dir, purpose=purpose)
        res = llm.chat_json(IDENTIFY_SYSTEM, user, audio=(path, fmt))
        if isinstance(res, dict) and (res.get("title") or "").strip():
            return {
                "title": res["title"].strip(),
                "artist": (res.get("artist") or "").strip(),
                "role": (res.get("role") or "insert").strip(),
            }
    except Exception as e:
        log(f"  歌曲辨认跳过：{e}")
    finally:
        tmp.cleanup()
    return None


def _apply_song_to_block(cues: list[dict], idxs: list[int], song: dict,
                         mapping: dict[int, tuple[int, int]], cfg,
                         orig_wav=None, vocals_wav=None, tgt_code: str = "zh-Hans") -> int:
    """将已匹配好的 song + mapping 应用到 cues[idxs]（原位替换 orig、吸收拖音孤词、锁定已有译文、声学卡拍/LRC 校准）。"""
    sync_identical_line_translations(song)
    block = [cues[i] for i in idxs]
    # 处理共享同一单行 (j0, j0 + 1) 的 K 对 1 连续碎段（2 对 1 均衡拆分 + 3~6 对 1 拖音孤词吸收合并）
    split_pairs: dict[int, tuple[str, str]] = {}
    absorbed_into: dict[int, int] = {}
    ordered_bis = sorted(mapping)
    k_idx = 0
    while k_idx < len(ordered_bis):
        b_start = ordered_bis[k_idx]
        span_cur = mapping[b_start]
        run_bis = [b_start]
        while (k_idx + len(run_bis) < len(ordered_bis)
               and ordered_bis[k_idx + len(run_bis)] == run_bis[-1] + 1
               and idxs[run_bis[-1] + 1] == idxs[run_bis[-1]] + 1
               and mapping[ordered_bis[k_idx + len(run_bis)]] == span_cur
               and span_cur[1] - span_cur[0] == 1):
            run_bis.append(ordered_bis[k_idx + len(run_bis)])
        if len(run_bis) >= 2:
            line_orig = song["lines"][span_cur[0]].get("orig", "")
            part = _partition_line_for_cues(line_orig, [block[b]["orig"]["text"] for b in run_bis])
            if part is not None:
                s_clean, char_spans, _ = part
                clauses = _collapse_kto1_clauses(run_bis, s_clean, char_spans)
                for head_bi, _, abs_bis in clauses:
                    if abs_bis:
                        head_c = block[head_bi]
                        head_c["end"] = max(head_c["end"], *(block[ab]["end"] for ab in abs_bis))
                        merged_srcs = list(head_c.get("sources") or [])
                        for ab in abs_bis:
                            for s_id in (block[ab].get("sources") or ()):
                                if s_id not in merged_srcs:
                                    merged_srcs.append(s_id)
                            absorbed_into[ab] = head_bi
                            block[ab]["_song_absorbed_into"] = head_c["id"]
                        head_c["sources"] = merged_srcs
                if len(clauses) == 2:
                    split_pairs[clauses[0][0]] = (clauses[0][1], "first")
                    split_pairs[clauses[1][0]] = (clauses[1][1], "second")
                k_idx += len(run_bis)
                continue
        k_idx += 1

    active_mapping: dict[int, tuple[int, int]] = {bi: sp for bi, sp in mapping.items() if bi not in absorbed_into}
    matched_cues = []
    for bi, (j0, j1) in sorted(active_mapping.items()):
        c = block[bi]
        prev_orig = (c.get("orig") or {}).get("text") or ""
        has_sub = any(str(s).startswith("c") for s in (c.get("sources") or ()))
        if bi in split_pairs:
            std_orig = split_pairs[bi][0]
        else:
            std_orig = _join_orig(song["lines"], j0, j1)
        if not std_orig.startswith(("♪", "♬")):
            std_orig = "♪ " + std_orig
        c["orig"]["text"] = std_orig
        ref: dict = {"id": song["id"], "title": song["title"], "lines": [j0, j1]}
        if bi in split_pairs:
            ref["split"] = split_pairs[bi][1]
            line_obj = song["lines"][j0] if 0 <= j0 < len(song["lines"]) else {}
            line_tr_map = {k: str(v).strip() for k, v in (line_obj.get("tr") or {}).items() if str(v).strip()}
            if line_tr_map:
                ref["line_orig"] = _strip_music(line_obj.get("orig", ""))
                ref["line_tr"] = line_tr_map
        flags = list(c.get("flags") or [])
        c["flags"] = flags
        if has_sub and norm(prev_orig) != norm(std_orig):
            ref["orig_before"] = prev_orig  # 旧版界面读这个；新版统一读 auto_edits
            autoedit.record(c, "song", "orig", prev_orig, std_orig, applied=True,
                            reason=f"歌词已由歌曲库《{song['title']}》替换，与自带字幕不同")
        else:
            autoedit.drop(c, "song", "orig")
        c["song_ref"] = ref
        if bi not in split_pairs:
            tr_parts = [(song["lines"][k].get("tr") or {}).get(tgt_code, "").strip() for k in range(j0, j1)]
            if tr_parts and all(tr_parts):
                locked_tr = " ".join(tr_parts)
                if not locked_tr.startswith(("♪", "♬")):
                    locked_tr = "♪ " + locked_tr
                c.setdefault("tr", {})[tgt_code] = {"text": locked_tr}
                c["song_locked"] = True
        matched_cues.append(c)

    # 时间轴校准：优先对替换后的官方歌词做二次声学强制对齐（仅针对未被吸收的存活条目）；否则退回 LRC 偏移校准。
    surviving_block = [c for bi, c in enumerate(block) if bi not in absorbed_into]
    realigned = 0
    align_wav = vocals_wav if (vocals_wav and Path(vocals_wav).exists()) else orig_wav
    if (matched_cues and surviving_block and align_wav and Path(align_wav).exists()
            and (getattr(getattr(cfg, "asr", None), "api_timing_provider", "") == "forced_align"
                 or getattr(getattr(cfg, "asr", None), "align_fallback", False))):
        try:
            from ..sources import forced_align

            src_lang = (matched_cues[0].get("orig") or {}).get("lang") or ""
            prev_cue_end = cues[idxs[0] - 1]["end"] + 0.05 if idxs[0] > 0 else None
            next_cue_start = cues[idxs[-1] + 1]["start"] - 0.05 if idxs[-1] + 1 < len(cues) else None
            realigned = forced_align.align_subset(surviving_block, align_wav, language=src_lang,
                                                  c=cfg.asr.model_dump(), min_start_s=prev_cue_end,
                                                  max_end_s=next_cue_start)
            if realigned:
                log(f"歌曲对齐：已对《{song['title']}》的 {realigned} 句歌词完成二次声学卡拍")
        except Exception as e:
            log(f"歌曲对齐：二次声学卡拍跳过（{e}）")
    if not realigned:
        _calibrate_block_timing_with_lrc(block, active_mapping, song["lines"])
    return len(matched_cues)


def align_and_fill_songs(cues: list[dict], series_dir: Path | None, cfg, cache_dir=None,
                         orig_wav=None, tgt_code: str = "zh-Hans", vocals_wav=None) -> int:
    """在翻译前对 cues 中连续的 song 区间进行歌曲库匹配与官方歌词对齐。
    - 命中作品歌曲库（或新辨曲入库）时，若词库尚有未译行且已配置 API 模型，先整首一次性连贯译完并落盘；
    - 整行匹配的条目直接锁定 tr（cue["song_locked"] = True）；半句拆分条目写入整句标准译文参照；
    - 支持跨对话打断的同曲前向续接对齐，以及 2~6 对 1 慢歌拖音孤词吸收合并。
    返回成功对齐的句子数。"""
    blocks = find_song_blocks(cues)
    if not blocks:
        return 0
    songs = load_songs(series_dir)
    for sg in songs:
        sync_identical_line_translations(sg)
    raw_targets = getattr(getattr(cfg, "project", None), "targets", None) or [tgt_code]
    all_targets = [lang.canonical(t) for t in raw_targets if t] or [tgt_code]
    if tgt_code not in all_targets:
        all_targets.insert(0, tgt_code)

    aligned_total = 0
    resume_state: tuple[str, int, float] | None = None

    for idxs in blocks:
        block = [cues[i] for i in idxs]
        song, mapping, _ = match_song_library(block, songs, block_idxs=idxs, resume_state=resume_state)
        if song:
            log(f"歌曲对齐：命中作品歌曲库《{song['title']}》（对齐 {len(mapping)}/{len(block)} 句）")
        else:
            ident = identify_song_from_audio(orig_wav, block[0]["start"], block[-1]["end"], block, cfg, cache_dir)
            if not ident:
                continue
            from ..llm import research

            series_name = getattr(getattr(cfg, "project", None), "series", "") or ""
            lookup = research.lookup_song_candidates(
                ident["title"], ident.get("artist", ""), series=series_name, cfg=cfg, cache_dir=cache_dir,
            )
            cands = list(lookup.get("candidates") or [])
            if not cands:
                online_draft = research.fetch_lyrics_online_draft(
                    ident["title"], ident.get("artist", ""), series=series_name, cfg=cfg, cache_dir=cache_dir,
                )
                if online_draft:
                    cands = [online_draft]
            for cand in cands:
                cand_lines = cand.get("lines") or []
                m2, _ = align_block_to_lines(block, cand_lines, block_idxs=idxs)
                if m2:
                    song = normalize_song({
                        "title": cand["title"],
                        "artist": cand.get("artist", ""),
                        "role": ident.get("role") or "insert",
                        "lines": cand_lines,
                        "source": cand.get("source", "lrclib"),
                    })
                    if not song:
                        continue
                    mapping = m2
                    songs = [s for s in songs if s.get("id") != song["id"]] + [song]
                    if series_dir:
                        save_songs(series_dir, songs)
                    log(f"歌曲对齐：识别为《{song['title']}》（{song.get('artist') or '未知歌手'}），已从 {song['source']} 对齐 {len(mapping)}/{len(block)} 句")
                    break

        if not song or not mapping:
            continue

        # 入库/命中即整首翻译：一次性补齐整首歌的未译行，确保跨段/重复副歌 100% 连贯一致
        if translate_whole_song(song, cfg, all_targets, cache_dir=cache_dir) > 0 and series_dir:
            songs = [song if s.get("id") == song["id"] else s for s in songs]
            save_songs(series_dir, songs)

        aligned_total += _apply_song_to_block(
            cues, idxs, song, mapping, cfg, orig_wav=orig_wav, vocals_wav=vocals_wav, tgt_code=tgt_code,
        )
        max_j_end = max(j1 for _, j1 in mapping.values())
        max_end_t = max(block[bi]["end"] for bi in mapping if not block[bi].get("_song_absorbed_into"))
        resume_state = (song["id"], max_j_end, max_end_t)

    # 清除已被前句吸收的拖音孤词条目（如慢歌尾音拆出的孤立 "of" / "all."）
    if any(c.get("_song_absorbed_into") for c in cues):
        cues[:] = [c for c in cues if not c.get("_song_absorbed_into")]

    return aligned_total


def align_selected_cues_with_song(cues: list[dict], target_ids: list[str], song_item: dict, cfg,
                                  orig_wav=None, vocals_wav=None, tgt_code: str = "zh-Hans") -> dict:
    """审校页多选「对齐歌曲」核心：针对用户指定的 target_ids 与确认好的 song 做对齐、锁定译文与时间轴校准。
    - 绝不修改传入 cues（内部深拷贝）；
    - 返回 {"song", "matched", "total", "locked", "updates", "need_translate_ids", "aligned_cues"}。"""
    import copy

    song = normalize_song(song_item)
    if not song:
        raise ValueError("无效的歌曲数据（缺少歌名或歌词）")
    sync_identical_line_translations(song)
    want = set(target_ids)
    work = copy.deepcopy(cues)
    idxs = [i for i, c in enumerate(work) if c["id"] in want]
    if not idxs:
        return {"song": song, "matched": 0, "total": 0, "locked": 0, "updates": {}, "need_translate_ids": [], "aligned_cues": []}

    for i in idxs:
        work[i]["type"] = "song"
    block = [work[i] for i in idxs]

    # 若前文 <= 90s 内已有同一首歌的已对齐段落，传入续接行号避免后半段重复副歌错归到前半段
    resume_j: int | None = None
    first_start = block[0]["start"]
    for prev_c in work[:idxs[0]]:
        pref = prev_c.get("song_ref") or {}
        if (pref.get("id") == song["id"] or (song.get("title") and pref.get("title") == song["title"])):
            if 0.0 <= first_start - prev_c["end"] <= RESUME_WINDOW_S:
                pspan = pref.get("lines")
                if isinstance(pspan, list) and len(pspan) == 2:
                    resume_j = max(resume_j or 0, int(pspan[1]))

    mapping, avg_sim = align_block_to_lines(block, song["lines"], block_idxs=idxs, resume_after_line=resume_j)

    matched = 0
    if mapping:
        matched = _apply_song_to_block(
            work, idxs, song, mapping, cfg, orig_wav=orig_wav, vocals_wav=vocals_wav, tgt_code=tgt_code,
        )

    updates: dict[str, dict] = {}
    need_translate_ids: list[str] = []
    locked = 0
    for i in idxs:
        c = work[i]
        cid = c["id"]
        if c.get("_song_absorbed_into"):
            updates[cid] = {"delete": True}
            continue
        upd: dict = {"type": "song"}
        if c.get("song_ref"):
            upd["orig"] = c["orig"]["text"]
            upd["start"] = c["start"]
            upd["end"] = c["end"]
            upd["song_ref"] = c["song_ref"]
            if c.get("sources") is not None:
                upd["sources"] = c["sources"]
            if c.get("song_locked") and tgt_code in (c.get("tr") or {}):
                upd["tr"] = {tgt_code: c["tr"][tgt_code]["text"]}
                upd["song_locked"] = True
                locked += 1
            else:
                need_translate_ids.append(cid)
        else:
            need_translate_ids.append(cid)
        updates[cid] = upd

    surviving_aligned = [work[i] for i in idxs if not work[i].get("_song_absorbed_into")]
    surviving_work = [c for c in work if not c.get("_song_absorbed_into")]
    return {
        "song": song,
        "matched": matched,
        "total": len(idxs),
        "avg_sim": round(avg_sim, 1),
        "locked": locked,
        "updates": updates,
        "need_translate_ids": need_translate_ids,
        "aligned_cues": surviving_aligned,
        "work_cues": surviving_work,
    }


def save_translated_songs(cues: list[dict], series_dir: Path | None, tgt_code: str) -> int:
    """翻译完成后，把本集已对齐歌曲的新译文沉淀回作品级 songs.json，供后续集数复用。
    - 1 对 1 整行匹配：仅当本条原文确实覆盖完整歌词行时写入；
    - 2 对 1 拆分匹配（split == "first" / "second"）：仅当同一歌词行的前后两半都有译文时拼接后写入，
      绝不把前半句译文单独写进整行歌词（避免后续集数整行命中时译文少一半）。"""
    if not series_dir:
        return 0
    songs = load_songs(series_dir)
    if not songs:
        return 0
    by_id = {s["id"]: s for s in songs}
    updated = 0
    pending_first: dict[tuple[str, int], str] = {}

    for c in cues:
        ref = c.get("song_ref")
        if not ref or ref.get("id") not in by_id:
            continue
        song = by_id[ref["id"]]
        song_lines = song.get("lines") or []
        span = ref.get("lines")
        split_role = ref.get("split")
        tr_text = lang.get(tgt_code).normalize_orthography(_strip_music(((c.get("tr") or {}).get(tgt_code) or {}).get("text", "")))

        if isinstance(span, list) and len(span) == 2:
            j0, j1 = span
            if j1 - j0 != 1 or not (0 <= j0 < len(song_lines)):
                continue
            key = (ref["id"], j0)
            if split_role == "first":
                if tr_text:
                    pending_first[key] = tr_text
                else:
                    pending_first.pop(key, None)
                continue
            if split_role == "second":
                first_tr = pending_first.pop(key, "")
                if not first_tr or not tr_text:
                    continue
                tr_map = song_lines[j0].setdefault("tr", {})
                if not tr_map.get(tgt_code):
                    tr_map[tgt_code] = f"{first_tr} {tr_text}"
                    updated += 1
                continue
            if not tr_text:
                continue
            # 非拆分 1 对 1：校验本条原文与歌词库整行一致，防止旧数据/半句误污染整行译文
            cue_orig = _strip_music((c.get("orig") or {}).get("text", ""))
            line_orig = _strip_music(song_lines[j0].get("orig", ""))
            if cue_orig and line_orig and cue_orig != line_orig:
                continue
            tr_map = song_lines[j0].setdefault("tr", {})
            if not tr_map.get(tgt_code):
                tr_map[tgt_code] = tr_text
                updated += 1
        elif tr_text and isinstance(ref.get("line"), int) and 0 <= ref["line"] < len(song_lines):
            tr_map = song_lines[ref["line"]].setdefault("tr", {})
            if not tr_map.get(tgt_code):
                tr_map[tgt_code] = tr_text
                updated += 1

    for sg in songs:
        updated += sync_identical_line_translations(sg)

    if updated:
        save_songs(series_dir, songs)
        log(f"作品歌曲库已更新：沉淀 {updated} 句标准歌词译文")
    return updated
