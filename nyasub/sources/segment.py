"""智能句界检测（ONNX SaT-3L-SM）+ 语言学文节约束全局 DP 字幕断句（零 PyTorch）。

定位：
- 解决云端/本机逐词转写（MAI-Transcribe-2.5、ElevenLabs Scribe v2/v3、Whisper、以及 MOSS 长段局部对齐后）
  在无标点快语速、长复合句、多说话人连续交替时容易出现的两类问题：
  1) 仅靠停顿/句号切分 → 缺少句号时合并成十几秒超长墙字，或无视说话人切换把两人台词粘在同一条；
  2) 机械按字数硬切 → 把日语助词/文节拆碎（如「森に / いたよ / な」错切在「よ | な」之间）。
- 架构（两级配合）：
  1) 神经句界概率（SBD）：本机 3 层 XLM-RoBERTa ONNX（strangelab/sat-3l-sm-onnx-int4-embeddings，约 143 MB，
     支持 85+ 语种，30 分钟全集 CPU 仅 ~1 秒），对无标点与带标点文本均能给出逐字符句末概率；
  2) 文节约束全局 DP：融合说话人硬边界、长静音硬边界、SBD 句界概率、句末/句中标点、声学停顿时长，
     以及语言包 `break_levels`（日语 Sudachi 文节禁切助词前、中文 jieba 词界、拉丁空格词界），
     在 O(N·K) 毫秒级求出全局最优字幕切分方案，同时完整保留逐词时间轴与说话人标签。
"""
from __future__ import annotations

import os
import re

import numpy as np

from .. import lang as lang_mod
from ..env import log

SEGMENT_V = 3

SBD_REPO = "strangelab/sat-3l-sm-onnx-int4-embeddings"
SBD_MODEL_FILE = "model_optimized.onnx"
SBD_TOK_REPO = "FacebookAI/xlm-roberta-base"
SBD_TOK_FILE = "tokenizer.json"
MIRROR_ENDPOINT = "https://hf-mirror.com"

MAX_TOKENS = 480
STRIDE_TOKENS = 240

_SENT_END = frozenset("。！？!?…")
_CLAUSE_PUNCT = frozenset("、，,;:")
_COMMA_PUNCT = frozenset("、，,")
_LEAD_CLOSE_PUNCT = re.compile(r"^(\s*)([、。，,;!！？?；：」』）\]\}】》〉]+)(.*)$", re.S)


def normalize_word_punct(words: list[dict]) -> list[dict]:
    """将误粘在词首的闭合标点（如 MAI-Transcribe ITN 产出的 '、400'、'。8'、'、3000'）剥离并归还到前一词末尾，
    既恢复前词的句末/分句标点特征（sent_end / clause_p），又彻底杜绝断句切分后顿号或句号悬在下一句句首。"""
    if not words:
        return []
    out: list[dict] = []
    for w in words:
        raw = str(w.get("w") or "")
        if not raw.strip():
            continue
        m = _LEAD_CLOSE_PUNCT.match(raw)
        if not m:
            out.append(dict(w))
            continue
        ws, punct, rest = m.groups()
        if rest.strip():
            if out and not str(out[-1]["w"]).endswith(punct):
                out[-1]["w"] = str(out[-1]["w"]) + punct
            out.append(dict(w, w=ws + rest.lstrip()))
        elif out:
            gap = float(w.get("s", 0.0)) - float(out[-1].get("e", 0.0))
            p_spk = (out[-1].get("speaker") or "").strip()
            c_spk = (w.get("speaker") or "").strip()
            if (p_spk and c_spk and p_spk != c_spk) or gap >= 0.5:
                if not str(out[-1]["w"]).endswith(punct):
                    out[-1]["w"] = str(out[-1]["w"]) + punct
            else:
                out.append(dict(w))
    return out
_CJK_LANGS = frozenset({"ja", "zh", "yue", "ko"})
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_LATIN_ALNUM_START = re.compile(r"^[A-Za-z0-9]")
_LATIN_ALNUM_END = re.compile(r"[A-Za-z0-9,.!?]$")

_SBD_CACHE: dict[tuple[str, str], tuple] = {}


# ---------------- ONNX SaT-3L-SM 加载与滑窗推理 ----------------


def _download_with_fallback(repo: str, filename: str, endpoint: str | None, cache_dir: str | None) -> str:
    from huggingface_hub import hf_hub_download

    endpoints: list[str | None] = []
    if endpoint:
        endpoints.append(endpoint)
    endpoints.append(None)
    if MIRROR_ENDPOINT not in endpoints:
        endpoints.append(MIRROR_ENDPOINT)

    last_err: Exception | None = None
    for ep in endpoints:
        kw = {}
        if ep:
            kw["endpoint"] = ep
        if cache_dir:
            kw["cache_dir"] = cache_dir
        try:
            return hf_hub_download(repo, filename, **kw)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"下载句界模型文件失败（{repo}/{filename}）：{last_err}") from last_err


def _load_sbd_model(c: dict | None = None):
    """加载并缓存 ONNX SaT-3L-SM（约 143 MB）与 XLM-RoBERTa tokenizer.json（约 9 MB）。"""
    c = c or {}
    endpoint = (c.get("hf_endpoint") or "").strip() or None
    download_root = (c.get("download_root") or "").strip() or None
    key = (endpoint or "", download_root or "")
    if key in _SBD_CACHE:
        return _SBD_CACHE[key]

    import onnxruntime as ort
    from tokenizers import Tokenizer

    log(f"智能断句（SaT-3L-SM）：加载本机 ONNX 句界模型（{SBD_REPO}，约 143 MB）…")
    model_path = _download_with_fallback(SBD_REPO, SBD_MODEL_FILE, endpoint, download_root)
    tok_path = _download_with_fallback(SBD_TOK_REPO, SBD_TOK_FILE, endpoint, download_root)

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    ncpu = os.cpu_count() or 4
    opts.intra_op_num_threads = min(8, max(2, ncpu - 2)) if ncpu >= 6 else ncpu
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(tok_path)

    inp_names = [i.name for i in sess.get_inputs()]
    mask_dtype = np.float16
    if len(sess.get_inputs()) > 1:
        t_str = str(sess.get_inputs()[1].type)
        if "float16" in t_str:
            mask_dtype = np.float16
        elif "float" in t_str:
            mask_dtype = np.float32
        else:
            mask_dtype = np.int64

    _SBD_CACHE[key] = (sess, tok, inp_names, mask_dtype)
    return sess, tok, inp_names, mask_dtype


def predict_sbd_probs(text: str, c: dict | None = None) -> list[float]:
    """返回与 text 等长的逐字符句末概率列表 probs[i] ∈ [0, 1]（表示在 text[i] 之后断句的概率）。
    使用带重叠的滑窗（480 token / 步长 240），自动兼容任意长文本。"""
    n = len(text)
    if n == 0:
        return []
    sess, tok, inp_names, mask_dtype = _load_sbd_model(c)

    enc = tok.encode(text, add_special_tokens=False)
    raw_ids = enc.ids
    raw_offsets = enc.offsets
    m = len(raw_ids)
    if m == 0:
        return [0.0] * n

    bos_id = tok.token_to_id("<s>")
    eos_id = tok.token_to_id("</s>")
    bos = 0 if bos_id is None else int(bos_id)
    eos = 2 if eos_id is None else int(eos_id)

    char_sum = np.zeros(n, dtype=np.float64)
    char_wt = np.zeros(n, dtype=np.float64)

    win = MAX_TOKENS
    stride = STRIDE_TOKENS
    start = 0
    while start < m:
        end = min(m, start + win)
        sub_ids = [bos] + raw_ids[start:end] + [eos]
        ids_arr = np.array([sub_ids], dtype=np.int64)
        feeds = {inp_names[0]: ids_arr}
        if len(inp_names) > 1:
            feeds[inp_names[1]] = np.ones_like(ids_arr, dtype=mask_dtype)
        logits = sess.run(None, feeds)[0][0]
        if logits.ndim == 2:
            logits = logits[:, 0]
        # 去掉首尾 <s> / </s>
        tok_logits = logits[1: 1 + (end - start)].astype(np.float32)
        tok_probs = 1.0 / (1.0 + np.exp(-np.clip(tok_logits, -30.0, 30.0)))

        L = end - start
        # 重叠窗内中间权重高、边缘权重低，避免窗边上下文缺失带来抖动
        if start == 0 and end == m:
            wts = np.ones(L, dtype=np.float64)
        else:
            pos = np.arange(L, dtype=np.float64)
            left_w = np.ones(L, dtype=np.float64) if start == 0 else np.minimum(1.0, (pos + 1.0) / 32.0)
            right_w = np.ones(L, dtype=np.float64) if end == m else np.minimum(1.0, (L - pos) / 32.0)
            wts = np.maximum(0.05, np.minimum(left_w, right_w))

        for k in range(L):
            a, b = raw_offsets[start + k]
            if b > a and b <= n:
                idx = b - 1
                char_sum[idx] += float(tok_probs[k]) * float(wts[k])
                char_wt[idx] += float(wts[k])
        if end >= m:
            break
        start += stride

    out = np.where(char_wt > 0.0, char_sum / np.maximum(char_wt, 1e-12), 0.0)
    return [float(x) for x in out]


# ---------------- 词流拼接与文节约束全局 DP 断句 ----------------


def _join_words_with_spans(words: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """将词列表拼成连续文本（中日韩直接连、拉丁词间补空格），同时返回每个词在文本中的 (char_start, char_end)。"""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    prev_tail = ""
    for w in words:
        raw = str(w.get("w") or "")
        tok = raw.strip() if not raw.startswith(" ") else raw.rstrip()
        if not tok:
            spans.append((pos, pos))
            continue
        if pos > 0 and not tok.startswith(" ") and _LATIN_ALNUM_START.match(tok) and _LATIN_ALNUM_END.search(prev_tail):
            parts.append(" ")
            pos += 1
        elif tok.startswith(" ") and pos == 0:
            tok = tok.lstrip()
        a = pos
        parts.append(tok)
        pos += len(tok)
        spans.append((a, pos))
        prev_tail = tok
    return "".join(parts), spans


def _is_cjk_mode(language: str, text: str) -> bool:
    code = (language or "").strip().lower().split("-")[0]
    if code in _CJK_LANGS:
        return True
    if code and code not in ("auto", ""):
        return False
    return bool(_CJK_CHAR_RE.search(text))


def _is_sent_end_word(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    last = s[-1]
    if last in _SENT_END:
        return True
    if last == ".":
        # 排除常见英文缩写（Mr. / Dr. / U.S.）与数字小数点（3.14）
        if re.search(r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|etc)\.$", s, re.I):
            return False
        if re.search(r"\d\.$", s):
            return False
        return True
    return False


def _is_clause_punct_word(text: str) -> bool:
    s = (text or "").strip()
    return bool(s) and s[-1] in _CLAUSE_PUNCT


def _dp_split_run(
    run_words: list[dict],
    language: str,
    sbd_probs: list[float] | None,
    max_chars: int = 0,
    max_dur: float = 0.0,
) -> list[list[dict]]:
    """对单段同说话人、无超长静音的连续词流执行文节约束全局 DP 切分。"""
    n = len(run_words)
    if n <= 1:
        return [run_words] if run_words else []

    text, spans = _join_words_with_spans(run_words)
    if not text:
        return [run_words]

    cjk = _is_cjk_mode(language, text)
    if cjk:
        lim_chars = max_chars if max_chars > 0 else 26
        ideal_chars = min(16, max(10, lim_chars - 8))
        min_chars = 3
        lim_dur = max_dur if max_dur > 0 else 6.0
        min_dur = 0.55
    else:
        lim_chars = max_chars if max_chars > 0 else 68
        ideal_chars = min(42, max(24, lim_chars - 20))
        min_chars = 8
        lim_dur = max_dur if max_dur > 0 else 6.5
        min_dur = 0.65

    # 语言学文节 / 词界等级：0=禁止拆开的词/文节内部（如助词前），1=普通词界，2=文节界（助词/助动词后），3=标点/空格
    code = (language or "").strip().lower().split("-")[0]
    if not code or code == "auto":
        code = "ja" if re.search(r"[\u3040-\u30ff]", text) else ("zh" if _CJK_CHAR_RE.search(text) else "en")
    try:
        blevels = lang_mod.get(code).break_levels(text)
    except Exception:
        blevels = {}

    # 预计算每个词边界 j (1..n-1，表示在 run_words[j-1] 和 run_words[j] 之间断开) 的属性
    cut_costs = [0.0] * (n + 1)
    strong_bound = [False] * (n + 1)
    strong_bound[0] = True
    strong_bound[n] = True

    for j in range(1, n):
        end_pos = spans[j - 1][1]
        next_start = spans[j][0]
        # 空格分隔语言，break_levels 记录在空格后的 next_start 处
        b_lvl = max(blevels.get(end_pos, 0), blevels.get(next_start, 0))
        w_prev_txt = str(run_words[j - 1].get("w") or "")
        sent_end = _is_sent_end_word(w_prev_txt)
        clause_p = _is_clause_punct_word(w_prev_txt)
        pause_s = max(0.0, float(run_words[j]["s"]) - float(run_words[j - 1]["e"]))

        p_sbd = 0.0
        if sbd_probs and end_pos > 0 and end_pos <= len(sbd_probs):
            p_sbd = float(sbd_probs[end_pos - 1])
            # 若紧跟着空白字符，兼容空白处的 token offset
            if next_start > end_pos and next_start <= len(sbd_probs):
                p_sbd = max(p_sbd, float(sbd_probs[next_start - 1]))

        # 文节保护：若语言学判定处于文节内部（如日语助词「が/を/に/よ/な」前）且既非标点又无明显停顿，
        # 严格抑制 SBD 抢切，避免把「森にいたよな」错切成「森にいたよ | な」。
        in_bunsetsu = (b_lvl == 0 and not sent_end and not clause_p and pause_s < 0.35)
        eff_sbd = p_sbd * (0.2 if in_bunsetsu else 1.0)

        cost = 4.6  # 基础断句成本：避免无故把 10 字正常短句拆碎成 4+6 字碎片
        cost -= 5.8 * eff_sbd
        if sent_end:
            cost -= 4.6
        elif clause_p:
            cost -= 1.8
        if pause_s >= 0.25:
            cost -= 3.2 * min(1.0, pause_s / 0.65)
        if b_lvl >= 2:
            cost -= 1.0
            # 日语定语助词「の」后紧接被修饰名词时，无标点且停顿不长时尽量不拆开（「生命への | 神秘」→ 保持整句）
            if cjk and w_prev_txt.strip().endswith("の") and not clause_p and not sent_end and pause_s < 0.9:
                cost += 2.2
        elif b_lvl == 1:
            cost -= 0.3
        elif in_bunsetsu:
            cost += 9.0

        cut_costs[j] = cost
        if sent_end or eff_sbd >= 0.45 or pause_s >= 0.35:
            strong_bound[j] = True

    # 预计算有效可见字符前缀和（去掉首尾标点/空格，准确反映阅读字数）
    vis_pref = [0] * (n + 1)
    for k in range(n):
        a, b = spans[k]
        seg_t = text[a:b]
        vis_pref[k + 1] = vis_pref[k] + len(seg_t)

    # 全局动态规划：限制单句回看跨度避免超长独白 O(N^2)（允许宽容度到 2.5x 限长，极端兜底照常可达）
    inf = 1e18
    dp = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0

    max_lookback_chars = max(lim_chars * 2 + 12, 48)
    max_lookback_dur = max(lim_dur * 2.2, 14.0)

    for j in range(1, n + 1):
        end_t = float(run_words[j - 1]["e"])
        best_val = inf
        best_i = j - 1
        for i in range(j - 1, -1, -1):
            n_ch = vis_pref[j] - vis_pref[i]
            dur = max(0.0, end_t - float(run_words[i]["s"]))
            if i < j - 1 and (n_ch > max_lookback_chars or dur > max_lookback_dur):
                break

            sc = 0.0
            if n_ch > lim_chars:
                sc += 2.6 * ((n_ch - lim_chars) ** 1.5)
            if dur > lim_dur:
                sc += 4.2 * ((dur - lim_dur) ** 1.5)
            # 鼓励切分均衡（例如 32 字切成 16+16 优于 26+6）
            sc += 0.025 * abs(n_ch - ideal_chars)

            # 孤立过短碎片惩罚：除非两端都是强句界/强停顿（保护「えっ？」「信乃！」「うん。」等真实短句不被吞并）
            if (n_ch < min_chars or dur < min_dur) and not (strong_bound[i] and strong_bound[j]):
                sc += 3.6

            # 切点代价计在起点 i（i > 0）
            cand = dp[i] + (cut_costs[i] if i > 0 else 0.0) + sc
            if cand < best_val:
                best_val = cand
                best_i = i
        dp[j] = best_val
        prev[j] = best_i

    # 回溯最优切分路径
    cuts: list[tuple[int, int]] = []
    cur = n
    while cur > 0:
        p = prev[cur]
        if p < 0 or p >= cur:
            p = cur - 1
        cuts.append((p, cur))
        cur = p
    cuts.reverse()
    return [run_words[a:b] for a, b in cuts if b > a]


def _merge_short_comma_prefixes(
    groups: list[list[dict]],
    language: str,
    max_chars: int = 0,
    max_dur: float = 0.0,
) -> list[list[dict]]:
    """带硬上限的窄范围收尾合并：把同说话人、短换气停顿内被误拆的逗号短起手/呼唤
    （如「母ちゃん、」+「俺教会まで荘兄を送ってくる。」）接回紧随其后的主句。

    - 从右向左扫描，让内层短起手优先贴合主句，再决定更外层语气词是否一并吸收；
    - 绝不跨句末标点（。！？），且合并后严守硬上限（低于单句 lim_chars / lim_dur），
      从机制上杜绝滚雪球合并出超长段落。
    """
    if len(groups) <= 1:
        return groups

    full_text, _ = _join_words_with_spans([w for g in groups for w in g])
    cjk = _is_cjk_mode(language, full_text)
    if cjk:
        lim_chars = max_chars if max_chars > 0 else 26
        lim_dur = max_dur if max_dur > 0 else 6.0
        max_prefix_ch = min(8, max(4, lim_chars // 3))
        cap_ch = min(max(lim_chars - 2, 0), 24)
        cap_dur = min(max(lim_dur - 1.0, 0.0), 5.0)
        stub_max_ch = 3
    else:
        lim_chars = max_chars if max_chars > 0 else 68
        lim_dur = max_dur if max_dur > 0 else 6.5
        max_prefix_ch = min(20, max(8, lim_chars // 3))
        cap_ch = min(max(lim_chars - 8, 0), 60)
        cap_dur = min(max(lim_dur - 1.5, 0.0), 5.0)
        stub_max_ch = 8

    max_prefix_dur = 0.95
    max_gap = 0.80

    items = [list(g) for g in groups if g]
    i = len(items) - 2
    while i >= 0:
        cur = items[i]
        nxt = items[i + 1]
        t1, _ = _join_words_with_spans(cur)
        t2, _ = _join_words_with_spans(nxt)
        t1 = t1.strip()
        t2 = t2.strip()
        if len(t1) < 2 or not t2:
            i -= 1
            continue

        d1 = max(0.0, float(cur[-1]["e"]) - float(cur[0]["s"]))
        gap = max(0.0, float(nxt[0]["s"]) - float(cur[-1]["e"]))
        merged_words = cur + nxt
        merged_text, _ = _join_words_with_spans(merged_words)
        merged_text = merged_text.strip()
        merged_dur = max(0.0, float(nxt[-1]["e"]) - float(cur[0]["s"]))

        # 避免把短呼唤粘到孤立的极短逗号残片上（如「信乃、」+「あ、」）
        nxt_is_comma_stub = t2[-1] in _COMMA_PUNCT and len(t2) <= stub_max_ch

        if (
            t1[-1] in _COMMA_PUNCT
            and len(t1) <= max_prefix_ch
            and d1 <= max_prefix_dur
            and gap <= max_gap
            and not nxt_is_comma_stub
            and len(merged_text) <= cap_ch
            and merged_dur <= cap_dur
        ):
            items[i] = merged_words
            items.pop(i + 1)
        i -= 1
    return items


def segment_word_stream(
    words: list[dict],
    language: str = "",
    mode: str = "sbd",
    c: dict | None = None,
    max_chars: int = 0,
    max_dur: float = 0.0,
    hard_pause: float = 1.2,
) -> list[dict]:
    """对连续逐词流按说话人硬边界 + 长停顿硬边界 + ONNX SBD + 文节 DP 切分为字幕段列表。"""
    clean_words = normalize_word_punct(words)
    if not clean_words:
        return []

    # 1) 硬边界拆分（绝不跨说话人或跨 >= hard_pause 长静音合并）
    runs: list[list[dict]] = [[clean_words[0]]]
    for w in clean_words[1:]:
        prev_w = runs[-1][-1]
        p_spk = (prev_w.get("speaker") or "").strip()
        c_spk = (w.get("speaker") or "").strip()
        spk_change = bool(p_spk and c_spk and p_spk != c_spk)
        gap = float(w["s"]) - float(prev_w["e"])
        if spk_change or gap >= hard_pause:
            runs.append([w])
        else:
            runs[-1].append(w)

    use_sbd = mode in ("sbd", "auto")
    sbd_failed = False
    out: list[dict] = []

    for run in runs:
        text, _ = _join_words_with_spans(run)
        probs: list[float] | None = None
        if use_sbd and not sbd_failed and len(run) >= 2 and len(text) >= 4:
            try:
                probs = predict_sbd_probs(text, c=c)
            except Exception as e:
                sbd_failed = True
                log(f"智能断句（SaT-3L-SM）不可用（{e}），退回规则+文节 DP 断句")

        groups = _dp_split_run(run, language=language, sbd_probs=probs, max_chars=max_chars, max_dur=max_dur)
        groups = _merge_short_comma_prefixes(groups, language=language, max_chars=max_chars, max_dur=max_dur)
        for g in groups:
            g_text, _ = _join_words_with_spans(g)
            g_text = g_text.strip()
            if not g_text:
                continue
            # 保留干净的词对象（去掉多余的内部重复 speaker，由段级统一保存）
            spk = next(((x.get("speaker") or "").strip() for x in g if (x.get("speaker") or "").strip()), "")
            clean_g = [{"w": x["w"], "s": round(float(x["s"]), 3), "e": round(float(x["e"]), 3)} for x in g]
            seg: dict = {
                "start": clean_g[0]["s"],
                "end": clean_g[-1]["e"],
                "text": g_text,
                "words": clean_g,
                "timing": "word",
            }
            if spk:
                seg["speaker"] = spk
            out.append(seg)
    return out


def resegment_segments(
    segs: list[dict],
    language: str = "",
    mode: str = "auto",
    c: dict | None = None,
    max_chars: int = 0,
    max_dur: float = 0.0,
    hard_pause: float = 1.2,
) -> list[dict]:
    """对 ASR 段落列表做智能断句重排：
    - 连续的逐词段（timing == 'word' 且含 words）合并回词流，经说话人/长停顿硬边界 + ONNX SBD + 文节 DP 重新切出自然字幕段；
    - 无逐词时间的段级结果（如短 MOSS 段或 Gemini 原生段）原样保留，不破坏已有时间轴和说话人。"""
    if not segs or mode == "off":
        return segs

    out: list[dict] = []
    word_buf: list[dict] = []

    def flush():
        if not word_buf:
            return
        out.extend(
            segment_word_stream(
                word_buf, language=language, mode=mode, c=c,
                max_chars=max_chars, max_dur=max_dur, hard_pause=hard_pause,
            )
        )
        word_buf.clear()

    for s in segs:
        ws = s.get("words") or []
        if s.get("timing") == "word" and ws:
            spk = (s.get("speaker") or "").strip()
            for w in ws:
                item = dict(w)
                if spk and not item.get("speaker"):
                    item["speaker"] = spk
                word_buf.append(item)
        else:
            flush()
            out.append(dict(s))
    flush()

    return [dict(s, id=f"a{k + 1}") for k, s in enumerate(out)]
