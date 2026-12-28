"""外挂字幕读取：srt / ass / vtt，以及从 ARIB / ARIB-TTML 转出的字幕。统一成 [{start,end,text}]。"""
import hashlib
import io
import os
import re
import statistics

import pysubs2

SUB_EXTS = (".srt", ".ass", ".ssa", ".vtt")
_TAG = re.compile(r"\{[^}]*\}")
_FS = re.compile(r"\\fs(\d+(?:\.\d+)?)")
_POS = re.compile(r"\\pos\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")
_COLOR = re.compile(r"\\1?c&H([0-9A-Fa-f]+)&")
# 行首的说话人标记：“- ”（SRT 常见的对话格式）、“（名字）+ 台词”、⚟（画外音）、≪（电话 / 广播里的声音）；
# 单独一行的括号声音说明（如「（拍手）」「（笑い声）」，右括号后没有台词）不算换人标记。
_LABEL = re.compile(r"^\s*(?:[-－‐]\s*\S|[（(][^）)]{1,12}[）)]\s*\S|[⚟≪])")


def _moved(a, b):
    """相邻两行看不看得出换了一个人：True 换了、False 没换、None 看不出来（交给大模型）。
    颜色 / 样式不一样，或者左右两边都离得很远：换了；左对齐 / 右对齐（缩进一两个字也算）：没换；
    其他（错开一点、没有任何线索的纯文字字幕）：看不出来。居中不算对齐：两个人的话碰巧中心差不多的很常见。"""
    if a is None or b is None:
        return None
    if a[0] != b[0]:
        return True
    if a[1] is None or b[1] is None:
        return None
    tol = max(a[3], b[3])
    if abs(a[1] - b[1]) <= tol or abs(a[2] - b[2]) <= tol:
        return False
    if abs(a[1] - b[1]) > 3 * tol and abs(a[2] - b[2]) > 3 * tol:
        return True
    return None


def _judge(lines):
    """[(这一行的文字, 线索)] → [每个分界：True / False / None]。行首有说话人标记的一定是换了人。"""
    return [True if _LABEL.match(lines[i][0]) else _moved(lines[i - 1][1], lines[i][1]) for i in range(1, len(lines))]


def voices(lines):
    """一条字幕里各行是谁说的：[0, 0, 1] 表示第三行换了一个人。lines：[(这一行的文字, 线索)]。
    线索是字幕格式里能区分说话人的东西：(颜色或样式, 行左边, 行右边, 对齐容差)，没有就是 None。
    只算确定的换人；一条里只有一个人（或者看不出来）返回 None。看不出来的另外交给大模型（speaker_check）。"""
    out, cur = [0], 0
    for moved in _judge(lines):
        cur += moved is True
        out.append(cur)
    return out if cur else None


def speaker_check(lines, width):
    """有看不出来是不是换了人的分界：给大模型看的各行版面 [{"text", "pos", "color"}]；都确定的返回 None。
    width：画面宽（线索里的横坐标是这个宽度下的像素）。"""
    if len(lines) < 2 or all(m is not None for m in _judge(lines)):
        return None
    pct = lambda x: f"{round(100 * x / width)}%" if x is not None else "?"
    out = []
    for text, key in lines:
        if key is None:
            out.append({"text": text})
        else:
            pos = pct(key[1]) if key[1] == key[2] else f"{pct(key[1])}–{pct(key[2])}"
            out.append({"text": text, "pos": pos if key[1] is not None else "?", "color": key[0]})
    return out


OWN_MARK = "由 NyaSubFusion 生成"  # 本工具写出的 ASS 文件头里有这一行（render/ass.py header）


def _own_ass(path):
    try:
        with open(path, "rb") as f:
            return OWN_MARK.encode("utf-8") in f.read(4096)
    except OSError:
        return False


def is_own_output(path, legacy_srt=True):
    """是不是本工具自己写出的字幕（不能当成“自带字幕”再读进来，否则译文会被当成原文）。
    ASS 看文件头的标记；SRT 没地方写标记：旧项目（还没有输出记录）里，旁边有同名的、我们写的 ASS 就算。"""
    low = path.lower()
    if "-merged." in low or "-broadcast." in low:
        return True
    if low.endswith((".ass", ".ssa")):
        return _own_ass(path)
    if legacy_srt and low.endswith(".srt"):
        base = path[: -len(".srt")]
        return any(os.path.exists(base + e) and _own_ass(base + e) for e in (".ass", ".ASS"))
    return False


def find_external(video, skip_names=(), legacy_srt=True):
    """找与视频同名的字幕：xxx.srt / xxx.ja.srt / xxx.jpn.ass ...
    skip_names：本工具写出过的文件名（现在的配置会写的 + 以前写过的）；另外按内容认出本工具的输出，一起跳过。"""
    folder = os.path.dirname(os.path.abspath(video))
    stem = os.path.splitext(os.path.basename(video))[0]
    skip = {n.lower() for n in skip_names}
    hits = []
    for name in os.listdir(folder):
        low = name.lower()
        if not low.endswith(SUB_EXTS) or low in skip:
            continue
        # 文件名要么就是“视频名.扩展名”，要么是“视频名.xxx.扩展名”：ep1 不能匹配到 ep10.srt
        if not (os.path.splitext(name)[0] == stem or name.startswith(stem + ".")):
            continue
        path = os.path.join(folder, name)
        if not is_own_output(path, legacy_srt):
            hits.append(path)
    # 文件名越短越像“原始”那份
    hits.sort(key=len)
    return hits[0] if hits else None


def _load(path):
    last = None
    for enc in ("utf-8-sig", "utf-16", "cp932", "euc-jp", "gb18030"):
        try:
            return pysubs2.load(path, encoding=enc)
        except (UnicodeDecodeError, UnicodeError) as e:
            last = e
        except Exception as e:  # 格式问题不再换编码重试
            raise RuntimeError(f"读取字幕失败 {path}: {e}")
    raise RuntimeError(f"无法识别字幕编码 {path}: {last}")


_TTML_DOC = re.compile(rb"<\?xml[^>]*\?>\s*(<tt[\s>].*?</tt>)", re.S)
_SVG_DOC = re.compile(rb"<svg[\s>].*?</svg>", re.S)
_PUA_RE = re.compile(r"[\uE000-\uF8FF]+")
_NS = {"tt": "http://www.w3.org/ns/ttml", "tts": "http://www.w3.org/ns/ttml#styling", "svg": "http://www.w3.org/2000/svg"}

# 日本 4K 广播（ARIB-TTML，如 NHK Global Media Service）内嵌 SVG 外字路径哈希 → 标准 Unicode。
# 命中的外字在解析时直接转为标准字符（界面、大模型、导出 ASS/SRT 全部可用）；未命中的保留私有区码位供前端用内嵌 SVG 字体原样渲染。
_ARIB_SVG_UNICODE = {
    "195a934e2fba": "〽",   # U+303D 庵点（民谣 / 三味线 / 童谣演唱记号）
    "ff3b619a6a71": "📱",   # U+1F4F1 手机图标（手机操作音 / 来电）
    "42021ab25c62": "樋",   # U+6A0B 樋（如「神名樋山」异体字）
    "690917048acf": "葛",   # U+845B 葛（JIS2004 / 旧字形异体字，如「葛布」「材料は葛」）
}
_SIMPLE_SHAPE_KANJI = set("一二三口日目十人八入力刀囗〇")
_GAIJI_OCR_ENG = False  # False=未初始化，None=不可用


def strip_pua(text):
    """去掉未映射的私有区字符（U+E000–U+F8FF），避免导出到 ASS/SRT 后在普通播放器里显示成豆腐块。"""
    return _PUA_RE.sub("", text or "")


def _svg_path_hash(d):
    return hashlib.sha1(re.sub(r"\s+", " ", (d or "").strip()).encode("utf-8")).hexdigest()[:12]


_XML_DECL_RE = re.compile(rb"<\?xml[\s?]")
_MMTP_CHUNK_CAP = 1413  # 标准 ISDB-S3 MMTP 净荷 1414B = 1B 分片标志 + 1413B MFU 数据


def _parse_arib_mfu_header(raw: bytes, xs: int):
    """检查 xs（`<?xml` 起点）前方是否紧邻合法的 ARIB STD-B62 Timed Text MFU 包头。
    返回 (hdr_pos, frag_byte, mfu_hdr_len, total_payload_len)；无 MFU 包头（裸 TTML）返回 None。"""
    n_raw = len(raw)
    if xs >= 12:
        hdr = raw[xs - 12:xs]
        if hdr[0] in (0x00, 0x40) and (hdr[7] >> 4) == 0 and (hdr[11] & 0x07) == 0:
            dsize = ((hdr[7] & 0x0F) << 28) | (int.from_bytes(hdr[8:12], "big") >> 4)
            if 0 < dsize <= n_raw - xs:
                return xs - 12, hdr[0], 11, dsize
    # 含内嵌外字子样本表（subsample_info_list_flag == 1）：12B 基础头 + 1B 子样本数 N + N×5B 描述项
    for sub_n in range(1, 17):
        ext_len = 1 + 5 * sub_n
        hpos = xs - 12 - ext_len
        if hpos < 0:
            break
        hdr = raw[hpos:hpos + 12]
        if (hdr[0] in (0x00, 0x40) and (hdr[7] >> 4) == 0
                and (hdr[11] & 0x04) != 0 and (hdr[11] & 0x03) == 0 and raw[hpos + 12] == sub_n):
            dsize = ((hdr[7] & 0x0F) << 28) | (int.from_bytes(hdr[8:12], "big") >> 4)
            sub_sum = sum(
                int.from_bytes(raw[hpos + 13 + 5 * k + 1:hpos + 13 + 5 * k + 5], "big")
                for k in range(sub_n)
            )
            tot = dsize + sub_sum
            if dsize > 0 and 0 < tot <= n_raw - xs:
                return hpos, hdr[0], 11 + ext_len, tot
    return None


def _extract_fragmented_mfu(raw: bytes, xs: int, mfu_hdr_len: int, payload_len: int, limit_end: int) -> bytes | None:
    """从首分片（0x40）的 `<?xml` 起点 xs 按 MMTP 续片头（0x80 中间片 / 0xC0 末片）无损拼回完整载荷。"""
    cap = _MMTP_CHUNK_CAP
    first_cap = cap - mfu_hdr_len
    if payload_len <= first_cap:
        return raw[xs:xs + payload_len] if xs + payload_len <= limit_end else None

    # 1) 标准 1414B MMTP 包边界（1B 分片头 + 1413B MFU 切片）：
    # 中间片标志必为 0x80，末片标志必为 0xC0（0xC0 在 UTF-8 中永不合法，彻底杜绝与 UTF-8 续字节 0x80 误撞）
    rem0 = payload_len - first_cap
    exp0 = 0xC0 if rem0 <= cap else 0x80
    if first_cap > 0 and xs + first_cap < limit_end and raw[xs + first_cap] == exp0:
        chunks = [raw[xs:xs + first_cap]]
        p = xs + first_cap
        rem = rem0
        ok_std = True
        while rem > 0:
            exp_fb = 0xC0 if rem <= cap else 0x80
            if p >= limit_end or raw[p] != exp_fb:
                ok_std = False
                break
            p += 1
            take = min(cap, rem)
            if p + take > limit_end:
                ok_std = False
                break
            chunks.append(raw[p:p + take])
            p += take
            rem -= take
        if ok_std and rem == 0:
            return b"".join(chunks)

    # 2) 非标准 MTU 兜底：UTF-8 中 0xC0 永不合法，可由末分片 0xC0 位置反推精确分片步长
    extra = limit_end - xs - payload_len
    scan_end = min(limit_end, xs + payload_len + max(16, extra + 4))
    window = raw[xs:scan_end]
    c0_pos = [i for i, b in enumerate(window) if b == 0xC0]
    for d in c0_pos:
        # 优先匹配高分片数（同时命中全部 0x80 中间片与 0xC0 末片），且重组后须通过 UTF-8 合法性校验
        for k_frag in range(8, 0, -1):
            if xs + payload_len + k_frag > limit_end:
                continue
            numer = d - (k_frag - 1) + mfu_hdr_len
            if numer <= 0 or numer % k_frag != 0:
                continue
            step = numer // k_frag
            if step <= mfu_hdr_len:
                continue
            cuts = [m * step - mfu_hdr_len + (m - 1) for m in range(1, k_frag + 1)]
            if cuts[-1] != d:
                continue
            if all(0 < c_idx < len(window) and window[c_idx] == (0xC0 if idx_m == k_frag else 0x80)
                   for idx_m, c_idx in enumerate(cuts, 1)):
                chunks = []
                prev = 0
                for c_idx in cuts:
                    chunks.append(window[prev:c_idx])
                    prev = c_idx + 1
                tail_need = payload_len - sum(len(ch) for ch in chunks)
                if 0 < tail_need <= step and prev + tail_need <= len(window):
                    chunks.append(window[prev:prev + tail_need])
                    cand = b"".join(chunks)
                    try:
                        cand.decode("utf-8")
                        return cand
                    except UnicodeDecodeError:
                        continue
    return None


def defrag_arib_ttml(raw: bytes | bytearray) -> bytes:
    """将从 TS/M2TS 导出的原始 ARIB-TTML 二进制流重组为连续无分片头的纯净 XML/SVG 字节流。
    同时兼容：1) `.m2ts` 未分片 MFU 流（0x00）；2) `.ts` 含 MMTP 续片头（0x40 + 0x80/0xC0）的分片流；
    3) 裸 `.ttml` 文本或测试合成文件（无 12 字节 MFU 包头时原样透传）。"""
    data = bytes(raw)
    if not data:
        return b""
    xml_positions = [m.start() for m in _XML_DECL_RE.finditer(data)]
    if not xml_positions:
        return data
    parsed_headers = [_parse_arib_mfu_header(data, xs) for xs in xml_positions]
    if not any(h is not None and h[1] == 0x40 for h in parsed_headers):
        return data  # 无任何 MMTP 分片包：直接零拷贝返回原字节流

    out: list[bytes] = []
    n_docs = len(xml_positions)
    first_h = parsed_headers[0]
    lead_end = first_h[0] if first_h is not None else xml_positions[0]
    if lead_end > 0:
        out.append(data[:lead_end])

    for i, xs in enumerate(xml_positions):
        next_h = parsed_headers[i + 1] if i + 1 < n_docs else None
        limit_end = next_h[0] if next_h is not None else (xml_positions[i + 1] if i + 1 < n_docs else len(data))
        h = parsed_headers[i]
        if h is None:
            out.append(data[xs:limit_end])
            continue
        _, b0, mfu_hdr_len, payload_len = h
        if b0 == 0x00:
            end_p = min(limit_end, xs + payload_len)
            out.append(data[xs:end_p])
            if end_p < limit_end:
                out.append(data[end_p:limit_end])
        else:
            rebuilt = _extract_fragmented_mfu(data, xs, mfu_hdr_len, payload_len, limit_end)
            if rebuilt is not None:
                out.append(rebuilt)
            else:
                # 中途掉包残损兜底：剔除 UTF-8 非法字节 0xC0 保留尽可能多的可读片段供日志报错定位
                out.append(data[xs:limit_end].replace(b"\xc0", b""))
    return b"".join(out)


def extract_arib_ttml_glyphs(raw_or_path):
    """从 ARIB-TTML 数据流中提取内嵌的 SVG 外字定义：{codepoint: {d, upm, ascent, descent, adv, hash}}。"""
    import xml.etree.ElementTree as ET

    raw = raw_or_path if isinstance(raw_or_path, (bytes, bytearray)) else open(raw_or_path, "rb").read()
    raw = defrag_arib_ttml(raw)
    glyphs = {}
    ns_svg = f"{{{_NS['svg']}}}"
    for m in _SVG_DOC.finditer(raw):
        try:
            root = ET.fromstring(m.group(0))
        except ET.ParseError:
            continue
        ff = next(root.iter(f"{ns_svg}font-face"), None)
        if ff is None:
            ff = next(root.iter("font-face"), None)
        try:
            upm = int(round(float(ff.get("units-per-em", "1024")))) if ff is not None else 1024
            asc = int(round(float(ff.get("ascent", str(int(upm * 0.9)))))) if ff is not None else int(upm * 0.9)
            desc = int(round(float(ff.get("descent", str(max(0, upm - asc)))))) if ff is not None else max(0, upm - asc)
        except ValueError:
            upm, asc, desc = 1024, 920, 104
        upm = max(1, upm)
        nodes = list(root.iter(f"{ns_svg}glyph")) or list(root.iter("glyph"))
        for g in nodes:
            u, d = g.get("unicode") or "", (g.get("d") or "").strip()
            if len(u) != 1 or not d:
                continue
            cp = ord(u)
            if cp in glyphs:
                continue
            try:
                adv = int(round(float(g.get("horiz-adv-x", str(upm)))))
            except ValueError:
                adv = upm
            glyphs[cp] = {"d": d, "upm": upm, "ascent": asc, "descent": desc, "adv": adv, "hash": _svg_path_hash(d)}
    return glyphs


def build_arib_gaiji_ttf(glyphs, family="NyaSubAribGaiji"):
    """把 ARIB-TTML 提取出的 SVG 外字打包成极小的 TrueType 字体（字节流），供前端通过 @font-face 原样渲染。"""
    if not glyphs:
        return b""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.svgLib.path import parse_path

    upm = 1024
    fb = FontBuilder(upm, isTTF=True)
    cmap = {}
    glyf = {".notdef": TTGlyphPen(None).glyph()}
    metrics = {".notdef": (upm, 0)}
    ascent, descent = 920, 104
    for cp in sorted(glyphs):
        g = glyphs[cp]
        scale = upm / max(1, g.get("upm", upm))
        tt_pen = TTGlyphPen(None)
        pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
        if abs(scale - 1.0) > 1e-6:
            pen = TransformPen(pen, (scale, 0, 0, scale, 0, 0))
        try:
            parse_path(g["d"], pen)
            built = tt_pen.glyph()
        except Exception:
            continue
        name = f"uni{cp:04X}"
        cmap[cp] = name
        glyf[name] = built
        metrics[name] = (max(1, int(round(g.get("adv", upm) * scale))), 0)
        ascent = max(ascent, int(round(g.get("ascent", 920) * scale)))
        descent = max(descent, int(round(abs(g.get("descent", 104)) * scale)))
    if not cmap:
        return b""
    fb.setupGlyphOrder([".notdef"] + [cmap[cp] for cp in sorted(cmap)])
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ascent, descent=-descent)
    fb.setupNameTable({"familyName": family, "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=-descent, usWinAscent=ascent, usWinDescent=descent)
    fb.setupPost()
    buf = io.BytesIO()
    fb.save(buf)
    return buf.getvalue()


def _gaiji_cache_path():
    from .. import env

    return env.home() / "cache" / "arib_svg_gaiji.json"


def _ocr_arib_svg_kanji(cp, g):
    """把未知的复杂 SVG 外字（JIS2004 异体汉字等）光栅化后用本机 OCR 识别为标准 Unicode 汉字；图标/简单图形不猜。"""
    global _GAIJI_OCR_ENG
    d = g.get("d") or ""
    if len(d) < 350 or (d.count("M") + d.count("m")) < 3:
        return None
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        ttf = build_arib_gaiji_ttf({cp: g})
        if not ttf:
            return None
        if _GAIJI_OCR_ENG is False:
            from ..core.config import Config
            from . import ocr

            _GAIJI_OCR_ENG = ocr.make_engine(Config().ocr.model_dump(), "japan", quiet=True)
        if not _GAIJI_OCR_ENG:
            return None
        from . import ocr

        font = ImageFont.truetype(io.BytesIO(ttf), 96)
        img = Image.new("RGB", (160, 160), (255, 255, 255))
        ImageDraw.Draw(img).text((32, 24), chr(cp), fill=(0, 0, 0), font=font)
        dets = ocr._detect(_GAIJI_OCR_ENG, np.array(img)[:, :, ::-1], 0.3)
        if len(dets) != 1:
            return None
        txt = (dets[0].get("text") or "").strip()
        sc = float(dets[0].get("score") or 0.0)
        if len(txt) == 1 and "\u4e00" <= txt <= "\u9fff" and txt not in _SIMPLE_SHAPE_KANJI and sc >= 0.95:
            return txt
    except Exception:
        _GAIJI_OCR_ENG = None
    return None


def resolve_arib_svg_map(glyphs):
    """将 ARIB-TTML 提取出的 {codepoint: glyph} 映射为 {codepoint: 标准 Unicode 字符}（内置快表 + 持久化缓存 + 汉字自动识别）。"""
    if not glyphs:
        return {}
    out, unknown = {}, []
    for cp, g in glyphs.items():
        h = g.get("hash") or ""
        if h in _ARIB_SVG_UNICODE:
            out[cp] = _ARIB_SVG_UNICODE[h]
        elif h:
            unknown.append((cp, g, h))
    if not unknown:
        return out
    import json

    cache_file = None
    cached = {}
    try:
        cache_file = _gaiji_cache_path()
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8")) or {}
    except Exception:
        cached = {}
    dirty = False
    for cp, g, h in unknown:
        if h in cached and isinstance(cached[h], str) and len(cached[h]) == 1:
            out[cp] = cached[h]
            continue
        ch = _ocr_arib_svg_kanji(cp, g)
        if ch:
            out[cp] = ch
            cached[h] = ch
            dirty = True
    if dirty and cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass
    return out


def _ttml_time(s):
    s = s.strip()
    if s.endswith("s") and ":" not in s:
        return float(s[:-1])
    h, m, sec = s.split(":")[:3]
    return int(h) * 3600 + int(m) * 60 + float(sec)


def is_arib_ttml(data):
    return b"arib-ttml" in data or (b"<tt" in data and b"http://www.w3.org/ns/ttml" in data)


def _extract_ttml_rubies(rubies, body_lines, body_size):
    """将 ARIB-TTML 中被过滤的振假名小字按 (x, y) 坐标投影到下方等宽正文行，回收官方汉字读音。"""
    if not rubies or not body_lines or not body_size:
        return []
    from ..lang import get as get_lang, ruby as ruby_mod

    ja = get_lang("ja")
    hints, seen = [], set()
    for (ry, rx), rw, rtxt in rubies:
        rtxt_clean = re.sub(r"[\s　]+", "", rtxt)
        if not ja.is_furigana(rtxt_clean):
            continue
        # 找紧邻振假名下方的正文行（0 < by - ry <= 1.8 * body_size）
        cands = [((by, bx), bw, txt) for (by, bx), bw, txt in body_lines if 0 < by - ry <= body_size * 1.8]
        if not cands:
            continue
        (by, bx), bw, line = min(cands, key=lambda item: item[0][0] - ry)
        # 按等宽字宽计算每个字符的水平范围 [cx0, cx1]
        step = body_size
        spans_x = []
        cx = bx
        for ch in line:
            cw = step * (0.5 if ord(ch) < 128 else 1.0)
            spans_x.append((cx, cx + cw))
            cx += cw
        rx1 = rx + (rw if rw and rw > 0 else len(rtxt_clean) * body_size * 0.5)
        # 找与 [rx, rx1] 水平重叠的汉字区间
        hit_idx = [idx for idx, (c0, c1) in enumerate(spans_x)
                   if ruby_mod.is_kanji(line[idx]) and min(c1, rx1) - max(c0, rx) > 0]
        if not hit_idx:
            continue
        i, j = hit_idx[0], hit_idx[-1] + 1
        h = ja.furigana_hint(line, i, j, rtxt_clean)
        if not h:
            # sudachi 将复合词拆成多个 token 时（如「藁苞」或特殊人名/借用字），直接核对这段汉字的默认读音
            sub = line[i:j]
            default_rd = "".join(s[1] if len(s) > 1 else s[0] for w in ja.annotate(sub) for s in w["segs"])
            if ruby_mod.to_hira(default_rd) != ruby_mod.to_hira(rtxt_clean):
                h = {"src": sub, "reading": ruby_mod.to_hira(rtxt_clean)}
        if h and (h["src"], h["reading"]) not in seen:
            seen.add((h["src"], h["reading"]))
            hints.append(h)
    return hints


def load_arib_ttml(path, ruby_ratio=0.7):
    """解析 4K/8K 广播（ARIB-TTML）的字幕数据流：一条字幕 = 一个 TTML 文档。

    时间是相对节目起点的，和视频时间轴之间通常差 1 秒左右，后面融合时会和语音自动对时。"""
    from pathlib import Path
    import xml.etree.ElementTree as ET

    from ..env import log

    raw = defrag_arib_ttml(Path(path).read_bytes())
    glyphs = extract_arib_ttml_glyphs(raw)
    svg_map = resolve_arib_svg_map(glyphs)
    cues = []
    bad_xml = 0
    for m in _TTML_DOC.finditer(raw):
        try:
            root = ET.fromstring(m.group(1))
        except ET.ParseError:
            bad_xml += 1
            continue
        sizes = {}
        for st in root.iter(f"{{{_NS['tt']}}}style"):
            fs = st.get(f"{{{_NS['tts']}}}fontSize")
            if fs:
                sizes[st.get("{http://www.w3.org/XML/1998/namespace}id")] = float(fs.split()[-1].rstrip("px") or 0)
        colors = {st.get("{http://www.w3.org/XML/1998/namespace}id"): st.get(f"{{{_NS['tts']}}}color")
                  for st in root.iter(f"{{{_NS['tt']}}}style")}
        regions, widths = {}, {}
        for rg in root.iter(f"{{{_NS['tt']}}}region"):
            rid = rg.get("{http://www.w3.org/XML/1998/namespace}id")
            org = (rg.get(f"{{{_NS['tts']}}}origin") or "0px 0px").split()
            try:
                regions[rid] = (float(org[1].rstrip("px")), float(org[0].rstrip("px")))
                widths[rid] = float((rg.get(f"{{{_NS['tts']}}}extent") or "0px").split()[0].rstrip("px"))
            except (ValueError, IndexError):
                pass
        for div in root.iter(f"{{{_NS['tt']}}}div"):
            if not div.get("begin"):
                continue
            begin = _ttml_time(div.get("begin"))
            end = _ttml_time(div.get("end")) if div.get("end") else begin + 3.0
            paras = []
            for p in div.iter(f"{{{_NS['tt']}}}p"):
                spans = []
                for sp in p.iter(f"{{{_NS['tt']}}}span"):
                    keys = (sp.get("style") or "").split()
                    size = max((sizes.get(k, 0) for k in keys), default=0)
                    color = next((colors[k] for k in reversed(keys) if colors.get(k)), None)
                    txt = "".join(sp.itertext())
                    if svg_map:
                        txt = txt.translate(svg_map)
                    spans.append((size, txt, color))
                if not spans:
                    txt = "".join(p.itertext())
                    if svg_map:
                        txt = txt.translate(svg_map)
                    spans = [(0, txt, None)]
                paras.append((regions.get(p.get("region"), (0, 0)), widths.get(p.get("region")), spans))
            # 振假名是小一号的字，常单独占一个段落：按整条字幕的正文字号过滤，同时回收为官方读音提示
            body = max((s for _, _, spans in paras for s, _, _ in spans), default=0)
            lines, rubies, body_geo = [], [], []
            for pos, w, spans in paras:
                kept = [(t, c) for s, t, c in spans if not body or not s or s >= body * ruby_ratio]
                dropped = [t for s, t, _ in spans if body and s and s < body * ruby_ratio]
                text = "".join(t for t, _ in kept).strip()
                if text:  # 说话人线索：颜色（旁白和说话的人常用不同颜色）、这一行左右两边的位置（不同的人的话放在画面不同位置）
                    left = pos[1]
                    lines.append((pos, text, (next((c for _, c in kept if c), None), left,
                                              left + w if w else None, 1.5 * (body or 100))))
                    body_geo.append((pos, w, text))
                elif dropped:
                    rtxt = "".join(dropped).strip()
                    if rtxt:
                        rubies.append((pos, w, rtxt))
            lines.sort(key=lambda x: x[0])
            text = "\n".join(t for _, t, _ in lines)
            if text and end > begin:
                cue = {"start": round(begin, 3), "end": round(end, 3), "text": text}
                rh = _extract_ttml_rubies(rubies, body_geo, body)
                if rh:
                    cue["ruby_hints"] = rh
                ls = [(t, k) for _, t, k in lines]
                v = voices(ls)
                if v:
                    cue["voices"] = v
                # 4K 广播字幕的坐标是 3840 宽的画面，2K 的是 1920
                check = speaker_check(ls, 3840 if max((k[2] or 0) for _, _, k in lines) > 1920 else 1920)
                if check:
                    cue["speaker_check"] = check
                cues.append(cue)
    cues.sort(key=lambda c: c["start"])
    out = []
    for c in cues:  # 同一条字幕可能重复发送
        if out and out[-1]["text"] == c["text"] and c["start"] - out[-1]["end"] < 0.3:
            out[-1]["end"] = max(out[-1]["end"], c["end"])
            continue
        out.append(c)
    for i, c in enumerate(out):
        c["id"] = f"c{i + 1}"
    if bad_xml:
        log(f"  警告：ARIB-TTML 数据流中有 {bad_xml} 条字幕因封包残损未能解析")
    return out


def load_cues(path, ruby_ratio=0.7):
    subs = _load(path)
    try:
        width = float(subs.info.get("PlayResX") or 1920)
    except ValueError:
        width = 1920.0
    raw = []
    for ev in subs.events:
        if ev.is_comment or ev.is_drawing:
            continue
        text = ev.text
        if "\\p1" in text or "\\p2" in text:
            continue
        style = subs.styles.get(ev.style)
        size = float(style.fontsize) if style else 0.0
        m = _FS.findall(text)
        if m:
            size = float(m[-1])
        pos = _POS.search(text)
        y = float(pos.group(2)) if pos else (ev.marginv or 0)
        plain = _TAG.sub("", text).replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
        plain = "\n".join(l.strip() for l in plain.split("\n") if l.strip())
        if not plain:
            continue
        color = _COLOR.findall(text)
        # 说话人线索：样式（字幕组常给不同的人用不同样式）+ 颜色、\pos 的横坐标
        x = float(pos.group(1)) if pos else None  # \pos 的锚点：同一个人的几行锚点一样
        key = (f"{ev.style}|{color[-1].upper() if color else ''}", x, x, width / 20)
        raw.append({"start": ev.start / 1000, "end": ev.end / 1000, "text": plain, "size": size, "y": y, "key": key})
    if not raw:
        return []
    # ARIB 转出来的 ass 常把每行/振假名拆成单独事件：小字号视为振假名丢弃
    sizes = [r["size"] for r in raw if r["size"] > 0]
    if sizes:
        body = statistics.median(sizes)
        raw = [r for r in raw if r["size"] <= 0 or r["size"] >= body * ruby_ratio]
    # 同一时间段的多行合并成一条
    raw.sort(key=lambda r: (round(r["start"], 2), round(r["end"], 2), r["y"]))
    cues = []
    lines = lambda r: [(t, r["key"]) for t in r["text"].split("\n")]
    for r in raw:
        if cues and abs(cues[-1]["start"] - r["start"]) < 0.05 and abs(cues[-1]["end"] - r["end"]) < 0.05:
            if r["text"] not in cues[-1]["text"]:
                cues[-1]["text"] += "\n" + r["text"]
                cues[-1]["_lines"] += lines(r)
            continue
        # 连续重复（ARIB 常见：同一句被刷新多次）
        if cues and cues[-1]["text"] == r["text"] and r["start"] - cues[-1]["end"] < 0.3:
            cues[-1]["end"] = max(cues[-1]["end"], r["end"])
            continue
        cues.append({"start": r["start"], "end": r["end"], "text": r["text"], "_lines": lines(r)})
    cues = [c for c in cues if c["end"] > c["start"]]
    for i, c in enumerate(cues):
        c["id"] = f"c{i + 1}"
        ls = c.pop("_lines")
        v = voices(ls)
        if v:
            c["voices"] = v
        check = speaker_check(ls, width)
        if check:
            c["speaker_check"] = check
    return cues


_SPK_TAG = re.compile(r"^\s*[（(]([^）)]{1,10})[）)]\s*\S")
_SPK_GENERIC = re.compile(
    r"^(?:取材者|一同|全員|語り|ナレーション|アナウンス|放送|電話|スタッフ|記者|司会|"
    r".*(?:の声|笑い|拍手|歓声|泣き|叫び|音|音楽|伴奏|歌|拍|囃子|声)$)"
)


def extract_asr_terms(cues, src_lang: str = "", max_terms: int = 80) -> list[dict]:
    """从已有字幕（如广播字幕）中零成本提取高价值专词 / 人名 / 地名 / 高频领域词，提前喂给云端 ASR。
    优先级：1) ARIB 官方 ruby_hints（>=2 字）；2) 括号说话人姓名；3) 日语分词器识别的固有名词与高频难读名词。"""
    if not cues:
        return []
    from collections import Counter

    terms: list[dict] = []
    seen: set[str] = set()

    def add(src: str, reading: str = ""):
        src = (src or "").strip()
        if len(src) < 2 or src in seen or len(terms) >= max_terms:
            return
        seen.add(src)
        terms.append({"src": src, **({"reading": reading.strip()} if reading and reading.strip() else {})})

    # 1. 官方振假名读音提示（如 ARIB-TTML 回收的专名/难读词）
    for c in cues:
        for h in c.get("ruby_hints") or []:
            add(h.get("src", ""), h.get("reading", ""))

    # 2. 括号说话人标签（如「（金倉）」「（千代子）」）
    spk_cnt: Counter[str] = Counter()
    for c in cues:
        for line in (c.get("text") or "").split("\n"):
            m = _SPK_TAG.match(line)
            if m:
                name = m.group(1).strip()
                if len(name) >= 2 and not _SPK_GENERIC.match(name):
                    spk_cnt[name] += 1
    for name, _ in spk_cnt.most_common():
        add(name)

    # 3. 日语固有名词 + 高频非基础名词（如「若衆」「呼子」「名護屋」「たたら」）
    sample = "".join((c.get("text") or "") for c in cues[:80])
    is_ja = (src_lang or "").lower().startswith("ja") or bool(re.search(r"[\u3040-\u30ff]", sample))
    if is_ja and len(terms) < max_terms:
        try:
            from .. import lang as lang_mod

            ja = lang_mod.get("ja")
            proper_cnt: Counter[str] = Counter()
            domain_cnt: Counter[str] = Counter()
            readings: dict[str, str] = {}
            for c in cues:
                txt = (c.get("text") or "").replace("\n", " ")
                for w in ja.annotate(txt):
                    t = (w.get("t") or "").strip()
                    if len(t) < 2 or w.get("num"):
                        continue
                    rd = "".join(sg[1] if len(sg) > 1 else sg[0] for sg in (w.get("segs") or []))
                    if w.get("p"):
                        proper_cnt[t] += 1
                        if rd and rd != t:
                            readings.setdefault(t, rd)
                    elif w.get("pos") == "noun" and w.get("guess"):
                        domain_cnt[t] += 1
                        if rd and rd != t:
                            readings.setdefault(t, rd)
            for t, _ in proper_cnt.most_common():
                add(t, readings.get(t, ""))
                if len(terms) >= max_terms:
                    break
            for t, cnt in domain_cnt.most_common():
                if cnt < 2:
                    break
                add(t, readings.get(t, ""))
                if len(terms) >= max_terms:
                    break
        except Exception:
            pass
    return terms
