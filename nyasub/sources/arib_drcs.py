"""2K 广播字幕（ARIB STD-B24）DRCS 点阵外字按需提取与汉字识别还原。

FFmpeg 的 libaribcaption 在 ASS 文本输出模式下，对未内置哈希表的 DRCS 点阵外字（如人名异体汉字「濱」「葛」「樋」等）
会退化输出为「〓」（U+3013）。本模块仅在解出的 ASS 含「〓」时按需扫描对应时间窗口的原始字幕包：
1. 解析 ARIB STD-B24 同步 PES 包中的 DRCS-1/DRCS-2 位图数据单元（0x1F 0x30 / 0x31）及正文中的调用顺序；
2. 对点阵位图做哈希缓存 + 本地 PaddleOCR 多渲染候选 + 日文字体字形相似度校验，精准识别标准 Unicode 汉字；
3. 原地回填替换 ASS 中的「〓」（同步惠及融合主流程与广播字幕原样导出），无「〓」时零额外开销。
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from .. import env
from ..env import log

_GETA = "〓"  # U+3013
_ASS_LINE = re.compile(r"^(Dialogue:\s*\d+,)(\d+:\d\d:\d\d\.\d\d),(\d+:\d\d:\d\d\.\d\d),(.*)$")
_SIMPLE_SHAPE_KANJI = set("一二三口日目十人八入力刀囗〇")
_TMPL_BANK = None  # 惰性构建：(kanji_list, vecs_Nx256, font_specs)

# ARIB STD-B24 控制码额外参数字节长度（C0 / C1，除 ESC / CSI / SS2 / SS3 外）
_C0_SKIP = {0x16: 1, 0x1C: 2}  # PAPF(1), APS(2)
_C1_SKIP = {
    0x90: 1,  # COL (0x20 后多 1 字节在循环内特殊处理)
    0x91: 1,  # FLC
    0x92: 1,  # CDC
    0x93: 1,  # POL
    0x94: 1,  # WMM
    0x95: 1,  # MACRO
    0x97: 1,  # HLC
    0x98: 1,  # RPC
    0x9D: 2,  # TIME (0x20 + param)
}

_GOTHIC_FONTS = (
    "BIZ UDGothic",
    "Yu Gothic",
    "MS Gothic",
    "Hiragino Kaku Gothic ProN",
    "Hiragino Sans",
    "Noto Sans JP",
    "Noto Sans CJK JP",
    "Meiryo",
)


def _drcs_cache_path() -> Path:
    return env.home() / "cache" / "arib_drcs_gaiji.json"


def _glyph_hash(w: int, h: int, bpp: int, bitmap: bytes) -> str:
    return hashlib.sha1(f"{w}x{h}x{bpp}:".encode() + bitmap).hexdigest()[:12]


def _parse_drcs_unit(u_data: bytes, two_byte: bool = False) -> dict[tuple[int, int], dict]:
    """解析单个 0x30 (DRCS-1, 1 字节) 或 0x31 (DRCS-0, 2 字节) 数据单元。"""
    out: dict[tuple[int, int], dict] = {}
    if not u_data:
        return out
    up = 0
    n_code = u_data[up]
    up += 1
    for _ in range(n_code):
        if up + 3 > len(u_data):
            break
        c_hi, c_lo = u_data[up], u_data[up + 1]
        up += 2
        n_font = u_data[up]
        up += 1
        key = (0x40, (c_hi << 8) | c_lo) if two_byte else (c_hi, c_lo)
        for _ in range(n_font):
            if up + 1 > len(u_data):
                break
            mode = u_data[up] & 0x0F
            up += 1
            if mode in (0, 1):
                if up + 3 > len(u_data):
                    break
                depth, w, h = u_data[up], u_data[up + 1], u_data[up + 2]
                up += 3
                bpp = max(1, (depth + 2).bit_length() - 1)
                nbytes = (w * h * bpp + 7) // 8
                bm = u_data[up : up + nbytes]
                up += nbytes
                if w > 0 and h > 0 and len(bm) == nbytes and key not in out:
                    out[key] = {
                        "w": w,
                        "h": h,
                        "bpp": bpp,
                        "bitmap": bm,
                        "hash": _glyph_hash(w, h, bpp, bm),
                    }
            else:
                # 几何模式 DRCS（极少见）：按规范跳过
                if up + 4 > len(u_data):
                    break
                g_size = int.from_bytes(u_data[up + 2 : up + 4], "big")
                up += 4 + g_size
    return out


def _scan_drcs_usages(body: bytes) -> list[tuple[int, int]]:
    """扫描 ARIB STD-B24 正文数据单元（0x20）中的 ISO-2022 字集切换，按出现顺序提取引用的 DRCS 码位。"""
    # G0..G3: (is_drcs, is_2byte, set_byte)
    g = [
        (False, True, 0x42),   # G0: Kanji (2-byte)
        (False, False, 0x4A),  # G1: Alphanumeric
        (False, False, 0x30),  # G2: Hiragana
        (False, False, 0x31),  # G3: Katakana
    ]
    gl, gr = 0, 2
    ss = -1  # 单次移位（SS2/SS3），用完即清
    usages: list[tuple[int, int]] = []
    i, n = 0, len(body)
    while i < n:
        b = body[i]
        # ESC 字集指定 / LS 移位
        if b == 0x1B:
            ss = -1
            if i + 1 >= n:
                break
            b1 = body[i + 1]
            if b1 == 0x6E:  # LS2
                gl = 2
                i += 2
                continue
            if b1 == 0x6F:  # LS3
                gl = 3
                i += 2
                continue
            if b1 == 0x7E:  # LS1R
                gr = 1
                i += 2
                continue
            if b1 == 0x7D:  # LS2R
                gr = 2
                i += 2
                continue
            if b1 == 0x7C:  # LS3R
                gr = 3
                i += 2
                continue
            # 2-byte designation: ESC 0x24 [0x28..0x2B] [0x20] F
            if b1 == 0x24 and i + 2 < n:
                j = i + 2
                buf_idx = 0
                if body[j] in (0x28, 0x29, 0x2A, 0x2B):
                    buf_idx = body[j] - 0x28
                    j += 1
                is_drcs = False
                if j < n and body[j] == 0x20:
                    is_drcs = True
                    j += 1
                if j < n:
                    g[buf_idx] = (is_drcs, True, body[j])
                    i = j + 1
                    continue
            # 1-byte designation: ESC (0x28..0x2B) [0x20] F
            if b1 in (0x28, 0x29, 0x2A, 0x2B) and i + 2 < n:
                buf_idx = b1 - 0x28
                j = i + 2
                is_drcs = False
                if body[j] == 0x20:
                    is_drcs = True
                    j += 1
                if j < n:
                    g[buf_idx] = (is_drcs, False, body[j])
                    i = j + 1
                    continue
            i += 2
            continue
        # 锁定位移 / 单次移位
        if b == 0x0F:  # LS0
            gl, ss = 0, -1
            i += 1
            continue
        if b == 0x0E:  # LS1
            gl, ss = 1, -1
            i += 1
            continue
        if b == 0x19:  # SS2
            ss = 2
            i += 1
            continue
        if b == 0x1D:  # SS3
            ss = 3
            i += 1
            continue
        # CSI 序列：0x9B ... 0x20 <final>
        if b == 0x9B:
            ss = -1
            j = i + 1
            while j < n and body[j] != 0x20:
                j += 1
            i = min(n, j + 2)
            continue
        # 其余 C0 / C1 控制码
        if b < 0x20:
            ss = -1
            i += 1 + _C0_SKIP.get(b, 0)
            continue
        if 0x80 <= b <= 0x9F:
            ss = -1
            if b == 0x90 and i + 1 < n and body[i + 1] == 0x20:
                i += 3
            else:
                i += 1 + _C1_SKIP.get(b, 0)
            continue
        if b in (0x20, 0x7F, 0xA0, 0xFF):
            ss = -1
            i += 1
            continue
        # GL (0x21..0x7E) 或 GR (0xA1..0xFE) 字符
        is_gr = b >= 0xA1
        code1 = (b & 0x7F) if is_gr else b
        slot = ss if ss >= 0 else (gr if is_gr else gl)
        ss = -1
        is_drcs, is_2byte, set_byte = g[slot]
        if is_2byte:
            if i + 1 >= n:
                break
            code2 = body[i + 1] & 0x7F
            if is_drcs:
                usages.append((0x40, (code1 << 8) | code2))
            i += 2
        else:
            if is_drcs:
                usages.append((set_byte, code1))
            i += 1
    return usages


def parse_drcs_packet(payload: bytes) -> tuple[dict[tuple[int, int], dict], list[tuple[int, int]]]:
    """解析单个 ARIB STD-B24 字幕 PES 包，返回 (本包定义的 DRCS 字典, 本包正文引用的 DRCS 顺序列表)。"""
    if len(payload) < 10 or payload[0] != 0x80 or payload[1] != 0xFF:
        return {}, []
    hdr_len = payload[2] & 0x0F
    pos = 3 + hdr_len
    if pos + 5 > len(payload):
        return {}, []
    dg_id = payload[pos] >> 2
    dg_size = int.from_bytes(payload[pos + 3 : pos + 5], "big")
    pos += 5
    end = min(len(payload), pos + dg_size)
    if (dg_id & 0x1F) == 0:
        # 字幕管理数据（通常不含正文，但可能携带全局 DRCS）
        if pos + 2 > end:
            return {}, []
        tmd = payload[pos] >> 6
        pos += 1 + (5 if tmd == 2 else 0)
        if pos >= end:
            return {}, []
        num_lang = payload[pos]
        pos += 1
        for _ in range(num_lang):
            if pos + 5 > end:
                return {}, []
            dmf = payload[pos + 1] >> 4
            pos += 5 + (1 if dmf in (0xC, 0xD, 0xE) else 0)
    else:
        if pos + 1 > end:
            return {}, []
        tmd = payload[pos] >> 6
        pos += 1 + (5 if tmd in (1, 2) else 0)
    if pos + 3 > end:
        return {}, []
    loop_len = int.from_bytes(payload[pos : pos + 3], "big")
    pos += 3
    loop_end = min(end, pos + loop_len)

    defs: dict[tuple[int, int], dict] = {}
    usages: list[tuple[int, int]] = []
    while pos + 5 <= loop_end:
        if payload[pos] != 0x1F:
            break
        u_param = payload[pos + 1]
        u_size = int.from_bytes(payload[pos + 2 : pos + 5], "big")
        pos += 5
        u_data = payload[pos : pos + u_size]
        pos += u_size
        if u_param == 0x30:
            defs.update(_parse_drcs_unit(u_data, two_byte=False))
        elif u_param == 0x31:
            defs.update(_parse_drcs_unit(u_data, two_byte=True))
        elif u_param == 0x20:
            usages.extend(_scan_drcs_usages(u_data))
    return defs, usages


def bitmap_to_array(glyph: dict):
    """将 DRCS 位图还原为 2D 灰度数组（0=笔画前景，255=白色背景）。"""
    import numpy as np

    w, h, bpp, bm = glyph["w"], glyph["h"], glyph["bpp"], glyph["bitmap"]
    bits = "".join(f"{x:08b}" for x in bm)
    arr = np.full((h, w), 255, dtype=np.uint8)
    for r in range(h):
        base = r * w * bpp
        for c in range(w):
            val = int(bits[base + c * bpp : base + (c + 1) * bpp], 2)
            if val > 0:
                arr[r, c] = 0
    return arr


def _find_gothic_font_specs() -> list[tuple[str, int]]:
    from ..render import fonts

    found: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for name in _GOTHIC_FONTS:
        hit = fonts.find(name)
        if not hit:
            continue
        spec = (str(hit[0]), int(hit[1])) if isinstance(hit, (list, tuple)) else (str(hit), 0)
        if spec not in seen:
            seen.add(spec)
            found.append(spec)
            if len(found) >= 2:
                break
    return found


def _crop_square_ink(ink):
    """裁剪笔画紧凑外接框并等比居中放进正方形画布（防止竖条「丨」等细长字形被拉伸成实心块误匹配图标）。"""
    import numpy as np
    from PIL import Image

    ys, xs = np.where(ink)
    if len(ys) == 0:
        return None
    sub = (ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)) * 255
    bh, bw = sub.shape
    side = max(bh, bw)
    sq = np.zeros((side, side), dtype=np.uint8)
    sq[(side - bh) // 2 : (side - bh) // 2 + bh, (side - bw) // 2 : (side - bw) // 2 + bw] = sub
    return Image.fromarray(sq, "L")


def _norm_ink(arr):
    """等比正方形裁剪 → 32×32 轻度高斯平滑墨迹图（float32 0..1）。"""
    import numpy as np
    from PIL import Image, ImageFilter

    sq = _crop_square_ink(arr < 128)
    if sq is None:
        return np.zeros((32, 32), dtype=np.float32)
    im = sq.resize((32, 32), Image.BILINEAR).filter(ImageFilter.GaussianBlur(0.8))
    return np.array(im, dtype=np.float32) / 255.0


def _visual_sim(v1, v2) -> float:
    import numpy as np

    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float((v1 * v2).sum() / (n1 * n2))


def _get_template_bank():
    """惰性构建本机日文哥特体全部汉字（含 JIS2004 / 人名异体字，如 濵・髙・﨑・葛・樋）的 16×16 归一化字形库。"""
    global _TMPL_BANK
    if _TMPL_BANK is not None:
        return _TMPL_BANK
    import numpy as np
    from fontTools.ttLib import TTCollection, TTFont
    from PIL import Image, ImageDraw, ImageFont

    font_specs = _find_gothic_font_specs()
    if not font_specs:
        _TMPL_BANK = ([], np.zeros((0, 256), dtype=np.float32), [])
        return _TMPL_BANK

    fp, fi = font_specs[0]
    tt = TTCollection(fp).fonts[fi] if fp.lower().endswith((".ttc", ".otc")) else TTFont(fp)
    cmap = tt.getBestCmap() or {}
    kanji = [
        chr(cp)
        for cp in sorted(cmap)
        if ((0x4E00 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF)) and chr(cp) not in _SIMPLE_SHAPE_KANJI
    ]
    fnt24 = ImageFont.truetype(fp, 24, index=fi)
    vecs = np.zeros((len(kanji), 256), dtype=np.float32)
    for i, ch in enumerate(kanji):
        im = Image.new("L", (32, 32), 255)
        ImageDraw.Draw(im).text((4, 4), ch, fill=0, font=fnt24)
        sq = _crop_square_ink(np.array(im) < 160)
        if sq is None:
            continue
        v = np.array(sq.resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            vecs[i] = v / n
    _TMPL_BANK = (kanji, vecs, font_specs)
    return _TMPL_BANK


def _ocr_drcs_kanji(glyph: dict) -> str | None:
    """将 2K ARIB DRCS 点阵位图与本机日文哥特体汉字库做两级字形比对（16×16 粗排 → 32×32 高斯平滑精排），
    可准确识别 JIS2004 / 人名异体汉字（如「濵」「濱」「葛」「樋」「髙」「﨑」），同时拒绝简单图形图标。"""
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        arr = bitmap_to_array(glyph)
        ink = arr < 128
        ink_ratio = float(ink.mean())
        if ink_ratio < 0.10 or ink_ratio > 0.78:
            return None
        ys, xs = np.where(ink)
        if len(ys) == 0:
            return None
        bh, bw = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
        if bh < 10 or bw < 10 or (bh / max(1, bw)) > 2.2 or (bw / max(1, bh)) > 2.2:
            return None

        kanji, vecs, font_specs = _get_template_bank()
        if not kanji or not font_specs:
            return None

        sq = _crop_square_ink(ink)
        if sq is None:
            return None
        q = np.array(sq.resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
        qn = float(np.linalg.norm(q))
        if qn < 1e-6:
            return None
        scores16 = vecs @ (q / qn)
        k = min(12, len(kanji))
        top_idx = np.argpartition(scores16, -k)[-k:]
        top_idx = top_idx[np.argsort(scores16[top_idx])[::-1]]

        v_src = _norm_ink(arr)
        ref_fonts = [ImageFont.truetype(fp, 40, index=fi) for fp, fi in font_specs]
        best_ch, best_s32 = None, 0.0
        for idx in top_idx:
            ch = kanji[int(idx)]
            s32 = 0.0
            for rf in ref_fonts:
                im_ref = Image.new("L", (56, 56), 255)
                ImageDraw.Draw(im_ref).text((8, 8), ch, fill=0, font=rf)
                s32 = max(s32, _visual_sim(v_src, _norm_ink(np.array(im_ref))))
            if s32 > best_s32:
                best_ch, best_s32 = ch, s32
        return best_ch if best_s32 >= 0.86 else None
    except Exception:
        return None


def resolve_drcs_glyphs(glyphs: dict[str, dict]) -> dict[str, str]:
    """将 {hash: glyph} 解析为 {hash: 标准 Unicode 汉字}（持久化缓存 + 本地识别）。"""
    if not glyphs:
        return {}
    cache_file = _drcs_cache_path()
    cached: dict[str, str] = {}
    try:
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8")) or {}
    except Exception:
        cached = {}

    out: dict[str, str] = {}
    dirty = False
    for h, g in glyphs.items():
        if h in cached and isinstance(cached[h], str) and len(cached[h]) == 1:
            out[h] = cached[h]
            continue
        ch = _ocr_drcs_kanji(g)
        if ch:
            out[h] = ch
            cached[h] = ch
            dirty = True
    if dirty:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass
    return out


def _parse_ass_ts(s: str) -> float:
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def _ffprobe_hex_to_bytes(data_str: str) -> bytes:
    parts = []
    for ln in (data_str or "").splitlines():
        if ":" in ln:
            parts.append("".join(ln.split(":", 1)[1][:41].split()))
    return bytes.fromhex("".join(parts)) if parts else b""


def _probe_format_start(video_path: str) -> float:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=start_time", "-print_format", "json", video_path],
        stderr=subprocess.DEVNULL,
    )
    info = json.loads(raw)
    return float((info.get("format") or {}).get("start_time") or 0.0)


def _read_arib_packets_windows(video_path: str, sub_index: int, rel_times: list[float]) -> list[tuple[float, bytes]]:
    """仅扫描包含「〓」的窄时间窗口，读取原始 arib_caption PES 包：[(相对秒, payload)]。"""
    if not rel_times:
        return []
    t_start = _probe_format_start(video_path)
    ts_sorted = sorted(rel_times)
    windows: list[list[float]] = []
    for t in ts_sorted:
        w0, w1 = max(0.0, t - 3.0), t + 1.5
        if windows and w0 <= windows[-1][1] + 2.0:
            windows[-1][1] = max(windows[-1][1], w1)
        else:
            windows.append([w0, w1])

    out: list[tuple[float, bytes]] = []
    for w0, w1 in windows:
        pt0 = t_start + w0
        dur = max(1.0, w1 - w0)
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-read_intervals",
                f"{pt0:.2f}%+{dur:.2f}",
                "-select_streams",
                f"s:{sub_index}",
                "-show_packets",
                "-show_data",
                "-print_format",
                "json",
                video_path,
            ],
            stderr=subprocess.DEVNULL,
        )
        for pk in (json.loads(raw).get("packets") or []):
            payload = _ffprobe_hex_to_bytes(pk.get("data") or "")
            if not payload:
                continue
            pts = pk.get("pts_time")
            if pts is None:
                continue
            out.append((float(pts) - t_start, payload))
    out.sort(key=lambda x: x[0])
    return out


def _replace_geta_in_text(text: str, chars: list[str]) -> tuple[str, int]:
    """按顺序将文本中的「〓」替换为识别出的外字（数量不匹配时过滤已出现的符号后校验，宁可保留也不乱替换）。"""
    m = text.count(_GETA)
    if m == 0 or not chars:
        return text, 0
    cand = list(chars)
    if len(cand) > m:
        # 剔除可能已被 libaribcaption 自行转好的已知符号（如果恰好已在文本里出现）
        plain = re.sub(r"\{[^}]*\}", "", text)
        filtered = [c for c in cand if c not in plain]
        if len(filtered) == m:
            cand = filtered
    if len(cand) != m:
        if len(set(cand)) == 1:
            cand = [cand[0]] * m
        else:
            return text, 0
    it = iter(cand)
    replaced = 0

    def _sub(_m):
        nonlocal replaced
        replaced += 1
        return next(it)

    return re.sub(re.escape(_GETA), _sub, text), replaced


def patch_ass_drcs(video_path: str, sub: dict, ass_path: str, skip_offset: float = 0.0) -> int:
    """检查刚抽出的 2K ARIB ASS 文件是否含有「〓」，若有则按需解包 DRCS 点阵并识别回填。返回替换个数。"""
    p = Path(ass_path)
    if not p.exists():
        return 0
    raw_bytes = p.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    if _GETA not in text:
        return 0

    lines = text.splitlines()
    hits: list[tuple[int, float, re.Match]] = []
    for idx, ln in enumerate(lines):
        if _GETA not in ln:
            continue
        m = _ASS_LINE.match(ln)
        if not m:
            continue
        rel_t = max(0.0, _parse_ass_ts(m.group(2)) - (skip_offset or 0.0))
        hits.append((idx, rel_t, m))
    if not hits:
        return 0

    try:
        packets = _read_arib_packets_windows(video_path, int(sub.get("sub_index") or 0), [t for _, t, _ in hits])
    except Exception as ex:
        log(f"2K ARIB DRCS 外字扫描跳过：{ex}")
        return 0

    # 按时间顺序维护 DRCS 字表，并记录每个引用了 DRCS 的字幕包
    drcs_table: dict[tuple[int, int], dict] = {}
    pkt_usages: list[tuple[float, list[dict]]] = []
    all_glyphs: dict[str, dict] = {}
    for rel_pts, payload in packets:
        defs, usages = parse_drcs_packet(payload)
        if defs:
            drcs_table.update(defs)
        if usages:
            resolved_gs = [drcs_table[k] for k in usages if k in drcs_table]
            if resolved_gs:
                pkt_usages.append((rel_pts, resolved_gs))
                for g in resolved_gs:
                    all_glyphs[g["hash"]] = g
    if not all_glyphs:
        return 0

    h2ch = resolve_drcs_glyphs(all_glyphs)
    if not h2ch:
        return 0

    total = 0
    for idx, rel_t, m in hits:
        # 找时间最接近该条字幕起点的含 DRCS 字幕包（允许 ±2.0s）
        near = [pu for pu in pkt_usages if abs(pu[0] - rel_t) <= 2.0]
        if not near:
            continue
        _, gs = min(near, key=lambda pu: abs(pu[0] - rel_t))
        chars = [h2ch[g["hash"]] for g in gs if g["hash"] in h2ch]
        if not chars:
            continue
        rest = m.group(4)
        new_rest, n_rep = _replace_geta_in_text(rest, chars)
        if n_rep > 0:
            lines[idx] = f"{m.group(1)}{m.group(2)},{m.group(3)},{new_rest}"
            total += n_rep

    if total > 0:
        nl = "\r\n" if "\r\n" in text else "\n"
        out_txt = nl.join(lines) + (nl if text.endswith(("\n", "\r")) else "")
        p.write_text(out_txt, encoding="utf-8-sig" if has_bom else "utf-8")
        log(f"2K ARIB DRCS 外字还原：已识别并替换 {total} 处「〓」（{''.join(sorted(set(h2ch.values())))}）")
    return total
