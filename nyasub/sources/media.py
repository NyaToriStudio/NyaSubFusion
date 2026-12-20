"""ffmpeg / ffprobe 相关：探测、抽音频、抽内封字幕、逐帧读取。视频和纯音频文件都支持。"""
import json
import shutil
import subprocess
import sys
from fractions import Fraction

import numpy as np

from .. import env

TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text", "arib_caption"}


def _need(tool):
    if not shutil.which(tool):
        raise RuntimeError(f"找不到 {tool}，请先安装 ffmpeg 并加入 PATH")


def _probe_delayed_subs(path, streams, orig_start_time):
    """某些广电 TS 录制片头几秒还没有 subtitle PMT，开头被 ffprobe 记成 bin_data。
    对每个 bin_data 流取第 1 个包：若本身已是 subtitle 包且 pos > 0，则用 -skip_initial_bytes 重新探测。"""
    bins = [s for s in streams if s.get("codec_type") == "data" and s.get("codec_name") == "bin_data"]
    for b in bins:
        idx = b.get("index")
        if idx is None:
            continue
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", str(idx), "-read_intervals", "%+60",
            "-show_entries", "packet=codec_type,pos", "-of", "compact=p=0:nokey=0", path,
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                text=True, encoding="utf-8", errors="replace")
        first = ""
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if "codec_type=" in line:
                    first = line
                    break
        finally:
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if not first:
            continue
        kv = dict(part.split("=", 1) for part in first.split("|") if "=" in part)
        if kv.get("codec_type") != "subtitle":
            continue
        try:
            pos = int(kv.get("pos") or 0)
        except ValueError:
            continue
        if pos <= 0:
            continue
        skip = (pos // 188) * 188
        out2 = subprocess.run(
            ["ffprobe", "-v", "error", "-skip_initial_bytes", str(skip),
             "-print_format", "json", "-show_format", "-show_streams", path],
            capture_output=True, check=True,
        ).stdout
        info2 = json.loads(out2.decode("utf-8", "replace"))
        start2 = float((info2.get("format") or {}).get("start_time") or 0)
        skip_offset = max(0.0, start2 - orig_start_time) if start2 and orig_start_time else 0.0
        found = []
        sub_i = 0
        for s in info2.get("streams", []):
            if s.get("codec_type") != "subtitle":
                continue
            tags = s.get("tags", {}) or {}
            found.append({
                "index": s["index"], "sub_index": sub_i, "codec": s.get("codec_name", ""),
                "lang": tags.get("language", ""), "title": tags.get("title", ""),
                "skip_bytes": skip, "skip_offset": round(skip_offset, 6),
            })
            sub_i += 1
        if found:
            return found
    return []


def _shift_ass(path, offset_sec):
    """因 -skip_initial_bytes 跳过的片头时长补回 ASS 时间轴。"""
    if not offset_sec or abs(float(offset_sec)) < 0.001:
        return
    import pysubs2

    subs = pysubs2.load(str(path))
    subs.shift(ms=round(float(offset_sec) * 1000))
    subs.save(str(path))


def probe(path, deep_subs: bool = True):
    _need("ffprobe")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True, check=True,
    ).stdout
    info = json.loads(out.decode("utf-8", "replace"))
    fmt = info.get("format", {})
    res = {
        "duration": float(fmt.get("duration") or 0),
        "start_time": float(fmt.get("start_time") or 0),
        "video": None,
        "has_audio": False,
        "subtitles": [],
    }
    sub_idx = 0
    for s in info.get("streams", []):
        kind = s.get("codec_type")
        if kind == "video" and res["video"] is None and s.get("disposition", {}).get("attached_pic", 0) == 0:
            w, h = int(s["width"]), int(s["height"])
            dar = s.get("display_aspect_ratio")
            try:
                num, den = map(int, dar.split(":"))
                aspect = num / den if num and den else w / h
            except Exception:
                sar = s.get("sample_aspect_ratio", "1:1")
                try:
                    aspect = w / h * float(Fraction(sar.replace(":", "/")))
                except Exception:
                    aspect = w / h
            field = s.get("field_order", "progressive")
            res["video"] = {
                "index": s["index"], "width": w, "height": h, "aspect": aspect, "codec": s.get("codec_name", ""),
                "interlaced": field not in ("progressive", "unknown", None),
                "start_time": float(s.get("start_time") or res["start_time"]),
            }
        elif kind == "audio" and "audio_offset" not in res:
            res["has_audio"] = True
            # wav 没有时间戳，记录音频相对文件起点的偏移，ASR 时间要加回去
            res["audio_offset"] = max(0.0, float(s.get("start_time") or res["start_time"]) - res["start_time"])
        elif kind == "data":
            # 4K/8K 广播（ISDB-S3）的字幕是 ARIB-TTML，在 m2ts 里表现为 bin_data 数据流
            res.setdefault("data_streams", []).append(s["index"])
        elif kind == "subtitle":
            tags = s.get("tags", {}) or {}
            res["subtitles"].append({
                "index": s["index"], "sub_index": sub_idx, "codec": s.get("codec_name", ""),
                "lang": tags.get("language", ""), "title": tags.get("title", ""),
            })
            sub_idx += 1
    if not res["subtitles"] and res.get("data_streams"):
        if deep_subs:
            delayed = _probe_delayed_subs(path, info.get("streams", []), res["start_time"])
            if delayed:
                res["subtitles"] = delayed
        else:
            res["delayed_subs_pending"] = True
    if res["video"] is None and not res["has_audio"]:
        raise RuntimeError(f"{path} 里既没有视频也没有音频")
    return res


def extract_audio(path, out_wav):
    _need("ffmpeg")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", path, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", out_wav],
        check=True,
    )


def extract_sub_stream(path, sub, out_path):
    """把内封文本字幕抽成 .ass。ARIB 字幕用 libaribcaption 解码，含「〓」时按需还原 DRCS 点阵外字。"""
    _need("ffmpeg")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if sub["codec"] == "arib_caption":
        cmd += ["-fix_sub_duration", "-c:s", "libaribcaption", "-sub_type", "ass", "-ignore_ruby", "1"]
    if sub.get("skip_bytes"):
        cmd += ["-skip_initial_bytes", str(int(sub["skip_bytes"]))]
    cmd += ["-i", path, "-map", f"0:s:{sub['sub_index']}", "-c:s", "ass", out_path]
    subprocess.run(cmd, check=True)
    skip_off = sub.get("skip_offset") or 0.0
    _shift_ass(out_path, skip_off)
    if sub["codec"] == "arib_caption":
        from . import arib_drcs

        arib_drcs.patch_ass_drcs(str(path), sub, str(out_path), skip_offset=skip_off)


def extract_arib_styled(path, sub, out_path, font=""):
    """ARIB 字幕（arib_caption）按原样转成 ASS：位置、颜色、背景、振假名都保留（libaribcaption），含「〓」时按需还原 DRCS 外字。"""
    _need("ffmpeg")
    cmd = ["ffmpeg", "-y", "-v", "error", "-fix_sub_duration", "-c:s", "libaribcaption", "-sub_type", "ass"]
    if font:
        cmd += ["-font", font]
    if sub.get("skip_bytes"):
        cmd += ["-skip_initial_bytes", str(int(sub["skip_bytes"]))]
    cmd += ["-i", path, "-map", f"0:s:{sub['sub_index']}", "-c:s", "ass", out_path]
    subprocess.run(cmd, check=True)
    skip_off = sub.get("skip_offset") or 0.0
    _shift_ass(out_path, skip_off)
    from . import arib_drcs

    arib_drcs.patch_ass_drcs(str(path), sub, str(out_path), skip_offset=skip_off)


def dump_data_stream(path, index, out_path, probe_bytes=0, max_seconds=900):
    """原样导出数据流内容。probe_bytes>0 时读到指定大小就停（用来判断是不是字幕）。"""
    _need("ffmpeg")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", path, "-map", f"0:{index}", "-c", "copy", "-f", "data"]
    if probe_bytes and max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd.append("-")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    got = 0
    with open(out_path, "wb") as f:
        while True:
            buf = proc.stdout.read(1 << 16)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if probe_bytes and got >= probe_bytes:
                break
    proc.stdout.close()
    proc.kill()
    proc.wait()
    return got


def peek_data_stream(path, index, test, limit=1 << 20, max_seconds=900):
    """读数据流开头一小段（最多 limit 字节），test(已读内容) 为真马上停。返回 test 的结果。"""
    _need("ffmpeg")
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{index}", "-c", "copy", "-f", "data"]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd.append("-")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    data = b""
    try:
        while len(data) < limit:
            buf = proc.stdout.read(1 << 16)
            if not buf:
                break
            data += buf
            if test(data):
                return True
        return bool(test(data))
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def frame_size(vinfo, height):
    h = min(height, vinfo["height"]) if height else vinfo["height"]
    h -= h % 2
    w = int(round(h * vinfo["aspect"]))
    w -= w % 2
    return w, h


def _frame_cmd(path, vinfo, fps, w, h, hw):
    if hw and sys.platform == "darwin":
        # macOS：VideoToolbox 硬件解码 + CPU 缩放（Apple Silicon 统一内存拷贝开销极低）
        vf = ["bwdif=mode=send_frame:deint=all"] if vinfo.get("interlaced") else []
        vf += [f"fps={fps}", f"scale={w}:{h}:flags=bicubic"]
        pre = ["-hwaccel", "videotoolbox"]
    elif hw:
        # 显卡解码 + 显卡缩放，只把小图传回内存
        vf = ["yadif_cuda=mode=send_frame:deint=all"] if vinfo.get("interlaced") else []
        vf += [f"scale_cuda={w}:{h}:format=nv12", "hwdownload", "format=nv12", f"fps={fps}"]
        pre = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    else:
        vf = ["bwdif=mode=send_frame:deint=all"] if vinfo.get("interlaced") else []
        vf += [f"fps={fps}", f"scale={w}:{h}:flags=bicubic"]
        pre = []
    return ["ffmpeg", "-v", "quiet", *pre, "-i", path, "-map", f"0:{vinfo['index']}", "-an", "-sn",
            "-vf", ",".join(vf), "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]


def iter_frames(path, vinfo, fps, height, file_start=0.0, hwaccel=False):
    """按固定帧率产出 (时间秒, BGR 帧)。时间与字幕/音频同一时间轴（相对文件起点）。"""
    _need("ffmpeg")
    w, h = frame_size(vinfo, height)
    offset = max(0.0, vinfo.get("start_time", file_start) - file_start)
    size = w * h * 3
    for hw in ([True, False] if hwaccel else [False]):
        proc = subprocess.Popen(
            _frame_cmd(path, vinfo, fps, w, h, hw),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=size * 4,
        )
        env.register_child(proc)
        i = 0
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield offset + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                i += 1
        finally:
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            env.unregister_child(proc)
        if i > 0:
            return
        # 一帧都没出来：多半是显卡解码不支持这个格式，退回 CPU
    return


BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}


def browser_playable(path, info):
    """浏览器 / WebView2 能不能直接播放。不能的话要先转一个预览文件。"""
    v = info.get("video")
    return bool(v) and v.get("codec") in BROWSER_CODECS and str(path).lower().endswith((".mp4", ".m4v", ".webm", ".mov"))


PROXY_NAME = "proxy2.mp4"  # v2：一律 8 位 H.264、最高约 30 帧（v1 遇到 10 位视频会转出浏览器放不了的 High 10）


from ..env import Cancelled as Stopped  # noqa: E402（取消了：ffmpeg 已结束，半成品已删除）


def run_ffmpeg(cmd, duration=0.0, on_progress=None, cancel=None, cwd=None, part=None, fps=0.0, pipe_cmd=None):
    """运行 ffmpeg，用 -progress 读进度：on_progress(处理到的秒数, 总秒数)，大约每半秒一次。
    cancel（threading.Event）设置后结束 ffmpeg、删掉半成品 part，抛 Stopped。返回 (返回码, 错误输出末尾, 处理到的秒数)。
    fps：输出视频的帧率。ffmpeg 报的 out_time 取各条流里最慢的那条，有一条音轨中途断了（广播开头的立体声音轨
    1.9 秒后就没数据了）时会一直停在那里；给了帧率就再用“视频帧数 ÷ 帧率”算一个，取大的。
    pipe_cmd：非空时先起一条前置 ffmpeg 把流通过管道喂给 cmd 的 stdin（取消或结束时一并清理）。"""
    import threading
    import time
    from pathlib import Path

    cmd = cmd[:1] + ["-nostdin", "-nostats", "-progress", "pipe:1"] + cmd[1:]
    feeder = subprocess.Popen(pipe_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=cwd) if pipe_cmd else None
    env.register_child(feeder)
    try:
        proc = subprocess.Popen(cmd, stdin=feeder.stdout if feeder else None,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
    except Exception:
        if feeder:
            feeder.kill()
            feeder.wait()
            env.unregister_child(feeder)
        raise
    env.register_child(proc)
    if feeder and feeder.stdout:
        feeder.stdout.close()  # 让下游退出时上游能收到 SIGPIPE
    err = []
    threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True).start()
    done, last = 0.0, 0.0
    try:
        for raw in proc.stdout:
            if cancel is not None and cancel.is_set():
                proc.kill()
                proc.wait()
                if feeder and feeder.poll() is None:
                    feeder.kill()
                    feeder.wait()
                if part:
                    Path(part).unlink(missing_ok=True)
                raise Stopped()
            k, _, v = raw.decode("utf-8", "replace").strip().partition("=")
            if k == "out_time_us" and v.strip().lstrip("-").isdigit():
                done = max(done, int(v) / 1e6)
            elif k == "frame" and fps > 0 and v.strip().isdigit():
                done = max(done, int(v) / fps)
            if on_progress and (time.time() - last > 0.5 or (k == "progress" and v == "end")):
                last = time.time()
                on_progress(done, duration)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        env.unregister_child(proc)
        if feeder:
            if feeder.poll() is None:
                feeder.kill()
            feeder.wait()
            env.unregister_child(feeder)
    tail = b"".join(err).decode("utf-8", "replace").strip()[-600:]
    return proc.returncode, tail, done


def stream_fps(path, index):
    """视频流帧率（浮点）和原始写法（如 60000/1001）。"""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(index), "-show_entries",
                          "stream=index,avg_frame_rate,r_frame_rate", "-print_format", "json", str(path)],
                         capture_output=True).stdout
    try:
        st = next(x for x in json.loads(out.decode("utf-8", "replace"))["streams"] if x["index"] == index)
    except Exception:
        return 0.0, ""
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = st.get(key) or ""
        try:
            f = float(Fraction(raw))
            if f > 0:
                return f, raw
        except (ValueError, ZeroDivisionError):
            pass
    return 0.0, ""


def proxy_attempts(path, vinfo, height=540):
    """预览视频的几种做法，按顺序试：显卡解码 + 显卡缩放 + NVENC → CPU 解码 + NVENC → CPU 解码 + x264。
    都输出 8 位 4:2:0（浏览器 / WebView2 不支持 10 位 H.264）、方形像素；帧率高于 30 的减半（4K 60p 也能很快转完）。"""
    w, h = frame_size(vinfo, height)
    f, raw = stream_fps(path, vinfo["index"])
    fps = []
    if f > 31:
        try:
            fps = [f"fps={Fraction(raw) / 2}"]
        except (ValueError, ZeroDivisionError):
            fps = ["fps=30"]
    inter = vinfo.get("interlaced")
    x264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"]
    cpu_vf = (["bwdif=mode=send_frame:deint=all"] if inter else []) + [f"scale={w}:{h}:flags=bicubic", "format=yuv420p", "setsar=1"] + fps
    if sys.platform == "darwin":
        vt = ["-c:v", "h264_videotoolbox", "-q:v", "55", "-realtime", "true"]
        return [
            ("VideoToolbox 硬件解码 + 编码", ["-hwaccel", "videotoolbox"], cpu_vf, vt),
            ("CPU 解码 + VideoToolbox", [], cpu_vf, vt),
            ("CPU 解码 + x264", [], cpu_vf, x264),
        ]
    nvenc = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28", "-b:v", "0", "-forced-idr", "1"]
    gpu_vf = (["yadif_cuda=mode=send_frame:deint=all"] if inter else []) + [f"scale_cuda={w}:{h}:format=yuv420p"] + fps + ["setsar=1"]
    return [
        ("显卡解码 + NVENC", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], gpu_vf, nvenc),
        ("CPU 解码 + NVENC", [], cpu_vf, nvenc),
        ("CPU 解码 + x264", [], cpu_vf, x264),
    ]


HLS_DIR = "preview"   # media/preview/index.m3u8 + seg_00000.ts …：边转边看
HLS_SECONDS = 4


def hls_state(out_dir, duration=0.0):
    """预览分段的情况：{"segments": 已转好的段数, "seconds": 已转好的时长, "complete": 是否转完}。
    duration：视频时长。ffmpeg 半路出错也会写上结束标记，转出来的比视频短很多的不算转完（旧版留下的这种要重转）。"""
    from pathlib import Path

    pl = Path(out_dir) / "index.m3u8"
    if not pl.exists():
        return {"segments": 0, "seconds": 0.0, "complete": False}
    text = pl.read_text(encoding="utf-8", errors="replace")
    secs = [float(x.split(":", 1)[1].rstrip(",")) for x in text.splitlines() if x.startswith("#EXTINF:")]
    done = "#EXT-X-ENDLIST" in text and not (duration and sum(secs) < duration - 30)
    return {"segments": len(secs), "seconds": round(sum(secs), 1), "complete": done}


def make_hls(path, out_dir, vinfo, duration=0.0, on_progress=None, cancel=None, log=None):
    """转成 540p 的 HLS 分段（每段约 4 秒）。播放列表是 event 类型：转出第一段就能开始播，边转边看；
    转完写上 #EXT-X-ENDLIST。前面的做法一开始就失败（没有 N 卡、显卡不支持这种编码）时清空重来、换下一种。"""
    import shutil
    from pathlib import Path

    _need("ffmpeg")
    if not vinfo:
        raise RuntimeError("没有视频画面")
    out_dir = Path(out_dir)
    tail = ""
    attempts = proxy_attempts(path, vinfo)
    for i, (name, pre, vf, venc) in enumerate(attempts):
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True)
        cmd = ["ffmpeg", "-y", "-v", "error", *pre, "-i", str(path), "-map", f"0:{vinfo['index']}", "-map", "0:a:0?",
               "-vf", ",".join(vf), *venc, "-force_key_frames", f"expr:gte(t,n_forced*{HLS_SECONDS})",
               "-c:a", "aac", "-b:a", "128k", "-ac", "2",
               "-f", "hls", "-hls_time", str(HLS_SECONDS), "-hls_playlist_type", "event",
               "-hls_flags", "independent_segments+temp_file", "-hls_segment_filename", "seg_%05d.ts", "index.m3u8"]
        if log:
            log(f"生成预览视频：{name}（转好一段就能开始播放）")
        rc, tail, done = run_ffmpeg(cmd, duration, on_progress, cancel, cwd=str(out_dir))
        if rc == 0:
            return name
        # 做到一半才失败一般不是编码器的问题，换做法也没用；显卡解码除外：有的片源转了几秒显卡解码就不行了，换 CPU 解码
        if (done >= 1 and not pre) or i + 1 == len(attempts):
            break
        if log:
            log(f"{name} 不可用（{tail.splitlines()[-1] if tail else rc}），换下一种")
    shutil.rmtree(out_dir, ignore_errors=True)  # 失败留下的播放列表也带结束标记，不清掉下次会当成转好了
    raise RuntimeError(f"生成预览视频失败：{tail[-300:]}")


def waveform_peaks(wav_path, per_second=50):
    """音频波形峰值（0~255），时间轴用。"""
    import wave

    with wave.open(str(wav_path), "rb") as w:
        rate, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16)
    if ch > 1 and len(data) >= ch:
        data = data[: len(data) // ch * ch].reshape(-1, ch).mean(axis=1).astype(np.int16)
    step = max(1, rate // per_second)
    usable = len(data) // step * step
    peaks = np.abs(data[:usable].astype(np.int32)).reshape(-1, step).max(axis=1)
    top = max(1, int(np.percentile(peaks, 99.5)) if len(peaks) else 1)
    return {"per_second": rate / step, "peaks": np.clip(peaks * 255 // top, 0, 255).astype(int).tolist()}


def mel_spectrogram(wav_path, per_second=20, bins=36):
    """纯 NumPy 计算轻量对数梅尔频谱（80–7600 Hz，uint8 base64），供编辑器时间轴可视化对齐。"""
    import base64
    import wave

    with wave.open(str(wav_path), "rb") as w:
        rate, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    if not raw or w.getsampwidth() != 2:
        return {"per_second": per_second, "bins": bins, "frames": 0, "data": ""}
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1 and len(x) >= ch:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    hop = max(1, int(round(rate / per_second)))
    win_len = max(hop, min(1024, int(round(rate * 0.05))))
    n_fft = 1
    while n_fft < win_len:
        n_fft <<= 1
    if len(x) < win_len:
        return {"per_second": rate / hop, "bins": bins, "frames": 0, "data": ""}
    n_frames = 1 + (len(x) - win_len) // hop
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx]
    win = np.hanning(win_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, n=n_fft, axis=1)) ** 2
    hi_hz = min(7600.0, rate * 0.48)
    m_pts = np.linspace(1127.0 * np.log(1.0 + 80.0 / 700.0), 1127.0 * np.log(1.0 + hi_hz / 700.0), bins + 2)
    f_pts = 700.0 * (np.exp(m_pts / 1127.0) - 1.0)
    ff = np.linspace(0.0, rate / 2.0, n_fft // 2 + 1)
    fb = np.zeros((bins, n_fft // 2 + 1), dtype=np.float32)
    for i in range(bins):
        lo, mid, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((ff - lo) / max(mid - lo, 1e-6), (hi - ff) / max(hi - mid, 1e-6)))
    mel = np.maximum(spec @ fb.T, 1e-12)
    db = 10.0 * np.log10(mel)
    top = float(np.percentile(db, 99.5)) if db.size else 0.0
    norm = np.clip((db - (top - 55.0)) / 55.0, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    return {
        "per_second": rate / hop,
        "bins": bins,
        "frames": int(n_frames),
        "data": base64.b64encode(u8.tobytes()).decode("ascii"),
    }


SEEK_PRE = 1.5  # 截某一刻的画面：先跳到这么多秒之前，再往后解码到那一刻


def seek_input(path, t, pre=SEEK_PRE):
    """ffmpeg 输入参数：从 t 秒那一帧开始读（和逐帧扫描同一时间轴）。
    直接跳（-ss 放在 -i 前面）在广播录下来的 HEVC .m2ts 上会晚 0.1–0.5 秒落地（跳到的位置后面几帧解不出来、被丢掉，
    实测 4K 新日本風土記），字幕刚好在那时消失的话，截到的是下一个镜头（人名条那一刻截成了没有字的画面，模型对着空画面编出字来）。
    先跳到前面 pre 秒、再按解码出来的时间往后走到 t，就准了。"""
    t = max(0.0, float(t))
    a = max(0.0, t - pre)
    return ["-ss", f"{a:.3f}", "-i", str(path), "-ss", f"{t - a:.3f}"]


def grab_frames(path, times, out_dir, width=512, workers=4, on_progress=None, exact=False, quality=5):
    """在这些时间点各截一张小图（翻译时给大模型看画面）。按 0.5 秒取整，截过的直接用。
    exact：按毫秒截（视觉复核要按画面上字的位置对上本地识别的结果，差半秒字可能已经挪了）。quality：JPEG 质量（ffmpeg -q:v，越小越清楚）。
    返回 {取整后的时间: 图片路径}；截不出来的（片尾之后、解码失败）不在里面。"""
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from ..env import check_cancel

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({round(t, 3) if exact else round(t * 2) / 2 for t in times})
    res, todo = {}, []
    for k in keys:
        f = out / (f"{round(k * 1000):09d}.jpg" if exact else f"{int(k * 2):07d}.jpg")
        (res.__setitem__(k, f) if f.exists() and f.stat().st_size else todo.append((k, f)))

    def one(job):
        k, f = job
        check_cancel()
        try:
            subprocess.run(["ffmpeg", "-v", "quiet", "-y", *seek_input(path, k), "-frames:v", "1",
                            "-vf", f"scale={width}:-2", "-q:v", str(quality), str(f)],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            pass
        return k, f

    with ThreadPoolExecutor(workers) as ex:
        for n, (k, f) in enumerate(ex.map(one, todo), 1):
            if f.exists() and f.stat().st_size:
                res[k] = f
            if on_progress:
                on_progress(n, len(todo))
    return res
