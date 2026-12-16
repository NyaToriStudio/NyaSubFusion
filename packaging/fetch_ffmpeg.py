"""准备打包用的 ffmpeg：
- Windows：下载 BtbN 共享库版（ffmpeg / ffprobe 共用一套 DLL，比静态版小一半）。
- macOS：检出本机 ffmpeg / ffprobe（优先 PATH / Homebrew）并校验 VideoToolbox / libass / libaribcaption 能力。

    .venv/Scripts/python packaging/fetch_ffmpeg.py   # Windows
    .venv/bin/python packaging/fetch_ffmpeg.py       # macOS
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ASSET = "ffmpeg-n8.1-latest-win64-gpl-shared-8.1"
URL = f"https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/{ASSET}.zip"
RELEASES_API = "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases?per_page=10"
OUT = Path(__file__).resolve().parents[1] / "build" / "ffmpeg"


def _http_headers(api: bool = False) -> dict[str, str]:
    hdrs = {"User-Agent": "NyaSubFusion-packaging"}
    if api:
        hdrs["Accept"] = "application/vnd.github+json"
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def _pick_win_asset_from_releases(releases: list[dict]) -> tuple[str, str] | None:
    """从 BtbN/FFmpeg-Builds 最近的 releases 中挑一个 win64-gpl-shared zip（优先 8.1 稳定分支，其次最新稳定分支，最后 master）。"""
    patterns = (
        re.compile(r"^ffmpeg-n8\.1.*-win64-gpl-shared-8\.1\.zip$"),
        re.compile(r"^ffmpeg-n\d+\.\d+.*-win64-gpl-shared-\d+\.\d+\.zip$"),
        re.compile(r"^ffmpeg-.*-win64-gpl-shared\.zip$"),
    )
    for pat in patterns:
        best: tuple[tuple[int, ...], str, str] | None = None
        for rel in releases:
            for asset in rel.get("assets") or ():
                name = asset.get("name") or ""
                dl = asset.get("browser_download_url") or ""
                if not dl or not pat.match(name):
                    continue
                m = re.search(r"-(\d+)\.(\d+)\.zip$", name)
                ver = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
                if best is None or ver > best[0]:
                    best = (ver, name, dl)
            if best is not None:
                return best[1], best[2]
    return None


def _download_with_retry(url: str, dst: Path, retries: int = 3) -> None:
    part = dst.with_suffix(dst.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=_http_headers())
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as fp:
                shutil.copyfileobj(resp, fp, length=1024 * 256)
            part.replace(dst)
            return
        except urllib.error.HTTPError as exc:
            part.unlink(missing_ok=True)
            if exc.code == 404:
                raise
            last_err = exc
        except Exception as exc:
            part.unlink(missing_ok=True)
            last_err = exc
        if attempt < retries:
            time.sleep(2 * attempt)
    raise RuntimeError(f"下载失败（重试 {retries} 次）：{url}") from last_err


def _fetch_win_zip() -> Path:
    zpath = OUT / f"{ASSET}.zip"
    if zpath.exists():
        return zpath
    print(f"下载 {URL}")
    try:
        _download_with_retry(URL, zpath)
        return zpath
    except Exception as exc:
        print(f"固定 latest 链接不可用（{exc}），改从 BtbN/FFmpeg-Builds Releases API 解析最新构建…")
    releases = None
    last_api_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(RELEASES_API, headers=_http_headers(api=True))
            with urllib.request.urlopen(req, timeout=30) as resp:
                releases = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_api_err = exc
            if attempt < 3:
                time.sleep(2 * attempt)
    if releases is None:
        raise RuntimeError(f"查询 BtbN/FFmpeg-Builds Releases API 失败：{last_api_err}") from last_api_err
    picked = _pick_win_asset_from_releases(releases)
    if not picked:
        raise SystemExit("无法在 BtbN/FFmpeg-Builds 中找到可用的 win64-gpl-shared.zip")
    name, dl_url = picked
    zpath = OUT / name
    if not zpath.exists():
        print(f"回退下载 {dl_url}")
        _download_with_retry(dl_url, zpath)
    return zpath


def _macos_rpaths(binary: Path) -> list[Path]:
    out = subprocess.run(["otool", "-l", str(binary)], capture_output=True, text=True).stdout
    rpaths, lines = [], out.splitlines()
    for i, line in enumerate(lines):
        if "cmd LC_RPATH" in line and i + 2 < len(lines):
            m = lines[i + 2].strip()
            if m.startswith("path "):
                p = m[5:].split(" (offset", 1)[0].strip()
                if p and not p.startswith("@"):
                    rpaths.append(Path(p))
    return rpaths


def _bundle_macos_dylibs(bin_dir: Path, roots: list[Path]):
    """把 ffmpeg / ffprobe 依赖的非系统 .dylib 递归复制到 bin_dir，并改写为 @loader_path 以独立运行。"""
    rpaths: list[Path] = []
    for b in roots:
        for p in _macos_rpaths(b):
            if p not in rpaths:
                rpaths.append(p)
    for extra in (Path("/opt/homebrew/lib"), Path("/usr/local/lib")):
        if extra.is_dir() and extra not in rpaths:
            rpaths.append(extra)

    seen: set[str] = set()
    queue: list[tuple[Path, Path]] = [(b, b.parent) for b in roots]
    while queue:
        cur, orig_dir = queue.pop(0)
        out = subprocess.run(["otool", "-L", str(cur)], capture_output=True, text=True).stdout
        changes: list[tuple[str, str]] = []
        for line in out.splitlines()[1:]:
            dep = line.strip().split(" (", 1)[0].strip()
            if not dep or dep.startswith(("/System/", "/usr/lib/")):
                continue
            name = Path(dep).name
            if name == cur.name:
                continue
            src = None
            if dep.startswith("@rpath/"):
                rel = dep[len("@rpath/"):]
                for rp in rpaths:
                    cand = rp / rel
                    if cand.exists():
                        src = cand
                        break
            elif dep.startswith("@loader_path/"):
                rel = dep[len("@loader_path/"):]
                for base in (orig_dir, cur.parent):
                    cand = base / rel
                    if cand.exists():
                        src = cand
                        break
            elif Path(dep).exists():
                src = Path(dep)
            if not src:
                continue
            if name not in seen:
                seen.add(name)
                dst = bin_dir / name
                shutil.copy2(src, dst)
                dst.chmod(dst.stat().st_mode | 0o755)
                queue.append((dst, src.resolve().parent))
            target = f"@loader_path/{name}"
            if dep != target:
                changes.append((dep, target))
        if cur.suffix == ".dylib" or changes:
            if cur.suffix == ".dylib":
                subprocess.run(["install_name_tool", "-id", f"@loader_path/{cur.name}", str(cur)], check=True)
            for old, new in changes:
                subprocess.run(["install_name_tool", "-change", old, new, str(cur)], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", str(cur)], check=True, capture_output=True)


def _verify_macos(bin_dir: Path):
    ff = bin_dir / "ffmpeg"
    fp = bin_dir / "ffprobe"
    if not ff.exists() or not fp.exists():
        raise SystemExit(f"缓存的 macOS ffmpeg 不完整：{bin_dir}")
    dec = subprocess.run([str(ff), "-hide_banner", "-decoders"], capture_output=True, text=True, check=True).stdout
    enc = subprocess.run([str(ff), "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    flt = subprocess.run([str(ff), "-hide_banner", "-filters"], capture_output=True, text=True, check=True).stdout
    missing = []
    if "h264_videotoolbox" not in enc or "hevc_videotoolbox" not in enc:
        missing.append("VideoToolbox 硬件编码器")
    if "subtitles" not in flt:
        missing.append("libass (subtitles 滤镜)")
    if "libaribcaption" not in dec:
        missing.append("libaribcaption (ARIB 广播字幕解码器)")
    if missing:
        raise SystemExit("当前 ffmpeg 缺少必需能力：" + "、".join(missing))
    dylibs = sum(1 for p in bin_dir.iterdir() if p.suffix == ".dylib")
    print(f"macOS ffmpeg 已就绪：{bin_dir}（含 {dylibs} 个附属 dylib）")


def _fetch_macos(verify_only: bool = False):
    bin_dir = OUT / "bin"
    if verify_only:
        return _verify_macos(bin_dir)
    shutil.rmtree(bin_dir, ignore_errors=True)
    bin_dir.mkdir(parents=True)
    copied = []
    for tool in ("ffmpeg", "ffprobe"):
        src = shutil.which(tool) or next((str(p) for p in (Path("/opt/homebrew/bin") / tool, Path("/usr/local/bin") / tool) if p.exists()), None)
        if not src:
            raise SystemExit(f"找不到 {tool}，请先安装（例如运行 packaging/build_ffmpeg_macos.sh）")
        dst = bin_dir / tool
        shutil.copy2(src, dst)
        dst.chmod(dst.stat().st_mode | 0o755)
        copied.append(dst)
    _bundle_macos_dylibs(bin_dir, copied)
    _verify_macos(bin_dir)


def main():
    verify_only = "--verify-only" in sys.argv[1:]
    if sys.platform == "darwin":
        return _fetch_macos(verify_only=verify_only)
    OUT.mkdir(parents=True, exist_ok=True)
    zpath = _fetch_win_zip()
    bin_dir = OUT / "bin"
    shutil.rmtree(bin_dir, ignore_errors=True)
    bin_dir.mkdir()
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if "/bin/" in info.filename and name and name != "ffplay.exe":
                with z.open(info) as src, open(bin_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    out = subprocess.run([str(bin_dir / "ffmpeg.exe"), "-hide_banner", "-decoders"], capture_output=True, text=True).stdout
    if "libaribcaption" not in out:
        raise SystemExit("这个 ffmpeg 不支持 ARIB 字幕（缺 libaribcaption）")
    print(f"ffmpeg 已就绪：{bin_dir}")


if __name__ == "__main__":
    main()
