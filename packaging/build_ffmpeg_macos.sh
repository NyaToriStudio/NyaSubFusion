#!/usr/bin/env bash
# Build macOS ffmpeg + ffprobe with libaribcaption (ARIB STD-B24) support.
# Expects Homebrew libraries to be installed:
#   brew install cmake pkg-config nasm libass freetype harfbuzz fribidi \
#                fontconfig zimg x264 x265 opus lame webp
set -euo pipefail

FFMPEG_VERSION="${FFMPEG_VERSION:-7.1.1}"
LIBARIBCAPTION_VERSION="${LIBARIBCAPTION_VERSION:-1.1.2}"
PREFIX="${PREFIX:-$HOME/.local/ffbuild}"
DEPS_PREFIX="${DEPS_PREFIX:-$HOME/.local/ffdeps}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nyasub-ffmpeg-build.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

BREW_PREFIX="$(brew --prefix)"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"
export PKG_CONFIG_PATH="$DEPS_PREFIX/lib/pkgconfig:$BREW_PREFIX/lib/pkgconfig:$BREW_PREFIX/share/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

mkdir -p "$PREFIX" "$DEPS_PREFIX"

echo "==> Building libaribcaption ${LIBARIBCAPTION_VERSION}"
curl -fsSL --retry 3 --retry-delay 5 --connect-timeout 20 --max-time 180 \
  "https://github.com/xqq/libaribcaption/archive/refs/tags/v${LIBARIBCAPTION_VERSION}.tar.gz" \
  | tar -xz -C "$WORK_DIR"
ARIB_SRC="$WORK_DIR/libaribcaption-${LIBARIBCAPTION_VERSION}"
cmake -S "$ARIB_SRC" -B "$ARIB_SRC/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$DEPS_PREFIX" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" \
  -DBUILD_SHARED_LIBS=OFF \
  -DARIBCC_BUILD_TESTS=OFF
cmake --build "$ARIB_SRC/build" -j"$JOBS"
cmake --install "$ARIB_SRC/build"

echo "==> Building FFmpeg ${FFMPEG_VERSION}"
curl -fsSL --retry 3 --retry-delay 5 --connect-timeout 20 --max-time 300 \
  "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" \
  | tar -xJ -C "$WORK_DIR"
FF_SRC="$WORK_DIR/ffmpeg-${FFMPEG_VERSION}"
cd "$FF_SRC"
./configure \
  --prefix="$PREFIX" \
  --enable-gpl \
  --enable-version3 \
  --enable-videotoolbox \
  --enable-audiotoolbox \
  --enable-libaribcaption \
  --enable-libass \
  --enable-libfreetype \
  --enable-libharfbuzz \
  --enable-libfribidi \
  --enable-fontconfig \
  --enable-libzimg \
  --enable-libx264 \
  --enable-libx265 \
  --enable-libopus \
  --enable-libmp3lame \
  --enable-libwebp \
  --disable-doc \
  --disable-ffplay \
  --disable-debug \
  --extra-cflags="-I$DEPS_PREFIX/include -I$BREW_PREFIX/include -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET" \
  --extra-ldflags="-L$DEPS_PREFIX/lib -L$BREW_PREFIX/lib -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET -Wl,-rpath,$DEPS_PREFIX/lib -Wl,-rpath,$BREW_PREFIX/lib -Wl,-rpath,@executable_path"
make -j"$JOBS"
make install

echo "==> Verifying libaribcaption decoder"
"$PREFIX/bin/ffmpeg" -hide_banner -decoders | grep -q "libaribcaption"
echo "==> Done: $PREFIX/bin/ffmpeg"
