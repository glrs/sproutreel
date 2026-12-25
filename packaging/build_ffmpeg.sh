#!/bin/bash
# Builds the ffmpeg that goes into the packaged program: only what Sproutreel needs, and x264.
# Leaves the program, its licenses and the exact source it was built from in build/ffmpeg.
# Needs a C compiler, make, curl and, on Intel or AMD, nasm.
set -euo pipefail

cd "$(dirname "$0")/.."
out="$PWD/build/ffmpeg"
work="$PWD/build/ffmpeg-work"
source="$out/source"
jobs=$(getconf _NPROCESSORS_ONLN)
export MACOSX_DEPLOYMENT_TARGET=15.0

ubuntu=http://archive.ubuntu.com/ubuntu/pool/universe
launchpad=https://launchpad.net/ubuntu/+archive/primary/+sourcefiles

ffmpeg=ffmpeg-9.0.2.tar.xz
ffmpeg_sum=8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
# x264 has no releases. This is commit b35605ac of its stable branch.
x264=x264-0.165.3222-b35605ac.tar.gz
x264_file=x264_0.165.3222+gitb35605ac.orig.tar.gz
x264_sum=4672fb415c34bf16e2ed9cd43d1ab865158f586c7f1406d507f7f44516fb5ec8

fetch() { # name, checksum, addresses to try
  local name=$1 sum=$2 url
  shift 2
  for url in "$@"; do
    curl -fsSL --retry 2 -o "$source/$name" "$url" || continue
    if echo "$sum  $source/$name" | shasum -a 256 -c - > /dev/null; then return; fi
    echo "Not the expected file: $url"
  done
  echo "Cannot get the source of $name"
  exit 1
}

rm -rf "$out" "$work"
mkdir -p "$source" "$work/x264" "$work/ffmpeg"
fetch "$ffmpeg" "$ffmpeg_sum" \
  "https://ffmpeg.org/releases/$ffmpeg" "$ubuntu/f/ffmpeg/ffmpeg_9.0.2.orig.tar.xz"
fetch "$x264" "$x264_sum" \
  "$ubuntu/x/x264/$x264_file" "$launchpad/x264/2:0.165.3222+gitb35605ac-3build1/$x264_file"
cp "$0" "$source/build_ffmpeg.sh"

tar -xf "$source/$x264" -C "$work/x264" --strip-components 1
tar -xf "$source/$ffmpeg" -C "$work/ffmpeg" --strip-components 1

cd "$work/x264"
./configure --prefix="$work/lib" --enable-static --enable-pic --disable-cli --disable-opencl
make -j "$jobs"
make install

cd "$work/ffmpeg"
export PKG_CONFIG_PATH="$work/lib/lib/pkgconfig"
./configure \
  --prefix="$out" --pkg-config-flags=--static \
  --extra-cflags="-I$work/lib/include" --extra-ldflags="-L$work/lib/lib" \
  --disable-autodetect --disable-everything --disable-doc --disable-debug --disable-network \
  --disable-ffplay --disable-ffprobe --disable-avdevice \
  --enable-gpl --enable-libx264 --enable-pthreads \
  --enable-protocol=file,pipe \
  --enable-demuxer=rawvideo,mov --enable-muxer=mp4,null \
  --enable-decoder=rawvideo,h264 --enable-encoder=libx264 --enable-parser=h264 \
  --enable-filter=scale,format,null || { tail -30 ffbuild/config.log; exit 1; }
make -j "$jobs" ffmpeg
strip ffmpeg
cp ffmpeg "$out/ffmpeg"
mkdir "$out/licenses"
cp LICENSE.md COPYING.GPLv2 COPYING.LGPLv2.1 "$out/licenses/"
cp "$work/x264/COPYING" "$out/licenses/COPYING.x264"
rm -rf "$work"
"$out/ffmpeg" -version | head -3
