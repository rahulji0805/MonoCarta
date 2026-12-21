#!/usr/bin/env bash
# Build a small OpenCV with CUDA into third_party/opencv-cuda. Needed only for the comparison
# in cpp/benchmark: the PyPI wheel has no CUDA support. Installs nothing outside the repo.
set -euo pipefail

version="5.1.0"
root="$(cd "$(dirname "$0")/.." && pwd)/third_party"
mkdir -p "$root"
cd "$root"
for name in opencv opencv_contrib; do
    [ -d "$name" ] || git clone -q --depth 1 --branch "$version" "https://github.com/opencv/$name"
done
cmake -S opencv -B opencv-build -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$root/opencv-cuda" \
    -DOPENCV_EXTRA_MODULES_PATH="$root/opencv_contrib/modules" \
    -DBUILD_LIST=core,imgproc,features,features2d,cudaarithm,cudafilters,cudaimgproc,cudawarping,cudafeatures2d,cudev \
    -DWITH_CUDA=ON -DCUDA_ARCH_BIN="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)" \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_python3=OFF \
    -DWITH_HARFBUZZ=OFF -DWITH_FFMPEG=OFF -DWITH_GTK=OFF -DWITH_QT=OFF
cmake --build opencv-build --target install -j "${JOBS:-8}"
