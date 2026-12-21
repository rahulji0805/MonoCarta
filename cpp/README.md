# CUDA matcher

One kernel pair that does what `DescriptorMatcher.match` does for ORB: Hamming distances for all
pairs that pass the epipolar test, the two best candidates per descriptor, and the reverse
direction for the mutual check. `hamming_matcher.cu` is the implementation, `bindings.cpp` the
Python interface.

## Build

Needs the CUDA toolkit, CMake 3.25 and a C++17 compiler. From the repository root:

```bash
uv sync --group cuda
cmake -S cpp -B build/cuda -DCMAKE_CUDA_ARCHITECTURES=native \
      -DPYTHON_EXECUTABLE=$PWD/.venv/bin/python \
      -Dpybind11_DIR=$(.venv/bin/python -m pybind11 --cmakedir)
cmake --build build/cuda --target install
uv run pytest tests/test_matching.py -k cuda
```

Enable it in a config with `frontend: {type: orb, matcher: {cuda: true}}`.

## Compare with OpenCV

The OpenCV wheel from PyPI has no CUDA support, so build it once (15 to 30 minutes, stays inside
`third_party/`):

```bash
scripts/build_opencv_cuda.sh
cmake -S cpp -B build/cuda -DBUILD_BENCHMARK=ON \
      -DOpenCV_DIR=$PWD/third_party/opencv-cuda/lib/cmake/opencv5
cmake --build build/cuda --target benchmark_matching
build/cuda/benchmark/benchmark_matching > runs/kernel_benchmark.json
```
