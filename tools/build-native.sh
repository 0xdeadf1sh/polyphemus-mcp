#!/usr/bin/env bash
# Builds the two native programs with pinned OpenFHE and ExecuTorch, under native/deps.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS="$ROOT/native/deps"
SRC="${SRC:-$DEPS/src}"
JOBS="${JOBS:-$(nproc)}"
OPENFHE=v1.6.1
OPENFHE_COMMIT=b59e1f291965f14fbee5172cd83a20f5b856204f
EXECUTORCH=v1.6.0
EXECUTORCH_COMMIT=4776f71b6f0daa5dfc7d758d5836fc1cc0d40154

fetch() {
    [ -d "$SRC/$1/.git" ] || git clone --depth 1 --branch "$3" "$2" "$SRC/$1"
    if [ "$(git -C "$SRC/$1" rev-parse HEAD)" != "$4" ] || ! git -C "$SRC/$1" diff --quiet HEAD --; then
        echo "$SRC/$1 is not the pinned commit $4" >&2
        exit 1
    fi
}

mkdir -p "$SRC"

if [ ! -f "$DEPS/openfhe/lib/OpenFHE/OpenFHEConfig.cmake" ]; then
    fetch openfhe https://github.com/openfheorg/openfhe-development.git "$OPENFHE" "$OPENFHE_COMMIT"
    cmake -S "$SRC/openfhe" -B "$SRC/openfhe-build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$DEPS/openfhe" -DBUILD_SHARED=OFF -DBUILD_STATIC=ON \
        -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXTRAS=OFF \
        -DWITH_OPENMP=ON -DWITH_NATIVEOPT=OFF
    cmake --build "$SRC/openfhe-build" -j "$JOBS"
    cmake --install "$SRC/openfhe-build"
fi

if [ ! -f "$DEPS/executorch/lib/cmake/ExecuTorch/executorch-config.cmake" ]; then
    fetch executorch https://github.com/pytorch/executorch.git "$EXECUTORCH" "$EXECUTORCH_COMMIT"
    git -C "$SRC/executorch" submodule update --init --depth 1 \
        backends/xnnpack/third-party/{FP16,FXdiv,XNNPACK,cpuinfo,pthreadpool} \
        third-party/{flatbuffers,flatcc,gflags,json}
    python3 -m venv "$SRC/venv"
    "$SRC/venv/bin/pip" install --quiet pyyaml==6.0.5 numpy==2.5.5 setuptools==84.2.1
    "$SRC/venv/bin/pip" install --quiet torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    cmake -S "$SRC/executorch" -B "$SRC/executorch-build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$DEPS/executorch" -DPYTHON_EXECUTABLE="$SRC/venv/bin/python" \
        -DEXECUTORCH_BUILD_XNNPACK=ON -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
        -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
        -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON
    cmake --build "$SRC/executorch-build" -j "$JOBS"
    cmake --install "$SRC/executorch-build"
fi

cmake -S "$ROOT/native" -B "$ROOT/native/build"
cmake --build "$ROOT/native/build" -j "$JOBS"
