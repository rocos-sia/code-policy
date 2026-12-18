#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/rocos/miniconda3/envs/franka-gpt/bin/python}"
OPENROBOTS_PREFIX="${OPENROBOTS_PREFIX:-/opt/openrobots}"

cmake -S "${ROOT_DIR}/third_party/pin_ik" -B "${ROOT_DIR}/build/pin_ik" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${OPENROBOTS_PREFIX}" \
  -DPIN_IK_BUILD_EXAMPLES=ON \
  -DBUILD_TESTING=ON
cmake --build "${ROOT_DIR}/build/pin_ik" -j"$(nproc)"
ctest --test-dir "${ROOT_DIR}/build/pin_ik" --output-on-failure

PYBIND11_DIR="$("${PYTHON_BIN}" -m pybind11 --cmakedir)"
cmake -S "${ROOT_DIR}/third_party/pin_ik_py" -B "${ROOT_DIR}/build/pin_ik_py" \
  -DCMAKE_BUILD_TYPE=Release \
  -DPYBIND11_FINDPYTHON=ON \
  -DPython_EXECUTABLE="${PYTHON_BIN}" \
  -DCMAKE_PREFIX_PATH="${OPENROBOTS_PREFIX};${PYBIND11_DIR}"
cmake --build "${ROOT_DIR}/build/pin_ik_py" -j"$(nproc)"

mkdir -p "${ROOT_DIR}/franka_rsi/_native"
cp "${ROOT_DIR}/build/pin_ik_py"/pin_ik_py*.so "${ROOT_DIR}/franka_rsi/_native/"
echo "[build_pin_ik] Installed $(ls "${ROOT_DIR}/franka_rsi/_native"/pin_ik_py*.so)"
