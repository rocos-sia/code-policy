#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="${ROOT}/third_party"
mkdir -p "${TP}"

clone_pinned() {
  local dir="$1"
  local url="$2"
  local sha="$3"
  if [[ -d "${TP}/${dir}/.git" ]]; then
    echo "[setup] ${dir} already present, skipping clone."
  else
    echo "[setup] Cloning ${dir} @ ${sha}..."
    git clone "${url}" "${TP}/${dir}"
    git -C "${TP}/${dir}" checkout "${sha}"
  fi
}

clone_pinned "ultra-lavira-code" \
  "https://github.com/Darkness-hy/ultra-lavira-code.git" \
  "7dddace0d988cf2517fb1e8d87247ce9816cfc16"

clone_pinned "pin_ik" \
  "https://github.com/thinkexist1989/pin_ik.git" \
  "92e2d56185a843d48ade921809fa1fa681a34cf7"

if [[ -d "${TP}/mujoco_menagerie/.git" ]]; then
  echo "[setup] mujoco_menagerie already present, skipping clone."
else
  echo "[setup] Sparse-cloning mujoco_menagerie (franka_emika_panda)..."
  git clone --filter=blob:none --no-checkout \
    https://github.com/google-deepmind/mujoco_menagerie.git \
    "${TP}/mujoco_menagerie"
  git -C "${TP}/mujoco_menagerie" sparse-checkout init --cone
  git -C "${TP}/mujoco_menagerie" sparse-checkout set franka_emika_panda
  git -C "${TP}/mujoco_menagerie" checkout c78175e250ba36b0c131b8886bdce64eb77bb22a
fi

echo "[setup] Third-party repositories ready under ${TP}."
