#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="$(command -v python3)"

for answer_dir in "${SCRIPT_DIR}" "${SCRIPT_DIR}/pybind"; do
    rm -rf "${answer_dir}/build"
    cmake -S "${answer_dir}" -B "${answer_dir}/build" \
        -DCMAKE_ASC_ARCHITECTURES=dav-3510 -DPython3_EXECUTABLE="${PY_BIN}"
    cmake --build "${answer_dir}/build" -j
    (cd "${answer_dir}/build" && LD_LIBRARY_PATH="${PWD}:${LD_LIBRARY_PATH:-}" "${PY_BIN}" ../practice_test.py)
done
