#!/bin/sh
set -eu

if [ "${WSE_ARCH:-wse2}" != "wse3" ]; then
    echo "Skipping the parameterized Laplacian test: requires WSE-3."
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(mktemp -d "$PWD/laplacian.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
cd "$WORK_DIR"

sptlc "$SCRIPT_DIR/../../samples/spatial/stencils/laplacian.sptl" lap_sptl -p I=4 -p J=4 -p K=4

python3 - <<'PY'
import numpy as np

field = np.random.default_rng(110).random((6, 6, 4)).astype(np.float32)
np.save("in_field.npy", field)
PY

cp "$SCRIPT_DIR/../../spada/runtime/runtime.py" .
timeout -s 9 120 cs_python runtime.py lap_sptl in_field.npy --benchmark

python3 - <<'PY'
import numpy as np

field = np.load("in_field.npy")
center = field[1:-1, 1:-1]
neighbors = field[:-2, 1:-1] + field[2:, 1:-1] + field[1:-1, :-2] + field[1:-1, 2:]
expected = 4 * center - neighbors
actual = np.load("OUT_lap_field.npy")
np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
PY
