#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_lib.sh"

scratch=$(mktemp -d "$PWD/.scalar_float_literal.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
cp "$RUNTIME_PY" host.py

cat > repro.sptl <<'EOF'
kernel @scale_add<K>(stream<f32, K>[1, 1] readonly a,
                     stream<f32, K>[1, 1] writeonly out) {
    place i16 i, i16 j in [0, 0] { f32[K] x }
    compute i16 i, i16 j in [0, 0] {
        await receive(x, a[i, j])
        for i16 k in [0:K] {
            x[k] = 2 * x[k]
            x[k] = x[k] * 3
        }
        await send(x, out[i, j])
    }
}
EOF

sptlc repro.sptl build -p K=4

python3 - <<'PY'
import numpy as np

np.save('input.npy', np.array([[[1, 2, 3, 4]]], dtype=np.float32))
PY

timeout -s 9 120 cs_python host.py build input.npy

python3 - <<'PY'
import numpy as np

np.testing.assert_array_equal(np.load('OUT_out.npy'), [[[6, 12, 18, 24]]])
PY
