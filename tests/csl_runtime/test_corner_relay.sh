#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_lib.sh"

scratch=$(mktemp -d "$PWD/.corner_relay.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
cp "$RUNTIME_PY" host.py

cat > repro.sptl <<'EOF'
// Tested with K=1 and K=4. Output is the input forwarded east and then south.
kernel @corner_relay<K>(
    stream<f32, K>[1, 1] readonly inp,
    stream<f32, K>[1, 1] writeonly out
) {
    place u16 i, u16 j in [0:2, 0:2] {
        f32[K] buf
    }

    dataflow u16 i, u16 j in [0:2, 0:2] {
        stream<f32, K> around_corner = relative_stream(1, 1) {
            hops = [(1, 0), (0, 1)],
            channel = 0
        }
    }

    compute u16 i, u16 j in [0, 0] {
        await receive(buf, inp)
        await send(buf, around_corner)
    }

    compute u16 i, u16 j in [1, 1] {
        await receive(buf, around_corner)
        await send(buf, out)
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

np.testing.assert_array_equal(np.load('OUT_out.npy'), [[[1, 2, 3, 4]]])
PY
