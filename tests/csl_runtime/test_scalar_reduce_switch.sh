#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_lib.sh"

scratch=$(mktemp -d "$PWD/.scalar_reduce_switch.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
cp "$RUNTIME_PY" host.py

cat > repro.sptl <<'EOF'
kernel @reduce<N>(stream<f32, 1>[N] readonly inp, stream<f32, 1> writeonly out) {
    place u16 i, u16 j in [N-1:N, 0:1] {
        f32 local
    }
    dataflow u16 i, u16 j in [0:N, 0:1] {
        stream<f32> westwards = relative_stream(-1, 0) {
            hops = [(-1, 0)],
            channel = 0
        }
    }
    compute u16 i, u16 j in [N-1:N, 0:1] {
        await receive(local, inp[i])
        await send(local, westwards)
    }
    place u16 i, u16 j in [1:N-1, 0:1] {
        f32 local
        f32 rcv_val
    }
    compute u16 i, u16 j in [1:N-1, 0:1] {
        await receive(local, inp[i])
        await receive(rcv_val, westwards)
        rcv_val = rcv_val + local
        await send(rcv_val, westwards)
    }
    place u16 i, u16 j in [0:1, 0:1] {
        f32 local
        f32 rcv_val
    }
    compute u16 i, u16 j in [0:1, 0:1] {
        await receive(local, inp[i])
        await receive(rcv_val, westwards)
        rcv_val = rcv_val + local
        await send(rcv_val, out)
    }
}
EOF

for n in 3 4; do
    sptlc repro.sptl "build_$n" -p N="$n"

    python3 - "$n" <<'PY'
import sys
import numpy as np

n = int(sys.argv[1])
np.save('input.npy', np.arange(1, n + 1, dtype=np.float32).reshape(n, 1, 1))
PY

    timeout -s 9 120 cs_python host.py "build_$n" input.npy

    python3 - "$n" <<'PY'
import sys
import numpy as np

n = int(sys.argv[1])
np.testing.assert_array_equal(np.load('OUT_out.npy'), [[[sum(range(1, n + 1))]]])
PY
done
