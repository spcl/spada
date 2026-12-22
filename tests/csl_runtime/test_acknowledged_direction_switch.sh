#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_lib.sh"

scratch=$(mktemp -d "$PWD/.acknowledged_direction_switch.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
cp "$RUNTIME_PY" host.py

cat > repro.sptl <<'EOF'
kernel @channel_epochs<K>(stream<f32, K>[2, 2] readonly inp,
                          stream<f32, K>[2, 2] writeonly out) {
    place u16 i, u16 j in [0:2, 0:2] { f32[K] buf; f32 acknowledgment }
    phase {
        compute u16 i, u16 j in [0:2, 0:2] { await receive(buf, inp[i, j]) }
    }
    phase {
        dataflow u16 i, u16 j in [0:2, 0] {
            stream<f32> east = relative_stream(1, 0) { hops = auto, channel = 0 }
            stream<f32, 1> drained = relative_stream(-1, 0) { hops = auto, channel = 1 }
        }
        compute u16 i, u16 j in [0, 0] {
            await send(buf, east)
            await east.close()
            await receive(acknowledgment, drained)
        }
        compute u16 i, u16 j in [1, 0] {
            await foreach i32 k, f32 x in [0:K], receive(east) { buf[k] = buf[k] + x }
            await east.close()
            acknowledgment = 1.0
            await send(acknowledgment, drained)
        }
    }
    phase {
        dataflow u16 i, u16 j in [0, 0:2] {
            stream<f32, K> south = relative_stream(0, 1) { hops = auto, channel = 0 }
        }
        compute u16 i, u16 j in [0, 0] { await send(buf, south) }
        compute u16 i, u16 j in [0, 1] {
            await foreach i32 k, f32 x in [0:K], receive(south) { buf[k] = buf[k] + x }
        }
    }
    phase {
        compute u16 i, u16 j in [0:2, 0:2] { await send(buf, out[i, j]) }
    }
}
EOF

sptlc repro.sptl build -p K=2

python3 - <<'PY'
import numpy as np

np.save('input.npy', np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2))
PY

timeout -s 9 120 cs_python host.py build input.npy

python3 - <<'PY'
import numpy as np

expected = [[[1, 2], [4, 6]], [[6, 8], [7, 8]]]
np.testing.assert_array_equal(np.load('OUT_out.npy'), expected)
PY
