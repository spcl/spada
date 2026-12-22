import subprocess
import sys
from string import Template

import pytest


REPRO = Template("""
kernel @reuse<K>(stream<f32, K>[1, 1] readonly inp,
                 stream<f32, K>[1, 1] writeonly right,
                 stream<f32, K>[1, 1] writeonly below) {
    place i16 i, i16 j in [0:2, 0:2] { f32[K] a$ack_storage }
    dataflow i16 i, i16 j in [0:2, 0:2] {
        stream<f32> east = relative_stream(1, 0) { hops = auto, channel = 0 }
        stream<f32, K> south = relative_stream(0, 1) { hops = auto, channel = $channel }$ack_stream
    }
    compute i16 i, i16 j in [0, 0] {
        await receive(a, inp)
        await send(a, east)
        await east.close()$wait_for_ack
        await send(a, south)
    }
    compute i16 i, i16 j in [1, 0] {
        await receive(a, east)
        await east.close()$send_ack
        await send(a, right)
    }
    compute i16 i, i16 j in [0, 1] {
        await receive(a, south)
        await send(a, below)
    }
}
""")


@pytest.mark.parametrize('variant', ['unordered', 'different-channel', 'acknowledged'])
def test_cli_checks_same_channel_route_change(tmp_path, variant):
    acknowledged = variant == 'acknowledged'
    code = REPRO.substitute(
        channel=1 if variant == 'different-channel' else 0,
        ack_storage='; f32 ack' if acknowledged else '',
        ack_stream=('\n        stream<f32, 1> drained = relative_stream(-1, 0) { hops = auto, channel = 1 }'
                    if acknowledged else ''),
        wait_for_ack='\n        await receive(ack, drained)' if acknowledged else '',
        send_ack='\n        ack = 1.0\n        await send(ack, drained)' if acknowledged else '',
    )
    source = tmp_path / 'repro.sptl'
    source.write_text(code)
    output = tmp_path / 'build'
    result = subprocess.run(
        [sys.executable, '-m', 'spada.cli.compiler', str(source), str(output), '-g', '-p', 'K=2'],
        capture_output=True,
        text=True,
        timeout=30,
    )

    if variant == 'unordered':
        assert result.returncode != 0
        assert "the send on 'south' can start before PE (1, 0) finishes receiving 'east'" in result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (output / 'layout.csl').is_file()
