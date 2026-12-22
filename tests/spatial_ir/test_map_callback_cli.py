import os
import re
import subprocess
import sys


def test_cli_generates_identical_csl_for_two_maps(tmp_path):
    source = tmp_path / 'repro.sptl'
    source.write_text("""
kernel @scale_add<K>(stream<f32, K>[1, 1] readonly a,
                     stream<f32, K>[1, 1] writeonly out) {
    place i16 i, i16 j in [0, 0] { f32[K] x }
    compute i16 i, i16 j in [0, 0] {
        await receive(x, a[i, j])
        await map i16 k in [0:K] {
            x[k] = 2.0 * x[k] + x[k]
        }
        await map i16 k in [0:K] {
            x[k] = 3.0 * x[k] + x[k]
        }
        await send(x, out[i, j])
    }
}
""")
    results = []
    for output in [tmp_path / 'first', tmp_path / 'second']:
        subprocess.run(
            [sys.executable, '-m', 'spada.cli.compiler', str(source), str(output), '-g', '-p', 'K=4'],
            env={**os.environ, 'PYTHONHASHSEED': '0'},
            check=True,
            timeout=30,
        )
        results.append({file.name: file.read_bytes() for file in output.glob('*.csl')})

    first, second = results
    code = first['code_0_0.csl'].decode()
    definitions = re.findall(r'fn (map_callback_\d+)\(', code)
    calls = re.findall(r'@map\((map_callback_\d+),', code)
    assert len(set(definitions)) == len(definitions) == 2
    assert calls == definitions
    assert first == second
