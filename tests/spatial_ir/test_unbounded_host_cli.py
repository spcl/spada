import subprocess
import sys

import pytest


@pytest.mark.parametrize('input_bound,output_bound,rejected', [
    ('', '', 'a'),
    ('', ', K', 'a'),
    (', K', '', 'out'),
])
def test_cli_rejects_unbounded_host_copy_before_writing_csl(tmp_path, input_bound, output_bound, rejected):
    source = tmp_path / 'repro.sptl'
    source.write_text(f"""
kernel @copy<K>(stream<f32{input_bound}>[1, 1] readonly a,
                stream<f32{output_bound}>[1, 1] writeonly out) {{
    place i16 i, i16 j in [0, 0] {{ f32[K] x }}
    compute i16 i, i16 j in [0, 0] {{
        await receive(x, a[i, j])
        await send(x, out[i, j])
    }}
}}
""")
    output = tmp_path / 'build'
    result = subprocess.run(
        [sys.executable, '-m', 'spada.cli.compiler', str(source), str(output), '-g', '-p', 'K=4'],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0, result.stdout
    assert f"Host stream '{rejected}' requires an explicit transfer bound" in result.stderr
    assert not output.exists()
