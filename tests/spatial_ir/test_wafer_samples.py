from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("kernel", ["laplacian", "uvbke"])
def test_wafer_sample_generates_csl(kernel, tmp_path):
    benchmarks = Path(__file__).resolve().parents[2] / "samples" / "benchmarks"
    source = benchmarks / f"{kernel}_746_990_320.sptl"
    subprocess.run(
        [sys.executable, "-m", "spada.cli.compiler", str(source), str(tmp_path), "-g"],
        check=True,
    )
    assert (tmp_path / "layout.csl").is_file()
    assert (tmp_path / "metadata.json").is_file()
