import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

binary = sys.argv[1]
with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    source = directory / 'image.csv'; profile = directory / 'camera.profile'
    rng = random.Random(42)
    rows = [[12 + rng.gauss(0, 1) for _ in range(8)] for _ in range(8)]
    source.write_text('BM3D_FLOAT_IMAGE_V1\n8,8\n' + '\n'.join(','.join(map(str, row)) for row in rows) + '\n')
    profile.write_text('BM3D_NOISE_PROFILE_V1\ngain=0\nread_sigma=1\noffset=2\ncalibration_groups=0\n')
    def run(name, *options):
        output, report = directory / f'{name}.csv', directory / f'{name}.json'
        result = subprocess.run([binary, '--input', str(source), '--profile', str(profile), '--output', str(output), '--report', str(report), *options], capture_output=True, text=True)
        return result, output, report
    result, output, report = run('risk', '--select-risk', '--probes', '4')
    assert result.returncode == 0, result.stderr
    data = json.loads(report.read_text())
    assert data['backend'] == 'cpu' and data['denoiser_evaluations'] == 27 and len(data['candidate_risks']) == 3
    pixels = [float(x) for row in output.read_text().splitlines()[2:] for x in row.split(',')]
    assert len(pixels) == 64 and all(math.isfinite(x) for x in pixels)
    assert run('risk')[0].returncode == 2  # no overwrite
    profile.write_text('BM3D_NOISE_PROFILE_V1\ngain=1\nread_sigma=.5\noffset=2\ncalibration_groups=6\n')
    result, output, report = run('poisson')
    assert result.returncode == 0, result.stderr
    assert json.loads(report.read_text())['noise_model']['gain'] == 1
    assert run('invalid-risk', '--select-risk')[0].returncode == 2
    assert not (directory / 'invalid-risk.csv').exists()
    source.write_text(source.read_text() + 'extra\n')
    assert run('trailing')[0].returncode == 2
    assert not (directory / 'trailing.csv').exists()
print('PASS profile-driven float-image audit CLI and risk/model boundaries')
