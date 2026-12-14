import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

binary = sys.argv[1]
with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    source, output = directory / 'flats.csv', directory / 'camera.profile'
    lines = ['group,value']
    for group, mean in enumerate([5., 15., 35., 65.]):
        amplitude = math.sqrt((2 * (mean - 5) + 9) * 3 / 4)
        for sign in [-1, 1, -1, 1]:
            lines.append(f'{group},{mean + sign * amplitude:.17g}')
    source.write_text('\n'.join(lines) + '\n')
    result = subprocess.run([binary, '--input', str(source), '--output', str(output), '--offset', '5'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert abs(report['gain'] - 2) < 1e-5 and abs(report['read_sigma'] - 3) < 1e-5
    assert output.read_text().startswith('BM3D_NOISE_PROFILE_V1\n')
    for invalid in ['group,value\n0,nan\n', 'group,value\n0,1,2\n', 'wrong,value\n0,1\n']:
        source.write_text(invalid)
        destination = directory / 'invalid.profile'
        result = subprocess.run([binary, '--input', str(source), '--output', str(destination)], capture_output=True, text=True)
        assert result.returncode == 2 and not destination.exists()
print('PASS calibration CLI fit + malformed input contracts')
