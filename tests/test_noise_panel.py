import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / 'results.json'
    subprocess.run([sys.argv[1], '--output', str(output)], check=True)
    data = json.loads(output.read_text())
    assert data['backend'] == 'cpu' and len(data['quality']) == 36 and len(data['risk_selection']) == 8
    for row in data['quality']:
        for key in ['noisy_psnr', 'global_gaussian_psnr', 'vst_known_psnr', 'vst_calibrated_psnr', 'vst_algebraic_psnr']:
            assert math.isfinite(row[key])
        if 'estimate' in row:
            assert len(row['estimate']) == len(row['clean']) == 256
            mse = math.fsum((x-y)**2 for x,y in zip(row['clean'], row['estimate'])) / 256
            independent = 10 * math.log10(32**2 / mse)
            assert abs(independent - row['vst_known_psnr']) < 1e-8
    for row in data['risk_selection']:
        assert row['evaluations'] == 27
        assert row['selected'] == min(range(3), key=lambda i: row['candidates'][i]['sure_mse'])
    coverage = data['coverage']
    assert coverage['radius'] == sorted(coverage['calibration_scores'])[coverage['rank']-1]
    assert coverage['covered'] == sum(score <= coverage['radius'] for score in coverage['heldout_scores'])
    assert coverage['calibration_seed_start'] + coverage['calibration_count'] < coverage['test_seed_start']
print('PASS retained panel schema + independently recomputed PSNR and coverage')
