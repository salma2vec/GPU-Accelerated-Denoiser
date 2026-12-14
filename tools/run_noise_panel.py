"""Run the compiled CPU panel and retain raw records, hashes, CSV and SVG."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def summarize(output, binary=None):
    output = Path(output)
    data = json.loads((output / 'results.json').read_text())
    if data['backend'] != 'cpu' or len(data['quality']) != 36 or len(data['risk_selection']) != 8:
        raise ValueError('unexpected panel schema or row count')
    metrics = ['noisy_psnr', 'global_gaussian_psnr', 'vst_known_psnr', 'vst_calibrated_psnr', 'vst_algebraic_psnr']
    summary = {'quality_rows': 36, 'mean_psnr': {key: statistics.mean(row[key] for row in data['quality']) for key in metrics},
               'known_vst_better_than_global_gaussian': sum(r['vst_known_psnr'] > r['global_gaussian_psnr'] for r in data['quality']),
               'calibrated_vst_better_than_noisy': sum(r['vst_calibrated_psnr'] > r['noisy_psnr'] for r in data['quality']),
               'risk_rows': 8,
               'selected_actual_mse': statistics.mean(row['candidates'][row['selected']]['actual_mse'] for row in data['risk_selection']),
               'fixed_default_actual_mse': statistics.mean(row['candidates'][1]['actual_mse'] for row in data['risk_selection']),
               'oracle_best_actual_mse': statistics.mean(min(c['actual_mse'] for c in row['candidates']) for row in data['risk_selection']),
               'selected_oracle_winners': sum(row['candidates'][row['selected']]['actual_mse'] == min(c['actual_mse'] for c in row['candidates']) for row in data['risk_selection']),
               'coverage': {key: value for key, value in data['coverage'].items() if 'scores' not in key},
               'scope': data['scope']}
    summary['coverage']['observed_fraction'] = data['coverage']['covered'] / data['coverage']['test_count']
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    fields = ['model', 'phantom', 'seed', *metrics, 'known_seconds', 'clipped_transform_inputs']
    with (output / 'quality.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(data['quality'])
    sources = [ROOT / 'CMakeLists.txt']
    for folder in ['include', 'src', 'examples', 'tests', 'tools']:
        sources.extend(p for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix in {'.cpp', '.hpp', '.cu', '.py'})
    protocol = {'schema_version': 1, 'python': platform.python_version(), 'platform': platform.platform(),
                'compiler': data['compiler'], 'backend': 'cpu', 'gpu_runtime_tested': False,
                'dimensions': [16, 16], 'peak_for_psnr': 32,
                'quality_seeds': [1001, 1002, 1003, 1004], 'risk_observation_seeds': [5001, 5002, 5003, 5004],
                'risk_probe_seed': 77, 'risk_probes': 4, 'risk_epsilon': .15,
                'fixed_options': {'stride': 4, 'search_radius': 3, 'max_group': 8, 'hard_threshold': 2.7, 'hard_match_mse': 4, 'wiener_match_mse': .64},
                'phantoms': {'0': 'constant 12', '1': 'vertical edge: x<8 =>2, otherwise25', '2': 'ramp:1+1.5*x+0.4*y'},
                'calibration': 'six repeated flat levels,8192 samples each; independently seeded; known offset supplied',
                'global_gaussian_baseline': 'sigma from known noise variance at observed centered mean; matching thresholds scaled by sigma squared',
                'coverage_scope': 'fixed edge phantom; known model0; frozen options; calibration seeds10000..10018,test20000..20039; exchangeability assumed for independent synthetic noise',
                'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}}
    if binary is not None:
        protocol['binary_sha256'] = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    row = next(r for r in data['quality'] if r['model'] == 1 and r['phantom'] == 1 and r['seed'] == 1001)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="810" height="312" viewBox="0 0 810 312">', '<rect width="810" height="312" fill="#111827"/>']
    for column, (key, title) in enumerate([('clean', 'Clean synthetic edge'), ('observed_centered', 'Poisson + read noise'), ('estimate', 'Known-model VST + BM3D')]):
        svg.append(f'<text x="{column*270+12}" y="24" fill="white" font-family="sans-serif" font-size="15">{html.escape(title)}</text>')
        for i, value in enumerate(row[key]):
            shade = round(max(0., min(1., value/32))*255)
            svg.append(f'<rect x="{column*270+12+(i%16)*15}" y="{40+(i//16)*15}" width="15" height="15" fill="#{shade:02x}{shade:02x}{shade:02x}"/>')
    svg.append('<text x="12" y="302" fill="#d1d5db" font-family="sans-serif" font-size="12">Seed 1001, model 1. Display clipped to 0..32; reported PSNR uses unclipped floating-point estimates.</text></svg>')
    (output / 'preview.svg').write_text('\n'.join(svg) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    binary = Path(args.binary).resolve()
    subprocess.run([str(binary), '--output', str(output / 'results.json')], check=True)
    print(json.dumps(summarize(output, binary), indent=2))


if __name__ == '__main__':
    main()
