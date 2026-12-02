"""Import Colab measurements and render TPU-only presentation figures.

uv run --with matplotlib python benchmarks/analyze_tpu.py --import-zip ~/Downloads/tpu-benchmark.zip
Later runs can omit --import-zip and use the archived measurements.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / 'results/tpu-colab'
GPU_ARCHIVE = Path(__file__).parent / 'results/presentation-rerun/raw.zip'
SIZES = (256, 512, 1024, 2048, 4096, 8192, 16384)
SEEDS = (7, 17, 27)
WALKS = (32, 128, 512, 2048)
BACKENDS = {'jax': 'JAX', 'pallas': 'JAX + Pallas'}
COLORS = {'jax': 'tab:orange', 'pallas': 'tab:green'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-zip', type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    required = ['metadata.json'] + [f'walks-{w}.json' for w in WALKS]
    required += [f'particle-scaling/{s}-{n}.json' for n in SIZES for s in SEEDS]
    if args.import_zip:
        # Retain original measurements; regenerate derived tables and plots.
        with zipfile.ZipFile(args.import_zip.expanduser()) as source:
            payload = {name: source.read(name) for name in required}
        with zipfile.ZipFile(OUT/'raw.zip', 'w', zipfile.ZIP_DEFLATED) as dest:
            for name, data in payload.items():
                dest.writestr(name, data)
    with zipfile.ZipFile(OUT/'raw.zip') as source:
        data = {name: json.loads(source.read(name)) for name in required}
    metadata = data['metadata.json']
    assert metadata['archive_sha256'] == hashlib.sha256(GPU_ARCHIVE.read_bytes()).hexdigest()
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    maximum_unfinished = 0.

    def runs(case, backend):
        nonlocal maximum_unfinished
        assert len(case['batches']) == 3
        batches = [b[backend]['runs'] for b in case['batches']]
        assert all(len(b) == 30 for b in batches)
        maximum_unfinished = max(maximum_unfinished, max(
            max(r['unresolved']) for b in batches for r in b))
        return np.array([[r['seconds']*1000 for r in b] for b in batches])

    particles, accuracy = [], []
    for n in SIZES:
        for backend in BACKENDS:
            values = np.concatenate([runs(data[f'particle-scaling/{s}-{n}.json'], backend).ravel()
                                     for s in SEEDS])
            particles.append(dict(particles=n, backend=backend,
                median_ms=float(np.median(values)), q25_ms=float(np.quantile(values,.25)),
                q75_ms=float(np.quantile(values,.75))))
    for w in WALKS:
        case = data[f'walks-{w}.json']
        for backend in BACKENDS:
            values = runs(case, backend)
            potentials = np.array([[r['potential'] for r in b[backend]['runs']] for b in case['batches']])
            reference = np.array([np.mean([r['potential'] for r in b['reference']], axis=0)
                                  for b in case['batches']])
            error = potentials-reference[:,None,:]
            accuracy.append(dict(walks=w, backend=backend,
                median_ms=float(np.median(values)), q25_ms=float(np.quantile(values,.25)),
                q75_ms=float(np.quantile(values,.75)), rmse=float(np.sqrt(np.mean(error**2))),
                bias=float(error.mean()), zero_frequency=float((potentials==0).mean())))
    for name, rows in [('particle-scaling', particles), ('latency-accuracy', accuracy)]:
        with (OUT/f'{name}.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader(); writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(dict(particles=particles, accuracy=accuracy,
        max_unfinished=maximum_unfinished), indent=2)+'\n')

    device = metadata['device_kind']
    for kind, rows in [('particle-scaling', particles), ('latency-accuracy', accuracy)]:
        fig, ax = plt.subplots(figsize=(8,4.8))
        for backend, label in BACKENDS.items():
            group = [r for r in rows if r['backend'] == backend]
            x = [r['particles'] if kind=='particle-scaling' else r['median_ms'] for r in group]
            y = [r['median_ms'] if kind=='particle-scaling' else r['rmse'] for r in group]
            ax.plot(x,y,'o-',color=COLORS[backend],label=label)
            if kind=='particle-scaling':
                ax.fill_between(x,[r['q25_ms'] for r in group],[r['q75_ms'] for r in group],
                                color=COLORS[backend],alpha=.12)
            else:
                for r in group:
                    ax.annotate(str(r['walks']),(r['median_ms'],r['rmse']),
                        xytext=(7,8) if backend=='jax' else (7,-14),
                        textcoords='offset points',fontsize=8)
        ax.set(xscale='log',yscale='log')
        if kind=='particle-scaling':
            ax.set(xlabel='Active particles',ylabel='Median solve latency (ms)',
                title=f'Particle scaling · {device} · one device\n32 queries × 128 walks · seeds 7, 17, 27')
            ax.set_xticks(SIZES,[f'{n:,}' for n in SIZES],rotation=25)
        else:
            ax.set(xlabel='Median solve latency (ms)',ylabel='Voltage RMSE',
                title=f'Latency versus accuracy · {device} · one device\n4,096 particles · 32 queries · seed 7')
            ax.margins(.15)
        ax.grid(which='both',alpha=.2); ax.legend(); fig.tight_layout()
        fig.savefig(OUT/f'{kind}.png',dpi=200); plt.close(fig)

    lines = [f'Google Colab TPU benchmark · {device} · one JAX device',
        f'JAX {metadata["jax"]}; jaxlib {metadata["jaxlib"]}; libtpu {metadata["libtpu"]}',
        '', 'Particle scaling: median ms [Q25, Q75]; 270 solves per backend and size',
        'Particles | JAX | JAX + Pallas']
    for n in SIZES:
        group = [r for r in particles if r['particles']==n]
        lines.append(str(n)+' | '+' | '.join(f'{r["median_ms"]:.3f} [{r["q25_ms"]:.3f}, {r["q75_ms"]:.3f}]' for r in group))
    lines += ['', 'Latency–accuracy: 4,096 particles, seed 7; 90 solves per backend and walk count',
              'Walks | Backend | Median ms | RMSE']
    lines += [f'{r["walks"]} | {BACKENDS[r["backend"]]} | {r["median_ms"]:.3f} | {r["rmse"]:.6f}' for r in accuracy]
    lines += ['', f'Maximum unfinished fraction across both sweeps: {maximum_unfinished:.6f}',
        'Frozen positions, query batches and accuracy references match the saved RTX 5090 inputs.',
        'Five warmups plus two seconds continuous warmup per batch; 30 interleaved timing rounds.',
        'Compilation, transfers and RNG-key creation excluded; completed solves explicitly synchronized.',
        'Particle scaling pools seeds 7/17/27; accuracy uses seed 7. Shading is timing Q25–Q75.',
        'Free-tier Colab run; no hardware telemetry or clock control was recorded.',
        'High zero-estimate frequency and finite Monte Carlo reference uncertainty limit accuracy claims.',
        'TPU Pallas is an initial implementation, not a tuned hardware performance limit.',
        'No full-growth TPU benchmark series was collected.']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
