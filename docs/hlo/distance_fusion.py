"""Render instruction/operand graphs extracted from the checked-in GPU HLO.

Run: uv run --no-project --with matplotlib python docs/hlo/distance_fusion.py
No GPU compilation is needed; inputs are the original saved compiler dumps.
"""
from pathlib import Path
import hashlib
import json
import re
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

parser = argparse.ArgumentParser()
parser.add_argument('--style', choices=('default', 'dark', 'paper'), default='default')
style = parser.parse_args().style
dark = style == 'dark'
bg = '#101820' if dark else 'white'
fg = '#e7eef6' if dark else '#172330'
plt.rcParams.update({'text.color': fg, 'axes.titlecolor': fg, 'font.family': 'monospace' if style == 'paper' else 'sans-serif'})
OUT = Path(__file__).resolve().parent
PAT = re.compile(r'^\s*(?:ROOT )?%?([\w.-]+) = (.*?) ([\w-]+)\(([^)]*)\)')


def instructions(text):
    result = {}
    for line in text.splitlines():
        m = PAT.match(line)
        if m:
            name, shape, op, args = m.groups()
            result[name] = dict(shape=shape, op=op,
                                args=[] if op in ('constant', 'parameter') else re.findall(r'%?([A-Za-z_][\w.-]*)', args), line=line)
    return result


before_text = (OUT / 'jax-before.hlo').read_text()
after_text = (OUT / 'jax-optimized.hlo').read_text()
all_before = instructions(before_text)
# Exact distance subgraph in the main walk body; external operands remain nodes.
start = before_text.index('  broadcast_in_dim.70 =')
end = before_text.index('\n', before_text.index('  sqrt.8 =', start))
before = instructions(before_text[start:end])
for name in list(before):
    for arg in before[name]['args']:
        if arg not in before:
            before[arg] = {**all_before[arg], 'args': [], 'external': True}
start = after_text.index('%fused_reduce.1 (')
end = after_text.index('\n}', start) + 2
after = instructions(after_text[start:end])
for item in after.values():
    item['external'] = item['op'] == 'parameter'

fig, axes = plt.subplots(1, 2, figsize=(19, 21), facecolor=bg)
fig.suptitle('Nearest-particle distance: actual HLO dependency graphs', fontsize=21, y=.985)
fig.text(.5, .96, '4,096 walks × 4,096 particles × 2 coordinates · float32 · edges are HLO operands', ha='center', fontsize=12)
manifest = {}
for ax, nodes, title, filename in zip(axes, (before, after),
        ('Before optimization: walk-body distance slice',
         'After optimization: inside %fused_reduce.1'),
        ('distance-before', 'distance-fused')):
    depths = {}
    def depth(name):
        if name not in depths:
            depths[name] = 1 + max((depth(a) for a in nodes[name]['args'] if a in nodes), default=-1)
        return depths[name]
    for name in nodes:
        depth(name)
    maxdepth = max(depths.values())
    positions = {}
    for level in range(maxdepth + 1):
        row = [n for n in nodes if depths[n] == level]
        for i, name in enumerate(row):
            positions[name] = ((i + .5) / len(row), 1 - (level + .5) / (maxdepth + 1))
    width = min(.30, .9 / max(list(depths.values()).count(v) for v in depths.values()))
    height = .047
    dot = ['digraph hlo {', 'rankdir=TB;']
    edges = []
    for name, item in nodes.items():
        x, y = positions[name]
        for arg in dict.fromkeys(item['args']):
            if arg not in nodes:
                continue
            sx, sy = positions[arg]
            ax.annotate('', xy=(x, y+height/2), xytext=(sx, sy-height/2),
                        arrowprops=dict(arrowstyle='->', color='#91a9c1' if dark else '#68788a', lw=.9), zorder=1)
            dot.append(f'"{arg}" -> "{name}";')
            edges.append([arg, name])
        shape = re.sub(r'\{[^}]*\}', '', item['shape'])
        label = f"{name}\n{item['op']}\n{shape}"
        color = ('#283440' if item.get('external') else '#193f58') if dark else ('#f0f0f0' if item.get('external') else ('white' if style == 'paper' else '#dcecff'))
        ax.add_patch(FancyBboxPatch((x-width/2, y-height/2), width, height,
                     boxstyle='square,pad=0.006' if style == 'paper' else 'round,pad=0.006', facecolor=color, edgecolor='#55718e', zorder=2))
        ax.text(x, y, label, ha='center', va='center', fontsize=7.5, zorder=3)
        dot.append(f'"{name}" [label={json.dumps(label)}];')
    dot.append('}')
    (OUT / f'{filename}.dot').write_text('\n'.join(dot)+'\n')
    ax.set(xlim=(-.04, 1.04), ylim=(-.01, 1.04))
    ax.set_title(title, fontsize=14, pad=20)
    ax.axis('off')
    manifest[filename] = dict(instructions={n:v['line'] for n,v in nodes.items()}, edges=edges)
fig.text(.5, .025,
         'Left: gray nodes are external operands; the where operation remains an HLO call.\n'
         'Right: exact contents of one kInput fusion, invoked as %input_reduce_fusion.1 in the walk body.\n'
         'Shapes inside a fusion describe logical values, not separately allocated global-memory buffers.',
         ha='center', fontsize=11, linespacing=1.6)
fig.subplots_adjust(top=.91, bottom=.08, left=.025, right=.975, wspace=.12)
for ext in ('svg', 'png'):
    fig.savefig(OUT / f"distance-fusion{'' if style == 'default' else '-' + style}.{ext}", dpi=150, facecolor=bg)
manifest['inputs'] = {name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()
                      for name in ('jax-before.hlo', 'jax-optimized.hlo')}
(OUT / 'distance-fusion.json').write_text(json.dumps(manifest, indent=2)+'\n')
