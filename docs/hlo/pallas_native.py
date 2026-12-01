"""Extract Pallas distance-call slices and render them with XLA's native renderer.

Run with the project's Python environment and Graphviz's dot on PATH:
    python docs/hlo/pallas_native.py
External walk-body inputs become parameters; no compilation is performed.
"""
from pathlib import Path
import re
import subprocess
from jaxlib import _hlo

OUT = Path(__file__).resolve().parent
PAT = re.compile(r'^\s*(?:ROOT )?%?([\w.-]+) = (.*?) ([\w-]+)\(([^)]*)\)')
for stage, boundaries in (
    ('before', ('jit__where_.5', 'get-tuple-element.15', 'get-tuple-element.11')),
    ('after', ('fusion.79', 'get-tuple-element.52', 'get-tuple-element.42')),
):
    source = OUT / ('pallas-before.hlo' if stage == 'before' else 'pallas-optimized.hlo')
    text = source.read_text()
    # Locate the walk body through the unique distance custom-call instruction.
    call = next(line for line in text.splitlines() if PAT.match(line)
                and PAT.match(line).group(1) == 'mpmd_map.2')
    offset = text.index(call)
    start = text.rfind('\n}', 0, offset) + 2
    end = text.index('\n}', offset)
    definitions = {}
    for line in text[start:end].splitlines():
        match = PAT.match(line)
        if match:
            definitions[match.group(1)] = (match, line)
    result = []
    seen = set()
    def visit(name):
        if name in seen:
            return
        seen.add(name)
        match, line = definitions[name]
        if name in boundaries:
            line = f'  %{name} = {match.group(2)} parameter({boundaries.index(name)})'
        else:
            if match.group(3) not in ('constant', 'parameter'):
                for operand in match.group(4).split(','):
                    operand = operand.strip().lstrip('%')
                    if operand:
                        visit(operand)
        if name == 'mpmd_map.2':
            line = '  ROOT ' + line.strip()
        result.append(line)
    visit('mpmd_map.2')
    # Retain the exact called computations (no-op pads, or active-mask fusion).
    dependencies = []
    pending = re.findall(r'(?:to_apply|calls)=%?([\w.-]+)', '\n'.join(result))
    while pending:
        name = pending.pop()
        comp = re.search(r'^%?' + re.escape(name) + r'(?: \{| \().*?^}', text, re.M | re.S).group()
        if comp not in dependencies:
            dependencies.append(comp)
            pending.extend(re.findall(r'(?:to_apply|calls)=%?([\w.-]+)', comp))
    sliced = ('HloModule pallas_distance_' + stage + '\n\n' +
              '\n\n'.join(dependencies) + '\n\nENTRY pallas_distance_' + stage +
              ' {\n' + '\n'.join(result) + '\n}\n')
    stem = OUT / ('pallas-native-' + stage)
    stem.with_suffix('.hlo').write_text(sliced)
    module = _hlo.hlo_module_from_text(sliced)
    stem.with_suffix('.dot').write_text(_hlo.hlo_module_to_dot_graph(module))
    for extension in ('svg', 'png'):
        subprocess.run(['dot', '-T' + extension, str(stem.with_suffix('.dot')),
                        '-o', str(stem.with_suffix('.' + extension))], check=True)
