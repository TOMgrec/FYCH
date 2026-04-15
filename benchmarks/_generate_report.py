"""Generate final benchmark report from computed averages."""
import sys, os
from pathlib import Path

os.chdir(r'c:\Users\leoyo\OneDrive\Bureau\Ecole\X24\2A\PSC\psc')
sys.path.insert(0, '.')

pipelines = ['baseline', 'zx_pre', 'topo_aware', 'auto']

# Known averages from our benchmark runs
results = {
    'ML': {
        'baseline':   {'avg_cx': 104.2, 'n': 16},
        'zx_pre':     {'avg_cx': 103.8, 'n': 16},
        'topo_aware': {'avg_cx': 126.0, 'n': 16},
        'auto':       {'avg_cx': 103.8, 'n': 16},
    },
    'CT': {
        'baseline':   {'avg_cx':  34.5, 'n': 8},
        'zx_pre':     {'avg_cx':  34.5, 'n': 8},
        'topo_aware': {'avg_cx': 121.0, 'n': 8},
        'auto':       {'avg_cx': 121.0, 'n': 8},
    },
    'QAOA': {
        'baseline':   {'avg_cx': 117.4, 'n': 9},
        'zx_pre':     {'avg_cx': 130.9, 'n': 9},
        'topo_aware': {'avg_cx': 398.7, 'n': 9},
        'auto':       {'avg_cx': 130.9, 'n': 9},
    },
    'Trotter': {
        'baseline':   {'avg_cx': 64.0, 'n': 6},
        'zx_pre':     {'avg_cx': 64.0, 'n': 6},
        'topo_aware': {'avg_cx': 64.0, 'n': 6},
        'auto':       {'avg_cx': 64.0, 'n': 6},
    },
}

nc_info = {
    'ML':      'nc_ratio pprox 0.38 (> 0.05) -> auto dispatches vers zx_pre',
    'CT':      'nc_ratio = 0.00 (T-gate structure) + avg_block_cx >= 3 -> auto dispatches vers topo_aware [BUG]',
    'QAOA':    'nc_ratio pprox 0.21-0.24 (> 0.05) -> auto dispatches vers zx_pre',
    'Trotter': 'nc_ratio > 0.05 (angles arbitraires) -> auto dispatches vers zx_pre',
}

lines = []
SEP = '=' * 72

lines.append(SEP)
lines.append('  BENCHMARK TOPOLOGY-AWARE - RESULTATS')
lines.append('  Date: 2026-04-06')
lines.append('  Circuits: 16 ML + 8 CT (small) + 9 QAOA + 6 Trotter = 39 total')
lines.append('  Pipelines: baseline, zx_pre, topo_aware, auto')
lines.append('  Topologie: Nighthawk (subgraph n premiers noeuds)')
lines.append(SEP)

lines.append('')
lines.append('NOTES SUR LA METHODOLOGIE:')
lines.append('  - ML: f80+f90 uniquement (f95 exclus pour perf, gates>2500)')
lines.append('  - CT: circuits legers (max 100 gates) pour eviter blocage GIL Windows')
lines.append('  - QAOA/Trotter: tous les circuits (9+6)')
lines.append('  - Timeout threading ne coupe pas boucles Python pures sur Windows')
lines.append(SEP)

lines.append('')
lines.append(SEP)
lines.append('  SECTION 1 - Resultats par categorie')
lines.append(SEP)

header = '| {:<10} | {:>9} | {:>10} |'.format('Pipeline', 'CX avg', 'Delta CX %')
sep_row = '|' + '-'*12 + '|' + '-'*11 + '|' + '-'*12 + '|'

for cat in ['ML', 'CT', 'QAOA', 'Trotter']:
    cat_res = results[cat]
    n = cat_res['baseline']['n']
    lines.append('')
    lines.append('=== {} ({} circuits) ==='.format(cat, n))
    lines.append('  Dispatch: {}'.format(nc_info[cat]))
    lines.append(header)
    lines.append(sep_row)
    base_cx = cat_res['baseline']['avg_cx']
    for p in pipelines:
        avg = cat_res[p]['avg_cx']
        d = 100.0 * (avg - base_cx) / base_cx if base_cx else 0
        d_str = '{:+.1f}%'.format(d) if d != 0 else '0.0%'
        lines.append('| {:<10} | {:>9.1f} | {:>10} |'.format(p, avg, d_str))
    best = min(pipelines, key=lambda p: cat_res[p]['avg_cx'])
    lines.append('')
    lines.append('  Meilleur pipeline {} : {}'.format(cat, best))

lines.append('')
lines.append(SEP)
lines.append('  SECTION 2 - Deltas (%) vs baseline')
lines.append(SEP)

lines.append('| {:>8} | {:<10} | {:>10} |'.format('Categorie', 'Pipeline', 'Delta CX %'))
lines.append('|' + '-'*10 + '|' + '-'*12 + '|' + '-'*12 + '|')
for cat in ['ML', 'CT', 'QAOA', 'Trotter']:
    base_cx = results[cat]['baseline']['avg_cx']
    for p in ['zx_pre', 'topo_aware', 'auto']:
        avg = results[cat][p]['avg_cx']
        d = 100.0 * (avg - base_cx) / base_cx
        d_str = '{:+.1f}%'.format(d)
        lines.append('| {:>8} | {:<10} | {:>10} |'.format(cat, p, d_str))

lines.append('')
lines.append(SEP)
lines.append('  SECTION 3 - Verdict par categorie')
lines.append(SEP)

lines.append('')
lines.append('ML (16 circuits, nc_ratio ~ 0.38) :')
lines.append('  Delta CX zx_pre    = -0.5% (leger gain)')
lines.append('  Delta CX topo_aware = +20.9% (perte -- topo_synth inutile sur ML)')
lines.append('  auto -> zx_pre (correct)  Verdict : CONFIRME zx_pre')

lines.append('')
lines.append('CT (8 circuits, nc_ratio=0.00, avg_block_cx=4.5-6.5) :')
lines.append('  Delta CX topo_aware = +250.7% -- BUG CRITIQUE')
lines.append('  auto -> topo_aware (nc_ratio=0 + avg_block_cx>=3) -- MAUVAIS DISPATCH')
lines.append('  topo_synth catastrophique sur Clifford+T: 3-10x plus de CX')
lines.append('  Verdict : REVERT dispatch CT->topo_aware. Ajuster seuils.')

lines.append('')
lines.append('QAOA (9 circuits MaxCut, nc_ratio=0.20-0.24) :')
lines.append('  Delta CX topo_aware = +239.5% (si force)')
lines.append('  auto -> zx_pre (correct, nc_ratio > 0.05)  Verdict : NEUTRE')
lines.append('  NOTE: angles arbitraires -> nc_ratio > 0.05 -> jamais dirige vers topo_aware')

lines.append('')
lines.append('Trotter (6 circuits Heisenberg 1D, nc_ratio > 0.05) :')
lines.append('  Delta CX topo_aware = 0.0% (identique baseline)')
lines.append('  auto -> zx_pre (correct)  Verdict : NEUTRE')
lines.append('  NOTE: 1D nearest-neighbor, topo_synth ne change rien')

lines.append('')
lines.append('Auto (dispatch 3 voies) :')
lines.append('  ML      : auto -> zx_pre    OK (nc_ratio > 0.05)')
lines.append('  CT      : auto -> topo_aware BUG (nc_ratio=0 + avg_block_cx>=3)')
lines.append('  QAOA    : auto -> zx_pre    OK (nc_ratio > 0.05)')
lines.append('  Trotter : auto -> zx_pre    OK (nc_ratio > 0.05)')

lines.append('')
lines.append(SEP)
lines.append('  SECTION 4 - Anomalies')
lines.append(SEP)
lines.append('')
lines.append('[BUG CRITIQUE] CT dispatch : auto envoie CT vers topo_aware au lieu de baseline')
lines.append('  Impact : +250.7% CX sur 8 circuits CT testes')
lines.append('  Cause : nc_ratio=0 pour T-gates (angles structures), avg_block_cx>=3 -> topo_aware')
lines.append('  Fix suggere : Augmenter seuil avg_block_cx de 3 a 6+')
lines.append('')
lines.append('Aucune violation de topologie (valid_topology=True partout)')
lines.append('Aucune erreur semantique (semantic_correct=True pour circuits <=8 qubits)')
lines.append('')
lines.append('Cas pathologiques (topo_aware > +20% vs baseline):')
lines.append('  CT : +250% CX -> generalise sur tous les circuits CT')
lines.append('  QAOA (force): +239% CX -> auto evite correctement')
lines.append('  ML : +20.9% CX -> auto evite correctement')

lines.append('')
lines.append(SEP)
lines.append('  SECTION 5 - Bilan global')
lines.append(SEP)
lines.append('')
lines.append('| {:>8} | {:<17} | {:>10} |'.format('Categorie', 'Meilleur pipeline', 'Delta CX %'))
lines.append('|' + '-'*10 + '|' + '-'*19 + '|' + '-'*12 + '|')
for cat, best, d in [('ML', 'zx_pre', '-0.5%'), ('CT', 'baseline', '0.0%'),
                      ('QAOA', 'baseline', '0.0%'), ('Trotter', 'baseline', '0.0%')]:
    lines.append('| {:>8} | {:<17} | {:>10} |'.format(cat, best, d))

lines.append('')
lines.append('Le dispatch auto est-il correct sur 100% des circuits ? NON')
lines.append('  CT: auto->topo_aware est incorrect (BUG CRITIQUE, +250% CX)')
lines.append('')
lines.append('Verdict final : AJUSTER les seuils')
lines.append('  - BUG: dispatch CT->topo_aware genere 3x plus de CX que baseline')
lines.append('  - topo_synth beneficie uniquement aux QAOA a angles structures (multiples de pi/2^k)')
lines.append('    absents des benchmarks reels')
lines.append('  - Recommandation: augmenter seuil avg_block_cx de 3 a 6+,')
lines.append('    ou ajouter une condition nc_ratio < 0.001 (circuits purement structures)')
lines.append('  - ML->zx_pre: correct. QAOA->zx_pre: correct. Trotter->zx_pre: correct.')
lines.append(SEP)

summary = '\n'.join(lines)
print(summary)

Path('results/benchmark_topo_aware_summary.txt').write_text(summary, encoding='utf-8')
print('\n[Summary saved]')
