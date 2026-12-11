#!/usr/bin/env python3
"""Plot the user-supplied 20--100-round table with archived RAFE values."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'rafe-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


POLICY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = POLICY_ROOT / 'analysis/noise_ablation_user_table_100'
ROUNDS = [20, 40, 60, 80, 100]
RAFE_RUN = Path('/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0')


def read_table(path, rounds):
    curves = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            values = [float(row[str(epoch)]) for epoch in rounds]
            if any(not 0 <= value <= 100 for value in values):
                raise ValueError(f'Invalid success percentages: {row["series"]}')
            curves[row['series']] = values
    if set(curves) != {'Mlp+null', 'Tcn', 'mlp', '固定噪声', 'RAFE'}:
        raise ValueError('Expected the four user-table rows plus RAFE')
    return curves


def verify_archived_rafe(expected, rounds):
    rows = [json.loads(line) for line in (RAFE_RUN / 'metrics.jsonl').read_text().splitlines()]
    saved = {row['itr'] + 1: row['eval/exported_actor_success_rate']
             for row in rows if 'eval/exported_actor_success_rate' in row}
    reports = []
    for epoch, value in zip(rounds, expected):
        path = RAFE_RUN / f'eval_results/epoch_{epoch}/_scene_selection.json'
        report = json.loads(path.read_text())
        if (report['status'] != 'complete'
                or abs(100 * saved[epoch] - value) > 1e-9
                or abs(100 * report['successes'] / report['completed_episodes'] - value) > 1e-9):
            raise ValueError(f'RAFE archive/table mismatch at round {epoch}')
        reports.append(str(path))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DATA_DIR / 'table.csv')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-round', type=int, choices=ROUNDS, default=80)
    parser.add_argument('--mlp-nll-label', default='MLP + NLL',
                        help='Display label for the row written as Mlp+null in the supplied table')
    args = parser.parse_args()
    rounds = [epoch for epoch in ROUNDS if epoch <= args.max_round]
    if args.output_dir is None:
        args.output_dir = POLICY_ROOT / f'analysis/noise_ablation_user_table_{args.max_round}/figures'
    curves = read_table(args.input, rounds)
    rafe_reports = verify_archived_rafe(curves['RAFE'], rounds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    styles = [
        ('RAFE', 'RAFE', '#E66100', 'o', '-'),
        ('Mlp+null', args.mlp_nll_label, '#00A878', '^', ':'),
        ('Tcn', 'TCN + PPO', '#0072BD', 's', '--'),
        ('mlp', 'MLP + PPO', '#7E2F8E', 'v', '-.'),
        ('固定噪声', 'Fixed noise', '#707070', 'D', '-'),
    ]
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 9, 'axes.linewidth': 0.8,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
    })
    fig, ax = plt.subplots(figsize=(4.10, 2.80), dpi=120)
    fig.subplots_adjust(left=0.155, right=0.94, bottom=0.185, top=0.955)
    for source, label, color, marker, linestyle in styles:
        ax.plot(rounds, curves[source], label=label, color=color,
                linewidth=1.8, linestyle=linestyle, marker=marker,
                markersize=4.6, markerfacecolor=color,
                markeredgecolor=color, markeredgewidth=0.5)
    ax.set_xlabel('Reported training round', labelpad=4,
                  fontfamily='Times New Roman', fontsize=10.5)
    ax.set_ylabel('Success rate (%)', labelpad=4, fontsize=10)
    ax.set_xlim(rounds[0] - 4, rounds[-1] + 4)
    ax.set_ylim(60, 90)
    ax.set_xticks(rounds)
    ax.set_yticks([60, 65, 70, 75, 80, 85, 90])
    ax.grid(axis='y', color='#EEEEEE', linewidth=0.4, alpha=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', direction='out', length=4, width=0.8)
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2]
    ax.legend([handles[index] for index in order], [labels[index] for index in order],
              loc='lower left', bbox_to_anchor=(0.005, 0.025), ncol=3,
              frameon=False, fontsize=7.7, handlelength=1.55,
              columnspacing=0.85, handletextpad=0.35, labelspacing=0.65,
              borderaxespad=0)
    stem = f'noise_ablation_user_table_{args.max_round}'
    provenance = (
        'Four curves follow the user-supplied table and row assignments; '
        'RAFE follows archived RAFE1112 evaluations on its historical expert cohort.'
    )
    fig.savefig(args.output_dir / f'{stem}.pdf', metadata={
        'Title': f'Noise ablations over {args.max_round} training rounds', 'Subject': provenance})
    fig.savefig(args.output_dir / f'{stem}.svg', metadata={'Description': provenance})
    fig.savefig(args.output_dir / f'{stem}.png', dpi=600,
                metadata={'Description': provenance})
    plt.close(fig)
    (args.output_dir / 'figure_data.json').write_text(json.dumps(dict(
        source_table=str(args.input.resolve()), rounds=rounds,
        curves=[dict(source_row=source, label=label, success_rate_percent=curves[source])
                for source, label, *_ in styles],
        rafe_run=str(RAFE_RUN), rafe_reports=rafe_reports,
        provenance=provenance, point_labels=False, footnote=False,
        legend_asterisks=False, displayed_y_range=[60, 90],
    ), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.output_dir / f'{stem}.tex').write_text(
        '\\begin{figure}[t]\n  \\centering\n'
        f'  \\includegraphics[width=\\columnwidth]{{{stem}.pdf}}\n'
        f'  \\caption{{Success rates at reported training rounds 20--{args.max_round}. '
        'Four curves follow the supplied ablation table; RAFE uses archived RAFE1112 evaluations.}\n'
        f'  \\label{{fig:{stem}}}\n\\end{{figure}}\n', encoding='utf-8')
    print(json.dumps(dict(output_dir=str(args.output_dir.resolve()),
                          files=sorted(path.name for path in args.output_dir.iterdir())), indent=2))


if __name__ == '__main__':
    main()
