#!/usr/bin/env python3
"""Export paper figures from the audited noise-ablation learning curves."""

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
DEFAULT_INPUT = POLICY_ROOT / 'analysis/noise_ablation_80/learning_curves.csv'
STYLES = [
    ('Fixed schedule', 'None', 'Fixed schedule', '#707070', 'D', '-'),
    ('MLP', 'PPO', 'MLP + PPO', '#0072BD', 's', '--'),
    ('TCN', 'PPO', 'TCN + PPO', '#7E2F8E', 'v', '-.'),
    ('MLP', 'Expert NLL', 'MLP + NLL', '#00A878', '^', ':'),
    ('TCN (RAFE)', 'Expert NLL', 'RAFE', '#E66100', 'o', '-'),
]
LABEL_OFFSETS = {
    ('Fixed schedule', 'None'): {20: -12, 40: 8, 60: -12, 80: 8},
    ('MLP', 'PPO'): {20: -6, 40: 8, 60: -12, 80: 8},
    ('TCN', 'PPO'): {20: 8, 40: 8, 60: 8, 80: 8},
    ('MLP', 'Expert NLL'): {20: 8, 40: 8, 60: 8, 80: -12},
    ('TCN (RAFE)', 'Expert NLL'): {20: 8, 40: 8, 60: 8, 80: 8},
}


def load_curves(path):
    curves = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['head'], row['scale_learning'])
            curves.setdefault(key, []).append(dict(
                epoch=int(row['epoch']), sr=float(row['sr']),
                cohort=row['cohort'], episodes=int(row['episodes']),
            ))
    for head, learning, *_ in STYLES:
        points = curves[(head, learning)]
        points.sort(key=lambda point: point['epoch'])
        if ([point['epoch'] for point in points] != [0, 20, 40, 60, 80]
                or len({point['cohort'] for point in points}) != 1
                or any(not 0 <= point['sr'] <= 1 or point['episodes'] != 100 for point in points)):
            raise ValueError(f'Incomplete or inconsistent learning curve: {head}, {learning}')
    return curves


def draw(curves, output_dir, same_cohort, point_labels=False):
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 9,
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.linewidth': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
    })
    # Match the supplied 492x336 reference aspect ratio and compact axes layout.
    fig, ax = plt.subplots(figsize=(4.10, 2.80), dpi=120)
    fig.subplots_adjust(left=0.155, right=0.94, bottom=0.22, top=0.955)
    plotted = []
    for head, learning, label, color, marker, linestyle in STYLES:
        points = [point for point in curves[(head, learning)] if point['epoch'] >= 20]
        historical = points[0]['cohort'] != 'unseen'
        if same_cohort and historical:
            continue
        ax.plot(
            [point['epoch'] for point in points],
            [100 * point['sr'] for point in points],
            label=label + ('*' if historical else ''), color=color,
            linewidth=1.8, linestyle=linestyle,
            marker=marker, markersize=4.6, markerfacecolor=color,
            markeredgecolor=color, markeredgewidth=0.5, zorder=3,
        )
        if point_labels:
            for point in points:
                ax.annotate(f"{100 * point['sr']:.0f}%",
                            (point['epoch'], 100 * point['sr']),
                            xytext=(0, LABEL_OFFSETS[(head, learning)][point['epoch']]),
                            textcoords='offset points', ha='center', va='center',
                            fontsize=8.2, color=color, zorder=4)
        plotted.append(dict(head=head, scale_learning=learning,
                            cohort=points[0]['cohort'], points=points))
    ax.set_xlabel('Reported training round', labelpad=4,
                  fontfamily='Times New Roman', fontsize=10.5)
    ax.set_ylabel('Success rate (%)', labelpad=4, fontsize=10)
    ax.set_xlim(16, 84)
    ax.set_ylim(60, 90)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_yticks([60, 65, 70, 75, 80, 85, 90])
    ax.grid(axis='y', color='#EEEEEE', linewidth=0.4, alpha=0.8, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', direction='out', length=4, width=0.8)
    handles, labels = ax.get_legend_handles_labels()
    if not same_cohort:
        handles, labels = [handles[-1], *handles[:-1]], [labels[-1], *labels[:-1]]
    columns = 2 if same_cohort else 3
    rows = (len(handles) + columns - 1) // columns
    legend_order = [row * columns + column for column in range(columns)
                    for row in range(rows) if row * columns + column < len(handles)]
    ax.legend([handles[index] for index in legend_order],
              [labels[index] for index in legend_order],
              loc='lower left', bbox_to_anchor=(0.005, 0.025),
              ncol=columns, frameon=False, fontsize=7.7, handlelength=1.55,
              columnspacing=0.85, handletextpad=0.35, labelspacing=0.65,
              borderaxespad=0)
    historical = any(item['cohort'] != 'unseen' for item in plotted)
    note = ('*RAFE1112: different expert-scene cohort.' if historical else
            'All variants: the same 100 unseen expert scenes.')
    fig.text(0.155, 0.012, note, ha='left', va='bottom', fontsize=6.4, color='#555555')
    stem = 'noise_ablation_80_same_cohort' if same_cohort else 'noise_ablation_80'
    metadata = dict(Title='Noise-scale ablations over 80 PPO iterations',
                    Subject='Single training seed; 100 expert scenes per evaluation. ' + note)
    fig.savefig(output_dir / f'{stem}.pdf', metadata=metadata)
    fig.savefig(output_dir / f'{stem}.svg', metadata={'Description': metadata['Subject']})
    fig.savefig(output_dir / f'{stem}.png', dpi=600,
                metadata={'Description': metadata['Subject']})
    plt.close(fig)
    return dict(stem=stem, historical_reference=historical, curves=plotted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=POLICY_ROOT / 'analysis/noise_ablation_80/figures')
    parser.add_argument('--point-labels', action='store_true',
                        help='Show success percentages beside the evaluation points')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curves = load_curves(args.input)
    figures = [draw(curves, args.output_dir, same_cohort=False, point_labels=args.point_labels),
               draw(curves, args.output_dir, same_cohort=True, point_labels=args.point_labels)]
    full_caption = (
        'Success-rate learning curves for noise-scale ablations over the first 80 PPO iterations. '
        'Each point reports 100 evaluation episodes from one training seed. '
        'The four ablations use the same unseen expert scenes. '
        'Only the reported evaluations at rounds 20, 40, 60, and 80 are shown. '
        'The orange RAFE1112 curve (marked with an asterisk) is a historical reference evaluated on a different expert-scene cohort.'
    )
    matched_caption = (
        'Success-rate learning curves for four noise-scale ablations over the first 80 PPO iterations. '
        'All variants are evaluated on the same 100 unseen expert scenes using one training seed.'
        ' Points show the reported evaluations at rounds 20, 40, 60, and 80.'
    )
    (args.output_dir / 'captions.md').write_text(
        '# Figure captions\n\n## Five curves, including historical RAFE\n\n'
        + full_caption + '\n\n## Four ablations on the same cohort\n\n'
        + matched_caption + '\n\n'
        + 'The curves connect the recorded checkpoints directly. No across-seed uncertainty is available. '
        + 'The displayed y-axis range is 60–90%.\n', encoding='utf-8')
    for record, caption in zip(figures, [full_caption, matched_caption]):
        tex = (
            '\\begin{figure}[t]\n'
            '  \\centering\n'
            f"  \\includegraphics[width=\\columnwidth]{{{record['stem']}.pdf}}\n"
            f'  \\caption{{{caption}}}\n'
            f"  \\label{{fig:{record['stem']}}}\n"
            '\\end{figure}\n'
        )
        (args.output_dir / f"{record['stem']}.tex").write_text(tex, encoding='utf-8')
    (args.output_dir / 'figure_data.json').write_text(json.dumps(dict(
        source_csv=str(args.input.resolve()),
        protocol='SR in percent versus reported training rounds; seed 0; 100 evaluation episodes per point',
        source_epochs=[0, 20, 40, 60, 80], displayed_epochs=[20, 40, 60, 80],
        displayed_y_range=[60, 90], point_labels=args.point_labels, figures=figures,
    ), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output_dir': str(args.output_dir.resolve()),
                      'files': sorted(path.name for path in args.output_dir.iterdir())}, indent=2))


if __name__ == '__main__':
    main()
