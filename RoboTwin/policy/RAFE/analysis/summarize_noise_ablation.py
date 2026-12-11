#!/usr/bin/env python3
"""Summarize the first 80 PPO iterations without mixing evaluation cohorts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


OUTPUT_ROOT = Path('/media/Elements1/ljj/ManiFlow/outputs')
POLICY_ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUN = OUTPUT_ROOT / 'place_empty_cup-maniflow_pointcloud_policy_robotwin2-0428_seed0'
BASELINES = {
    'unseen': BASELINE_RUN / 'unseen_expert_evaluations/0428_20261113_154835/eval_results/epoch_500/_scene_selection.json',
    'legacy': BASELINE_RUN / 'eval_results/epoch_500/_scene_selection.json',
}
RUNS = [
    ('Fixed schedule', 'None', 'place_empty_cup-reinflow_rl_pointcloud_robotwin2-fixed_sigma_seed0'),
    ('MLP', 'PPO', 'place_empty_cup-reinflow_rl_pointcloud_robotwin2-ablation-mlp-ppo_seed0'),
    ('TCN', 'PPO', 'place_empty_cup-reinflow_rl_pointcloud_robotwin2-ablation-tcn-ppo_seed0'),
    ('MLP', 'Expert NLL', 'place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-ablation-mlp-nll_seed0'),
    ('TCN (RAFE)', 'Expert NLL', 'place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0'),
]


def read_report(path):
    report = json.loads(path.read_text())
    seeds = report['selected_seeds']
    count = report['completed_episodes']
    if (report['status'] != 'complete' or count != 100 or len(seeds) != count
            or len(set(seeds)) != count or report['scene_selection'] != 'expert'):
        raise ValueError(f'Incomplete or inconsistent expert report: {path}')
    return {
        'epoch': 0, 'global_step': 0,
        'sr': report['successes'] / count,
        'successes': report['successes'], 'episodes': count,
        'seeds': seeds, 'report': str(path),
    }


def seed_hash(seeds):
    return hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()


def integrate(points, axis):
    return sum((b[axis] - a[axis]) * (a['sr'] + b['sr']) / 2
               for a, b in zip(points, points[1:]))


def read_run(run, max_epoch):
    by_epoch = {}
    metrics = run / 'metrics.jsonl'
    if not metrics.is_file():
        return []
    for line_number, line in enumerate(metrics.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f'Malformed metrics at {metrics}:{line_number}') from error
        epoch = int(row.get('itr', -1)) + 1
        if 'eval/exported_actor_success_rate' not in row or not 0 < epoch <= max_epoch:
            continue
        path = run / f'eval_results/epoch_{epoch}/_scene_selection.json'
        point = read_report(path)
        point.update(epoch=epoch, global_step=int(row['global_step']))
        if abs(point['sr'] - row['eval/exported_actor_success_rate']) > 1e-12:
            raise ValueError(f'Metrics/report success rate mismatch: {path}')
        if epoch in by_epoch and point != by_epoch[epoch]:
            raise ValueError(f'Conflicting duplicate evaluation at epoch {epoch}: {run}')
        by_epoch[epoch] = point
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-epoch', type=int, default=80)
    parser.add_argument('--output-dir', type=Path, default=POLICY_ROOT / 'analysis/noise_ablation_80')
    parser.add_argument('--include-historical-rafe', action='store_true',
                        help='Include historical RAFE numbers with an explicit cohort-mismatch label')
    args = parser.parse_args()
    if args.max_epoch < 20 or args.max_epoch % 20:
        parser.error('--max-epoch must be a positive multiple of 20')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baselines = {name: read_report(path) for name, path in BASELINES.items()}
    bank_path = OUTPUT_ROOT / 'eval_scene_seeds.json'
    bank = json.loads(bank_path.read_text())
    cohort_key = 'place_empty_cup/demo_messy_ur5/expert'
    target_seeds = [entry['seed'] for entry in bank['cohorts'][cohort_key]['scenes'][:100]]
    if target_seeds != baselines['unseen']['seeds']:
        raise ValueError('The current bank prefix no longer matches the unseen baseline evaluation')
    summaries, trajectories = [], []
    expected_epochs = list(range(20, args.max_epoch + 1, 20))
    for head, learning, name in RUNS:
        points = read_run(OUTPUT_ROOT / name, args.max_epoch)
        item = dict(head=head, scale_learning=learning, run=str(OUTPUT_ROOT / name),
                    status='pending', sr_at_cutoff=None, normalized_aulc=None,
                    historical_sr_at_cutoff=None, historical_normalized_aulc=None,
                    best_observed_sr=None, best_observed_epoch=None,
                    evaluated_epochs=[point['epoch'] for point in points])
        if points:
            seeds = points[0]['seeds']
            if any(point['seeds'] != seeds for point in points):
                raise ValueError(f'The evaluation cohort changed within this run: {name}')
            cohort = next((key for key, value in baselines.items() if seeds == value['seeds']), None)
            if cohort is None:
                raise ValueError(f'No matching step-zero baseline for cohort in {name}')
            item['cohort'] = cohort
            item['seed_sha256'] = seed_hash(seeds)
            best = max(points, key=lambda point: point['sr'])
            item.update(best_observed_sr=best['sr'], best_observed_epoch=best['epoch'])
            points = [baselines[cohort], *points]
            for point in points:
                trajectories.append(dict(head=head, scale_learning=learning, cohort=cohort,
                    **{key: value for key, value in point.items() if key != 'seeds'}))
            if item['evaluated_epochs'] == expected_epochs:
                aulc = round(integrate(points, 'epoch') / args.max_epoch, 12)
                item['raw_area_sr_times_epoch'] = round(integrate(points, 'epoch'), 12)
                item['normalized_aulc_env_steps_to_own_cutoff'] = integrate(points, 'global_step') / points[-1]['global_step']
                if cohort == 'unseen':
                    item.update(status='complete', sr_at_cutoff=points[-1]['sr'], normalized_aulc=aulc)
                else:
                    item.update(status='cohort_mismatch', historical_sr_at_cutoff=points[-1]['sr'],
                                historical_normalized_aulc=aulc)
                    if args.include_historical_rafe and head == 'TCN (RAFE)':
                        item.update(sr_at_cutoff=points[-1]['sr'], normalized_aulc=aulc)
        summaries.append(item)
    rafe_extra_path = OUTPUT_ROOT / RUNS[-1][2] / 'unseen_expert_evaluations/best_20261113_145236/eval_results/epoch_40/_scene_selection.json'
    rafe_extra = read_report(rafe_extra_path)
    if rafe_extra['seeds'] != target_seeds:
        raise ValueError('RAFE best-model supplementary evaluation uses a different cohort')
    rafe_extra.update(epoch=40, checkpoint='best.ckpt', checkpoint_selected_on='legacy expert validation cohort')
    result = dict(max_epoch=args.max_epoch, training_seed=0,
        protocol=dict(sr='Evaluation SR at exactly max_epoch; not best checkpoint SR',
                      aulc='Trapezoidal integral over PPO iterations, divided by max_epoch; SR in [0,1]',
                      include_historical_rafe=args.include_historical_rafe,
                      knots=[0, *expected_epochs], target_seed_bank=str(bank_path),
                      target_cohort=cohort_key, target_seed_sha256=seed_hash(target_seeds)),
        baselines=baselines, experiments=summaries, trajectories=trajectories,
        rafe_supplementary_unseen_best=rafe_extra)
    (args.output_dir / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    columns = ['head', 'scale_learning', 'status', 'cohort', 'sr_at_cutoff', 'normalized_aulc',
               'historical_sr_at_cutoff', 'historical_normalized_aulc',
               'best_observed_sr', 'best_observed_epoch', 'run']
    with (args.output_dir / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summaries)
    with (args.output_dir / 'learning_curves.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['head', 'scale_learning', 'cohort', 'epoch',
            'global_step', 'sr', 'successes', 'episodes', 'report'])
        writer.writeheader()
        writer.writerows(trajectories)
    lines = [f'# Noise ablation: first {args.max_epoch} PPO iterations', '',
             'SR is the evaluation at the cutoff iteration. AULC is normalized to [0,1].',
             'AULC = trapezoidal integral of SR over iterations 0..cutoff / cutoff.',
             ('Historical RAFE results use a different cohort and are explicitly marked (*).'
              if args.include_historical_rafe else
              'Only evaluations on the same 100 unseen expert scenes populate the main table.'), '',
             '| Head | Scale learning | SR (%) | AULC | Status |',
             '|---|---|---:|---:|---|']
    for item in summaries:
        sr = f"{100 * item['sr_at_cutoff']:.2f}" if item['sr_at_cutoff'] is not None else '—'
        area = f"{item['normalized_aulc']:.5f}" if item['normalized_aulc'] is not None else '—'
        if item['status'] == 'cohort_mismatch' and item['sr_at_cutoff'] is not None:
            sr += '*'
            area += '*'
        lines.append(f"| {item['head']} | {item['scale_learning']} | {sr} | {area} | {item['status']} |")
    rafe = summaries[-1]
    lines.extend(['', '## Historical RAFE1112 results (different expert cohort)', '',
        f"SR at cutoff: {rafe['historical_sr_at_cutoff']}; normalized AULC: {rafe['historical_normalized_aulc']}.",
        'These historical numbers must not be treated as a matched-cohort ablation comparison.',
        f"The available RAFE best checkpoint is iteration 40 and scores {rafe_extra['sr']:.2%} on the unseen cohort.",
        f'That single evaluation cannot determine SR at iteration {args.max_epoch} or AULC over iterations 0..{args.max_epoch} on the unseen cohort.', '',
        '## Baselines and evaluation points', '',
        f"Unseen baseline at iteration 0: {baselines['unseen']['sr']:.2%} (77/100).",
        f"Legacy baseline at iteration 0: {baselines['legacy']['sr']:.2%} (78/100).", '',
        '| Head | Scale learning | Cohort | Iteration | Environment steps | SR (%) |',
        '|---|---|---|---:|---:|---:|'])
    for point in trajectories:
        lines.append(f"| {point['head']} | {point['scale_learning']} | {point['cohort']} | {point['epoch']} | {point['global_step']} | {100 * point['sr']:.2f} |")
    (args.output_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'summary': str(args.output_dir / 'summary.md'), 'experiments': summaries}, indent=2))


if __name__ == '__main__':
    main()
