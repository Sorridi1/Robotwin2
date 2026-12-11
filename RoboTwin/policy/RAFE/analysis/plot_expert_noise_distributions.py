#!/usr/bin/env python3
"""Reconstruct conditional Gaussians from real expert data and a trained noise head."""

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile

POLICY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path('/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0/checkpoints/latest_rl.ckpt')
sys.path.insert(0, str(POLICY_ROOT / 'ManiFlow'))
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'rafe-matplotlib'))


def reconstruct(args):
    import dill
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from maniflow.model.rl.ppo_maniflow_pointcloud import compute_expert_interpolation_state
    from maniflow.workspace.train_reinflow_rl_robotwin2_workspace import TrainReinFlowRLRoboTwinWorkspace

    torch.set_num_threads(args.threads)
    print('Loading the saved RAFE actor and noise head on CPU...', flush=True)
    payload = torch.load(str(args.checkpoint), pickle_module=dill, map_location='cpu', mmap=True)
    if payload.get('rafe_resume_version') != 2 or 'noise_optimizer' not in payload:
        raise ValueError('A complete expert-NLL RL checkpoint with noise-head weights is required')
    cfg = copy.deepcopy(payload['cfg'])
    cfg.training.device = 'cpu'
    cfg.rl.actor.actor_old_device = 'cpu'
    cfg.rl.ppo.use_amp = False
    cfg.logging.mode = 'disabled'
    if not cfg.rl.actor.zero_init_noise_output:
        raise ValueError('The initial zero-residual distribution must be defined by the saved configuration')
    with tempfile.TemporaryDirectory(prefix='rafe-density-reconstruction-') as temporary:
        workspace = TrainReinFlowRLRoboTwinWorkspace(cfg, output_dir=temporary)
        # Restore inference weights only. CUDA generator states are not converted
        # into CPU RNG states; a separately recorded CPU latent seed is used below.
        workspace.ppo_actor.load_state_dict(payload['ppo_actor'], strict=True)
        actor = workspace.ppo_actor
        actor.eval()
        actor.requires_grad_(False)
        iterator = workspace.expert_data
        dataset = iterator.dataset
        permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(iterator.seed)).tolist()
        batch_indices = permutation[:iterator.batch_size]
        batch = next(iterator)
        step = args.flow_step
        if not 0 <= step < actor.inference_steps:
            raise ValueError('flow-step must be on the saved inference grid')
        if step < actor.learn_explore_noise_from:
            raise ValueError('The selected step is outside the trainable noise-head range')
        print(f'Encoding a real expert batch: B={len(batch_indices)}, Flow step={step}...', flush=True)
        with torch.no_grad():
            action = actor.base_actor.normalizer['action'].normalize(batch['action']).to('cpu').detach()
            generator = torch.Generator(device='cpu').manual_seed(args.seed)
            x0 = torch.randn(action.shape, generator=generator, dtype=action.dtype)
            t = torch.full((action.shape[0],), step / actor.inference_steps, dtype=action.dtype)
            xt = compute_expert_interpolation_state(x0, action, t)
            target = compute_expert_interpolation_state(x0, action, t + 1 / actor.inference_steps)
            vis_cond, cond_emb = actor._encode_obs(batch['obs'])
            mean, sigma_after, _ = actor.gaussian_transition(
                xt, step, vis_cond, cond_emb, learn_exploration_noise=False, detach_mean=True)
            sigma_before = actor.compute_base_sigma(t, xt, step=step).clamp(
                min=max(actor.sigma_min, actor.min_sampling_denoising_std),
                max=max(actor.sigma_max, actor.min_sampling_denoising_std))
        arrays = dict(mean=mean.numpy(), target=target.numpy(),
                      sigma_before=sigma_before.numpy(), sigma_after=sigma_after.numpy(),
                      x0=x0.numpy(), xt=xt.numpy(), expert_action_normalized=action.numpy(),
                      expert_action_raw=batch['action'].numpy(),
                      obs_point_cloud=batch['obs']['point_cloud'].numpy(),
                      obs_agent_pos=batch['obs']['agent_pos'].numpy())
        valid = np.zeros(mean.shape, dtype=bool)
        windows = []
        for batch_index, dataset_index in enumerate(batch_indices):
            window = [int(value) for value in dataset.sampler.indices[dataset_index]]
            windows.append(window)
            valid[batch_index, window[2]:window[3], :] = True
        residual = arrays['target'].astype(np.float64) - arrays['mean'].astype(np.float64)
        log_before = -.5 * (residual / arrays['sigma_before'])**2 - np.log(arrays['sigma_before']) - .5 * math.log(2 * math.pi)
        log_after = -.5 * (residual / arrays['sigma_after'])**2 - np.log(arrays['sigma_after']) - .5 * math.log(2 * math.pi)
        gains = log_after - log_before
        candidates = np.flatnonzero(valid.ravel())
        ranking = np.argsort(gains.ravel()[candidates], kind='stable')
        chosen = int(candidates[ranking[len(ranking) // 2]])
        b, h, d = [int(index) for index in np.unravel_index(chosen, mean.shape)]
        frame = windows[b][0] + h - windows[b][2]
        ends = np.asarray(dataset.replay_buffer.episode_ends)
        episode = int(np.searchsorted(ends, frame, side='right'))
        episode_start = int(ends[episode - 1]) if episode else 0
        selection = dict(
            rule='Median log-likelihood change across all non-padding scalar targets at the preselected Flow step; no sign filtering or maximum-gain selection',
            candidate_count=int(valid.sum()), batch_index=b, horizon_index=h, action_dimension=d,
            dataset_window_index=batch_indices[b], replay_frame_index=frame,
            expert_episode_index=episode, expert_frame_within_episode=frame - episode_start,
            mean=float(mean[b, h, d]), expert_target=float(target[b, h, d]),
            sigma_before=float(sigma_before[b, h, d]), sigma_after=float(sigma_after[b, h, d]),
            log_density_before=float(log_before[b, h, d]), log_density_after=float(log_after[b, h, d]),
            density_before=float(np.exp(log_before[b, h, d])), density_after=float(np.exp(log_after[b, h, d])),
            log_density_change=float(gains[b, h, d]),
        )
        summary = dict(
            checkpoint=str(args.checkpoint.resolve()), checkpoint_iteration=int(payload['itr']),
            noise_optimizer_steps=int(payload['noise_update_steps']),
            expert_dataset=iterator.signature['path'], dataset_windows=len(dataset),
            batch_size=len(batch_indices), dataset_batch_seed=iterator.seed,
            dataset_window_indices=batch_indices, latent_seed=args.seed,
            flow_step_zero_based=step, total_flow_steps=actor.inference_steps,
            flow_time=step / actor.inference_steps,
            transition_dt=1 / actor.inference_steps, action_shape=list(action.shape),
            comparison='Same frozen checkpoint actor, observations, expert actions and latent X0; zero-residual initial schedule versus trained noise head',
            reconstruction='Reconstructed expert interpolation transitions; not archived per-sample historical rollout densities',
            selection=selection,
            batch_statistics=dict(mean_nll_before=float(-log_before[valid].mean()),
                                  mean_nll_after=float(-log_after[valid].mean()),
                                  median_log_density_change=float(np.median(gains[valid])),
                                  fraction_with_higher_density=float((gains[valid] > 0).mean())),
            actor_noise_config=OmegaConf.to_container(cfg.rl.actor, resolve=True),
        )
        np.savez_compressed(args.output_dir / 'reconstructed_batch.npz', valid_nonpadding=valid,
                            log_density_before=log_before, log_density_after=log_after, **arrays)
        (args.output_dir / 'provenance.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(dict(selection=selection, batch_statistics=summary['batch_statistics']), indent=2), flush=True)


def density(x, mu, sigma):
    import numpy as np
    return np.exp(-.5 * ((x - mu) / sigma)**2) / (sigma * math.sqrt(2 * math.pi))


def plot(args):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    report = json.loads((args.output_dir / 'provenance.json').read_text())
    selected = report['selection']
    mu, target = selected['mean'], selected['expert_target']
    before, after = selected['sigma_before'], selected['sigma_after']
    radius = max(3.5 * max(before, after), 1.35 * abs(target - mu))
    x = np.linspace(mu - radius, mu + radius, 1601)
    y_before, y_after = density(x, mu, before), density(x, mu, after)
    ymax = max(y_before.max(), y_after.max()) * 1.40
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })
    for phase, sigma, color, curve in [
        ('before', before, '#91A3B4', y_before),
        ('after', after, '#C99249', y_after),
    ]:
        fig, ax = plt.subplots(figsize=(3.20, 1.95), dpi=150)
        fig.subplots_adjust(left=.16, right=.94, bottom=.20, top=.82)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(-ymax * .05, ymax)
        ax.set_axis_off()
        if phase == 'after':
            ax.plot(x, y_before, color='#A6B6C8', linestyle=(0, (3, 2.5)), linewidth=1.0, zorder=1)
        ax.plot(x, curve, color=color, linewidth=1.45, zorder=2)
        ax.annotate('', xy=(x[-1], 0), xytext=(x[0], 0),
                    arrowprops=dict(arrowstyle='-|>', color='#7C8790', lw=.75, mutation_scale=8))
        ax.annotate('', xy=(x[0], ymax * .98), xytext=(x[0], 0),
                    arrowprops=dict(arrowstyle='-|>', color='#7C8790', lw=.75, mutation_scale=8))
        ax.plot([mu, mu], [0, density(mu, mu, sigma)], color='#858B92', linewidth=.65,
                linestyle=(0, (3, 3)), zorder=1)
        dot_y = density(target, mu, sigma)
        ax.plot(target, dot_y, 'o', color='#A58BB9', markersize=4.6, zorder=4)
        label = 'Expert target'
        if phase == 'after' and selected['log_density_change'] > 0:
            label = 'Higher\nlikelihood'
        ax.annotate(label, xy=(target, dot_y), xycoords='data',
                    xytext=(.72, .85), textcoords='axes fraction',
                    ha='left', va='top', fontsize=8.2, color='#9476AC',
                    arrowprops=dict(arrowstyle='->', color='#A58BB9', lw=.7,
                                    shrinkA=3, shrinkB=4, connectionstyle='arc3,rad=.05'))
        ax.text(.025, 1.015, phase.title(), transform=ax.transAxes, fontsize=11,
                fontweight='bold', ha='left', va='bottom', color='#24313E')
        ax.text(-.025, .98, r'$p(x)$', transform=ax.transAxes, fontsize=12,
                ha='right', va='center', color='#39454F')
        ax.text(mu, -ymax * .09, r'$\mu$', ha='center', va='top', fontsize=12,
                color='#39454F', clip_on=False)
        ax.text(x[-1], -ymax * .06, r'$x$', ha='left', va='top', fontsize=12,
                color='#39454F', clip_on=False)
        for extension in ('png', 'svg', 'pdf'):
            fig.savefig(args.output_dir / f'noise_distribution_{phase}.{extension}',
                        transparent=True, facecolor='none', edgecolor='none', dpi=600)
        plt.close(fig)
    with (args.output_dir / 'density_curves.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['normalized_next_state', 'density_before', 'density_after'])
        writer.writerows(zip(x, y_before, y_after))
    selected_fields = ['mean', 'expert_target', 'sigma_before', 'sigma_after',
                       'density_before', 'density_after', 'log_density_change']
    with (args.output_dir / 'selected_example.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=selected_fields)
        writer.writeheader()
        writer.writerow({field: selected[field] for field in selected_fields})
    (args.output_dir / 'README.md').write_text(
        '# Reconstructed noise-head distributions\n\n'
        'The two transparent panels show a real expert-data scalar Gaussian transition. '
        'Both use the same frozen RAFE1112 actor from iteration '
        f"{report['checkpoint_iteration']}, the same observations, latent state, and expert target. "
        'Before uses the saved zero-residual initialization schedule; After uses the trained noise head. '
        'This isolates the noise-head scale effect. It is a reproducible checkpoint reconstruction, '
        'rather than a saved historical before/after transition pair.\n\n'
        f"The plotted coordinate is the median log-density-change element among {selected['candidate_count']} "
        'non-padding scalar targets in the first deterministic expert batch at Flow step '
        f"{report['flow_step_zero_based']} (zero based). Selection does not filter for improvement. "
        'The same x/y scale is used in both panels; the dashed curve in After is the Before reference.\n\n'
        f"- Mean: {mu:.9g}\n- Expert target: {target:.9g}\n"
        f"- Before sigma: {before:.9g}\n- After sigma: {after:.9g}\n"
        f"- Density at expert target, Before: {selected['density_before']:.9g}\n"
        f"- Density at expert target, After: {selected['density_after']:.9g}\n\n"
        'Full tensors are in reconstructed_batch.npz; selection, seeds, dataset locations and model '
        'configuration are in provenance.json. These assets concern actual checkpoint distributions '
        'and do not use the user-edited ablation table.\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=POLICY_ROOT / 'analysis/expert_noise_distributions')
    parser.add_argument('--seed', type=int, default=20261117)
    parser.add_argument('--flow-step', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        reconstruct(args)
    plot(args)
    print(f'TRANSPARENT_DISTRIBUTIONS_READY: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
