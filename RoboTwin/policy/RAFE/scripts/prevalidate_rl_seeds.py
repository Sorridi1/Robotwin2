#!/usr/bin/env python3
"""Prevalidate scene seeds with cheap checks or a legacy expert; no actor is loaded."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, islice
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT / "ManiFlow"))
sys.path.append(str(POLICY_ROOT.parents[1]))

import hydra
from omegaconf import OmegaConf

from script.eval_seed_bank import SharedTrainingSeedBank


def _init_worker(config, devices):
    global _worker_env
    if devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices.get()
    import torch
    torch.set_num_threads(1)
    _worker_env = hydra.utils.instantiate(config)


def _validate_worker(seed):
    valid, _ = _worker_env.validate_seed(seed)
    return seed, valid


def _training_pool(env, cfg, args, start):
    bank = SharedTrainingSeedBank(args.training_bank, cfg.task_name, cfg.task_config)
    current = bank.load_pool()
    accepted = [] if current is None else current["seeds"].copy()
    if current is not None and current["scene_fingerprint"] != env.scene_fingerprint:
        raise ValueError(f"Existing {bank.key} pool uses a different expert environment")
    if len(accepted) >= args.accepted_count:
        print(f"{bank.key} already has {len(accepted)} expert seeds in {bank.path}", flush=True)
        return
    saved_candidates = json.loads(args.candidate_file.read_text()) if args.candidate_file else []
    if (not isinstance(saved_candidates, list)
            or any(type(seed) is not int or seed < 0 for seed in saved_candidates)):
        raise ValueError("--candidate-file must contain a JSON list of nonnegative integer seeds")
    random.Random(args.training_seed).shuffle(saved_candidates)
    excluded = bank.evaluation_seeds().union(accepted)
    candidates = iter(seed for seed in dict.fromkeys(chain(saved_candidates, range(start, start + args.count)))
                      if seed not in excluded)
    checked = 0

    def collect(results):
        nonlocal checked
        for seed, valid in results:
            checked += 1
            if valid:
                accepted.append(seed)
            if checked % 20 == 0 or len(accepted) == args.accepted_count:
                print(f"{bank.key}: {len(accepted)}/{args.accepted_count} accepted, "
                      f"{checked} checked (last seed {seed})", flush=True)
            if len(accepted) == args.accepted_count:
                return True
        return False

    if args.workers > 1:
        config = OmegaConf.to_container(cfg.rl.env, resolve=True)
        context = mp.get_context("spawn")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        devices = context.Queue() if len(visible) > 1 else None
        try:
            if devices is not None:
                for index in range(args.workers):
                    devices.put(visible[index % len(visible)])
            with ProcessPoolExecutor(args.workers, mp_context=context, initializer=_init_worker,
                                     initargs=(config, devices)) as executor:
                while batch := list(islice(candidates, args.workers * 4)):
                    if collect(executor.map(_validate_worker, batch)):
                        break
        finally:
            if devices is not None:
                devices.close()
    else:
        collect((seed, env.validate_seed(seed)[0]) for seed in candidates)
    if len(accepted) < args.accepted_count:
        raise RuntimeError(f"Only {len(accepted)} of {args.accepted_count} expert seeds found after "
                           f"{checked} checks. Increase --count or supply more candidates.")
    bank.publish_pool(accepted, env.scene_fingerprint)
    print(f"Published {len(accepted)} expert training seeds to {bank.path}#training_cohorts/{bank.key}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", default="place_empty_cup")
    parser.add_argument("--task-config", default="demo_messy_ur5")
    parser.add_argument("--config-name", default="reinflow_rl_pointcloud_robotwin2")
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--count", type=int, default=100, help="Number of candidate seeds, including rejected ones")
    parser.add_argument("--start-seed", type=int)
    parser.add_argument("--cache-dir")
    parser.add_argument("--mode", choices=("cheap", "expert"), default="cheap")
    parser.add_argument("--training-bank", type=Path, help="Publish to the shared seed bank's training_cohorts")
    parser.add_argument("--accepted-count", type=int, help="Number of passing expert seeds to publish")
    parser.add_argument("--candidate-file", type=Path, help="JSON seeds to check before the contiguous fallback range")
    parser.add_argument("--workers", type=int, default=1, help="Parallel simulators for expert training-pool screening")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides; use the same environment options as training")
    args = parser.parse_args()
    if args.count < 1 or args.env_index < 0:
        parser.error("count must be positive and env-index must be nonnegative")
    if (args.workers < 1 or (args.accepted_count is not None and args.accepted_count < 1)
            or (args.training_bank is None) != (args.accepted_count is None)
            or (args.training_bank is not None and args.mode != "expert")
            or (args.training_bank is None and (args.candidate_file or args.workers != 1))):
        parser.error("A training pool needs --mode expert, --training-bank and a positive --accepted-count")
    # The simulator changes cwd on construction.
    if args.training_bank:
        args.training_bank = args.training_bank.resolve()
    if args.candidate_file:
        args.candidate_file = args.candidate_file.resolve()
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    overrides = [
        f"task_name={args.task_name}", f"task_config={args.task_config}",
        f"setting={args.task_config}", f"training.seed={args.training_seed}",
        *args.overrides,
    ]
    if args.cache_dir:
        overrides.append(f"rl.env.expert_seed_cache_dir={args.cache_dir}")
    overrides.extend([f"rl.env.scene_validation.mode={args.mode}", "rl.env.expert_seed_cache_mode=readwrite"])
    with hydra.initialize_config_dir(config_dir=str(POLICY_ROOT / "ManiFlow/maniflow/config"), version_base="1.2"):
        cfg = hydra.compose(config_name=args.config_name, overrides=overrides)
    start = args.start_seed
    if start is None:
        configured_start = cfg.rl.rollout.get("start_seed")
        base_start = int(configured_start) if configured_start is not None else 100000 * (1 + args.training_seed)
        start = base_start + args.env_index * int(cfg.rl.rollout.env_seed_stride)
    env = hydra.utils.instantiate(cfg.rl.env, seed=args.training_seed + args.env_index, start_seed=start)
    valid_count = 0
    try:
        print(f"Validation mode={args.mode}; seed cache: {env.expert_seed_cache.directory}", flush=True)
        if args.training_bank:
            _training_pool(env, cfg, args, start)
            return
        for seed in range(start, start + args.count):
            valid, _ = env.validate_seed(seed)
            valid_count += int(valid)
            print(f"seed={seed} valid={valid} ({seed - start + 1}/{args.count})", flush=True)
        print(f"Completed: valid={valid_count}, rejected={args.count - valid_count}; {env.last_reset_info}")
    finally:
        # Validation already closes each scene, but force a final renderer/cache cleanup.
        env._close_active_env(clear_cache=True)


if __name__ == "__main__":
    main()
