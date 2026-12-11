#!/usr/bin/env python3
"""Evaluate both best checkpoints on one expert-only, independent scene cohort."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


POLICY_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = POLICY_ROOT.parents[1]
OUTPUT_ROOT = Path("/media/Elements1/ljj/ManiFlow/outputs")
TASK = "place_empty_cup"
TASK_CONFIG = "demo_messy_ur5"
COHORT_KEY = f"{TASK}/{TASK_CONFIG}/expert"
DEFAULT_RAFE_RUN = OUTPUT_ROOT / "place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0"
DEFAULT_FPOPP_RUN = OUTPUT_ROOT / "place_empty_cup-fpopp-0428_tuned_clipped_1104_seed0"
DEMO_SEEDS = Path("/media/Elements1/ljj/ManiFlow/data/dataset/place_empty_cup/demo_messy_ur5/seed.txt")


def audit_cohort(rafe_run, fpopp_run, seed_bank, start_seed, episodes, max_seed_tries):
    """Bound the entire search below both RL training streams and above BC seeds."""
    rafe_cfg = yaml.safe_load((rafe_run / ".hydra/config.yaml").read_text())
    fpopp_cfg = yaml.safe_load((fpopp_run / ".hydra/config.yaml").read_text())
    training_min = min(100000 * (1 + int(rafe_cfg["training"]["seed"])),
                       100000 * (1 + int(fpopp_cfg["seed"])))
    demo_seeds = {int(value) for value in DEMO_SEEDS.read_text().split()}
    search_stop = start_seed + max_seed_tries
    if not 1 <= episodes <= max_seed_tries:
        raise ValueError("episodes must be positive and at most max-seed-tries")
    if start_seed <= max(demo_seeds) or search_stop > training_min:
        raise ValueError(f"Search must stay above BC seed {max(demo_seeds)} and below RL seed {training_min}")
    # FPO++ additionally saves its actual accepted training seeds.
    fpopp_training = {int(value) for value in json.loads((fpopp_run / "training_scene_seeds.json").read_text())}
    if any(start_seed <= seed < start_seed + max_seed_tries for seed in fpopp_training):
        raise ValueError("Search interval overlaps recorded FPO++ training scenes")
    for run in (rafe_run, fpopp_run):
        if not (run / "checkpoints/best.ckpt").is_file():
            raise FileNotFoundError(f"Missing best checkpoint: {run}")
    if not seed_bank.is_file():
        raise FileNotFoundError(f"Use the existing shared seed bank: {seed_bank}")
    state = json.loads(seed_bank.read_text())
    if state.get("version") != 1 or not isinstance(state.get("cohorts"), dict):
        raise ValueError("Invalid shared scene bank")
    cohort = state["cohorts"].get(COHORT_KEY)
    if cohort is None:
        raise ValueError(f"Existing expert group not found: {COHORT_KEY}")
    metadata = cohort.get("unseen_prefix", {})
    if metadata and (metadata["start_seed"] != start_seed or metadata["stop_seed"] != training_min):
        raise ValueError("Existing unseen prefix uses a different search range")
    existing_unseen = [entry for entry in cohort["scenes"] if start_seed <= entry["seed"] < training_min]
    candidates = existing_unseen + metadata.get("pending_scenes", [])
    cursor = max(start_seed, int(metadata.get("next_seed", start_seed)),
                 max((entry["seed"] for entry in candidates), default=start_seed - 1) + 1)
    search_stop = cursor + max_seed_tries
    if search_stop > training_min:
        raise ValueError("Extending this cohort could reach RL training seeds; use a smaller search budget")
    for entry in candidates:
        seed = int(entry["seed"])
        if not start_seed <= seed < training_min or seed in demo_seeds or seed in fpopp_training:
            raise ValueError(f"Shared seed {seed} is outside the independent search interval")
    return {"bc_seed_count": len(demo_seeds), "bc_seed_max": max(demo_seeds),
            "rl_training_seed_min": training_min, "search_start": start_seed,
            "search_stop_exclusive": search_stop,
            "fpopp_training_seed_count": len(fpopp_training), "existing_unseen_count": len(existing_unseen)}


def summarize_reports(rafe, fpopp, expected_count):
    for label, report in (("RAFE", rafe), ("FPO++", fpopp)):
        if (report.get("status") != "complete" or report.get("completed_episodes") != expected_count
                or report.get("requested_episodes") != expected_count
                or report.get("scene_selection") != "expert"
                or report.get("task_name") != TASK or report.get("task_config") != TASK_CONFIG):
            raise ValueError(f"{label} report is incomplete or uses a different evaluation protocol")
    if (rafe.get("shared_seed_file") != fpopp.get("shared_seed_file")
            or rafe.get("selected_seeds") != fpopp.get("selected_seeds")):
        raise ValueError("Models did not evaluate the same shared scenes in the same order")
    seeds = rafe["selected_seeds"]
    if len(seeds) != expected_count or len(set(seeds)) != expected_count:
        raise ValueError("Evaluation cohort contains missing or duplicate scenes")
    episodes = []
    for report in (rafe, fpopp):
        records = report["episodes"]
        if ([record["seed"] for record in records] != seeds
                or any(type(record.get("success")) is not bool for record in records)):
            raise ValueError("Per-scene outcomes do not match the completed cohort")
        if sum(record["success"] for record in records) != report["successes"]:
            raise ValueError("Success total does not match per-scene outcomes")
        episodes.append(records)
    groups = {key: [] for key in ("rafe_only", "fpopp_only", "both_success", "both_failure")}
    rows = []
    for left, right in zip(*episodes):
        a, b = left["success"], right["success"]
        category = "both_success" if a and b else "rafe_only" if a else "fpopp_only" if b else "both_failure"
        groups[category].append(left["seed"])
        rows.append({"seed": left["seed"], "rafe_success": a, "fpopp_success": b, "category": category})
    summary = {"episodes": expected_count, "rafe_successes": rafe["successes"],
               "fpopp_successes": fpopp["successes"],
               "rafe_success_rate": rafe["successes"] / expected_count,
               "fpopp_success_rate": fpopp["successes"] / expected_count,
               "rafe_minus_fpopp": (rafe["successes"] - fpopp["successes"]) / expected_count,
               "case_counts": {key: len(value) for key, value in groups.items()},
               "case_seeds": groups}
    return summary, rows


def find_report(output):
    paths = list(output.glob("eval_results/epoch_*/_scene_selection.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one expert report in {output}, got {len(paths)}")
    return paths[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=10000)
    parser.add_argument("--max-seed-tries", type=int, default=10000)
    parser.add_argument("--seed-bank", type=Path,
                        default=OUTPUT_ROOT / "eval_scene_seeds.json")
    parser.add_argument("--rafe-run", type=Path, default=DEFAULT_RAFE_RUN)
    parser.add_argument("--fpopp-run", type=Path, default=DEFAULT_FPOPP_RUN)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--collect-only", action="store_true", help="Collect and prepend scenes without evaluating models")
    args = parser.parse_args(argv)
    bank = args.seed_bank.expanduser().resolve()
    rafe_run, fpopp_run = args.rafe_run.expanduser().resolve(), args.fpopp_run.expanduser().resolve()
    audit = audit_cohort(rafe_run, fpopp_run, bank, args.start_seed, args.episodes, args.max_seed_tries)
    output = (args.output_dir or OUTPUT_ROOT /
              f"comparison_rafe_fpopp_best_unseen_{args.start_seed}_{datetime.now():%Y%m%d_%H%M%S}").expanduser().resolve()
    common = ["--task_name", TASK, "--task_config", TASK_CONFIG, "--ckpt_setting", TASK_CONFIG,
              "--seed", "0", "--eval_start_seed", str(args.start_seed),
              "--eval_scene_selection", "expert", "--eval_num_episodes", str(args.episodes),
              "--eval_max_seed_tries", str(args.max_seed_tries), "--eval_scene_seed_file", str(bank)]
    rafe_command = [sys.executable, "script/eval_policy.py", "--config", "policy/RAFE/deploy_policy.yml",
                    "--overrides", "--policy_name", "RAFE", "--config_name", "reinflow_rl_pointcloud_robotwin2_expert_interp",
                    "--alg_name", "reinflow_rl_pointcloud_robotwin2_expert_interp", "--addition_info", "rafe_1112",
                    "--expert_data_num", "50", "--training_seed", "0", "--ckpt_tag", "best",
                    "--eval_output_dir", str(output / "rafe_best"), *common]
    fpopp_command = [sys.executable, "script/eval_policy.py", "--config", "policy/FPOpp/deploy_policy.yml",
                     "--overrides", "--policy_name", "FPOpp", "--checkpoint_path", str(fpopp_run / "checkpoints/best.ckpt"),
                     "--device", "cuda:0", "--eval_allow_training_seed_overlap", "False",
                     "--eval_output_dir", str(output / "fpopp_best"), *common]
    collect_command = [sys.executable, str(Path(__file__).resolve()), "--collect-only", "--gpu", str(args.gpu),
                       "--episodes", str(args.episodes), "--start-seed", str(args.start_seed),
                       "--max-seed-tries", str(args.max_seed_tries), "--seed-bank", str(bank),
                       "--rafe-run", str(rafe_run), "--fpopp-run", str(fpopp_run)]
    plan = {"seed_bank": str(bank), "output_dir": str(output), "episodes": args.episodes,
            "cohort_selection": "expert_success_only_before_policy_execution", "audit": audit,
            "checkpoints": {"rafe": str(rafe_run / "checkpoints/best.ckpt"),
                            "fpopp": str(fpopp_run / "checkpoints/best.ckpt")},
            "commands": {"collect": collect_command, "rafe": rafe_command, "fpopp": fpopp_command}}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    if args.collect_only:
        os.chdir(ROBOTWIN_ROOT)
        os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),
                          VK_ICD_FILENAMES=str(ROBOTWIN_ROOT / "policy/ManiFlow/scripts/nvidia_icd.json"),
                          CUROBO_TORCH_COMPILE="0", CUROBO_TORCH_COMPILE_DISABLE="1")
        sys.path.insert(0, str(POLICY_ROOT))
        from fpopp.runtime import configure_paths
        configure_paths()
        from fpopp.unseen_cohort import collection_task_args, collect_and_prepend
        from script.eval_scene_selection import EvalSceneSelector
        from envs import UnStableError
        import importlib
        task_args = collection_task_args(ROBOTWIN_ROOT, TASK, TASK_CONFIG)
        task = getattr(importlib.import_module(f"envs.{TASK}"), TASK)()
        selector = EvalSceneSelector("expert", task_args, UnStableError)
        seeds = collect_and_prepend(bank, task, selector, args.episodes, args.start_seed,
                                    audit["rl_training_seed_min"], args.max_seed_tries)
        print(json.dumps({"seed_bank": str(bank), "published_prefix": seeds}, indent=2), flush=True)
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    # Separate processes preserve each method's own model import and inference settings.
    for label, command, source in (("collect", collect_command, ROBOTWIN_ROOT / "policy/ManiFlow/ManiFlow"),
                                   ("rafe", rafe_command, ROBOTWIN_ROOT / "policy/RAFE/ManiFlow"),
                                   ("fpopp", fpopp_command, ROBOTWIN_ROOT / "policy/ManiFlow/ManiFlow")):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
                           VK_ICD_FILENAMES=str(ROBOTWIN_ROOT / "policy/ManiFlow/scripts/nvidia_icd.json"),
                           RAFE_RUN_DIR=str(rafe_run), CUROBO_TORCH_COMPILE="0", CUROBO_TORCH_COMPILE_DISABLE="1",
                           TOKENIZERS_PARALLELISM="false")
        environment["PYTHONPATH"] = os.pathsep.join([str(source), str(POLICY_ROOT), str(ROBOTWIN_ROOT)])
        print(f"Evaluating {label}; log: {output / (label + '.log')}", flush=True)
        with (output / f"{label}.log").open("x") as handle:
            subprocess.run(command, cwd=ROBOTWIN_ROOT, env=environment,
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
    rafe_path, fpopp_path = find_report(output / "rafe_best"), find_report(output / "fpopp_best")
    summary, rows = summarize_reports(json.loads(rafe_path.read_text()), json.loads(fpopp_path.read_text()), args.episodes)
    summary.update(seed_bank=str(bank), reports={"rafe": str(rafe_path), "fpopp": str(fpopp_path)})
    (output / "comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (output / "per_seed.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "rafe_success", "fpopp_success", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
