"""Collect expert-success scenes and publish them at the front of an existing cohort."""

import copy
from pathlib import Path

import yaml

from script import eval_seed_bank


def collection_task_args(root, task_name, task_config):
    """Match the public evaluator's task arguments without loading a policy."""
    root = Path(root)
    def read(path):
        return yaml.load(Path(path).read_text(), Loader=yaml.FullLoader)
    args = read(root / "task_config" / f"{task_config}.yml")
    args.update(task_name=task_name, task_config=task_config, ckpt_setting=task_config, policy_name="FPOpp")
    cameras = read(root / "task_config/_camera_config.yml")
    head = cameras[args["camera"]["head_camera_type"]]
    args.update(head_camera_h=head["h"], head_camera_w=head["w"])
    embodiments = read(root / "task_config/_embodiment_config.yml")
    types = args["embodiment"]
    if len(types) not in (1, 3):
        raise ValueError("Expected one embodiment or two embodiments plus distance")
    left = embodiments[types[0]]["file_path"]
    right = embodiments[types[0] if len(types) == 1 else types[1]]["file_path"]
    args.update(left_robot_file=left, right_robot_file=right, dual_arm_embodied=len(types) == 1,
                left_embodiment_config=read(root / left / "config.yml"),
                right_embodiment_config=read(root / right / "config.yml"))
    if len(types) == 3:
        args["embodiment_dis"] = types[2]
    # These runtime-only fields are excluded from the existing scene identity.
    args.update(eval_mode=True, eval_video_log=False, collect_data=False, save_data=False, render_freq=0)
    return args


def collect_and_prepend(bank_path, task, selector, count, start_seed, stop_seed, max_candidates):
    """Persist progress in the same JSON; publish the full prefix in one atomic write."""
    bank_path = Path(bank_path)
    if not bank_path.is_file():
        raise FileNotFoundError(f"Use the existing shared seed bank: {bank_path}")
    if selector.mode != "expert" or not 0 <= start_seed < stop_seed or count < 1 or max_candidates < 1:
        raise ValueError("Expected expert selection, a nonnegative search range and positive counts")
    bank = eval_seed_bank.SharedEvalSeedBank(bank_path, selector.args, "expert", start_seed)
    bank._identity = eval_seed_bank._scene_identity(selector.args, "expert", None)
    with bank._locked():
        state = bank._read()
        cohort = bank._cohort(state)
        if cohort is None:
            raise ValueError(f"Existing expert group not found: {bank.key}")
        bank._check_identity(cohort, None)
        metadata = copy.deepcopy(cohort.get("unseen_prefix", {}))
        if metadata and (metadata["start_seed"] != start_seed or metadata["stop_seed"] != stop_seed):
            raise ValueError("This expert group already has a different unseen search range")
        collected = [copy.deepcopy(entry) for entry in cohort["scenes"]
                     if start_seed <= entry["seed"] < stop_seed]
        known = {entry["seed"] for entry in collected}
        for entry in metadata.get("pending_scenes", []):
            if entry["seed"] not in known:
                collected.append(copy.deepcopy(entry))
                known.add(entry["seed"])
        def check_certificate(entry):
            result = entry.get("expert_result", {})
            if (not start_seed <= entry["seed"] < stop_seed or result.get("passed") is not True
                    or result.get("plan_success") is not True or result.get("task_success") is not True):
                raise ValueError("Unseen prefix contains a scene without a successful expert certificate")
        for entry in collected:
            check_certificate(entry)
        cursor = max(start_seed, int(metadata.get("next_seed", start_seed)),
                     max(known, default=start_seed - 1) + 1)
        pending = copy.deepcopy(metadata.get("pending_scenes", []))
        def save_progress():
            cohort["unseen_prefix"] = {"start_seed": start_seed, "stop_seed": stop_seed,
                "next_seed": cursor, "prefix_count": int(metadata.get("prefix_count", 0)),
                "pending_scenes": pending}
            bank._write(state)
        attempts = 0
        try:
            while len(collected) < count:
                if attempts >= max_candidates or cursor >= stop_seed:
                    save_progress()
                    raise RuntimeError(f"Only {len(collected)}/{count} independent expert scenes collected; "
                                       "progress is saved in the original bank, public scene order is unchanged")
                candidate = cursor
                selected = selector.prepare(task, candidate, len(collected))
                cursor = candidate + 1
                attempts += 1
                if selected is not None:
                    entry = {"seed": candidate, "expert_result": copy.deepcopy(selected.record["expert_result"]),
                             "episode_info": copy.deepcopy(selected.episode_info)}
                    check_certificate(entry)
                    collected.append(entry)
                    pending.append(entry)
                    selector.close(task)
                save_progress()
                print(f"[Unseen Expert] candidate={candidate} collected={len(collected)}/{count}", flush=True)
            # Keep all earlier certified unseen scenes, then the old scenes in their original order.
            promoted = {entry["seed"] for entry in collected}
            cohort["scenes"] = collected + [entry for entry in cohort["scenes"] if entry["seed"] not in promoted]
            cohort["start_seed"] = start_seed
            cohort["next_seed"] = max(cohort["next_seed"], cursor, max(entry["seed"] for entry in cohort["scenes"]) + 1)
            cohort["unseen_prefix"] = {"start_seed": start_seed, "stop_seed": stop_seed,
                "next_seed": cursor, "prefix_count": len(collected), "pending_scenes": []}
            bank._write(state)
            print(f"[Unseen Expert] published {len(collected)} scenes at the front of {bank.key}; "
                  f"total={len(cohort['scenes'])}; bank={bank.path}", flush=True)
            return [entry["seed"] for entry in collected[:count]]
        finally:
            selector.close(task)
