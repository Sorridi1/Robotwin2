import ast
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from fpopp.runtime import POLICY_ROOT, ROBOTWIN_ROOT
from script.eval_scene_selection import check_selection_mode, evaluation_result_dir
from script.eval_seed_bank import SharedEvalSeedBank


spec = importlib.util.spec_from_file_location("unseen_comparison", POLICY_ROOT / "analysis/compare_best_unseen.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def report(outcomes):
    seeds = list(range(10000, 10000 + len(outcomes)))
    return {"status": "complete", "scene_selection": "expert", "task_name": comparison.TASK,
            "task_config": comparison.TASK_CONFIG, "requested_episodes": len(seeds),
            "completed_episodes": len(seeds), "selected_seeds": seeds,
            "shared_seed_file": "/shared/independent.json", "successes": sum(outcomes),
            "episodes": [{"seed": seed, "success": success} for seed, success in zip(seeds, outcomes)]}


def test_paired_summary_includes_both_methods_unique_successes():
    summary, rows = comparison.summarize_reports(report([True, True, False, False]),
                                                 report([True, False, True, False]), 4)
    assert summary["rafe_success_rate"] == summary["fpopp_success_rate"] == .5
    assert summary["case_seeds"] == {"rafe_only": [10001], "fpopp_only": [10002],
                                     "both_success": [10000], "both_failure": [10003]}
    assert len(rows) == 4 and summary["rafe_minus_fpopp"] == 0


@pytest.mark.parametrize("invalid", ["partial", "order", "duplicate", "outcome", "total", "bank"])
def test_paired_summary_rejects_invalid_comparisons(invalid):
    left, right = report([True, False]), report([False, True])
    if invalid == "partial":
        right["status"] = "running"
    elif invalid == "order":
        right["selected_seeds"].reverse()
    elif invalid == "duplicate":
        left["selected_seeds"] = right["selected_seeds"] = [10000, 10000]
    elif invalid == "outcome":
        right["episodes"][0]["success"] = None
    elif invalid == "total":
        right["successes"] = 2
    else:
        right["shared_seed_file"] = "/another/cohort.json"
    with pytest.raises(ValueError):
        comparison.summarize_reports(left, right, 2)


def test_search_excludes_bc_and_rl_training_seeds(tmp_path, monkeypatch):
    demo = tmp_path / "demo_seeds.txt"
    demo.write_text("1 5 55")
    monkeypatch.setattr(comparison, "DEMO_SEEDS", demo)
    rafe, fpopp = tmp_path / "rafe", tmp_path / "fpopp"
    for run, cfg in ((rafe, {"training": {"seed": 0}}), (fpopp, {"seed": 0})):
        (run / ".hydra").mkdir(parents=True)
        (run / ".hydra/config.yaml").write_text(yaml.safe_dump(cfg))
        (run / "checkpoints").mkdir()
        (run / "checkpoints/best.ckpt").touch()
    (fpopp / "training_scene_seeds.json").write_text("[100000, 100001]")
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"version": 1, "cohorts": {comparison.COHORT_KEY: {
        "start_seed": 100000, "next_seed": 100110, "scenes": [{"seed": 100000}]}}}))
    audit = comparison.audit_cohort(rafe, fpopp, bank, 10000, 100, 10000)
    assert audit["bc_seed_max"] == 55 and audit["search_stop_exclusive"] == 20000
    for start in (0, 55, 95000, 100000):
        with pytest.raises(ValueError, match="Search must stay"):
            comparison.audit_cohort(rafe, fpopp, bank, start, 100, 10000)
    bank.write_text(json.dumps({"version": 1, "cohorts": {comparison.COHORT_KEY: {
        "start_seed": 100000, "next_seed": 100110, "scenes": [],
        "unseen_prefix": {"start_seed": 10000, "stop_seed": 100000, "next_seed": 95000}}}}))
    with pytest.raises(ValueError, match="Extending this cohort"):
        comparison.audit_cohort(rafe, fpopp, bank, 10000, 100, 10000)
    (fpopp / "training_scene_seeds.json").write_text("[10000, 100000]")
    with pytest.raises(ValueError, match="recorded FPO"):
        comparison.audit_cohort(rafe, fpopp, bank, 10000, 100, 10000)


def test_collect_prepends_to_existing_group_and_resumes_without_reordering_partial_results(tmp_path, monkeypatch):
    from fpopp.unseen_cohort import collect_and_prepend
    from script import eval_seed_bank
    monkeypatch.setattr(eval_seed_bank, "_scene_identity", lambda *args: "same-environment")
    def entry(seed):
        return {"seed": seed, "expert_result": {"passed": True, "plan_success": True, "task_success": True},
                "episode_info": {"info": {"seed": seed}}}
    original = {"task_name": comparison.TASK, "task_config": comparison.TASK_CONFIG,
                "scene_selection": "expert", "scene_identity": "same-environment", "validation_config": None,
                "start_seed": 100000, "next_seed": 100110, "scenes": [entry(100000), entry(100001)]}
    state = {"version": 1, "cohorts": {comparison.COHORT_KEY: original, "other/task/rl": {"unchanged": [1, 2]}}}
    bank = tmp_path / "existing.json"
    bank.write_text(json.dumps(state))
    class Selector:
        mode = "expert"
        args = {"task_name": comparison.TASK, "task_config": comparison.TASK_CONFIG}
        def prepare(self, task, seed, index):
            if seed == 10000:
                return None
            e = entry(seed)
            return SimpleNamespace(record={"expert_result": e["expert_result"]}, episode_info=e["episode_info"])
        def close(self, task):
            pass
    with pytest.raises(RuntimeError, match="progress is saved"):
        collect_and_prepend(bank, object(), Selector(), 2, 10000, 100000, 2)
    partial = json.loads(bank.read_text())
    assert partial["cohorts"][comparison.COHORT_KEY]["scenes"] == original["scenes"]
    assert partial["cohorts"][comparison.COHORT_KEY]["unseen_prefix"]["pending_scenes"] == [entry(10001)]
    assert collect_and_prepend(bank, object(), Selector(), 2, 10000, 100000, 2) == [10001, 10002]
    published = json.loads(bank.read_text())
    cohort = published["cohorts"][comparison.COHORT_KEY]
    assert [e["seed"] for e in cohort["scenes"]] == [10001, 10002, 100000, 100001]
    assert cohort["scenes"][2:] == original["scenes"] and cohort["next_seed"] == 100110
    assert cohort["unseen_prefix"]["pending_scenes"] == [] and cohort["unseen_prefix"]["prefix_count"] == 2
    assert published["cohorts"]["other/task/rl"] == state["cohorts"]["other/task/rl"]
    reader = SharedEvalSeedBank(bank, Selector.args, "expert", 100000)
    assert reader.validation_config() == (True, None) and reader.start_seed == 10000
    assert [e["seed"] for e in reader._cohort(reader._read())["scenes"][:2]] == [10001, 10002]
    # Reusing the same target does not duplicate or shuffle scenes.
    before = bank.read_text()
    assert collect_and_prepend(bank, object(), Selector(), 2, 10000, 100000, 2) == [10001, 10002]
    assert bank.read_text() == before
    # Increasing the target extends the independent prefix before the unchanged old tail.
    assert collect_and_prepend(bank, object(), Selector(), 3, 10000, 100000, 2) == [10001, 10002, 10003]
    assert [e["seed"] for e in json.loads(bank.read_text())["cohorts"][comparison.COHORT_KEY]["scenes"]] == [
        10001, 10002, 10003, 100000, 100001]
    assert list(tmp_path.glob("*.json")) == [bank]


@pytest.mark.parametrize("explicit_start", [None, 10000, -1])
def test_public_evaluator_start_override_and_separate_output(tmp_path, monkeypatch, explicit_start):
    """Execute the real main function with a fake simulator/model, without importing SAPIEN."""
    config = tmp_path / "task_config"
    config.mkdir()
    task = {"embodiment": ["robot"], "camera": {"head_camera_type": "head", "wrist_camera_type": "wrist",
            "collect_head_camera": True, "collect_wrist_camera": False}, "eval_video_log": False,
            "domain_randomization": {"cluttered_table": True, "random_background": False,
             "random_light": False, "random_table_height": 0, "random_head_camera_dis": 0}}
    (config / f"{comparison.TASK_CONFIG}.yml").write_text(yaml.safe_dump(task))
    (config / "_camera_config.yml").write_text(yaml.safe_dump({"head": {"h": 8, "w": 8}}))
    (config / "_embodiment_config.yml").write_text(yaml.safe_dump({"robot": {"file_path": "unused"}}))
    original = tmp_path / "original"
    old_result = original / "eval_results/epoch_40/_result.txt"
    old_result.parent.mkdir(parents=True)
    old_result.write_text("previous result")
    destination = tmp_path / "separate_evaluation"
    model = SimpleNamespace(run_dir=str(original), epoch=40)
    calls = []
    def evaluate(*args, **kwargs):
        calls.append((args, kwargs))
        return args[4], 1
    namespace = {"datetime": datetime, "os": os, "Path": Path, "yaml": yaml, "np": np,
                 "CONFIGS_PATH": str(config) + "/", "class_decorator": lambda name: object(),
                 "get_embodiment_config": lambda name: {"arm_joints_name": [["a"], ["b"]]},
                 "eval_function_decorator": lambda *args: lambda arguments: model,
                 "SharedEvalSeedBank": SharedEvalSeedBank, "check_selection_mode": check_selection_mode,
                 "evaluation_result_dir": evaluation_result_dir, "UnStableError": RuntimeError,
                 "DEFAULT_SHARED_SEED_FILE": str(tmp_path / "shared.json"),
                 "EvalSceneSelector": lambda *args, **kwargs: SimpleNamespace(stats={"attempts": 1}),
                 "load_scene_manifest": lambda *args: None, "eval_policy": evaluate}
    source = ast.parse((ROBOTWIN_ROOT / "script/eval_policy.py").read_text())
    main = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    exec(compile(ast.Module(body=[main], type_ignores=[]), "eval_policy.py", "exec"), namespace)
    monkeypatch.chdir(tmp_path)
    arguments = {"task_name": comparison.TASK, "task_config": comparison.TASK_CONFIG,
                 "ckpt_setting": comparison.TASK_CONFIG, "policy_name": "RAFE", "instruction_type": "unseen",
                 "seed": 0, "eval_scene_selection": "expert", "eval_num_episodes": 2,
                 "eval_output_dir": str(destination), "eval_start_seed": explicit_start}
    if explicit_start == -1:
        with pytest.raises(ValueError, match="nonnegative"):
            namespace["main"](arguments)
        assert not calls and not destination.exists()
    else:
        namespace["main"](arguments)
        args, kwargs = calls[0]
        expected = explicit_start if explicit_start is not None else 100000
        assert args[4] == expected and kwargs["seed_bank"].start_seed == expected
        assert kwargs["report_path"] == destination / "eval_results/epoch_40/_scene_selection.json"
        assert (destination / "eval_results/epoch_40/_result.txt").is_file()
    assert model.run_dir == str(original) and old_result.read_text() == "previous result"
