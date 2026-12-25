"""Anti-leakage & schema serialization checks for blind MechGym evaluation."""

from __future__ import annotations

import json

from mech_gym.tasks import list_tasks


def test_public_prompts_contain_zero_reference_answers():
    forbidden_keys = {"target", "reference", "ground_truth", "solution", "answer", "expected"}
    tasks = list_tasks()
    assert len(tasks) == 16
    for spec in tasks:
        blob = json.dumps(spec.public_prompt_dict()).lower()
        for key in forbidden_keys:
            assert f'"{key}"' not in blob, f"Leaked forbidden key {key} in {spec.task_id}"
