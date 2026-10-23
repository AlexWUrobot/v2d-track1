"""DIAGNOSTIC ONLY (never for submission): run scripts/evaluate_policy.py with the virtual object assist (VOC)
held at a fixed scale instead of the evaluator's forced 0, to tell "the policy cannot hold the object" from
"the policy never engages it". Same arguments as evaluate_policy.py, plus VOC_EVAL=<scale> in the env.

  VOC_EVAL=0.5 scripts/flash.sh exec python /path/scripts/eval_with_voc.py evaluation.checkpoint=... ...
"""
import dataclasses
import os
import runpy
import sys

import flash_chord.evaluation.harness as harness

VOC = float(os.environ["VOC_EVAL"])
_compose = harness.apply_evaluation_composition


def compose_with_voc(config, **kwargs):
    config = _compose(config, **kwargs)
    config["env"]["voc_scale"] = VOC
    config["env"]["voc"]["max_force"] = 200.0   # the training defaults the evaluator zeroes
    config["env"]["voc"]["max_torque"] = 50.0
    return config


harness.apply_evaluation_composition = compose_with_voc
harness._evaluation_curriculum_stage = lambda stage, reset_mode: dataclasses.replace(stage, voc_scale=VOC)
sys.argv = ["evaluate_policy.py", *sys.argv[1:]]
runpy.run_path("/workspace/scripts/evaluate_policy.py", run_name="__main__")
