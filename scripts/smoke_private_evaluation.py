"""Check private-evaluation setup using one prompt and a few paid model calls."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# One fixed, annotated question guarantees that the actual clarification simulator
# is exercised, even when an ordinary baseline would choose not to clarify.
SMOKE_ALGORITHM = """from clarify.baselines.base import ClarificationAlgorithmBase

class SmokeClarification(ClarificationAlgorithmBase):
    DEFAULT_CONFIG = {"question": ""}

    def run(self, env, problem):
        question = self.config["question"]
        answer = env.ask_human(question)
        return env.llm([
            {"role": "user", "content": (
                "Implement " + problem["entry_point"] + " as a self-contained Python script.\\n"
                + problem["prompt"] + "\\nReturn the solution in a ```python code block."
            )},
            {"role": "assistant", "content": question},
            {"role": "user", "content": answer},
        ])
"""


def load_inputs():
    from clarify.data import load_split
    from generate_responses import _load_clarification_algorithm

    commands = subprocess.check_output(
        ["bash", "run_algorithm_test.sh", "--dry-run"],
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
    )
    algorithms = []
    for line in commands.splitlines():
        args = shlex.split(line)
        if len(args) > 2 and args[1] == "generate_responses.py":
            algorithms.append(args[2])
    if len(algorithms) != 27 or len(set(algorithms)) != 27:
        raise RuntimeError("Expected 27 distinct algorithms in run_algorithm_test.sh")
    for path in algorithms:
        _load_clarification_algorithm(path)
    print("PASS: all 27 algorithms import.", flush=True)

    rows = load_split("data/splits/test.txt")
    with Path("data/clarifications_test.jsonl").open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    annotations = {(r["task_id"], r["prompt"]): r["clarifications"] for r in records}
    keys = {(r["task_id"], r["prompt"]) for r in rows}
    if len(rows) != 1414 or len(keys) != len(rows) or len({r["task_id"] for r in rows}) != 206:
        raise RuntimeError("Private split counts differ from 1,414 prompts / 206 tasks")
    if len(records) != len(annotations) or set(annotations) != keys:
        raise RuntimeError("Private clarification annotations do not cover the split exactly")
    for qa in annotations.values():
        if not isinstance(qa, list) or len(qa) % 2 or not all(isinstance(v, str) for v in qa):
            raise RuntimeError("Invalid private clarification annotation")
    candidates = [r for r in rows if annotations[(r["task_id"], r["prompt"])]]
    problem = dict(min(candidates, key=lambda r: (len(r["prompt"]), r["task_id"], r["prompt"])))
    problem["clarifications"] = annotations[(problem["task_id"], problem["prompt"])]
    problem["sample_id"] = 0
    print("PASS: private split and annotations loaded.", flush=True)
    return problem


def check_reference(problem, evaluator):
    reference = problem["canonical_solution"]
    if problem["task_id"].startswith("HumanEval/"):
        reference = problem["reference_prompt"] + reference
    passed, status = evaluator.evaluate(None, "```python\n" + reference + "\n```")
    if not passed:
        raise RuntimeError("Docker reference check failed: " + status)
    print("PASS: Docker executes the supplied reference and its tests.", flush=True)


def generate_and_evaluate(problem, evaluator, output):
    from clarify.env import ClarificationConfiguration
    from evaluate_responses import EvaluationFunction
    from generate_responses import SimulationFunction

    algorithm = output / "smoke_algorithm.py"
    algorithm.write_text(SMOKE_ALGORITHM)
    simulator = SimulationFunction(
        clarification_algorithm_path=str(algorithm),
        clarification_algorithm_kwargs={"question": problem["clarifications"][0]},
        environment_config=ClarificationConfiguration(
            language_model="openai/gpt-4.1-mini",
            clarification_model="openai/gpt-6-luna",
            max_clarification_turns=1,
            refuse_low_quality_clarification=True,
        ),
        fail_on_exception=True,
    )
    result = simulator(problem)
    if not result.get("prompt_result", "").strip():
        raise RuntimeError("Coding model returned an empty solution")
    history = result.get("clarification_history", [])
    if len(history) != 1 or history[0][2] not in {"1", "2", "3"} or not history[0][3].strip():
        raise RuntimeError("Clarification response is empty or its quality could not be parsed")
    (output / "generation.jsonl").write_text(json.dumps(result) + "\n")
    print("PASS: both models completed the clarification/generation pipeline.", flush=True)
    result["evaluator"] = evaluator
    evaluated = EvaluationFunction()(result)
    (output / "result.jsonl").write_text(json.dumps(evaluated) + "\n")
    if not evaluated["success"]:
        raise RuntimeError(
            "Generated solution failed its tests. The reference check passed; "
            "inspect the temporary result to distinguish a model mistake from a setup issue."
        )
    print("PASS: generated solution passes Docker evaluation.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Check imports, data and Docker reference only; skip model calls",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    stage = "imports and private data"
    output = Path(tempfile.mkdtemp(prefix="private-evaluation-smoke-"))
    print(f"Smoke artifacts: {output}", flush=True)
    try:
        problem = load_inputs()
        stage = "Docker availability"
        subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL)
        stage = "evaluator initialization"
        from clarify.runtime import init_evalplus_evaluator

        evaluator = init_evalplus_evaluator([problem]).partial(problem)
        print(f"Selected private prompt: {problem['task_id']}", flush=True)
        stage = "Docker reference execution"
        check_reference(problem, evaluator)
        if args.offline:
            print("Offline checks passed; API and generation checks were skipped.")
            return
        stage = "API credentials"
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY before running the model smoke test")
        stage = "model generation and evaluation"
        generate_and_evaluate(problem, evaluator, output)
        print("SMOKE TEST PASSED. Ready to start the full evaluation.")
    except Exception as exc:
        # Provider exceptions can contain request details; keep them out of the
        # handoff terminal log. Local diagnostic errors remain useful to read.
        detail = (
            str(exc)
            if isinstance(exc, (RuntimeError, FileNotFoundError, ImportError))
            else type(exc).__name__
        )
        print(f"SMOKE TEST FAILED during {stage}: {detail}", file=sys.stderr)
        print(f"Artifacts: {output}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
