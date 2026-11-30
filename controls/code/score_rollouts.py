"""Regrade saved training rollouts with the project's math and code judges."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys

import orjson
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from qwen3_mopd import code_sandbox, grpo_reward, ordered_reward


WORKSPACE = Path(os.environ.get("MOPD_CODE_WORKSPACE", "artifacts/opd_lowmix_8b_14b"))
RUN = Path(os.environ.get("MOPD_CODE_RUN", "artifacts/code-rollouts"))
TZ = timezone(timedelta(hours=8))
PROBLEMS = {}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield orjson.loads(line)


def install_isolated_runner():
    executable = Path(sys.executable)
    interpreter = executable.resolve()
    target = Path(os.readlink(executable)) if executable.is_symlink() else interpreter
    runtime_mounts = (executable.parent.parent, target.parent.parent, interpreter.parent.parent)
    mounts = dict.fromkeys([Path(p) for p in ("/usr", "/bin", "/lib", "/lib64")] + list(runtime_mounts))
    prefix = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--unshare-ipc"]
    for path in mounts:
        prefix += ["--ro-bind", str(path.resolve()), str(path)]
    prefix += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", "/tmp"]

    def popen(command, **kwargs):
        kwargs["env"].update(HOME="/tmp", TMPDIR="/tmp")
        return subprocess.Popen([*prefix, *command], **kwargs)

    code_sandbox.subprocess = SimpleNamespace(Popen=popen, DEVNULL=subprocess.DEVNULL,
                                               TimeoutExpired=subprocess.TimeoutExpired)
    probe = code_sandbox.run_python_tests(
        "import os, subprocess, sys\n"
        "def probe():\n"
        "    return subprocess.check_output([sys.executable, '-B', '-c', 'print(19)']).strip()\n",
        f"assert not os.path.exists({str(WORKSPACE)!r})\nassert probe() == b'19'",
        timeout_seconds=5, memory_mb=768,
    )
    if not probe.passed:
        raise RuntimeError(f"isolated Python probe failed: {probe.stderr}")


def load_problems(shared, needed):
    sources = {}
    for domain in ("math", "code"):
        for source in shared["data"][domain]["train"]:
            path = WORKSPACE / source["path"]
            if sha256(path) != source["sha256"]:
                raise ValueError(f"frozen input changed: {path}")
            sources[str(path)] = source["sha256"]
            rows = pq.read_table(path, columns=["reward_model", "extra_info"]).to_pylist()
            for row in rows:
                info = row["extra_info"]
                key = info["id"]
                if key in needed:
                    if key in PROBLEMS or info["domain"] != domain:
                        raise ValueError(f"duplicate or misclassified ID: {key}")
                    PROBLEMS[key] = row["reward_model"]["ground_truth"], info
    if PROBLEMS.keys() != needed:
        raise ValueError("some rollout IDs have no frozen training answer")
    return sources


def load_rollouts(expected, batches, tokenizer, cap):
    rollouts = []
    for record in jsonl(RUN / "teacher_scores.jsonl"):
        step = record["global_step"]
        if step not in expected:
            continue
        samples = record["samples"]
        wanted = [(x["batch_index"], x["id"], x["domain"]) for x in batches[step]["problems"]]
        if [(x["batch_index"], x["id"], x["domain"]) for x in samples] != wanted:
            raise ValueError(f"rollout IDs do not match manifest at step {step}")
        token_lists = [[p["token_id"] for p in x["positions"]] for x in samples]
        texts = tokenizer.batch_decode(token_lists, skip_special_tokens=True)
        counts = Counter()
        for sample, tokens, text in zip(samples, token_lists, texts, strict=True):
            n = len(tokens)
            if n != sample["response_tokens"] or not 0 < n <= cap:
                raise ValueError(f"response token mismatch at step {step}")
            counts[sample["domain"]] += n
            rollouts.append((step, sample["id"], sample["domain"], n, sample["finish_reason"], text))
        if dict(counts) != expected[step]["domain_tokens"]:
            raise ValueError(f"domain token counts disagree at step {step}")
        if step == max(expected):
            break
    if Counter(x[0] for x in rollouts) != Counter({s: r["used_prompt_groups"] for s, r in expected.items()}):
        raise ValueError("missing or duplicated rollout rows")
    return rollouts


def score(item):
    step, key, domain, tokens, finish, text = item
    gt, info = PROBLEMS[key]
    out = {"step": step, "id": key, "domain": domain, "tokens": tokens, "finish_reason": finish}
    if domain == "math":
        result = ordered_reward.compute_score("qwen3_mopd/math", text, gt, extra_info=info)
        return {**out, "correct": bool(result["correct"]), "answer_extracted": bool(result["answer_extracted"])}
    tests = json.loads(gt) if isinstance(gt, str) else gt
    if tests["kind"] == "stdin":
        # Stop after the first failure. A correct answer still runs every frozen case.
        code = grpo_reward.extract_python_code(text)
        cases = tests["cases"]
        if not cases:
            raise ValueError(f"no tests for {key}")
        for checked, case in enumerate(cases, 1):
            result = grpo_reward._run_stdin_case(code, case, 5.0)
            if not result.passed:
                return {**out, "correct": False, "test_kind": "stdin", "cases_checked": checked,
                        "case_count": len(cases), "execution_status": result.status}
        return {**out, "correct": True, "test_kind": "stdin", "cases_checked": len(cases),
                "case_count": len(cases), "execution_status": "passed"}
    result = grpo_reward.compute_score("qwen3_mopd/code", text, tests, extra_info=info, code_reward_mode="binary")
    status = "timeout" if result["execution_timeout"] else "error" if result["execution_error"] else (
        "passed" if result["correct"] else "failed")
    return {**out, "correct": bool(result["correct"]), "test_kind": tests["kind"], "execution_status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    captured = datetime.now(TZ).isoformat(timespec="seconds")
    args.output.mkdir(exist_ok=False)
    expected = {r["global_step"]: r for r in jsonl(RUN / "efficiency.jsonl") if "loss" in r}
    config = json.loads((RUN / "resolved_config.json").read_text())
    manifest = Path(config["manifest"])
    if sha256(manifest) != config["manifest_sha256"]:
        raise ValueError("training manifest hash mismatch")
    batches = {b["step"]: b for b in json.loads(manifest.read_text())["batches"]}
    needed = {p["id"] for step in expected for p in batches[step]["problems"]}
    print(f"CAPTURED {captured} step={max(expected)}", flush=True)
    install_isolated_runner()
    shared = json.loads((RUN / "experiment.json").read_text())["shared"]
    sources = load_problems(shared, needed)
    tokenizer = AutoTokenizer.from_pretrained(config["student"], local_files_only=True)
    rollouts = load_rollouts(expected, batches, tokenizer, config["max_response_len"])
    checkpoints = [r["global_step"] for r in jsonl(RUN / "efficiency.jsonl")
                   if r.get("event") == "checkpoint_saved" and r["global_step"] <= max(expected)]
    metadata = {"captured_at": captured, "run_dir": str(RUN), "last_step": max(expected),
                "rows": len(rollouts), "source_sha256": sources, "manifest_sha256": config["manifest_sha256"],
                "checkpoints": checkpoints, "workers": args.workers,
                "math_grader": "ordered_reward", "code_grader": "binary, stdin stops after first failure",
                "sandbox": "bubblewrap network, PID and IPC namespaces; readonly runtime; private tmp"}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.output / "scores.partial.jsonl").open("wb") as stream:
        for item in rollouts:
            if item[2] == "math":
                stream.write(orjson.dumps(score(item), option=orjson.OPT_APPEND_NEWLINE))
        stream.flush()
        code = [item for item in rollouts if item[2] == "code"]
        print(f"MATH_DONE code_pending={len(code)}", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as pool:
            for index, result in enumerate(pool.map(score, code), 1):
                stream.write(orjson.dumps(result, option=orjson.OPT_APPEND_NEWLINE))
                if index % 100 == 0 or index == len(code):
                    stream.flush()
                    print(f"CODE {index}/{len(code)}", flush=True)
    (args.output / "scores.partial.jsonl").rename(args.output / "scores.jsonl")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
