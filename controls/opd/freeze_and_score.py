"""Match the first archived GRPO update and score the exact IDs with the OPD teacher."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ.get("MOPD_ARCHIVE_ROOT", "artifacts")).resolve()
OUT = Path(os.environ.get("MOPD_AB_OUTPUT", "runs/opd-ab")).resolve()
OLD = ROOT / "mopd_outputs/math-sft75-opd-cut025-run-20261125"
GRPO = OLD.with_name("math-sft75-fixed8-replay-3036-20261124")
STUDY = OLD.with_name("math-opd-repair-study-20261125")
BASE = Path(os.environ.get("MOPD_SFT75", str(ROOT / "mopd_weights/weak-math-sft1200-step80-20261119"))).resolve()
CODE = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/Qwen3-14B"
PY = str(ROOT / "conda_envs/mopd/bin/python")
EOS = (151645, 151643)
sys.path.insert(0, str(CODE))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, doc):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(path)

def freeze():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from qwen3_mopd.math_grpo80_fixed8_replay_3000_20261123.reward import compute_score
    target = OUT / "frozen_batch.json"
    if target.exists():
        raise FileExistsError(target)
    old = OLD / "input/math_schedule.json"
    schedule = read(old)["batches"][0]["problems"]
    order = GRPO / "checkpoints/actual_order.jsonl"
    with order.open() as stream:
        actual = json.loads(stream.readline())
    ids = [q["id"] for q in schedule]
    assert actual["global_step"] == 1 and actual["ids"] == ids
    assert len(ids) == len(set(ids)) == 24 and len(actual["update_ids"]) == 192
    candidates, archives = {}, []
    for path in sorted((GRPO / "candidate_rollouts").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        if rows[0]["step"] != 1:
            break
        archives.append(path)
        for row in rows:
            if row["id"] in ids:
                assert row["step"] == 1 and row["mixed"] and row["id"] not in candidates
                candidates[row["id"]] = row
    assert set(candidates) == set(ids)
    spec = read(OLD / "run/experiment.json")["shared"]
    data = Path(spec["data"]["math"]["train"][0]["path"])
    assert digest(data) == spec["data"]["math"]["train"][0]["sha256"]
    inputs = {r["extra_info"]["id"]: r for r in pq.read_table(data).to_pylist()}
    identity = read(OLD.parent / "math-sft75-opd-cut025-temp060-20261126/student_identity.json")
    assert Path(identity["source"]) == BASE
    start_files = {name: digest(BASE / name) for name in ("model-00001-of-00002.safetensors",
                   "model-00002-of-00002.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json")}
    assert all(identity["sha256"][k] == v for k, v in start_files.items())
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    assert start_files["tokenizer.json"] == digest(MODEL / "tokenizer.json")
    probes = read(STUDY / "paired_error_signal/frozen.json")
    labels = {r["number"]: r for r in read(STUDY / "paired_error_signal/types.json")["rows"]}
    assert {r["id"] for r in probes["rows"]} == set(ids)
    by_id = {p["id"]: p for p in probes["rows"]}
    items, regrade = [], 0
    for q in ids:
        row = inputs[q]
        prompt = tok.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert len(prompt) <= 512 and by_id[q]["prompt"][:len(prompt)] == prompt
        eight = sorted(candidates[q]["samples"], key=lambda r: r["draw"])
        assert [r["draw"] for r in eight] == list(range(8)) and {r["reward"] for r in eight} == {0, 1}
        for sample in eight:
            tokens = sample["token_ids"]
            before_eos = not set(EOS).intersection(tokens[:-1])
            assert before_eos and len(tokens) == sample["generated_tokens"] and len(prompt) + len(tokens) < 2560
            assert (sample["finish_reason"] == "stop" and tokens[-1] in EOS) or sample["finish_reason"] == "length"
            grade = compute_score(row["data_source"], tok.decode(tokens, skip_special_tokens=True),
                                  row["reward_model"]["ground_truth"], row["extra_info"])
            regrade += int(int(grade["correct"]) == int(sample["reward"]))
            items.append(dict(id=q, draw=sample["draw"], response=tokens, prompt=prompt,
                              reward=int(sample["reward"]), finish_reason=sample["finish_reason"]))
    pod = STUDY / "paired_error_signal"
    write(OUT / "frozen_probes.json", {"inputs": {n: digest(pod / n) for n in ("frozen.json", "types.json")},
          "probes": [{**r, "type": labels[r["number"]]["type"]} for r in probes["rows"]]})
    write(target, dict(step=1, base=str(BASE), student_hashes=start_files, teacher=str(MODEL), responses=items,
                       archive_regrade_agrees=regrade, inputs={str(p): digest(p) for p in [old, order, data, *archives]}))
    print("frozen", len(items), "regrade_agrees", regrade, "sha256", digest(target), flush=True)

def score(sock):
    import numpy as np
    from teacher_client import TeacherClient
    batchfile = OUT / "frozen_batch.json"
    frozen = read(batchfile)
    dest = OUT / "teacher_targets.npz"
    assert not dest.exists()
    teacher = TeacherClient(sock, fast_json=True)
    assert teacher.request({"type": "ping"})["ok"]
    started = time.monotonic()
    offsets, token_ids, top_ids, logprobs = [0], [], [], []
    samples = frozen["responses"]
    for start in range(0, len(samples), 4):
        items = samples[start:start+4]
        output = teacher.request(dict(type="score", top_k=20,
            sequences=[r["prompt"] + r["response"] for r in items],
            prompt_lengths=[len(r["prompt"]) for r in items]))
        for row, scored in zip(items, output["results"], strict=True):
            expected = row["response"]
            assert expected == [p["token_id"] for p in scored]
            token_ids.extend(expected)
            top_ids.extend(p["top_token_ids"] for p in scored)
            logprobs.extend(p["top_logprobs"] for p in scored)
            offsets.append(len(token_ids))
        print(f"teacher scored {len(offsets)-1}/{len(samples)}", flush=True)
    top, logp = np.asarray(top_ids, dtype=np.int32), np.asarray(logprobs, dtype=np.float32)
    assert top.shape == logp.shape == (len(token_ids), 20) and np.isfinite(logp).all()
    pending = OUT / "teacher_targets.partial.npz"
    np.savez(pending, offsets=np.asarray(offsets), actual=np.asarray(token_ids, dtype=np.int32),
             top=top, logp=logp, frozen_hash=digest(batchfile))
    pending.replace(dest)
    write(OUT / "teacher_receipt.json", dict(sha256=digest(dest), positions=len(token_ids),
                                            trajectories=len(samples), seconds=time.monotonic()-started))
    print(dest, flush=True)

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score"))
    cli.add_argument("--socket")
    args = cli.parse_args()
    freeze() if args.stage == "freeze" else score(args.socket)
