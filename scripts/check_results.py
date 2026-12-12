"""Verify the published measurements and print the headline benchmark counts."""
from pathlib import Path
import hashlib
import json

if __package__:
    from .check_opsd import verify as verify_opsd
else:
    from check_opsd import verify as verify_opsd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MATH = ("gsm8k", "math-500", "amc23", "aime24", "aime25")
CODE = ("mbpp", "humaneval", "livecodebench")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(row, group):
    return sum(row[name]["correct"] for name in group)


def main():
    manifest = read(RESULTS / "provenance.json")
    for name, receipt in manifest.items():
        data = (ROOT / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == receipt["release_sha256"], name)

    math = RESULTS / "math"
    bench = math / "benchmark"
    protocol = read(bench / "protocol.json")
    totals = {k: v["problems"] for k, v in protocol["benchmarks"].items()}
    require(sum(totals[k] for k in MATH) == 1919 and sum(totals[k] for k in CODE) == 1512, "denominators")
    selection = read(bench / "selection_before_benchmark.json")
    require(selection["benchmark_used_for_selection"] is False, "selection")
    audit = read(math / "final_audit_with_drift.json")
    comparison = read(bench / "comparison.json")
    stats = read(math / "response_analysis/response_statistics.json")
    lowmix = read(bench / "lowmix_start_matched.json")
    official = read(bench / "official_reference_matched.json")
    require(official["matched_prompt_rows_per_model"] == lowmix["matched_prompt_rows_per_model"] == 3431, "matched inputs")

    def show(label, scores):
        require({k:v["total"] for k,v in scores.items()} == totals, label)
        print(f"{label:24} {counts(scores, MATH):4}/1919  {counts(scores, CODE):3}/1512")

    show("LowMix SFT 10", lowmix["benchmarks"])
    def from_stats(data):
        return {k: {"total": data[k]["n"], "correct": data[k]["counts"]["correct"]} for k in totals}

    show("expanded GRPO 80", from_stats(stats["upstream"]))
    seen = set()
    for role, arms in comparison["by_role"].items():
        for arm, row in arms.items():
            step = row["selection"]["step"]
            require(step == selection["by_role"][role][arm]["step"], arm)
            require(row["selection"]["validation_correct"] == audit[arm]["validation_by_step"][str(step)]["correct"], arm)
            require(audit[arm]["completed_steps"] == 100, arm)
            key = (arm, step)
            if key in seen:
                continue
            seen.add(key)
            scores = row["benchmarks"]
            label = "staged" + str(step) if arm == "four_then_eight" else arm
            require(all(scores[k]["correct"] == from_stats(stats["models"][label])[k]["correct"] for k in totals), label)
            for group, names in [("math", MATH), ("code", CODE), ("all", MATH + CODE)]:
                require(counts(scores, names) == row["aggregates"][group]["correct"], group)
            drift = read(math / f"parameter_drift/{arm}_step_{step}.json")
            require(drift["references"]["expanded_GRPO80"]["relative_l2"] > 0 and drift["all_finite"], arm)
            show(f"{arm} {step}", scores)
    require(len(seen) == comparison["unique_checkpoints"] == 6, "unique checkpoints")
    show("official Qwen3-1.7B", official["official"]["benchmarks"])

    code = read(RESULTS / "code/benchmarks.json")
    picked = read(RESULTS / "code/selection.json")
    step = str(picked["selected_step"])
    require(picked["validation"][step]["correct"] == max(v["correct"] for v in picked["validation"].values()), "code selection")
    for row in [code["lowmix"], *code["checkpoints"].values()]:
        require(counts(row["benchmarks"], CODE) == row["code"]["correct"], "code sum")
    show("code GRPO " + step, code["checkpoints"][step]["benchmarks"])
    ab = read(RESULTS / "opd/result.json")
    for arm in ("grpo", "opd"):
        require(ab["arms"][arm]["updates"] == 1 and ab["arms"][arm]["batch_hash"] == ab["input_hash"], arm)
    require(ab["exact_start_against_archived_OPD"] == 300, "paired validation")
    print("SFT75 / GRPO / OPD, strict validation:", [ab["matched_validation"][k]["strict"] for k in ("sft75","grpo","opd")], "/ 300")
    verify_opsd()
    print(f"Verified {len(manifest)} source and result files.")


if __name__ == "__main__":
    main()
