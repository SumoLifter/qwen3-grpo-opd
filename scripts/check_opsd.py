"""Rebuild H20 results from anonymous outcome counts using only the standard library."""
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results" / "opsd"
SUITES = {"humaneval": 164, "mbpp": 974, "livecodebench": 374}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matched(counts, col, base=0):
    """Counts for paired outcomes. Both directions use exactly the same tasks."""
    gain = sum(n for bit, n in counts.items() if bit[col] == "1" and bit[base] == "0")
    loss = sum(n for bit, n in counts.items() if bit[col] == "0" and bit[base] == "1")
    return gain, loss


def summarize(bench):
    require(bench["order"] == ["step192", "mixed_1024", "D16", "D16_plus_32"], "column order")
    require(set(bench["suites"]) == set(SUITES), "suite names")
    totals = {k: [0] * 4 for k in ("passes", "tokens", "caps", "repeats")}
    combined = {}
    for name, n in SUITES.items():
        suite = bench["suites"][name]
        counts = suite["patterns"]
        require(sum(counts.values()) == suite["n"] == n, name)
        for bits, size in counts.items():
            require(len(bits) == 4 and set(bits) <= {"0", "1"}, "bad pattern")
            require(type(size) is int and size > 0, "bad frequency")
            combined[bits] = combined.get(bits, 0) + size
        for key in totals:
            require(len(suite[key]) == 4, key)
            for i, v in enumerate(suite[key]):
                bound = n * (bench["protocol"]["response_limit"] if key == "tokens" else 1)
                require(type(v) is int and 0 <= v <= bound, f"{name} {key}")
                totals[key][i] += v
        for i in range(4):
            require(sum(v for key, v in counts.items() if key[i] == "1") == suite["passes"][i], name)
    return totals, combined


def select(dev):
    """Reconstruct the original validation-only ranking of the eleven nominees."""
    parent = dev["parent_extra"]
    parent_fn = dev["mixed_1024"]["scores"]["mixed_1024"][1] + parent["passed"]

    def rank(arm):
        row = dev["nominees"][arm]
        primary, extra = row["primary"], row["extra"]
        functions = primary["fn"] + extra["passed"]
        caps = primary["caps"] + extra["caps"]
        repeats = primary["repeated"] + extra["repeated"]
        stable = (primary["caps"] <= 1 and not primary["repeated"] and primary["stdin_mean"] < 180
                  and caps <= parent["caps"] + 1 and repeats <= parent["repeated"] + 1)
        tier = 0
        if stable and functions >= parent_fn - 2:
            tier = 1
            if primary["stdin"] >= 19 and primary["fn"] >= 90 and functions >= parent_fn - 1:
                tier = 2
        return [tier, primary["stdin"] + functions, functions, -repeats, -caps,
                -primary["stdin_mean"], -primary["step"]]

    arm = max(sorted(dev["nominees"]), key=rank)
    require(rank(arm) == dev["rank"], "development rank")
    return f"{arm}_{dev['nominees'][arm]['primary']['step']}"


def verify():
    dev = read("selection.json")
    require(select(dev) == dev["selected"] == "D_16", "selected model")
    probe = read("prefix_probe.json")
    for pct in ("0", "20", "50", "80"):
        rows = [probe[k][pct] for k in ("stdin", "function", "all")]
        require([v["n"] for v in rows] == [24, 24, 48], "prefix sample sizes")
        for method in ("plain", "error", "solution", "both"):
            a, b, total = [v["passed"][method] for v in rows]
            require(0 <= a <= 24 and 0 <= b <= 24 and a + b == total, method)
    training = read("training.json")["D16"]
    steps, stats = training["selected_steps"], training["train_summary"]
    require([r["step"] for r in steps] == list(range(1, training["selected_update"] + 1)), "update order")
    require(all(r["sampled"] == r["active_answers"] == 16 and r["grad_norm"] > 0 for r in steps), "D16 batches")
    require(sum(r["active_tokens"] for r in steps) == stats["tokens"], "active tokens")
    require(sum(r["active_answers"] for r in steps) == sum(training["sources"].values()) == stats["signals"], "signals")
    require(sum(r["visible_pass"] for r in steps) == training["sources"]["own_success"], "own programs")
    for key, target in [("reverse_kl", "rkl"), ("forward_kl", "fkl"), ("top20_overlap_sampled_positions", "overlap")]:
        require(math.isclose(mean(r[key] for r in steps), stats[target], abs_tol=1e-6), key)
    bench = read("benchmark.json")
    totals, counts = summarize(bench)
    n = sum(SUITES.values())
    require(totals["passes"] == [675, 680, 689, 686], "code totals")
    require(totals["caps"] == [48, 42, 40, 34] and totals["repeats"] == [27, 22, 26, 16], "termination")
    require(matched(counts, 2) == (31, 17) and matched(counts, 2, 1) == (26, 17), "paired D16")
    print("H20 / BF16               solved       mean tokens   capped   repeated")
    for i, model in enumerate(bench["order"]):
        print(f"{model:22} {totals['passes'][i]:4}/{n} {totals['tokens'][i] / n:14.2f}"
              f" {totals['caps'][i]:8} {totals['repeats'][i]:10}")
    a, b = matched(counts, 2)
    print(f"D16 vs step 192: +{a} / -{b}, net +{a-b} ({100*(a-b)/n:+.2f} pp)")


if __name__ == "__main__":
    verify()
