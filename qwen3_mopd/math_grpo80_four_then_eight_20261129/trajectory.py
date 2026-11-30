"""Archive every real rollout and its selection outcome before the policy update."""

import gzip
import json
from pathlib import Path


def archive(output, step, batch_no, batch, groups, tokenizer):
    response_ids = batch.batch["responses"].detach().cpu().tolist()
    extra = batch.non_tensor_batch["extra_info"]
    lengths = batch.non_tensor_batch["generated_tokens"]
    reasons = batch.non_tensor_batch["finish_reason"]
    useful = [row[:int(length)] for row, length in zip(response_ids, lengths, strict=True)]
    text = tokenizer.batch_decode(useful, skip_special_tokens=True)
    assert len(groups) * 8 == len(text)
    folder = Path(output).parent / "candidate_rollouts"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{batch_no:06d}.jsonl.gz"
    pending = path.with_suffix(".tmp")
    with gzip.open(pending, "wt", encoding="utf-8", compresslevel=3) as stream:
        for index, group in enumerate(groups):
            start = index * 8
            meta = extra[start]
            real = group["real_responses"]
            assert meta["id"] == group["id"] and len(group["scores"]) == real and real in (4, 8)
            records = [{"draw": j, "token_ids": useful[start + j], "response": text[start + j],
                        "generated_tokens": int(lengths[start + j]), "finish_reason": str(reasons[start + j]),
                        "reward": group["scores"][j]} for j in range(real)]
            result = {"step": step, "candidate_batch": batch_no, "id": group["id"],
                      "lane": meta["replay_lane"], "domain": meta["curriculum_tier"], "source": meta["source"],
                      "calibration_correct_of_eight": meta["official_k"], "mixed": group["effective"], "samples": records}
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    pending.replace(path)
