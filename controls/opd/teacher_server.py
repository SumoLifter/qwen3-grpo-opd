"""Persistent teacher scoring server for mixed OPD training.

Runs a frozen teacher (Qwen3-8B for E1, Qwen3-14B for E2) in a standalone
process on a dedicated GPU. Scores student prompt+response token IDs with
vLLM prompt_logprobs top-k and serves per-position results over a local
UNIX socket so the torchrun student ranks can request batch scoring.

Protocol: one client at a time, frames are 8-byte little-endian length
prefixed UTF-8 JSON objects.
  request  : {"type": "score", "top_k": 20, "sequences": [[int, ...], ...]}
  response : {"ok": true, "batch_seconds": float, "peak_reserved_gib": float,
              "results": [[position, ...], ...]}
  position : {"token_id", "logprob", "actual_token_rank",
              "extra_actual_token_entry", "top_token_ids", "top_logprobs"}
  ping     : {"type": "ping"} -> {"ok": true, "device": str}

Requires VLLM_USE_V1=0 and VLLM_ATTENTION_BACKEND=XFORMERS in the
environment (set by the launcher), matching the verified smoke config.
"""

import argparse
import base64
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

WORKSPACE = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE))

from teacher_scores import TOP_K, teacher_position  # noqa: E402  (same scoring semantics as the verified smoke)


def read_frame(conn):
    header = b""
    while len(header) < 8:
        chunk = conn.recv(8 - len(header))
        if not chunk:
            return None
        header += chunk
    (length,) = struct.unpack("<Q", header)
    if length > 1 << 30:
        raise ValueError(f"frame too large: {length}")
    body = bytearray()
    while len(body) < length:
        chunk = conn.recv(min(1 << 20, length - len(body)))
        if not chunk:
            raise ValueError("connection closed mid-frame")
        body.extend(chunk)
    return json.loads(body)


def write_frame(conn, payload, fast_json=False):
    if fast_json:
        import orjson

        body = orjson.dumps(payload)
    else:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
    conn.sendall(struct.pack("<Q", len(body)) + body)


def score_batch(teacher, sequences, prompt_lengths, top_k):
    import torch
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=top_k, detokenize=False)
    start = time.monotonic()
    results = teacher.generate(
        [{"prompt_token_ids": list(ids)} for ids in sequences], params, use_tqdm=False
    )
    batch_seconds = time.monotonic() - start
    scored = []
    for seq_index, ((sequence, prompt_length), result) in enumerate(
        zip(zip(sequences, prompt_lengths), results, strict=True)
    ):
        sequence = list(sequence)
        if result.prompt_token_ids != sequence or len(result.prompt_logprobs) != len(sequence):
            raise ValueError(f"teacher token mismatch for sequence {seq_index}")
        positions = []
        for token_id, logprobs in zip(sequence[prompt_length:], result.prompt_logprobs[prompt_length:], strict=True):
            try:
                positions.append(teacher_position(logprobs, token_id))
            except ValueError as exc:
                raise ValueError(f"sequence {seq_index}: {exc}") from exc
        scored.append(positions)
    # vLLM V0 prompt_logprobs materializes full-vocab logits per request and
    # the torch caching allocator retains one buffer per distinct sequence
    # length; release them so many differently-shaped requests cannot exhaust
    # the memory left outside the engine pool.
    torch.cuda.empty_cache()
    return scored, batch_seconds


class SaveNextTokenLogits:
    def __init__(self, path):
        self.path = path

    def __call__(self, output_tokens, logits):
        import numpy as np

        if output_tokens:
            raise ValueError("full-vocabulary probe must score the first next token")
        np.save(self.path, logits.detach().float().cpu().numpy(), allow_pickle=False)
        return logits


def score_full_vocabulary(teacher, sequences):
    import numpy as np
    import torch
    from vllm import SamplingParams

    if not 1 <= len(sequences) <= 48:
        raise ValueError("full-vocabulary audit requires between 1 and 48 prefixes")
    with TemporaryDirectory(prefix="opd-teacher-audit-") as temporary:
        outputs = [Path(temporary) / f"{index}.npy" for index in range(len(sequences))]
        params = [SamplingParams(temperature=0.0, max_tokens=1, detokenize=False,
                                 logits_processors=[SaveNextTokenLogits(path)]) for path in outputs]
        teacher.generate([{"prompt_token_ids": ids} for ids in sequences], params, use_tqdm=False)
        logits = np.stack([np.load(path, allow_pickle=False) for path in outputs]).astype("<f4", copy=False)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite teacher audit logits")
    torch.cuda.empty_cache()
    return {"ok": True, "shape": list(logits.shape), "logits_f32": base64.b64encode(logits.tobytes()).decode("ascii")}


def serve(args):
    import torch
    from vllm import LLM

    start_load = time.monotonic()
    teacher = LLM(
        model=args.model,
        dtype="float16",
        tensor_parallel_size=args.tensor_parallel_size,
        skip_tokenizer_init=True,
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=False,
        enable_chunked_prefill=args.enable_chunked_prefill,
        seed=0,
    )
    load_seconds = time.monotonic() - start_load
    print(f"teacher engine ready in {load_seconds:.2f}s: {torch.cuda.get_device_name(0)}", flush=True)

    if os.path.exists(args.socket):
        os.remove(args.socket)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket)
    os.chmod(args.socket, 0o600)
    server.listen(1)
    Path(args.ready_file).write_text(
        json.dumps(
            {
                "ready": True,
                "socket": args.socket,
                "model": args.model,
                "load_seconds": load_seconds,
                "tensor_parallel_size": args.tensor_parallel_size,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "max_num_seqs": args.max_num_seqs,
                "device": torch.cuda.get_device_name(0),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"teacher listening on {args.socket}", flush=True)

    try:
        while True:
            conn, _ = server.accept()
            with conn:
                while True:
                    request = read_frame(conn)
                    if request is None:
                        break
                    if request.get("type") == "ping":
                        write_frame(
                            conn,
                            {
                                "ok": True,
                                "device": torch.cuda.get_device_name(0),
                                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                            },
                        )
                        continue
                    if request.get("type") == "full_vocab_audit":
                        try:
                            write_frame(conn, score_full_vocabulary(teacher, request["sequences"]), fast_json=True)
                        except Exception as exc:
                            write_frame(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                        continue
                    if request.get("type") != "score":
                        write_frame(conn, {"ok": False, "error": f"unknown request type: {request.get('type')}"})
                        continue
                    sequences = request["sequences"]
                    top_k = int(request.get("top_k", TOP_K))
                    try:
                        scored, batch_seconds = score_batch(teacher, sequences, request["prompt_lengths"], top_k)
                        write_frame(
                            conn,
                            {
                                "ok": True,
                                "batch_seconds": batch_seconds,
                                "n_sequences": len(sequences),
                                "n_positions": sum(len(positions) for positions in scored),
                                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                                "results": scored,
                            },
                            fast_json=request.get("fast_json") is True,
                        )
                    except Exception as exc:  # report scoring failures to the client
                        write_frame(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        server.close()
        try:
            os.remove(args.socket)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=1024,
        help="Prefill chunk size. vLLM V0 materializes several [chunk, vocab] fp32 "
        "tensors for prompt_logprobs; 1024 bounds that peak so long sequences fit "
        "beside a 16.4GB fp16 teacher. Verified bit-exact run-to-run and within "
        "~2e-3 (median) of the unchunked path on this stack.",
    )
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    serve(args)


if __name__ == "__main__":
    main()
