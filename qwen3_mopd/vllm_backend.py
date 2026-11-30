from __future__ import annotations

import threading

from .chat_types import ChatCompletion


class VLLMChatBackend:
    def __init__(
        self,
        model_path: str,
        *,
        tokenizer_path: str | None = None,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.6,
        max_model_len: int = 4096,
        enable_thinking: bool = False,
        enforce_eager: bool = False,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._model_path = model_path
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
        self._llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path or model_path,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
        self._sampling_params_class = SamplingParams
        self._enable_thinking = enable_thinking
        self._lock = threading.Lock()
        stop_token_ids = {
            self._tokenizer.eos_token_id,
            self._tokenizer.convert_tokens_to_ids("<|im_end|>"),
            self._tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        }
        self._stop_token_ids = sorted(
            token_id for token_id in stop_token_ids if isinstance(token_id, int)
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> ChatCompletion:
        return self.chat_batch(
            [messages],
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )[0]

    def chat_batch(
        self,
        messages: list[list[dict[str, str]]],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[ChatCompletion]:
        if not messages:
            return []
        prompts = [
            self._tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._enable_thinking,
            )
            for conversation in messages
        ]
        sampling_params = self._sampling_params_class(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop_token_ids=self._stop_token_ids,
        )
        with self._lock:
            request_outputs = self._llm.generate(
                prompts, sampling_params, use_tqdm=False
            )
        results = []
        for request_output in request_outputs:
            completion = request_output.outputs[0]
            prompt_tokens = len(request_output.prompt_token_ids or [])
            completion_tokens = len(completion.token_ids)
            results.append(
                ChatCompletion(
                    content=completion.text,
                    reasoning_content=None,
                    finish_reason=completion.finish_reason,
                    model=model,
                    usage={
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                )
            )
        return results
