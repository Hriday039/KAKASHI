"""Model-agnostic LLM back-ends (research-plan feature A8).

* ``OpenAICompatLLM``: OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio, ...
* ``HFChatLLM``: local transformers chat model (CPU or GPU).
* ``ScriptedLLM``: deterministic responses for unit tests ONLY. Experiments
  refuse to use it unless ``allow_scripted=True`` and they then stamp every
  output as not-a-result.

Every call is traced (prompt, response, latency, tokens) for feature A7.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class LLMTrace:
    model: str
    messages: list[dict]
    response: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class LLM:
    name: str = "llm"
    traces: list[LLMTrace] = field(default_factory=list)
    is_scripted: bool = False

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float = 0.0,
             max_tokens: int = 256, seed: int | None = None) -> str:  # pragma: no cover
        raise NotImplementedError

    def chat_json(self, messages: list[dict], **kw) -> dict:
        txt = self.chat(messages, json_mode=True, **kw)
        return parse_json_loose(txt)


def parse_json_loose(txt: str) -> dict:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {}


@dataclass
class OpenAICompatLLM(LLM):
    model: str = "gpt-4o"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    azure: bool = False

    def __post_init__(self):
        if self.azure:
            from openai import AzureOpenAI
            self._c = AzureOpenAI(api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                                  api_version=os.getenv("AZURE_OPENAI_CHAT_API_VERSION", "2024-08-01-preview"),
                                  azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"))
        else:
            from openai import OpenAI
            self._c = OpenAI(base_url=self.base_url, api_key=os.getenv(self.api_key_env, "EMPTY"))
        self.name = self.model

    def chat(self, messages, json_mode=False, temperature=0.0, max_tokens=256, seed=None):
        kw: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature,
                              "max_tokens": max_tokens}
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        if seed is not None:
            kw["seed"] = seed
        t0 = time.perf_counter()
        r = self._c.chat.completions.create(**kw)
        out = r.choices[0].message.content or ""
        u = getattr(r, "usage", None)
        self.traces.append(LLMTrace(self.model, messages, out, time.perf_counter() - t0,
                                    getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None)))
        return out


@dataclass
class HFChatLLM(LLM):
    hf_id: str = "Qwen/Qwen3-0.6B"
    device: str | None = None

    def __post_init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.hf_id, token=os.getenv("HF_TOKEN"))
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._m = AutoModelForCausalLM.from_pretrained(self.hf_id, dtype=dtype, token=os.getenv("HF_TOKEN"))
        self._m.to(self.device).eval()
        self.name = self.hf_id.split("/")[-1]

    def chat(self, messages, json_mode=False, temperature=0.0, max_tokens=256, seed=None):
        import torch
        msgs = [dict(m) for m in messages]
        if json_mode:
            msgs[-1]["content"] += "\nRespond with a single JSON object and nothing else."
        kw = {"enable_thinking": False} if "qwen3" in self.hf_id.lower() else {}
        try:
            prompt = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        except TypeError:
            prompt = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self._tok(prompt, return_tensors="pt").to(self.device)
        if seed is not None:
            torch.manual_seed(seed)
        gen = dict(max_new_tokens=max_tokens, pad_token_id=self._tok.eos_token_id)
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen.update(do_sample=False)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._m.generate(**enc, **gen)
        txt = self._tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        self.traces.append(LLMTrace(self.name, messages, txt, time.perf_counter() - t0,
                                    int(enc["input_ids"].shape[1]), int(out.shape[1] - enc["input_ids"].shape[1])))
        return txt


@dataclass
class ScriptedLLM(LLM):
    """Unit-test double. ``fn(messages) -> str``."""
    fn: Callable[[list[dict]], str] = lambda m: "{}"
    is_scripted: bool = True

    def chat(self, messages, json_mode=False, temperature=0.0, max_tokens=256, seed=None):
        out = self.fn(messages)
        self.traces.append(LLMTrace("scripted", messages, out, 0.0))
        return out


def make_llm(spec: str | None) -> LLM | None:
    """``spec`` examples: ``hf:Qwen/Qwen3-1.7B``, ``openai:gpt-4o``,
    ``vllm:google/gemma-3-27b-it@http://localhost:8000/v1``, ``azure:<deployment>``."""
    if not spec or spec == "none":
        return None
    kind, _, rest = spec.partition(":")
    if kind == "hf":
        return HFChatLLM(hf_id=rest)
    if kind == "openai":
        return OpenAICompatLLM(model=rest)
    if kind == "azure":
        return OpenAICompatLLM(model=rest or os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o"), azure=True)
    if kind in ("vllm", "ollama"):
        model, _, url = rest.partition("@")
        url = url or ("http://localhost:8000/v1" if kind == "vllm" else "http://localhost:11434/v1")
        return OpenAICompatLLM(model=model, base_url=url, api_key_env="VLLM_API_KEY")
    raise ValueError(spec)
