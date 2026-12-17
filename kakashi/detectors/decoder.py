"""Tiers 1-2: instruction-tuned decoders scored by next-token probability (Eq. 1).

s(x) = P(v+ | T(x)) / (P(v+ | T(x)) + P(v- | T(x)))

No generated text is parsed. Two back-ends:
* ``HFDecoderDetector``: local transformers (CPU or GPU), used for small models
  and for tests.
* ``VLLMDecoderDetector``: any OpenAI-compatible completions endpoint that returns
  ``logprobs`` (vLLM's ``vllm serve``), used for the 4B-32B models.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .base import Detector
from .prompts import DECODER_TEMPLATES, NEG_WORDS, POS_WORDS


def _chat_wrap(tok, user: str) -> str:
    if getattr(tok, "chat_template", None):
        kw = {}
        if "qwen3" in (tok.name_or_path or "").lower():
            kw["enable_thinking"] = False
        try:
            return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                           add_generation_prompt=True, **kw)
        except TypeError:
            return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                           add_generation_prompt=True)
    return user


@dataclass
class HFDecoderDetector(Detector):
    hf_id: str = "Qwen/Qwen3-0.6B"
    batch_size: int = 8
    device: str | None = None
    dtype: str = "auto"
    load_in_4bit: bool = False
    _model = None
    _tok = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.hf_id, token=os.getenv("HF_TOKEN"))
        self._tok.padding_side = "left"
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        kw = {"token": os.getenv("HF_TOKEN")}
        if self.device == "cuda":
            kw["dtype"] = torch.bfloat16      # paper: bf16 for every model
            kw["device_map"] = "auto"
        else:
            kw["dtype"] = torch.float32
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self._model = AutoModelForCausalLM.from_pretrained(self.hf_id, **kw)
        if self.device != "cuda":
            self._model.to(self.device)
        self._model.eval()
        self._pos_ids = self._first_token_ids(POS_WORDS)
        self._neg_ids = self._first_token_ids(NEG_WORDS)

    def _first_token_ids(self, words: list[str]) -> list[int]:
        ids = set()
        for w in words:
            for variant in (w, " " + w):
                t = self._tok.encode(variant, add_special_tokens=False)
                if t:
                    ids.add(t[0])
        return sorted(ids)

    def score(self, lines: Sequence[str], prompt_id: int = 0) -> np.ndarray:
        import torch
        self._load()
        tmpl = DECODER_TEMPLATES[prompt_id]
        order = np.argsort([len(str(l)) for l in lines], kind="stable")   # length-bucketed batches
        res = np.zeros(len(lines))
        lines = [lines[j] for j in order]
        out = np.zeros(len(lines))
        for i in range(0, len(lines), self.batch_size):
            prompts = [_chat_wrap(self._tok, tmpl.format(line=str(l)[:500])) for l in lines[i:i + self.batch_size]]
            enc = self._tok(prompts, return_tensors="pt", padding=True).to(self._model.device)
            with torch.no_grad():
                logits = self._model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            p_pos = torch.logsumexp(lp[:, self._pos_ids], dim=-1)
            p_neg = torch.logsumexp(lp[:, self._neg_ids], dim=-1)
            out[i:i + len(prompts)] = torch.sigmoid(p_pos - p_neg).cpu().numpy()
        res[order] = out
        return res


@dataclass
class VLLMDecoderDetector(Detector):
    """Talks to ``vllm serve <model>`` (OpenAI-compatible) and reads top logprobs."""
    model: str = "google/gemma-3-27b-it"
    base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    top_logprobs: int = 20
    concurrency: int = 32

    def score(self, lines: Sequence[str], prompt_id: int = 0) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        from openai import OpenAI
        from transformers import AutoTokenizer
        client = OpenAI(base_url=self.base_url, api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
        tok = AutoTokenizer.from_pretrained(self.model, token=os.getenv("HF_TOKEN"))
        tmpl = DECODER_TEMPLATES[prompt_id]
        pos = {w.strip().lower() for w in POS_WORDS}
        neg = {w.strip().lower() for w in NEG_WORDS}

        def one(line: str) -> float:
            r = client.completions.create(model=self.model, prompt=_chat_wrap(tok, tmpl.format(line=line[:1000])),
                                          max_tokens=1, temperature=0, logprobs=self.top_logprobs)
            top = r.choices[0].logprobs.top_logprobs[0]
            pp = sum(math.exp(v) for k, v in top.items() if k.strip().lower() in pos)
            pn = sum(math.exp(v) for k, v in top.items() if k.strip().lower() in neg)
            return 0.5 if pp + pn == 0 else pp / (pp + pn)

        with ThreadPoolExecutor(self.concurrency) as ex:
            return np.array(list(ex.map(one, [str(l) for l in lines])))
