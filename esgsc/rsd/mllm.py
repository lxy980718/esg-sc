# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Multiple-choice scoring with a Qwen-VL family MLLM (option-letter likelihood, shared-prefix KV cache).

One frame = images + optional context text (the shared prefix) + 34 questions (the suffixes). The prefix is
encoded once; its KV cache is replicated across the question batch and each question is scored by the
next-token distribution over the option letters.
"""
import copy
import time

import torch

LETTERS = "ABCDEFGHIJ"
MARK = "␞Q␞"


def mc_suffix(question, options):
    lines = [f"Question: {question}", "Options:"]
    lines += [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
    lines.append("Answer with the option's letter from the given choices directly.")
    return "\n".join(lines)


def _repeat_cache(cache, n):
    if n == 1:
        return cache
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(n)
        return cache
    from transformers import DynamicCache
    legacy = tuple((k.repeat_interleave(n, 0), v.repeat_interleave(n, 0)) for k, v in cache.to_legacy_cache())
    return DynamicCache.from_legacy_cache(legacy)


class MCScorer:
    def __init__(self, model_id, dtype="fp16", device_map="cuda:0", vision_fp32=False, max_memory=None,
                 min_pixels=None, max_pixels=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        kw = {}
        if min_pixels:
            kw["min_pixels"] = min_pixels
        if max_pixels:
            kw["max_pixels"] = max_pixels
        self.proc = AutoProcessor.from_pretrained(model_id, **kw)
        self.tok = self.proc.tokenizer
        td = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=td, attn_implementation="sdpa", device_map=device_map,
            **({"max_memory": max_memory} if max_memory else {})).eval()
        self.inner = self.model.model
        if vision_fp32:
            self.inner.visual.float()
        self.device = self.model.get_input_embeddings().weight.device
        self.letter_ids = [self.tok.convert_tokens_to_ids(c) for c in LETTERS]
        assert all(isinstance(i, int) and i >= 0 for i in self.letter_ids), self.letter_ids

    # ---- prompt -------------------------------------------------------------------------------------------
    def split_prompt(self, image_labels, context, suffix):
        content = []
        for lab in image_labels:
            content.append({"type": "text", "text": f"{lab}:\n"})
            content.append({"type": "image"})
            content.append({"type": "text", "text": "\n"})
        if context:
            content.append({"type": "text", "text": context.rstrip() + "\n"})
        content.append({"type": "text", "text": MARK + suffix})
        msgs = [{"role": "user", "content": content}]
        full = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pre, suf = full.split(MARK)
        return pre, suf

    def _prefix_inputs(self, pre, images):
        if images:
            enc = self.proc(text=[pre], images=images, return_tensors="pt")
        else:
            enc = self.proc(text=[pre], return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    # ---- scoring -----------------------------------------------------------------------------------------
    @torch.inference_mode()
    def score(self, images, image_labels, context, questions, chunk=34):
        """questions: list of {"question", "options", ...}. Returns list of dicts with letter probabilities."""
        t0 = time.time()
        sufs = []
        pre = None
        for q in questions:
            p, s = self.split_prompt(image_labels, context, mc_suffix(q["question"], q["options"]))
            assert pre is None or p == pre
            pre = p
            sufs.append(s)
        enc = self._prefix_inputs(pre, images)
        out = self.model(**enc, use_cache=True, logits_to_keep=1)
        base_cache = out.past_key_values
        P = enc["input_ids"].shape[1]
        rope_delta = self.inner.rope_deltas
        res = []
        for c0 in range(0, len(questions), chunk):
            qs, ss = questions[c0:c0 + chunk], sufs[c0:c0 + chunk]
            cache = copy.deepcopy(base_cache) if c0 + chunk < len(questions) else base_cache
            se = self.tok(ss, add_special_tokens=False, padding=True, padding_side="right", return_tensors="pt")
            ids, am_s = se["input_ids"].to(self.device), se["attention_mask"].to(self.device)
            B, S = ids.shape
            cache = _repeat_cache(cache, B)
            am = torch.cat([torch.ones(B, P, dtype=am_s.dtype, device=self.device), am_s], 1)
            cpos = torch.arange(P, P + S, device=self.device)
            pos = (torch.arange(S, device=self.device) + P + rope_delta.to(self.device).view(-1)[0]).view(1, 1, S)
            pos = pos.expand(3, B, S)
            o = self.model(input_ids=ids, attention_mask=am, past_key_values=cache, cache_position=cpos,
                           position_ids=pos, use_cache=True)
            last = am_s.sum(1) - 1
            logits = o.logits[torch.arange(B, device=self.device), last].float()
            res += self._pack(qs, logits)
            del o, cache
        dt = time.time() - t0
        for r in res:
            r["sec_per_frame"] = dt
        return res

    def _pack(self, qs, logits):
        out = []
        finite = torch.isfinite(logits).all(1)
        lsm = torch.log_softmax(logits, -1)
        top = logits.argmax(-1)
        for i, q in enumerate(qs):
            k = len(q["options"])
            ids = self.letter_ids[:k]
            ll = lsm[i, ids]
            pr = torch.softmax(ll, 0)
            j = int(pr.argmax())
            out.append({"question_id": q.get("question_id"), "n_opt": k,
                        "letter_logits": logits[i, ids].tolist(), "probs": pr.tolist(), "pred_idx": j,
                        "pred": q["options"][j], "letter_mass": float(ll.exp().sum()),
                        "top_is_letter": int(int(top[i]) in ids), "finite": bool(finite[i])})
        return out
