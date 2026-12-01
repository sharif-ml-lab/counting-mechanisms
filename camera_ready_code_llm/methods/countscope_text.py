#!/usr/bin/env python3
"""Patch source word activations into text CountScope prompts."""

import argparse
import csv
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__ in (None, ""):
    # Allow `python camera_ready_code_llm/methods/countscope_text.py` (as in the README).
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from camera_ready_code_llm.data.free_form_apples import BASES, build_context


COUNT_PREFIX = (
    "Answer with just a number only.\n"
    "Question: How many apples are in the following text? "
    "Count them and give me just the final answer.\n"
    "Text:\n"
)


def apply_chat_template(tokenizer, content: str) -> str:
    messages = [{"role": "user", "content": content}]
    if not hasattr(tokenizer, "apply_chat_template"):
        return content
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def word_spans(text: str, word: str) -> List[Tuple[int, int]]:
    pattern = re.compile(rf"\b{re.escape(word)}\b", flags=re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def make_prompt(tokenizer, context: str, word: str = "apple") -> Tuple[str, List[Tuple[int, int]]]:
    content = COUNT_PREFIX + context
    prompt = apply_chat_template(tokenizer, content)
    content_start = prompt.index(content)
    context_start = content_start + len(COUNT_PREFIX)
    spans = [(context_start + a, context_start + b) for a, b in word_spans(context, word)]
    return prompt, spans


def token_indices_for_spans(offset_mapping, spans: List[Tuple[int, int]]) -> List[List[int]]:
    per_span = []
    for start, end in spans:
        hits = []
        for i, (tok_start, tok_end) in enumerate(offset_mapping):
            if tok_start == tok_end == 0:
                continue
            if max(tok_start, start) < min(tok_end, end):
                hits.append(i)
        per_span.append(hits)
    return per_span


def decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "transformer") and hasattr(model.transformer, "layers"):
        return model.transformer.layers
    raise RuntimeError("Could not locate transformer decoder layers.")


@torch.no_grad()
def collect_hidden_states(model, input_ids, attention_mask):
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    return out.hidden_states


@contextmanager
def patch_layers(model, layer_to_pos2vec: Dict[int, Dict[int, torch.Tensor]], end_layer: int):
    handles = []
    blocks = decoder_layers(model)
    end_layer = min(end_layer, len(blocks) - 1)
    eps = 1e-6

    def make_hook(mapping: Dict[int, torch.Tensor]):
        def hook(_, inputs):
            hidden = inputs[0].clone()
            for pos, rep in mapping.items():
                if pos >= hidden.size(1):
                    continue
                rep = rep.to(hidden.device, hidden.dtype)
                scale = hidden[:, pos, :].norm(dim=-1, keepdim=True) / (
                    rep.norm(dim=-1, keepdim=True) + eps
                )
                hidden[:, pos, :] = rep * scale
            return (hidden,) + tuple(inputs[1:])
        return hook

    for layer_idx in range(end_layer + 1):
        mapping = layer_to_pos2vec.get(layer_idx)
        if mapping:
            handles.append(blocks[layer_idx].register_forward_pre_hook(make_hook(mapping)))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def prepare_patch_map(hidden_states, src_pos: int, tgt_pos: int) -> Dict[int, Dict[int, torch.Tensor]]:
    mapping = {}
    for layer_idx, hidden in enumerate(hidden_states):
        mapping[layer_idx] = {tgt_pos: hidden[0, src_pos, :].detach()}
    return mapping


def prob_of_digit(model, tokenizer, prompt_ids: torch.Tensor, digit: int, eos_token_id: int) -> float:
    candidate = tokenizer(str(digit), add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
    candidate.append(eos_token_id)
    seq = prompt_ids.clone()
    logprob = 0.0

    with torch.no_grad():
        for token_id in candidate:
            out = model(input_ids=seq, attention_mask=torch.ones_like(seq), return_dict=True)
            probs = F.softmax(out.logits[:, -1, :], dim=-1)
            p = probs[0, token_id].clamp(min=1e-12)
            logprob += torch.log(p).item()
            seq = torch.cat([seq, torch.tensor([[token_id]], device=seq.device)], dim=-1)

    return float(torch.exp(torch.tensor(logprob)).item())


@torch.no_grad()
def generate_text(model, tokenizer, prompt_ids: torch.Tensor, max_new_tokens: int, eos_token_id: int) -> str:
    out = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
        do_sample=False,
        num_beams=1,
        use_cache=True,
    )
    return tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True).strip()


def load_context_rows(csv_path: str, max_count: int) -> List[dict]:
    if not csv_path:
        return [
            {"base_id": base_id, "gold": count, "context": build_context(base_id, count)}
            for base_id in range(len(BASES))
            for count in range(1, max_count + 1)
        ]

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "context" not in row:
                continue
            gold = row.get("gold") or row.get("true_count") or row.get("src_count") or ""
            rows.append({
                "base_id": row.get("base_id", ""),
                "gold": int(gold) if str(gold).strip().isdigit() else "",
                "context": row["context"],
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run text CountScope on free-form counting contexts.")
    parser.add_argument("--model", required=True, help="Causal LM model id/path.")
    parser.add_argument("--contexts_csv", default="", help="Optional CSV with a context column.")
    parser.add_argument("--out_csv", default="outputs/text_countscope/free_form_patch.csv")
    parser.add_argument("--max_count", type=int, default=5)
    parser.add_argument("--max_digit", type=int, default=9)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--trust_remote_code", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    eos_token_id = tokenizer.eos_token_id or tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if eos_token_id is None or eos_token_id < 0:
        raise RuntimeError("Could not infer eos_token_id.")

    target_prompt, target_spans = make_prompt(tokenizer, "apple")
    target_enc = tokenizer(
        target_prompt,
        return_tensors="pt",
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    target_span_tokens = token_indices_for_spans(target_enc["offset_mapping"][0].tolist(), target_spans)
    if len(target_span_tokens) != 1 or len(target_span_tokens[0]) != 1:
        raise RuntimeError(f"Target apple should map to one token, got {target_span_tokens}.")
    target_pos = target_span_tokens[0][0]
    target_ids = target_enc["input_ids"].to(model.device)

    end_layer = len(decoder_layers(model)) - 1
    rows = load_context_rows(args.contexts_csv, args.max_count)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    fieldnames = [
        "base_id",
        "gold",
        "src_apple_index",
        "src_token_pos",
        "patch_end_layer",
        "generated_text",
        "context",
    ] + [f"p{i}" for i in range(args.max_digit + 1)]

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            source_prompt, source_spans = make_prompt(tokenizer, row["context"])
            source_enc = tokenizer(
                source_prompt,
                return_tensors="pt",
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            source_ids = source_enc["input_ids"].to(model.device)
            source_attn = source_enc["attention_mask"].to(model.device)
            source_span_tokens = token_indices_for_spans(
                source_enc["offset_mapping"][0].tolist(),
                source_spans,
            )
            source_positions = [tokens[0] for tokens in source_span_tokens if tokens]
            if not source_positions:
                continue

            hidden_states = collect_hidden_states(model, source_ids, source_attn)
            for apple_index, source_pos in enumerate(source_positions, start=1):
                patch_map = prepare_patch_map(hidden_states, source_pos, target_pos)
                with patch_layers(model, patch_map, end_layer):
                    out = {
                        "base_id": row["base_id"],
                        "gold": row["gold"],
                        "src_apple_index": apple_index,
                        "src_token_pos": source_pos,
                        "patch_end_layer": end_layer,
                        "generated_text": generate_text(
                            model,
                            tokenizer,
                            target_ids,
                            args.max_new_tokens,
                            eos_token_id,
                        ),
                        "context": row["context"],
                    }
                    for digit in range(args.max_digit + 1):
                        out[f"p{digit}"] = prob_of_digit(
                            model,
                            tokenizer,
                            target_ids,
                            digit,
                            eos_token_id,
                        )
                writer.writerow(out)
            print(f"[OK] base_id={row['base_id']} gold={row['gold']} patched={len(source_positions)}")

    print(f"[DONE] wrote {args.out_csv}")


if __name__ == "__main__":
    main()
