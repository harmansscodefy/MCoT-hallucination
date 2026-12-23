import argparse
import json
import math
import os
import torch
from tqdm import tqdm

from generate_chair import (
    load_model_and_processor, load_records, resolve_image_path,
    prepare_inputs, compute_activation_context, maybe_apply_activation,
    get_eos_token_ids
)


def get_logits(model, base, generated):
    ids = base["input_ids"]
    mask = base["attention_mask"]

    if generated:
        extra = torch.tensor([generated], device=ids.device, dtype=ids.dtype)
        ids = torch.cat([ids, extra], dim=-1)
        mask = torch.cat([
            mask,
            torch.ones_like(extra, device=mask.device)
        ], dim=-1)

    inputs = dict(base)
    inputs["input_ids"] = ids
    inputs["attention_mask"] = mask

    with torch.no_grad():
        out = model(**inputs, use_cache=False, return_dict=True)

    return out.logits[:, -1, :]


def adjust(logits, entropy, alpha, threshold):
    if alpha is None:
        return logits
    token = int(logits.argmax(-1).item())
    if threshold is None or entropy[token] > threshold:
        logits = logits - alpha * entropy.unsqueeze(0).to(logits.dtype)
    return logits


def generate(model, processor, base, strategy, max_tokens,
             alpha, threshold, top_p, temperature, num_beams):

    context = None
    if alpha is not None:
        context = compute_activation_context(model, base, -1)

    entropy = context.entropy_vec if context is not None else None
    eos = get_eos_token_ids(processor.tokenizer)

    def step(tokens):
        logits = get_logits(model, base, tokens)
        if entropy is not None:
            logits = adjust(logits, entropy, alpha, threshold)
        return logits[0].float()

    if strategy == "beam":
        beams = [([], 0.0, False)]
        for _ in range(max_tokens):
            candidates = []
            for tokens, score, ended in beams:
                if ended:
                    candidates.append((tokens, score, True))
                    continue
                logits = step(tokens)
                log_probs = torch.log_softmax(logits, dim=-1)
                values, indices = torch.topk(log_probs, num_beams)
                for value, index in zip(values.tolist(), indices.tolist()):
                    new_tokens = tokens + [index]
                    candidates.append((
                        new_tokens, score + value, index in eos
                    ))
            beams = sorted(
                candidates, key=lambda x: x[1], reverse=True
            )[:num_beams]
            if all(x[2] for x in beams):
                break
        tokens = beams[0][0]

    else:
        tokens = []
        for _ in range(max_tokens):
            logits = step(tokens)
            if strategy == "greedy":
                next_id = int(logits.argmax().item())
            else:
                logits = logits / temperature
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True
                )
                probs = torch.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)
                remove = cumulative - probs > top_p
                sorted_logits[remove] = float("-inf")
                filtered = torch.full_like(logits, float("-inf"))
                filtered.scatter_(0, sorted_indices, sorted_logits)
                next_id = int(torch.multinomial(
                    torch.softmax(filtered, dim=-1), 1
                ).item())

            tokens.append(next_id)
            if next_id in eos:
                break

    return processor.tokenizer.decode(
        tokens, skip_special_tokens=True
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--model_id", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--strategy", choices=["greedy", "nucleus", "beam"],
                   required=True)
    p.add_argument("--activation", action="store_true")
    p.add_argument("--alpha", type=float, default=0.75)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--top_p", type=float, required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--num_beams", type=int, required=True)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--attn", default="eager")
    args = p.parse_args()

    torch.manual_seed(42)
    model, processor = load_model_and_processor(
        args.model_id, args.attn, args.device
    )
    records = load_records(args.input)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    results = []
    completed_ids = set()

    if os.path.exists(args.output):
        with open(args.output) as f:
            results = json.load(f)
        completed_ids = {str(r["image_id"]) for r in results}

    remaining = [
        r for r in records
        if str(r["image_id"]) not in completed_ids
    ]

    print(f"Already completed: {len(completed_ids)}")
    print(f"Remaining: {len(remaining)}")

    for i, record in enumerate(tqdm(remaining), 1):
        image_id = record["image_id"]
        image_path = resolve_image_path(args.image_root, image_id)
        question = record.get(
            "instruction", "Please help me describe the image in detail."
        )
        base = prepare_inputs(
            processor, image_path, question, str(model.device)
        )

        answer = generate(
            model, processor, base, args.strategy,
            args.max_new_tokens,
            args.alpha if args.activation else None,
            args.threshold if args.activation else None,
            args.top_p, args.temperature, args.num_beams
        )

        results.append({
            **record,
            "model_answer": answer,
            "strategy": args.strategy,
            "activation": args.activation
        })

        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"[{i}/{len(records)}] {image_id}", flush=True)

    print("Saved:", args.output)


if __name__ == "__main__":
    main()
