import argparse
import json
import math
import os

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info



def compute_activation_context(model, base_inputs, activation_info_layer):
    with torch.inference_mode():
        outputs = model(
            **base_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

    image_token_id = model.config.image_token_id
    visual_mask = base_inputs["input_ids"][0] == image_token_id
    visual_hidden = outputs.hidden_states[activation_info_layer][0][visual_mask]

    if visual_hidden.shape[0] <= 1:
        raise RuntimeError("Insufficient image tokens for activation calculation.")

    lm_head = model.get_output_embeddings()
    token_logits = (visual_hidden @ lm_head.weight.T).transpose(0, 1).float()

    probs = torch.softmax(token_logits, dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-20))).sum(dim=-1)
    entropy = entropy / math.log(visual_hidden.shape[0])

    return entropy, outputs.logits[:, -1, :]


def greedy_generate(
    model, processor, base_inputs, max_new_tokens,
    activation_alpha, activation_info_layer, activation_threshold,
):
    input_ids = base_inputs["input_ids"].clone()
    attention_mask = base_inputs["attention_mask"].clone()

    entropy, logits = compute_activation_context(
        model, base_inputs, activation_info_layer
    )

    eos = processor.tokenizer.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    generated = []
    gate_trace = []

    for step in range(max_new_tokens):
        original_token = int(logits.argmax(dim=-1).item())
        token_entropy = float(entropy[original_token].item())
        apply_gate = token_entropy > activation_threshold

        adjusted_logits = logits
        if apply_gate:
            adjusted_logits = logits - (
                activation_alpha * entropy.unsqueeze(0).to(logits.dtype)
            )

        next_id = int(adjusted_logits.argmax(dim=-1).item())
        generated.append(next_id)

        gate_trace.append({
            "step": step,
            "original_token_id": original_token,
            "entropy": token_entropy,
            "gate_applied": apply_gate,
            "selected_token_id": next_id,
        })

        if next_id in eos_ids:
            break

        input_ids = torch.cat([
            input_ids,
            torch.tensor([[next_id]], device=input_ids.device),
        ], dim=-1)
        attention_mask = torch.cat([
            attention_mask,
            torch.ones((1, 1), device=attention_mask.device,
                       dtype=attention_mask.dtype),
        ], dim=-1)

        step_inputs = dict(base_inputs)
        step_inputs["input_ids"] = input_ids
        step_inputs["attention_mask"] = attention_mask

        with torch.inference_mode():
            outputs = model(
                **step_inputs,
                use_cache=False,
                return_dict=True,
            )
        logits = outputs.logits[:, -1, :]

    answer = processor.batch_decode(
        [generated],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return answer, gate_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--attn_implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="sdpa",
    )
    parser.add_argument("--activation_alpha", type=float, default=0.5)
    parser.add_argument("--activation_info_layer", type=int, default=-1)
    parser.add_argument("--activation_threshold", type=float, default=0.5)
    args = parser.parse_args()

    with open(args.input) as f:
        records = json.load(f)

    if args.num_samples is not None:
        records = records[:args.num_samples]

    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(
        args.model_id, trust_remote_code=True
    )

    print("Loading R1-Onevision model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    ).to(args.device).eval()

    results = []

    for index, record in enumerate(records, 1):
        image_id = record["image_id"]
        image_path = os.path.join(args.image_root, image_id)
        question = record["instruction"]

        if not os.path.isfile(image_path):
            raise FileNotFoundError(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {
                        "type": "text",
                        "text": (
                            "Hint: Please answer the question and provide "
                            "the final answer at the end. Question: "
                            + question
                        ),
                    },
                ],
            }
        ]

        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(args.device)

        answer, gate_trace = greedy_generate(
            model=model,
            processor=processor,
            base_inputs=dict(inputs),
            max_new_tokens=args.max_new_tokens,
            activation_alpha=args.activation_alpha,
            activation_info_layer=args.activation_info_layer,
            activation_threshold=args.activation_threshold,
        )

        raw_answer = answer.strip()
        formatted_answer = raw_answer

        if raw_answer.startswith("<think>") and "</think>" in raw_answer:
            inner = raw_answer[len("<think>"):raw_answer.rfind("</think>")].strip()
            marker = "**Answer:**"

            if marker in inner:
                reasoning, final_answer = inner.split(marker, 1)
                formatted_answer = (
                    f"<think>{reasoning.strip()}</think>"
                    f"<answer>{final_answer.strip()}</answer>"
                )

        results.append(
            {
                "image_src": image_id,
                "question": question,
                "model_answer": formatted_answer,
                "model_answer_raw": raw_answer,
                "activation_gate_trace": gate_trace,
            }
        )

        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)

        print(f"[{index}/{len(records)}] Completed: {image_id}")

        del inputs, gate_trace
        torch.cuda.empty_cache()

    print(f"Finished. Results saved to: {args.output}")


if __name__ == "__main__":
    main()
