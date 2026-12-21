import argparse
import json
import os

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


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

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
            )

        generated_ids_trimmed = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                inputs.input_ids, generated_ids
            )
        ]

        answer = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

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
            }
        )

        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)

        print(f"[{index}/{len(records)}] Completed: {image_id}")

        del inputs, generated_ids, generated_ids_trimmed
        torch.cuda.empty_cache()

    print(f"Finished. Results saved to: {args.output}")


if __name__ == "__main__":
    main()
