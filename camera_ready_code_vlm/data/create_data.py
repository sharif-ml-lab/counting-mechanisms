#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Generate model-verified grid-counting datasets for synthetic circles."""

import os
import csv
import argparse
import random
from typing import List, Tuple

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ============================ CONFIG ============================
PATCH_SIZE = 28
GRID_SIZE = 12
RADIUS = 10
STROKE_W = 3
BG = (255, 255, 255)
FG = (0, 0, 0)
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
QUESTION = "How many circles exist in the image? Answer with a single integer only."
# ================================================================


def load_model_and_processor(model_path: str):
    """Load local Qwen2.5-VL model and processor."""
    print(f"Loading model from: {model_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager"
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    print("Model loaded successfully.")
    return model, processor


def extract_first_integer(text: str, default: int = 0) -> int:
    """Extract first integer from text."""
    import re
    m = re.search(r"\d+", text or "")
    return int(m.group(0)) if m else default


def ask_model_count(model, processor, image: Image.Image) -> int:
    """Ask model to count circles."""
    device = next(model.parameters()).device
    tok = processor.tokenizer

    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], padding=True, return_tensors="pt")

    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)

    with torch.inference_mode():
        gen = model.generate(**batch, max_new_tokens=1, do_sample=False, return_dict_in_generate=True)
    cont_ids = gen.sequences[0, batch["input_ids"].shape[1]:]
    output_text = tok.decode(cont_ids, skip_special_tokens=True).strip()
    return extract_first_integer(output_text, 0)


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Compute Manhattan distance."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def is_valid_layout(points: List[Tuple[int, int]], min_dist: int) -> bool:
    """Check Manhattan distance constraint between all points."""
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if manhattan_distance(points[i], points[j]) < min_dist:
                return False
    return True


def generate_layout_inner_region(
    num_objects: int,
    min_dist: int,
    max_attempts: int = 100_000,
) -> List[Tuple[int, int]]:
    """Generate layout inside inner 10x10 region (no borders)."""
    valid_positions = [(r, c) for r in range(1, 11) for c in range(1, 11)]
    for _ in range(max_attempts):
        selected = random.sample(valid_positions, num_objects)
        if is_valid_layout(selected, min_dist):
            return selected
    # Dense layouts are almost never hit by uniform sampling; search for one
    # with randomized backtracking instead (exhaustive, so it also detects
    # impossible settings such as 9 circles at distance 6).
    cells = list(valid_positions)
    random.shuffle(cells)

    def extend(start: int, chosen: List[Tuple[int, int]]):
        if len(chosen) == num_objects:
            return chosen
        for j in range(start, len(cells)):
            if len(chosen) + len(cells) - j < num_objects:
                break
            if all(manhattan_distance(cells[j], prev) >= min_dist for prev in chosen):
                found = extend(j + 1, chosen + [cells[j]])
                if found:
                    return found
        return None

    found = extend(0, [])
    if found:
        return found
    raise RuntimeError(
        f"Could not place {num_objects} circles in the inner 10x10 grid "
        f"with Manhattan distance >= {min_dist}."
    )


def render_image(positions: List[Tuple[int, int]]) -> Image.Image:
    """Render hollow circles at given grid positions."""
    img_size = GRID_SIZE * PATCH_SIZE
    img = Image.new("RGB", (img_size, img_size), BG)
    draw = ImageDraw.Draw(img)
    for (r, c) in positions:
        cx = c * PATCH_SIZE + PATCH_SIZE // 2
        cy = r * PATCH_SIZE + PATCH_SIZE // 2
        bbox = [cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS]
        draw.ellipse(bbox, outline=FG, width=STROKE_W)
    return img


def generate_verified_dataset(
    root_dir: str,
    manhattan_distances: List[int],
    object_counts: List[int],
    num_samples: int,
    model_id: str = DEFAULT_MODEL_ID,
):
    """Main entry: generate dataset for all distances and counts."""
    os.makedirs(root_dir, exist_ok=True)
    model, processor = load_model_and_processor(model_id)

    for dist in manhattan_distances:
        dist_dir = os.path.join(root_dir, f"{dist}")
        os.makedirs(dist_dir, exist_ok=True)
        print(f"\n=== Manhattan distance = {dist} ===")

        for count in object_counts:
            count_dir = os.path.join(dist_dir, f"{count:02d}")
            os.makedirs(count_dir, exist_ok=True)
            csv_path = os.path.join(count_dir, f"verified_{count:02d}_circles.csv")

            writer = csv.writer(open(csv_path, "w", newline="", encoding="utf-8"))
            writer.writerow(["image_name", "object_count", "patch_positions"])

            print(f"\nGenerating {num_samples} samples → distance {dist}, count {count}")

            verified = 0
            attempts = 0

            while verified < num_samples:
                attempts += 1
                layout = generate_layout_inner_region(count, dist)
                img = render_image(layout)
                pred = ask_model_count(model, processor, img)

                if pred == count:
                    img_name = f"img_{count:02d}_{verified+1:03d}.png"
                    img.save(os.path.join(count_dir, img_name))
                    patch_list = [(r * GRID_SIZE + c) + 1 for (r, c) in layout]
                    writer.writerow([img_name, count, patch_list])
                    print(f" [OK] {img_name} → predicted {pred}")
                    verified += 1
                else:
                    print(f" [FAIL] predicted {pred} (expected {count})")

            print(f" → Finished: {verified}/{num_samples} verified images saved.")
    print("\n✅ All datasets generated successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a verified synthetic counting dataset.")
    parser.add_argument("--root_dir", default="verified_multi_distance_dataset")
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID, help="Hugging Face model id or local model path.")
    parser.add_argument("--manhattan_distances", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--object_counts", type=int, nargs="+", default=list(range(5, 10)))
    parser.add_argument("--num_samples", type=int, default=200)
    args = parser.parse_args()

    generate_verified_dataset(
        root_dir=args.root_dir,
        manhattan_distances=args.manhattan_distances,
        object_counts=args.object_counts,
        num_samples=args.num_samples,
        model_id=args.model_id,
    )
