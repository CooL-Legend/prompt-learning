"""
Prompt Learning for Image Generation
=====================================
Adapts Arize's prompt learning approach for image generation tasks.
Instead of programmatic rule checks, uses a multimodal LLM-as-judge
to evaluate generated images and produce English critiques.

The loop:
  1. Generate image with current prompt
  2. Multimodal evaluator critiques the output (sees inputs + output)
  3. Metaprompt controller patches the prompt based on critiques
  4. Repeat until quality criteria pass or max loops reached
"""

import io
import json
import os
import time

from google.genai import types
from google.genai.errors import ClientError
from PIL import Image

API_DELAY = 15  # seconds between API calls to avoid rate limits
MAX_RETRIES = 3


def _call_with_retry(fn, callback=None, loop=None):
    """Call fn() with exponential backoff on 429 rate limit errors."""
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except ClientError as e:
            if e.code == 429 and attempt < MAX_RETRIES - 1:
                wait = API_DELAY * (2 ** attempt)
                if callback and loop:
                    callback(loop, "waiting", {"seconds": wait})
                time.sleep(wait)
            else:
                raise

PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompt.txt")

# ─── Quality criteria for pose transfer ──────────────────────

POSE_TRANSFER_CRITERIA = [
    {
        "id": "C1",
        "rule": "Garment details (color, pattern, texture, silhouette, neckline, sleeves, hem) are accurately preserved from the garment image",
    },
    {
        "id": "C2",
        "rule": "The body pose closely matches the pose reference image",
    },
    {
        "id": "C3",
        "rule": "The output has a clean, plain white background with no clutter",
    },
    {
        "id": "C4",
        "rule": "No visual artifacts, distortions, extra limbs, or unnatural body proportions",
    },
    {
        "id": "C5",
        "rule": "The garment fits naturally on the posed figure without floating, clipping, or warping",
    },
    {
        "id": "C6",
        "rule": "No mannequin, hanger, accessories, or watermarks are visible in the output",
    },
]

# ─── Evaluator ───────────────────────────────────────────────

EVALUATOR_SYSTEM = """You are a strict image quality evaluator for a pose transfer system.

You will receive THREE images in order:
1. The garment reference image (source garment)
2. The pose reference image (target pose)
3. The generated output image

And a list of quality criteria to check.

For EACH criterion, carefully compare the output against the inputs and determine if it passes.
Output a JSON object (no markdown, no code fences):
{
    "passed": ["C1", "C3"],
    "failed": [
        {
            "rule_id": "C2",
            "critique": "Detailed explanation of what went wrong and what the correct output should look like"
        }
    ],
    "overall_pass": false
}

Be specific in critiques — describe exactly what is wrong and what should change.
The critiques will be used to improve the generation prompt, so make them actionable."""


def evaluate_output(client, model_id, garment_img, pose_img, output_img):
    """Send all three images to a multimodal evaluator for critique."""

    def img_part(pil_img):
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    criteria_text = "\n".join(
        f"- {c['id']}: {c['rule']}" for c in POSE_TRANSFER_CRITERIA
    )

    content_parts = [
        types.Part.from_text(text="Image 1 — Garment reference:"),
        img_part(garment_img),
        types.Part.from_text(text="Image 2 — Pose reference:"),
        img_part(pose_img),
        types.Part.from_text(text="Image 3 — Generated output:"),
        img_part(output_img),
        types.Part.from_text(
            text=f"Evaluate the generated output against these criteria:\n{criteria_text}"
        ),
    ]

    response = _call_with_retry(lambda: client.models.generate_content(
        model=model_id,
        contents=content_parts,
        config=types.GenerateContentConfig(
            system_instruction=EVALUATOR_SYSTEM,
            max_output_tokens=2048,
        ),
    ))

    raw_text = response.text.strip()

    # Strip markdown fences if present
    text = raw_text
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
        text = text.strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = {
            "passed": [],
            "failed": [
                {
                    "rule_id": "PARSE",
                    "critique": f"Evaluator returned non-JSON. Raw: {text[:500]}",
                }
            ],
            "overall_pass": False,
        }

    n_total = len(POSE_TRANSFER_CRITERIA)
    n_passed = len(result.get("passed", []))
    result["pass_rate"] = n_passed / n_total if n_total else 0
    result.setdefault("overall_pass", n_passed == n_total)
    result["raw_response"] = raw_text
    return result


# ─── Metaprompt Controller ───────────────────────────────────

METAPROMPT = """You are a prompt optimization controller for an image generation system.
Your job is to improve a GENERATION PROMPT based on evaluation feedback.

The generation prompt is sent along with two input images (a garment and a pose reference)
to an image generation model. The goal is to produce a pose-transferred output image.

You will receive:
1. The current generation prompt
2. English critiques from a visual evaluator that compared the output to the inputs

Your job:
- Read each critique carefully
- Determine what instruction(s) to ADD, MERGE, or REWRITE in the prompt
- Be SURGICAL: make the minimum change needed to fix the identified failures
- Do NOT remove existing instructions that are working
- Keep the prompt concise and actionable
- Each instruction should be a clear visual directive the model can follow

IMPORTANT:
- Output ONLY the new prompt text (plain text, no fences, no JSON)
- Do NOT add meta-commentary or explanations about changes
- Keep the prompt focused on visual generation instructions"""


def update_prompt(client, model_id, current_prompt, critiques):
    """Feed critiques to the metaprompt controller to get an improved prompt."""
    critiques_text = "\n\n".join(
        f"Criterion {c['rule_id']} FAILED:\n{c['critique']}" for c in critiques
    )

    response = _call_with_retry(lambda: client.models.generate_content(
        model=model_id,
        contents=(
            f"CURRENT GENERATION PROMPT:\n{current_prompt}\n\n"
            f"EVALUATION CRITIQUES:\n{critiques_text}\n\n"
            f"Output the improved generation prompt:"
        ),
        config=types.GenerateContentConfig(
            system_instruction=METAPROMPT,
            max_output_tokens=2048,
        ),
    ))

    return response.text.strip()


def save_prompt(prompt_text):
    with open(PROMPT_FILE, "w") as f:
        f.write(prompt_text)


# ─── Image generation (reuse from app) ──────────────────────

def generate_image(client, model_id, garment_img, pose_img, prompt):
    """Generate a pose-transferred image."""

    def img_part(pil_img):
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    content_parts = [
        img_part(garment_img),
        img_part(pose_img),
        types.Part.from_text(text=prompt),
    ]

    response = _call_with_retry(lambda: client.models.generate_content(
        model=model_id,
        contents=content_parts,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    ))

    if hasattr(response, "generated_images") and response.generated_images:
        img_bytes = response.generated_images[0].image.image_bytes
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")

    if (
        response.candidates
        and response.candidates[0].content
        and response.candidates[0].content.parts
    ):
        for part in response.candidates[0].content.parts:
            if part.inline_data:
                return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")

    return None


# ─── The Prompt Learning Loop ────────────────────────────────

def run_optimization(client, model_id, garment_img, pose_img, prompt, max_loops=3, callback=None):
    """
    Run the prompt learning loop:
      1. Generate with current prompt
      2. Evaluate output → collect critiques
      3. Feed critiques to metaprompt controller → update prompt
      4. Repeat until all criteria pass or max_loops reached

    callback(loop, event, data) is called for UI updates.
    """
    history = []

    for loop in range(1, max_loops + 1):
        if callback:
            callback(loop, "start", {"prompt": prompt})

        # Generate
        if loop > 1:
            if callback:
                callback(loop, "waiting", {"seconds": API_DELAY})
            time.sleep(API_DELAY)
        output_img = generate_image(client, model_id, garment_img, pose_img, prompt)
        if output_img is None:
            if callback:
                callback(loop, "error", {"message": "No image generated"})
            break

        if callback:
            callback(loop, "generated", {"image": output_img})

        # Evaluate
        if callback:
            callback(loop, "waiting", {"seconds": API_DELAY})
        time.sleep(API_DELAY)
        eval_result = evaluate_output(client, model_id, garment_img, pose_img, output_img)
        passed = eval_result.get("passed", [])
        failed = eval_result.get("failed", [])
        pass_rate = eval_result.get("pass_rate", 0)

        raw_response = eval_result.get("raw_response", "")

        history.append({
            "loop": loop,
            "prompt": prompt,
            "pass_rate": pass_rate,
            "passed": passed,
            "failed": failed,
            "output_image": output_img,
            "eval_raw": raw_response,
        })

        if callback:
            callback(loop, "evaluated", {
                "passed": passed,
                "failed": failed,
                "pass_rate": pass_rate,
                "raw_response": raw_response,
            })

        # All passed?
        if not failed:
            if callback:
                callback(loop, "done", {"message": "All criteria passed!"})
            break

        # Update prompt
        if callback:
            callback(loop, "waiting", {"seconds": API_DELAY})
        time.sleep(API_DELAY)
        new_prompt = update_prompt(client, model_id, prompt, failed)

        if callback:
            callback(loop, "updated", {
                "old_prompt": prompt,
                "new_prompt": new_prompt,
            })

        prompt = new_prompt

    # Save final prompt
    save_prompt(prompt)

    return {
        "final_prompt": prompt,
        "history": history,
        "total_loops": len(history),
    }
