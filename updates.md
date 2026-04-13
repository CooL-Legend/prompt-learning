# Update Log

## Update 4 — Rate Limit Retry Logic
**Files changed:** `prompt_optimizer.py`, `app.py`

- Added `_call_with_retry()` helper with exponential backoff (15s, 30s, 60s) on 429 errors, up to 3 attempts
- Wrapped all four `client.models.generate_content()` calls (3 in `prompt_optimizer.py`, 1 in `app.py`)
- Imported `ClientError` from `google.genai.errors` for specific 429 detection

---

## Update 3 — Streamlit UI + Prompt Optimization Engine
**Files added:** `app.py`, `prompt_optimizer.py`, `prompt.txt`

### `prompt_optimizer.py` — Prompt learning loop for image generation
- Adapted Arize's prompt learning approach for multimodal image tasks
- 6 quality criteria (`C1`-`C6`): garment fidelity, pose match, clean background, no artifacts, natural fit, no mannequins
- `evaluate_output()` — sends garment + pose + output images to LLM-as-judge, returns JSON critiques
- `update_prompt()` — metaprompt controller patches the generation prompt based on critiques
- `generate_image()` — sends two images + prompt to Gemini, returns generated PIL image
- `run_optimization()` — full loop: generate -> evaluate -> patch -> repeat (with callback for UI progress)
- 15s delay between API calls to respect rate limits

### `app.py` — Streamlit interface
- Vertex AI auth via service account (same pattern as Colab reference code)
- Model loaded from `GEMINI_MODEL` env var (`gemini-3.1-flash-image-preview`)
- Two-column image upload (garment + pose reference)
- **Generate mode** — single-shot pose transfer with current `prompt.txt`
- **Optimize mode** — runs the prompt learning loop with progress bar, per-loop expandable results (output image, evaluator JSON, critiques, prompt used), and saves final prompt to `prompt.txt`

### `prompt.txt` — Base generation prompt
- Detailed pose transfer instructions: identity preservation, garment fidelity, pose-only transfer, clean output
- Priority order: identity > garment > pose > composition
- Negative instructions to prevent common failure modes

---

## Update 2 — Rewrite to Gemini Image Generation Tool
**Files changed:** `test.py`

- Replaced the entire prompt learning POC with an image generation script
- Auth: Vertex AI via service account (`GOOGLE_CLIENT_EMAIL` + `GOOGLE_PRIVATE_KEY` from `.env`)
- Model: `gemini-3.1-flash-image-preview` from `GEMINI_MODEL` env var
- Input: two image URLs + text prompt (CLI args)
- Output: saves generated images as `generated_output_N.png`
- Handles both `response.generated_images` and `response.candidates[].parts[].inline_data` response formats

---

## Update 1 — Switch from Anthropic to Google Gemini API
**Files changed:** `test.py`

- Replaced `anthropic` SDK with `google-genai` + `python-dotenv`
- Model: `claude-sonnet-4-20250514` -> `gemini-2.0-flash-lite` (cheapest Google text model)
- Client init: `Anthropic()` -> `genai.Client(api_key=...)` loading `GOOGLE_API_KEY` from `.env`
- Converted all 3 API calls from `client.messages.create()` to `client.models.generate_content()` with `GenerateContentConfig`
- Response access: `response.content[0].text` -> `response.text`
- Updated `__main__` env var check from `ANTHROPIC_API_KEY` to `GOOGLE_API_KEY`
