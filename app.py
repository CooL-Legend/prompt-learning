import io
import os
import re
import textwrap

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.oauth2 import service_account
from PIL import Image

from prompt_optimizer import (
    POSE_TRANSFER_CRITERIA,
    _call_with_retry,
    run_optimization,
)

load_dotenv()

# ─── Constants ───────────────────────────────────────────────
MODEL_ID = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-image-preview")
PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompt.txt")


@st.experimental_singleton
def get_client():
    client_email = os.getenv("GOOGLE_CLIENT_EMAIL")
    private_key_raw = os.getenv("GOOGLE_PRIVATE_KEY")
    if not client_email or not private_key_raw:
        return None

    pk = private_key_raw.strip('"').strip("'").replace('\\n', '\n').replace('\\r', '\r')
    pk = pk.replace("-----BEGIN PRIVATE KEY-----", "")
    pk = pk.replace("-----END PRIVATE KEY-----", "")
    base64_chars = re.sub(r'[^A-Za-z0-9+/=]', '', pk)
    wrapped_key = '\n'.join(textwrap.wrap(base64_chars, 64))
    clean_private_key = f"-----BEGIN PRIVATE KEY-----\n{wrapped_key}\n-----END PRIVATE KEY-----\n"

    project_id = os.getenv(
        "GOOGLE_PROJECT_ID",
        client_email.split('@')[1].split('.iam.gserviceaccount.com')[0],
    )

    sa_info = {
        "type": "service_account",
        "project_id": project_id,
        "private_key": clean_private_key,
        "client_email": client_email,
        "token_uri": "https://oauth2.googleapis.com/token",
    }

    credentials = service_account.Credentials.from_service_account_info(sa_info)
    credentials = credentials.with_scopes(['https://www.googleapis.com/auth/cloud-platform'])

    return genai.Client(
        vertexai=True,
        project=project_id,
        location="global",
        credentials=credentials,
    )


def load_prompt():
    if os.path.exists(PROMPT_FILE):
        with open(PROMPT_FILE) as f:
            return f.read().strip()
    return ""


def save_prompt(text):
    with open(PROMPT_FILE, "w") as f:
        f.write(text)


def resize_image(img, max_dim=1024):
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.LANCZOS)
    return img


def pil_to_bytes(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def generate(client, img1, img2, prompt):
    content_parts = [
        types.Part.from_bytes(data=pil_to_bytes(img1), mime_type="image/jpeg"),
        types.Part.from_bytes(data=pil_to_bytes(img2), mime_type="image/jpeg"),
        types.Part.from_text(text=prompt),
    ]

    response = _call_with_retry(lambda: client.models.generate_content(
        model=MODEL_ID,
        contents=content_parts,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    ))

    output_images = []

    if hasattr(response, 'generated_images') and response.generated_images:
        for gen_img in response.generated_images:
            output_images.append(
                Image.open(io.BytesIO(gen_img.image.image_bytes)).convert("RGB")
            )

    if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
        for part in response.candidates[0].content.parts:
            if part.inline_data and not output_images:
                output_images.append(
                    Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                )

    return output_images


# ─── UI ──────────────────────────────────────────────────────

st.set_page_config(page_title="Pose Transfer", layout="wide")
st.title("Pose Transfer")

client = get_client()
if client is None:
    st.error("Missing GOOGLE_CLIENT_EMAIL / GOOGLE_PRIVATE_KEY in .env")
    st.stop()

prompt = load_prompt()
if not prompt:
    st.warning("prompt.txt not found or empty — create it with your pose transfer prompt.")

# ─── Image uploads ───────────────────────────────────────────

img1 = None
img2 = None

col1, col2 = st.columns(2)

with col1:
    st.subheader("Garment Image")
    file1 = st.file_uploader("Upload garment image", type=["jpg", "jpeg", "png", "webp"], key="img1")
    if file1:
        img1 = resize_image(Image.open(file1).convert("RGB"))
        st.image(img1, use_column_width=True)

with col2:
    st.subheader("Pose Reference")
    file2 = st.file_uploader("Upload pose reference image", type=["jpg", "jpeg", "png", "webp"], key="img2")
    if file2:
        img2 = resize_image(Image.open(file2).convert("RGB"))
        st.image(img2, use_column_width=True)

st.markdown("---")

# ─── Mode selector (replaces st.tabs for Streamlit 1.8) ─────

mode = st.radio("Mode", ["Generate", "Optimize Prompt"])

images_ready = img1 is not None and img2 is not None

# ── Generate mode ────────────────────────────────────────────

if mode == "Generate":
    st.caption("Run pose transfer with the current prompt from prompt.txt")

    if images_ready and prompt:
        if st.button("Generate", key="btn_gen"):
            with st.spinner("Generating..."):
                try:
                    results = generate(client, img1, img2, prompt)
                    if results:
                        st.subheader("Result")
                        for i, out in enumerate(results):
                            st.image(out, caption=f"Output {i+1}", use_column_width=True)
                    else:
                        st.error("No image was generated. Try adjusting the prompt.")
                except Exception as e:
                    st.error(f"Error: {e}")
    elif not prompt:
        st.info("Add your pose transfer prompt to prompt.txt to enable generation.")
    else:
        st.info("Upload both images to proceed.")

# ── Optimize mode ────────────────────────────────────────────

elif mode == "Optimize Prompt":
    st.caption(
        "Runs a prompt learning loop: generate \u2192 evaluate \u2192 critique \u2192 patch prompt \u2192 repeat. "
        "Uses the uploaded images as the test case."
    )

    with st.expander("Evaluation criteria"):
        for c in POSE_TRANSFER_CRITERIA:
            st.markdown(f"**{c['id']}**: {c['rule']}")

    with st.expander("Current prompt (prompt.txt)"):
        st.code(prompt or "(empty)", language="text")

    max_loops = st.slider("Max optimization loops", 1, 5, 3, key="max_loops")

    if not images_ready or not prompt:
        st.info("Upload both images and ensure prompt.txt is not empty.")

    if images_ready and prompt and st.button("Optimize Prompt", key="btn_opt"):
        status = st.empty()
        progress_bar = st.progress(0)

        loop_outputs = []

        def on_event(loop, event, data):
            pct = loop / max_loops
            progress_bar.progress(min(pct, 1.0))

            if event == "start":
                status.info(f"Loop {loop}/{max_loops} \u2014 generating...")
                loop_outputs.append({"loop": loop})

            elif event == "generated":
                status.info(f"Loop {loop}/{max_loops} \u2014 evaluating output...")

            elif event == "evaluated":
                rate = data["pass_rate"]
                status.info(
                    f"Loop {loop}/{max_loops} \u2014 {rate:.0%} pass rate, updating prompt..."
                )

            elif event == "waiting":
                status.info(f"Loop {loop}/{max_loops} \u2014 waiting {data['seconds']}s (rate limit)...")

            elif event == "updated":
                pass

            elif event == "done":
                status.success(data["message"])

            elif event == "error":
                status.error(data["message"])

        result = run_optimization(
            client=client,
            model_id=MODEL_ID,
            garment_img=img1,
            pose_img=img2,
            prompt=prompt,
            max_loops=max_loops,
            callback=on_event,
        )

        progress_bar.progress(1.0)

        if result and result["history"]:
            st.markdown("---")
            st.subheader("Optimization Summary")

            for h in result["history"]:
                with st.expander(
                    f"Loop {h['loop']} \u2014 {h['pass_rate']:.0%} pass rate",
                    expanded=(h is result["history"][-1]),
                ):
                    if h.get("output_image"):
                        st.image(h["output_image"], caption="Generated output", width=400)

                    st.markdown("**Evaluator raw response:**")
                    st.code(h.get("eval_raw", ""), language="json")

                    st.markdown(f"**Passed:** {h['passed']}")
                    for f in h["failed"]:
                        st.warning(f"**{f['rule_id']}** failed: {f['critique']}")
                    st.markdown("**Prompt used:**")
                    st.code(h["prompt"], language="text")

            st.markdown("---")
            st.subheader("Final Prompt (saved to prompt.txt)")
            st.code(result["final_prompt"], language="text")

            last = result["history"][-1]
            if last.get("output_image"):
                st.subheader("Final Output")
                st.image(last["output_image"], width=500)
