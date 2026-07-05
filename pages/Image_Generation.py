import io

import streamlit as st

from image_gen.llm_enhancer import (
    BACKENDS,
    OLLAMA_DEFAULT_HOST,
    OLLAMA_DEFAULT_MODEL,
    TRANSFORMERS_DEFAULT_MODEL,
    enhance_prompt,
)
from image_gen.sd_pipeline import (
    DEFAULT_MODEL_ID,
    DEVICE_CHOICES,
    cuda_is_available,
    generate_image,
    gpu_name,
)
from image_gen.styles import DEFAULT_STYLE, STYLE_PRESETS, build_final_prompt

st.set_page_config(page_title="Dashboard", layout="wide", initial_sidebar_state="expanded")

st.title("Analytics Dashboard")
st.subheader("AI Image Generator")
st.caption(
    "Describe a scene, optionally let a local LLM enrich the prompt, then "
    "generate it with Stable Diffusion in the chosen art style."
)

if "final_prompt" not in st.session_state:
    st.session_state.final_prompt = ""

with st.sidebar:
    st.markdown("### Prompt enhancement")
    llm_backend = st.selectbox(
        "Local LLM backend", options=BACKENDS, index=0,
        help="'none' skips LLM enhancement and uses your text directly.",
    )
    ollama_model = ollama_host = hf_model = None
    if llm_backend == "ollama":
        ollama_model = st.text_input("Ollama model", value=OLLAMA_DEFAULT_MODEL)
        ollama_host = st.text_input("Ollama host", value=OLLAMA_DEFAULT_HOST)
    elif llm_backend == "transformers":
        hf_model = st.text_input("Transformers model", value=TRANSFORMERS_DEFAULT_MODEL)

    st.markdown("### Image generation")
    style_name = st.selectbox(
        "Art style", options=list(STYLE_PRESETS.keys()),
        index=list(STYLE_PRESETS.keys()).index(DEFAULT_STYLE),
    )
    sd_model_id = st.text_input("Stable Diffusion model", value=DEFAULT_MODEL_ID)
    device_choice = st.radio(
        "Device", options=DEVICE_CHOICES, index=0, horizontal=True,
        help="'auto' uses your GPU automatically if one is detected.",
    )
    if cuda_is_available():
        st.caption(f"GPU detected: {gpu_name()}")
    else:
        st.caption("No CUDA GPU detected - will run on CPU.")
    num_steps = st.slider("Inference steps", min_value=5, max_value=50, value=20,
                           help="Lower values are faster, useful on CPU.")
    guidance_scale = st.slider("Guidance scale", min_value=1.0, max_value=15.0, value=7.5)
    resolution = st.selectbox("Resolution", options=[384, 448, 512, 768], index=2)
    seed = st.number_input("Seed (-1 = random)", value=-1, step=1)

raw_prompt = st.text_area(
    "Describe the scene",
    value="American teenagers having fun at a party.",
    height=100,
)

col1, col2 = st.columns(2)
with col1:
    enhance_clicked = st.button("Enhance prompt with LLM", disabled=(llm_backend == "none"))
with col2:
    generate_clicked = st.button("Generate image", type="primary")

if enhance_clicked:
    with st.spinner("Enhancing prompt..."):
        try:
            backend_kwargs = {}
            if llm_backend == "ollama":
                backend_kwargs = {"model": ollama_model, "host": ollama_host}
            elif llm_backend == "transformers":
                backend_kwargs = {"model_name": hf_model}
            st.session_state.final_prompt = enhance_prompt(
                raw_prompt, style_name, backend=llm_backend, **backend_kwargs
            )
        except Exception as exc:
            st.error(str(exc))

if st.session_state.final_prompt:
    st.text_area("Enhanced prompt", value=st.session_state.final_prompt, height=80, key="enhanced_display")

if generate_clicked:
    base_prompt = st.session_state.final_prompt or raw_prompt
    positive_prompt, negative_prompt = build_final_prompt(base_prompt, style_name)

    with st.expander("Full prompt sent to Stable Diffusion", expanded=False):
        st.write("**Positive:**", positive_prompt)
        st.write("**Negative:**", negative_prompt or "(none)")

    with st.spinner("Generating image... this can take a while on CPU."):
        try:
            image, used_device = generate_image(
                prompt=positive_prompt,
                negative_prompt=negative_prompt,
                model_id=sd_model_id,
                device_choice=device_choice,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                width=resolution,
                height=resolution,
                seed=seed,
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.image(image, caption=f"Generated on {used_device}", use_column_width=True)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            st.download_button(
                "Download image", data=buffer.getvalue(),
                file_name="generated_image.png", mime="image/png",
            )
