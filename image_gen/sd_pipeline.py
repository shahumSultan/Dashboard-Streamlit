"""Stable Diffusion wrapper used by the AI image generator page.

Configured to work on CPU-only machines (no dedicated GPU required) by
using float32 weights and attention slicing, while still using the GPU
automatically when one is available.
"""

import streamlit as st

try:
    import torch
    from diffusers import StableDiffusionPipeline

    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

DEFAULT_MODEL_ID = "Lykon/dreamshaper-8"


def resolve_device(device_choice: str) -> str:
    if device_choice == "auto":
        return "cuda" if DIFFUSERS_AVAILABLE and torch.cuda.is_available() else "cpu"
    return device_choice


@st.cache_resource(show_spinner="Loading Stable Diffusion model (first run only)...")
def load_pipeline(model_id: str, device: str):
    if not DIFFUSERS_AVAILABLE:
        raise RuntimeError(
            "The `diffusers` package (and `torch`) is not installed. Run "
            "`pip install diffusers accelerate torch` first."
        )
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=dtype, safety_checker=None
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load model '{model_id}'. Pre-download it with "
            "`huggingface-cli download` or point this at a local model "
            f"directory. Original error: {exc}"
        ) from exc
    pipe = pipe.to(device)
    if device == "cpu":
        pipe.enable_attention_slicing()
    return pipe


def generate_image(
    prompt: str,
    negative_prompt: str,
    model_id: str = DEFAULT_MODEL_ID,
    device_choice: str = "auto",
    num_inference_steps: int = 20,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: int = -1,
):
    device = resolve_device(device_choice)
    pipe = load_pipeline(model_id, device)

    generator = None
    if seed is not None and seed >= 0:
        generator = torch.Generator(device=device).manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    )
    return result.images[0], device
