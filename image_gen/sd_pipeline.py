"""Stable Diffusion wrapper used by the AI image generator page.

Runs on CPU (float32 weights, attention slicing) when no GPU is present,
and switches to a CUDA GPU automatically or on explicit request (float16
weights, memory-efficient attention via xformers when available).
"""

import streamlit as st

try:
    import torch
    from diffusers import StableDiffusionPipeline

    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

DEFAULT_MODEL_ID = "Lykon/dreamshaper-8"
DEVICE_CHOICES = ["auto", "cuda", "cpu"]


def cuda_is_available() -> bool:
    return DIFFUSERS_AVAILABLE and torch.cuda.is_available()


def gpu_name() -> str:
    if not cuda_is_available():
        return ""
    return torch.cuda.get_device_name(0)


def resolve_device(device_choice: str) -> str:
    if device_choice == "auto":
        return "cuda" if cuda_is_available() else "cpu"
    if device_choice == "cuda" and not cuda_is_available():
        raise RuntimeError(
            "CUDA GPU was requested but none was detected. Check that your "
            "NVIDIA drivers are installed and that you installed a "
            "CUDA-enabled build of PyTorch (see https://pytorch.org/get-"
            "started/locally/), or switch the device to 'cpu'/'auto'."
        )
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
    else:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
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
