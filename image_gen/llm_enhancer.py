"""Local-LLM prompt enhancement for the AI image generator.

Turns a short, plain-language idea (e.g. "American teenagers having fun at
a party") into a richer Stable Diffusion prompt. Two local backends are
supported, matching the assessment's "Local LLM Setup" options:

- Ollama: talks to a locally running `ollama serve` over its REST API.
- Transformers: runs a small instruction model in-process via
  `transformers.pipeline`.

A "none" backend is also available which skips the LLM step entirely and
just forwards the raw prompt (still combined with the chosen art style).
"""

import requests
import streamlit as st

try:
    from transformers import pipeline as hf_pipeline

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

BACKENDS = ["none", "ollama", "transformers"]

OLLAMA_DEFAULT_MODEL = "llama3.2"
OLLAMA_DEFAULT_HOST = "http://localhost:11434"
TRANSFORMERS_DEFAULT_MODEL = "microsoft/Phi-3-mini-4k-instruct"


def _build_instruction(raw_prompt: str, style_name: str) -> str:
    return (
        "You are an expert Stable Diffusion prompt engineer. Rewrite the "
        f"following idea as a single, vivid, comma-separated image prompt "
        f"in the '{style_name}' art style. Describe subjects, actions, "
        "setting, mood and lighting. Keep it under 60 words and do not "
        f"add any explanation, only output the prompt.\n\nIdea: {raw_prompt}"
    )


def enhance_with_ollama(
    raw_prompt: str,
    style_name: str,
    model: str = OLLAMA_DEFAULT_MODEL,
    host: str = OLLAMA_DEFAULT_HOST,
    timeout: int = 60,
) -> str:
    instruction = _build_instruction(raw_prompt, style_name)
    try:
        response = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": instruction, "stream": False},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {host}. Make sure `ollama serve` is "
            f"running and that `ollama pull {model}` has been run."
        ) from exc
    return response.json()["response"].strip()


@st.cache_resource(show_spinner="Loading local LLM...")
def _get_transformers_pipeline(model_name: str):
    return hf_pipeline("text-generation", model=model_name)


def enhance_with_transformers(
    raw_prompt: str,
    style_name: str,
    model_name: str = TRANSFORMERS_DEFAULT_MODEL,
) -> str:
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError(
            "The `transformers` package is not installed. Run "
            "`pip install transformers accelerate` first."
        )
    instruction = _build_instruction(raw_prompt, style_name)
    generator = _get_transformers_pipeline(model_name)
    output = generator(
        instruction,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.7,
        num_return_sequences=1,
    )
    generated = output[0]["generated_text"]
    return generated[len(instruction):].strip() or raw_prompt


def enhance_prompt(
    raw_prompt: str,
    style_name: str,
    backend: str = "none",
    **backend_kwargs,
) -> str:
    """Dispatch to the selected backend, falling back to the raw prompt."""
    if backend == "ollama":
        return enhance_with_ollama(raw_prompt, style_name, **backend_kwargs)
    if backend == "transformers":
        return enhance_with_transformers(raw_prompt, style_name, **backend_kwargs)
    return raw_prompt
