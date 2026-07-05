# Streamlit Dashboard with PandasAI, NeuralProphet and AI Image Generation
### Three pages: Talk to Data (PandasAI), Sales Forecasting (NeuralProphet), and AI Image Generator (local LLM + Stable Diffusion)

## AI Image Generator

Generates an image from a text prompt. A local LLM optionally rewrites your
short description into a richer Stable Diffusion prompt, then Stable
Diffusion renders it in the selected art style (default: **Semi-3D Anime**,
matching a glossy, 3D-rendered anime look used in mobile game key art).

### Preparation

1. **Python 3.8+** and `pip install -r requirements.txt`.
   - **Have an NVIDIA GPU?** Set the sidebar's "Device" to `auto` (default)
     or `cuda` and it's used automatically with float16 weights and
     memory-efficient attention - the sidebar shows the detected GPU name.
     If `pip install torch` doesn't pick up your CUDA version, install the
     matching build from the [PyTorch selector](https://pytorch.org/get-started/locally/).
   - **No GPU?** Set "Device" to `cpu` (or leave it on `auto`, which falls
     back to CPU automatically). The pipeline runs on CPU with float32
     weights and attention slicing. Use fewer inference steps (e.g. 15-20)
     and a smaller resolution (384-512px) to keep generation time down.

2. **Local LLM (optional, for prompt enhancement)** - pick one:
   - **Option A - Ollama**: [install Ollama](https://ollama.com), then
     pull a lightweight model:
     ```bash
     ollama pull llama3.2   # or: ollama pull phi3
     ollama serve
     ```
     Select "ollama" as the backend in the sidebar and set the model name.
   - **Option B - Transformers**: no separate service needed, just pick
     "transformers" as the backend and set a small model id (default
     `microsoft/Phi-3-mini-4k-instruct`). It downloads on first use.

   Leave the backend as "none" to skip LLM rewriting and generate directly
   from your typed prompt plus the chosen art style.

3. **Stable Diffusion**:
   ```bash
   pip install diffusers accelerate
   ```
   Pre-download a model suited to the semi-3D anime style, e.g.:
   ```bash
   huggingface-cli download Lykon/dreamshaper-8
   ```
   Any diffusers-compatible checkpoint id (or local path) can be entered
   in the sidebar's "Stable Diffusion model" field.

### Running

```bash
streamlit run Main.py
```

Open the "Image Generation" page from the sidebar, enter a prompt (e.g.
*"American teenagers having fun at a party."*), optionally click
**Enhance prompt with LLM**, then click **Generate image**.