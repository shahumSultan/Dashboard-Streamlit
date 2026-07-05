"""Art-style presets for the AI image generator.

Each preset supplies a prompt suffix (appended to whatever the user/LLM
produces) and a negative prompt used to steer Stable Diffusion away from
undesired traits.
"""

STYLE_PRESETS = {
    "Semi-3D Anime (glossy game key art)": {
        "suffix": (
            "semi-3D anime style, glossy 3D-rendered anime characters, "
            "vibrant saturated colors, big expressive eyes, soft cel-shading "
            "with 3D depth and volume, smooth polished skin shading, "
            "detailed flowing hair strands, cinematic studio lighting, "
            "mobile game promotional key art, ultra detailed, sharp focus, 8k"
        ),
        "negative": (
            "photorealistic, flat 2d drawing, sketch, lineart, monochrome, "
            "grayscale, blurry, low quality, low detail, extra limbs, "
            "deformed hands, bad anatomy, watermark, text, signature, ugly"
        ),
    },
    "Classic 2D Anime": {
        "suffix": (
            "2D anime style, cel-shaded, flat colors, clean line art, "
            "vibrant palette, dynamic pose, detailed background, high "
            "quality anime illustration"
        ),
        "negative": (
            "3d render, photorealistic, blurry, low quality, extra limbs, "
            "deformed hands, watermark, text, signature"
        ),
    },
    "None (raw prompt only)": {
        "suffix": "",
        "negative": "",
    },
}

DEFAULT_STYLE = "Semi-3D Anime (glossy game key art)"


def build_final_prompt(base_prompt: str, style_name: str) -> tuple[str, str]:
    """Combine a base prompt with a style preset.

    Returns (positive_prompt, negative_prompt).
    """
    preset = STYLE_PRESETS.get(style_name, STYLE_PRESETS[DEFAULT_STYLE])
    positive = base_prompt.strip()
    if preset["suffix"]:
        positive = f"{positive}, {preset['suffix']}"
    return positive, preset["negative"]
