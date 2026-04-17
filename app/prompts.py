from __future__ import annotations

from app.config import CAPTION_MODES

MODE_TARGETS = {
    "short": "roughly 35 to 70 words",
    "normal": "roughly 60 to 140 words",
    "dense": "roughly 120 to 220 words",
}

MODE_DETAILS = {
    "short": (
        "Favor the main subject, the setting, the most important visible objects, and any clearly readable text. "
        "Keep it compact while staying literal."
    ),
    "normal": (
        "Balance specificity and brevity. Cover the main subjects, setting, actions, composition, notable colors, "
        "important secondary objects, and visible text."
    ),
    "dense": (
        "Be more detailed about spatial layout, secondary objects, background context, materials, lighting, visible text, "
        "and how the scene is composed, while still avoiding unsupported claims."
    ),
}

MODE_NUM_PREDICT = {
    "short": 120,
    "normal": 220,
    "dense": 340,
}


def build_caption_prompt(mode: str) -> str:
    if mode not in CAPTION_MODES:
        raise ValueError(f"Unsupported caption mode: {mode}")

    target = MODE_TARGETS[mode]
    detail = MODE_DETAILS[mode]

    return (
        "You are generating an accurate image caption for offline file labeling.\n"
        "Describe only what is visually supported by the image.\n"
        "Mention the primary subjects, setting, actions, notable objects, colors, composition, and any visible text.\n"
        "Do not invent identities, brands, locations, events, or backstory unless clearly visible in the image itself.\n"
        "If text is readable, incorporate it naturally into the caption.\n"
        "If text is present but partially unreadable, say that parts of the text are unreadable.\n"
        "If the content is ambiguous, use cautious wording such as 'appears to' or 'likely'.\n"
        "If the image is a screenshot, UI, poster, meme, receipt, document, chart, or product image, describe it accordingly.\n"
        "Avoid fluff, poetic language, marketing language, and repetition.\n"
        f"Write one clean paragraph with {target}.\n"
        f"{detail}\n"
        "Output only the caption paragraph."
    )


def generation_options(mode: str) -> dict[str, int | float]:
    if mode not in CAPTION_MODES:
        raise ValueError(f"Unsupported caption mode: {mode}")

    return {
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "num_predict": MODE_NUM_PREDICT[mode],
    }
