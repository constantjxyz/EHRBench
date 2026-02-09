from typing import Literal

def get_model_path(model_name: str) -> str:
    if not model_name:
        raise ValueError("model_name must be a non-empty string")

    name = model_name.strip().lower()

    MODEL_PATHS = {
        "llama3-8b": "PATH",
    }

    if name not in MODEL_PATHS:
        raise KeyError(
            f"Unknown model_name='{model_name}'. "
            f"Available models: {sorted(MODEL_PATHS.keys())}"
        )

    return MODEL_PATHS[name]



ModelNameType = Literal[
    "llama3-8b",
]

