"""Prompt template definitions.
These small dataclasses centralize how prompts are formatted. This makes:
- experiments more reproducible,
- prompt changes easier to track,
- code less cluttered at call sites.
"""

from dataclasses import dataclass


@dataclass
class SimpleInstructionTemplate:
    """Generic instruction-following prompt.
    This template is meant for general-purpose tasks with:
    - a high-level instruction
    - an input text
    The model is asked to answer in a clear and structured way.
    """
    system_prompt: str = "====================\n"+"ROLE: You are an expert clinical reasoning assistant. Follow ALL rules strictly. Do NOT break format.\n\n"
    def format(self, instruction: str, input_text: str) -> str:
        """Build a full prompt string from instruction and input.
        Parameters
        ----------
        instruction: Description of what the model should do.
        input_text: Concrete content to operate on (question, paragraph, etc.).
        """
        return (
            f"{self.system_prompt}\n"
            "====================\n"
            f"INSTRUCTION:\n{instruction}\n"
            "====================\n"
            f"INPUT DATA:\n{input_text}\n"
            "====================\n"
            f"FINAL ANSWER:(Provide ONLY the final formatted answer.)\n"
        )

