"""High-level utilities for running prompts through LLM backends.

The functions here hide the choice of prompt template and backend so
that experiment scripts remain clean and focused on *what* they test,
not *how* they invoke the model.
"""

from typing import Dict, Any
from llm.base import BaseLLMClient
from .templates import SimpleInstructionTemplate
import json
import re, json

def run_instruction_prompt(
    client: BaseLLMClient,
    instruction: str,
    input_text: str,
    template: SimpleInstructionTemplate | None = None,
    *,
    do_sample=None,
    temperature=None,
    top_p=None,
    max_new_tokens=None,
) -> Dict[str, Any]:
    if template is None:
        template = SimpleInstructionTemplate()
    prompt = template.format(
        instruction=instruction,
        input_text=input_text,
    )
    gen_kwargs = {}
    if do_sample is not None:
        gen_kwargs["do_sample"] = do_sample
    if temperature is not None:
        gen_kwargs["temperature"] = temperature
    if top_p is not None:
        gen_kwargs["top_p"] = top_p
    if max_new_tokens is not None:
        gen_kwargs["max_new_tokens"] = max_new_tokens
    result = client.generate(prompt=prompt, **gen_kwargs)
    return result


def run_batch_instruction_prompt(
    client: BaseLLMClient,
    instruction: str,
    inputs: list[str],
    template: SimpleInstructionTemplate | None = None,
    **gen_kwargs: Any,
) -> list[str]:
    """Run the same instruction on a list of inputs.
    Parameters
    ----------
    client: Backend implementing `BaseLLMClient`.
    instruction: Task description shared across all inputs.
    inputs: List of input texts.
    template: Optional prompt template.
    **gen_kwargs: Extra generation kwargs.
    Returns
    -------
    list of str
        Outputs in the same order as `inputs`.
    """
    if template is None:
        template = SimpleInstructionTemplate()

    prompts = [
        template.format(instruction=instruction, input_text=text) for text in inputs
    ]
    return client.batch_generate(prompts, **gen_kwargs)


def run_raw_prompt(client: BaseLLMClient, prompt: str, **gen_kwargs) -> str:
    """
    If you want 100% manual control, call this:
    you build the whole prompt string outside and pass it in.
    """
    return client.generate(prompt, **gen_kwargs)

