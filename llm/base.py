"""Abstract base class for all LLM backends."""

from abc import ABC, abstractmethod
from typing import List


class BaseLLMClient(ABC):
    """Abstract base class defining the minimal LLM client API.

    Every backend must implement:
    - `generate(prompt: str) -> str`
    - `batch_generate(prompts: List[str]) -> List[str]`

    This keeps most of the project backend-agnostic.
    """
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    @abstractmethod
    def batch_generate(self, prompts: List[str], **kwargs) -> List[str]:
        raise NotImplementedError
