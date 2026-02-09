# llm/azure_client.py

from typing import List, Optional, Dict, Any, Iterable
from openai import AzureOpenAI
from .base import BaseLLMClient

MODEL_API_ROUTER = {
    "gpt-5-nano": "responses",
    "gpt-5-mini": "responses",
    "gpt-5": "responses",
    "gpt-4.1": "responses",
}

class AzureClient(BaseLLMClient):
    """LLM client for Azure OpenAI deployments.
    Uses the new OpenAI Responses API.
    """

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        api_version: str,
        deployment: str,
        temperature: float = None,
        max_tokens: int = 512,
        stop_words_list: Optional[List[str]] = None,
        reasoning_effort: str="minimal",
        use_reasoning_param: bool = True,
    ):
        if not endpoint or not api_key:
            raise ValueError(
                "Azure endpoint/api_key missing. "
                "Please set environment variables or pass explicitly."
            )

        self.client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )

        self.deployment = deployment
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stop_words_list = stop_words_list or []
        self.reasoning_effort = reasoning_effort
        self.use_reasoning_param = use_reasoning_param

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _apply_stop_words(self, text: str) -> str:
        """
        Truncate text at the first occurrence of any stop word.
        Mirrors HF StopOnSubstring behavior.
        """
        if not self.stop_words_list:
            return text

        cut = None
        for s in self.stop_words_list:
            idx = text.find(s)
            if idx != -1:
                cut = idx if cut is None else min(cut, idx)

        if cut is not None:
            return text[:cut].rstrip()

        return text

    def _iter_output_items(self, resp: Any) -> Iterable[Any]:
        """
        Safely iterate resp.output (SDK objects or dict-like).
        """
        out = getattr(resp, "output", None)
        if out is None:
            return []
        return out

    def _extract_text(self, resp: Any) -> str:
        """
        Extract assistant message text from Responses API object.

        Your resp example:
          output = [
            ResponseReasoningItem(type='reasoning', ...),
            ResponseOutputMessage(type='message', role='assistant',
              content=[ResponseOutputText(type='output_text', text='...'), ...]
            )
          ]
        """
        # 1) Prefer SDK convenience accessor if present
        output_text = getattr(resp, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text

        # 2) Otherwise, parse output items, pick message items, collect output_text
        chunks: List[str] = []

        for item in self._iter_output_items(resp):
            item_type = getattr(item, "type", None)
            if item_type != "message":
                continue

            role = getattr(item, "role", None)
            if role not in (None, "assistant"):  # be permissive; most are 'assistant'
                continue

            content = getattr(item, "content", None) or []
            for c in content:
                c_type = getattr(c, "type", None)
                # In your example: ResponseOutputText(type='output_text', text='...')
                if c_type in ("output_text", "text"):
                    t = getattr(c, "text", "")
                    if isinstance(t, str) and t:
                        chunks.append(t)

        # 3) Fallback: some SDKs also provide resp.text as aggregated string in some modes
        if not chunks:
            maybe_text = getattr(resp, "text", None)
            if isinstance(maybe_text, str) and maybe_text.strip():
                return maybe_text

        return "\n".join(chunks).strip()

    def _extract_usage(self, resp: Any) -> Dict[str, int]:
        """
        Extract token usage from Responses API object.
        Example resp.usage:
          input_tokens, output_tokens,
          output_tokens_details.reasoning_tokens
        """
        usage_obj = getattr(resp, "usage", None)
        if usage_obj is None:
            return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}

        prompt_tokens = int(getattr(usage_obj, "input_tokens", 0) or 0)
        completion_tokens = int(getattr(usage_obj, "output_tokens", 0) or 0)

        reasoning_tokens = 0
        out_details = getattr(usage_obj, "output_tokens_details", None)
        if out_details is not None:
            reasoning_tokens = int(getattr(out_details, "reasoning_tokens", 0) or 0)

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "reasoning_tokens": reasoning_tokens,
        }
    def _pick_api(self) -> str:
        return MODEL_API_ROUTER.get(self.deployment, "chat")
    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        api_type = self._pick_api()

        if api_type == "responses":
            # ---------- Responses API ----------
            req = {
                "model": self.deployment,
                "input": prompt,
                "max_output_tokens": int(max_tokens),
            }
            if temperature is not None:
                req["temperature"] = float(temperature)
            if self.use_reasoning_param and self.reasoning_effort:
                req["reasoning"] = {"effort": self.reasoning_effort}
                req["text"] = {"verbosity": "low"}
            resp = self.client.responses.create(**req)
            text = self._extract_text(resp)
            usage = self._extract_usage(resp)
            return {"text": text.strip(), "usage": usage, "api": "responses"}
        else:
            # ---------- Chat Completions ----------
            resp = self.client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature if temperature is not None else 1,
                max_completion_tokens=int(max_tokens),
            )
            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            return {
                "text": text,
                "usage": {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                    "reasoning_tokens": 0,
                },
                "api": "chat",
            }


    # ------------------------------------------------------------------
    # batch generation
    # ------------------------------------------------------------------
    def batch_generate(self, prompts: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Azure does not support true batching in a single request (yet),
        so we loop and preserve per-call usage.
        """
        return [self.generate(p, **kwargs) for p in prompts]
