"""HuggingFace Transformers-based LLM client.
This client uses `transformers`'s `AutoModelForCausalLM` and `pipeline`
to run generation on:
- local models on GPU/CPU, or
- models pulled from the HuggingFace hub.
It implements the unified `BaseLLMClient` interface so higher-level
code does not depend on HuggingFace directly.
"""

from typing import List, Optional, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
import torch
from .base import BaseLLMClient

from transformers import StoppingCriteria, StoppingCriteriaList

class StopOnTokenSequence(StoppingCriteria):
    def __init__(self, stop_ids):
        self.stop_ids = stop_ids
        self.n = len(stop_ids)

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[1] < self.n:
            return False
        tail = input_ids[:, -self.n:]  # (batch, n)
        stop = tail.eq(tail.new_tensor(self.stop_ids)).all(dim=1)
        return bool(stop.any())

class StopOnSubstring(StoppingCriteria):
    def __init__(self, tokenizer, stop_strs, window=200):
        self.tokenizer = tokenizer
        self.stop_strs = stop_strs
        self.window = window

    def __call__(self, input_ids, scores, **kwargs):
        tail_ids = input_ids[0, -self.window:]
        tail_text = self.tokenizer.decode(tail_ids, skip_special_tokens=False)
        return any(s in tail_text for s in self.stop_strs)
    
class HFClient(BaseLLMClient):
    """LLM client for HuggingFace causal language models.
    For larger models you may want to:
    - use `device_map="auto"` to spread across GPUs
    - load in 4-bit / 8-bit using bitsandbytes (not shown here)
    """
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 256,
        do_sample:bool=False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        device_map: str = "auto",
        stop_words_list: List=["END"],
        torch_dtype: Optional[torch.dtype] = "auto",
    ):
        """Construct a new HFClient.
        Parameters
        ----------
        model_name_or_path: Local path or HuggingFace hub ID.
        max_new_tokens: Default maximum number of tokens to generate.
        temperature: Default sampling temperature.
        top_p: Default nucleus sampling parameter.
        device_map: How to place the model on devices (e.g., "auto", "cuda:0").
        dtype: Data type for model weights (e.g., float16 for GPU).
        """
        
        
        self.default_gen = {"max_new_tokens": max_new_tokens, "do_sample": do_sample, "temperature": temperature, "top_p": top_p,}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, fix_mistral_regex=True, local_files_only=True)
        # Some HF models don't define a pad token; it's common to fall back
        # to eos_token for padding, especially in causal generation setups.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # stop_str = "}\n```"
        # stop_ids = self.tokenizer.encode(stop_str, add_special_tokens=False)
        # self.stopping = StoppingCriteriaList([StopOnTokenSequence(stop_ids)])
        self.stopping = StoppingCriteriaList([StopOnSubstring(self.tokenizer, stop_words_list)])
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=torch_dtype,
            # dtype=torch.bfloat16,
            device_map=device_map,
            # use_cache=True,
            # quantization_config=bnb_config
        )
        # self.model.config.use_cache = False
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            do_sample= do_sample,   # whether generating output using sampling (randomly)
            temperature=temperature,
            eos_token_id=self.tokenizer.eos_token_id, 
            pad_token_id=self.tokenizer.eos_token_id,
            top_p=top_p,
            return_full_text=False, 
        )

    def _strip_prompt(self, prompt: str, generated_text: str) -> str:
        """Remove the prompt from the generated text if it is echoed.
        Many causal LMs echo the entire prompt + generation; for downstream
        processing we typically only want the new content.
        This helper checks if the output starts with the prompt and strips it.
        """
        if generated_text.startswith(prompt):
            return generated_text[len(prompt):].strip()
        return generated_text.strip()

    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        # eff = self._effective_gen_kwargs(**kwargs)
        # print(eff)
        # -------- prompt tokens --------
        prompt_ids = self.tokenizer(prompt,return_tensors="pt",).input_ids
        prompt_tokens = prompt_ids.shape[-1]

        # -------- generation --------
        outputs = self.pipe(prompt, stopping_criteria=self.stopping, num_return_sequences=1, **kwargs)
        text = outputs[0]["generated_text"]
        text = self._strip_prompt(prompt, text)

        # -------- completion tokens --------
        completion_ids = self.tokenizer(text, return_tensors="pt",).input_ids
        completion_tokens = completion_ids.shape[-1]

        return {
            "text": text,
            "usage": {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(prompt_tokens + completion_tokens),
            },
        }

    def _effective_gen_kwargs(self, **kwargs) -> Dict[str, Any]:
        """
        Merge init defaults + per-call overrides.
        Per-call kwargs win.
        """
        eff = dict(self.default_gen)
        for k, v in kwargs.items():
            if v is not None:
                eff[k] = v
        return eff

    def batch_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate text for a list of prompts.
        HF pipelines support batched inputs; we exploit that here for speed.
        If batching is not desired, you could also loop over `generate`.
        """
        
        outputs = self.pipe(prompts, **kwargs)
        results = []
        for prompt, out in zip(prompts, outputs):
            text = out["generated_text"]
            results.append(self._strip_prompt(prompt, text))
        return results
