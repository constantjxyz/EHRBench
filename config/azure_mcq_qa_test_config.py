from typing import List, Optional, Literal, Set
import os

TASK = "prognosis"
Q_FILE = "debug"
Q_TYPE = "4choice"

TaskType = Literal["prognosis", "diagnosis", "treatment"]
ChoiceType = Literal["4choice", "5choice", "6choice"]

DEFAULT_DEPLOYMENT = "gpt-4.1-nano"


class PipelineConfig:
    """
    Unified config for MCQ QA evaluation pipeline (Azure GPT).

    Assumption:
    - Each QA jsonl file contains ONLY ONE question_type (4choice / 5choice / 6choice).
    - Uses Azure OpenAI Responses API via llm.azure_client.AzureClient

    Required env (recommended):
      AZURE_OPENAI_ENDPOINT
      AZURE_OPENAI_API_KEY
      AZURE_OPENAI_API_VERSION
      AZURE_OPENAI_DEPLOYMENT

    Optional env:
      AZURE_OPENAI_EXTRACTOR_DEPLOYMENT
    """

    def __init__(self):
        # ===================================================================
        # Task / run range
        # ===================================================================
        self.task: TaskType = TASK
        self.start: int = 0
        self.end: Optional[int] = 1
        self.run_idx: Optional[List[int]] = None
        self.max_samples: Optional[int] = None

        # versions to evaluate (upper bound; will be clipped by choice count)
        self.run_version: List[int] = [1]

        self.debug: bool = False
        self.verbose: bool = True
        self.thinking: bool = False

        # When True: run extractor/repair step with a small deployment
        self.format_polishing: bool = False

        # ===================================================================
        # IO paths
        # ===================================================================
        self.qa_file: str = (
            f"PATH_TO_QA_FILE"
        )

        # Put GPT results under a different root to avoid mixing
        # You can change "gpt" -> whatever you like
        self.result_dir: str = ("PATH_TO_RESULT"
        )
        self.prefix: str = f"{Q_FILE}"

        # ===================================================================
        # Azure OpenAI (Responses API)
        # ===================================================================
        self.azure_endpoint = "..."
        self.api_key: str="..."
        self.azure_api_version: str = "..."
        self.azure_deployment: str = DEFAULT_DEPLOYMENT
        self.azure_extractor_deployment: str = None
        self.use_reasoning_param: bool = True
        self.reasoning_effort: str='minimal' # minimal, low, medium, high, xhigh

        # ===================================================================
        # Decoding
        # ===================================================================
        # Responses API: max_output_tokens
        self.max_new_tokens: int = 10240

        # Same stop word pattern you used before (helps truncate trailing fences)
        self.stop_words: List[str] = ["}\n```"]

        self.temperature: float = None

        # ===================================================================
        # Evaluation behavior
        # ===================================================================
        self.qa_test_batch: int = 10
        self.max_repeat: int = 1

        # ===================================================================
        # MCQ structure
        # ===================================================================
        self.choice_type: Optional[ChoiceType] = Q_TYPE  # None = infer from file

        # ===================================================================
        # Logging
        # ===================================================================
        self.log_every_batches: int = 10

    # ------------------------------------------------------------------
    # Helpers (mirrors your existing config)
    # ------------------------------------------------------------------
    def selected_indices_set(self) -> Optional[Set[int]]:
        if self.run_idx is None:
            return None
        return set(int(i) for i in self.run_idx)

    def in_range(self, idx: int) -> bool:
        idx_set = self.selected_indices_set()
        if idx_set is not None:
            return idx in idx_set
        if self.end is None:
            return idx >= self.start
        return self.start <= idx < self.end

    def resolve_qa_file(self, version: int) -> str:
        return self.qa_file.replace("version1", f"version{version}")

    def output_root(self) -> str:
        return f"{self.result_dir.rstrip('/')}/{self.prefix}"

    def validate_azure(self) -> None:
        """
        Optional: call this early to fail fast if env missing.
        """
        missing = []
        if not self.azure_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.azure_api_version:
            missing.append("AZURE_OPENAI_API_VERSION")
        if not self.azure_deployment:
            missing.append("AZURE_OPENAI_DEPLOYMENT")
        if missing:
            raise ValueError(f"Missing Azure config: {missing}")
