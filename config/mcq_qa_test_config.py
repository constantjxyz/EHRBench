# qa_test_config.py
from typing import List, Optional, Literal, Set
from config.hf_model_path import get_model_path, ModelNameType

TASK = "prognosis"
Q_FILE = "debug"
Q_TYPE = "4choice"
MODEL_NAME = "llama3-8b"
MODEL_PATH = get_model_path(MODEL_NAME)
TaskType = Literal["prognosis", "diagnosis", "treatment"]
ChoiceType = Literal["4choice", "5choice", "6choice"]


class PipelineConfig:
    """
    Unified config for MCQ QA evaluation pipeline.
    Assumption:
    - Each QA jsonl file contains ONLY ONE question_type (4choice / 5choice / 6choice).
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
        self.thinking: bool = False
        self.format_polishing: bool=False
        # ===================================================================
        # IO paths
        # ===================================================================
        self.qa_file: str = (f"PATH")

        self.result_dir: str = f"PATH"
        self.prefix: str = f"{Q_FILE}"

        # ===================================================================
        # Model / decoding
        # ===================================================================
        self.model_path: str = MODEL_PATH
        self.max_new_tokens: int = 128
        self.stop_words: List[str] = ["}\n```"]
        # self.stop_words: List[str] = []
        self.do_sample: bool = False
        self.temperature: float = 0.0
        self.top_p: float = 1.0

        # ===================================================================
        # Evaluation behavior
        # ===================================================================
        self.qa_test_batch: int = 10
        self.max_repeat: int = 1

        # ===================================================================
        # MCQ structure (single-type assumption)
        # ===================================================================
        self.choice_type: Optional[ChoiceType] = Q_TYPE  # None = infer from file

        # ===================================================================
        # Logging
        # ===================================================================
        self.verbose: bool = True
        self.log_every_batches: int = 10

    # ------------------------------------------------------------------
    # Helpers (mirrors qa_gen_config.py)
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


