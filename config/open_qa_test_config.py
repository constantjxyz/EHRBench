# openqa_eval_config.py
from typing import List, Optional, Literal, Set
from config.hf_model_path import get_model_path
TaskType = Literal["prognosis", "diagnosis", "prescription"]
ChoiceType = Literal["4choice", "5choice", "6choice"]

# --------- user edit here ----------
TASK: TaskType = "diagnosis"
Q_FILE: str = "debug"
DATASET: str = "mimic-iii"
MODEL_NAME = "llama3-8b"
MODEL_PATH = get_model_path(MODEL_NAME)
# ----------------------------------


class PipelineConfig:
    """
    Unified config for Open-QA evaluation pipeline.

    All parameters are set here; other files should not hardcode paths/params.
    """
    def __init__(self):
        # ===================================================================
        # Task / run range
        # ===================================================================
        self.task: TaskType = TASK
        self.start: int = 0
        self.end: Optional[int] = 1  
        self.run_idx: Optional[List[int]] = None  # if provided, overrides [start, end)
        self.max_samples: Optional[int] = None
        self.debug: bool = False

        # ===================================================================
        # IO paths
        # ===================================================================
        self.dataset: str = DATASET

        # qa_file should point to version1.jsonl; script will replace "version1" -> version{v}
        self.qa_file: str = (
            f"PATH"
        )

        self.out_dir: str = (
            f"PATH"
        )

        # evaluate which file versions
        self.run_versions: List[int] = [1]

        # ===================================================================
        # Model / decoding for evaluator LLM
        # ===================================================================
        self.model_path: str = MODEL_PATH
        self.model_name: str = MODEL_NAME
        self.max_new_tokens: int = 2048
        self.stop_words: List[str] = ["}\n```"]  # e.g. ["}\n```"]
        # self.stop_words: List[str] =[]
        self.do_sample: bool = False
        self.temperature: float = 0.0
        self.top_p: float = 1.0

        # ===================================================================
        # Batching / retry
        # ===================================================================
        self.batch_size: int = 10
        self.max_repeat: int = 1

        # ===================================================================
        # Optional BERTScore
        # ===================================================================
        # self.bertscore_model: Optional[str] = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext" # e.g. "microsoft/deberta-xlarge-mnli"
        self.bertscore_model: Optional[str] = "bert-base-uncased"

        # ===================================================================
        # Logging
        # ===================================================================
        self.verbose: bool = True
        self.log_every_batches: int = 1

    # -----------------------------------------------------------------------
    # Helper methods
    # -----------------------------------------------------------------------
    def selected_indices_set(self) -> Optional[Set[int]]:
        if self.run_idx is None:
            return None
        return set(int(i) for i in self.run_idx)

    def in_range(self, sample_idx: int) -> bool:
        idx_set = self.selected_indices_set()
        if idx_set is not None:
            return sample_idx in idx_set
        if self.end is None:
            return sample_idx >= self.start
        return self.start <= sample_idx < self.end
