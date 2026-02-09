# qa_gen_config.py
from typing import List, Optional, Literal, Set

TASK = "prescription"
Q_FILE = "run_0_2_pres"
TaskType = Literal["prognosis", "diagnosis", "prescription"]
class PipelineConfig:
    """
    Unified config for MCQ QA generation pipeline.

    All parameters are set here; other files should not hardcode paths/params.
    """
    def __init__(self):
        # ===================================================================
        # Task / run range
        # ===================================================================
        self.task: TaskType = TASK
        self.start: int = 0
        self.end: int = 1 # exclusive
        self.run_idx: Optional[List[int]] = None  # if provided, overrides [start, end)
        self.max_samples: Optional[int] = None    # additional cap after filtering
        self.debug: bool = False
        # ===================================================================
        # IO paths
        # ===================================================================
        self.dataset: str = "mimic-iv"
        self.input_jsonl: str=f"PATH"

        # base output directory; actual run output is out_dir/prefix/...
        self.out_dir: str = f"PATH"
        self.prefix: str = f"{Q_FILE}"
        self.save_intermediate: bool = True  # reserved for future extensions

        # ===================================================================
        # Model / decoding
        # ===================================================================
        self.model_path: str = "PATH"
        self.qa_gen_max_tokens: int = 2000
        # self.stop_words: List[str] = ["}\n```"]
        self.stop_words: List[str]  = []
        self.do_sample: bool = False
        self.temperature: float = 0.0
        self.top_p: float = 1.0

        # ===================================================================
        # LLM question paraphrase generation
        # ===================================================================
        self.n_question_versions: int = 6
        self.max_events_in_context: int = 10  # cap context events to keep prompt small/fast

        # ===================================================================
        # MCQ construction
        # ===================================================================
        self.choice_counts: List[int] = [4, 5, 6]  # generate 4/5/6-choice
        self.min_distractors: int = 3              # need at least 3 to produce 4-choice

        # ===================================================================
        # Logging
        # ===================================================================
        self.verbose: bool = True
        self.log_every_samples: int = 1

    # -----------------------------------------------------------------------
    # Helper methods
    # -----------------------------------------------------------------------
    def selected_indices_set(self) -> Optional[Set[int]]:
        """
        Return a set of indices to run, or None meaning "use [start, end)".
        Index is the 0-based order of sample records in FINAL.jsonl (record_type==sample).
        """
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


    def output_root(self) -> str:
        """Actual output directory for this run."""
        # avoid importing os here; keep config lightweight
        return f"{self.out_dir.rstrip('/')}/{self.prefix}"
