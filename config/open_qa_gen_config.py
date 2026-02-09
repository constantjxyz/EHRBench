from typing import List, Dict, Any, Optional, Literal
import os
TaskType = Literal["prognosis", "diagnosis", "treatment"]
TASK = "treatment"
Q_FILE = "debug"

class PipelineConfig:
    # IO
    input_jsonl: str = f"PATH"
    output_dir: str = f"PATH"
    prefix: str = Q_FILE

    # Task
    task: TaskType = TASK

    # Range selection
    start: int = 0
    end: Optional[int] = None
    max_samples: Optional[int] = None

    # Logging
    verbose: bool = True
    debug: bool = False
    log_every_samples: int = 5

    # LLM
    model_path: str = "PATH"
    qa_gen_max_tokens: int = 512
    do_sample: bool = False
    temperature: float = 0
    top_p: float = 1
    stop_words: List[str] = ["}\n```"]

    # Versions
    n_versions: int = 3

    def in_range(self, sample_idx: int) -> bool:
        if sample_idx < self.start:
            return False
        if self.end is not None and sample_idx >= self.end:
            return False
        return True

    def output_root(self) -> str:
        return os.path.join(self.output_dir, self.prefix)