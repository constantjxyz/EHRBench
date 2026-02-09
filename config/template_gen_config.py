from typing import Tuple

# prognosis / diagnosis / prescription
TASK = "prognosis"
DATASET = "mimic-iii"

class PipelineConfig:
    """
    Centralized configuration.

    Set all parameters here; no need to modify other files.
    """

    def __init__(self):
        # ===================================================================
        # Task setup
        # ===================================================================
        self.start = 0
        self.end = 1
        self.task = TASK  # 选择: prognosis/diagnosis/prescription
        self.run_idx = list(range(self.start, self.end))  # 处理哪些样本（索引列表）
        self.debug = False  # 调试模式
        self.dataset = DATASET
        
        # ===================================================================
        # Data paths
        # ===================================================================
        self.metadata_file = (
            f"PATH"
        )
        self.event_dir = (
           f"PATH"
        )

        # ===================================================================
        # Model path
        # ===================================================================
        self.model_path = f"PATH"
        # ===================================================================
        # Decoding parameters
        # ===================================================================
        self.extract_max_tokens = 2000  # Stage 1: max tokens for relation extraction
        self.qa_gen_max_tokens = 4000  # Stage 3: max tokens for QA generation
        self.stop_words = ["}\n```"]  # Stop sequences

        # ===================================================================
        # Stage 1: Relation Extraction parameters
        # ===================================================================
        self.max_repeat = 1  # Max retry attempts
        self.success_threshold = 1  # Minimum successful parses required
        self.relation_threshold = 1  # Minimum number of relations required

        # ===================================================================
        # Stage 3: QA Generation parameters
        # ===================================================================
        self.qa_gen_batch = 1  # Number of relations per QA generation batch

        # ===================================================================
        # KB paths
        # ===================================================================
        self.umls_mrconso = f"PATH"
        self.umls_mrdef = f"PATH"
        self.umls_key = "..."

        # SemMed paths (chosen automatically based on task)
        self.semmed_direct = f"PATH"
        self.semmed_sentence_direct = (
            f"PATH"
        )
        self.semmed_neg_direct = f"PATH"

        self.semmed_usage = f"PATH"
        self.semmed_sentence_usage = (
            f"PATH"
        )
        self.semmed_neg_usage = "PATH"

        # ===================================================================
        # Output setup
        # ===================================================================
        self.out_dir = f"PATH"
        self.out_dir = f"PATH"
        self.prefix = f"run_{self.start}_{self.end}"
        self.save_intermediate = True  # Whether to save intermediate results

        # ===================================================================
        # Stage 2: Relation Verification parameters
        # ===================================================================
        self.max_verified_per_sample = 10  # Max verified relations per sample

        # ===================================================================
        # Stage 4: QA Check parameters
        # ===================================================================
        self.min_distractors = 3  # Filter out QA if distractors < this value
        self.max_distractors = 5  # Stop after keeping this many distractors

        # ===================================================================
        # Performance tuning
        # ===================================================================
        self.batch_cui_resolution = 500  # Batch size for CUI resolution (suggested 500-2000)
        self.verbose = True  # Whether to print detailed logs
        self.log_interval = 10  # Print progress every N samples

    def get_semmed_paths(self) -> Tuple[str, str, str]:
        """Return SemMed file paths based on the current task."""
        if self.task == "prescription":
            return (
                self.semmed_usage,
                self.semmed_sentence_usage,
                self.semmed_neg_usage,
            )
        return (
            self.semmed_direct,
            self.semmed_sentence_direct,
            self.semmed_neg_direct,
        )
