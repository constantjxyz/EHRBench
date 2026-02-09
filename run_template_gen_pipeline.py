import os
import time
import argparse
from typing import Any, Dict

from utils.common import banner, log, print_dict, write_jsonl
from utils.dataloaders.loader import EHRLoader
from llm.hf_client import HFClient

from relation_extraction import extract_relations
from knowledge_verification import (
    KnowledgeBase,
    verify_relations_with_kb,
    filter_distractors_with_kb,
)
from base_qa_gen import generate_base_qas
from config.template_gen_config import PipelineConfig


# ============================================================================
# Global error stats (run-level)
# ============================================================================
ERROR_STATS = {
    "stage1_fail": 0,
    "stage2_fail": 0,
    "stage3_fail": 0,
    "stage4_fail": 0,
    "sample_fail": 0,
}

class ModelManager:
    """Cache HFClient instances and temporarily override generation parameters."""
    def __init__(self):
        self._cache: Dict[str, HFClient] = {}

    def get_client(self, model_path: str, **kwargs) -> HFClient:
        """Get (or create) an HFClient for a given model path/name."""
        if model_path not in self._cache:
            self._cache[model_path] = HFClient(
                model_name_or_path=model_path,
                **kwargs
            )
        return self._cache[model_path]

    def update_params(self, client: HFClient, **kwargs) -> dict:
        """Temporarily set attributes on the client and return old values."""
        old_values = {}
        for k, v in kwargs.items():
            old_values[k] = getattr(client, k, None)
            setattr(client, k, v)
        return old_values

    def restore_params(self, client: HFClient, old_values: dict):
        """Restore client attributes saved by set_params()."""
        for k, v in old_values.items():
            setattr(client, k, v)

# ============================================================================
# Pipeline
# ============================================================================
def run_pipeline(cfg: PipelineConfig) -> str:
    banner("PIPELINE CONFIGURATION")
    print_dict(cfg.__dict__, indent=2)

    overall_t0 = time.time()
    run_summary: Dict[str, Any] = {}

    # ------------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------------
    path_extract = os.path.join(cfg.out_dir, f"{cfg.prefix}", "stage1_extraction.jsonl")
    path_verify = os.path.join(cfg.out_dir, f"{cfg.prefix}", "stage2_verification.jsonl")
    path_qagen = os.path.join(cfg.out_dir, f"{cfg.prefix}", "stage3_qa_gen.jsonl")
    path_qacheck = os.path.join(cfg.out_dir, f"{cfg.prefix}", "stage4_qa_check.jsonl")
    path_final = os.path.join(cfg.out_dir, f"{cfg.prefix}", "Template.jsonl")

    os.makedirs(cfg.out_dir, exist_ok=True)

    # ------------------------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------------------------
    banner("LOADING DATASET")
    try:
        dataset = EHRLoader(cfg.metadata_file, cfg.event_dir)
        if cfg.task == "prognosis":
            dataset.build_samples(mode="pair", only_multi_visit_patients=True)
        else:
            dataset.build_samples(mode="single", only_multi_visit_patients=False)
        log(f"Dataset loaded: {len(dataset.sample_ids)} samples", level="INFO")
        print(f"First ten sample ids.: [{dataset.sample_ids[:10]}]")
    except Exception as e:
        log(f"[FATAL] Dataset loading failed: {e}", level="ERROR")
        raise

    # ------------------------------------------------------------------------
    # Init model
    # ------------------------------------------------------------------------
    banner("INITIALIZING MODEL")
    model_mgr = ModelManager()
    client = model_mgr.get_client(
        cfg.model_path,
        max_new_tokens=cfg.extract_max_tokens,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        stop_words_list=cfg.stop_words,
    )

    # ========================================================================
    # Stage 1: Relation Extraction
    # ========================================================================
    banner("STAGE 1: RELATION EXTRACTION")
    t0 = time.time()
    extracted_samples = []

    try:
        extracted_samples = extract_relations(
            dataset=dataset,
            client=client,
            task=cfg.task,
            run_idx=cfg.run_idx,
            max_repeat=cfg.max_repeat,
            success_threshold=cfg.success_threshold,
            relation_threshold=cfg.relation_threshold,
            debug=cfg.debug,
        )
    except Exception as e:
        ERROR_STATS["stage1_fail"] += 1
        log(f"[STAGE 1 ERROR] {e}", level="ERROR")

    stage1_time = time.time() - t0
    run_summary["stage1_extraction"] = {
        "elapsed_sec": stage1_time,
        "n_samples": len(extracted_samples),
        "n_relations": sum(len(s.get("raw_relations", [])) for s in extracted_samples),
    }

    if cfg.save_intermediate:
        try:
            records = [{"record_type": "meta", **run_summary["stage1_extraction"]}]
            records.extend({"record_type": "sample", **s} for s in extracted_samples)
            write_jsonl(path_extract, records)
        except Exception as e:
            log(f"[WRITE ERROR] stage1: {e}", level="WARN")

    # ========================================================================
    # Load KB once
    # ========================================================================
    banner("LOADING KNOWLEDGE BASE")
    kb = None
    kb_load_time = 0.0
    try:
        kb_t0 = time.time()
        semmed_rel, semmed_sent, semmed_neg = cfg.get_semmed_paths()
        kb = KnowledgeBase(
            umls_mrconso_path=cfg.umls_mrconso,
            umls_mrdef_path=cfg.umls_mrdef,
            umls_key=cfg.umls_key,
            semmed_relation_path=semmed_rel,
            semmed_sentence_path=semmed_sent,
            semmed_neg_path=semmed_neg,
            task=cfg.task,
        )
        kb_load_time = time.time() - kb_t0
    except Exception as e:
        log(f"[FATAL] KB loading failed: {e}", level="ERROR")
        raise

    # ========================================================================
    # Stage 2: Relation Verification
    # ========================================================================
    banner("STAGE 2: RELATION VERIFICATION")
    t0 = time.time()
    verified_samples = []

    try:
        verified_samples, verify_stats = verify_relations_with_kb(
            kb=kb,
            samples=extracted_samples,
            batch_size=cfg.batch_cui_resolution,
            verbose=cfg.verbose,
            log_interval=cfg.log_interval,
            max_verified_per_sample=cfg.max_verified_per_sample,
        )
    except Exception as e:
        ERROR_STATS["stage2_fail"] += 1
        verify_stats = {}
        log(f"[STAGE 2 ERROR] {e}", level="ERROR")

    stage2_time = time.time() - t0
    run_summary["stage2_verification"] = {
        "elapsed_sec": stage2_time,
        "n_samples": len(verified_samples),
        "n_verified_relations": sum(len(s.get("verified_relations", [])) for s in verified_samples),
        "stats": verify_stats,
    }

    if cfg.save_intermediate:
        try:
            records = [{"record_type": "meta", **run_summary["stage2_verification"]}]
            records.extend({"record_type": "sample", **s} for s in verified_samples)
            write_jsonl(path_verify, records)
        except Exception as e:
            log(f"[WRITE ERROR] stage2: {e}", level="WARN")

    # ========================================================================
    # Stage 3: Base QA Generation
    # ========================================================================
    banner("STAGE 3: BASE QA GENERATION")
    t0 = time.time()
    qa_samples = []

    try:
        old_params = model_mgr.update_params(client, max_new_tokens=cfg.qa_gen_max_tokens)
        qa_samples = generate_base_qas(
            dataset=dataset,
            client=client,
            samples=verified_samples,
            task=cfg.task,
            batch_size=cfg.qa_gen_batch,
            debug=cfg.debug,
        )
        model_mgr.restore_params(client, old_params)
    except Exception as e:
        ERROR_STATS["stage3_fail"] += 1
        log(f"[STAGE 3 ERROR] {e}", level="ERROR")

    stage3_time = time.time() - t0
    run_summary["stage3_qa_gen"] = {
        "elapsed_sec": stage3_time,
        "n_samples": len(qa_samples),
        "n_qas": sum(len(s.get("base_questions", [])) for s in qa_samples),
    }

    if cfg.save_intermediate:
        try:
            records = [{"record_type": "meta", **run_summary["stage3_qa_gen"]}]
            records.extend({"record_type": "sample", **s} for s in qa_samples)
            write_jsonl(path_qagen, records)
        except Exception as e:
            log(f"[WRITE ERROR] stage3: {e}", level="WARN")

    # ========================================================================
    # Stage 4: QA Check
    # ========================================================================
    banner("STAGE 4: QA CHECK")
    t0 = time.time()
    filtered_samples = []

    try:
        filtered_samples, filter_stats = filter_distractors_with_kb(
            kb=kb,
            samples=qa_samples,
            batch_size=cfg.batch_cui_resolution,
            verbose=cfg.verbose,
            log_interval=cfg.log_interval,
            min_distractors=cfg.min_distractors,
            max_distractors=cfg.max_distractors,
        )
    except Exception as e:
        ERROR_STATS["stage4_fail"] += 1
        filter_stats = {}
        log(f"[STAGE 4 ERROR] {e}", level="ERROR")

    stage4_time = time.time() - t0
    run_summary["stage4_qa_check"] = {
        "elapsed_sec": stage4_time,
        "n_samples": len(filtered_samples),
        "stats": filter_stats,
    }

    if cfg.save_intermediate:
        try:
            records = [{"record_type": "meta", **run_summary["stage4_qa_check"]}]
            records.extend({"record_type": "sample", **s} for s in filtered_samples)
            write_jsonl(path_qacheck, records)
        except Exception as e:
            log(f"[WRITE ERROR] stage4: {e}", level="WARN")

    # ========================================================================
    # Final output
    # ========================================================================
    banner("SAVING FINAL OUTPUT")
    total_time = time.time() - overall_t0

    final_summary = {
        "record_type": "meta",
        "total_elapsed_sec": total_time,
        "kb_load_sec": kb_load_time,
        "task": cfg.task,
        "run_idx": cfg.run_idx,
        "stages": run_summary,
        "error_stats": ERROR_STATS,
        "timestamp": time.time(),
    }

    final_records = [final_summary]
    final_records.extend({"record_type": "sample", **s} for s in filtered_samples)
    write_jsonl(path_final, final_records)

    banner("PIPELINE COMPLETED")
    log(f"✓ Final output: {path_final}", level="INFO")

    return path_final


# ============================================================================
# CLI
# ============================================================================
def parse_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="EHR Template Generation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic run
  python run_template_gen_pipeline.py

  # Select task + explicit sample indices
  python run_template_gen_pipeline.py --task prognosis --run_idx "0,1,2,3,4"

  # Basic run
  python run_template_gen_pipeline.py --batch_cui 1000 --out_dir ./my_runs

  # Debug mode
  python run_template_gen_pipeline.py --debug --run_idx "0,1"
        """
    )

    p.add_argument(
        "--task",
        choices=["prognosis", "diagnosis", "prescription"],
        help="Task type"
    )
    p.add_argument(
        "--run_idx",
        help="Sample indices (comma-separated), e.g. '0,1,2,3'"
    )
    p.add_argument(
        "--run_idx_start",
        type= int,
        default= -1,
    )

    p.add_argument(
        "--run_idx_end",
        type=int,
        default=-1,
    )

    p.add_argument(
        "--out_dir",
    )
    p.add_argument(
        "--prefix",
    )
    p.add_argument(
        "--debug",
        action="store_true",
    )
    p.add_argument(
        "--model_path",
    )
    p.add_argument(
        "--batch_cui",
        type=int,
    )
    p.add_argument(
        "--max_verified",
        type=int,
        default=3,
    )
    p.add_argument(
        "--no_save_intermediate",
        action="store_true",
    )

    p.add_argument(
        "--min_distractors",
        type=int,
        default=3,
        help="Min distractors to keep (default: 3)"
    )
    p.add_argument(
        "--max_distractors",
        type=int,
        default=5,
        help="Max distractors to keep (default: 5)"
    )

    return p.parse_args()


def main():
    """Entry point."""
    # Load defaults
    cfg = PipelineConfig()

    # Override via CLI args
    args = parse_args()

    # Apply overrides
    if args.task:
        cfg.task = args.task
    if args.run_idx:
        cfg.run_idx = [int(x.strip()) for x in args.run_idx.split(",") if x.strip()]
    if args.run_idx_start >= 0 and args.run_idx_end >=0:
        cfg.run_idx = list(range(int(args.run_idx_start), int(args.run_idx_end)))
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.prefix:
        cfg.prefix = args.prefix
    if args.debug:
        cfg.debug = True
    if args.model_path:
        cfg.model_path = args.model_path
    if args.batch_cui:
        cfg.batch_cui_resolution = args.batch_cui
    if args.no_save_intermediate:
        cfg.save_intermediate = False
    if args.max_verified:
        cfg.max_verified_per_sample = args.max_verified
    if args.min_distractors:
        cfg.min_distractors = args.min_distractors
    if args.max_distractors:
        cfg.max_distractors = args.max_distractors

    # Run pipeline
    try:
        final_path = run_pipeline(cfg)
        print(f"\n{'='*70}")
        print(f"✓ SUCCESS")
        print(f"{'='*70}")
        print(f"Final output: {final_path}")
        print(f"{'='*70}\n")
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"✗ ERROR")
        print(f"{'='*70}")
        print(f"{e}")
        print(f"{'='*70}\n")
        raise


if __name__ == "__main__":
    main()
