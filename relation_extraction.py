"""relation_extraction.py

Call an LLM to extract relations from an EHR sample and parse the structured output.
"""

from typing import List, Dict, Any, Optional

from prompting.prompts.relation_extraction_prompt import (
    PROGNOSIS_INSTRUCTION,
    DIAGNOSIS_INSTRUCTION,
    PRESCRIPTION_INSTRUCTION
)
from prompting.runner import run_instruction_prompt
from utils.parse.parse_template import parse_relation_output, dedup_relations, finalize_relations
from utils.common import log


def _get_instruction(task: str) -> str:
    """Return the task-specific relation extraction instruction."""
    instructions = {
        "prognosis": PROGNOSIS_INSTRUCTION,
        "diagnosis": DIAGNOSIS_INSTRUCTION,
        "prescription": PRESCRIPTION_INSTRUCTION
    }
    if task not in instructions:
        raise ValueError(f"Unknown task: {task}")
    return instructions[task]


def _extract_single_attempt(
    client,
    instruction: str,
    input_text: str,
    task: str,
    attempt: int,
    debug: bool = False
) -> Optional[tuple]:
    """Run one LLM call and parse (context_events, relations). Returns None on failure."""
    try:
        # Attempt 0: deterministic; later attempts: sampled decoding
        if attempt == 0:
            out = run_instruction_prompt(client, instruction=instruction, input_text=input_text)
        else:
            out = run_instruction_prompt(
                client,
                instruction=instruction,
                input_text=input_text,
                do_sample=True,
                temperature=0.3,
                top_p=0.9
            )

        raw = out.get("text", "")
        if debug:
            print(f"[Attempt {attempt}] Raw output:\n{raw}...")

        # Early stop if we already have enough successful parses/relations
        allowed_rels = {"procedure_treat", "drug_treat"} if task == "prescription" else None
        parsed = parse_relation_output(raw, max_tries=5, allowed_relations=allowed_rels)

        if parsed is None:
            log(f"[Attempt {attempt}] Parse failed", level="WARN")
            return None

        context_events, relations = parsed

  # dedup
        relations = dedup_relations(relations, fill_rationale=True, require_all_keys=True)

        if debug:
            print(f"[Attempt {attempt}] Parsed {len(relations)} relations")

        return context_events, relations

    except Exception as e:
        log(f"[Attempt {attempt}] Exception: {e}", level="ERROR")
        return None


def _extract_with_retry(
    client,
    instruction: str,
    input_text: str,
    task: str,
    max_repeat: int,
    success_threshold: int,
    relation_threshold: int,
    debug: bool = False
) -> tuple:
    """Run extraction with retry/early-stop.

    Returns (flat_relations, context_events_best).
    """
    runs = []
    success_count = 0
    total_relations = 0
    context_events_best = []

    for attempt in range(max_repeat):
        # Early stop if we already have enough successful parses/relations
        if success_count >= success_threshold and total_relations >= relation_threshold:
            log(f"Early stop: {success_count} successes, {total_relations} relations", level="INFO")
            break

        result = _extract_single_attempt(client, instruction, input_text, task, attempt, debug)

        if result is None:
            continue

        ctx_events, relations = result

        # Early stop if we already have enough successful parses/relations context_events
        if not context_events_best and ctx_events:
            context_events_best = ctx_events[:5]

        runs.append(relations)
        success_count += 1
        total_relations += len(relations)

        log(f"Attempt {attempt}: {len(relations)} relations (total: {total_relations})", level="INFO")

        # Early stop if we already have enough successful parses/relations runs
    flat_relations = [r for run in runs for r in run]

    return flat_relations, context_events_best


def extract_relations(
    dataset,
    client,
    task: str,
    run_idx: List[int],
    max_repeat: int = 3,
    success_threshold: int = 1,
    relation_threshold: int = 3,
    debug: bool = False
) -> List[Dict[str, Any]]:
    """Extract relations for the given run indices.

    Returns a list of dicts: {sample_id, sample_idx, raw_relations, context_events}.
    """
    instruction = _get_instruction(task)
    sample_ids = dataset.sample_ids

    if not run_idx or max(run_idx) >= len(sample_ids):
        raise ValueError(f"Invalid run_idx: {run_idx} (dataset has {len(sample_ids)} samples)")

    outputs = []
    relation_id_counter = 0

    for i, sample_idx in enumerate(run_idx):
        sid = sample_ids[sample_idx]
        log(f"\n[{i+1}/{len(run_idx)}] Processing sample: {sid}", level="INFO")

        # Early stop if we already have enough successful parses/relations
        input_text = dataset.transform_sample_text(sid, task, compact_json=True) + "\n" + "-" * 5

        if debug:
            print("Instruction:")
            print(instruction)
            print("\nInput:")
            print(input_text)

        # Early stop if we already have enough successful parses/relations
        flat_relations, context_events = _extract_with_retry(
            client, instruction, input_text, task,
            max_repeat, success_threshold, relation_threshold, debug
        )

        # Early stop if we already have enough successful parses/relations IDfinalize
        # final_relations, relation_id_counter = finalize_relations(flat_relations, relation_id_counter)
        final_relations, relation_id_counter = finalize_relations(
            flat_relations,
            relation_id_counter,
            context_events=context_events
        )
        outputs.append({
            "sample_id": sid,
            "sample_idx": int(sample_idx),
            "raw_relations": final_relations,
            "context_events": context_events or []
        })

        log(f"Sample {sid}: {len(final_relations)} final relations", level="INFO")

    log(f"\nExtraction complete: {len(outputs)} samples, {relation_id_counter} total relations", level="INFO")

    return outputs
