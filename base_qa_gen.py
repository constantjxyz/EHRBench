"""
base_qa_gen.py

Generate base multiple-choice questions for each verified relation.

High-level flow (per sample / per chunk):
1) Sample N distractors from other patients (other10).
2) Build additional context from those distractors via the LLM (_build_sample_context).
3) Ask the LLM to generate more distractors (llm15).
4) Merge (other10 + llm15), shuffle, and write to qa["distractors"].
"""
import json
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from prompting.prompts.base_qa_gen_prompt import (
    PROGNOSIS_QA_GEN_INSTRUCTION,
    DIAGNOSIS_QA_GEN_INSTRUCTION,
    PRESCRIPTION_QA_GEN_INSTRUCTION
)
from prompting.runner import run_instruction_prompt
from utils.parse.parse_template import parse_base_questions
from utils.common import log, chunk_list


# =========================
# Instruction
# =========================
def _get_instruction(task: str) -> str:
    instructions = {
        "prognosis": PROGNOSIS_QA_GEN_INSTRUCTION,
        "diagnosis": DIAGNOSIS_QA_GEN_INSTRUCTION,
        "prescription": PRESCRIPTION_QA_GEN_INSTRUCTION
    }
    if task not in instructions:
        raise ValueError(f"Unknown task: {task}")
    return instructions[task]


# =========================
# LLM call
# =========================
def _generate_qa_for_chunk(
    client,
    instruction: str,
    rel_chunk: List[dict],
    sample_context: str,
    debug: bool = False
) -> List[dict]:
    input_text = (
        f"{'='*20}\n"
        f"IDENTIFIED RELATIONS:\n"
        f"{'='*20}\n"
        f"{json.dumps(rel_chunk, indent=2)}\n\n"
        f"{sample_context}"
    )

    if debug:
        print("QA Gen Input (head):")
        print(input_text)

    try:
        out = run_instruction_prompt(client, instruction=instruction, input_text=input_text)
        raw_text = out.get("text", "")

        if debug:
            print("QA Gen Output (head):")
            print(raw_text)

        questions = parse_base_questions(raw_text, max_tries=10)
        if not questions:
            log("Failed to parse QA output", level="WARN")
            return []
        return questions

    except Exception as e:
        log(f"QA generation exception: {type(e).__name__}: {str(e)}", level="ERROR")
        import traceback
        log(f"Traceback: {traceback.format_exc()}", level="ERROR")
        return []


def _get_chunk_relation_ids(rel_chunk: List[dict]) -> List[str]:
    return [str(r["relation_id"]) for r in rel_chunk if "relation_id" in r]


# =========================
# other-sample distractors
# =========================
def _collect_forbidden_terms(rel_chunk: List[dict]) -> List[str]:
    """
Collect forbidden terms used to avoid leakage when sampling other-patient distractors.
Includes entity_1/entity_2 so they will never appear as distractors.
    """
    out = []
    for r in rel_chunk:
        for k in ("entity_1", "entity_2"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
  # dedup
    seen = set()
    uniq = []
    for x in out:
        xl = x.lower()
        if xl in seen:
            continue
        seen.add(xl)
        uniq.append(x)
    return uniq


def _sample_other_distractors(
    dataset,
    sid: str,
    rel_chunk: List[dict],
    task: str,
    n_other: int = 10,
    seed: Optional[int] = None,
) -> Tuple[List[str], Optional[str]]:
    """
Sample n_other distractors from a different sample/patient.
    Return：(other_texts, other_sid)
    """
    forbidden = _collect_forbidden_terms(rel_chunk)

  # Pick another sample (diagnosis scope) that does not contain forbidden events
    try:
        other_sid = dataset.random_sample_excluding_forbidden_events(
            forbidden_events=forbidden,
            mode="single",
            search_scope="diagnosis",
            match_mode="substring",
            seed=seed,
            max_tries=200,
        )
    except Exception:
  # If no suitable sample is found, return empty
        return [], None

  # Sample n_other diagnosis events from the selected sample
    other_texts = dataset.sample_event_texts(
        sid=other_sid,
        n=n_other,
        category="diagnosis",
        seed=seed,
        dedup=True,
    )
    return other_texts, other_sid


def _build_sample_context(dataset, sid: str, task: str, rel_chunk: List[dict], seed: Optional[int] = None) -> Tuple[str, List[str]]:
    """
Build context for QA generation and sample 10 other-patient distractors.
    Return：(sample_context, other10)
    """
    other10, other_sid = _sample_other_distractors(dataset, sid, rel_chunk, task, n_other=10, seed=seed)

    ctx = []
    ctx.append(f"\n{'===================='}\nFORBIDDEN_EVENTS (These events MUST NOT be selected as distractors)\n{'===================='}\n")
    ctx.append(dataset.transform_sample_text(sid, task, compact_json=True)+"{" + str(other10) + "}")
    # ctx.append(other10)
    # ctx.append(json.dumps(other10, ensure_ascii=False, indent=2))
    ctx.append("\n")
    ctx.append("====================")
    ctx.append("\n")
    return "".join(ctx), other10


# =========================
# postprocess: merge + dedup + shuffle
# =========================
def _to_name(x: Any) -> str:
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, dict):
        for k in ("entity_name", "name", "label", "text"):
            v = x.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def _wrap_name(name: str, dtype: str) -> Dict[str, Any]:
    return {"entity_name": name, "type": dtype}


def _merge_25_distractors(
    qa: Dict[str, Any],
    other10: List[str],
    seed: Optional[int] = None,
    n_llm: int = 15,
    total: int = 25,
) -> Dict[str, Any]:
    """
- Take up to 15 distractors generated by the LLM.
- Take up to 10 distractors from another sample (other10).
- Merge, deduplicate, shuffle, and keep 25 distractors.
    """
    llm_ds = qa.get("distractors", [])
    if not isinstance(llm_ds, list):
        llm_ds = []

    llm_names = []
    for d in llm_ds:
        n = _to_name(d)
        if n:
            llm_names.append(n)
        if len(llm_names) >= n_llm:
            break

    other_names = [x.strip() for x in (other10 or []) if isinstance(x, str) and x.strip()][: (total - n_llm)]

    merged = []
    seen = set()
    for name, dtype in ([(n, "other_sample") for n in other_names] + [(n, "llm") for n in llm_names]):
        k = name.lower()
        if k in seen:
            continue
        seen.add(k)
        merged.append(_wrap_name(name, dtype))

    rng = np.random.default_rng(seed)
    rng.shuffle(merged)
    merged = merged[:total]

    qa["distractors"] = merged
    qa["n_distractors"] = len(merged)
    return qa


# =========================
# QA validation
# =========================
def _validate_and_enrich_qa(
    qa: dict,
    sid: str,
    chunk_relation_ids: List[str],
    qa_id_counter: int
) -> Optional[dict]:
    qa["sample_id"] = sid
    qa.setdefault("base_question_id", str(qa_id_counter))
    qa.setdefault("paraphrase_version", 0)

    rid = str(qa.get("relation_id", "")).strip()
    if not rid:
        if len(chunk_relation_ids) == 1:
            qa["relation_id"] = chunk_relation_ids[0]
        else:
            log("Missing relation_id in multi-relation chunk", level="WARN")
            return None
    else:
        if chunk_relation_ids and rid not in chunk_relation_ids:
            log(f"relation_id {rid} not in chunk", level="WARN")
            return None
        qa["relation_id"] = rid

    return qa


# =========================
# main entry
# =========================
def generate_base_qas(
    dataset,
    client,
    samples: List[Dict[str, Any]],
    task: str,
    batch_size: int = 1,
    debug: bool = False
) -> List[Dict[str, Any]]:
    instruction = _get_instruction(task)
    qa_id_counter = 0

    output_samples = []
    successful_other_chunks = 0
    total_chunks = 0

    for sample_i, sample in enumerate(samples):
        sid = sample.get("sample_id")
        relations = sample.get("verified_relations", [])

        if not relations:
            output_samples.append({**sample, "base_questions": []})
            continue

        log(f"\n[{sample_i+1}/{len(samples)}] Generating QA for sample: {sid} ({len(relations)} relations)", level="INFO")

        chunks = list(chunk_list(relations, batch_size))
        all_qas = []

        for chunk_i, rel_chunk in enumerate(chunks):
            total_chunks += 1
            chunk_relation_ids = _get_chunk_relation_ids(rel_chunk)
            log(f"  Chunk {chunk_i+1}/{len(chunks)}: {len(rel_chunk)} relations", level="INFO")

            seed = (hash((sid, chunk_i)) & 0xFFFFFFFF)

            # 1) build context + other10
            try:
                sample_context, other10 = _build_sample_context(dataset, sid, task, rel_chunk, seed=seed)
                if other10:
                    successful_other_chunks += 1
            except Exception as e:
                log(f"  [STAGE 3 ERROR] Failed to build context: {e}", level="ERROR")
                import traceback
                log(f"  Traceback: {traceback.format_exc()}", level="ERROR")
                continue

            questions = _generate_qa_for_chunk(client, instruction, rel_chunk, sample_context, debug)
            if not questions:
                log(f"  No questions generated for chunk {chunk_i+1}", level="WARN")
                continue

            # 3) merge other10 + llm15 => 25, dedup + shuffle, validate
            for qa in questions:
                try:
                    qa = _merge_25_distractors(qa, other10, seed=(hash((sid, qa_id_counter)) & 0xFFFFFFFF))
                    enriched = _validate_and_enrich_qa(qa, sid, chunk_relation_ids, qa_id_counter)
                    if enriched:
                        all_qas.append(enriched)
                        qa_id_counter += 1
                except Exception as e:
                    log(f"  Failed to process QA: {e}", level="ERROR")
                    continue

        log(f"  Generated {len(all_qas)} valid QAs for sample {sid}", level="INFO")
        output_samples.append({**sample, "base_questions": all_qas})

    total_qas = sum(len(s.get("base_questions", [])) for s in output_samples)
    success_rate = (successful_other_chunks / total_chunks * 100) if total_chunks else 0.0

    log(f"\n{'='*60}", level="INFO")
    log("QA generation complete:", level="INFO")
    log(f"  - Total QAs: {total_qas} across {len(output_samples)} samples", level="INFO")
    log(f"  - Other-sample success rate: {successful_other_chunks}/{total_chunks} ({success_rate:.1f}%)", level="INFO")
    log(f"{'='*60}", level="INFO")

    return output_samples
