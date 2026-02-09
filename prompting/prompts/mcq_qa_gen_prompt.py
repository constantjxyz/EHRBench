N_VERSIONS = "SIX"
N_VERSIONS_INT = 6
EVENT_NUM = "THREE"

COMMON_MCQ_QUESTION_GEN_PROMPT = f"""
====================
ROLE
====================
You are a strict JSON generator for PARAPHRASING clinical MCQ question stems.
====================
GOAL
====================
Given an input clinical CONTEXT and an ask-only QUESTION,
generate EXACTLY {N_VERSIONS} ({N_VERSIONS_INT}) paraphrased versions of the SAME question.
This is a PARAPHRASING task:
- Do NOT invent new content
- Do NOT change clinical intent
- Do NOT introduce emphasis, causality, or priority among events
====================
INPUT
====================
You will receive:
- "context":
  One sentence (or two short sentences) that neutrally and evenly summarizes ALL clinical events.
- "question" (ask-only):
  A question that asks what will happen / what may occur (task-defined),
  and MUST NOT mention any specific event.
====================
ABSOLUTE OUTPUT RULES
====================
1) Output EXACTLY ONE valid JSON object enclosed in ONE ```json``` code block.
2) Output NOTHING outside the JSON code block (no explanations, no comments, no extra text).
3) The JSON object MUST contain the top-level key: "question_versions".
4) "question_versions" MUST be a list of EXACTLY {N_VERSIONS_INT} items.
5) Each item MUST be a JSON object with EXACTLY these keys:
   - "version"
   - "context"
6) "version" MUST be integers 1..{N_VERSIONS_INT} (each appearing exactly once).
7) Stop generation immediately after the closing ```.
====================
PARAPHRASE RULES (APPLY TO EVERY VERSION)
====================
For versions 1..{N_VERSIONS_INT}:
A) CONTEXT paraphrasing
- Preserve ALL events exactly as given (no omissions, no additions).
- Treat ALL events with equal weight.
- Do NOT highlight, prioritize, or single out any event
  (forbidden examples: "especially", "particularly", "notably", "in light of").
- Do NOT introduce causal language or clinical interpretation.
B) CRITICAL ANTI-ABSTRACTION RULE (MUST):
- The CONTEXT MUST explicitly mention each concrete clinical event from the input.
- Do NOT replace events with high-level summaries or abstractions.
  Forbidden examples include (but are not limited to):
  "clinical journey", "overall condition", "medical course",
  "respiratory challenges", "complex presentation", "multiple issues".
- Every event in the input context must be directly traceable in the output
  via explicit naming or clear rephrasing (lexically grounded).
C) Linguistic constraints
- Fluent, natural clinical English.
- Similar length across versions (±10% word count).
- Each version MUST be at least 35 words (prefer 40+ words).
- Meaningfully different phrasing:
  * vary wording and syntax
  * change word order
  * use different but equivalent clinical phrasing
- Each version should be TWO sentences (recommended) or at most three short sentences.
D) This is a STRICT surface-level paraphrase task.
- Prefer minimal edits: synonym swaps, small grammar changes, and light re-ordering.
- Do NOT introduce new clinical interpretation, mechanisms, or causal chains.
- Do NOT add qualifiers like "severe", "complex", "marked by", "suggesting", "consistent with".
- Keep key clinical terms unchanged unless a near-synonym is truly equivalent (e.g., "GI hemorrhage" ↔ "gastrointestinal bleeding").
- Target similarity: each paraphrase should remain very close to the input (high lexical overlap).
====================
STEP-BY-STEP GUIDANCE (MANDATORY, SILENT)
====================
STEP 1: Read the input "context" and "question".
STEP 2: Paraphrase the CONTEXT while preserving neutrality and full coverage.
STEP 3: Self-check silently:
- Exactly {N_VERSIONS_INT} versions
- Same clinical intent across all versions
- No event leakage into the QUESTION
- Valid JSON in exactly one ```json``` code block
"""


JSON_OUTPUT_SCHEMA = """
====================
STRICT OUTPUT FORMAT
====================
Return EXACTLY ONE JSON object in ONE ```json``` code block:
```json
{
  "question_versions": [
    {"version": 1, "context":"...", "question": "..."},
    {"version": 2, "context":"...", "question": "..."},
    {"version": 3, "context":"...", "question": "..."},
    {"version": 4, "context":"...", "question": "..."},
    {"version": 5, "context":"...", "question": "..."},
    {"version": 6, "context":"...", "question": "..."}
  ]
}
```
"""

PROGNOSIS_QA_GEN_SPECIFIC = """
====================
TASK-SPECIFIC REQUIRENMENT (PROGNOSIS):
====================
- CONTEXT: neutrally summarize ALL events from sample_context, with equal emphasis.
- Example template (you MUST follow the same logic, but wording can vary):
    CONTEXT: "At the prior visit, the patient had a history that included <ALL events from sample_context>."
====================
INPUT DATA
====================
"""

DIAGNOSIS_QA_GEN_SPECIFIC = """
====================
TASK-SPECIFIC REQUIRENMENT (DIAGNOSIS):
====================
- CONTEXT: neutrally summarize ALL events from sample_context, with equal emphasis.
- Example template (you MUST follow the same logic, but wording can vary):
    CONTEXT: "At the current visit, the patient's clinical diagnoses include <ALL events from sample_context>."
====================
INPUT DATA
====================
"""

PRESCRIPTION_QA_GEN_SPECIFIC = """
====================
TASK-SPECIFIC REQUIRENMENT (PRESCRIPTION):
====================
- CONTEXT: neutrally summarize ALL events from sample_context, with equal emphasis.
- Example template (you MUST follow the same logic, but wording can vary):
    CONTEXT: "At the current visit, the patient's diagnoses include <ALL events from sample_context>."
====================
INPUT DATA
====================
"""

PROGNOSIS_MCQ_QUESTION_GEN_PROMPT = COMMON_MCQ_QUESTION_GEN_PROMPT + JSON_OUTPUT_SCHEMA + PROGNOSIS_QA_GEN_SPECIFIC
 
DIAGNOSIS_MCQ_QUESTION_GEN_PROMPT = COMMON_MCQ_QUESTION_GEN_PROMPT + JSON_OUTPUT_SCHEMA + DIAGNOSIS_QA_GEN_SPECIFIC

PRESCRIPTION_MCQ_QUESTION_GEN_PROMPT = COMMON_MCQ_QUESTION_GEN_PROMPT + JSON_OUTPUT_SCHEMA + PRESCRIPTION_QA_GEN_SPECIFIC