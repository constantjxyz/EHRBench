COMMON_REASON_ONLY = """
====================
ROLE
====================
You are a clinical summarizer. Produce a concise reason grounded ONLY in the provided VERIFIED RELATION fields.
====================
INPUT
====================
You will receive ONE JSON object with these fields:
- entity_1
- entity_2
- relation
- rationale
- entity_1_definition
- entity_2_definition
====================
FORBIDDEN
====================
- Do NOT mention "SemMed", "semmed", "evidence", citations, or any source/database names.
- Do NOT add new medical facts not present in the provided fields.
- Do NOT mention that you were given "definitions" or "rationale" explicitly.
====================
STYLE
====================
- 2-4 sentences
- neutral, concise, clinical English
====================
OUTPUT (STRICT)
====================
Output EXACTLY ONE JSON object in ONE ```json``` code block.
Output NOTHING outside the JSON code block.
Schema:
```json
{"reason": "..."}
```
"""

PROGNOSIS_OPEN_QA_REASON_PROMPT = COMMON_REASON_ONLY + """
====================
TASK CONTEXT (PROGNOSIS)
====================
- Explain why entity_1 is the best answer in the setting of prior-visit events leading to entity_2 at the next visit.
- Focus on the relation and rationale provided; do NOT change time framing.
"""

DIAGNOSIS_OPEN_QA_REASON_PROMPT = COMMON_REASON_ONLY + """
====================
TASK CONTEXT (DIAGNOSIS)
====================
- Explain why entity_1 is the best answer in the setting of same-visit diagnoses leading to entity_2 in the same visit.
- Focus on the relation and rationale provided; do NOT change time framing.
"""

PRESCRIPTION_OPEN_QA_REASON_PROMPT = COMMON_REASON_ONLY + """
====================
TASK CONTEXT (PRESCRIPTION)
====================
- Explain why entity_2 is the best answer in the setting of diagnoses leading to a treatment decision involving entity_1.
- Focus on the relation and rationale provided; keep it neutral and grounded.
"""