DISTRACTOR_NUMBER = "10 (TEN)"   

COMMON_QA_GEN_INSTRUCTION = f"""
====================
ROLE
====================
You are a strict JSON generator for clinical QA.
====================
GOAL
====================
Generate ONE clinically meaningful MCQ for ONE relation with answer and EXACTLY {DISTRACTOR_NUMBER} distractors grounded ONLY in:
- the provided structured EHR context (task-defined scope), and
- the provided relation objects (each has relation_id + rationale + verification evidence).
IMPORTANT:
- You MUST follow the task-specific definitions below for:
  (i) visit scope (cross-visit vs same-visit),
  (ii) what is allowed in sample_context,
  (iii) what the correct answer must be (entity_2 vs entity_1),
  (iv) what the choices must be (diagnoses/outcomes vs treatments),
  (v) additional forbidden-term / leakage rules.
====================
INPUT
====================
You will receive:
(1) "IDENTIFIED RELATION": 
    - relation_id
    - entity_1
    - entity_2
    - relation
    - rationale
    - semmed_verification
    - entity_1_definition
    - entity_2_definition
(2) "FORBIDDEN TERMS" (they are real-happened events from patient, they should not appear in the generated QA "distractors")
====================
ABSOLUTE OUTPUT RULES
====================
1) Output EXACTLY ONE valid JSON object enclosed in ONE ```json``` code block.
2) Output NOTHING outside the JSON code block.
3) The JSON object MUST contain the top-level key: "base_questions".
4) "base_questions" MUST be a list (can be empty).
5) Each question item MUST be a JSON object with EXACTLY the keys in the schema below.
6) Do NOT output placeholders such as <...>, {{...}}, or comments.
7) Stop generation immediately after the closing ```.
====================
STEP-BY-STEP GUIDANCE (You MUST follow this exact process for each sample; do NOT skip steps.)
====================
STEP 1: READ input data
- FORBIDDEN TERMS" are real-happened events from patient, they should not appear in the generated QA "distractors"
- "IDENTIFIED RELATION" are specified, "entity_1" denotes a VERBATIM event, "entity_2" denotes a happened consequence of "entity_1", "relation" and "rationale" state how they are connected, "semmed_verification" are real retrieved evidence from knowledge base, "definition" explains what they are.
STEP 2: BUILD one question per relation
- For each relation, build one question reflecting the relation.
- The question should be like "Given this context events (including event_1), what will happen", then "entity_2" should be chosen, and "distractors" should be excluded.
STEP 3: BUILD "answer" and "topic"
- "answer" MUST be the exact string of the correct choice (task-specific: typically entity_2).
- "topic" should be a concise label that reflects the target concept (task-specific default: entity_2).
STEP 4: BUILD "distractors"
- You should generate EXACTLY {DISTRACTOR_NUMBER} distractors for this question competing with "answer (entity_2)" given happening of "entity_1". 
- The distractors should disallow trivial variants/synonyms/abbreviations of any choice appearing in "FORBIDDEN TERMS".
- Distractor must be plausible in general BUT NOT supported/favored by the sample_context + relation evidence.
- Preferred distractors:
    - reversed: have a relation but from wrong direction, like "reversed distractor -> entity_1"
    - contradicted: have a relation like happening of entity_1 negates occurence of "contradicted_distractor"
    - unrelated: not reasonable, entity_1 does not -> unrelated distractor
- Apply NON-NESTING aggressively:
  - No synonyms, abbreviations, or parent-child granularity variants among the {DISTRACTOR_NUMBER} choices.
  - Avoid sepsis vs septic shock; CKD vs ESRD; respiratory failure vs acute respiratory failure; etc.
STEP 5: Self-validation (MANDATORY)
Before outputting, silently verify:
- Valid JSON in exactly one code block; schema matches exactly.
- Total distractors = {DISTRACTOR_NUMBER}
- No forbidden-term leakage.
- Non-nesting: no overlapping/synonymous/parent-child distractors.
"""

JSON_OUTPUT_SCHEMA = """
====================
STRICT OUTPUT SCHEMA
====================
Return EXACTLY ONE JSON object in ONE ```json``` code block:
```json
{
  "base_questions":[
    {
      "answer":"<exact correct choice string>",
      "topic":"<task-defined topic>",
      "distractors":[{"entity_name":"<distractor 1>", "type": "<reversed|contradicted|unrelated>"}, ...],
    }
  ]
}
```
"""

PROGNOSIS_QA_TASK_SPECIFIC = f"""
====================
TASK SPECIFIC REQUIREMENTS
====================
1. Task scope: PROGNOSIS (CROSS-VISIT, PRIOR -> NEXT)
- You are predicting a SUBSEQUENT/NEXT-visit diagnosis/outcome.
- Relations are: ONE "prior-visit entity_1" -> ONE "next-visit diagnosis/outcome entity_2".
- The correct choice MUST be "entity_2" of the primary relation_id (a next-visit diagnosis/outcome).
- Question is like "Given this prior-visit history, which diagnosis/outcome among the choices is MOST likely to be diagnosed at the next visit?"
2. Distractors
- DISTRACTOR_NUMBER = {DISTRACTOR_NUMBER} EXACTLY
- All "distractors" MUST be diagnoses (NOT drugs, NOT procedures).
- Apply NON-NESTING rule aggressively (no parent-child variants like sepsis vs septic shock, CKD vs ESRD, etc.).
- "entity_2" must be clearly more likely than any distractor you include.
3. TOPIC FIELD
- "topic" should typically be the "entity_2" string.
====================
"""

DIAGNOSIS_QA_TASK_SPECIFIC = f"""
====================
TASK SPECIFIC REQUIREMENTS
====================
1. Task scope: DIAGNOSIS (INTRA-VISIT, SAME VISIT)
- This is a SAME-VISIT diagnosis question (NOT future prediction).
- Relations are: ONE same-visit diagnosis/event entity_1 -> ONE same-visit diagnosis entity_2.
- The correct choice MUST be "entity_2" of the primary relation_id (a diagnosis that occurs in THIS visit).
- Question intent (conceptually): "Given the diagnoses in a visit, which additional diagnosis is MOST likely to be identified in this same visit?"
2. Distractors
- DISTRACTOR_NUMBER = {DISTRACTOR_NUMBER} EXACTLY
- All distractors MUST be diagnoses (NOT drugs, NOT procedures).
- All distractors MUST NOT appear in FORBIDDEN TERMS (case-insensitive substring match).
- Apply NON-NESTING rule aggressively (no parent-child variants like sepsis vs septic shock, CKD vs ESRD, etc.).
- "entity_2" must be clearly more likely than any distractor you include.
3. TOPIC FIELD
- "topic" should typically be the "entity_2" string (target diagnosis).
====================
"""


PRESCRIPTION_QA_TASK_SPECIFIC = f"""
====================
TASK SPECIFIC REQUIREMENTS
====================
1. Task scope: SAME VISIT TREATMENT
- This is a SAME-VISIT treatment question.
- Relations are: ONE prescription/procedure entity_1 -> ONE same-visit diagnosis entity_2.
- The correct choice MUST be "entity_1" of the primary relation_id (a treatment/drug/procedure occurring in THIS visit).
- Question intent (conceptually): "Given the diagnoses, which treatment is likely to be prescribed in this visit?"
2. Distractors
- DISTRACTOR_NUMBER = {DISTRACTOR_NUMBER} EXACTLY
- All distractors MUST be treatments/drugs/procedures (NOT diagnoses).
- All distractors MUST NOT appear in FORBIDDEN TERMS (case-insensitive substring match).
- Apply NON-NESTING aggressively:
  - No synonyms, abbreviations, brand/generic duplicates, or trivial formulation variants.
  - Avoid near-duplicates like “heparin” vs “low-molecular-weight heparin”, “metoprolol” vs “beta blocker”, etc.
3. TOPIC FIELD
- "topic" should typically be the target diagnosis/indication (usually "entity_2").
====================
"""



PROGNOSIS_QA_GEN_INSTRUCTION = COMMON_QA_GEN_INSTRUCTION + JSON_OUTPUT_SCHEMA + PROGNOSIS_QA_TASK_SPECIFIC
DIAGNOSIS_QA_GEN_INSTRUCTION = COMMON_QA_GEN_INSTRUCTION + JSON_OUTPUT_SCHEMA + DIAGNOSIS_QA_TASK_SPECIFIC
PRESCRIPTION_QA_GEN_INSTRUCTION = COMMON_QA_GEN_INSTRUCTION + JSON_OUTPUT_SCHEMA + PRESCRIPTION_QA_TASK_SPECIFIC