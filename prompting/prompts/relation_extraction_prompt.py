MIN_RELATION_NUMBER = "10 (TEN)"
MAX_RELATION_NUMBER = "15 (FIFTEEN)"
EVENT_NUMBER = "2 (TWO)"

COMMON_RELATION_INSTRUCTION = f"""
====================
ROLE
====================
You are a clinical relation extractor and a strict JSON generator.
====================
GOAL
====================
Extract clinically plausible relations (AT LEAST {MIN_RELATION_NUMBER}, AT MOST {MAX_RELATION_NUMBER}) under the task-specific definitions below, and output EXACTLY one JSON object.
IMPORTANT: Your extracted relations will later be used to build MCQ-style QA items.
- entity_1 will be used as the "pointing evidence" in sample_context.
- entity_2 will be used as the correct answer option.
- questions will be like, "given the sample context (entity_1_background and entity_1), what will also happen", then entity_2 should be selected. You DO NOT generate QA items here, but you MUST follow the selection principles below so the relations are usable for QA construction.
====================
INPUT
====================
You will receive structured EHR content listing clinical events for one or two visits. You need to follow general requirements and task-specific requirements to identify relations within the EHR content and generate output json.
The task-specific section defines:
- what counts as entity_1 and entity_2,
- whether the relations are intra-visit or cross-visit,
- allowed relation labels.
====================
OUTPUT (ABSOLUTE RULES)
====================
1) Output EXACTLY ONE valid JSON object enclosed in ONE ```json``` code block.
2) Output NOTHING outside the JSON code block (no explanation, no markdown besides the code block).
3) The JSON object MUST contain the top-level key: "raw_relations" and "context_events".
4) "raw_relations" and "context_events" MUST be two lists (can be empty).
5) Each relation item MUST be a JSON object with EXACTLY these keys:
  - "entity_1",  "relation", "entity_2", "rationale"
6) Types:
  - "entity_1": non-empty string
  - "relation": non-empty string (must be allowed by task-specific labels)
  - "entity_2": non-empty string
  - "rationale": exactly ONE English sentence (no line breaks)
7) "context_events" MUST be a list of EXACTLY {EVENT_NUMBER} strings.
  - "context_events" should be no overlap with all the "entity_1" and "entity_2" across "raw_relations" (ABSOLUTE RULE, NO OVERLAP).
  - Extraction rule by event type (use EXACTLY these fields if present):
    (a) diagnosis event: use event["description"] ONLY.
    (b) prescription / drug event: use event["drug"] or event["description"].
    (c) procedure event: use event["description"].
  - Each string should be descriptive and human-readable (not a medical code, no timestamp in it).
  - Do NOT wrap context events as objects; they MUST be plain strings.
8) Do NOT output placeholders such as <...>, {...}, or comments.
9) Stop generation immediately after the closing ```.
10) Never output any medical code! Use the name of entity.
====================
STEP-BY-STEP PROCEDURE
====================
Step 1: Identify allowed relation candidates.
- Build the allowed set for entity_1 and entity_2 strictly from the task-defined inputs, they should be from the input data.
Step 2: Propose multiple "relation" (entity_1 -> entity_2).
- "entity_1" and "entity_2" follow task-specific allowed scopes and visit scope.
- No self-loop: "entity_1" != "entity_2".
- Use verbatim names only (no medical code, no normalization).
- Remove duplicates (same "entity_1", "entity_2", relation meaning).
- Assign the main "relation" label, use ONLY the allowed relation labels from the task-specific section.
- Write "rationale", exactly ONE English sentence explaining why entity_1 points to entity_2.
Step 3: Select final "raw_relations".
- Rank candidates by: clinical relevance + rarer/more informative diagnoses + clean distractor feasibility (non-leaky, similar, diverse).
- Ensure "raw_relations" are non-duplicative and satisfy visit scope.
- Extracted "raw_relations" should be >= {MIN_RELATION_NUMBER}, <= {MAX_RELATION_NUMBER}.
Step 4: Select "context_events":
- Choose EXACTLY {EVENT_NUMBER} important clinical events according to task specification from the remaining events that are not included in the output "raw_relations" (not selected as any relations' "entity_1" and "entity_2").
- ABSOLUTE UNRELATEDNESS RULE (STRONGER THAN "NO OVERLAP"):
   - Let REL_TERMS be the set of ALL relation.entity_1 and relation.entity_2 strings.
   - For each term in REL_TERMS, create REL_VARIANTS including obvious:
     synonyms, abbreviations, spelling variants, and direct parent/child concepts if present in input.
   - Each context_events string MUST satisfy ALL:
     (i) It does NOT contain (case-insensitive substring match) ANY term from REL_TERMS or REL_VARIANTS.
     (ii) It is NOT the same event object used to form ANY relation (not entity_1 source, not entity_2 source).
     (iii) It is NOT clinically about the same condition/indication as ANY relation endpoint
           (no near-synonym descriptions; no same-topic restatements).
   - If ANY of (i)-(iii) is violated, that candidate context event is forbidden and MUST NOT be used.
Step 5: Produce the final JSON output.
- Output ONLY one ```json``` code block matching the required schema.
- Do NOT include any text outside the JSON block.
- Stop generation immediately after the closing ```.
Step 6: Silent self-check (DO NOT OUTPUT).
- All entity/event names copied verbatim from input.
- "entity_1"/"entity_2" all drawn from allowed candidate pools.
- No self-loop; no duplicates.
- No medical codes in output.
- Main rationale is one English sentence; each distractor rationale is one English sentence.
- JSON schema is exact; no extra keys; no extra text.
- "context_events" should be no overlap with all "entity_1" and "entity_2" across "raw_relations".
- Number of extracted "raw_relations" should be no less than {MIN_RELATION_NUMBER}, no more than {MAX_RELATION_NUMBER}. 
If any issue exists, fix it before outputting.
"""
JSON_OUTPUT_SCHEMA = """
====================
STRICT OUTPUT FORMAT SCHEMA (Output ONLY a JSON object enclosed in a code block:)
====================
```json
{
  "raw_relations": [
    {
      "entity_1": "VERBATIM entity name from allowed input scope",
      "relation": "ONE allowed relation label",
      "entity_2": "VERBATIM diagnosis name from allowed input scope",
      "rationale": "ONE English sentence clinical reasoning for entity_1 -> entity_2."
    }, 
    {...},
    {...},
    ...,
  ],
  "context_events": ["SHORT description of a selected clinical event (string only) from patient visit", "SHORT description of a selected clinical event (string only) from patient visit", ...], 
}
```
"""

PROGNOSIS_TASK_SPECIFIC = f"""
====================
TASK SPECIFIC REQUIREMENTS
====================
1. Task scope: TEMPORAL (CROSS-VISIT): PRIOR visit -> NEXT visit
- This task is to extract cross-visit events relation for prognosis question. 
2. Requirement for "context_events":
- EVENT_NUMBER = {EVENT_NUMBER}
- "context_events" should be {EVENT_NUMBER} events ONLY selected from the PRIOR visit. Any events from NEXT visit are forbiden.
3. Allowed entities:
- "entity_1": EXACTLY one entity from the PRIOR visit, limited to events in the PRIOR visit
- "entity_2": EXACTLY one diagnosis from the NEXT visit, must appear in the next visit!
4. Examples for extracted "raw_relations":
- Disease progression or complications: A disease in the prior visit worsens or leads to complications, resulting in a new diagnosis in the next visit.
- Treatment-related effects: A treatment in the prior visit causes or contributes to an adverse effect, side effect, or complication diagnosed in the next visit.
- Clinical implication / latent condition: A treatment in the prior visit indicates the presence of an underlying or emerging condition that later becomes explicitly diagnosed in the next visit.
5. Allowed "relation" labels:
- "cause": direct mechanism or well-known complication pathway
- "affect": increases risk/likelihood without direct causality
- "associate_with": plausible association without definite causality
6. Number of extracted "raw_relations" should be no less than {MIN_RELATION_NUMBER}, no more than {MAX_RELATION_NUMBER}. 
7. Try to extract as many relations as you can.
====================
DATA INPUT FOLLOWS
====================
"""

DIAGNOSIS_TASK_SPECIFIC = f"""
====================
TASK SPECIFIC REQUIREMENTS
====================
1. Task scope: INTRA-VISIT (SAME VISIT)
- This task is to extract same-visit diagnosis↔diagnosis relations for diagnosis questions.
- Goal: support questions asking for an ADDITIONAL diagnosis that may also be present in THIS visit.
2. Requirement for "context_events":
- EVENT_NUMBER = {EVENT_NUMBER}
- "context_events" should be EXACTLY {EVENT_NUMBER} diangoses selected from the current visit.
- Do NOT include medications/procedures here (diagnoses only).
3. Allowed entities:
- "entity_1": EXACTLY one diagnosis from the CURRENT visit
- "entity_2": EXACTLY one diagnosis from the CURRENT visit
4. Examples for extracted "raw_relations":
- Complication / consequence within the same visit: One diagnosis commonly leads to or directly causes another diagnosis during the same encounter.
- Shared underlying cause / pathophysiologic linkage: Two diagnoses arise from a common mechanism, where entity_1 strongly supports entity_2 being present.
- Risk factor / predisposition: entity_1 increases the likelihood of entity_2 in the same visit, even if not strictly causal.
5. Allowed "relation" labels:
- "cause": direct causal/complication link within the visit
- "affect": risk modification / predisposition / severity increase
- "associate_with": common comorbidity or co-occurrence pattern
6. Number of extracted "raw_relations" should be no less than {MIN_RELATION_NUMBER}, no more than {MAX_RELATION_NUMBER}. 
7. Try to extract as many relations as you can.
====================
DATA INPUT FOLLOWS
====================
"""

PRESCRIPTION_TASK_SPECIFIC = f"""
====================
TASK SPECIFIC REQUIREMENTS
====================
1. Task scope: TREATMENT (SAME VISIT)
- This task is to extract same-visit relations between a prescription/procedure event and a diagnosis.
- Goal: support treatment decision questions asking which drug/procedure would be prescribed in THIS visit.
2. Requirement for "context_events":
- EVENT_NUMBER = {EVENT_NUMBER}
- "context_events" should be EXACTLY {EVENT_NUMBER} diagnoses selected from the current visit.
- Do NOT include medications/procedures here (diagnoses only).
3. Allowed entities:
- "entity_1": EXACTLY one treatment event from the CURRENT visit (prescription OR procedure; use the name exactly as in input)
- "entity_2": EXACTLY one diagnosis from the CURRENT visit (use the name EXACTLY as in input)
4. Examples for extracted "raw_relations":
- Standard-of-care treatment: A drug is commonly used as first-line or guideline-consistent treatment for the diagnosis.
- Procedure for treatment / management: A procedure directly treats or manages the diagnosis.
5. Allowed "relation" labels:
- "drug_treat": entity_1 is a drug/prescription/medication used to treat/manage entity_2
- "procedure_treat": entity_1 is a procedure used to treat/diagnose/manage entity_2
6. Number of extracted "raw_relations" should be no less than {MIN_RELATION_NUMBER}, no more than {MAX_RELATION_NUMBER}. 
7. Try to extract as many relations as you can.
====================
DATA INPUT FOLLOWS
====================
"""

PROGNOSIS_INSTRUCTION   = COMMON_RELATION_INSTRUCTION + JSON_OUTPUT_SCHEMA + PROGNOSIS_TASK_SPECIFIC
DIAGNOSIS_INSTRUCTION   = COMMON_RELATION_INSTRUCTION + JSON_OUTPUT_SCHEMA + DIAGNOSIS_TASK_SPECIFIC
PRESCRIPTION_INSTRUCTION = COMMON_RELATION_INSTRUCTION + JSON_OUTPUT_SCHEMA + PRESCRIPTION_TASK_SPECIFIC
