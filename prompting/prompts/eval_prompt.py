EVAL_MCQ_QA_INSTRUCTION = """
====================
INSTRUCTION
====================
You will be given MULTIPLE independent multiple-choice medical questions.
For EACH question:
- Select the single best answer (single letter) and generate output with JSON requirement.
- Only the final JSON is allowed in the output. No extra text. No explanation. No reasoning.
====================
OUTPUT REQUIREMENTS (STRICT)
====================
- Output the JSON in exactly ONE ```json``` code block.
- "answers" MUST be a list of CAPITAL LETTERS.
- The i-th letter corresponds to the i-th question.
- Each letter MUST be one of the options shown for that question.
====================
SELF-CHECK (silent)
====================
- Valid JSON
- Exactly one code block
- Only English
- Length of answers equals number of questions
- Each answer is a single capital letter and valid option
====================
REQUIRED OUTPUT JSON SCHEMA
====================
```json
{
  "answers": [
    "<Answer 1>", 
    "<Answer 2>", 
    "<Answer 3>",
    ...
  ]
}
```
====================
"""

EVAL_MCQ_QA_THINKING_INSTRUCTION = """
====================
INSTRUCTION
====================
You will be given MULTIPLE independent multiple-choice medical questions.
For EACH question:
- Think step-by-step and select the single best answer (single letter).
- Try to be very very concise. 
====================
OUTPUT REQUIREMENTS (STRICT)
====================
- Output the JSON in exactly ONE ```json``` code block.
- "answers" MUST be a list of CAPITAL LETTERS.
- The i-th letter corresponds to the i-th question.
- Each letter MUST be one of the options shown for that question.
====================
SELF-CHECK (silent)
====================
- Valid JSON
- Exactly one code block
- Length of answers equals number of questions
- Each answer is a single capital letter and valid option
====================
REQUIRED OUTPUT JSON SCHEMA
====================
```json
{
  "answers": [
    "<Answer 1>", 
    "<Answer 2>", 
    "<Answer 3>",
    ...
  ]
}
```
====================
"""

EXTRACT_MCQ_ANSWERS_INSTRUCTION = """
====================
INSTRUCTION
====================
You are given:
RAW QA OUTPUT produced by another model.
Your task:
- If the model's inference is mentioned in the raw output, extract the final selected answer for EACH question as a SINGLE CAPITAL LETTER.
- If you cannot find an answer in the output, make it empty.
====================
OUTPUT REQUIREMENTS (STRICT)
====================
- You MUST output EXACTLY ONE valid JSON object enclosed in ONE ```json``` code block.
- Output ONLY the JSON code block. No other text.
- "answers" MUST be a list of CAPITAL LETTERS.
- The list length MUST equal the number of questions.
- Each letter MUST be one of the options shown for that question.
====================
REQUIRED OUTPUT JSON SCHEMA
====================
```json
{
  "answers": [
    "<Answer 1 (Only a letter like A)>", 
    "<Answer 2 (Only a letter)>", 
    "<Answer 3 (Only a letter)>",
    "<Answer 4 (Only a letter)>",
    "<Answer 5 (Only a letter)>",
  ]
}
```
====================
"""


EVAL_OPEN_QA_INSTRUCTION = """
====================
INSTRUCTION
====================
You will be given MULTIPLE independent clinical open-ended questions.
For EACH question, you must produce TWO fields:
1) "answer": pick one event to answer the question for cause (no extra words)
2) "reason": a concise explanation for why that answer fits the question
====================
CRITICAL RULES
====================
- Do NOT invent new facts. Use only what the question implies.
- "answer" MUST be a short phrase (NOT a sentence).
- "reason" MUST be 1-3 sentences.
- Do NOT include "Answer:" or "Reason:" labels in the strings.
- Do NOT include any extra keys.
====================
OUTPUT REQUIREMENTS (STRICT)
====================
- You MUST output EXACTLY ONE valid JSON object enclosed in ONE ```json``` code block.
- Output NOTHING outside the JSON code block (no explanations, no comments, no extra text).
- The JSON object MUST contain EXACTLY these top-level keys:
  - "answers": a list of strings
  - "reasons": a list of strings
- The i-th answer/reason corresponds to Question i.
- "answers" and "reasons" MUST have the same length, equal to the number of questions.
- Stop generation immediately after the closing ```.
====================
SELF-CHECK (silent)
====================
- One code block only
- Valid JSON
- Only keys: "answers", "reasons"
- Length(answers) == Length(reasons) == #questions
- Each answers[i] is a short phrase (no sentence punctuation like "." at the end)
- Each reasons[i] is 1–3 sentences
- Output NOTHING outside the JSON code block
====================
REQUIRED OUTPUT JSON SCHEMA
====================
```json
{
  "answers": ["...","...","..."],
  "reasons": ["...","...","..."]
}
```
"""