from typing import List, Dict, Any, Optional, Literal, Tuple
import random
from pydantic import BaseModel, model_validator
from utils.parse.extract_json import parse_json_with_key
from config.mcq_qa_gen_config import TaskType

LETTERS = ["A", "B", "C", "D", "E", "F"]

class MCQRecord(BaseModel):
    record_type: Literal["question"] = "question"
    sample_id: str
    base_question_id: str
    question_id: str
    task: TaskType
    relation_id: str
    question_type: Literal["4choice", "5choice", "6choice"]
    version: int
    question: str
    choice_A: str
    choice_B: str
    choice_C: str
    choice_D: str
    choice_E: Optional[str] = None
    choice_F: Optional[str] = None
    choice_A_type: str
    choice_B_type: str
    choice_C_type: str
    choice_D_type: str
    choice_E_type: Optional[str] = None
    choice_F_type: Optional[str] = None
    answer: Literal["A", "B", "C", "D", "E", "F"]

    @model_validator(mode="after")
    def _sanity(self):
        n = {"4choice": 4, "5choice": 5, "6choice": 6}[self.question_type]
        letters = LETTERS[:n]

        choices, types = [], []
        for L in letters:
            c = getattr(self, f"choice_{L}")
            t = getattr(self, f"choice_{L}_type")
            if not c or not t:
                raise ValueError("Empty choice or type")
            choices.append(c.strip())
            types.append(t.strip())

        if len(set(choices)) != len(choices):
            raise ValueError("Duplicate choices")

        if self.answer not in letters:
            raise ValueError("Invalid answer letter")

        correct_idx = [i for i, t in enumerate(types) if t == "correct"]
        if len(correct_idx) != 1 or letters[correct_idx[0]] != self.answer:
            raise ValueError("Answer mismatch")

        return self
    
    
def build_choice_perms(n: int, seed: int) -> List[List[int]]:
    rng = random.Random(seed)
    base = [[(i + r) % n for i in range(n)] for r in range(n)]
    row_perm = list(range(n))
    col_perm = list(range(n))
    rng.shuffle(row_perm)
    rng.shuffle(col_perm)
    return [[base[r][c] for c in col_perm] for r in row_perm]


def build_distractor_types(distractors: List[Any]) -> List[str]:
    out = []
    for d in distractors:
        if isinstance(d, dict):
            out.append(str(d.get("choice_type", "unrelated")))
        else:
            out.append("unrelated")
    return out


def apply_perm(answer, distractors, distractor_types, perm, n):
    letters = LETTERS[:n]
    choices = [answer] + [d["entity_name"] for d in distractors[: n - 1]]
    types = ["correct"] + distractor_types[: n - 1]

    out, correct_letter = {}, None
    for i, L in enumerate(letters):
        idx = perm[i]
        out[f"choice_{L}"] = choices[idx]
        out[f"choice_{L}_type"] = types[idx]
        if types[idx] == "correct":
            correct_letter = L

    out["answer"] = correct_letter
    return out

# =========================
# Robust JSON parsing
# =========================

def safe_parse_questions(raw_text: str, n_versions: int, question:str) -> Optional[List[str]]:
    try:
        versions = parse_json_with_key(
            raw_text,
            key="question_versions",
            max_tries=5,
        )
        if not isinstance(versions, list) or len(versions) != n_versions:
            return None

        qs = []
        for v in versions:
            q = v.get("context") + " " + question
            if not q:
                return None
            qs.append(q.strip())
        return qs
    except Exception:
        return None