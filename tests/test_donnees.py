"""corpus/donnees.py : tâches d'analyse de tableaux générées par programme (sans bac à sable ici)."""

import ast
import random

from corpus.donnees import DOMAINS, questions, task


def test_every_domain_offers_questions_with_valid_reference_code():
    rng = random.Random(0)
    for _, columns in DOMAINS.values():
        for name, question, body in questions(columns, rng):
            assert name.isidentifier() and question.endswith(".")
            ast.parse(f"def {name}(df):\n    {body}\n")


def test_task_prompt_holds_columns_question_and_one_example_table():
    t = task("sales", random.Random(1))
    assert t["prompt"].startswith("import pandas as pd\n\n\ndef ") and "EXAMPLE" in t["prompt"]
    assert all(f"'{c}'" in t["prompt"] for c in DOMAINS["sales"][1])
    assert len(t["calls"]) == 9 and all(c.startswith(t["name"] + "(pd.DataFrame({") for c in t["calls"])
    ast.parse(t["prompt"].replace("EXAMPLE", "None") + t["solution"])
