"""
Données d'ajustement de l'expert « développement » aux principes de conception (SOLID, YAGNI, KISS, TDD, refactoring…) :
questions et réponses humaines du site Software Engineering de Stack Exchange (licence CC BY-SA 4.0, via
HuggingFaceH4/stack-exchange-preferences). Aucun modèle enseignant : chaque réponse est celle d'un développeur, la
réponse acceptée ou la mieux notée. Les questions qui citent un principe sont présentes deux fois.

Usage : python -m corpus.principes → dataset/code/principes/principes_{train,test}.jsonl (format conversations)
"""

import glob
import html
import json
import random
import re

PRINCIPLES = re.compile(
    r"\b(SOLID|YAGNI|KISS|DRY|TDD|test[- ]driven|single responsibility|open[/ -]closed|liskov|interface segregation|"
    r"dependency (inversion|injection)|refactor\w*|unit tests?|clean code|code smell|coupling|cohesion|design patterns?)\b",
    re.IGNORECASE,
)


def to_text(markup):
    """HTML d'un message Stack Exchange → texte, blocs de code entre ``` et code en ligne entre `."""
    markup = re.sub(
        r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>",
        lambda m: "\n```\n" + m.group(1).strip("\n") + "\n```\n",
        markup,
        flags=re.S,
    )
    markup = re.sub(r"<code>(.*?)</code>", r"`\1`", markup, flags=re.S)
    markup = re.sub(r"<li[^>]*>", "- ", markup)
    markup = re.sub(r"<br\s*/?>|</p>|</li>|</h\d>|</blockquote>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", "", markup))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def best_answer(answers):
    """La réponse acceptée si elle a au moins 2 points, sinon la mieux notée si elle en a au moins 3."""
    chosen = [a for a in answers if a["selected"] and a["pm_score"] >= 2]
    ranked = sorted(answers, key=lambda a: a["pm_score"], reverse=True)
    return (
        chosen[0]
        if chosen
        else (ranked[0] if ranked and ranked[0]["pm_score"] >= 3 else None)
    )


if __name__ == "__main__":
    import pyarrow.parquet as pq

    pairs = []
    for path in sorted(
        glob.glob(
            "dataset/code/principes/data/softwareengineering.stackexchange.com/*.parquet"
        )
    ):
        for row in pq.read_table(path, columns=["question", "answers"]).to_pylist():
            answer = best_answer(row["answers"])
            if answer is None:
                continue
            question, reply = to_text(row["question"]), to_text(answer["text"])
            if len(question) <= 1500 and 200 <= len(reply) <= 3000:
                pairs.append((question, reply))
    rng = random.Random(0)
    rng.shuffle(pairs)
    test, train = pairs[:500], pairs[500:]
    train += [p for p in train if PRINCIPLES.search(p[0] + p[1])]
    rng.shuffle(train)
    for name, items in (("train", train), ("test", test)):
        with open(
            f"dataset/code/principes/principes_{name}.jsonl", "w", encoding="utf-8"
        ) as f:
            for q, a in items:
                conv = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
                f.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
    mention = sum(bool(PRINCIPLES.search(q + a)) for q, a in pairs)
    print(
        f"{len(pairs)} paires question-réponse, dont {mention} citent un principe ; entraînement {len(train)} "
        f"(principes en double), test {len(test)}"
    )
