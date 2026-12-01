"""
Conversations qui apprennent au pivot à passer la main à l'expert code (fiche 38) : à une demande de fonction en
français, l'assistant écrit dans le format de l'expert (ligne d'étiquettes de corpus/pratiques.py, en-tête et docstring
en anglais), le corps de la fonction, un test, puis une phrase d'explication. Dans l'assemblage, l'expert code
reconnaît son format et écrit le code.

Les tâches viennent de familles écrites à la main (énoncé français, nom, docstring, solution, générateur d'entrées) : pas
d'enseignant. Les sorties attendues sont calculées en exécutant la solution de référence. Huit familles sont tenues à
part : jamais vues à l'entraînement, elles mesurent si l'assemblage sait écrire une fonction nouvelle.

Usage : python -m corpus.appel_code → dataset/code/sft_appel_code.jsonl (appels au code, appels à l'exécution,
        conversations ordinaires) et dataset/code/appel_code_test.jsonl (questions, entrées et sorties attendues)
"""

import json
import random

L = lambda r: [r.randint(-9, 20) for _ in range(r.randint(3, 7))]  # noqa: E731
W = lambda r: " ".join(
    r.choice(["chat", "maison", "bleu", "arbre", "soleil", "eau", "rapide", "lune"])
    for _ in range(r.randint(2, 5))
)  # noqa: E731
S = lambda r: "".join(r.choice("abcdeilmnorstu") for _ in range(r.randint(3, 9)))  # noqa: E731

# (énoncé, noms possibles, paramètres, docstring, corps, entrées aléatoires) ; {k} : constante tirée au hasard
FAMILIES = [
    (
        "renvoie les nombres pairs d'une liste",
        ["even_numbers", "keep_even"],
        "values",
        "Return the even numbers of a list.",
        "return [x for x in values if x % 2 == 0]",
        lambda r: (L(r),),
    ),
    (
        "renvoie les nombres impairs d'une liste",
        ["odd_numbers", "keep_odd"],
        "values",
        "Return the odd numbers of a list.",
        "return [x for x in values if x % 2 != 0]",
        lambda r: (L(r),),
    ),
    (
        "calcule la moyenne d'une liste de nombres (0 si la liste est vide)",
        ["mean", "average"],
        "values",
        "Return the mean of a list of numbers, 0 for an empty list.",
        "if not values:\n        return 0\n    return sum(values) / len(values)",
        lambda r: (L(r) if r.random() < 0.9 else [],),
    ),
    (
        "renvoie le plus grand élément d'une liste (None si elle est vide)",
        ["largest", "max_value"],
        "values",
        "Return the largest element, or None for an empty list.",
        "return max(values) if values else None",
        lambda r: (L(r),),
    ),
    (
        "renvoie le plus petit élément d'une liste (None si elle est vide)",
        ["smallest", "min_value"],
        "values",
        "Return the smallest element, or None for an empty list.",
        "return min(values) if values else None",
        lambda r: (L(r),),
    ),
    (
        "calcule la somme des carrés des nombres d'une liste",
        ["sum_of_squares", "squares_total"],
        "values",
        "Return the sum of the squares of the numbers.",
        "return sum(x * x for x in values)",
        lambda r: (L(r),),
    ),
    (
        "inverse une chaîne de caractères",
        ["reverse_string", "reversed_text"],
        "text",
        "Return the string reversed.",
        "return text[::-1]",
        lambda r: (S(r),),
    ),
    (
        "compte les voyelles d'une chaîne",
        ["count_vowels", "vowel_count"],
        "text",
        "Count the vowels of a string.",
        "return sum(1 for c in text.lower() if c in 'aeiouy')",
        lambda r: (S(r),),
    ),
    (
        "vérifie si un mot est un palindrome",
        ["is_palindrome", "palindrome"],
        "word",
        "Return True if the word is a palindrome.",
        "return word == word[::-1]",
        lambda r: (r.choice([S(r), "radar", "kayak", "abba", "level"]),),
    ),
    (
        "calcule la factorielle d'un entier positif",
        ["factorial", "fact"],
        "n",
        "Return n! for n >= 0.",
        "result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
        lambda r: (r.randint(0, 10),),
    ),
    (
        "renvoie le n-ième nombre de Fibonacci (fib(0) = 0, fib(1) = 1)",
        ["fibonacci", "fib"],
        "n",
        "Return the n-th Fibonacci number.",
        "a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        lambda r: (r.randint(0, 20),),
    ),
    (
        "vérifie si un entier est premier",
        ["is_prime", "prime"],
        "n",
        "Return True if n is a prime number.",
        "if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True",
        lambda r: (r.randint(0, 60),),
    ),
    (
        "compte combien de fois un élément apparaît dans une liste",
        ["count_occurrences", "occurrences"],
        "values, item",
        "Count how many times item appears in values.",
        "return sum(1 for x in values if x == item)",
        lambda r: (L(r), r.randint(-2, 5)),
    ),
    (
        "supprime les doublons d'une liste en gardant l'ordre",
        ["unique", "remove_duplicates"],
        "values",
        "Return the list without duplicates, keeping the order.",
        "seen = set()\n    result = []\n    for x in values:\n        if x not in seen:\n            seen.add(x)\n            result.append(x)\n    return result",
        lambda r: ([r.randint(0, 5) for _ in range(r.randint(3, 9))],),
    ),
    (
        "renvoie les éléments d'une liste supérieurs à {k}",
        ["greater_than", "above"],
        "values",
        "Return the elements greater than {k}.",
        "return [x for x in values if x > {k}]",
        lambda r: (L(r),),
    ),
    (
        "multiplie chaque élément d'une liste par {k}",
        ["scale", "multiply_all"],
        "values",
        "Multiply every element by {k}.",
        "return [x * {k} for x in values]",
        lambda r: (L(r),),
    ),
    (
        "renvoie la longueur du mot le plus long d'une phrase",
        ["longest_word_length", "max_word_length"],
        "sentence",
        "Return the length of the longest word.",
        "return max((len(w) for w in sentence.split()), default=0)",
        lambda r: (W(r),),
    ),
    (
        "met en majuscule la première lettre de chaque mot",
        ["capitalize_words", "title_words"],
        "sentence",
        "Capitalize the first letter of each word.",
        "return ' '.join(w[:1].upper() + w[1:] for w in sentence.split())",
        lambda r: (W(r),),
    ),
    (
        "calcule la somme des chiffres d'un entier positif",
        ["digit_sum", "sum_digits"],
        "n",
        "Return the sum of the digits of n.",
        "return sum(int(d) for d in str(n))",
        lambda r: (r.randint(0, 99999),),
    ),
    (
        "calcule le plus grand commun diviseur de deux entiers",
        ["gcd", "greatest_common_divisor"],
        "a, b",
        "Return the greatest common divisor of a and b.",
        "while b:\n        a, b = b, a % b\n    return a",
        lambda r: (r.randint(1, 100), r.randint(1, 100)),
    ),
    (
        "convertit une température de degrés Celsius en Fahrenheit",
        ["celsius_to_fahrenheit", "to_fahrenheit"],
        "celsius",
        "Convert Celsius to Fahrenheit.",
        "return celsius * 9 / 5 + 32",
        lambda r: (r.randint(-20, 40),),
    ),
    (
        "renvoie l'indice du plus grand élément d'une liste non vide",
        ["argmax", "index_of_max"],
        "values",
        "Return the index of the largest element.",
        "return values.index(max(values))",
        lambda r: (L(r),),
    ),
    (
        "compte les mots d'une phrase",
        ["word_count", "count_words"],
        "sentence",
        "Count the words of a sentence.",
        "return len(sentence.split())",
        lambda r: (W(r),),
    ),
    (
        "renverse l'ordre des mots d'une phrase",
        ["reverse_words", "words_backwards"],
        "sentence",
        "Return the sentence with its words in reverse order.",
        "return ' '.join(reversed(sentence.split()))",
        lambda r: (W(r),),
    ),
    (
        "aplatit une liste de listes",
        ["flatten", "flat"],
        "lists",
        "Flatten a list of lists.",
        "return [x for sub in lists for x in sub]",
        lambda r: ([L(r)[: r.randint(0, 3)] for _ in range(r.randint(1, 4))],),
    ),
    (
        "renvoie la liste des carrés des entiers de 1 à n",
        ["squares", "square_list"],
        "n",
        "Return the squares of 1..n.",
        "return [i * i for i in range(1, n + 1)]",
        lambda r: (r.randint(0, 9),),
    ),
    (
        "calcule la somme des entiers de 1 à n",
        ["sum_to_n", "triangular"],
        "n",
        "Return 1 + 2 + ... + n.",
        "return n * (n + 1) // 2",
        lambda r: (r.randint(0, 100),),
    ),
    (
        "renvoie la valeur absolue de chaque élément d'une liste",
        ["absolute_values", "abs_all"],
        "values",
        "Return the absolute value of each element.",
        "return [abs(x) for x in values]",
        lambda r: (L(r),),
    ),
    (
        "supprime les chaînes vides d'une liste",
        ["drop_empty", "non_empty"],
        "items",
        "Remove the empty strings.",
        "return [s for s in items if s]",
        lambda r: ([r.choice(["", S(r)]) for _ in range(r.randint(2, 6))],),
    ),
    (
        "trie une liste de mots par longueur croissante",
        ["sort_by_length", "by_length"],
        "words",
        "Sort words by length.",
        "return sorted(words, key=len)",
        lambda r: (W(r).split(),),
    ),
    (
        "compte le nombre de chiffres d'un entier positif",
        ["count_digits", "digit_count"],
        "n",
        "Return the number of digits of n.",
        "return len(str(n))",
        lambda r: (r.randint(0, 10**6),),
    ),
    (
        "vérifie si un entier positif est une puissance de deux",
        ["is_power_of_two", "power_of_two"],
        "n",
        "Return True if n is a power of two.",
        "return n > 0 and n & (n - 1) == 0",
        lambda r: (r.choice([r.randint(1, 100), 2 ** r.randint(0, 8)]),),
    ),
    (
        "renvoie les éléments communs à deux listes, dans l'ordre de la première",
        ["common", "intersection"],
        "first, second",
        "Return the elements of first that are also in second.",
        "return [x for x in first if x in second]",
        lambda r: (
            [r.randint(0, 6) for _ in range(5)],
            [r.randint(0, 6) for _ in range(5)],
        ),
    ),
    (
        "découpe une liste en morceaux de taille {k}",
        ["chunks", "split_into_chunks"],
        "values",
        "Split values into chunks of size {k}.",
        "return [values[i:i + {k}] for i in range(0, len(values), {k})]",
        lambda r: (L(r),),
    ),
    (
        "compte les nombres négatifs d'une liste",
        ["count_negatives", "negatives"],
        "values",
        "Count the negative numbers.",
        "return sum(1 for x in values if x < 0)",
        lambda r: (L(r),),
    ),
    (
        "renvoie le produit des éléments d'une liste",
        ["product", "multiply"],
        "values",
        "Return the product of the elements.",
        "result = 1\n    for x in values:\n        result *= x\n    return result",
        lambda r: ([r.randint(-3, 5) for _ in range(r.randint(1, 5))],),
    ),
    # tenues à part : jamais vues à l'entraînement
    (
        "renvoie le deuxième plus grand élément distinct d'une liste (None s'il n'existe pas)",
        ["second_largest"],
        "values",
        "Return the second largest distinct element, or None.",
        "distinct = sorted(set(values))\n    return distinct[-2] if len(distinct) > 1 else None",
        lambda r: (L(r),),
    ),
    (
        "compte les consonnes d'une chaîne",
        ["count_consonants"],
        "text",
        "Count the consonants of a string.",
        "return sum(1 for c in text.lower() if c.isalpha() and c not in 'aeiouy')",
        lambda r: (S(r),),
    ),
    (
        "renvoie la somme des nombres pairs d'une liste",
        ["sum_even"],
        "values",
        "Return the sum of the even numbers.",
        "return sum(x for x in values if x % 2 == 0)",
        lambda r: (L(r),),
    ),
    (
        "vérifie si une liste est triée par ordre croissant",
        ["is_sorted"],
        "values",
        "Return True if the list is sorted.",
        "return all(a <= b for a, b in zip(values, values[1:]))",
        lambda r: (sorted(L(r)) if r.random() < 0.5 else L(r),),
    ),
    (
        "renvoie la différence entre le plus grand et le plus petit élément d'une liste non vide",
        ["value_range"],
        "values",
        "Return max - min.",
        "return max(values) - min(values)",
        lambda r: (L(r),),
    ),
    (
        "compte les majuscules d'une chaîne",
        ["count_upper"],
        "text",
        "Count the uppercase letters.",
        "return sum(1 for c in text if c.isupper())",
        lambda r: ("".join(r.choice("aBcDeF") for _ in range(r.randint(3, 8))),),
    ),
    (
        "renvoie la liste des diviseurs d'un entier positif",
        ["divisors"],
        "n",
        "Return the divisors of n.",
        "return [d for d in range(1, n + 1) if n % d == 0]",
        lambda r: (r.randint(1, 60),),
    ),
    (
        "renvoie le nombre de mots commençant par une voyelle",
        ["vowel_words"],
        "sentence",
        "Count the words starting with a vowel.",
        "return sum(1 for w in sentence.split() if w[0].lower() in 'aeiouy')",
        lambda r: (W(r),),
    ),
]
HELD_OUT = 8  # les dernières familles
ASK = [
    "Écris une fonction Python qui {task}.",
    "Code une fonction Python qui {task}.",
    "J'ai besoin d'une fonction Python qui {task}.",
    "Comment écrire en Python une fonction qui {task} ?",
]


def task(rng, family):
    """(question, nom, paramètres, docstring, corps, cas de test [(entrées, sortie)]) d'une famille, constante tirée."""
    text, names, params, doc, body, inputs = family
    k = rng.randint(2, 5)
    name, body = rng.choice(names), body.replace("{k}", str(k))
    namespace = {}
    exec(f"def {name}({params}):\n    {body}\n", namespace)
    cases = []
    for _ in range(5):
        args = inputs(rng)
        cases.append(
            (
                args,
                namespace[name](*[list(a) if isinstance(a, list) else a for a in args]),
            )
        )
    question = rng.choice(ASK).format(task=text.replace("{k}", str(k)))
    return question, name, params, doc.replace("{k}", str(k)), body, cases


def call(name, args):
    return f"{name}({', '.join(repr(a) for a in args)})"


def conversation(rng, family):
    """Une conversation d'appel à l'expert code, et ses cas de test."""
    question, name, params, doc, body, cases = task(rng, family)
    args, expected = cases[0]
    answer = (
        f'# pratiques : fonctions courtes ; documenté ; tests\ndef {name}({params}):\n    """{doc}"""\n    {body}\n\n\n'
        f"assert {call(name, args)} == {expected!r}\n\nLa fonction {name} : {family[0].replace('{k}', 'k')}."
    )
    return (
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        name,
        cases,
    )


if __name__ == "__main__":
    from .appel_execution import conversation as execution_conversation

    rng = random.Random("appel-code")
    seen = FAMILIES[:-HELD_OUT]
    calls = [
        json.dumps(
            {"conversations": conversation(rng, rng.choice(seen))[0]},
            ensure_ascii=False,
        )
        for _ in range(12_000)
    ]
    executions = []
    while len(executions) < 6_000:
        c = execution_conversation(rng)
        if c:
            executions.append(json.dumps({"conversations": c[0]}, ensure_ascii=False))
    ordinary = [
        line.rstrip("\n")
        for line in open("dataset/code/sft_pivot.jsonl", encoding="utf-8")
    ]
    random.Random(2).shuffle(ordinary)
    train = calls + executions + ordinary[:6_000]
    rng.shuffle(train)
    with open("dataset/code/sft_appel_code.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(train) + "\n")
    rng_test, test = random.Random("appel-code-test"), []
    for split, families, n in (
        ("vues", seen, 60),
        ("nouvelles", FAMILIES[-HELD_OUT:], 40),
    ):
        for i in range(n):
            question, name, params, _, _, cases = task(
                rng_test, families[i % len(families)]
            )
            test.append(
                json.dumps(
                    {
                        "question": question,
                        "cases": [[list(a), e] for a, e in cases],
                        "split": split,
                    },
                    ensure_ascii=False,
                )
            )
    with open("dataset/code/appel_code_test.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(test) + "\n")
    print(
        f"entraînement : {len(calls)} appels au code ({len(seen)} familles), {len(executions)} appels à l'exécution, 6 000 ordinaires ; "
        f"test : {len(test)} questions (60 de familles vues, 40 de {HELD_OUT} familles nouvelles)"
    )
