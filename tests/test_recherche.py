"""Recherche BM25 de corpus/recherche.py sur un petit index écrit à la main."""

from corpus.recherche import Index, words

FUNCS = [
    {"name": "count_vowels", "head": 'def count_vowels(s):\n    """Count the vowels of a string."""', "body": ["    return sum(c in 'aeiou' for c in s)"]},
    {"name": "is_prime", "head": 'def is_prime(n):\n    """True when n is a prime number."""', "body": ["    return n > 1 and all(n % d for d in range(2, n))"]},
    {"name": "reverseWords", "head": 'def reverseWords(text):\n    """Reverse the order of the words."""', "body": ["    return ' '.join(text.split()[::-1])"]},
]


def test_words_split_identifiers():
    assert words("reverseWords(text_in) == 3") == ["reverse", "words", "text", "in", "3"]


def test_top_ranks_by_name_and_docstring_and_excludes_names():
    index = Index(FUNCS)
    assert [r[0] for r in index.top(["prime numbers below n", "reverse words of a sentence"], 2)] == [1, 2]
    assert index.top(["prime numbers below n"], 3) == [[1]]  # seule fonction qui partage un mot
    assert index.top(["count vowels in a string"], 3)[0][0] == 0
    assert index.top(["count vowels in a string"], 3, [{"count_vowels"}])[0][:1] != [0]
    assert index.top(["zzz unknown"], 2) == [[]]  # aucun mot commun : rien de proposé


def test_top_stress_counts_the_name_three_times():
    index = Index(FUNCS)
    query = "is_prime: reverse the order of the words of a string"  # la docstring noie le nom demandé
    assert index.top([query], 1)[0] == [2]
    assert index.top([query], 1, stress=["is_prime"])[0] == [1]
