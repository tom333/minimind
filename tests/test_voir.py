"""Notes du corpus « écrire en voyant » (corpus/voir.py:annotate) sur des fonctions écrites à la main. La même fonction
note le corpus d'entraînement et les lignes écrites par le modèle au banc : ces cas fixent ce qu'elle dit."""

from corpus.voir import MACHINE

SPACE = {}
exec(MACHINE, SPACE)  # notre propre code et des fonctions écrites ici : pas besoin du bac à sable


def notes(head, body, name, *args):
    """La note de chaque ligne du corps, calculée sur la fonction écrite jusqu'à cette ligne."""
    return [SPACE["annotate"](head + "\n" + "\n".join(body[: i + 1]), name, args) for i in range(len(body))]


TOTAL = ["    total = 0", "    result = []", "    for n in numbers:", "        total += n", "        result.append(total)", "    return result"]
SIGN = ["    if x > 0:", "        return 'pos'", "    elif x < 0:", "        return 'neg'", "    else:", "        return 'zero'"]


def test_boucle_trois_executions_montrees():
    assert notes("def running_total(numbers):", TOTAL, "running_total", [3, 1, 2, 5]) == [
        "total = 0",
        "result = []",
        "n = 3 | n = 1 | n = 2 | …",
        "total = 3 | total = 4 | total = 6 | …",
        "result = [3] | result = [3, 4] | result = [3, 4, 6] | …",
        "rend [3, 4, 6, 11]",
    ]
    # trois tours exactement : le passage qui constate la fin de la boucle n'est pas une quatrième exécution
    assert notes("def running_total(numbers):", TOTAL, "running_total", [1, 2, 3])[2] == "n = 1 | n = 2 | n = 3"
    assert notes("def running_total(numbers):", TOTAL, "running_total", [])[2:] == ["aucun tour", "non atteinte", "non atteinte", "rend []"]


def test_branches():
    assert notes("def sign(x):", SIGN, "sign", -4) == ["non", "non atteinte", "oui", "rend 'neg'", "non atteinte", "non atteinte"]
    assert notes("def sign(x):", SIGN, "sign", 0) == ["non", "non atteinte", "non", "non atteinte", "oui", "rend 'zero'"]


def test_la_note_porte_sur_la_fonction_ecrite_jusque_la():
    """Boucle while dont l'incrément vient plus tard : au moment où la condition est écrite, elle tourne sans fin."""
    body = ["    i = 0", "    while i < len(xs):", "        if xs[i] > t:", "            return xs[i]", "        i += 1", "    return None"]
    assert notes("def first_big(xs, t):", body, "first_big", [1, 5, 9], 4) == [
        "i = 0",
        "oui | oui | oui | …",
        "non | non | non | …",
        "non atteinte",
        "i = 1",
        "non atteinte",
    ]


def test_recursion_erreur_et_comprehension():
    assert notes("def fact(n):", ["    if n <= 1:", "        return 1", "    return n * fact(n - 1)"], "fact", 5) == ["non", "non atteinte", "rend 120"]
    assert notes("def bad(xs):", ["    s = 0", "    for x in xs:", "        s += x[0]", "    return s"], "bad", [1, 2]) == [
        "s = 0",
        "x = 1 | x = 2",
        "erreur : TypeError",
        "non atteinte",
    ]
    body = ["    result = []", "    for word in ['#%s#' % w for w in toks]:", "        result.append([word[b:b + 3] for b in range(len(word) - 2)])", "    return result"]
    assert notes("def triletter(toks):", body, "triletter", "ab")[1:3] == ["word = '#a#' | word = '#b#'", "result = [['#a#']] | result = [['#a#'], ['#b#']]"]


def test_lignes_que_seul_un_modele_ecrit():
    """Le corpus est normalisé par ast.unparse ; au banc, le modèle peut écrire des commentaires ou des fautes."""
    body = ["    # on double", "    if x > 0:  # positif", "        x = x", "    return(x * 2)", "    y = = 3"]
    assert notes("def double(x):", body, "double", 4) == ["non atteinte", "oui", "x = 4", "rend 8", "erreur : SyntaxError"]
