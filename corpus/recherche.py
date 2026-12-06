"""
Recherche par mots dans un index de fonctions d'auteur (dataset/code/voir/fonctions*.jsonl) : BM25 (k1 = 1,5,
b = 0,75) sur les mots du nom (compté trois fois), de la docstring et du corps ; la requête est un texte (le nom
demandé et l'énoncé). Les mots d'un identifiant sont séparés (snake_case, camelCase). Fiche 52 (scripts
docs/etudes/scripts/52/recherche_v2.py et suivants, même calcul).
"""

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


def words(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def source(f):
    """Le code d'une fonction de l'index : imports, signature, docstring, corps."""
    return f["head"] + "\n" + "\n".join(f["body"]) + "\n"


class Index:
    def __init__(self, functions, k1=1.5, b=0.75):
        self.names = np.array([f["name"] for f in functions])
        self.sources = [source(f) for f in functions]
        self.vec = CountVectorizer(analyzer=words)
        X = self.vec.fit_transform(" ".join([n] * 3) + " " + s for n, s in zip(self.names, self.sources)).astype(np.float32).tocsr()
        lengths = np.asarray(X.sum(1)).ravel()
        df = np.asarray((X > 0).sum(0)).ravel()
        idf = np.log(1 + (X.shape[0] - df + 0.5) / (df + 0.5))
        coo = X.tocoo()
        weight = idf[coo.col] * coo.data * (k1 + 1) / (coo.data + k1 * (1 - b + b * lengths[coo.row] / lengths.mean()))
        self.WT = sparse.csr_matrix((weight, (coo.row, coo.col)), shape=X.shape).T.tocsr()

    def top(self, queries, k, exclude=None, stress=None):
        """Pour chaque requête, les rangs des k fonctions les plus proches, la plus proche d'abord ; exclude[i] : noms
        jamais proposés pour la requête i ; stress[i] : texte (le nom demandé) dont les mots comptent trois fois, comme
        le nom dans l'index (chaque mot de la requête compte une fois sinon)."""
        out = []
        for lo in range(0, len(queries), 32):
            seen = (self.vec.transform(queries[lo : lo + 32]) > 0).astype(np.float32)
            if stress:
                seen = seen + 2 * (self.vec.transform(stress[lo : lo + 32]) > 0).astype(np.float32)
            scores = (seen @ self.WT).toarray()
            for i, row in enumerate(scores, lo):
                if exclude and exclude[i]:
                    row[np.isin(self.names, list(exclude[i]))] = -np.inf
                best = np.argpartition(-row, min(k, len(row) - 1))[:k]
                out.append([int(j) for j in best[np.argsort(-row[best], kind="stable")] if np.isfinite(row[j]) and row[j] > 0])
        return out
