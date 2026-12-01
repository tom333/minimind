"""
Exécuter du code écrit par un modèle sans risque pour la machine : chaque fonction est lancée dans un conteneur Docker
sans réseau, en lecture seule, mémoire et processus limités, chaque test dans un sous-processus limité à 3 s. Seul le
dossier d'échange (le code et les cas de test) est monté, en lecture seule.

run(items) : items = [{"code": "...", "cases": [[args, attendu], ...]}] → liste de booléens (tous les cas réussis ?).
"""

import json
import os
import subprocess
import tempfile

IMAGE = os.environ.get(
    "MINIMIND_SANDBOX_IMAGE", "localhost:32000/minimind-dagster:latest"
)

RUNNER = r'''
import json, subprocess, sys
CHILD = """
import ast, json, math, sys
data = json.loads(sys.stdin.read())
names = [n.name for n in ast.parse(data["code"]).body if isinstance(n, ast.FunctionDef)]
space = {}
exec(data["code"], space)
f = space[names[0]]
for args, expected in data["cases"]:
    got = f(*args)
    if isinstance(expected, float) or isinstance(got, float):
        ok = got is not None and expected is not None and math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9)
    else:
        ok = got == expected or (isinstance(got, tuple) and list(got) == expected)
    if not ok:
        sys.exit(1)
"""
results = []
for item in json.load(open("/w/items.json")):
    try:
        run = subprocess.run([sys.executable, "-I", "-c", CHILD], input=json.dumps(item), capture_output=True, text=True, timeout=3)
        results.append(run.returncode == 0)
    except subprocess.TimeoutExpired:
        results.append(False)
print(json.dumps(results))
'''


def run(items):
    """Résultat de chaque fonction sur ses cas de test (True si tous réussissent), exécutées dans le bac à sable."""
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, "items.json"), "w") as f:
            json.dump(items, f)
        with open(os.path.join(folder, "runner.py"), "w") as f:
            f.write(RUNNER)
        os.chmod(folder, 0o755)
        out = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--read-only",
                "--memory",
                "512m",
                "--cpus",
                "1",
                "--pids-limit",
                "128",
                "--security-opt",
                "no-new-privileges",
                "--cap-drop",
                "ALL",
                "-v",
                f"{folder}:/w:ro",
                "--entrypoint",
                "python",
                IMAGE,
                "-I",
                "/w/runner.py",
            ],
            capture_output=True,
            text=True,
            timeout=60 + 5 * len(items),
            check=True,
        )
    return json.loads(out.stdout.strip().splitlines()[-1])
