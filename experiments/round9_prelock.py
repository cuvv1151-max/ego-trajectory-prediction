"""Round 9 pre-ingest records. Run with select, prelock or check. No log access."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = "docs/round9_plan.md"
SEL = "results/round9_selection.json"
LOCK = "results/round9_prelock.json"
P5 = "results/v2_p5_decision.json"


def verdict(comparison, primary_high, guards, min_drives, c1=None):
    """Rates are fractions. Guard order follows the two rows in the plan."""
    if comparison not in ("C1", "C2", "C3"):
        raise ValueError(comparison)
    if comparison == "C3" or (comparison == "C2" and c1 != "confirmed"):
        return "descriptive"
    if (len(guards) != 4 or min_drives < 2 or
            any(v is None or not math.isfinite(v) for v in [primary_high, *guards])):
        return "inconclusive"
    a, b, c, d = guards
    if comparison == "C1":
        safe = a <= .015 and b <= .005 and c <= .05 and d >= -.02
    else:
        safe = a <= .005 and b <= .005 and c <= .015 and d <= .005
    if not safe:
        return "rejected"
    return "confirmed" if primary_high < 0 else "not confirmed"


def data(name):
    path = ROOT / name
    if name == P5 and not path.exists():
        return subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT)
    return path.read_bytes()


def sha(name):
    return hashlib.sha256(data(name).replace(b"\r\n", b"\n")).hexdigest()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def selection():
    freeze = json.loads(data("results/v2_g_freeze.json"))
    require(json.loads(data(P5))["decision"] == "lazy G is G's implementation", P5)
    require(json.loads(data("results/v2_p4_selection.json"))["chosen"] == "G", "Unexpected P4 choice")
    checks = [f"results/v2_runner_check_{city}_17.json" for city in ("boston", "singapore")]
    for f in checks:
        runs = json.loads(data(f))["runs"]
        require(all(runs[k]["identical"] for k in ("pursuit", "H2")), f)
    evidence = checks + [P5, "results/round8_selection.json", "results/v2_g_freeze.json",
                         "results/v2_p4_selection.json", "results/v2_p4_closed_boston.csv",
                         "results/v2_p4_closed_singapore.csv", "docs/v2_dev.md"]
    return dict(plan=sha(PLAN), R0="calibrated switch + pursuit", R1="calibrated switch + H2",
                G=freeze["definition"], implementation="lazy", P="PDM-Closed + pursuit",
                evidence={p: sha(p) for p in evidence})


def prelock():
    require(json.loads(data(SEL)) == selection(), "Selection drift")
    g = json.loads(data("results/v2_g_freeze.json"))
    r8 = "results/round8_lock.json"
    require(sha(r8) == g["round8_lock"], r8)
    files = {**json.loads(data(r8))["files"], **g["models"]}
    for name, expected in files.items():
        with (ROOT / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, name)
    for name, expected in {**g["code"], **g["records"]}.items():
        require(sha(name) == expected, name)
    sources = subprocess.check_output(["git", "ls-files", "src/*.py", "experiments/*.py"],
                                      cwd=ROOT, text=True).splitlines()
    sources = sorted(set(sources) | set(g["code"]) | {"experiments/round9_prelock.py"})
    texts = [PLAN, SEL, r8, "docs/round7_plan.md", "docs/round8_plan.md", *selection()["evidence"]]
    return dict(stage="pre-ingest only", test_access=False, files=files,
                code={p: sha(p) for p in sources}, texts={p: sha(p) for p in texts})


def main(action):
    require(action in ("select", "prelock", "check"), "Use select, prelock or check")
    path, record = (SEL, selection()) if action == "select" else (LOCK, prelock())
    if action == "check" or (ROOT / path).exists():
        require(json.loads(data(path)) == record, "Drift: " + path)
    else:
        with (ROOT / path).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(record, out, indent=2, sort_keys=True)
            out.write("\n")
    print(path, sha(path))


if __name__ == "__main__":
    main(sys.argv[1])
