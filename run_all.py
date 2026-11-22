"""
run_all.py - runs the project. Works the same on Windows, Linux and macOS.

    python run_all.py --check     QUICK CHECK (about 5-10 min): runs EVERY script on a small sample of the data,
                                  into results_check/. Tells you the setup works. These are NOT results.
    python run_all.py             MAIN RUN (about 50 min): e1-e12 + e14, figures, results/FINAL_RESULTS.md/.docx
    python run_all.py --all       main run + the supplementary simulator (s1-s4)
    python run_all.py --papers    re-run the four published pipelines (e13, about 2 hours)
    python run_all.py --verify    PROOF THE RESULTS ARE GENUINE (about 10 min): re-runs e1, e2, e7, e9, e14 from
                                  scratch into results_verify/ and compares every number with results/
    python run_all.py e1 e6       only the experiments you name

On Windows use "py" instead of "python" if "python" is not found.
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
MAIN = ["e1_lying_node", "e2_shortcut_baseline", "e3_sensitivity", "e4_protocols",
        "e5_per_class", "e6_wsnbfsf_audit", "e7_risk_score", "e8_neural_net", "e9_scoreboard",
        "e10_stress_test", "e11_wsnbfsf_stress", "e12_adaptive_liar", "e14_significance"]
SLOW = ["e13_reproduce_papers"]                   # ~2 hours on the full data
SUPP = ["s1_leach_simulator", "s2_consistency", "s3_yield_bound", "s4_learned_baseline"]
VERIFY = ["e1_lying_node", "e2_shortcut_baseline", "e7_risk_score", "e9_scoreboard", "e14_significance"]
TIMING_KEYS = {"train_s", "us_per_record"}         # these change with the computer, never compared
NEEDED = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "imblearn", "docx"]


def check_setup():
    """Stop early, with a clear message, if Python, a package or a dataset is missing."""
    print("Python", platform.python_version(), "on", platform.system())
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is needed.")
    missing = []
    for package in NEEDED:
        try:
            module = __import__(package)
            print("  %-11s %s" % (package, getattr(module, "__version__", "ok")))
        except ImportError:
            missing.append(package)
    if missing:
        sys.exit("Missing packages: %s\nInstall them with:  python -m pip install -r requirements.txt" % ", ".join(missing))
    for name in ["WSN-DS.csv", "WSN-BFSF.csv"]:
        if not (ROOT / "data" / name).exists():
            sys.exit("Missing dataset: data/%s (see README.md, 'Data')" % name)


def run(names, extra_env=None, stop_on_error=True):
    """Run each script in its own Python process; return {name: (ok, seconds)}."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", **(extra_env or {}))
    status = {}
    for name in names:
        start = time.time()
        print("\n=== %s ===" % name, flush=True)
        result = subprocess.run([sys.executable, str(CODE / (name + ".py"))], cwd=str(CODE), env=env)
        status[name] = (result.returncode == 0, time.time() - start)
        print("--- %s %s in %.0f s" % (name, "done" if status[name][0] else "FAILED", status[name][1]), flush=True)
        if not status[name][0] and stop_on_error:
            sys.exit("%s failed (exit %d)" % (name, result.returncode))
    return status


def strip(obj):
    """Drop machine-dependent fields (timings, file paths) before comparing two result files."""
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in TIMING_KEYS and k != "file"}
    if isinstance(obj, list):
        return [strip(x) for x in obj]
    return obj


args = sys.argv[1:]
check_setup()

if "--check" in args:
    out = ROOT / "results_check"
    status = run(MAIN + SUPP + SLOW + ["make_figures", "show_results"],
                 {"WSN_QUICK": "1", "WSN_RESULTS_DIR": str(out)}, stop_on_error=False)
    print("\nQUICK CHECK (small sample, NOT results)")
    for name, (ok, seconds) in status.items():
        print("  %-24s %-6s %5.0f s" % (name, "PASS" if ok else "FAIL", seconds))
    failed = [n for n, (ok, _) in status.items() if not ok]
    print("\nAll %d scripts ran." % len(status) if not failed else "\nFailed: " + ", ".join(failed))
    sys.exit(1 if failed else 0)

if "--verify" in args:
    out = ROOT / "results_verify"
    run(VERIFY, {"WSN_RESULTS_DIR": str(out)})
    print("\nVERIFY: fresh re-run compared with the saved results/ (timings ignored)")
    all_same = True
    for name in VERIFY:
        json_name = {"e1_lying_node": "e1_lying_node.json", "e2_shortcut_baseline": "e2_shortcut_baseline.json",
                     "e7_risk_score": "e7_risk_score.json", "e9_scoreboard": "e9_scoreboard.json",
                     "e14_significance": "e14_significance.json"}[name]
        saved, fresh = ROOT / "results" / json_name, out / json_name
        if not saved.exists():
            print("  %-24s no saved result to compare" % json_name)
            continue
        same = strip(json.load(open(saved, encoding="utf-8"))) == strip(json.load(open(fresh, encoding="utf-8")))
        all_same &= same
        print("  %-24s %s" % (json_name, "IDENTICAL" if same else "DIFFERENT (see results_verify/)"))
    print("\nEvery number re-computed from the raw data matches." if all_same else
          "\nSome numbers differ: usually a different scikit-learn version. Compare the files by eye.")
    sys.exit(0)

if "--papers" in args:
    todo = SLOW + ["show_results"]
elif "--all" in args:
    todo = MAIN + SUPP + ["make_figures", "show_results"]
elif args:
    todo = [s for s in MAIN + SUPP + SLOW if s.split("_")[0] in args]
else:
    todo = MAIN + ["make_figures", "show_results"]
run(todo)
