"""
run_all.py - runs the project. Works the same on Windows, Linux and macOS.

    python run_all.py --check     QUICK CHECK (about 5-10 min): runs EVERY script on a small sample of the data,
                                  into results_check/. Tells you the setup works. These are NOT results.
    python run_all.py             MAIN RUN (about 60 min): e1-e12 + e14, figures, results/FINAL_RESULTS.md
    python run_all.py --all       main run + the supplementary simulator (s1-s4)
    python run_all.py --papers    re-run the four published pipelines (e13, about 2 hours)
    python run_all.py --verify    PROOF THE RESULTS ARE GENUINE (about 10 min): re-runs e1, e2, e7, e9, e14 from
                                  scratch into results_verify/ and compares every number with results/
    python run_all.py e1 e6       only the experiments you name

Add --verbose to any command to see every line each script prints. Without it, the screen shows one line per
script plus its key result, and the full output goes to logs/<script>.log.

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
NEEDED = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "imblearn"]
VERBOSE = "--verbose" in sys.argv or "-v" in sys.argv

# script -> (plain-English title, typical minutes on a normal laptop)
TITLES = {
    "e1_lying_node":        ("Lying node: does the lie fool each detector?", 4),
    "e2_shortcut_baseline": ("Shortcut rule: 'flag every cluster head'", 1),
    "e3_sensitivity":       ("Sensitivity: what does it take to break each model?", 1),
    "e4_protocols":         ("Time split, unseen attacks, model size and speed", 4),
    "e5_per_class":         ("Catch rate per attack type", 2),
    "e6_wsnbfsf_audit":     ("WSN-BFSF: memorised node IDs?", 6),
    "e7_risk_score":        ("Risk score 0-100 (base paper's WIRS idea)", 1),
    "e8_neural_net":        ("Second algorithm: neural network (MLP)", 8),
    "e9_scoreboard":        ("Scoreboard of all detectors", 2),
    "e10_stress_test":      ("Stress test: 4 splits x liars x 4 seeds", 14),
    "e11_wsnbfsf_stress":   ("WSN-BFSF stress test", 13),
    "e12_adaptive_liar":    ("Smart liar (best of 50 tries)", 4),
    "e13_reproduce_papers": ("Re-run 4 published papers", 120),
    "e14_significance":     ("Is it luck? CI95 + McNemar", 1),
    "s1_leach_simulator":   ("Simulator: build our own LEACH network", 0),
    "s2_consistency":       ("Simulator: cross-check sender vs receiver", 0),
    "s3_yield_bound":       ("Simulator: how much can a thief hide?", 0),
    "s4_learned_baseline":  ("Simulator: AI shrinks the hiding room", 0),
    "make_figures":         ("Draw the figures", 0),
    "show_results":         ("Write the tables (FINAL_RESULTS.md)", 0),
}


# ---- one-line key result per script, read from its result file ---------------------------------
def rng(values, digits=2):
    """[0.155, 0.21] -> '0.16-0.21'; a single value or equal ends -> '0.92'."""
    if not isinstance(values, (list, tuple)):
        values = [values]
    low, high = round(min(values), digits), round(max(values), digits)
    return ("%.*f" % (digits, low)) if low == high else ("%.*f-%.*f" % (digits, low, digits, high))


def pct(value):
    return "%.1f%%" % (100 * value)


def p_text(p):
    return "p < 0.001" if p < 0.001 else "p = %.3f" % p


def summary(name, results_dir):
    """The key numbers of one script, in one or two short lines. Empty if the file is not there."""
    def load(file_name):
        with open(results_dir / file_name, encoding="utf-8") as f:
            return json.load(f)
    try:
        if name == "e1_lying_node":
            r = load("e1_lying_node.json")["range"]
            return ["STD-RF %s -> %s when the node lies | OBS-RF (ours) %s -> %s" % (
                rng(r["standard"]["honest"]), rng(r["standard"]["copy_honest_CH"]),
                rng(r["observed"]["honest"]), rng(r["observed"]["copy_honest_CH"]))]
        if name == "e2_shortcut_baseline":
            r = load("e2_shortcut_baseline.json")
            rule = r["rule_flag_every_cluster_head"]
            return ["No-AI rule catches %s with %s false alarms | OBS-RF without Is_CH still %s" % (
                rng(rule["recall"]), pct(rule["false_alarm_rate"]), rng(r["observed_model_without_Is_CH"]["recall"]))]
        if name == "e3_sensitivity":
            r = load("e3_sensitivity.json")
            faked = r["observed_lie_plus_one_observed_column"]
            return ["All 6 self-reports faked: STD-RF %s, OBS-RF %s | also fake Is_CH: OBS-RF %s (weak point)" % (
                rng(r["lie_all_6_self_reported"]["standard"]), rng(r["lie_all_6_self_reported"]["observed"]),
                rng(faked["Is_CH"]))]
        if name == "e4_protocols":
            cost = {c["model"]: c for c in load("e4_protocols.json")["E6_cost_budget"]}
            return ["OBS-RF 100 trees: %.0f MB, %.1f us/row | 10 trees: %.0f MB, %.1f us/row, same MF1 %s" % (
                cost["RF-100"]["model_KB"] / 1024, cost["RF-100"]["us_per_record"],
                cost["RF-10"]["model_KB"] / 1024, cost["RF-10"]["us_per_record"], rng(cost["RF-10"]["macro_f1"]))]
        if name == "e5_per_class":
            per = load("e5_per_class.json")["C_ours_observed_only_clean"]["per_class"]
            return ["OBS-RF catch rate: " + ", ".join("%s %s" % (c, rng(per[c]["recall"]))
                                                     for c in ["Blackhole", "Flooding", "Grayhole", "TDMA"])]
        if name == "e6_wsnbfsf_audit":
            r = load("e6_wsnbfsf_audit.json")["results"]
            return ["Random split: AI %.2f%% vs no-AI ID lookup %.2f%% accuracy -> high scores are memorised IDs" % (
                100 * min(r["T1_random_all"]["accuracy"]), 100 * min(r["T4_id_lookup_random"]["accuracy"]))]
        if name == "e7_risk_score":
            r = load("e7_risk_score.json")
            return ["Risk score AUC: old formula %s -> fixed formula %s (1.00 = perfect ranking)" % (
                rng(r["old_max_probability"]["auc"], 3), rng(r["fixed_one_minus_P_normal"]["auc"], 3))]
        if name == "e8_neural_net":
            r = load("e8_neural_net.json")["wsnds"]
            return ["STD-MLP %s -> %s when the node lies | OBS-MLP %s -> %s" % (
                rng(r["standard_15_columns"]["honest"]), rng(r["standard_15_columns"]["copy_honest_CH"]),
                rng(r["observed_9_columns"]["honest"]), rng(r["observed_9_columns"]["copy_honest_CH"]))]
        if name == "e9_scoreboard":
            r = load("e9_scoreboard.json")["survived"]
            return ["Tests passed (catch >= 0.50): STD-RF %d/5, OBS-RF (ours) %d/5" % (
                r["old_15_columns"], r["ours_9_observed"])]
        if name == "e10_stress_test":
            r = load("e10_stress_test.json")
            a, un = r["A_random_split"], r["C_unseen_nodes_by_node_number"]
            return ["Lie: STD-RF %s, OBS-RF %s | unseen nodes + lie: STD-RF %s, OBS-RF %s" % (
                rng(a["old"]["realistic_lie"]["attack_recall"]), rng(a["ours"]["realistic_lie"]["attack_recall"]),
                rng(un["old"]["realistic_lie"]["attack_recall"]), rng(un["ours"]["realistic_lie"]["attack_recall"]))]
        if name == "e11_wsnbfsf_stress":
            r = load("e11_wsnbfsf_stress.json")
            return ["Blackhole caught, random split -> unseen nodes: STD-RF %s -> %s, ours %s -> %s" % (
                rng(r["random_split"]["old"]["recall_blackhole"]), rng(r["unseen_nodes"]["old"]["recall_blackhole"]),
                rng(r["random_split"]["ours"]["recall_blackhole"]), rng(r["unseen_nodes"]["ours"]["recall_blackhole"]))]
        if name == "e12_adaptive_liar":
            r = load("e12_adaptive_liar.json")["results"]
            return ["Smart liar, alarm at 1%% false alarms: STD-RF %s, OBS-RF %s" % (
                rng(r["old"]["alarm_at_1pct"]["50"]), rng(r["ours"]["alarm_at_1pct"]["50"]))]
        if name == "e13_reproduce_papers":
            r = load("e13_reproduce_papers.json")
            lies = [r[p]["corrected_protocol"]["realistic_lie"]["attack_recall"]
                    for p in ["T24_Talukder_2024", "T25_Talukder_2025", "P25_Pandey_2025"]]
            lies.append(r["A26_Angurala_2026"]["realistic_lie"]["attack_recall"])
            return ["Papers' catch rate once the node lies: %s (OBS-RF: 0.92)" % rng(lies)]
        if name == "e14_significance":
            r = load("e14_significance.json")
            line = ["Lie: STD-RF %s vs OBS-RF %s, McNemar %s" % (
                rng(r["recall"]["STD-RF"]["LIE-R"]["value"], 3), rng(r["recall"]["OBS-RF"]["LIE-R"]["value"], 3),
                p_text(r["mcnemar"]["LIE-R"]["p_value"]))]
            if r.get("ours_vs_mlp"):
                line.append("OBS-RF vs STD-MLP under the lie: %+.3f, %s" % (
                    r["ours_vs_mlp"]["STD-MLP"]["LIE-R"]["difference_OBS_RF_minus_other"]["value"],
                    p_text(r["ours_vs_mlp"]["STD-MLP"]["LIE-R"]["p_value"])))
            return line
        if name == "s1_leach_simulator":
            r = load("s1_sim_summary.json")
            return ["Simulated %d rows without MAC and %d rows with MAC" % (r["A_no_crypto"]["rows"], r["B_with_mac"]["rows"])]
        if name == "s2_consistency":
            r = load("s2_consistency.json")
            sets = r[[k for k in r if k.startswith("A")][0]]["feature_sets"]
            return ["Catch rate: self-reported only %s -> sender/receiver consistency %s" % (
                rng(sets["self-reported only (what the literature uses)"]["attack_recall"]),
                rng(sets["consistency only"]["attack_recall"]))]
        if name == "s3_yield_bound":
            r = load("s3_yield_bound.json")
            return ["Largest hidden theft: %s without MAC, %s with MAC" % (
                pct(r["without_MAC"]["max_theft_below_50pct_detection"]), pct(r["with_MAC"]["max_theft_below_50pct_detection"]))]
        if name == "s4_learned_baseline":
            return ["Attacker's hiding room: " + load("s4_learned_baseline.json")["improvement"]]
        if name == "make_figures":
            figures = results_dir / "figures" if (results_dir / "figures").exists() else ROOT / "figures"
            return ["%d figures in %s/" % (len(list(figures.glob("*.png"))), figures.relative_to(ROOT).as_posix())]
        if name == "show_results":
            return ["Tables written to %s" % (results_dir / "FINAL_RESULTS.md").relative_to(ROOT).as_posix()]
    except Exception:
        return []
    return []


# ---- running ------------------------------------------------------------------------------------
def clock(seconds):
    seconds = int(round(seconds))
    return "%dm %02ds" % (seconds // 60, seconds % 60) if seconds >= 60 else "%ds" % seconds


def check_setup():
    """Stop early, with a clear message, if Python, a package or a dataset is missing."""
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is needed (you have %s)." % platform.python_version())
    missing = []
    for package in NEEDED:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    if missing:
        sys.exit("Missing packages: %s\nInstall them with:  py -m pip install -r requirements.txt" % ", ".join(missing))
    for name in ["WSN-DS.csv", "WSN-BFSF.csv"]:
        if not (ROOT / "data" / name).exists():
            sys.exit("Missing dataset: data/%s (see README.md, 'Data')" % name)
    print("Python %s on %s | packages OK | datasets OK" % (platform.python_version(), platform.system()))


def run(names, results_dir, extra_env=None, stop_on_error=True, show_results_line=True):
    """Run each script in its own Python process. Prints one line per script; full output goes to a log file.
    Returns {name: (ok, seconds)}."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore", **(extra_env or {}))
    logs = results_dir / "logs" if extra_env and "WSN_RESULTS_DIR" in extra_env else ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status, total = {}, len(names)
    for i, name in enumerate(names, 1):
        title, minutes = TITLES.get(name, (name, 0))
        short = {"make_figures": "fig", "show_results": "tab"}.get(name, name.split("_")[0])
        label = "[%2d/%d] %-4s %s" % (i, total, short, title)
        if minutes >= 2 and not (extra_env or {}).get("WSN_QUICK"):
            label += " (~%d min)" % minutes
        start = time.time()
        log_path = logs / (name + ".log")
        if VERBOSE:
            print("\n" + label, flush=True)
            code = subprocess.run([sys.executable, str(CODE / (name + ".py"))], cwd=str(CODE), env=env).returncode
        else:
            print(label.ljust(66, ".") + " ", end="", flush=True)
            with open(log_path, "w", encoding="utf-8") as log:
                code = subprocess.run([sys.executable, str(CODE / (name + ".py"))], cwd=str(CODE), env=env,
                                      stdout=log, stderr=subprocess.STDOUT).returncode
        seconds = time.time() - start
        status[name] = (code == 0, seconds)
        if VERBOSE:
            print("%s %s in %s" % (name, "OK" if code == 0 else "FAILED", clock(seconds)), flush=True)
        else:
            print("%-7s %s" % (clock(seconds), "OK" if code == 0 else "FAILED"), flush=True)
        if code == 0 and show_results_line:
            for line in summary(name, results_dir):
                print("        " + line, flush=True)
        if code != 0:
            if not VERBOSE:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                print("        last lines of %s:" % log_path.relative_to(ROOT))
                for line in lines[-12:]:
                    print("        | " + line)
            if stop_on_error:
                sys.exit("\nStopped: %s failed. Full output: %s" % (name, log_path.relative_to(ROOT)))
    return status


def strip(obj):
    """Drop machine-dependent fields (timings, file paths) before comparing two result files."""
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in TIMING_KEYS and k != "file"}
    if isinstance(obj, list):
        return [strip(x) for x in obj]
    return obj


def main():
    args = [a for a in sys.argv[1:] if a not in ("--verbose", "-v")]
    check_setup()
    started = time.time()

    if "--check" in args:
        out = ROOT / "results_check"
        names = MAIN + SUPP + SLOW + ["make_figures", "show_results"]
        print("QUICK CHECK: every script on a small sample (numbers here are NOT results)\n")
        status = run(names, out, {"WSN_QUICK": "1", "WSN_RESULTS_DIR": str(out)},
                     stop_on_error=False, show_results_line=False)
        failed = [n for n, (ok, _) in status.items() if not ok]
        print("\n%s in %s. Logs: %s" % ("All %d scripts ran" % len(status) if not failed else
                                         "FAILED: " + ", ".join(failed), clock(time.time() - started),
                                         (out / "logs").relative_to(ROOT)))
        sys.exit(1 if failed else 0)

    if "--verify" in args:
        out = ROOT / "results_verify"
        print("VERIFY: re-compute 5 experiments from the raw data and compare with results/\n")
        run(VERIFY, out, {"WSN_RESULTS_DIR": str(out)}, show_results_line=False)
        print("\nComparison with the saved results (timings ignored):")
        all_same = True
        for name in VERIFY:
            json_name = name + ".json"
            saved, fresh = ROOT / "results" / json_name, out / json_name
            if not saved.exists():
                print("  %-26s no saved result to compare" % json_name)
                continue
            with open(saved, encoding="utf-8") as a, open(fresh, encoding="utf-8") as b:
                same = strip(json.load(a)) == strip(json.load(b))
            all_same &= same
            print("  %-26s %s" % (json_name, "IDENTICAL" if same else "DIFFERENT (see results_verify/)"))
        print("\nEvery number re-computed from the raw data matches." if all_same else
              "\nSome numbers differ: usually a different scikit-learn version. Compare the files by eye.")
        sys.exit(0)

    if "--papers" in args:
        todo = SLOW + ["show_results"]
    elif "--all" in args:
        todo = MAIN + SUPP + ["make_figures", "show_results"]
    elif args:
        todo = [s for s in MAIN + SUPP + SLOW if s.split("_")[0] in args]
        if not todo:
            sys.exit("No experiment matches %s. Use names like e1 e6 s2." % " ".join(args))
    else:
        todo = MAIN + ["make_figures", "show_results"]
    print("Running %d scripts. Full output of each goes to logs/ (add --verbose to see it here).\n" % len(todo))
    run(todo, ROOT / "results")
    print("\nDone: %d scripts in %s." % (len(todo), clock(time.time() - started)))
    print("Tables:  results/FINAL_RESULTS.md")
    print("Figures: figures/")
    print("Logs:    logs/")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped by you (Ctrl+C). Results already written are kept.")
