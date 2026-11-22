"""
e10_stress_test.py - the full stress test on WSN-DS: every condition, several seeds, every number with its spread.

Four detectors, all the same Random Forest recipe (make_rf); only the columns and the class weighting differ:
  old            15 columns (what published papers use)
  old_balanced   15 columns, class-balanced (the imbalance fix papers use)
  ours            9 observed columns
  ours_balanced   9 observed columns, class-balanced

A. Random split, 4 seeds
   - honest test rows: accuracy, balanced class score (macro-F1), catch rate, alarm precision, false alarms, per attack
   - realistic lie (attack rows copy a real honest cluster head) and worst-case lie (copy the median normal row)
   - lie strength: 25 / 50 / 75 / 100% of attack rows lie
   - fixed false-alarm budget: the alarm threshold is set so only 1% of normal rows raise an alarm
     (threshold chosen on one half of the normal test rows, measured on the other half)
B. Time split, cut at 60 / 70 / 80% of time, 2 seeds (old and ours)
C. True unseen-node split: 5 folds grouped by NODE NUMBER (id % 1000), so a test node never appears in
   training under any time block; honest and realistic lie (old and ours)
D. Unseen attack type, 2 seeds: one attack removed from training; 30% of normal rows held out so false alarms
   are measured too; plus an Isolation Forest (learns normal traffic only) with its false alarms measured

Every "range" below is [lowest, highest] over seeds or folds.     Output: results/e10_stress_test.json
Runtime: about 10-15 minutes on 2 CPU cores.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

from common import (ALL_FEATURES, ATTACK_CODES, LABEL_COLUMN, LABELS, NORMAL, OBSERVED, SEED, SEEDS, SELF_REPORTED,
                    TEST_SIZE, load_wsnds, make_rf, save)

DETECTORS = {                       # name -> (input columns, class-balanced?)
    "old": (ALL_FEATURES, False),
    "old_balanced": (ALL_FEATURES, True),
    "ours": (OBSERVED, False),
    "ours_balanced": (OBSERVED, True),
}
MAIN_PAIR = ["old", "ours"]         # the two detectors used in the slower tests (B, C, D)
LIE_SHARES = [0.25, 0.5, 0.75, 1.0] # share of attack rows that lie
FALSE_ALARM_BUDGET = 0.01           # 1 false alarm per 100 normal rows
TIME_CUTS = [0.6, 0.7, 0.8]         # train on the first 60 / 70 / 80% of time
TWO_SEEDS = SEEDS[:2]               # 42 and 7, for the slower tests
N_FOLDS = 5                         # folds for the unseen-node test

wsnds = load_wsnds()                                    # read only
labels = wsnds[LABEL_COLUMN].values
node_number = (wsnds["id"] % 1000).values               # 0-99: the physical node, whatever the time block


def metrics(truth, predicted):
    """All the scores for one prediction: overall, attack-vs-normal, and per attack type."""
    is_attack, flagged = truth != NORMAL, predicted != NORMAL
    true_pos = int((flagged & is_attack).sum())
    false_pos = int((flagged & ~is_attack).sum())
    result = {"accuracy": round(float(accuracy_score(truth, predicted)), 4),
              "macro_f1": round(float(f1_score(truth, predicted, average="macro", zero_division=0)), 4),
              "attack_recall": round(true_pos / max(int(is_attack.sum()), 1), 4),
              "attack_precision": round(true_pos / max(true_pos + false_pos, 1), 4),
              "false_alarm_rate": round(false_pos / max(int((~is_attack).sum()), 1), 4)}
    for code in ATTACK_CODES:
        rows = truth == code
        if rows.any():
            result["recall_" + LABELS[code]] = round(float(recall_score(truth[rows], predicted[rows],
                                                                        labels=[code], average="macro",
                                                                        zero_division=0)), 4)
    return result


def lie(test_inputs, columns, is_attack, donor_values, random_gen, share=1.0):
    """Copy of the test inputs where a share of attack rows report donor values in the self-reported columns."""
    lied = test_inputs.copy()
    attack_positions = np.where(is_attack)[0]
    liars = attack_positions[random_gen.random(len(attack_positions)) < share] if share < 1 else attack_positions
    picks = donor_values[random_gen.integers(0, len(donor_values), len(liars))]
    for j, column in enumerate(SELF_REPORTED):
        if column in columns:
            lied[liars, columns.index(column)] = picks[:, j]
    return lied


def low_high(values):
    return [min(values), max(values)]


def summarise(per_run):
    """Turn a list of metric dicts (one per seed or fold) into {metric: [low, high]}."""
    keys = per_run[0].keys()
    return {k: low_high([r[k] for r in per_run if k in r]) for k in keys}


output = {"detectors": {k: {"columns": len(v[0]), "balanced": v[1]} for k, v in DETECTORS.items()},
          "seeds": SEEDS}

# ---- A. random split, 4 seeds ----------------------------------------------------------------
section_a = {d: {"honest": [], "realistic_lie": [], "worst_case_lie": [], "lie_share": {str(s): [] for s in LIE_SHARES},
                 "fixed_1pct_false_alarms": []} for d in DETECTORS}
for seed in SEEDS:
    train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=seed,
                                             stratify=labels)
    truth = labels[test_rows]
    is_attack = truth != NORMAL
    train_normal = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
    honest_ch_values = train_normal[train_normal["Is_CH"] == 1][SELF_REPORTED].values
    median_values = train_normal[SELF_REPORTED].median().values[None, :]
    # split the NORMAL test rows in two: one half sets the 1% alarm threshold, the other half measures it
    normal_positions = np.where(~is_attack)[0]
    calibrate = np.random.default_rng(seed).permutation(normal_positions)
    calibrate, evaluate = calibrate[: len(calibrate) // 2], calibrate[len(calibrate) // 2:]
    for detector, (columns, balanced) in DETECTORS.items():
        model = make_rf(seed, balanced=balanced).fit(wsnds[columns].values[train_rows], labels[train_rows])
        test_inputs = wsnds[columns].values[test_rows]
        section_a[detector]["honest"].append(metrics(truth, model.predict(test_inputs)))
        lied = lie(test_inputs, columns, is_attack, honest_ch_values, np.random.default_rng(seed))
        section_a[detector]["realistic_lie"].append(metrics(truth, model.predict(lied)))
        worst = lie(test_inputs, columns, is_attack, median_values, np.random.default_rng(seed))
        section_a[detector]["worst_case_lie"].append(metrics(truth, model.predict(worst)))
        for share in LIE_SHARES:
            partly_lied = lie(test_inputs, columns, is_attack, honest_ch_values, np.random.default_rng(seed), share)
            section_a[detector]["lie_share"][str(share)].append(
                round(float((model.predict(partly_lied)[is_attack] != NORMAL).mean()), 4))
        # fixed false-alarm budget: alarm when (1 - P(normal)) is above the 99th percentile of normal rows
        normal_column = list(model.classes_).index(NORMAL)
        risk_honest = 1 - model.predict_proba(test_inputs)[:, normal_column]
        risk_lied = 1 - model.predict_proba(lied)[:, normal_column]
        threshold = float(np.quantile(risk_honest[calibrate], 1 - FALSE_ALARM_BUDGET))
        section_a[detector]["fixed_1pct_false_alarms"].append({
            "threshold": round(threshold, 4),
            "false_alarm_rate": round(float((risk_honest[evaluate] > threshold).mean()), 4),
            "attack_recall_honest": round(float((risk_honest[is_attack] > threshold).mean()), 4),
            "attack_recall_realistic_lie": round(float((risk_lied[is_attack] > threshold).mean()), 4)})
    print("A seed", seed, {d: section_a[d]["realistic_lie"][-1]["attack_recall"] for d in DETECTORS}, flush=True)

output["A_random_split"] = {
    d: {"honest": summarise(v["honest"]), "realistic_lie": summarise(v["realistic_lie"]),
        "worst_case_lie": summarise(v["worst_case_lie"]),
        "lie_share_attack_recall": {s: low_high(r) for s, r in v["lie_share"].items()},
        "fixed_1pct_false_alarms": summarise(v["fixed_1pct_false_alarms"])}
    for d, v in section_a.items()}

# ---- B. time split, 3 cut points, 2 seeds ------------------------------------------------------
section_b = {}
for cut in TIME_CUTS:
    time_cut = wsnds["Time"].quantile(cut)
    past, future = wsnds.Time.values <= time_cut, wsnds.Time.values > time_cut
    truth = labels[future]
    section_b[str(cut)] = {"cut_time": float(time_cut),
                           "test_classes": [LABELS[c] for c in sorted(set(truth))]}
    for detector in MAIN_PAIR:
        columns, balanced = DETECTORS[detector]
        runs = []
        for seed in TWO_SEEDS:
            model = make_rf(seed, balanced=balanced).fit(wsnds[columns].values[past], labels[past])
            runs.append(metrics(truth, model.predict(wsnds[columns].values[future])))
        section_b[str(cut)][detector] = summarise(runs)
    print("B cut", cut, {d: section_b[str(cut)][d]["attack_recall"] for d in MAIN_PAIR}, flush=True)
output["B_time_split"] = section_b

# ---- C. true unseen-node split: grouped by node number, 5 folds --------------------------------
fold_of_node = {n: i % N_FOLDS for i, n in enumerate(np.random.default_rng(SEED).permutation(np.unique(node_number)))}
fold = np.array([fold_of_node[n] for n in node_number])
section_c = {}
for detector in MAIN_PAIR:
    columns, balanced = DETECTORS[detector]
    honest_runs, lie_runs = [], []
    for k in range(N_FOLDS):
        train_rows, test_rows = np.where(fold != k)[0], np.where(fold == k)[0]
        truth = labels[test_rows]
        is_attack = truth != NORMAL
        train_normal = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
        honest_ch_values = train_normal[train_normal["Is_CH"] == 1][SELF_REPORTED].values
        model = make_rf(SEED + k, balanced=balanced).fit(wsnds[columns].values[train_rows], labels[train_rows])
        test_inputs = wsnds[columns].values[test_rows]
        honest_runs.append(metrics(truth, model.predict(test_inputs)))
        lied = lie(test_inputs, columns, is_attack, honest_ch_values, np.random.default_rng(SEED + k))
        lie_runs.append(metrics(truth, model.predict(lied)))
    section_c[detector] = {"honest": summarise(honest_runs), "realistic_lie": summarise(lie_runs)}
    print("C", detector, section_c[detector]["honest"]["attack_recall"], section_c[detector]["realistic_lie"]["attack_recall"],
          flush=True)
output["C_unseen_nodes_by_node_number"] = section_c

# ---- D. unseen attack type, with false alarms measured -----------------------------------------
section_d = {}
normal_rows = np.where(labels == NORMAL)[0]
for detector in MAIN_PAIR:
    columns, balanced = DETECTORS[detector]
    section_d[detector] = {}
    for held_out in ATTACK_CODES:
        runs, isolation_runs = [], []
        for seed in TWO_SEEDS:
            shuffled = np.random.default_rng(seed).permutation(normal_rows)
            normal_test = shuffled[: int(0.3 * len(shuffled))]             # 30% of normal rows kept for testing
            normal_train = shuffled[int(0.3 * len(shuffled)):]
            other_attacks = np.where((labels != NORMAL) & (labels != held_out))[0]
            unseen = np.where(labels == held_out)[0]
            train_rows = np.concatenate([normal_train, other_attacks])
            model = make_rf(seed, balanced=balanced).fit(wsnds[columns].values[train_rows],
                                                         (labels[train_rows] != NORMAL).astype(int))
            runs.append({"recall_unseen_attack": round(float(model.predict(wsnds[columns].values[unseen]).mean()), 4),
                         "false_alarm_rate": round(float(model.predict(wsnds[columns].values[normal_test]).mean()), 4)})
            isolation = IsolationForest(n_estimators=100, contamination=0.05, random_state=seed)
            isolation.fit(wsnds[columns].values[np.random.default_rng(seed).choice(normal_train, min(40000, len(normal_train)), replace=False)])
            isolation_runs.append({
                "recall_unseen_attack": round(float((isolation.predict(wsnds[columns].values[unseen]) == -1).mean()), 4),
                "false_alarm_rate": round(float((isolation.predict(wsnds[columns].values[normal_test]) == -1).mean()), 4)})
        section_d[detector][LABELS[held_out]] = {"random_forest": summarise(runs), "isolation_forest": summarise(isolation_runs)}
    print("D", detector, {a: v["random_forest"]["recall_unseen_attack"] for a, v in section_d[detector].items()}, flush=True)
output["D_unseen_attack"] = section_d

save("e10_stress_test.json", output)
