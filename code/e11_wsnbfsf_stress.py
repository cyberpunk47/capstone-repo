"""
e11_wsnbfsf_stress.py - the full stress test on WSN-BFSF (Dener et al., 2024), 2 seeds.

Three column sets, same Random Forest recipe (make_rf):
  old                   all 17 columns (what published papers use)
  ours                  identity columns removed (no node IDs or addresses): S_Node, Node_id,
                        Source_IP_Port, Src_Node_ID
  ours_no_time          also without Time (flooding happens only between 72 and 80 seconds, so Time is a clue too)

Two splits:
  random     70/30 shuffled rows (what papers do)
  unseen     5 folds grouped by node (S_Node): every test node is absent from training;
             nodes are shuffled into folds with each seed

Scores: accuracy, balanced class score (macro-F1), catch rate, false alarms, recall per attack,
precision per attack. Every value is [lowest, highest] over the 2 seeds.
Output: results/e11_wsnbfsf_stress.json        Runtime: about 10-15 minutes on 2 CPU cores.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from common import SEEDS, WSNBFSF_IDENTITY, load_wsnbfsf, make_rf, save

TWO_SEEDS = SEEDS[:2]
N_FOLDS = 5

bfsf, label_column, path = load_wsnbfsf()                      # read only; labels lower-cased in memory
labels = bfsf[label_column].values
classes = sorted(set(labels))                                  # blackhole, flooding, forwarding, normal
attacks = [c for c in classes if c != "normal"]
all_columns = [c for c in bfsf.columns if c not in (label_column, "behaviour")]
COLUMN_SETS = {
    "old": all_columns,
    "ours": [c for c in all_columns if c not in WSNBFSF_IDENTITY],
    "ours_no_time": [c for c in all_columns if c not in WSNBFSF_IDENTITY + ["Time"]],
}
inputs = bfsf[all_columns].apply(pd.to_numeric, errors="coerce").fillna(-1.0)
node = bfsf["S_Node"].values


def metrics(truth, predicted):
    is_attack, flagged = truth != "normal", predicted != "normal"
    result = {"accuracy": round(float(accuracy_score(truth, predicted)), 4),
              "macro_f1": round(float(f1_score(truth, predicted, average="macro", labels=classes, zero_division=0)), 4),
              "attack_recall": round(float(flagged[is_attack].mean()), 4),
              "false_alarm_rate": round(float(flagged[~is_attack].mean()), 4)}
    for c in attacks:
        result["recall_" + c] = round(float(recall_score(truth, predicted, labels=[c], average="macro", zero_division=0)), 4)
        result["precision_" + c] = round(float(precision_score(truth, predicted, labels=[c], average="macro",
                                                               zero_division=0)), 4)
    return result


def summarise(runs):
    return {k: [min(r[k] for r in runs), max(r[k] for r in runs)] for k in runs[0]}


output = {"file": str(path), "rows": int(len(bfsf)), "column_sets": {k: len(v) for k, v in COLUMN_SETS.items()},
          "seeds": TWO_SEEDS, "random_split": {}, "unseen_nodes": {}}
for name, columns in COLUMN_SETS.items():
    random_runs, unseen_runs = [], []
    for seed in TWO_SEEDS:
        train_rows, test_rows = train_test_split(np.arange(len(bfsf)), test_size=0.3, random_state=seed, stratify=labels)
        model = make_rf(seed).fit(inputs[columns].values[train_rows], labels[train_rows])
        random_runs.append(metrics(labels[test_rows], model.predict(inputs[columns].values[test_rows])))
        # unseen nodes: shuffle the nodes into 5 folds with this seed
        nodes = np.random.default_rng(seed).permutation(np.unique(node))
        fold_of_node = {n: i % N_FOLDS for i, n in enumerate(nodes)}
        fold = np.array([fold_of_node[n] for n in node])
        predicted = np.empty(len(bfsf), dtype=object)
        for k in range(N_FOLDS):
            fold_train, fold_test = np.where(fold != k)[0], np.where(fold == k)[0]
            model = make_rf(seed + k).fit(inputs[columns].values[fold_train], labels[fold_train])
            predicted[fold_test] = model.predict(inputs[columns].values[fold_test])
        unseen_runs.append(metrics(labels, predicted.astype(str)))
        print(name, "seed", seed, "random BH", random_runs[-1]["recall_blackhole"], "unseen BH",
              unseen_runs[-1]["recall_blackhole"], flush=True)
    output["random_split"][name] = summarise(random_runs)
    output["unseen_nodes"][name] = summarise(unseen_runs)
save("e11_wsnbfsf_stress.json", output)
