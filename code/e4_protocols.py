"""
e4_protocols.py - does the way the test is run change the result? (WSN-DS)

  E1  random stratified split (what published papers use)
  E2  time split (train on early rounds, test on later ones; 4 of 5 classes, Flooding ends at Time 1303)
  E2b the same time split for OUR detector (9 observed columns)
  E3  ID-disjoint split (test IDs never seen in training; an ID is one node in one time block)
  E4  leave-one-attack-out (an attack type the model never saw) + Isolation Forest reference
  E5  observed-only model, and the worst-case lie (median of normal rows)
  E6  cost: model size and time per record next to macro-F1

Output: results/e4_protocols.json
"""
import json
import pickle
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from common import ATTACK_CODES, LABEL_COLUMN, LABELS, NORMAL, OBSERVED, SEED, SELF_REPORTED, load_wsnds, make_rf, save


def fit_eval(train_inputs, train_labels, test_inputs, test_labels, tag, n_trees=100):
    """Train a Random Forest, then report accuracy, macro-F1, per-class recall, size and speed."""
    model = make_rf(n_trees=n_trees)
    start = time.perf_counter(); model.fit(train_inputs, train_labels); train_seconds = time.perf_counter() - start
    start = time.perf_counter(); predicted = model.predict(test_inputs); predict_seconds = time.perf_counter() - start
    result = {
        "experiment": tag,
        "n_train": len(train_inputs), "n_test": len(test_inputs),
        "accuracy": round(accuracy_score(test_labels, predicted), 4),
        "macro_f1": round(f1_score(test_labels, predicted, average="macro"), 4),        # every class counts equally
        "weighted_f1": round(f1_score(test_labels, predicted, average="weighted"), 4),  # weighted by class size
        "train_s": round(train_seconds, 2),                                             # training time, seconds
        "us_per_record": round(predict_seconds / max(len(test_inputs), 1) * 1e6, 2),     # microseconds per test row
        "model_KB": round(len(pickle.dumps(model)) / 1024, 1),                          # model size in kilobytes
    }
    classes_present = sorted(set(test_labels))
    per_class = recall_score(test_labels, predicted, average=None, labels=classes_present, zero_division=0)
    result["per_class_recall"] = {LABELS[c]: round(r, 4) for c, r in zip(classes_present, per_class)}
    return result, model


def main():
    wsnds = load_wsnds()
    standard_columns = OBSERVED + SELF_REPORTED          # the 15 columns papers use
    labels = wsnds[LABEL_COLUMN].values
    report = {"dataset": {"rows": int(len(wsnds)),
                          "class_counts": {LABELS[k]: int(v) for k, v in wsnds[LABEL_COLUMN].value_counts().items()}}}
    experiments = []

    # -- E1  the split everybody publishes: random stratified -------------------------------
    train_inputs, test_inputs, train_labels, test_labels = train_test_split(
        wsnds[standard_columns], labels, test_size=0.3, random_state=SEED, stratify=labels)
    result, standard_model = fit_eval(train_inputs, train_labels, test_inputs, test_labels,
                                      "E1 random stratified split (literature default)")
    experiments.append(result)

    # -- E2  temporal split: train on the past, test on the future --------------------------
    time_cut = wsnds["Time"].quantile(0.70)
    past, future = wsnds[wsnds.Time <= time_cut], wsnds[wsnds.Time > time_cut]
    result, _ = fit_eval(past[standard_columns], past[LABEL_COLUMN], future[standard_columns], future[LABEL_COLUMN],
                         "E2 temporal split (train past -> test future)")
    experiments.append(result)

    # -- E3  ID-disjoint split: test IDs never seen in training ------------------------------
    node_ids = wsnds["id"].unique()
    np.random.RandomState(SEED).shuffle(node_ids)
    train_ids = set(node_ids[: int(0.7 * len(node_ids))])
    in_train = wsnds.id.isin(train_ids)
    result, _ = fit_eval(wsnds[in_train][standard_columns], wsnds[in_train][LABEL_COLUMN],
                         wsnds[~in_train][standard_columns], wsnds[~in_train][LABEL_COLUMN],
                         "E3 node-disjoint split (unseen nodes)")
    experiments.append(result)

    # -- E4  leave-one-attack-out: the zero-day question ------------------------------------
    leave_one_out = []
    for held_out in ATTACK_CODES:
        train_part, unseen_attack = wsnds[wsnds[LABEL_COLUMN] != held_out], wsnds[wsnds[LABEL_COLUMN] == held_out]
        binary_labels = (train_part[LABEL_COLUMN] != NORMAL).astype(int)    # 1 = any attack, 0 = normal
        model = make_rf()
        model.fit(train_part[standard_columns], binary_labels)
        caught_share = model.predict(unseen_attack[standard_columns]).mean()
        # unsupervised reference: Isolation Forest trained on normal traffic only
        normal_rows = wsnds[wsnds[LABEL_COLUMN] == NORMAL]
        normal_sample = normal_rows.sample(min(40000, len(normal_rows)), random_state=SEED)
        isolation = IsolationForest(n_estimators=100, random_state=SEED, contamination=0.05)
        isolation.fit(normal_sample[standard_columns])
        isolation_caught = (isolation.predict(unseen_attack[standard_columns]) == -1).mean()   # -1 = "unusual"
        leave_one_out.append({"held_out_attack": LABELS[held_out],
                              "supervised_recall_on_unseen": round(float(caught_share), 4),
                              "isolation_forest_recall_on_unseen": round(float(isolation_caught), 4)})
    report["E4_leave_one_attack_out"] = leave_one_out

    # -- E5  observed-only model, and the worst-case lie --------------------------------------
    result, _ = fit_eval(train_inputs[OBSERVED], train_labels, test_inputs[OBSERVED], test_labels,
                         "E5a observed columns only (self-reported dropped)")
    experiments.append(result)

    normal_median = wsnds[wsnds[LABEL_COLUMN] == NORMAL][SELF_REPORTED].median()
    lied_test_inputs = test_inputs.copy()
    is_attack_test = test_labels != NORMAL
    for column in SELF_REPORTED:
        lied_test_inputs.loc[is_attack_test, column] = normal_median[column]
    lied_predictions = standard_model.predict(lied_test_inputs)
    report["E5b_evasion_full_feature_model"] = {
        "attack_recall_clean": round(float(recall_score(
            test_labels[is_attack_test] != NORMAL, standard_model.predict(test_inputs[is_attack_test]) != NORMAL)), 4),
        "attack_recall_after_spoofing_self_reported_counters": round(float(recall_score(
            test_labels[is_attack_test] != NORMAL, lied_predictions[is_attack_test] != NORMAL)), 4),
    }
    observed_model = make_rf()
    observed_model.fit(train_inputs[OBSERVED], train_labels)
    report["E5c_evasion_observed_only_model"] = {
        "attack_recall_clean": round(float(recall_score(
            test_labels[is_attack_test] != NORMAL,
            observed_model.predict(test_inputs[is_attack_test][OBSERVED]) != NORMAL)), 4),
        "attack_recall_after_spoofing_self_reported_counters": round(float(recall_score(
            test_labels[is_attack_test] != NORMAL,
            observed_model.predict(lied_test_inputs[is_attack_test][OBSERVED]) != NORMAL)), 4),
    }

    # -- E6  cost budget: what actually fits on a sensor --------------------------------------
    costs = []
    for name, model in [("RF-100", make_rf(n_trees=100)), ("RF-10", make_rf(n_trees=10)),
                        ("DT-depth6", DecisionTreeClassifier(max_depth=6, random_state=SEED))]:
        model.fit(train_inputs[OBSERVED], train_labels)
        start = time.perf_counter(); predicted = model.predict(test_inputs[OBSERVED])
        seconds = time.perf_counter() - start
        costs.append({"model": name,
                      "macro_f1": round(f1_score(test_labels, predicted, average="macro"), 4),
                      "model_KB": round(len(pickle.dumps(model)) / 1024, 1),
                      "us_per_record": round(seconds / len(test_inputs) * 1e6, 2)})
    report["E6_cost_budget"] = costs

    # which columns our detector leans on most
    importance = sorted(zip(OBSERVED, observed_model.feature_importances_), key=lambda x: -x[1])
    report["observed_feature_importance"] = [(k, round(float(v), 4)) for k, v in importance]

    report["experiments"] = experiments

    # -- E2b  the time split for OUR detector (fills the blank cells in the results table) ------
    result, _ = fit_eval(past[OBSERVED], past[LABEL_COLUMN], future[OBSERVED], future[LABEL_COLUMN],
                         "E2b temporal split, observed columns only (ours)")
    report["E2b_temporal_split_observed_only"] = result

    print(json.dumps(report, indent=2))
    save("e4_protocols.json", report)


if __name__ == "__main__":
    main()
