"""
WHERE THE AI ACTUALLY EARNS ITS PLACE.

The attacker hides inside the honest network's natural packet loss. So the
size of his hiding room is set by how much of that loss we cannot explain.

Crude detector: "alarm if arrivals are more than tau below what members claimed."
It must tolerate EVERY source of honest variation at once - a big cluster far
from the sink loses more packets than a small close one, and the crude rule
has to allow for the worst case. That slack is the attacker's cover.

AI detector: first LEARN how many packets an honest cluster of this size, at
this distance, at this hour, should deliver. Then alarm on the RESIDUAL - the
part the model could not explain. Everything the model explains stops being
cover.

So the machine learning task is not "classify attacks". It is "predict honest
behaviour so precisely that there is nowhere left to hide." Better prediction
translates directly into a smaller theft ceiling, and that is measurable.

Run:  python code/s4_learned_baseline.py   (SUPPLEMENTARY: simulated network)
"""
import json
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from common import save

SEED = 42          # fixed random seed
FPR = 0.01         # false-alarm budget: 1 alarm per 100 honest cluster-rounds
# Words used below:
#   claimed   packets the members say they sent      arrived   packets the sink counted
#   loss      (claimed - arrived) / claimed           residual  actual loss - loss the model expected
#   tau       alarm threshold                         ceiling   largest theft caught less than half the time
rng = np.random.default_rng(SEED)


def make(n, theft=0.0):
    """One cluster-round seen from the sink."""
    members = rng.integers(6, 34, n)                 # cluster size
    dist = rng.uniform(20, 160, n)                   # CH distance to sink (m)
    hour = rng.integers(0, 24, n)                    # time of day
    link = rng.uniform(0.5, 1.0, n)                  # historical link quality

    claimed = members * 10

    # honest loss: MOSTLY EXPLAINABLE by context, plus irreducible noise
    explainable = (0.02
                   + 0.0010 * (members - 6)
                   + 0.0009 * (dist - 20)
                   + 0.045 * (1 - link)
                   + 0.02 * (np.sin(hour / 24 * 2 * np.pi) + 1) / 2)
    irreducible = rng.normal(0, 0.012, n)
    loss = np.clip(explainable + irreducible, 0, 0.6)

    arrived = claimed * (1 - loss) * (1 - theft)
    return {"members": members, "dist": dist, "hour": hour, "link": link,
            "claimed": claimed, "arrived": arrived}


def ceiling(score_honest, score_fn, label):
    """Largest theft rate that is detected less than half the time."""
    tau = float(np.quantile(score_honest, 1 - FPR))
    worst = 0.0
    curve = []
    for t in np.arange(0.0, 0.201, 0.005):
        s = score_fn(make(3000, float(t)))
        det = float((s > tau).mean())
        curve.append({"theft_pct": round(float(t) * 100, 1),
                      "detected_pct": round(det * 100, 1)})
        if det < 0.5:
            worst = float(t)
    return {"detector": label, "tau": round(tau, 5),
            "theft_ceiling_pct": round(worst * 100, 2), "curve": curve}


# ---- detector A: crude ratio, no model -------------------------------------
def crude(d):
    return (d["claimed"] - d["arrived"]) / d["claimed"]


# ---- detector B: learn honest delivery, alarm on the residual ---------------
train = make(40000)
X = np.column_stack([train["members"], train["dist"], train["hour"], train["link"]])
y = (train["claimed"] - train["arrived"]) / train["claimed"]     # honest loss rate
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED)
model = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                  learning_rate=0.06, random_state=SEED)
model.fit(Xtr, ytr)
r2 = float(model.score(Xte, yte))


def learned(d):
    Xd = np.column_stack([d["members"], d["dist"], d["hour"], d["link"]])
    expected = model.predict(Xd)
    actual = (d["claimed"] - d["arrived"]) / d["claimed"]
    return actual - expected            # residual only


honest = make(20000)
A = ceiling(crude(honest), crude, "A  crude ratio (no model)")
B = ceiling(learned(honest), learned, "B  AI predicts honest loss, alarms on residual")

report = {
    "idea": ("The AI's job is not to classify attacks. It is to predict honest "
             "behaviour so well that the unexplained remainder is tiny. The "
             "attacker can only hide inside the unexplained part, so prediction "
             "quality converts directly into a security bound."),
    "model": "GradientBoostingRegressor on cluster size, distance, hour, link quality",
    "model_r2_on_held_out_honest_traffic": round(r2, 4),
    "false_alarm_budget": FPR,
    "results": [
        {k: A[k] for k in ("detector", "tau", "theft_ceiling_pct")},
        {k: B[k] for k in ("detector", "tau", "theft_ceiling_pct")},
    ],
    "improvement": (
        f"{A['theft_ceiling_pct']}% -> {B['theft_ceiling_pct']}% "
        f"({round(A['theft_ceiling_pct'] / max(B['theft_ceiling_pct'], 0.01), 1)}x "
        f"smaller hiding room)"),
    "curve_crude": A["curve"],
    "curve_ai": B["curve"],
}
print(json.dumps({k: v for k, v in report.items()
                  if not k.startswith("curve")}, indent=2))
save("s4_learned_baseline.json", report)
