"""
THE IDEA THAT SURVIVES THE OBJECTION.

Objection: a smart cluster head reports a PLAUSIBLE small mismatch (7% when
normal varies 1-10%) and steals the rest. The sink has no independent ground
truth for what "should" have arrived, so it cannot tell.

That objection is correct, and it kills "detect every attack".

So stop trying to detect every attack. Bound what an undetected attacker can
TAKE. If the detector alarms whenever the mismatch exceeds tau, then an
attacker who wants to stay quiet must keep its theft below tau. Its yield is
capped by the detector's threshold, not by the detector's cleverness.

That turns an unwinnable question ("can we catch him?") into a measurable one
("how much can he take before we see him?").

Detector sits at the SINK, and uses ONLY quantities the sink can establish for
itself:
  - packets it physically counted arriving   (ground truth, unfakeable)
  - authenticated member reports that arrived (content safe under a MAC)
  - reports that were expected and never came (silence)
  - the historical baseline for that region

No cluster head is trusted. Nothing runs on a battery-powered node.
"""
import json, math, random
import numpy as np
from collections import defaultdict

from common import save

RNG = 42                   # fixed random seed
FPR_BUDGET = 0.01          # 1 false alarm per 100 honest cluster-rounds
# Words used below:
#   theft      share of the cluster's traffic the cluster head steals (0.02 = 2%)
#   tau        the alarm threshold: alarm when the score is above it
#   noise      natural, honest packet loss (collisions, fading) the thief can hide in
#   silent     members whose report never reached the sink


class Cluster:
    """One cluster-round at the sink, seen only through sink-observable data."""

    def __init__(self, rng, n_members, theft=0.0, authenticated=True,
                 noise=0.08):
        self.rng = rng
        self.n_members = n_members
        self.theft = theft                 # fraction the CH steals
        self.authenticated = authenticated
        self.noise = noise                 # natural loss: collisions, fading

    def observe(self):
        per = 10
        true_sent = self.n_members * per

        # natural, honest loss - this is the variation the attacker hides in
        natural = self.rng.betavariate(2, 2) * self.noise
        honest_arrivals = true_sent * (1 - natural)

        # the cluster head additionally steals
        arrived_at_sink = honest_arrivals * (1 - self.theft)

        # member reports: under a MAC the CH cannot rewrite them, only drop.
        # It drops in proportion to what it stole, to keep its story straight.
        if self.authenticated:
            delivered = sum(
                1 for _ in range(self.n_members)
                if self.rng.random() > self.theft)
            claimed_by_members = delivered * per
            silent = self.n_members - delivered
        else:
            # no MAC: the CH rewrites every member report to match its story
            claimed_by_members = arrived_at_sink
            silent = 0

        return {
            "claimed_by_members": claimed_by_members,
            "arrived_at_sink": arrived_at_sink,
            "silent_members": silent,
            "n_members": self.n_members,
        }


def score(obs):
    """Sink-side anomaly score. Higher = more suspicious.
    Uses only what the sink can establish without trusting the CH."""
    claimed = max(obs["claimed_by_members"], 1e-9)
    gap = (claimed - obs["arrived_at_sink"]) / claimed
    silence = obs["silent_members"] / max(obs["n_members"], 1)
    return max(gap, 0.0) + silence


def sample(rng, theft, authenticated, n=4000):
    out = []
    for _ in range(n):
        c = Cluster(rng, rng.randint(8, 30), theft, authenticated)
        out.append(score(c.observe()))
    return np.array(out)


def run(authenticated):
    rng = random.Random(RNG)
    # threshold from HONEST clusters only, at the false-alarm budget
    honest = sample(rng, 0.0, authenticated, 8000)
    tau = float(np.quantile(honest, 1 - FPR_BUDGET))
    realised_fpr = float((honest > tau).mean())

    curve = []
    max_undetected = 0.0
    for theft in [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30,
                  0.40, 0.50, 0.70, 1.00]:
        s = sample(rng, theft, authenticated)
        det = float((s > tau).mean())
        curve.append({"theft_rate": theft, "detection_rate": round(det, 4)})
        if det < 0.50 and theft > max_undetected:
            max_undetected = theft
    return {"authenticated": authenticated,
            "threshold_tau": round(tau, 4),
            "realised_fpr": round(realised_fpr, 4),
            "max_theft_below_50pct_detection": max_undetected,
            "curve": curve}


def budget_sweep(authenticated):
    """How much can he take, as a function of how many false alarms we accept?"""
    rng = random.Random(RNG)
    honest = sample(rng, 0.0, authenticated, 8000)
    rows = []
    for budget in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]:
        tau = float(np.quantile(honest, 1 - budget))
        worst = 0.0
        for theft in np.arange(0.0, 1.001, 0.01):
            s = sample(rng, float(theft), authenticated, 800)
            if float((s > tau).mean()) < 0.5:
                worst = float(theft)
        rows.append({"false_alarm_budget": budget,
                     "tau": round(tau, 4),
                     "max_undetected_theft": round(worst, 3)})
    return rows


report = {
    "what_this_measures": (
        "Not 'did we catch him'. Instead: the largest fraction of traffic a "
        "cluster head can steal while staying below the detector's alarm "
        "threshold. The attacker's yield is capped by the threshold, so the "
        "detector's job is to make that cap small without drowning the "
        "operator in false alarms."),
    "with_MAC": run(True),
    "without_MAC": run(False),
    "yield_vs_false_alarm_budget_WITH_MAC": budget_sweep(True),
    "yield_vs_false_alarm_budget_NO_MAC": budget_sweep(False),
}
print(json.dumps(report, indent=2))
save("s3_yield_bound.json", report)
