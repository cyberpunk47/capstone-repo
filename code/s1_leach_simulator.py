"""
LEACH simulator that logs every event TWICE - once as the sender claims it,
once as the receiver observed it.

No public WSN dataset records this. WSN-DS has one row per node, so there is no
second record to check a node's claims against. That missing second record is
what makes "just cross-check the two parties" untestable on existing data.

The attacker here is SMART: when it can rewrite the reports passing through it,
it rewrites ALL of them into one consistent false story, so no discrepancy is
left behind. That is the realistic case, and it is what makes the MAC matter.

Switches:
  authenticated=False  a malicious CH can REWRITE member reports passing through
  authenticated=True   reports carry a MAC under a member-sink key, so the CH
                       can SUPPRESS a report but cannot alter it
  adaptive=True        the attacker reduces its drop rate once isolated

Run:  python code/s1_leach_simulator.py
Output: data/leach_prov_*.csv and results/s1_sim_summary.json
SUPPLEMENTARY: self-generated data, never compared with WSN-DS or WSN-BFSF numbers.
"""
import math, random, csv, json
from collections import defaultdict

from common import DATA, save

# ---- first-order radio model (Heinzelman et al., 2000) ----------------------
E_ELEC = 50e-9        # joules per bit to run the radio electronics (send or receive)
E_FS = 10e-12         # amplifier energy per bit per m^2, short range (free space)
E_MP = 0.0013e-12     # amplifier energy per bit per m^4, long range (multi-path)
D0 = math.sqrt(E_FS / E_MP)          # ~87.7 m: the distance where long-range losses take over
PKT_BITS, CTRL_BITS = 4000, 200      # size of one data packet / one control message, in bits


def e_tx(bits, d):
    """Energy (joules) to SEND `bits` over distance d metres."""
    return (E_ELEC * bits + E_FS * bits * d * d) if d < D0 else \
           (E_ELEC * bits + E_MP * bits * (d ** 4))


def e_rx(bits):
    """Energy (joules) to RECEIVE `bits`."""
    return E_ELEC * bits


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Node:
    def __init__(self, nid, pos, energy=5.0):
        self.id, self.pos, self.energy = nid, pos, energy
        self.alive = True
        self.last_ch_round = -999
        self.attack = None
        self.drop_rate = 0.0
        self.isolated = False
        self.backed_off = False

    def spend(self, j):
        self.energy -= j
        if self.energy <= 0:
            self.energy, self.alive = 0.0, False


class Sim:
    def __init__(self, n_nodes=100, field=100.0, bs=(50.0, 175.0), p_ch=0.05,
                 rounds=400, seed=42, authenticated=False, adaptive=False,
                 attack_plan=None):
        self.rng = random.Random(seed)
        self.field, self.bs, self.p_ch = field, bs, p_ch
        self.rounds, self.authenticated, self.adaptive = rounds, authenticated, adaptive
        self.nodes = [Node(1000 + i, (self.rng.uniform(0, field),
                                      self.rng.uniform(0, field)))
                      for i in range(n_nodes)]
        plan = attack_plan or {"blackhole": 5, "grayhole": 6, "flooding": 4, "tdma": 4}
        pool = list(self.nodes)
        self.rng.shuffle(pool)
        i = 0
        for atk, count in plan.items():
            for _ in range(count):
                pool[i].attack = atk
                if atk == "grayhole":
                    pool[i].drop_rate = self.rng.uniform(0.3, 0.6)
                i += 1
        self.rows = []

    def elect(self, r):
        block = int(1 / self.p_ch)
        G = [n for n in self.nodes if n.alive and r - n.last_ch_round >= block]
        denom = 1 - self.p_ch * (r % block)
        t = self.p_ch / denom if denom > 0 else 1.0
        heads = [n for n in G if self.rng.random() < t]
        if not heads and G:
            heads = [self.rng.choice(G)]
        for h in heads:
            h.last_ch_round = r
        return heads

    def run(self):
        for r in range(self.rounds):
            self.round(r)
        return self.rows

    def round(self, r):
        heads = self.elect(r)
        if not heads:
            return
        members = defaultdict(list)
        adv_recv = defaultdict(int)
        alive = [n for n in self.nodes if n.alive and n not in heads]

        for n in alive:
            best, bd = None, 1e18
            for h in heads:
                d = dist(n.pos, h.pos)
                adv_recv[n.id] += 1
                if d < bd:
                    best, bd = h, d
            if best is None:
                continue
            members[best.id].append(n)
            n.spend(e_tx(CTRL_BITS, bd))
            best.spend(e_rx(CTRL_BITS))
        for h in heads:
            h.spend(e_tx(CTRL_BITS, self.field / 2) * len(heads))

        for h in heads:
            mem = members[h.id]
            if not mem:
                continue
            ch_is_dropper = h.attack in ("blackhole", "grayhole") and not h.isolated
            keep = 0.0 if h.attack == "blackhole" else (1 - h.drop_rate)
            if h.backed_off:
                keep = min(1.0, keep + 0.6)
            sched_ok = h.attack != "tdma"

            received_true = 0
            member_rows = []

            for idx, m in enumerate(mem):
                d = dist(m.pos, h.pos)
                sent_true = 10
                flooding_now = (m.attack == "flooding" and not m.isolated
                                and not m.backed_off)
                if flooding_now:
                    sent_true = 60
                if m.isolated:
                    sent_true = 0

                arrived = int(sent_true * 0.45) if not sched_ok else sent_true
                m.spend(e_tx(PKT_BITS * sent_true, d))
                h.spend(e_rx(PKT_BITS * arrived))
                received_true += arrived

                # the member's own claim about itself
                member_claim = 10 if flooding_now else sent_true   # flooder hides it

                # what reaches the sink about this member
                if ch_is_dropper and not self.authenticated:
                    # SMART attacker: rewrite the member's claim to match the
                    # smaller story it is about to tell about itself
                    delivered_claim = int(member_claim * keep)
                    suppressed = 0
                elif ch_is_dropper and self.authenticated:
                    # cannot rewrite - can only drop the whole report
                    delivered_claim = member_claim
                    suppressed = 1 if self.rng.random() > keep else 0
                    if suppressed:
                        delivered_claim = 0
                else:
                    delivered_claim, suppressed = member_claim, 0

                member_rows.append({
                    "round": r, "node": m.id, "ch": h.id, "is_ch": 0,
                    "active_attack": int(flooding_now),
                    "dist_to_ch": round(d, 3), "adv_r": adv_recv[m.id], "rank": idx,
                    "energy_left": round(m.energy, 6),
                    "self_data_s": member_claim,
                    "self_energy_spent": round(e_tx(PKT_BITS * member_claim, d), 9),
                    "obs_data_r": arrived if not ch_is_dropper else int(arrived * keep),
                    "delivered_claim": delivered_claim,
                    "report_suppressed": suppressed,
                    "label": m.attack or "normal",
                })

            self.rows.extend(member_rows)

            # ---- CH forwards to the sink -----------------------------------
            d_bs = dist(h.pos, self.bs)
            forwarded_true = 0 if h.isolated else (
                int(received_true * keep) if ch_is_dropper else received_true)
            h.spend(e_tx(PKT_BITS * max(forwarded_true, 1), d_bs))

            # SMART attacker tells ONE consistent story: "I received less,
            # so I forwarded less". Its own claim matches what it rewrote.
            ch_claim_received = int(received_true * keep) if ch_is_dropper else received_true
            ch_claim_sent = forwarded_true

            bs_observed = forwarded_true          # the sink physically counts
            claims_at_bs = sum(x["delivered_claim"] for x in member_rows)

            self.rows.append({
                "round": r, "node": h.id, "ch": h.id, "is_ch": 1,
                "active_attack": int(ch_is_dropper or not sched_ok),
                "dist_to_ch": 0.0, "adv_r": 0, "rank": -1,
                "energy_left": round(h.energy, 6),
                "self_data_s": ch_claim_sent,
                "self_energy_spent": round(e_tx(PKT_BITS * max(ch_claim_sent, 1), d_bs), 9),
                "obs_data_r": bs_observed,
                "delivered_claim": claims_at_bs,
                "report_suppressed": sum(x["report_suppressed"] for x in member_rows),
                "label": h.attack or "normal",
                "_ch_claim_received": ch_claim_received,
            })

            if self.adaptive and h.isolated and not h.backed_off:
                h.backed_off = True


def add_consistency_features(rows):
    """The features no public dataset contains: the gap between what one party
    claims and what an independent party observed."""
    for r in rows:
        claimed_in = r.pop("_ch_claim_received", r["self_data_s"])
        r["delta_claim_vs_delivered"] = claimed_in - r["delivered_claim"]
        r["delta_sent_vs_observed"] = r["self_data_s"] - r["obs_data_r"]
        r["forward_ratio"] = round(r["obs_data_r"] / max(r["self_data_s"], 1), 4)
        r["suppression_count"] = r["report_suppressed"]
    return rows


# Columns written to the CSV files, by who produces them:
#   self_data_s / self_energy_spent / energy_left / adv_r  -> what the node itself reports
#   obs_data_r / dist_to_ch / rank / is_ch                 -> what another party observed
#   delta_* / forward_ratio / suppression_count            -> the gap between the two (consistency)
SELF_FEATS = ["self_data_s", "self_energy_spent", "energy_left", "adv_r"]
OBS_FEATS = ["obs_data_r", "dist_to_ch", "rank", "is_ch"]
CONSIST_FEATS = ["delta_claim_vs_delivered", "delta_sent_vs_observed",
                 "forward_ratio", "suppression_count"]


def main():
    out = {}
    for name, kw in {"A_no_crypto": dict(authenticated=False),
                     "B_with_mac": dict(authenticated=True)}.items():
        sim = Sim(n_nodes=100, rounds=400, seed=42, **kw)
        rows = add_consistency_features(sim.run())
        fn = DATA / f"leach_prov_{name}.csv"
        with open(fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        c = defaultdict(int)
        for r in rows:
            c[r["label"]] += 1
        out[name] = {"rows": len(rows), "file": fn.name, "labels": dict(c)}
        print(name, len(rows), dict(c))
    save("s1_sim_summary.json", out)


if __name__ == "__main__":
    main()
