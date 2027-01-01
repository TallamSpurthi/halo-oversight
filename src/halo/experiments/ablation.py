"""
Post hoc ablation of the allocation study.

Not part of the protocol: this analysis was added after the protocol and
robustness results were seen. It asks what each component contributes.

1. Oversight modalities: each learner is restricted to a subset of the seven
   levels, retuned on the same grid and validation seeds, retrained on the same
   training seeds, frozen and evaluated. The four arms separate two questions:
   removing levels above 5 ("levels 1 to 5"), and removing levels 2 to 4
   ("levels 1, 5, 6, 7"); "levels 1 and 5" removes both.
2. Rule layer: frozen policies evaluated at rule coverage 0.0 against 1.0.
3. Derived figures quoted in the paper: released shares in the stress condition
   on each seed set, the hazard rate among cases no rule obligates, and the
   bandit's breakeven effort weight on each seed set.

The Q-learner runs with five exploration seeds in every arm. Each arm is tuned
at the protocol seed and retrained at the others, as in the robustness analysis.

    python -m halo ablation [--workers N]
"""

import os
from collections import Counter
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import allocation as A
from .robustness import FRESH_SEEDS, Q_SEEDS, paired
from ..simulation.policies import (
    TUNING_CONFIGS, LinearQLearner, LinUCBBandit, MinObligation, StaticGates,
)
from ..simulation.simulator import generate_workload, run_simulation

ALL_LEVELS = (1, 2, 3, 4, 5, 6, 7)
ARMS = {
    "seven levels": ALL_LEVELS,
    "levels 1 to 5": (1, 2, 3, 4, 5),
    "levels 1, 5, 6, 7": (1, 5, 6, 7),
    "levels 1 and 5": (1, 5),
}
SEED_SETS = {"test5": A.TEST_SEEDS, "fresh50": FRESH_SEEDS}
CONDITIONS = ("baseline", "stress")


class RestrictedLinUCB(LinUCBBandit):
    """LinUCB that chooses only among the given levels."""

    def __init__(self, levels: Sequence[int] = ALL_LEVELS, **kwargs):
        super().__init__(**kwargs)
        self.levels = tuple(sorted(levels))

    def select(self, features, queue_len=None):
        x = features[:self.n_features]
        best_action, best_ucb = self.levels[0], -float('inf')
        for level in self.levels:
            a_idx = level - 1
            A_inv = np.linalg.inv(self.A[a_idx])
            theta = A_inv @ self.b[a_idx]
            ucb = theta @ x + self.alpha * np.sqrt(x @ A_inv @ x)
            if ucb > best_ucb:
                best_ucb, best_action = ucb, level
        return best_action


class RestrictedQLearner(LinearQLearner):
    """Q-learner that acts and bootstraps only over the given levels."""

    def __init__(self, levels: Sequence[int] = ALL_LEVELS, **kwargs):
        super().__init__(**kwargs)
        self.levels = tuple(sorted(levels))
        self._idx = [lv - 1 for lv in self.levels]

    def _td_update(self, phi, action, reward, phi_next):
        a_idx = action - 1
        target = reward
        if phi_next is not None:
            target += self.gamma * np.max(self._q_values(phi_next)[self._idx])
        error = target - (self.weights[a_idx] @ phi + self.bias[a_idx])
        self.weights[a_idx] += self.lr * error * phi
        self.bias[a_idx] += self.lr * error

    def select(self, features, queue_len=None):
        phi = self._coarse_code(features[:self.n_features])
        if self._pending is not None:
            prev_phi, prev_action, prev_reward = self._pending
            self._td_update(prev_phi, prev_action, prev_reward, phi)
            self._pending = None
        if not self.frozen and self.rng.random_sample() < self.epsilon:
            action = self.levels[int(self.rng.randint(0, len(self.levels)))]
        else:
            action = self.levels[int(np.argmax(self._q_values(phi)[self._idx]))]
        self._last_phi = phi
        return action


class CountProposals:
    """Counts a frozen policy's proposed levels during evaluation."""

    def __init__(self, inner):
        self.inner = inner
        self.sees_queue = getattr(inner, "sees_queue", False)
        self.counts = Counter()

    def select(self, features, queue_len=None):
        level = self.inner.select(features, queue_len)
        self.counts[level] += 1
        return level

    def update(self, features, action, reward):
        self.inner.update(features, action, reward)

    def end_episode(self):
        self.inner.end_episode()

    def freeze(self):
        self.inner.freeze()


def build_learner(learner: str, levels: Sequence[int], params: dict, q_seed: int = A.POLICY_SEED):
    if learner == "bandit":
        policy = RestrictedLinUCB(levels=levels, **params)
    else:
        policy = RestrictedQLearner(levels=levels, seed=q_seed, **params)
    for seed in A.TRAIN_SEEDS:
        run_simulation(policy, A.config("baseline", seed))
    policy.freeze()
    return policy


def _collect(policy, condition: str, seeds: List[int], coverage: float) -> Dict:
    counted = CountProposals(policy)
    rs = [run_simulation(counted, A.config(condition, s, coverage)) for s in seeds]
    hazards = sum(r.hazardous_cases for r in rs)
    return {
        "cost": [r.cost_per_1000 for r in rs],
        "harm": [r.harm_per_1000 for r in rs],
        "effort": [r.effort_per_1000 for r in rs],
        "withheld": [r.withheld_per_1000 for r in rs],
        "released_pct": 100.0 * sum(r.total_released for r in rs) / sum(r.total_cases for r in rs),
        "catch_pct": 100.0 * sum(r.total_caught for r in rs) / hazards,
        "gate_holds": sum(r.gate_holds for r in rs),
        "proposed": dict(counted.counts),
        "obligated_by_level": dict(sum((Counter(r.obligated_by_action) for r in rs), Counter())),
    }


def _validation_cost(job):
    learner, levels, params = job
    policy = build_learner(learner, levels, params)
    return float(np.mean([run_simulation(policy, A.config("baseline", s)).cost_per_1000
                          for s in A.VALIDATION_SEEDS]))


def _evaluate_learner(job):
    learner, levels, params, q_seed, condition, seeds, coverage = job
    return _collect(build_learner(learner, levels, params, q_seed), condition, seeds, coverage)


def _evaluate_rule_policy(job):
    key, params, condition, seeds, coverage = job
    cls = {"static_gates": StaticGates, "min_obligation": MinObligation}[key]
    return _collect(cls(**params), condition, seeds, coverage)


def _mean_row(results: List[Dict]) -> Dict:
    """Average per-seed metrics; with several Q seeds, average across them."""
    row = {k: float(np.mean([np.mean(r[k]) for r in results]))
           for k in ("cost", "harm", "effort", "withheld", "released_pct", "catch_pct")}
    row["gate_holds"] = int(sum(r["gate_holds"] for r in results))
    return row


def _pooled_costs(results: List[Dict]) -> List[float]:
    """Per-test-seed cost, averaged across Q seeds when there are several."""
    return [float(x) for x in np.mean([r["cost"] for r in results], axis=0)]


def run(seed_sets: Optional[Dict[str, List[int]]] = None, q_seeds: Optional[List[int]] = None,
        arms: Optional[Dict] = None, workers: Optional[int] = None, progress=print) -> Dict:
    seed_sets = seed_sets or SEED_SETS
    q_seeds = q_seeds if q_seeds is not None else Q_SEEDS
    arms = arms or ARMS
    workers = workers or os.cpu_count() or 1
    pool = Pool(workers) if workers > 1 else None
    pmap = pool.map if pool else lambda f, xs: list(map(f, xs))

    try:
        progress("  tuning arms ...")
        tuned = {}
        for learner, key in (("bandit", "linucb"), ("q", "q_learner")):
            grid = TUNING_CONFIGS[key]
            for arm, levels in arms.items():
                costs = pmap(_validation_cost, [(learner, levels, p) for p in grid])
                i = int(np.argmin(costs))
                tuned[(learner, arm)] = {"params": grid[i], "validation_cost": costs[i]}
        static = next(s for s in A.POLICIES if s.key == "static_gates")
        static_params = A.tune(static)["chosen"]

        rows, comparisons, levels_rows = [], [], []
        for set_name, seeds in seed_sets.items():
            for condition in CONDITIONS:
                progress(f"  evaluating {condition} on {set_name} ...")
                ref = _evaluate_rule_policy(("static_gates", static_params, condition, seeds, 1.0))
                rows.append(dict(seed_set=set_name, condition=condition, policy="Static gates",
                                 arm="levels 1 and 5", n_q_seeds="", params=static_params,
                                 **_mean_row([ref])))
                results = {}
                for learner in ("bandit", "q"):
                    for arm, levels in arms.items():
                        params = tuned[(learner, arm)]["params"]
                        q_list = [A.POLICY_SEED] if learner == "bandit" else q_seeds
                        res = pmap(_evaluate_learner, [(learner, levels, params, q, condition,
                                                        seeds, 1.0) for q in q_list])
                        results[(learner, arm)] = res
                        name = "Bandit" if learner == "bandit" else "Q-learner"
                        rows.append(dict(seed_set=set_name, condition=condition, policy=name,
                                         arm=arm, n_q_seeds=len(q_list) if learner == "q" else "",
                                         params=params, **_mean_row(res)))
                        total = sum(sum(r["proposed"].values()) for r in res)
                        shares = {lv: 100.0 * sum(r["proposed"].get(lv, 0) for r in res) / total
                                  for lv in ALL_LEVELS}
                        obligated = sum(sum(r["obligated_by_level"].values()) for r in res)
                        ob = {lv: 100.0 * sum(r["obligated_by_level"].get(lv, 0) for r in res)
                              / obligated for lv in ALL_LEVELS}
                        levels_rows.append(dict(
                            seed_set=set_name, condition=condition, policy=name, arm=arm,
                            **{f"proposed_L{lv}": shares[lv] for lv in ALL_LEVELS},
                            **{f"obligated_L{lv}": ob[lv] for lv in ALL_LEVELS}))
                        if learner == "q":
                            q_costs = [float(np.mean(r["cost"])) for r in res]
                            rows[-1]["cost_min_q_seed"] = min(q_costs)
                            rows[-1]["cost_max_q_seed"] = max(q_costs)
                for learner, name in (("bandit", "Bandit"), ("q", "Q-learner")):
                    full = results[(learner, "seven levels")]
                    for arm in arms:
                        res = results[(learner, arm)]
                        if arm != "seven levels":
                            comparisons.append(dict(
                                seed_set=set_name, condition=condition, policy=name,
                                comparison=f"{arm} minus seven levels",
                                **paired(_pooled_costs(res), _pooled_costs(full))))
                        comparisons.append(dict(
                            seed_set=set_name, condition=condition, policy=name,
                            comparison=f"{arm} minus static gates",
                            **paired(_pooled_costs(res), ref["cost"])))

        progress("  rule coverage ...")
        coverage_rows = []
        for set_name, seeds in seed_sets.items():
            for cov in A.COVERAGES:
                for key, label in (("min_obligation", "Min. obligation"),
                                   ("static_gates", "Static gates")):
                    params = static_params if key == "static_gates" else {}
                    r = _evaluate_rule_policy((key, params, "baseline", seeds, cov))
                    coverage_rows.append(dict(seed_set=set_name, coverage=cov, policy=label,
                                              n_q_seeds="", **_mean_row([r])))
                bandit = pmap(_evaluate_learner, [("bandit", ALL_LEVELS,
                                                   tuned[("bandit", "seven levels")]["params"],
                                                   A.POLICY_SEED, "baseline", seeds, cov)])
                coverage_rows.append(dict(seed_set=set_name, coverage=cov, policy="Bandit",
                                          n_q_seeds="", **_mean_row(bandit)))
                q = pmap(_evaluate_learner, [("q", ALL_LEVELS,
                                              tuned[("q", "seven levels")]["params"],
                                              s, "baseline", seeds, cov) for s in q_seeds])
                coverage_rows.append(dict(seed_set=set_name, coverage=cov, policy="Q-learner",
                                          n_q_seeds=len(q_seeds), **_mean_row(q)))

        derived = _derived(rows)
        q_params = tuned[("q", "seven levels")]["params"]
        for set_name, seeds in seed_sets.items():
            for name, res in (
                    ("static gates", _evaluate_rule_policy(("static_gates", static_params, "stress",
                                                            seeds, 1.0))),
                    ("bandit", _evaluate_learner(("bandit", ALL_LEVELS,
                                                  tuned[("bandit", "seven levels")]["params"],
                                                  A.POLICY_SEED, "stress", seeds, 1.0))),
                    ("Q-learner seed 0", _evaluate_learner(("q", ALL_LEVELS, q_params, A.POLICY_SEED,
                                                            "stress", seeds, 1.0)))):
                derived.append({"figure": f"released share under stress, {name}, percent",
                                "seed_set": set_name, "value": res["released_pct"]})
            unobligated, hazards = 0, 0
            for s in seeds:
                w = generate_workload(A.config("baseline", s))
                for case, floor in zip(w.cases, w.floors):
                    if floor == 1:
                        unobligated += 1
                        hazards += case.hazard_type is not None
            derived.append({"figure": "hazard rate among cases no rule obligates, baseline, percent",
                            "seed_set": set_name, "value": 100.0 * hazards / unobligated})
        return {"rows": rows, "comparisons": comparisons, "levels": levels_rows,
                "coverage": coverage_rows, "derived": derived,
                "tuned": {f"{k[0]}|{k[1]}": v for k, v in tuned.items()}}
    finally:
        if pool:
            pool.close()
            pool.join()


def _derived(rows: List[Dict]) -> List[Dict]:
    out = []
    pick = lambda s, c, p, a: next(r for r in rows if r["seed_set"] == s and r["condition"] == c
                                   and r["policy"] == p and r["arm"] == a)
    seed_sets = sorted({r["seed_set"] for r in rows})
    for s in seed_sets:
        be = A.breakeven_effort_weight(pick(s, "baseline", "Bandit", "seven levels"),
                                       pick(s, "baseline", "Static gates", "levels 1 and 5"))
        out.append({"figure": "breakeven effort weight, bandit vs static gates, baseline",
                    "seed_set": s, "value": be})
    return out


def format_report(res: Dict) -> str:
    from .report import header
    lines = [header("Post hoc ablation (not part of the protocol)"), ""]
    lines.append(f"{'set':8}{'cond':10}{'policy':14}{'arm':20}{'cost':>7}{'harm':>7}{'effort':>7}"
                 f"{'with.':>7}{'rel.%':>7}{'catch%':>7}{'holds':>6}")
    for r in res["rows"]:
        lines.append(f"{r['seed_set']:8}{r['condition']:10}{r['policy']:14}{r['arm']:20}"
                     f"{r['cost']:7.1f}{r['harm']:7.1f}{r['effort']:7.0f}{r['withheld']:7.1f}"
                     f"{r['released_pct']:7.2f}{r['catch_pct']:7.1f}{r['gate_holds']:6d}")
    lines += ["", "Paired cost differences (per 1,000 arrivals; Q-learner averaged over its seeds)"]
    for c in res["comparisons"]:
        lines.append(f"  {c['seed_set']:8}{c['condition']:10}{c['policy']:11}{c['comparison']:38}"
                     f"{c['diff']:+7.1f} [{c['ci_low']:+.1f}, {c['ci_high']:+.1f}]  "
                     f"lower on {c['wins']}/{c['n']}")
    lines += ["", "Rule coverage"]
    for r in res["coverage"]:
        lines.append(f"  {r['seed_set']:8}cov {r['coverage']:<4}{r['policy']:18}cost {r['cost']:6.1f}"
                     f"  harm {r['harm']:6.1f}  effort {r['effort']:6.0f}")
    lines += ["", "Derived"]
    for d in res["derived"]:
        lines.append(f"  {d['figure']} [{d['seed_set']}]: {d['value']:.4f}")
    return "\n".join(lines)


def write_csvs(out_dir: str, res: Dict) -> None:
    from .report import write_csv
    base = os.path.join(out_dir, "ablation")
    fields = ["seed_set", "condition", "policy", "arm", "n_q_seeds", "params", "cost", "harm",
              "effort", "withheld", "released_pct", "catch_pct", "gate_holds",
              "cost_min_q_seed", "cost_max_q_seed"]
    rows = [{k: r.get(k, "") for k in fields} for r in res["rows"]]
    write_csv(os.path.join(base, "arms.csv"), rows, fields)
    write_csv(os.path.join(base, "comparisons.csv"), res["comparisons"],
              list(res["comparisons"][0].keys()))
    write_csv(os.path.join(base, "levels.csv"), res["levels"], list(res["levels"][0].keys()))
    write_csv(os.path.join(base, "coverage.csv"), res["coverage"], list(res["coverage"][0].keys()))
    write_csv(os.path.join(base, "derived.csv"), res["derived"], list(res["derived"][0].keys()))
    tuned = [dict(arm=k, **v) for k, v in res["tuned"].items()]
    write_csv(os.path.join(base, "tuning.csv"), tuned, list(tuned[0].keys()))
