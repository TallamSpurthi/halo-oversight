from halo.experiments import ablation as ab
from halo.experiments import allocation as A
from halo.simulation.policies import LinearQLearner, LinUCBBandit
from halo.simulation.simulator import run_simulation


def _cost(policy):
    for seed in A.TRAIN_SEEDS[:1]:
        run_simulation(policy, A.config("baseline", seed))
    policy.freeze()
    return run_simulation(policy, A.config("baseline", 300)).cost_per_1000


def test_all_levels_reproduces_the_unrestricted_policies():
    assert _cost(ab.RestrictedLinUCB(alpha=0.01)) == _cost(LinUCBBandit(alpha=0.01))
    assert _cost(ab.RestrictedQLearner(lr=0.01, epsilon=0.05, seed=0)) == \
        _cost(LinearQLearner(lr=0.01, epsilon=0.05, seed=0))


def test_restricted_learners_only_propose_their_levels():
    for policy in (ab.RestrictedLinUCB(levels=(1, 5), alpha=0.5),
                   ab.RestrictedQLearner(levels=(1, 5), lr=0.01, epsilon=0.5, seed=0)):
        counted = ab.CountProposals(policy)
        run_simulation(counted, A.config("baseline", 200))
        assert set(counted.counts) <= {1, 5}


def test_q_bootstrap_ignores_unavailable_levels():
    q = ab.RestrictedQLearner(levels=(1, 5), lr=0.1, epsilon=0.0, seed=0)
    phi = q._coarse_code(q.rng.random_sample(8))
    q.bias[1] = 1000.0            # level 2 is not available
    before = q.weights[0].copy()
    q._td_update(phi, 1, 0.0, phi)
    assert abs((q.weights[0] - before).max()) < 1.0


def test_small_run_is_deterministic():
    kw = dict(seed_sets={"fresh": [1000, 1001]}, q_seeds=[0, 1], workers=1,
              arms={"seven levels": ab.ALL_LEVELS, "levels 1 and 5": (1, 5)},
              progress=lambda s: None)
    a, b = ab.run(**kw), ab.run(**kw)
    assert [r["cost"] for r in a["rows"]] == [r["cost"] for r in b["rows"]]
    assert all(r["gate_holds"] == 0 for r in a["rows"])
    assert "not part of the protocol" in ab.format_report(a)
