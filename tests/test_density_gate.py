"""M20 D5 ruling 3 (H3): the local density gate (graphs/density_gate.py). Synthetic states and fields only; the rho
values here are PLACEHOLDERS for the tests, not train-H values."""
import math

import numpy as np

from urbanmorph.graphs import density_gate as dg
from urbanmorph.graphs.generate import GenState

RHO = [10.0, 8.0, 6.0, 4.0, 2.0]                  # placeholder km / km2 per class


def flat_field(L=1024.0, res=32.0, slope=2.0, water=None):
    n = int((L + 512) / res)
    sl = np.full((n, n), slope)
    w = np.zeros((n, n), bool) if water is None else water
    return dg.GateField(sl, w, -256.0, L + 256.0, res, L)


def comb_state(L=1024.0, spacing=20.0, y0=400.0, n=12):
    """Parallel 200 m streets every ``spacing`` m (one component each) plus a lone node."""
    s = GenState(size=L, max_nodes=4000)
    for k in range(n):
        a = s.add_node(np.array([400.0, y0 + k * spacing]), push=False)
        b = s.add_node(np.array([600.0, y0 + k * spacing]), push=False)
        s.connect(a, b)
    return s


def test_clipped_length_exact():
    q = np.array([0.0, 0.0])
    A = np.array([[-200.0, 0.0], [0.0, 0.0], [-200.0, 128.0], [300.0, 300.0], [-50.0, 60.0]])
    B = np.array([[200.0, 0.0], [10.0, 0.0], [200.0, 128.0], [400.0, 400.0], [50.0, 60.0]])
    got = dg.clipped_length(A, B, q, 128.0)
    assert np.allclose(got, [256.0, 10.0, 0.0, 0.0, 100.0])


def test_land_area_counts_pixel_centres_in_disc_on_land_inside_domain():
    F = flat_field()
    q = np.array([512.0, 512.0])
    X, Y = np.meshgrid(F.xc, F.yc)
    want = (((X - 512) ** 2 + (Y - 512) ** 2) <= 128 ** 2).sum() * 32 * 32 / 1e6
    assert F.land_km2(q) == want
    assert F.land_km2(np.array([0.0, 0.0])) < want / 2        # outside [0, L]^2 is not land
    wet = np.zeros_like(F.land)
    wet[:, : wet.shape[1] // 2 + 8] = True                    # water over the west of the disc centre
    Fw = flat_field(water=wet)
    assert Fw.land_km2(q) < F.land_km2(q)


def test_class_lookup_uses_d3_edges():
    for sl, c in ((2.0, 0), (7.0, 1), (15.0, 2), (25.0, 3), (40.0, 4), (5.0, 1), (30.0, 4)):
        assert flat_field(slope=sl).class_at((500.0, 500.0)) == c


def test_decision_matches_brute_force_and_exemption():
    s = comb_state()
    F = flat_field()
    rng = np.random.default_rng(0)
    n_g = n_ex = 0
    for _ in range(300):
        u = int(rng.integers(s.n))
        ang, L = rng.uniform(0, 2 * np.pi), rng.uniform(8, 60)
        o = s.resolve_step(u, L * np.array([math.cos(ang), math.sin(ang)]))
        if o["kind"] != "new_node":
            continue
        g = dg.Gate(float(np.exp(rng.uniform(-1, 2))), RHO, F)
        fast = g.decide(s, u, o["q"])
        assert fast == dg.brute_decide(g, s, u, o["q"])
        assert g.joins_other(s, u, o["q"]) == dg.brute_joins_other(g, s, u, o["q"])
        n_g += fast
        n_ex += g.log["exempt_join"]
    assert n_g > 0 and n_ex > 0                                  # both branches exercised


def test_union_find_follows_splits_and_copies():
    s = comb_state(n=2)
    s.commit(0, s.resolve_step(0, np.array([0.0, 20.0])))        # joins the two streets (merge onto node 2)
    par = dg._uf(s)
    assert dg._find(par, 1) == dg._find(par, 3)
    c = s.copy()
    v = c.add_node(np.array([900.0, 900.0]), push=False)
    assert dg._find(dg._uf(c), v) != dg._find(dg._uf(c), 0)
    assert "_h3_uf" in s.__dict__ and s.__dict__["_h3_uf"] is not c.__dict__["_h3_uf"]


def test_off_and_shadow_gates_never_gate():
    s = comb_state()
    F = flat_field()
    o = s.resolve_step(1, np.array([30.0, 5.0]))
    assert o["kind"] == "new_node"
    for g in (dg.Gate(math.inf, None, None), dg.Gate(math.inf, RHO, F, shadow=True)):
        assert g.decide(s, 1, o["q"]) is False
    g = dg.Gate(1e-6, RHO, F)
    assert g.decide(s, 1, o["q"]) is True and g.log["gated"] == 1


def test_mixin_only_gates_extensions():
    class Base:
        def evaluate_candidate(self, i, s, u, dd, cls, st):
            o = s.resolve_step(u, dd)
            return o, 0, 0.0, ""

    class S(dg.DensityGate, Base):
        pass
    s = comb_state()
    sm = S()
    sm.h3 = dg.Gate(1e-6, RHO, flat_field())
    o, _, lw, reason = sm.evaluate_candidate(0, s, 1, np.array([30.0, 5.0]), 2, 0)
    assert o["kind"] == "new_node" and reason == "density" and lw == -np.inf
    o, _, lw, reason = sm.evaluate_candidate(0, s, 1, np.array([0.0, 19.0]), 2, 0)    # merge onto the next street
    assert o["kind"] != "new_node" and reason == "" and lw == 0.0
