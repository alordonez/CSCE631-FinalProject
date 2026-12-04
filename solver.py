from math import comb
import numpy as np
from scipy.optimize import brentq

FROZEN_GRID = 2001          # F2: grid points on [0,1]; step 5e-4
FROZEN_GRID_REFINE = 20001  # F2: refinement used for the stability check
FROZEN_RESIDUAL = 1e-12     # F3: max |f(sigma*)| accepted
FROZEN_BR_EPS = 1e-10       # F3: max gain from any deviation at a claimed eq.
FROZEN_STABILITY = 1e-8     # F2: max shift in sigma* under grid refinement
FROZEN_INTERIOR = 1e-9      # F3: distance from 0/1 to count as interior

def convict_threshold(n, rule):
    """F1: votes needed to convict. Majority = strict majority; even split acquits."""
    if rule == "unanimity":
        return n
    if rule == "majority":
        return n // 2 + 1
    raise ValueError(rule)

def p_vote_convict(sigma_g, sigma_i, p, state):
    if state == "G":
        return p * sigma_g + (1 - p) * sigma_i
    return (1 - p) * sigma_g + p * sigma_i

def p_pivotal(sigma_g, sigma_i, p, n, rule, state):
    """P(own vote flips the verdict | state): exactly thr-1 of the other n-1 convict."""
    a = p_vote_convict(sigma_g, sigma_i, p, state)
    k, m = convict_threshold(n, rule) - 1, n - 1
    if k < 0 or k > m:
        return 0.0
    return comb(m, k) * a**k * (1 - a) ** (m - k)

def posterior(signal, sigma_g, sigma_i, p, n, rule):
    """P(guilty | own signal, pivotal)."""
    lik_G = p if signal == "g" else 1 - p
    lik_I = (1 - p) if signal == "g" else p
    wG = 0.5 * lik_G * p_pivotal(sigma_g, sigma_i, p, n, rule, "G")
    wI = 0.5 * lik_I * p_pivotal(sigma_g, sigma_i, p, n, rule, "I")
    return None if wG + wI == 0 else wG / (wG + wI)

def deviation_gain(signal, action, sigma_g, sigma_i, p, n, rule, q):
    """
    Expected gain from switching away from `action` for a juror with `signal`.
    Positive => profitable deviation => not an equilibrium.
    Utility difference (convict - acquit) is proportional to (post - q).
    """
    post = posterior(signal, sigma_g, sigma_i, p, n, rule)
    if post is None:
        return 0.0           # pivotal event has probability zero: indifferent
    d = post - q             # >0 favours convicting
    if action == 1:
        return max(0.0, -d)  # currently convicting; gain from acquitting
    return max(0.0, d)       # currently acquitting; gain from convicting

def max_deviation_gain(sigma_g, sigma_i, p, n, rule, q):
    """Largest gain any juror type can get by deviating. 0 => equilibrium."""
    worst = 0.0
    for signal, sig in (("g", sigma_g), ("i", sigma_i)):
        post = posterior(signal, sigma_g, sigma_i, p, n, rule)
        if post is None:
            continue
        d = post - q
        # a mixing juror must be indifferent; a pure juror must prefer its action
        if sig <= FROZEN_INTERIOR:              # plays acquit
            worst = max(worst, max(0.0, d))
        elif sig >= 1 - FROZEN_INTERIOR:        # plays convict
            worst = max(worst, max(0.0, -d))
        else:                                   # mixes: needs exact indifference
            worst = max(worst, abs(d))
    return worst

# -------------------- ROOT FINDING ----------------------------------
def _f_sigma_i(sigma_g, p, n, rule, q):
    """Indifference residual for an innocent-signal juror, as a function of sigma_i."""
    def f(s):
        post = posterior("i", sigma_g, s, p, n, rule)
        return 0.0 if post is None else post - q
    return f

def solve(p, n, rule, q, grid=FROZEN_GRID):
    """
    Find the responsive symmetric equilibrium (sigma_g = 1).
    Returns dict with sigma_i, kind, residual, max deviation gain.
    """
    f = _f_sigma_i(1.0, p, n, rule, q)
    xs = np.linspace(0.0, 1.0, grid)
    vals = np.array([f(x) for x in xs])

    roots = []
    for j in range(len(xs) - 1):
        if vals[j] * vals[j + 1] < 0:
            roots.append(brentq(f, xs[j], xs[j + 1], xtol=1e-15, rtol=8.9e-16))

    # vertices: sigma_i = 0 or 1 is an equilibrium if no profitable deviation
    for vertex in (0.0, 1.0):
        if max_deviation_gain(1.0, vertex, p, n, rule, q) <= FROZEN_BR_EPS:
            roots.append(vertex)

    # deduplicate within tolerance
    uniq = []
    for r in sorted(roots):
        if not uniq or abs(r - uniq[-1]) > 1e-7:
            uniq.append(r)

    out = []
    for r in uniq:
        interior = FROZEN_INTERIOR < r < 1 - FROZEN_INTERIOR
        out.append({
            "sigma_g": 1.0,
            "sigma_i": r,
            "kind": "mixed" if interior else "pure",
            "residual": abs(f(r)),
            "max_dev_gain": max_deviation_gain(1.0, r, p, n, rule, q),
        })
    return out

def verdict_rates(sigma_g, sigma_i, p, n, rule):
    """(P(convict | innocent), P(acquit | guilty))."""
    thr = convict_threshold(n, rule)
    res = {}
    for state in ("G", "I"):
        a = p_vote_convict(sigma_g, sigma_i, p, state)
        res[state] = sum(comb(n, k) * a**k * (1 - a) ** (n - k) for k in range(thr, n + 1))
    return res["I"], 1 - res["G"]

# -------------------- VALIDATION ----------------------------------
def grid_stability(p, n, rule, q):
    """F2 check: does refining the grid move any located root?"""
    coarse = [e["sigma_i"] for e in solve(p, n, rule, q, FROZEN_GRID)]
    fine = [e["sigma_i"] for e in solve(p, n, rule, q, FROZEN_GRID_REFINE)]
    if len(coarse) != len(fine):
        return False, float("inf"), len(coarse), len(fine)
    shift = max((abs(a - b) for a, b in zip(coarse, fine)), default=0.0)
    return shift <= FROZEN_STABILITY, shift, len(coarse), len(fine)

def monte_carlo_rates(sigma_g, sigma_i, p, n, rule, trials=400_000, seed=0):
    """Independent simulation check of the closed-form verdict rates."""
    rng = np.random.default_rng(seed)
    thr = convict_threshold(n, rule)
    guilty = rng.random(trials) < 0.5
    correct = rng.random((trials, n)) < p
    sig_g = np.where(guilty[:, None], correct, ~correct)   # True => guilty signal
    mix = rng.random((trials, n))
    votes = np.where(sig_g, mix < sigma_g, mix < sigma_i)
    convicted = votes.sum(axis=1) >= thr
    fc = convicted[~guilty].mean()
    fa = 1 - convicted[guilty].mean()
    return fc, fa

if __name__ == "__main__":
    p, q = 0.7, 0.5
    print(f"Jury game: p = {p}, q = {q}, prior = 0.5")
    print(f"Frozen: grid {FROZEN_GRID}, residual < {FROZEN_RESIDUAL:g}, "
          f"dev-gain < {FROZEN_BR_EPS:g}\n")

    hdr = (f"{'rule':<11}{'n':<4}{'kind':<7}{'sigma*':<11}{'resid':<10}"
           f"{'devgain':<10}{'P(cv|I)':<10}{'P(aq|G)':<10}{'MC P(cv|I)':<12}")
    print(hdr); print("-" * len(hdr))

    for rule in ("majority", "unanimity"):
        for n in (3, 6):
            for e in solve(p, n, rule, q):
                if e["sigma_i"] >= 1 - FROZEN_INTERIOR:
                    continue  # skip the uninformative all-convict equilibrium
                fc, fa = verdict_rates(e["sigma_g"], e["sigma_i"], p, n, rule)
                mfc, _ = monte_carlo_rates(e["sigma_g"], e["sigma_i"], p, n, rule)
                print(f"{rule:<11}{n:<4}{e['kind']:<7}{e['sigma_i']:<11.6f}"
                      f"{e['residual']:<10.1e}{e['max_dev_gain']:<10.1e}"
                      f"{fc:<10.4f}{fa:<10.4f}{mfc:<12.4f}")

    print("\nGrid-stability check (F2):")
    for rule in ("majority", "unanimity"):
        for n in (3, 6):
            ok, shift, nc, nf = grid_stability(p, n, rule, q)
            print(f"  {rule:<10} n={n}: {'PASS' if ok else 'FAIL'}  "
                  f"max shift {shift:.2e}, roots {nc} -> {nf}")

    print("\nSincere-voting benchmark (sigma_i = 0):")
    for rule in ("majority", "unanimity"):
        for n in (3, 6):
            fc, fa = verdict_rates(1.0, 0.0, p, n, rule)
            print(f"  {rule:<10} n={n}: P(convict|innocent) {fc:.4f}, P(acquit|guilty) {fa:.4f}")