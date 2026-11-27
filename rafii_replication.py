"""
Risk-Environment-Adjusted Financial Inclusion Index (RAFII)
Replication code for every number reported in the article:
index values, decomposition, association statistics, deterministic sensitivity,
NPL normalization alternatives, temporal and source robustness checks,
Monte Carlo uncertainty analysis, and the within-country variant for Kazakhstan.

Requirements: Python >= 3.10, numpy, pandas, scipy.
Usage:        python rafii_replication.py            (prints all results, writes ./output/*.csv)
              python rafii_replication.py --fast     (1,000 bootstrap/permutation/MC draws, for testing)
Random seed:  2026 throughout.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 2026
FAST = "--fast" in sys.argv
N_BOOT = 1000 if FAST else 20000
N_MC = 1000 if FAST else 10000
OUT = Path("output")

# ----------------------------------------------------------------------------
# 1. Data (Appendix A, Table A1). Units: shares of adults in %, mobile banking
#    in % of account holders (converted below), NPL in % of gross loans,
#    Gini on the 0-1 scale, WCI on its 0-100 scale.
# ----------------------------------------------------------------------------
DATA = """country,acc,card,mob,npl,gini,wci
United Kingdom,99,88,100,1.0,0.320,9.01
United States,97,86,95,0.9,0.411,25.01
Iran,91,72,90,11.1,0.351,4.78
Belarus,89,80,62.58,2.9,0.240,3.87
China,89,83,89,1.5,0.360,27.86
Kazakhstan,87,29,81,3.0,0.291,1.67
Russia,81,86,90,5.1,0.330,58.39
Romania,71,65,69,2.7,0.291,14.83
South Africa,81,36,85,4.5,0.540,2.58
Ukraine,88,82,84,30.3,0.440,36.44
India,89,8,78,2.5,0.250,6.13
Moldova,59,41,64,4.2,0.261,2.57
Brazil,86,13,84,2.7,0.510,8.93
Ghana,78,15,68,21.7,0.441,3.58
Nigeria,63,20,45,4.9,0.3389,21.28
"""

# Kazakhstan, within-country variant (Table 8).
# Internet fraud: Committee on Legal Statistics and Special Accounts of the General
# Prosecutor's Office, compiled by Finprom.kz (2026).
# Adults 15+: World Bank WDI, SP.POP.TOTL minus SP.POP.0014.TO (accessed November 2026).
KZ = """year,cases,share,pop_total,pop_0014
2021,21405,0.136,19743603,5820837
2022,20569,0.131,20034609,5935559
2023,21777,0.155,20330104,6005327
2024,22870,0.172,20592571,6048714
2025,28851,0.233,20843754,6073327
"""

# ----------------------------------------------------------------------------
# 2. Normalization. Goalposts are (L, M, U): L -> 0, M -> 0.5, U -> 1, linear
#    between them, values beyond U capped at 1. For a linear goalpost M is the
#    midpoint of [L, U].
#    NPL baseline: 0 -> 0, 5% (EBA high-NPL threshold) -> 0.5,
#    30% (median peak NPL in systemic crises of low- and middle-income
#    countries, Laeven & Valencia, 2018) -> 1.
# ----------------------------------------------------------------------------
GOALPOSTS = {
    "acc": (0, 50, 100), "card": (0, 50, 100), "mob_pop": (0, 50, 100), "mob": (0, 50, 100),
    "npl": (0, 5, 30), "gini": (0.20, 0.40, 0.60), "wci": (0, 30, 60), "cyb": (0, 0.5, 1),
}
THEORETICAL = {"acc": 100, "card": 100, "mob_pop": 100, "mob": 100,
               "npl": 100, "gini": 1, "wci": 100, "cyb": 1}
ACCESS = ["acc", "card", "mob_pop"]
CORE, EXTENDED = ["npl", "gini"], ["npl", "gini", "wci"]


def load():
    d = pd.read_csv(io.StringIO(DATA), index_col="country")
    d["mob_pop"] = d["mob"] * d["acc"] / 100          # mobile banking, % of all adults
    return d


def piecewise(x, L, M, U):
    x = np.asarray(x, float)
    lo = 0.5 * (x - L) / (M - L)
    hi = 0.5 + 0.5 * (x - M) / (U - M)
    return np.clip(np.where(x <= M, lo, hi), 0, 1)


def jrc_flag(x):
    """JRC audit rule: |skewness| > 2 and kurtosis > 3.5 flags a problematic distribution."""
    s, k = stats.skew(x, bias=False), stats.kurtosis(x, bias=False)
    return bool(abs(s) > 2 and k > 3.5), round(float(s), 2), round(float(k), 2)


def winsorize_jrc(x, max_values=5):
    """Replace the largest values by the next largest until the JRC rule is met."""
    x = x.copy()
    for _ in range(max_values):
        if not jrc_flag(x)[0]:
            break
        top = x.idxmax()
        x[top] = x.drop(top).max()
    return x


def normalize(x, name, method="goalpost", gp=None):
    gp = {**GOALPOSTS, **(gp or {})}
    if method == "goalpost":
        g = gp[name]
        if callable(g):                                   # custom transformation
            return pd.Series(g(x), index=x.index)
        return pd.Series(piecewise(x, *g), index=x.index)
    if method == "theoretical":
        return x / THEORETICAL[name]
    if method == "minmax":
        x = winsorize_jrc(x)
        return (x - x.min()) / (x.max() - x.min())
    if method == "rank":
        return x.rank(pct=True)
    raise ValueError(method)


def blocks(d, access=ACCESS, risk=CORE, method="goalpost", wa=None, wr=None, gp=None):
    """Return access block A, inverse risk score S = 1 - R, and normalized risk indicators."""
    wa = np.ones(len(access)) if wa is None else np.asarray(wa)
    wr = np.ones(len(risk)) if wr is None else np.asarray(wr)
    a = pd.concat([normalize(d[c], c, method, gp) for c in access], axis=1)
    r = pd.concat([normalize(d[c], c, method, gp) for c in risk], axis=1)
    a.columns, r.columns = access, risk
    A = (a * wa).sum(axis=1) / wa.sum()
    R = (r * wr).sum(axis=1) / wr.sum()
    return A, 1 - R, r


def aggregate(A, S, form="geo", w=0.5):
    if form == "geo":
        return A ** w * S ** (1 - w)
    if form == "add":
        return w * A + (1 - w) * S
    if form == "harm":
        return 1 / (w / A + (1 - w) / S)
    if form == "min":
        return np.minimum(A, S)
    raise ValueError(form)


def rank(x):
    return x.rank(ascending=False, method="min").astype(int)


def rafii(d, form="geo", w=0.5, **kw):
    A, S, r = blocks(d, **kw)
    return aggregate(A, S, form, w), A, S, r


def compare(base_rank, alt_rank):
    """Spearman rho, mean and max absolute rank shift, and the largest moves."""
    alt_rank = alt_rank.loc[base_rank.index]
    shift = base_rank - alt_rank                         # > 0: better (numerically lower) rank
    rho = stats.spearmanr(base_rank, alt_rank)[0]
    m = shift.abs().max()
    moves = "; ".join(f"{c} {'up' if shift[c] > 0 else 'down'} {abs(shift[c])}"
                      for c in shift.index if abs(shift[c]) == m and m > 0) or "none"
    return round(rho, 3), round(shift.abs().mean(), 2), int(m), moves


def spearman_bca(x, y, n_boot=N_BOOT, seed=SEED):
    """Spearman rho with BCa bootstrap 95% CI and two-sided permutation p-value."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, rho = len(x), stats.spearmanr(x, y)[0]
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        r = stats.spearmanr(x[i], y[i])[0]
        if not np.isnan(r):
            boots.append(r)
    boots = np.array(boots)
    z0 = stats.norm.ppf((boots < rho).mean())
    jack = np.array([stats.spearmanr(np.delete(x, k), np.delete(y, k))[0] for k in range(n)])
    acc = ((jack.mean() - jack) ** 3).sum() / (6 * ((jack.mean() - jack) ** 2).sum() ** 1.5)
    z = stats.norm.ppf([0.025, 0.975])
    ci = np.percentile(boots, 100 * stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
    perm = np.array([stats.spearmanr(x, rng.permutation(y))[0] for _ in range(n_boot)])
    p = ((np.abs(perm) >= abs(rho) - 1e-12).sum() + 1) / (n_boot + 1)
    return round(rho, 3), np.round(ci, 3), round(p, 3)


def show(title, obj):
    print(f"\n=== {title} ===")
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


def save(name, df):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}.csv")


# ----------------------------------------------------------------------------
# 3. Analyses, one function per table or reported block of numbers
# ----------------------------------------------------------------------------
LABELS = {"acc": "Account ownership, %", "card": "Card usage, %", "mob_pop": "Mobile banking, % of adults",
          "npl": "Non-performing loans, %", "gini": "Gini coefficient", "wci": "World Cybercrime Index",
          "cyb": "Internet fraud share (national variant)"}
REFERENCE = {"acc": "Natural bounds of a share", "card": "Natural bounds of a share",
             "mob_pop": "Natural bounds of a share",
             "npl": "5% (EBA high-NPL threshold) = 0.5; 30% (median peak NPL in systemic crises, "
                    "low- and middle-income countries) = 1; piecewise linear",
             "gini": "0.40 (international alert line) = 0.5",
             "wci": "Highest score in the 97-country index, approx. 60",
             "cyb": "Natural bounds of a share"}


def table3_normalization(d):
    """Table 3: normalization goalposts and distribution diagnostics (raw values)."""
    rows = {}
    for c in ["acc", "card", "mob_pop", "npl", "gini", "wci", "cyb"]:
        L, M, U = GOALPOSTS[c]
        flag, s, k = jrc_flag(d[c]) if c in d else (None, None, None)
        rows[LABELS[c]] = [L, M, U, REFERENCE[c], s, k, flag]
    flag, s, k = jrc_flag(normalize(d.npl, "npl"))
    rows["Non-performing loans, after piecewise normalization"] = [None, None, None, None, s, k, flag]
    t = pd.DataFrame(rows, index=["L", "M", "U", "reference point", "skewness", "kurtosis (excess)",
                                  "JRC flag"]).T
    t.index.name = "indicator"
    show("Table 3: normalization goalposts and distribution diagnostics", t)
    save("table3_normalization_diagnostics", t)


def risk_balance(d):
    """Shares of the average risk load and statistical coherence (Section 2)."""
    out = {}
    for method in ["theoretical", "goalpost"]:
        for name, risk in [("core", CORE), ("extended", EXTENDED)]:
            _, _, r = blocks(d, risk=risk, method=method)
            out[(method, name)] = (r.mean() / r.mean().sum()).round(3).to_dict()
    show("Shares of the average risk load", pd.DataFrame(out).T)
    save("text_section2_risk_load_balance", pd.DataFrame(out).T)
    coh = {}
    for name, cols, kind in [("access", ACCESS, "A"), ("risk core", CORE, "R"), ("risk ext.", EXTENDED, "R")]:
        A, S, r = blocks(d, risk=CORE if name == "risk core" else EXTENDED)
        a = pd.concat([normalize(d[c], c) for c in ACCESS], axis=1)
        a.columns = ACCESS
        block, comp = (A, a) if kind == "A" else (1 - S, r)
        coh[name] = {c: round(np.corrcoef(comp[c], block)[0, 1], 2) for c in cols}
    show("Statistical coherence: correlation of each normalized indicator with its block", pd.DataFrame(coh))
    save("text_section2_coherence", pd.DataFrame(coh))


def table4_index(d):
    q, A, S, r = rafii(d)
    qe, _, Se, re_ = rafii(d, risk=EXTENDED)
    t = pd.DataFrame({
        "A": A, "R_core": 1 - S, "RAFII_core": q, "premium": aggregate(A, S, "add") - q,
        "R_ext": 1 - Se, "RAFII_ext": qe, "rank_A": rank(A), "rank_core": rank(q), "rank_ext": rank(qe),
        "RAFII_min": aggregate(A, S, "min"), "weaker_block": np.where(A < S, "access", "risk"),
    }).sort_values("RAFII_core", ascending=False)
    show("Table 4: RAFII, core and extended", t.round(3))
    print(f"Mean (SD) core {q.mean():.3f} ({q.std(ddof=1):.3f}); extended {qe.mean():.3f} ({qe.std(ddof=1):.3f})")
    save("table4_index", t)

    share = pd.DataFrame({"core: NPL": r.npl / r.sum(axis=1), "core: Gini": r.gini / r.sum(axis=1),
                          "ext: NPL": re_.npl / re_.sum(axis=1), "ext: Gini": re_.gini / re_.sum(axis=1),
                          "ext: WCI": re_.wci / re_.sum(axis=1)})
    show("Decomposition: share of each indicator in the country's risk load", share.loc[t.index].round(2))
    save("text_section3_risk_load_shares", share.loc[t.index])

    a = pd.concat([normalize(d[c], c) for c in ACCESS], axis=1)
    a.columns = ACCESS
    na = pd.concat([a.set_axis(["a_acc", "a_card", "a_mob"], axis=1), A.rename("A"),
                    r.set_axis(["r_NPL", "r_Gini"], axis=1), re_.wci.rename("r_WCI"),
                    (1 - S).rename("R_core"), (1 - Se).rename("R_ext")], axis=1).loc[t.index]
    na.index.name = "country"
    show("Table A2: normalized values and block scores", na.round(3))
    save("tableA2_normalized_values", na)

    # Divergence between access-based and risk-adjusted rankings
    for name, qq in [("core", q), ("extended", qe)]:
        rq, rA = rank(qq), rank(A)
        disp = (rA - rq)
        print(f"Access vs RAFII {name}: Spearman {stats.spearmanr(A, qq)[0]:.3f}, "
              f"Kendall {stats.kendalltau(A, qq)[0]:.3f}, mean |displacement| {disp.abs().mean():.2f}, "
              f"max {disp.abs().max()} ({disp.abs().idxmax()})")
    print(f"Core vs extended: Spearman {stats.spearmanr(q, qe)[0]:.3f}")
    return q, qe, A


def table5_associations(d, A):
    rows = {}
    pairs = [("Access - World Cybercrime Index", d.wci), ("Access - Gini coefficient", d.gini),
             ("Access - non-performing loans", d.npl)]
    for name, risk in [("Access - risk block, core", CORE), ("Access - risk block, extended", EXTENDED)]:
        pairs.append((name, 1 - blocks(d, risk=risk)[1]))
    for name, y in pairs:
        rho, ci, p = spearman_bca(A, y)
        pr, pp = stats.pearsonr(A, y)
        rows[name] = [rho, f"[{ci[0]:.3f}, {ci[1]:.3f}]", p, round(pr, 3), round(pp, 3)]
    t = pd.DataFrame(rows, index=["Spearman rho", "BCa 95% CI", "permutation p", "Pearson r", "p"]).T
    t.index.name = "relationship"
    show("Table 5: associations within the sample", t)
    save("table5_associations", t)

    A_holder, _, _ = blocks(d, access=["acc", "card", "mob"])
    print("Access (mobile per account holder) - WCI:", spearman_bca(A_holder, d.wci))
    k = d.index != "Kazakhstan"
    print("Access - WCI excluding Kazakhstan:", spearman_bca(A[k], d.wci[k]))
    loo = [stats.spearmanr(A_holder.drop(c), d.wci.drop(c))[0] for c in d.index]
    print(f"Leave-one-out (mobile per account holder): {min(loo):.2f} to {max(loo):.2f}")
    for c in ["acc", "card", "mob_pop"]:
        print(f"Single access indicator {c} - WCI: rho = {stats.spearmanr(d[c], d.wci)[0]:.3f}")


def table6_panelA(d, base):
    """Table 6, Panel A: methodological alternatives."""
    rb = rank(base)
    specs = {
        "Additive (fully compensatory)": dict(form="add"),
        "Harmonic mean": dict(form="harm"),
        "Bottleneck min(A, S)": dict(form="min"),
        "Weights 0.7 access / 0.3 risk": dict(w=0.7),
        "Weights 0.3 access / 0.7 risk": dict(w=0.3),
        "Extended version (adds WCI)": dict(risk=EXTENDED),
        "Risk block: Gini only": dict(risk=["gini"]),
        "Risk block: NPL only": dict(risk=["npl"]),
        "Access excluding account ownership": dict(access=["card", "mob_pop"]),
        "Access excluding card usage": dict(access=["acc", "mob_pop"]),
        "Access excluding mobile banking": dict(access=["acc", "card"]),
        "Mobile banking per account holder": dict(access=["acc", "card", "mob"]),
        "Normalization: theoretical maxima": dict(method="theoretical"),
        "Normalization: min-max on observed values": dict(method="minmax"),
        "Normalization: percentile ranks": dict(method="rank"),
    }
    rows = {}
    for name, kw in specs.items():
        form, w = kw.pop("form", "geo"), kw.pop("w", 0.5)
        q, *_ = rafii(d, form, w, **kw)
        rows[name] = compare(rb, rank(q))
    t = pd.DataFrame(rows, index=["Spearman rho", "mean abs. rank shift", "max. rank shift",
                                  "largest move"]).T
    t.index.name = "specification"
    show("Table 6, Panel A: methodological alternatives (vs core baseline)", t)
    save("table6_panelA_methodological_alternatives", t)


NPL_ALTERNATIVES = {
    "Baseline: piecewise, 5% = 0.5, upper goalpost 30%": (0, 5, 30),
    "Linear, upper goalpost 10% (Iran, Ghana, Ukraine capped)": (0, 5, 10),
    "Linear, upper goalpost 15%": (0, 7.5, 15),
    "Linear, upper goalpost 20%": (0, 10, 20),
    "Linear, upper goalpost 30%": (0, 15, 30),
    "Linear, no cap (upper goalpost = sample maximum)": (0, 15.15, 30.3),
    "Piecewise, 5% = 0.5, upper goalpost 20%": (0, 5, 20),
    "Piecewise, 5% = 0.5, upper goalpost 40%": (0, 5, 40),
    "Logarithmic, ln(1 + x)/ln(31)": lambda x: np.clip(np.log1p(x) / np.log1p(30), 0, 1),
}


def table6_panelB(d, base, A):
    """Table 6, Panel B: treatment of the NPL ratio (upper goalpost / cap)."""
    rb, rA = rank(base), rank(A)
    rows, ranks = {}, {}
    for name, g in NPL_ALTERNATIVES.items():
        q, *_ = rafii(d, gp={"npl": g})
        rq = rank(q)
        rn = normalize(d.npl, "npl", gp={"npl": g})
        upper = 30 if callable(g) else g[2]
        capped = ", ".join(d.index[d.npl > upper]) or "none"
        rows[name] = [*compare(rb, rq)[:3], (rA - rq).abs().mean().round(2),
                      rq["Iran"], rq["Ukraine"], rq["Ghana"], rq.idxmax(), capped, jrc_flag(rn)[0]]
        ranks[name] = rq
    t = pd.DataFrame(rows, index=["Spearman rho", "mean abs. rank shift", "max. rank shift",
                                  "mean displacement from access rank", "rank Iran", "rank Ukraine",
                                  "rank Ghana", "last", "countries at cap", "JRC flag after normalization"]).T
    t.index.name = "treatment of the NPL ratio"
    rk = pd.DataFrame(ranks).loc[rb.sort_values().index]
    rk.index.name = "country"
    show("Table 6, Panel B: treatment of the NPL ratio (core version)", t)
    show("Table 6, Panel B: ranks of all countries", rk)
    save("table6_panelB_npl_treatment", t)
    save("table6_panelB_npl_treatment_ranks", rk)


def table6_panelC(d, base):
    """Table 6, Panel C: temporal and source exceptions (Ukraine, Belarus)."""
    rb = rank(base)
    holder_median = d.drop("Belarus").mob.median()

    def mod(cells):
        dd = d.copy()
        for (c, col), v in cells.items():
            dd.loc[c, col] = v
        dd["mob_pop"] = dd.mob * dd.acc / 100
        return dd

    scen = {
        "Ukraine: Gini 2021 (0.25, income-based survey)": mod({("Ukraine", "gini"): 0.25}),
        "Ukraine: Gini 2020 (0.256, WDI, consumption-based)": mod({("Ukraine", "gini"): 0.256}),
        "Ukraine: NPL ratio and Gini for 2021": mod({("Ukraine", "gini"): 0.25, ("Ukraine", "npl"): 30.0}),
        "Belarus: mobile banking at sample median": mod({("Belarus", "mob"): holder_median}),
        "Belarus: mobile banking at sample minimum": mod({("Belarus", "mob"): d.drop("Belarus").mob.min()}),
    }
    rows = {}
    for name, dd in scen.items():
        q, *_ = rafii(dd)
        qe, *_ = rafii(dd, risk=EXTENDED)
        c = name.split(":")[0]
        rows[name] = [*compare(rb, rank(q))[:3], round(q[c], 3), rank(q)[c], rank(qe)[c]]
    # Belarus without the mobile-banking cell: its access block is the mean of the other two indicators
    a = pd.concat([normalize(d[c], c) for c in ACCESS], axis=1)
    a.columns = ACCESS
    A2 = a.mean(axis=1)
    A2["Belarus"] = a.loc["Belarus", ["acc", "card"]].mean()
    _, S, _ = blocks(d)
    q = aggregate(A2, S)
    _, Se, _ = blocks(d, risk=EXTENDED)
    rows["Belarus: mobile banking cell omitted"] = [*compare(rb, rank(q))[:3], round(q["Belarus"], 3),
                                                     rank(q)["Belarus"], rank(aggregate(A2, Se))["Belarus"]]
    for c in ["Ukraine", "Belarus"]:
        dd = d.drop(c)
        q, *_ = rafii(dd)
        rows[f"{c} excluded (n = 14)"] = [round(stats.spearmanr(rb.drop(c), rank(q))[0], 3),
                                 round((rb.drop(c).rank() - rank(q)).abs().mean(), 2),
                                 int((rb.drop(c).rank() - rank(q)).abs().max()), None, None, None]
    t = pd.DataFrame(rows, index=["Spearman rho", "mean abs. rank shift", "max. rank shift",
                                  "score of country", "rank core", "rank ext."]).T
    for col in ["max. rank shift", "rank core", "rank ext."]:
        t[col] = t[col].astype("Int64")
    t.index.name = "specification"
    show("Table 6, Panel C: temporal and source exceptions", t)
    save("table6_panelC_temporal_source_exceptions", t)


def table7_monte_carlo(d, base, base_ext):
    """Each run draws the normalization method, the NPL upper goalpost (goalpost method),
    the risk-block version, the mobile-banking denominator, the aggregation function,
    the access block weight, and the weights within each block."""
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(N_MC):
        method = rng.choice(["goalpost", "theoretical", "minmax", "rank"])
        u = rng.uniform(10, 40)
        risk = CORE if rng.random() < 0.5 else EXTENDED
        access = ACCESS if rng.random() < 0.5 else ["acc", "card", "mob"]
        form = rng.choice(["geo", "add", "harm"])
        A, S, _ = blocks(d, access, risk, method, gp={"npl": (0, 5, u)},
                         wa=rng.uniform(0.75, 1.25, 3), wr=rng.uniform(0.75, 1.25, len(risk)))
        A, S = A.clip(1e-3, 1), S.clip(1e-3, 1)
        out.append(rank(aggregate(A, S, form, rng.uniform(0.375, 0.625))))
    mc = pd.concat(out, axis=1)
    t = pd.DataFrame({
        "rank core": rank(base), "rank ext.": rank(base_ext), "median": mc.median(axis=1).astype(int),
        "p5": mc.quantile(0.05, axis=1).astype(int), "p95": mc.quantile(0.95, axis=1).astype(int),
        "min": mc.min(axis=1), "max": mc.max(axis=1),
        "share rank 1": (mc == 1).mean(axis=1).round(3),
        "share top 3": (mc <= 3).mean(axis=1).round(3),
        "share bottom 3": (mc >= len(d) - 2).mean(axis=1).round(3),
    }).sort_values("rank core")
    t.index.name = "country"
    show(f"Table 7: Monte Carlo uncertainty analysis ({N_MC} runs)", t)
    save("table7_monte_carlo", t)


def table8_kazakhstan(d):
    """Within-country variant: WCI replaced by the share of internet fraud in all
    registered criminal offences; all other components held at their window values.
    This is a sensitivity analysis of the digital component, not a time series of RAFII."""
    kz = pd.read_csv(io.StringIO(KZ), index_col="year")
    kz["adults_15plus"] = kz.pop_total - kz.pop_0014
    kz["per_100k_adults"] = kz.cases / kz.adults_15plus * 1e5
    kz["implied_total_offences"] = kz.cases / kz.share
    row = d.loc[["Kazakhstan"]]
    A, Se, re_ = blocks(row, risk=EXTENDED)
    wci_row = {"r_dig": re_.wci.iloc[0], "R": 1 - Se.iloc[0],
               "dig_share": re_.wci.iloc[0] / re_.sum(axis=1).iloc[0], "RAFII": aggregate(A, Se).iloc[0]}
    res = {}
    for y, s in kz.share.items():
        rr = row.copy()
        rr["cyb"] = s
        A, S, r = blocks(rr, risk=["npl", "gini", "cyb"])
        res[y] = {"r_dig": s, "R": 1 - S.iloc[0], "dig_share": r.cyb.iloc[0] / r.sum(axis=1).iloc[0],
                  "RAFII": aggregate(A, S).iloc[0]}
    t = pd.concat([pd.DataFrame({"WCI (cross-country proxy)": wci_row}).T,
                   kz[["cases", "per_100k_adults", "share"]].join(pd.DataFrame(res).T)
                   .join(kz[["adults_15plus", "implied_total_offences"]])])
    t = t[["cases", "per_100k_adults", "share", "r_dig", "R", "dig_share", "RAFII",
           "adults_15plus", "implied_total_offences"]]
    t.index = ["WCI (cross-country proxy)"] + [f"National data, {y}" for y in kz.index]
    t.index.name = "digital risk indicator"
    show("Table 8: Kazakhstan, sensitivity of the digital component", t.round(3))
    print(f"Held constant: A = {blocks(row)[0].iloc[0]:.3f}, r_NPL = {re_.npl.iloc[0]:.3f}, "
          f"r_Gini = {re_.gini.iloc[0]:.3f}")
    save("table8_kazakhstan", t)


def ukraine_2021(d):
    """Ukraine with 2021 values for both risk indicators (Section 3)."""
    dd = d.copy()
    dd.loc["Ukraine", ["npl", "gini"]] = [30.0, 0.25]
    q, *_ = rafii(dd)
    qe, *_ = rafii(dd, risk=EXTENDED)
    print(f"\nUkraine with 2021 risk values: core {q['Ukraine']:.3f}, rank {rank(q)['Ukraine']}; "
          f"extended rank {rank(qe)['Ukraine']}")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    d = load()
    table3_normalization(d)
    risk_balance(d)
    base, base_ext, A = table4_index(d)
    table5_associations(d, A)
    table6_panelA(d, base)
    table6_panelB(d, base, A)
    table6_panelC(d, base)
    ukraine_2021(d)
    table7_monte_carlo(d, base, base_ext)
    table8_kazakhstan(d)
    print(f"\nAll outputs written to {OUT.resolve()}")
