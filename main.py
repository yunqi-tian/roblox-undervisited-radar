"""Undervisited Radar: rank the next Roblox breakout.

Reads every ``*.in`` snapshot from MAKEFUN_INPUT_DIR (default ``/input``)
and writes one ``*.out`` answer per file into MAKEFUN_OUTPUT_DIR
(default ``/output``), same stem.

Approach (fitted on the 12 public practice snapshots):
  * Per-game features from the 14-day series: recent level (mean of the
    last 3 days), log-slope of daily visits over the last 7 / 14 days
    (relative to the week's mean slope), recent acceleration (last 3 days
    vs the 3 before), last-day jump, one-day-spike ratio, consistency,
    favourites share, session length, age, days with any visits, and how
    much of the 100k target the current daily rate would cover in 30 days.
  * Week features: platform drift (established games' daily visits in the
    last 7 days vs the 7 before) and the share of eligible games whose
    log-slope exceeds 0.05.  These classify the week (quiet / normal /
    viral / no-breakout) and interact with the game features: in a viral
    week even flat games with a decent base level and good favourites /
    session signal can take off, and brand-new launches are far more
    likely to break out than in a quiet week.
  * A logistic model (weights fitted offline on the practice snapshots,
    embedded below as data) scores each eligible game; games are ranked
    by that score.  The number of picks follows the week class: a viral
    week can hold 11-18 breakouts so we pick 10, a normal week 5, a quiet
    week 3 (with only 2-4 breakouts, a long list dilutes the DCG score),
    and a week that looks like nothing will break out gets an empty list
    (any pick scores 0 there, an empty list scores 1).

Standard library only, no network, fully deterministic.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted logistic model (data, fitted offline on the 12 practice snapshots).
# MODEL = {"bias": float, "weights": [...], "mu": [...], "sd": [...]}
# Feature order is FIXED_NAMES + EXTRA_NAMES as built by _features().
# ---------------------------------------------------------------------------
MODEL = {"bias": -6.717085, "weights": [0.510665, 0.432536, 0.763394, 0.102093, 0.748224, 0.225649, 0.400043, 0.843987, 0.472814, 0.295917, -0.862173, 0.171973, -0.443598, -0.624494, -0.082402, -0.053165, 1.096685, 0.389738, -0.38742, -0.735754, 0.018172, -0.079914, 0.34241, -0.035447, 0.015844, -0.190268, 0.766746, -0.684558, 0.364056, 0.277548, -0.53268, -0.355315, -0.61439, -0.567963, -0.370562, 0.697116, 0.316233, -0.617013, -0.643276, -0.053165, 0.389738, -0.38742, 0.550312, 0.55584, -0.397755, -0.432594, 0.278883, 0.31793, 0.415665, 0.007428, -0.132383, -0.194944, -0.700688, 0.33171, 0.433615, 0.294666, -0.196624, -0.028291, -0.017324, -0.265918, 0.475698, 0.049972, 0.033752, -0.358743, 0.050245, 0.021979, -0.092182, 0.008487], "mu": [4.712229, 4.568441, 0.0, -0.055621, 0.179148, 1.081104, 0.601462, 0.61675, 0.052467, 1.389871, 8.059432, 3.572775, 0.473953, 1.602759, 0.095484, 0.551504, 11.931613, -3.362625, 3.364013, 297.298065, 325.592258, 1.085661, 0.386237, 0.291183, 1.938896, 0.179148, 24.595563, 0.003644, 0.248077, 6.57882, 0.086782, 0.171167, 0.148109, 3.299295, 3.826625, 0.794263, 0.729191, 7.973387, 2.509384, 0.551504, -3.362625, 3.364013, 1.820145, 0.020266, 0.036545, 0.211661, 0.008526, 0.022366, 0.143656, 0.101075, 0.59534, 0.038771, 0.102085, 0.024018, 0.311651, 0.019785, 0.114928, 0.003871, 0.050323, 0.011613, 0.165154, 1.214454, 0.013354, 0.154521, 0.0, 2.435906, 0.026948, 0.286617], "sd": [1.546112, 1.663157, 0.413724, 0.204248, 0.414739, 1.931331, 1.713925, 1.856406, 0.029847, 0.774814, 1.316321, 1.581743, 0.528077, 1.1578, 0.293882, 1.728141, 4.02776, 1.618795, 1.621902, 470.449506, 647.820664, 0.160719, 0.099448, 0.065117, 0.450664, 0.028995, 14.283589, 0.004324, 0.168566, 4.450941, 0.08429, 0.362202, 0.336053, 9.667646, 10.771693, 1.740262, 1.634472, 7.858581, 3.139885, 1.728141, 1.618795, 1.621902, 0.778668, 0.012931, 0.116247, 0.68735, 0.05798, 0.147869, 0.35074, 0.301428, 1.804891, 0.119683, 0.317371, 0.159989, 0.696255, 0.139261, 0.823955, 0.062097, 0.21861, 0.107136, 0.910721, 2.208006, 0.027054, 0.833369, 0.193675, 2.597469, 0.034107, 1.264859]}

FIXED_NAMES = [
    "log_last3", "log_med3", "slope7_rel", "slope14_rel", "slope7",
    "gr", "acc", "jump", "favr", "sess", "log_visits", "log_age",
    "cv7", "spike", "new", "newbig", "nz", "log_cover", "log_needratio",
    "last3", "last1", "drift", "frac05", "frac10", "edrift", "mslope",
]

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _logslope(vals):
    """Slope of log(daily+1) against day index (least squares)."""
    n = len(vals)
    if n < 2:
        return 0.0
    xs = range(n)
    ys = [math.log(v + 1.0) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _avg_daily(games, lo, hi):
    total = 0
    count = 0
    for g in games:
        d = g.get("daily_visits") or []
        total += sum(d[lo:hi])
        count += max(0, min(hi, len(d)) - lo)
    return total / count if count else 0.0


def week_features(games):
    elig = [g for g in games if g.get("visits", 0) < 25000]
    est = [g for g in games if g.get("visits", 0) >= 25000]
    drift = _avg_daily(est, 7, 14) / max(1.0, _avg_daily(est, 0, 7))
    slopes = [_logslope((g.get("daily_visits") or [])[-7:]) for g in elig]
    mslope = sum(slopes) / len(slopes) if slopes else 0.0
    frac05 = (sum(1 for s in slopes if s > 0.05) / len(slopes)) if slopes else 0.0
    frac10 = (sum(1 for s in slopes if s > 0.10) / len(slopes)) if slopes else 0.0
    edrift = _avg_daily(elig, 7, 14) / max(1.0, _avg_daily(elig, 0, 7))
    return {
        "drift": drift, "mslope": mslope, "frac05": frac05,
        "frac10": frac10, "edrift": edrift,
    }


def game_features(g, wf):
    d = g.get("daily_visits") or []
    n = len(d)
    last3 = sum(d[-3:]) / 3.0 if n else 0.0
    last7 = sum(d[-7:]) / 7.0 if n else 0.0
    first7 = sum(d[:7]) / 7.0 if n else 0.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else first7
    last1 = float(d[-1]) if n else 0.0
    slope7 = _logslope(d[-7:])
    slope14 = _logslope(d)
    s7 = sorted(d[-7:])
    med7 = float(s7[len(s7) // 2]) if s7 else 0.0
    spike = (max(d[-7:]) / med7) if med7 > 0 else 0.0
    nz = sum(1 for v in d if v > 0)
    visits = g.get("visits", 0)
    favr = g.get("favorites", 0) / visits if visits > 0 else 0.0
    var7 = sum((v - last7) ** 2 for v in d[-7:]) / 7.0 if n else 0.0
    cv7 = math.sqrt(var7) / max(1.0, last7)
    need = (100000 - visits) / 30.0
    cover = last3 * 30.0 / max(1.0, 100000 - visits)
    acc = math.log((last3 + 1.0) / (prev3 + 1.0))
    gr = math.log((last7 + 1.0) / (first7 + 1.0))
    new = 1.0 if nz <= 3 else 0.0
    newbig = math.log1p(last1) if nz <= 3 else 0.0
    med3 = float(sorted(d[-3:])[1]) if n >= 3 else last1
    jump = math.log((last1 + 1.0) / (prev3 + 1.0))
    age = max(1, g.get("days_since_release", 1))
    return {
        "log_last3": math.log1p(last3),
        "log_med3": math.log1p(med3),
        "slope7_rel": slope7 - wf["mslope"],
        "slope14_rel": slope14 - wf["mslope"],
        "slope7": slope7,
        "gr": gr,
        "acc": acc,
        "jump": jump,
        "favr": favr,
        "sess": g.get("avg_session_min", 0.0) / 10.0,
        "log_visits": math.log(max(1, visits)),
        "log_age": math.log(age),
        "cv7": cv7,
        "spike": min(spike, 5.0),
        "new": new,
        "newbig": newbig,
        "nz": float(nz),
        "log_cover": math.log(max(cover, 1e-3)),
        "log_needratio": math.log(max(need, 1.0) / max(last3, 1.0)),
        "last3": last3,
        "last1": last1,
        "drift": wf["drift"],
        "frac05": wf["frac05"],
        "frac10": wf["frac10"],
        "edrift": wf["edrift"],
        "mslope": wf["mslope"],
    }


def _extra_features(f):
    """Interaction / nonlinear terms the linear model cannot express."""
    ll3 = f["log_last3"]
    favr = f["favr"]
    sess = f["sess"]
    s7 = f["slope7_rel"]
    acc = f["acc"]
    jump = f["jump"]
    spike = f["spike"]
    cv = f["cv7"]
    new = f["new"]
    newbig = f["newbig"]
    nz = f["nz"]
    frac05 = f["frac05"]
    drift = f["drift"]
    age1 = 1.0 if f["log_age"] < math.log(2) else 0.0
    young = 1.0 if f["log_age"] < math.log(6) else 0.0
    sust_new = 1.0 if 3 <= nz <= 6 else 0.0
    # Week-type indicators: a brand-new launch behaves very differently
    # in a viral week (often breaks out) than in a quiet one (almost
    # never), so the model gets explicit threshold interactions.
    viral = 1.0 if frac05 >= 0.48 else 0.0
    quiet = 1.0 if frac05 < 0.40 else 0.0
    return [
        ll3 ** 2, favr ** 2, ll3 * favr, ll3 * sess, favr * sess,
        s7 ** 2, max(s7, 0.0), acc ** 2, jump ** 2,
        max(jump, 0.0), max(acc, 0.0),
        spike * ll3, cv * ll3, new * newbig,
        f["log_cover"], f["log_needratio"],
        frac05 * ll3, frac05 * favr,
        new * frac05, newbig * frac05, age1 * frac05, age1, young,
        sust_new, sust_new * ll3, sust_new * frac05,
        new * drift, age1 * drift,
        max(jump, 0.0) * frac05,
        new * viral, newbig * viral, age1 * viral, new * quiet,
        age1 * quiet, jump * viral, ll3 * viral, favr * viral,
        acc * viral, s7 * viral, ll3 * quiet, favr * quiet,
        newbig * quiet,
    ]


def score_game(g, wf):
    """Logistic breakout score (higher = more likely to break out)."""
    f = game_features(g, wf)
    x = [f[name] for name in FIXED_NAMES] + _extra_features(f)
    mu = MODEL["mu"]
    sd = MODEL["sd"]
    w = MODEL["weights"]
    z = MODEL["bias"]
    for xi, mi, si, wi in zip(x, mu, sd, w):
        z += wi * (xi - mi) / si
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


# ---------------------------------------------------------------------------
# Week classification and pick count
# ---------------------------------------------------------------------------


def week_class(wf):
    if wf["drift"] < 1.0 and wf["frac05"] < 0.33:
        return "none"
    if wf["frac05"] >= 0.48:
        return "viral"
    if wf["frac05"] >= 0.40:
        return "normal"
    return "quiet"


PICKS = {"none": 0, "quiet": 3, "normal": 5, "viral": 10}


def rank_snapshot(snap):
    games = snap.get("games") or []
    wf = week_features(games)
    n_picks = PICKS[week_class(wf)]
    if n_picks == 0:
        return []
    elig = [g for g in games if g.get("visits", 0) < 25000]
    scored = [(score_game(g, wf), g["id"]) for g in elig]
    # Highest score first; id breaks ties so output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:n_picks]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
