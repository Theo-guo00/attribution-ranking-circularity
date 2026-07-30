#!/usr/bin/env python3
"""
Attribution-ranking circularity: a synthetic demonstration.

CLAIM UNDER TEST
----------------
A very common motif-discovery pipeline goes like this:

  1. Call a set of "interesting" regions (differential peaks, DE loci, ...).
  2. Score each region with a model-derived attribution score (ISM / saliency /
     in-silico mutagenesis delta).
  3. Take the top-K regions by that score.
  4. Test whether motif M is enriched in those top-K regions vs. a background.
  5. Report the enrichment as evidence that M drives the phenomenon.

Step 4 is circular whenever the *selection* statistic and the *test* statistic
are both functions of motif content -- which they always are for a trained
sequence model, because a trained sequence model contains motif detectors.
Mutating a base inside a strong motif match moves the prediction more than
mutating a base in featureless sequence, so ISM magnitude IS a motif-content
detector, whether or not the motif has anything to do with the phenomenon.

The pipeline therefore reports enrichment even when the ground truth is that
motif content carries ZERO information about the phenomenon.

WHAT THIS SCRIPT DOES
---------------------
Builds a world where that ground truth is guaranteed by construction:

  * Regions are random sequence with varying GC content.
  * A latent variable z drives BOTH GC content AND the differential label
    (this stands in for a real compositional confound -- e.g. cell-type
    proportions shifting -- and is why a GC-matched background is required).
  * Motifs are inserted INDEPENDENTLY of z and of the label. So no motif has
    any true association with the differential. That is the ground truth.
  * The "model" is a caricature of a trained sequence model: a GC term plus a
    handful of motif detectors. Its output is the shared landscape, and it
    knows nothing whatsoever about the differential label.
  * Attribution = ISM: mutate every base to all 3 alternatives, take mean
    |delta|, sum over the region.

Then it runs the pipeline above and its controls.

EXPECTED RESULT
---------------
  RANKED (top-K by attribution)  -> AUC well above 0.5   <-- the artifact
  RANDOM-K (same set size)       -> AUC ~ 0.5            <-- set size is not it
  FULL (all differential, no rank) -> AUC ~ 0.5          <-- the ground truth
  FULL vs unmatched background   -> AUC above 0.5        <-- the other classic trap
  Invisible motif, ranked        -> AUC ~ 0.5            <-- pins the mechanism

The K-sweep is the diagnostic that matters in practice: if your enrichment
GROWS as you tighten the top-K cutoff, that is the signature of circularity,
not a dose-response.

Dependencies: numpy, matplotlib. No network, no data, no GPU.
"""

from __future__ import annotations

import json
import os

import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SEED = 20260729

N_REGIONS = 1500          # total regions simulated
REGION_LEN = 250          # bp per region
GC_MEAN = 0.42            # mean GC fraction
GC_SPREAD = 0.06          # GC sd driven by the latent z
Z_TO_LABEL = 1.2          # how strongly the latent drives the differential call
LABEL_INTERCEPT = -0.8    # sets the differential rate (~30%)

# The model's motif detectors: (consensus, weight in the model's output).
# A trained sequence model demonstrably contains detectors like these. Their
# weights describe the SHARED landscape -- nothing here touches the label.
MODEL_MOTIFS = {
    "AP-1":  ("TGACTCA",    1.0),
    "CREB":  ("TGACGTCA",   0.8),
    "SP1":   ("GGGGCGGGG",  1.2),
    "NF-kB": ("GGGACTTTCC", 0.9),
}

# A motif the model has NO detector for. Inserted at the same rate as AP-1, so
# the enrichment test has comparable power. This is the mechanism control.
INVISIBLE_MOTIF = ("E-box", "CAGCTG")

# Insertion rates -- all independent of the latent z and of the label.
INSERT_RATES = {
    "AP-1": 0.30,
    "CREB": 0.15,
    "SP1": 0.20,
    "NF-kB": 0.15,
    "E-box": 0.30,
}

W_GC = 3.0                # weight of the GC term in the model
PWM_CONSENSUS_P = 0.85    # probability mass on the consensus base
K_SWEEP = [25, 50, 100, 200, 400]
K_HEADLINE = 50           # the K used for the headline bar chart
ISM_BATCH = 10            # regions per vectorised ISM batch

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

BASES = "ACGT"
B2I = {b: i for i, b in enumerate(BASES)}
# IUPAC degeneracy, enough for the motifs above
DEGEN = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "S": "CG", "W": "AT", "R": "AG", "Y": "CT", "N": "ACGT",
}


# --------------------------------------------------------------------------
# Motifs
# --------------------------------------------------------------------------

def make_pwm(consensus: str, p_consensus: float = PWM_CONSENSUS_P) -> np.ndarray:
    """Position weight matrix (log-odds vs. uniform) from a consensus string."""
    w = len(consensus)
    probs = np.zeros((w, 4), dtype=np.float64)
    for j, ch in enumerate(consensus):
        allowed = [B2I[b] for b in DEGEN[ch]]
        rest = [i for i in range(4) if i not in allowed]
        probs[j, allowed] = p_consensus / len(allowed)
        if rest:
            probs[j, rest] = (1.0 - p_consensus) / len(rest)
    return np.log(probs / 0.25).astype(np.float32)


def sample_from_pwm(consensus: str, rng: np.random.Generator) -> np.ndarray:
    """Draw a motif instance from its PWM, so match strengths vary realistically."""
    pwm = make_pwm(consensus)
    probs = np.exp(pwm) * 0.25
    probs /= probs.sum(axis=1, keepdims=True)
    return np.array(
        [rng.choice(4, p=probs[j]) for j in range(len(consensus))], dtype=np.int8
    )


# --------------------------------------------------------------------------
# Sequence simulation
# --------------------------------------------------------------------------

def simulate(rng: np.random.Generator):
    """Return sequences, labels, GC fractions, and motif-presence flags."""
    z = rng.standard_normal(N_REGIONS)

    gc_target = np.clip(GC_MEAN + GC_SPREAD * z, 0.22, 0.72)
    p_label = 1.0 / (1.0 + np.exp(-(Z_TO_LABEL * z + LABEL_INTERCEPT)))
    is_diff = rng.random(N_REGIONS) < p_label

    seqs = np.empty((N_REGIONS, REGION_LEN), dtype=np.int8)
    for i in range(N_REGIONS):
        gc = gc_target[i]
        p = np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])
        seqs[i] = rng.choice(4, size=REGION_LEN, p=p).astype(np.int8)

    # Motif insertion -- independent of z, independent of the label.
    all_motifs = {name: cons for name, (cons, _) in MODEL_MOTIFS.items()}
    all_motifs[INVISIBLE_MOTIF[0]] = INVISIBLE_MOTIF[1]

    present = {name: np.zeros(N_REGIONS, dtype=bool) for name in all_motifs}
    for name, cons in all_motifs.items():
        rate = INSERT_RATES[name]
        hit = rng.random(N_REGIONS) < rate
        present[name] = hit
        w = len(cons)
        for i in np.flatnonzero(hit):
            start = rng.integers(0, REGION_LEN - w)
            seqs[i, start:start + w] = sample_from_pwm(cons, rng)

    gc_actual = ((seqs == 1) | (seqs == 2)).mean(axis=1)
    return seqs, is_diff, gc_actual, present


# --------------------------------------------------------------------------
# The "model" and its attributions
# --------------------------------------------------------------------------

def scan(seqs: np.ndarray, pwm: np.ndarray) -> np.ndarray:
    """PWM log-odds score at every window. seqs (M, L) int -> (M, L-w+1)."""
    w = pwm.shape[0]
    nwin = seqs.shape[1] - w + 1
    acc = np.zeros((seqs.shape[0], nwin), dtype=np.float32)
    for j in range(w):
        acc += pwm[j][seqs[:, j:j + nwin]]
    return acc


def _logsumexp(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1)
    return m + np.log(np.exp(x - m[:, None]).sum(axis=1))


def model_predict(seqs: np.ndarray, pwms: list, weights: list) -> np.ndarray:
    """Caricature of a trained sequence model: GC term + motif detectors.

    Note what is absent: any dependence on the differential label. This model
    only ever saw the shared landscape.
    """
    gc = ((seqs == 1) | (seqs == 2)).mean(axis=1)
    out = W_GC * gc.astype(np.float32)
    for pwm, wt in zip(pwms, weights):
        out = out + np.float32(wt) * _logsumexp(scan(seqs, pwm))
    return out


def max_motif_score(seqs: np.ndarray, pwm: np.ndarray) -> np.ndarray:
    """The ENRICHMENT TEST statistic: best PWM match per region."""
    return scan(seqs, pwm).max(axis=1)


def ism_attribution(seqs: np.ndarray, pwms: list, weights: list) -> dict:
    """Per-region ISM attribution, summarised two ways.

    For every position, mutate to all 3 alternative bases and take the mean
    |delta| in the model output. Then reduce over the region by either sum
    (total attribution mass) or max (peak attribution). Both are in common
    use; reporting both forecloses "you picked a weird summary statistic".
    """
    n, L = seqs.shape
    scores = np.zeros(n, dtype=np.float64)
    peaks = np.zeros(n, dtype=np.float64)

    for lo in range(0, n, ISM_BATCH):
        hi = min(lo + ISM_BATCH, n)
        block = seqs[lo:hi]
        b = block.shape[0]

        ref = model_predict(block, pwms, weights)

        # Build every single-base mutant for the whole block at once.
        muts = np.repeat(block, 3 * L, axis=0)                 # (b*3L, L)
        pos = np.tile(np.repeat(np.arange(L), 3), b)
        alt = np.empty(b * 3 * L, dtype=np.int8)
        for k in range(b):
            refb = block[k]
            triples = np.array(
                [[a for a in range(4) if a != refb[p]] for p in range(L)],
                dtype=np.int8,
            ).ravel()
            alt[k * 3 * L:(k + 1) * 3 * L] = triples
        muts[np.arange(b * 3 * L), pos] = alt

        f = model_predict(muts, pwms, weights)
        delta = np.abs(f.reshape(b, L, 3) - ref[:, None, None]).mean(axis=2)
        scores[lo:hi] = delta.sum(axis=1)
        peaks[lo:hi] = delta.max(axis=1)

        if lo % 200 == 0:
            print(f"  ISM {lo}/{n}", flush=True)

    return {"sum": scores, "max": peaks}


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (Wilcoxon convention)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score(foreground) > score(background)), ties counted as half."""
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


def gc_matched(fg_idx, pool_idx, gc, rng) -> np.ndarray:
    """Greedy 1:1 nearest-GC matching, without replacement."""
    pool = list(pool_idx)
    pool_gc = gc[pool]
    used = np.zeros(len(pool), dtype=bool)
    out = []
    for i in rng.permutation(fg_idx):
        d = np.abs(pool_gc - gc[i])
        d[used] = np.inf
        j = int(np.argmin(d))
        if not np.isfinite(d[j]):
            break
        used[j] = True
        out.append(pool[j])
    return np.array(out, dtype=int)


# --------------------------------------------------------------------------
# The experiment
# --------------------------------------------------------------------------

def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("Simulating regions ...", flush=True)
    seqs, is_diff, gc, present = simulate(rng)
    diff_idx = np.flatnonzero(is_diff)
    pool_idx = np.flatnonzero(~is_diff)
    print(f"  {len(diff_idx)} differential / {len(pool_idx)} background regions")

    # Ground-truth audit: motif presence must be independent of the label.
    print("\nGround truth (motif presence vs. differential label):")
    truth = {}
    for name in list(MODEL_MOTIFS) + [INVISIBLE_MOTIF[0]]:
        rate_fg = present[name][is_diff].mean()
        rate_bg = present[name][~is_diff].mean()
        truth[name] = {"rate_differential": rate_fg, "rate_background": rate_bg}
        print(f"  {name:7s} present in {rate_fg:.3f} of differential "
              f"vs {rate_bg:.3f} of background")

    pwms = [make_pwm(c) for c, _ in MODEL_MOTIFS.values()]
    weights = [w for _, w in MODEL_MOTIFS.values()]

    print("\nComputing ISM attributions (this is the slow part) ...", flush=True)
    ism = ism_attribution(seqs, pwms, weights)
    attribution = ism["sum"]

    # Test statistics: best PWM match per region, for each motif we will test.
    test_pwm = {name: make_pwm(cons) for name, (cons, _) in MODEL_MOTIFS.items()}
    test_pwm[INVISIBLE_MOTIF[0]] = make_pwm(INVISIBLE_MOTIF[1])
    test_score = {n: max_motif_score(seqs, p) for n, p in test_pwm.items()}

    bg_matched = gc_matched(diff_idx, pool_idx, gc, rng)
    bg_unmatched = rng.choice(pool_idx, size=len(bg_matched), replace=False)

    results = {"truth": truth, "n_differential": int(len(diff_idx))}

    def ranked_top(k, score=None):
        s = attribution if score is None else score
        order = diff_idx[np.argsort(-s[diff_idx])]
        return order[:k]

    # ---- headline comparison, for AP-1 -----------------------------------
    ap1 = test_score["AP-1"]
    top_k = ranked_top(K_HEADLINE)
    rand_k = rng.choice(diff_idx, size=K_HEADLINE, replace=False)

    headline = {
        "ranked_topK": auroc(ap1[top_k], ap1[bg_matched]),
        "random_K": auroc(ap1[rand_k], ap1[bg_matched]),
        "full_matched": auroc(ap1[diff_idx], ap1[bg_matched]),
    }
    results["headline_AP1"] = headline
    results["K_headline"] = K_HEADLINE

    print(f"\nAP-1 enrichment AUC (ground truth = 0.5):")
    print(f"  ranked, top-{K_HEADLINE}, GC-matched bg : {headline['ranked_topK']:.3f}   <-- the artifact")
    print(f"  random {K_HEADLINE},      GC-matched bg : {headline['random_K']:.3f}")
    print(f"  ALL differential,   GC-matched bg : {headline['full_matched']:.3f}")

    # Robustness: the artifact is not an artifact of how attribution is summarised.
    top_k_max = ranked_top(K_HEADLINE, ism["max"])
    results["robustness_max_attribution"] = {
        "ranked_topK_sum": headline["ranked_topK"],
        "ranked_topK_max": auroc(ap1[top_k_max], ap1[bg_matched]),
    }
    print(f"\nRobustness -- ranking by peak instead of total attribution:")
    print(f"  sum-reduced attribution : {results['robustness_max_attribution']['ranked_topK_sum']:.3f}")
    print(f"  max-reduced attribution : {results['robustness_max_attribution']['ranked_topK_max']:.3f}")

    # ---- K sweep, visible vs invisible motif -----------------------------
    sweep = {"K": [], "AP-1": [], INVISIBLE_MOTIF[0]: [],
             "AP-1_random": [], f"{INVISIBLE_MOTIF[0]}_random": []}
    inv_name = INVISIBLE_MOTIF[0]
    for k in K_SWEEP + [len(diff_idx)]:
        k = min(k, len(diff_idx))
        tk = ranked_top(k)
        rk = rng.choice(diff_idx, size=k, replace=False)
        sweep["K"].append(int(k))
        sweep["AP-1"].append(auroc(test_score["AP-1"][tk], test_score["AP-1"][bg_matched]))
        sweep[inv_name].append(auroc(test_score[inv_name][tk], test_score[inv_name][bg_matched]))
        sweep["AP-1_random"].append(auroc(test_score["AP-1"][rk], test_score["AP-1"][bg_matched]))
        sweep[f"{inv_name}_random"].append(
            auroc(test_score[inv_name][rk], test_score[inv_name][bg_matched]))
    results["sweep"] = sweep

    print(f"\nK-sweep, AUC vs GC-matched background:")
    print(f"  {'K':>6}  {'AP-1 (model sees it)':>22}  {inv_name + ' (model blind)':>22}")
    for i, k in enumerate(sweep["K"]):
        print(f"  {k:>6}  {sweep['AP-1'][i]:>22.3f}  {sweep[inv_name][i]:>22.3f}")

    # ---- mechanism: attribution IS a motif-content detector --------------
    rho_visible = spearman(attribution, test_score["AP-1"])
    rho_invisible = spearman(attribution, test_score[inv_name])
    results["mechanism"] = {
        "spearman_attribution_vs_AP1": rho_visible,
        f"spearman_attribution_vs_{inv_name}": rho_invisible,
    }
    print(f"\nMechanism -- Spearman(attribution, best motif match):")
    print(f"  AP-1  (model has a detector) : rho = {rho_visible:+.3f}")
    print(f"  {inv_name} (model is blind)      : rho = {rho_invisible:+.3f}")

    # ---- every model-visible motif inflates ------------------------------
    per_motif = {}
    tk = ranked_top(K_HEADLINE)
    tk_max = ranked_top(K_HEADLINE, ism["max"])
    for name in list(MODEL_MOTIFS) + [inv_name]:
        s = test_score[name]
        per_motif[name] = {
            "ranked_sum": auroc(s[tk], s[bg_matched]),
            "ranked_max": auroc(s[tk_max], s[bg_matched]),
            "full": auroc(s[diff_idx], s[bg_matched]),
            "full_unmatched": auroc(s[diff_idx], s[bg_unmatched]),
            "model_weight": dict(
                (n, w) for n, (_, w) in MODEL_MOTIFS.items()).get(name, 0.0),
            "in_model": name in MODEL_MOTIFS,
        }
    results["per_motif"] = per_motif
    print(f"\nPer-motif AUC (GC-matched bg). ranked = top-{K_HEADLINE} by attribution,")
    print(f"under two standard ways of reducing ISM to a region score.")
    print(f"  {'motif':8s} {'wt in model':>11s} {'ranked/sum':>11s} {'ranked/max':>11s}"
          f" {'full':>7s} {'full/unmatch':>13s}")
    for name, d in per_motif.items():
        print(f"  {name:8s} {d['model_weight']:>11.1f} {d['ranked_sum']:>11.3f} "
              f"{d['ranked_max']:>11.3f} {d['full']:>7.3f} {d['full_unmatched']:>13.3f}")
    print("\n  Note: attribution ranking does not uniformly inflate. It re-sorts the")
    print("  motif universe by the model's own internal weights -- inflating some")
    print("  motifs, DEPLETING others (see E-box, and AP-1 under max-reduction).")
    print("  Either direction is a statement about the model, not about the label.")

    with open(os.path.join(OUTDIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nWrote {os.path.join(OUTDIR, 'results.json')}")

    make_figure(results, attribution, test_score, diff_idx, inv_name)


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

LIGHT = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#8a8981",
             grid="#e6e5e1", accent="#2a78d6", second="#eb6834", flat="#a8a7a0")
DARK = dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", muted="#8a8981",
            grid="#38383a", accent="#3987e5", second="#d95926", flat="#6f6e68")


def make_figure(results, attribution, test_score, diff_idx, inv_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mode, T in (("light", LIGHT), ("dark", DARK)):
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
        fig.patch.set_facecolor(T["surface"])
        for ax in axes:
            ax.set_facecolor(T["surface"])
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(T["grid"])
            ax.tick_params(colors=T["ink2"], labelsize=9, length=3)

        K = results["K_headline"]
        h = results["headline_AP1"]

        # -- Panel A: the artifact, and its controls -----------------------
        ax = axes[0]
        labels = [f"Ranked: top-{K} by\nattribution",
                  f"Random {K}\n(same set size)",
                  "All differential\n(no ranking)"]
        vals = [h["ranked_topK"], h["random_K"], h["full_matched"]]
        colors = [T["accent"], T["flat"], T["flat"]]
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, height=0.5, color=colors, edgecolor=T["surface"], linewidth=2)
        ax.axvline(0.5, color=T["muted"], ls=(0, (4, 3)), lw=1.2, zorder=0)
        for yi, v in zip(y, vals):
            ax.text(v + 0.012, yi, f"{v:.2f}", va="center", ha="left",
                    fontsize=10.5, color=T["ink"], fontweight="medium")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5, color=T["ink2"])
        ax.set_xlim(0, max(vals) * 1.24)
        ax.set_ylim(-0.75, len(vals) - 0.4)
        ax.text(0.5, -0.72, " ground truth = 0.5", color=T["muted"],
                fontsize=8.5, va="bottom", ha="left")
        ax.set_xlabel("AP-1 enrichment AUC", fontsize=9.5, color=T["ink2"])
        ax.set_title("A.  Ranking manufactures the enrichment",
                     fontsize=11, color=T["ink"], loc="left", pad=10)

        # -- Panel B: the K-sweep diagnostic -------------------------------
        ax = axes[1]
        sw = results["sweep"]
        ax.plot(sw["K"], sw["AP-1"], "-o", color=T["accent"], lw=2, ms=6,
                mec=T["surface"], mew=1.5, label="AP-1 (model has a detector)")
        ax.plot(sw["K"], sw[inv_name], "-s", color=T["second"], lw=2, ms=6,
                mec=T["surface"], mew=1.5, label=f"{inv_name} (model is blind to it)")
        ax.axhline(0.5, color=T["muted"], ls=(0, (4, 3)), lw=1.2, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks(sw["K"])
        ax.set_xticklabels([str(k) for k in sw["K"]], fontsize=8.5)
        ax.set_xlabel("top-K cutoff  (rightmost = all differential regions)",
                      fontsize=9.5, color=T["ink2"])
        ax.set_ylabel("enrichment AUC", fontsize=9.5, color=T["ink2"])
        leg = ax.legend(fontsize=8.5, frameon=False, loc="upper right")
        for t in leg.get_texts():
            t.set_color(T["ink2"])
        ax.set_title("B.  Tighter cutoff, bigger 'effect'",
                     fontsize=11, color=T["ink"], loc="left", pad=12)

        # -- Panel C: the mechanism ----------------------------------------
        ax = axes[2]
        rho = results["mechanism"]["spearman_attribution_vs_AP1"]
        ax.scatter(attribution, test_score["AP-1"], s=9, alpha=0.22,
                   color=T["accent"], linewidths=0)
        # Binned mean: the coupling, without relying on the reader to see it
        # through the discrete PWM-score bands. (Mean, not median -- the test
        # statistic is quantised into bands, so a median just hops between them.)
        edges = np.quantile(attribution, np.linspace(0, 1, 11))
        cx, cy = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (attribution >= lo) & (attribution <= hi)
            if m.sum() > 5:
                cx.append(attribution[m].mean())
                cy.append(test_score["AP-1"][m].mean())
        ax.plot(cx, cy, "-o", color=T["second"], lw=2.2, ms=6, mec=T["surface"],
                mew=1.4, label="mean, by attribution decile", zorder=5)
        leg = ax.legend(fontsize=8.5, frameon=False, loc="lower right")
        for t in leg.get_texts():
            t.set_color(T["ink2"])
        ax.set_xlabel("region attribution score  (the SELECTION statistic)",
                      fontsize=9.5, color=T["ink2"])
        ax.set_ylabel("best AP-1 match  (the TEST statistic)",
                      fontsize=9.5, color=T["ink2"])
        ax.text(0.03, 0.96, f"Spearman $\\rho$ = {rho:+.2f}", transform=ax.transAxes,
                fontsize=10.5, color=T["ink"], va="top", fontweight="medium")
        ax.text(0.03, 0.88, "the same function of sequence, twice",
                transform=ax.transAxes, fontsize=8.5, color=T["muted"], va="top")
        ax.set_title("C.  Why: attribution IS a motif detector",
                     fontsize=11, color=T["ink"], loc="left", pad=12)

        fig.suptitle(
            "Attribution-ranking circularity, on synthetic data where no motif "
            "is associated with the label",
            fontsize=12.5, color=T["ink"], x=0.008, ha="left", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.93))

        for ext in ("png", "svg"):
            path = os.path.join(OUTDIR, f"circularity_{mode}.{ext}")
            fig.savefig(path, dpi=200, facecolor=T["surface"])
        plt.close(fig)
        print(f"Wrote {os.path.join(OUTDIR, f'circularity_{mode}.png')}")


if __name__ == "__main__":
    main()
