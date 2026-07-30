# Your attribution scores already know the answer you're about to find

*Draft for LessWrong. ~1400 words. Code and figures:
[github.com/USER/attribution-ranking-circularity](https://github.com/USER/attribution-ranking-circularity)*

> **Before posting:** replace the two `[repo link]` / `USER` placeholders with the
> real GitHub URL once the repo is pushed.

---

## 1. A pipeline that cannot fail

Here is a procedure used constantly in regulatory genomics, and in
interpretability more broadly:

1. Call a set of interesting regions — differential peaks, differentially
   expressed loci, whatever your phenomenon is.
2. Score each region with a model-derived attribution: in-silico mutagenesis,
   saliency, gradient×input.
3. Keep the top-K regions by that score. These are the ones "the model cares
   about."
4. Test whether motif M is enriched in the top-K relative to a background set.
5. Report the enrichment. Motif M drives your phenomenon.

I ran a version of this on a fine-tuned genomics foundation model and got a
clean, biologically sensible answer with a good AUC. Then I ran it without step
3, and the effect inverted.

The problem is that steps 2 and 4 are measuring the same thing. A trained
sequence model contains motif detectors — this is the least controversial claim
in the field; it's what the first conv layer visibly does. Which means mutating
a base inside a strong motif match moves the model's output more than mutating a
base in featureless sequence. **Attribution magnitude is therefore a
motif-content detector.** Ranking by it selects motif-rich sequence. Then step 4
asks whether the motif-rich sequence you just selected is motif-rich.

The selection statistic and the test statistic are the same function of the
input, applied twice.

## 2. Making the ground truth checkable

The argument above is easy to nod along to and easy to keep doing anyway. So
here is a world where the answer is known, and the pipeline gets it wrong.

I simulate 1500 regions of 250 bp of random sequence. A latent variable `z`
drives GC content, and `z` also drives which regions get called "differential" —
this stands in for a real compositional confound, like cell-type proportions
shifting between conditions, and it is why a GC-matched background is mandatory.

Then I insert motifs — AP-1, CREB, SP1, NF-κB, and an E-box — at fixed rates,
**independently of `z` and independently of the differential label.**

That independence is the ground truth. No motif carries any information about
the phenomenon. Every honest enrichment test should return AUC = 0.5. The audit
confirms it: AP-1 sits in 25.3% of differential regions and 28.2% of background
regions.

The "model" is a caricature: a GC term plus four motif detectors with fixed
weights. It never sees the label. It is not trained on anything. I want the
argument to rest on one premise only — *a trained sequence model contains motif
detectors* — so I put the detectors in by hand rather than hoping a small
trained net grows the ones I need.

Attribution is textbook ISM: mutate every base to all three alternatives, take
the mean |Δ| in model output, reduce over the region.

## 3. The pipeline reports a finding

Ground truth is 0.5 for all of these.

| Foreground set | AP-1 enrichment AUC |
|---|---|
| **Ranked: top-50 by attribution** | **0.674** |
| Random 50 (same set size) | 0.480 |
| All differential regions (no ranking) | 0.505 |

0.674 out of nothing. The random-50 control rules out set size — it's not that
small sets are noisy in a helpful direction. Drop the ranking and the effect
goes away.

And the artifact is dose-dependent in the direction that flatters it:

| top-K | 25 | 50 | 100 | 200 | 400 | 550 (all) |
|---|---|---|---|---|---|---|
| AP-1 (model has a detector) | 0.685 | 0.674 | 0.590 | 0.571 | 0.535 | 0.505 |
| E-box (model is blind to it) | 0.484 | 0.448 | 0.472 | 0.493 | 0.493 | 0.491 |

**This is the diagnostic I want people to take away.** The harder you rank, the
bigger the effect. In a real analysis that pattern is enormously seductive,
because it looks exactly like a dose-response — "the regions the model cares
about most are the most AP-1-rich." It is instead the signature of the selection
tightening.

The E-box row is the mechanism control. It's inserted at the same rate as AP-1,
so the test has comparable power, but the model has no detector for it. It
never moves. The inflation is exactly coextensive with what the model can see.

Same fact as a correlation: Spearman ρ between the attribution score and the
best AP-1 match is +0.256; between attribution and the best E-box match, +0.020.

## 4. The part I didn't expect

I assumed attribution ranking inflates motifs roughly uniformly. It doesn't. It
re-sorts your entire motif universe according to your model's internal weights.

| motif | weight in model | ranked (sum-reduced) | ranked (max-reduced) | no ranking |
|---|---|---|---|---|
| SP1 | 1.2 | 0.766 | **0.848** | 0.521 |
| NF-κB | 0.9 | 0.735 | 0.525 | 0.501 |
| AP-1 | 1.0 | 0.674 | 0.510 | 0.505 |
| CREB | 0.8 | 0.607 | 0.464 | 0.501 |
| E-box | 0.0 | 0.448 | 0.501 | 0.491 |

Three things fall out of this table.

**The ranked column is roughly ordered by the model's internal weights**, with
zero contribution from the label. The number you report is a readout of your
model's prior over motifs, dressed as a fact about your phenomenon.

**Your choice of reduction decides which motif wins.** Summing |Δ| over the
region spreads the artifact across all four detectors. Taking the max
concentrates it almost entirely on the single highest-weighted motif — SP1 goes
to 0.848 — and drops AP-1 back to 0.510. Both reductions are in common use.
Neither is more principled. They give you different biology.

**Circularity can deplete as well as inflate.** E-box comes out at 0.448 under
ranking; CREB at 0.464 under max-reduction. Both below chance, from a null. So a
*negative* enrichment result obtained this way is equally uninterpretable — you
cannot conclude "motif M is not involved" from a ranked test either. I think
this is underappreciated: the failure mode is usually discussed as false
positives, but it corrupts the null result too.

## 5. What to actually do

- **Run the rank-free test and report that number.** Test enrichment on all your
  called regions. If the effect only exists in the attribution-ranked subset,
  you don't have a finding. This is one line of code and it is the whole ball
  game.
- **Sweep K and plot it.** Monotone growth as K tightens is the tell.
- **Carry a blind-motif negative control** — something absent from your model's
  repertoire — and a heavily-weighted motif as a positive control for the
  artifact itself.
- **Match your background** on whatever your labels are confounded with. My
  labels were confounded with GC by construction; yours are confounded with
  something.
- **If you must rank, rank on something independent of the test.** Held-out
  effect size, replicate concordance — not a quantity your model computed from
  the same sequence you're about to scan.

## 6. What this does and does not show

It does not show that any specific published result is wrong. It shows the
pipeline cannot distinguish a real result from this artifact *without the
rank-free control* — so published results that skip that control are
uninformative on this axis, which is different from being false. Some of them
are surely real.

It also doesn't quantify the artifact in real models. My model is a caricature
with hand-set weights; the AUCs here are an existence proof, not an effect size.
Measuring this in a trained model is the obvious next step and I'd be glad if
someone else did it first.

What I'd defend: if you rank regions by a model-derived attribution score and
then test those regions for motif enrichment, your result needs the rank-free
number next to it before it means anything. Mine didn't have one for longer than
I'd like.

Code, figures, and the seeded script: **[repo link]**. Runs in three minutes on
a laptop with numpy and matplotlib.
