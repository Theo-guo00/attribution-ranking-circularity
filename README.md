# Attribution-ranking circularity

**A 400-line, dependency-light demonstration that a standard motif-discovery
pipeline reports confident enrichment on data where the ground truth is that no
motif carries any information about the phenomenon.**

![The artifact and its controls](figures/circularity_light.png)

## The pipeline under test

This shape is everywhere in regulatory genomics and in interpretability work
generally:

1. Call a set of interesting regions (differential peaks, DE loci, ...).
2. Score each region with a model-derived attribution — ISM, saliency,
   gradient×input, in-silico mutagenesis delta.
3. Keep the top-K regions by that score.
4. Test whether motif M is enriched in the top-K vs. a background set.
5. Report the enrichment as evidence that M drives the phenomenon.

**Step 4 is circular whenever the selection statistic and the test statistic are
both functions of motif content** — which they always are for a trained sequence
model, because a trained sequence model contains motif detectors. Mutating a
base inside a strong motif match moves the prediction more than mutating a base
in featureless sequence. So attribution magnitude *is* a motif-content detector,
whether or not that motif has anything to do with your phenomenon.

## The construction

A world where the null is guaranteed:

| Component | Design |
|---|---|
| Regions | 1500 × 250 bp, random sequence, GC drawn from a latent `z` |
| Differential label | driven by `z` only (a compositional confound) — **never by motifs** |
| Motif insertion | independent of `z` **and** of the label. This is the ground truth. |
| The "model" | GC term + 4 motif detectors (AP-1, CREB, SP1, NF-κB), fixed weights. Never sees the label. |
| Attribution | ISM: mutate every base to all 3 alternatives, mean \|Δ\|, reduce over region |
| Enrichment test | AUC of best-PWM-match, foreground vs. GC-matched background |

The model is a caricature of a trained network, not a trained network. That is
the point: the argument needs only the premise that *a trained sequence model
contains motif detectors*, which is not in dispute. Nothing about the
differential is ever shown to it.

The audit confirms the null holds — AP-1 is present in 25.3% of differential
regions vs. 28.2% of background (if anything, slightly *depleted*).

## Results

Ground truth for every number below is **AUC = 0.5**.

| Foreground set | AP-1 enrichment AUC |
|---|---|
| **Ranked: top-50 by attribution** | **0.674**  ← the artifact |
| Random 50 (same set size) | 0.480 |
| All differential regions (no ranking) | 0.505 |

Set size is not the cause; ranking is. And the effect grows the harder you rank:

| top-K | 25 | 50 | 100 | 200 | 400 | 550 (all) |
|---|---|---|---|---|---|---|
| AP-1 (model has a detector) | 0.685 | 0.674 | 0.590 | 0.571 | 0.535 | 0.505 |
| E-box (model is blind to it) | 0.484 | 0.448 | 0.472 | 0.493 | 0.493 | 0.491 |

**This monotone growth is the diagnostic that matters in practice.** If your
enrichment gets stronger as you tighten the top-K cutoff, that is the signature
of circularity — not a dose-response.

The mechanism, stated as a correlation between the two statistics:
Spearman ρ(attribution, best AP-1 match) = **+0.256** for the motif the model
has a detector for, **+0.020** for the motif it is blind to.

## The part that complicates the simple story

Attribution ranking does **not** uniformly inflate everything. It re-sorts the
motif universe according to the model's own internal weights:

| motif | weight in model | ranked (sum-reduced) | ranked (max-reduced) | no ranking | unmatched bg |
|---|---|---|---|---|---|
| SP1 | 1.2 | 0.766 | **0.848** | 0.521 | 0.581 |
| NF-κB | 0.9 | 0.735 | 0.525 | 0.501 | 0.526 |
| AP-1 | 1.0 | 0.674 | 0.510 | 0.505 | 0.515 |
| CREB | 0.8 | 0.607 | 0.464 | 0.501 | 0.501 |
| E-box | 0.0 | 0.448 | 0.501 | 0.491 | 0.515 |

Two things worth sitting with:

- **The ranked column is roughly ordered by the model's internal weight, with
  zero input from the label.** The AUC you report is a readout of your model's
  prior over motifs.
- **The reduction you pick changes which motif wins.** Summing attribution over
  the region spreads the artifact across all four detectors; taking the max
  concentrates it almost entirely on the single highest-weighted motif (SP1,
  0.848) and *deflates* AP-1 back to 0.510. Neither choice is more principled
  than the other, and both are in common use.
- **Circularity can deplete, not just inflate.** E-box ranked = 0.448, CREB
  under max-reduction = 0.464. An enrichment test can come out *below* chance
  because of the ranking. A "not enriched" result computed this way is just as
  uninterpretable as an enriched one.

The last column is the other classic trap (unmatched background inflates a
GC-rich motif: SP1 0.521 → 0.581), included for completeness. It is a weak
effect here by construction and is not the point of this repo.

## What to do instead

1. **Run the rank-free test.** Test enrichment on *all* your called regions, not
   the attribution-ranked subset. If it dies there, you had an artifact.
   Report the rank-free number; the ranked number is not a result.
2. **Sweep K and plot it.** Monotone growth as K tightens ⇒ circularity.
3. **Include a motif your model cannot see** (absent from its detector
   repertoire) as a negative control, and a motif it weights heavily as a
   positive control for the artifact itself.
4. **Match the background** on whatever your labels are confounded with (GC,
   length, distance-to-TSS, accessibility).
5. If you must rank, the selection statistic has to be **independent of the test
   statistic** — e.g. rank by effect size measured in held-out data, not by
   anything the model computed from the sequence you are about to test.

## Running it

```bash
pip install numpy matplotlib
python3 circularity_demo.py
```

Single-threaded numpy, ~3 minutes, no GPU, no network, no data files. Fully
seeded (`SEED = 20260729`) — you get the numbers above exactly.
Writes `figures/circularity_{light,dark}.{png,svg}` and `figures/results.json`.

On a Slurm cluster, don't run it on the login node:

```bash
srun -p dev --time=00:25:00 --mem=8G python3 circularity_demo.py
```

## Limitations, stated plainly

- The model is a hand-built caricature, not a trained network. This
  demonstrates a **mechanism that must be controlled for**; it does not measure
  how large the artifact is in any specific real model.
- Single-strand scanning throughout, for speed. Strand handling does not
  interact with the phenomenon.
- **This repo does not show that any particular published result is wrong.** It
  shows that the pipeline cannot distinguish a real result from this artifact
  without the rank-free control, so published results that skip that control are
  uninformative on this axis — not false.
- The effect size depends on the model's motif weights, the insertion rate, and
  the attribution reduction. Treat the specific AUCs as an existence proof.

## License

MIT — see `LICENSE`.
