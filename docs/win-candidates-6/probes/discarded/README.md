# The two designs measured and discarded

Kept because the reason they died is the batch's most reusable finding
([`../../BUILD.md`](../../BUILD.md) §1): **stratifying a latent can only remove that
latent's own share of the variance, so the error ratio is capped at
`1/sqrt(1 - share)`** — 3.1x even at a 90% share. Both designs reached their own cap.
The mechanism worked; the mechanism is small unless the residual can be removed
*analytically*, which is what the shipped design does and what C2 and V1 did.

The paths in these files point at the scratchpad they were written in, so they are a
record of what was run rather than scripts to re-run in place; `cap_decomposition.py`
is the one that computes the cap, and it is deterministic.

| file | design | result |
|---|---|---|
| `d1_vol_latent_asian.py`, `d1_ladder.py` | latent in the volatility, hinge on a 3-date arithmetic average so the conditional expectation is *unavailable* | ladder top 2.3x–3.0x across strikes 1.45–2.6 |
| `d2_drift_latent.py`, `d2_ladder.py` | latent in the drift, residual diffusion shrunk to make the latent decisive | ladder top 1.33x |
| `cap_decomposition.py` | the deterministic variance decomposition behind both | share 13.5% → cap 1.08x; share 89.7% → cap 3.12x |
