# Thor proving ground — lau-harmonic-analysis 0.2.1

Measured 2026-12-26 (AKST) on two boxes, `CARGO_BUILD_JOBS=2`, sequential:
ProArt (WSL, x86_64, cargo 1.93.1) and Jetson AGX Thor (aarch64, cargo 1.100.1).
Reproduce: `cargo run --example proving_ground` (deterministic, seeded/fixed inputs).

| check | ProArt | Thor |
|---|---|---|
| tests passed | 84 | 84 |
| test exit | 0 | 0 |
| clippy --all-targets -D warnings exit | 0 | 0 |
| fmt --check exit | 0 | 0 |
| cargo test wall (incl. compile/contention) | 26s | 12s |

Proving-ground example output (parity: **MATCH**):

```
ProArt: PROVING lau-harmonic-analysis parseval_err=0.000000000000 conv_sum=9.000000000 enbw=1.501466276 checksum=10501466276
Thor:   PROVING lau-harmonic-analysis parseval_err=0.000000000000 conv_sum=9.000000000 enbw=1.501466276 checksum=10501466276
```

License: MIT (manifest + LICENSE file checked). Metadata: homepage,
documentation (docs.rs), readme, keywords, categories completed 2026-12-26.
