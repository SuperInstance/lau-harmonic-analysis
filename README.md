# lau-harmonic-analysis

**Discrete harmonic analysis on sampled `f64` data — DFT/FFT, Fourier series, windows, periodogram and Welch PSD, Haar wavelet, numerical Laplace and Z transforms — with every stated identity pinned by a test sweep.**

```toml
[dependencies]
lau-harmonic-analysis = "0.2.3"
```

Docs: <https://docs.rs/lau-harmonic-analysis> · MIT · MSRV 1.71 (declared, see Limitations) · dependencies: `num-complex 0.4`, `serde 1`.

## Why it exists

**Question.** Given a finite run of samples, which frequencies does it contain, how much power is at each, and do the textbook identities (Plancherel, convolution theorem, Parseval for Fourier series, Haar orthonormality) actually hold for the numbers this code produces? The crate answers that with small, readable, allocation-per-call functions whose conventions are stated exactly below and checked by sweeps in `tests/invariants.rs`.

**What it is not.**

- Not a high-performance FFT. There is no planner, no SIMD, no real-input FFT; a 65 537-point Bluestein FFT takes ~30 ms here. For throughput use `rustfft`/`realfft`.
- Not continuous-time analysis. `FourierTransform` works on sampled signals; the continuous uncertainty bound is *not* a theorem for them (see T13).
- Not a filter-design or streaming DSP library: no FIR/IIR design, no STFT, no resampling.
- Wavelets are Haar only.

**Prior art (crates.io searched 2026-12-27, one-line descriptions only, not audited):** `rustfft` 6.4.1 (high-performance FFT), `realfft` 3.5.1 (real-input FFT), `spectral-est` 0.2.1 (periodogram, Welch, Yule–Walker AR, Bartlett), `furrier-spectral` 0.3.0 (windows, Welch, STFT, coherence, Goertzel), `scirs2-signal` 0.6.7 (broad signal processing), `harmonic-analysis` 0.1.0 (similar scope by its description). This crate's niche is teaching-grade code where each convention is spelled out and tested.

## Theory

### Conventions

- **DFT:** `X[k] = Σ_{j=0}^{n-1} x[j] e^{-2πi jk/n}`, no forward scaling; inverse scales by `1/n`. Indices start at 0.
- **Bin frequency:** `freqs[k] = k·fs/nfft` for `k = 0..nfft`, *not folded*: bins above `nfft/2` are the negative frequencies `k·fs/nfft − fs`.
- **PSDs are two-sided.** Power at `+f` and `−f` is in separate bins.
- **Fourier series:** `f(t) ≈ a0/2 + Σ_{k=1}^{h} (a_k cos(2πkt/T) + b_k sin(2πkt/T))`, with `a0 = 2·mean(x)`.
- **Z-transform:** `H(z) = Σ x[n] z^{-n}`, `n ≥ 0`; DTFT is `H(e^{iω})`.
- **Windows are symmetric** (`N − 1` in the denominator), e.g. Hann `w[i] = ½(1 − cos(2πi/(N−1)))`.
- **Empty / degenerate input:** functions return an empty `Vec` or `NaN`, never panic (exact triggers in the API guide).

### Statements

Status key: **proved** = follows from an algebraic identity (sketch given), **swept** = checked by the named test over the stated range, **measured** = a numeric property observed, not guaranteed.

| # | Statement | Status / test |
|---|---|---|
| T1 | `fft(x) = dft(x)` for every length; radix-2 for powers of two, Bluestein chirp-z otherwise. Rel. error < 1e-12 (worst seen 7.2e-16, n ≤ 300). | proved; swept n = 0..=300, 1009, 1031 (`t1`) |
| T2 | `ifft(fft(x)) = x`, `idft(dft(x)) = x`. | proved; swept n = 0..=130 (`t2`) |
| T3 | Plancherel: `Σ|x|² = (1/n) Σ|X|²`. | proved; swept n = 1..=130 (`t3`) |
| T4 | `convolve_fft = convolve` (linear, length `la+lb−1`). | proved; swept 1..=12 × 1..=12 (`t4`) |
| T5 | `cross_correlate(a,b)[·] = r[k] = Σ_n a[n] b[n+k]`, ordered lags `0..lb−1`, then `−(la−1)..−1`. | proved; swept 1..=10 × 1..=10 (`t5`) |
| T6 | Fourier series from `N` samples: with `h = ⌊N/2⌋` harmonics the series interpolates the samples exactly. Odd `N`: `parseval_power = time_domain_power`. Even `N`: they differ by exactly `a_{N/2}²/2`, and `b_{N/2} = 0`. Harmonics `> N/2` are NaN. | proved; swept N = 2..=40 (`t6`) |
| T7 | Periodogram: `Σ psd · fs/nfft = mean(x²)`. | proved; swept n = 1..=100, fs ∈ {1, 7.5, 44100} (`t7`) |
| T8 | Welch: `Σ psd · fs/nfft = mean over segments of Σ(xw)²/Σw²`. Segment length 2 gives all-NaN (Hann(2) = [0, 0]). | proved; swept L = 3..=40, overlap ∈ {0, L/2, L−1} (`t8`) |
| T9 | Haar is orthonormal: `Σx² = Σ details² + approx_coarsest²`; `haar_idwt` inverts `haar_dwt`; `multiresolution` parts sum to `x`; `denoise(x, 0) = x`. | proved; swept n = 2¹..=2¹⁰ (`t9`) |
| T10 | Hann/Hamming/Blackman are symmetric, end values 0 / 0.08 / 0, centre 1 for odd N. Symmetric Hann ENBW = `1.5·N/(N−1)` exactly for N ≥ 4. Rectangular ENBW = 1. | proved; swept N = 2..=257 (`t10`) |
| T11 | `dtft(x, 2πk/N) = dft(x)[k]`; `zeros(x)` are roots of `P(z) = z^{N−1}H(z)`; a pure delay of `d` samples has group delay `d`. | proved; swept N = 1..=40 / 2..=25, d = 0..8 (`t11`) |
| T12 | Trapezoid Laplace matches `1/(s+a)` to 1e-5 (`t_max = 40`, 40 000 steps). Fixed Talbot (24 terms) matches `e^{−t}`, `sin t`, `cos t`, `t` to 1e-9 for t ∈ {0.5, 1, 2, 5}. | measured on grid (`t12`) |
| T13 | `uncertainty` is a *measurement*: an impulse gives `Δt = 0` (product 0 < 1/(4π)); a well-sampled Gaussian gives 1/(4π) to 1e-6. | swept examples (`t13`) |
| T14 | A pure on-bin cosine at bin k (64 samples) gives exactly one peak, at k, for k = 1..=32 (including Nyquist). | swept (`t14`) |
| T15 | `autocorrelation`: `r[0] = 1`, `|r[k]| ≤ 1`. | proved (Cauchy–Schwarz); swept n = 2..=80 (`t15`) |

**Proof sketches.**
T1: Bluestein uses `jk = (j² + k² − (k−j)²)/2`, turning the DFT into a linear convolution with the chirp `e^{iπk²/n}`, done exactly by zero-padded radix-2 FFTs of size ≥ `2n−1`; the chirp angle is reduced mod `2n` before conversion to `f64`.
T6: on `N` equispaced points the functions `cos(2πkj/N)`, `sin(2πkj/N)`, `0 ≤ k ≤ N/2`, are orthogonal with squared norm `N/2`, except `k = 0` and `k = N/2` (norm `N`; the sine vanishes). So the Nyquist coefficient is `(1/N)Σx(−1)^j` (halved), and its cosine has mean square 1 on the samples but ½ in `parseval_power`, which is the continuous power of the trigonometric polynomial.
T10: for Hann with `M = N−1`, `Σw = M/2` and `Σw² = 3M/8` when `M ≥ 3`, so `ENBW = N(3M/8)/(M/2)² = 1.5N/M`.

**Heuristics (labelled; no theorem behind them).** `SignalAnalysis::analyze`: peaks are local maxima above 5 % of the largest PSD bin; `periodicity_score = Σ peak PSD / Σ one-sided PSD`, capped at 1; `period = round(fs/f)`; `phase` is `arg X[bin]` of the zero-padded FFT. `group_delay` is a central difference. `synthetic_behavior`'s "noise" is a deterministic rotation sequence, not random.

## Worked examples

Every block below is compiled and run by `cargo test --doc`.

**DFT of `[1, 2, 3, 4]`** — by hand `X = [10, −2+2i, −2, −2−2i]`; a length-3 input takes the Bluestein path and still matches.

```rust
use lau_harmonic_analysis::Dft;
use num_complex::Complex64 as C;
let x: Vec<C> = [1.0, 2.0, 3.0, 4.0].iter().map(|&v| C::new(v, 0.0)).collect();
let want = [C::new(10.0, 0.0), C::new(-2.0, 2.0), C::new(-2.0, 0.0), C::new(-2.0, -2.0)];
for (got, w) in Dft::fft(&x).iter().zip(want) { assert!((got - w).norm() < 1e-12); }
let y: Vec<C> = [1.0, 2.0, 3.0].iter().map(|&v| C::new(v, 0.0)).collect();
for (p, q) in Dft::fft(&y).iter().zip(Dft::dft(&y)) { assert!((p - q).norm() < 1e-12); }
```

**Convolution and correlation** — `[1,2,3] * [0.5,1] = [0.5, 2, 3.5, 3]`. Correlation of `a = [1,2]`, `b = [3,4,5]`: lag 0 `1·3+2·4 = 11`, lag 1 `1·4+2·5 = 14`, lag 2 `1·5 = 5`, lag −1 `2·3 = 6`.

```rust
use lau_harmonic_analysis::FourierTransform as F;
let c = F::convolve_fft(&[1.0, 2.0, 3.0], &[0.5, 1.0]);
for (g, w) in c.iter().zip([0.5, 2.0, 3.5, 3.0]) { assert!((g - w).abs() < 1e-12); }
let r = F::cross_correlate(&[1.0, 2.0], &[3.0, 4.0, 5.0]);
for (g, w) in r.iter().zip([11.0, 14.0, 5.0, 6.0]) { assert!((g - w).abs() < 1e-12); }
```

**Fourier series and the Nyquist term** — the square wave `[1, 1, −1, −1]` has `a1 = ½(1 + 1) = 1`, `b1 = ½(1 + 1) = 1`, `a2 = ¼(1 − 1 − 1 + 1) = 0`; Parseval holds (`½(1+1) = 1 = mean x²`). The alternating `[1, −1, 1, −1]` lives entirely at Nyquist: `a2 = 1`, and Parseval is off by `a2²/2 = 0.5` (T6).

```rust
use lau_harmonic_analysis::FourierSeries;
let sq = FourierSeries::from_samples(&[1.0, 1.0, -1.0, -1.0], 1.0, 2);
assert!((sq.a_coeffs[0] - 1.0).abs() < 1e-12 && (sq.b_coeffs[0] - 1.0).abs() < 1e-12);
assert!(sq.a_coeffs[1].abs() < 1e-12);
assert!(sq.verify_parseval(&[1.0, 1.0, -1.0, -1.0]) < 1e-12);
let alt = FourierSeries::from_samples(&[1.0, -1.0, 1.0, -1.0], 1.0, 2);
assert!((alt.a_coeffs[1] - 1.0).abs() < 1e-12);
assert!((alt.verify_parseval(&[1.0, -1.0, 1.0, -1.0]) - 0.5).abs() < 1e-12);
```

**Windows** — `hann(5) = [0, ½, 1, ½, 0]`, so ENBW `= 5·(¼+1+¼)/2² = 1.875 = 1.5·5/4`.

```rust
use lau_harmonic_analysis::Windowing as W;
let w = W::hann(5);
for (g, e) in w.iter().zip([0.0, 0.5, 1.0, 0.5, 0.0]) { assert!((g - e).abs() < 1e-12); }
assert!((W::enbw(&w) - 1.875).abs() < 1e-12);
assert!((W::scalloping_loss(&W::rectangular(1024)) - 0.636620).abs() < 1e-6); // ≈ 2/π, i.e. −3.92 dB
```

Measured for N = 1024 (symmetric): coherent gain / ENBW / scalloping ratio — Hann 0.4995 / 1.5015 / 0.8491, Hamming 0.5396 / 1.3638 / 0.8176, Blackman 0.4196 / 1.7284 / 0.8814.

**Periodogram of an on-bin tone** — `cos(2π·8i/64)`, fs = 64: `X[8] = X[56] = 32`, so `psd = 32²/(64·64) = 0.25` in each, mean square `0.25·2·(64/64) = 0.5`.

```rust
use lau_harmonic_analysis::SpectralEstimation as S;
let x: Vec<f64> = (0..64).map(|i| (2.0 * std::f64::consts::PI * 8.0 * i as f64 / 64.0).cos()).collect();
let (f, p) = S::periodogram(&x, 64.0);
assert!((p[8] - 0.25).abs() < 1e-12 && (p[56] - 0.25).abs() < 1e-12);
assert_eq!(S::find_peaks(&f, &p, 0.1), vec![(8.0, p[8])]);
assert!((S::spectral_centroid(&f, &p) - 8.0).abs() < 1e-9);
assert!((S::band_power(&f, &p, 0.0, 32.0) - 0.25).abs() < 1e-12); // one-sided band: half of 0.5
```

**Haar** — `[4,6,8,10,2,4,6,8]`: level-1 details all `−2/√2 = −√2`, level-2 approximations `[14, 10]`, details `[−4, −4]`; level-3 detail `4/√2`. Energies `[8, 32, 8]` plus coarsest approximation `(24/√2)² = 288` give `Σx² = 336`.

```rust
use lau_harmonic_analysis::Wavelet;
let x = [4.0, 6.0, 8.0, 10.0, 2.0, 4.0, 6.0, 8.0];
let e = Wavelet::wavelet_energy(&x);
for (g, w) in e.iter().zip([8.0, 32.0, 8.0]) { assert!((g - w).abs() < 1e-12); }
let lv = Wavelet::haar_dwt(&x);
assert!((lv[1].0[0] - 14.0).abs() < 1e-12 && (lv[2].0[0].powi(2) - 288.0).abs() < 1e-9);
```

**Z-transform** — `H(z) = 1 − 3z⁻¹ + 2z⁻²` → `z² − 3z + 2 = (z−1)(z−2)`. `H(e^{iπ/2})` for `[1, 1]` is `1 − i`; its group delay is ½ sample.

```rust
use lau_harmonic_analysis::ZTransform as Z;
let mut r: Vec<f64> = Z::zeros(&[1.0, -3.0, 2.0]).iter().map(|c| c.re).collect();
r.sort_by(f64::total_cmp);
assert!((r[0] - 1.0).abs() < 1e-12 && (r[1] - 2.0).abs() < 1e-12);
let h = Z::dtft(&[1.0, 1.0], std::f64::consts::FRAC_PI_2);
assert!((h.re - 1.0).abs() < 1e-12 && (h.im + 1.0).abs() < 1e-12);
assert!((Z::group_delay(&[1.0, 1.0], 0.3, 1e-4) - 0.5).abs() < 1e-6);
```

**Laplace** — trapezoid `L{e^{−2t}}(3)` with `t_max = 20`, 10 000 steps gives 0.2000017 (exact 0.2; the excess is the trapezoid's `O(h²)` error). Talbot inverts `1/(s+1)` at t = 1 to `e^{−1}` within 1e-11.

```rust
use lau_harmonic_analysis::LaplaceTransform as L;
use num_complex::Complex64;
let fwd = L::transform(|t| (-2.0 * t).exp(), Complex64::new(3.0, 0.0), 20.0, 10_000);
assert!((fwd.re - 0.2).abs() < 2e-6);
assert!((L::inverse_transform(|s| L::exponential(s, 1.0), 1.0, 16) - (-1.0f64).exp()).abs() < 1e-11);
```

**Periodicity heuristic** — measured: `synthetic_behavior(512, 32, 0.1)` at fs = 1 gives dominant period 32, one pattern, score 0.9934.

```rust
use lau_harmonic_analysis::SignalAnalysis;
let s = SignalAnalysis::synthetic_behavior(512, 32, 0.1);
let a = SignalAnalysis::analyze(&s, 1.0);
assert_eq!(a.dominant_period, Some(32));
assert!(a.periodicity_score > 0.99);
let acf = SignalAnalysis::autocorrelation(&s);
assert_eq!(SignalAnalysis::detect_period_autocorrelation(&acf, 0.5), Some(32));
```

### Measured cost

Command `cargo run --release --example timings`; device ProArt, WSL2 x86_64, rustc 1.93.1; 2026-12-27; single run each (expect ±30 %). Input `sin(0.37 j)`.

| Operation | Time |
|---|---|
| `dft`, n = 1024 | 15.0 ms |
| `fft`, n = 1024 / 4096 (radix-2) | 35 µs / 90 µs |
| `fft`, n = 4095 (Bluestein) | 0.77 ms |
| `fft`, n = 65 536 (radix-2) / 65 537 (Bluestein) | 1.84 ms / 30.2 ms |
| `welch`, n = 65 536, seg 1024, overlap 512 | 2.13 ms |
| `zeros`, degree 63 | 0.60 ms |
| `analyze`, n = 4096 | 0.25 ms |

## API guide

All items are associated functions on unit structs (`Serialize`/`Deserialize`, no state). `Complex64` is `num_complex::Complex64` (0.4). n = input length.

**`Dft`** — `dft(&[Complex64]) -> Vec<Complex64>` O(n²); `idft` O(n²); `fft(&[Complex64]) -> Vec<Complex64>` O(n log n), Bluestein uses three radix-2 FFTs of size `(2n−1).next_power_of_two()`; `ifft`; `power_spectrum(&[Complex64]) -> Vec<f64>` = `|fft|²`; `frequency_bins(n: usize, fs: f64) -> Vec<f64>` (empty if `n > 2²⁴`); `is_power_of_2(usize) -> bool` (false for 0); `zero_pad_to_power_of_2(&[Complex64]) -> Vec<Complex64>` (empty stays empty). Empty input → empty output everywhere.

**`FourierSeries { a0, a_coeffs, b_coeffs, period }`** — `from_samples(samples: &[f64], period: f64, n_harmonics: usize) -> Self` O(n·h): `a0 = NaN`, empty coefficient vectors if samples are empty, `period` is not finite and positive, or `n_harmonics > 2²⁰`; harmonics above n/2 are NaN. `evaluate(&self, t: f64) -> f64`; `mse(&self, &[f64]) -> f64` (NaN if empty); `parseval_power(&self) -> f64`; `time_domain_power(&[f64]) -> f64` (NaN if empty); `verify_parseval(&self, &[f64]) -> f64` (see T6).

**`FourierTransform`** — `convolve(&[f64], &[f64]) -> Vec<f64>` O(la·lb); `convolve_fft` O(N log N), N = next power of two ≥ la+lb−1; `cross_correlate(&[f64], &[f64]) -> Vec<f64>` (layout T5); all three empty if either input is empty. `plancherel(&[Complex64]) -> (f64, f64)` (`(0, NaN)` if empty); `verify_plancherel(&[Complex64]) -> f64` (NaN if empty); `uncertainty(&[Complex64], sample_rate: f64) -> (f64, f64, f64)` — NaN triple for zero/NaN energy or `sample_rate` ≤ 0 / NaN.

**`Windowing`** — `hann`, `hamming`, `blackman(n: usize) -> Vec<f64>`, `gaussian(n: usize, sigma: f64)` (`sigma` relative to the half-length; all-NaN if `sigma ≤ 0` or NaN), `rectangular(n)`: `n = 0` → empty, `n = 1` → `[1.0]`, `n > 2²⁴` → empty. `apply(&[f64], &[f64]) -> Vec<f64>` truncates to the shorter. `coherent_gain`, `enbw`, `scalloping_loss(&[f64]) -> f64`: all NaN for an empty window; `enbw` and `scalloping_loss` also NaN for an all-zero window (e.g. `hann(2)`); `scalloping_loss` is an amplitude ratio, not dB.

**`SpectralEstimation`** — `periodogram(&[f64], sample_rate: f64) -> (Vec<f64>, Vec<f64>)` and `welch(&[f64], sample_rate: f64, segment_length: usize, overlap: usize)`: empty pair for sample rate not finite and positive; Welch also empty if `segment_length` is 0 or exceeds the signal, or `overlap ≥ segment_length`. `find_peaks(freqs, psd, min_peak_height: f64) -> Vec<(f64, f64)>` (empty if lengths differ); `band_power(freqs, psd, f_low, f_high) -> f64`; `spectral_centroid`, `spectral_bandwidth(freqs, psd) -> f64` (NaN for zero power).

**`Wavelet`** — `haar_wavelet(t: f64) -> f64`, `haar_scaling(t: f64) -> f64`; `haar_dwt(&[f64]) -> Vec<(Vec<f64>, Vec<f64>)>` O(n), finest level first, empty unless n is a power of two ≥ 2; `haar_idwt(approx: &[f64], details: &[Vec<f64>]) -> Vec<f64>` (empty on length mismatch); `multiresolution(&[f64]) -> Vec<Vec<f64>>` (details finest first, then approximation); `wavelet_energy(&[f64]) -> Vec<f64>`; `denoise(&[f64], threshold: f64) -> Vec<f64>` soft-thresholds details only; empty for non-power-of-two lengths (length 1 is returned as is) or a negative/NaN threshold.

**`LaplaceTransform`** — `transform<F: Fn(f64) -> f64>(f, s: Complex64, t_max: f64, n_steps: usize) -> Complex64` (n_steps + 1 calls; NaN for `n_steps = 0` or `> 10⁸`); `inverse_transform<F: Fn(Complex64) -> Complex64>(f_laplace, t: f64, n_terms: usize) -> f64` (`n_terms` clamped to 8..=24 calls; NaN for `t` ≤ 0 or not finite). Closed forms `unit_step`, `exponential(s, a)`, `cosine(s, ω)`, `sine(s, ω)`, `second_order_system(s, k, ζ, ωₙ) -> Complex64` return inf/NaN at a pole.

**`ZTransform`** — `transform(&[f64], z: Complex64) -> Complex64` (inf/NaN at `z = 0`); `dtft(&[f64], omega: f64)`; `frequency_response`, `magnitude_response_db` (−∞ at an exact zero), `phase_response(&[f64], &[f64]) -> Vec<_>` O(n·F); `zeros(&[f64]) -> Vec<Complex64>` Aberth, ≤ 2000 sweeps of O(d²), all-NaN if not converged or degree > 500; `first_order_transfer(z, b0, b1, a1) -> Complex64`; `group_delay(&[f64], omega, d_omega) -> f64` (NaN for `d_omega = 0`).

**`SignalAnalysis`** — `analyze(&[f64], sample_rate: f64) -> signal_analysis::BehaviorAnalysis` (score NaN for empty, non-finite samples, or bad rate); `autocorrelation(&[f64]) -> Vec<f64>` O(n²), biased, all-NaN for constant input; `detect_period_autocorrelation(&[f64], threshold: f64) -> Option<usize>` (first local max at lag ≥ 2 above threshold); `synthetic_behavior(n, period, noise_level) -> Vec<f64>` (`period = 0` → NaN samples, n capped at 2²⁴).

Failure is signalled by the NaN / empty results listed above, not by panics; library code contains no `unwrap`/`expect`.

## Limitations

- Allocation per call; no plan reuse. Bluestein lengths cost roughly 8–16× the neighbouring power of two (table above).
- All PSDs are two-sided and unfolded; `band_power` over `[0, fs/2]` sees about half the power.
- `periodogram` zero-pads to a power of two, so off-bin tones leak and bins are interpolated, not independent.
- Fixed Talbot fails when `ω·t` is large: with 16 terms, `cos t` at t = 10 is off by 6.6; `sin 20t` at t = 1 is off by 0.91 even with 24 terms. Delays (`e^{−sτ}`) are also wrong. Nothing detects this.
- Trapezoid Laplace truncates at `t_max`; growing or slowly decaying `f(t)e^{−st}` gives a wrong value silently.
- `zeros` gives up (NaN) above degree 500 or after 2000 sweeps; clustered roots lose accuracy.
- `ZTransform::transform` uses `powi(−(n as i32))`; signals longer than `i32::MAX` are not supported.
- Hann of length 2 is all zeros (symmetric convention), so Welch with `segment_length = 2` returns NaN.
- MSRV 1.71 is the highest `rust-version` declared by the locked dependencies (`syn`, `proc-macro2`, `serde_derive`); it was not built with a 1.71 toolchain.

## Interconnections

Inside the crate: `SpectralEstimation::welch` = `Windowing::hann` + `Dft::fft`; `periodogram` = `Dft::zero_pad_to_power_of_2` + `fft`; `FourierTransform::{convolve_fft, cross_correlate, plancherel, uncertainty}` all use `Dft::fft`/`ifft`; `SignalAnalysis::analyze` = `periodogram` + `find_peaks` + `spectral_centroid` + `Wavelet::wavelet_energy`. `ZTransform::dtft` at `2πk/N` equals `Dft::dft` bin k (T11). Sibling crates by the same author: `lau-information-geometry`, `lau-free-probability-agents`, `heat-spectral`.

## Not this? Look next

- **Need FFT speed** (large or repeated transforms): `rustfft`, because it plans once and uses SIMD; its output `Vec<Complex<f64>>` is the same `num_complex` 0.4 type this crate takes.
- **Real-valued input only, half the work**: `realfft`, because it computes only the non-negative half spectrum.
- **Parametric spectra (AR / Yule–Walker)**: `spectral-est`, because this crate has only non-parametric estimators.
- **STFT, coherence, Goertzel**: `furrier-spectral`, because none of those are here.

## Goes with

Recipe: `rustfft` → this → `serde_json`.
`rustfft::FftPlanner::<f64>::new().plan_fft_forward(n).process(&mut buf)` on a `Vec<num_complex::Complex<f64>>` (= `Complex64`) → `FourierTransform::plancherel(&buf_time)` to check energy, or `Dft::ifft(&buf)` to invert → `SignalAnalysis::analyze(&samples, fs)` returns `BehaviorAnalysis`, which derives `Serialize`, so `serde_json::to_string(&analysis)` stores the result.

## Help improve / expand

Each item is small and self-contained; "done" is a command and its expected output.

1. **Periodic Hann.** Add `Windowing::hann_periodic(n)` (`N` in the denominator). Invariant: ENBW is exactly 1.5 for n ≥ 2. Done: `cargo test --test invariants` shows `16 passed`.
2. **Horner Z-transform.** Replace `z.powi(-(n as i32))` in `ZTransform::transform` (`src/ztransform.rs`) with Horner in `z⁻¹`. Done: `cargo test --test invariants t11` → `1 passed`, plus a new test at `z = 2` for n = 64.
3. **One-sided PSD helper.** `SpectralEstimation::one_sided(freqs, psd)` folding bins `1..nfft/2` (doubling, Nyquist once). Invariant: one-sided sum equals two-sided sum. Done: new sweep test passes.
4. **Blackman ENBW closed form.** Derive and pin it like T10 in `tests/invariants.rs`. Done: `cargo test --test invariants t10` → `1 passed`.

## References

- J. W. Cooley, J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series", *Math. Comp.*, 1965.
- L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier transform", *IEEE Trans. Audio Electroacoust.*, 1970.
- P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra", *IEEE Trans. Audio Electroacoust.*, 1967.
- F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform", *Proc. IEEE*, 1978.
- J. Abate, P. P. Valkó, "Multi-precision Laplace transform inversion", *Int. J. Numer. Meth. Eng.*, 2004.
- O. Aberth, "Iteration methods for finding all zeros of a polynomial simultaneously", *Math. Comp.*, 1973.
- A. Haar, "Zur Theorie der orthogonalen Funktionensysteme", *Math. Ann.*, 1910.
- D. L. Donoho, "De-noising by soft-thresholding", *IEEE Trans. Inf. Theory*, 1995.
- A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., 2010.

## License

MIT
