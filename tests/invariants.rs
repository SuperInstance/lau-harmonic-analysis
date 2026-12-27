//! Invariant sweeps pinning each statement in the README "Theory" section.
//! Ranges are named in each test; tolerances are relative where it matters.
use lau_harmonic_analysis::*;
use num_complex::Complex64;
use std::f64::consts::PI;

/// Deterministic values in [-1, 1) (xorshift), so the sweeps are reproducible.
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (seed + n as u64);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2000) as f64 / 1000.0 - 1.0
        })
        .collect()
}

fn cnoise(n: usize, seed: u64) -> Vec<Complex64> {
    noise(n, seed)
        .into_iter()
        .zip(noise(n, seed + 1000))
        .map(|(a, b)| Complex64::new(a, b))
        .collect()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

// T1: fft equals the O(n^2) definition at every length 0..=300 and two primes.
#[test]
fn t1_fft_equals_dft_all_lengths() {
    for n in (0..=300).chain([1009, 1031]) {
        let x = cnoise(n, 1);
        let (a, b) = (Dft::dft(&x), Dft::fft(&x));
        assert_eq!(a.len(), n);
        assert_eq!(b.len(), n);
        let scale: f64 = x.iter().map(|c| c.norm()).sum::<f64>().max(1.0);
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).norm() / scale < 1e-12, "n={n}");
        }
    }
}

// T2: ifft(fft(x)) = x and idft(dft(x)) = x, lengths 0..=130.
#[test]
fn t2_inverse_round_trip() {
    for n in 0..=130 {
        let x = cnoise(n, 2);
        let y = Dft::ifft(&Dft::fft(&x));
        let z = Dft::idft(&Dft::dft(&x));
        for i in 0..n {
            assert!((x[i] - y[i]).norm() < 1e-12, "fft n={n}");
            assert!((x[i] - z[i]).norm() < 1e-12, "dft n={n}");
        }
    }
}

// T3: discrete Plancherel sum|x|^2 = (1/n) sum|X|^2, lengths 1..=130; empty -> NaN.
#[test]
fn t3_plancherel() {
    for n in 1..=130 {
        let (t, f) = FourierTransform::plancherel(&cnoise(n, 3));
        assert!(close(t, f, 1e-12), "n={n}: {t} vs {f}");
    }
    assert!(FourierTransform::verify_plancherel(&[]).is_nan());
}

// T4: convolve_fft equals direct convolution, lengths 1..=12 x 1..=12.
#[test]
fn t4_convolution_theorem() {
    for la in 1..=12 {
        for lb in 1..=12 {
            let (a, b) = (noise(la, 4), noise(lb, 5));
            let d = FourierTransform::convolve(&a, &b);
            let f = FourierTransform::convolve_fft(&a, &b);
            assert_eq!(d.len(), la + lb - 1);
            assert_eq!(f.len(), d.len());
            for (p, q) in d.iter().zip(&f) {
                assert!((p - q).abs() < 1e-12, "{la}x{lb}");
            }
        }
    }
    assert!(FourierTransform::convolve_fft(&[], &[1.0]).is_empty());
}

// T5: cross_correlate layout: lags 0..len(b)-1 then -(len(a)-1)..-1,
// r[k] = sum_n a[n] b[n+k]; lengths 1..=10 x 1..=10.
#[test]
fn t5_cross_correlation_layout() {
    for la in 1..=10usize {
        for lb in 1..=10usize {
            let (a, b) = (noise(la, 6), noise(lb, 7));
            let r = FourierTransform::cross_correlate(&a, &b);
            assert_eq!(r.len(), la + lb - 1);
            let lags = (0..lb as i64).chain(-(la as i64 - 1)..0);
            for (got, k) in r.iter().zip(lags) {
                let want: f64 = (0..la as i64)
                    .filter(|&n| n + k >= 0 && n + k < lb as i64)
                    .map(|n| a[n as usize] * b[(n + k) as usize])
                    .sum();
                assert!((got - want).abs() < 1e-12, "{la}x{lb} lag {k}");
            }
        }
    }
}

// T6: Fourier series from N samples. N odd with (N-1)/2 harmonics: exact
// interpolation and exact Parseval. N even with N/2 harmonics: exact
// interpolation, Parseval off by exactly a_{N/2}^2 / 2, b_{N/2} = 0.
// Harmonics above N/2 are NaN. N in 2..=40.
#[test]
fn t6_fourier_series_parseval_and_nyquist() {
    for n in 2..=40usize {
        let x = noise(n, 8);
        let h = n / 2;
        let fs = FourierSeries::from_samples(&x, 2.5, h);
        assert!(fs.mse(&x) < 1e-24, "n={n}");
        let diff = fs.verify_parseval(&x);
        if n % 2 == 1 {
            assert!(diff < 1e-12, "odd n={n}: {diff}");
        } else {
            let a = fs.a_coeffs[h - 1];
            assert_eq!(fs.b_coeffs[h - 1], 0.0);
            // parseval_power counts a^2/2, the samples carry a^2.
            let signed = fs.parseval_power() - FourierSeries::time_domain_power(&x);
            assert!((signed + a * a / 2.0).abs() < 1e-12, "even n={n}");
        }
        let over = FourierSeries::from_samples(&x, 1.0, h + 1);
        assert!(over.a_coeffs[h].is_nan() && over.b_coeffs[h].is_nan());
    }
    assert!(FourierSeries::from_samples(&[], 1.0, 3).a0.is_nan());
    assert!(FourierSeries::from_samples(&[1.0], 0.0, 0).a0.is_nan());
}

// T7: periodogram Parseval: sum(psd) * fs / nfft = mean square, n 1..=100,
// fs in {1, 7.5, 44100}. Bad sample rates give empty output (0.2.3 fix).
#[test]
fn t7_periodogram_parseval_and_bad_rates() {
    for n in 1..=100 {
        let x = noise(n, 9);
        let ms = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
        for fs in [1.0, 7.5, 44100.0] {
            let (f, p) = SpectralEstimation::periodogram(&x, fs);
            assert_eq!(f.len(), n.next_power_of_two());
            let total = p.iter().sum::<f64>() * fs / f.len() as f64;
            assert!(close(total, ms, 1e-12), "n={n} fs={fs}");
        }
    }
    for fs in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (f, p) = SpectralEstimation::periodogram(&[1.0, 2.0, 3.0], fs);
        assert!(f.is_empty() && p.is_empty(), "fs={fs}");
        let (f, p) = SpectralEstimation::welch(&[1.0; 16], fs, 8, 4);
        assert!(f.is_empty() && p.is_empty(), "welch fs={fs}");
    }
}

// T8: Welch normalisation: sum(psd) * fs / nfft = mean over segments of
// sum (x w)^2 / sum w^2. Segment lengths 3..=40, overlaps 0, L/2, L-1.
// Segment length 2 has an all-zero Hann window: every PSD value is NaN.
#[test]
fn t8_welch_normalisation() {
    let x = noise(200, 10);
    let (_, p2) = SpectralEstimation::welch(&x, 3.0, 2, 0);
    assert!(p2.iter().all(|v| v.is_nan()));
    for seg in 3..=40usize {
        for ov in [0, seg / 2, seg - 1] {
            let (f, p) = SpectralEstimation::welch(&x, 3.0, seg, ov);
            let nfft = seg.next_power_of_two();
            assert_eq!(f.len(), nfft);
            let w = Windowing::hann(seg);
            let w2: f64 = w.iter().map(|v| v * v).sum();
            let step = seg - ov;
            let k = (x.len() - seg) / step + 1;
            let want = (0..k)
                .map(|s| {
                    x[s * step..s * step + seg]
                        .iter()
                        .zip(&w)
                        .map(|(a, b)| (a * b) * (a * b))
                        .sum::<f64>()
                        / w2
                })
                .sum::<f64>()
                / k as f64;
            let got = p.iter().sum::<f64>() * 3.0 / nfft as f64;
            assert!(close(got, want, 1e-12), "seg={seg} ov={ov}");
        }
    }
}

// T9: Haar is orthonormal: energy split exactly into details + coarsest
// approximation; idwt inverts dwt; multiresolution parts sum to the signal;
// denoise with threshold 0 is the identity. Lengths 2^1..=2^10.
#[test]
fn t9_haar_orthonormal() {
    for p in 1..=10 {
        let n = 1usize << p;
        let x = noise(n, 11);
        let levels = Wavelet::haar_dwt(&x);
        assert_eq!(levels.len(), p);
        let energy: f64 = x.iter().map(|v| v * v).sum();
        let detail: f64 = Wavelet::wavelet_energy(&x).iter().sum();
        let coarse = levels[p - 1].0[0].powi(2);
        assert!(close(energy, detail + coarse, 1e-12), "n={n}");
        let details: Vec<Vec<f64>> = levels.iter().map(|(_, d)| d.clone()).collect();
        let back = Wavelet::haar_idwt(&levels[p - 1].0, &details);
        let parts = Wavelet::multiresolution(&x);
        let same = Wavelet::denoise(&x, 0.0);
        for i in 0..n {
            assert!((back[i] - x[i]).abs() < 1e-12);
            let sum: f64 = parts.iter().map(|q| q[i]).sum();
            assert!((sum - x[i]).abs() < 1e-12);
            assert!((same[i] - x[i]).abs() < 1e-12);
        }
    }
    for bad in [0usize, 3, 6, 12] {
        assert!(Wavelet::haar_dwt(&noise(bad, 0)).is_empty(), "n={bad}");
    }
}

// T10: windows are symmetric with the stated end values; ENBW of the
// rectangular window is 1; symmetric Hann ENBW is exactly 1.5 N / (N - 1)
// for N >= 4 (Hann of length 2 is all zeros, so its ENBW is NaN). N in 2..=257.
#[test]
fn t10_window_shapes() {
    for n in 2..=257usize {
        for (name, w, end) in [
            ("hann", Windowing::hann(n), 0.0),
            ("hamming", Windowing::hamming(n), 0.08),
            ("blackman", Windowing::blackman(n), 0.0),
        ] {
            assert_eq!(w.len(), n);
            assert!((w[0] - end).abs() < 1e-15, "{name} n={n}");
            for i in 0..n {
                assert!((w[i] - w[n - 1 - i]).abs() < 1e-12, "{name} n={n}");
                assert!(w[i] > -1e-15 && w[i] <= 1.0 + 1e-15, "{name} n={n}");
            }
            if n % 2 == 1 {
                assert!((w[n / 2] - 1.0).abs() < 1e-12, "{name} centre n={n}");
            }
        }
        assert!((Windowing::enbw(&Windowing::rectangular(n)) - 1.0).abs() < 1e-12);
        if n >= 4 {
            let want = 1.5 * n as f64 / (n - 1) as f64;
            assert!(
                (Windowing::enbw(&Windowing::hann(n)) - want).abs() < 1e-12,
                "n={n}"
            );
        }
    }
    assert!(Windowing::enbw(&[]).is_nan());
    assert!(Windowing::enbw(&Windowing::hann(2)).is_nan());
    assert!((Windowing::scalloping_loss(&Windowing::rectangular(1 << 14)) - 2.0 / PI).abs() < 1e-4);
}

// T11: Z-transform. X(e^{iw}) = sum x[n] e^{-iwn}, so dtft at w = 2 pi k / N
// equals DFT bin k (N in 1..=40). Zeros (N in 2..=25) are
// roots of P(z) = z^(N-1) H(z). Pure delay of d samples has group delay d.
#[test]
fn t11_z_transform() {
    for n in 1..=40usize {
        let x = noise(n, 12);
        let c: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let bins = Dft::dft(&c);
        for (k, bin) in bins.iter().enumerate() {
            let h = ZTransform::dtft(&x, 2.0 * PI * k as f64 / n as f64);
            assert!((h - bin).norm() < 1e-11, "n={n} k={k}");
        }
    }
    for n in 2..=25usize {
        let x = noise(n, 13);
        for r in ZTransform::zeros(&x) {
            let p = x
                .iter()
                .fold(Complex64::new(0.0, 0.0), |acc, &c| acc * r + c);
            let size = x
                .iter()
                .fold(0.0, |acc: f64, &c| acc * r.norm().max(1.0) + c.abs());
            assert!(p.norm() <= 1e-9 * size, "n={n} root {r}");
        }
    }
    for d in 0..8usize {
        let mut x = vec![0.0; d + 1];
        x[d] = 1.0;
        for w in [0.1, 1.0, 2.5] {
            assert!((ZTransform::group_delay(&x, w, 1e-4) - d as f64).abs() < 1e-6);
        }
    }
    let z = ZTransform::zeros(&[1.0, -3.0, 2.0]);
    let mut re: Vec<f64> = z.iter().map(|c| c.re).collect();
    re.sort_by(f64::total_cmp);
    assert!((re[0] - 1.0).abs() < 1e-12 && (re[1] - 2.0).abs() < 1e-12);
}

// T12: Laplace. Forward trapezoid matches 1/(s+a) to 1e-5 (a, s in named
// grid, t_max = 40, 40_000 steps). Fixed Talbot with 24 terms matches
// e^{-t}, sin t, cos t, t to 1e-9 for t in {0.5, 1, 2, 5}. Documented
// limitation: accuracy falls as omega * t grows: 16 terms give cos t at
// t = 10 wrong by more than 1; sin(20 t) at t = 1 is wrong by more than 0.5.
#[test]
fn t12_laplace_pairs_and_limitation() {
    for a in [0.5, 1.0, 2.0] {
        for s in [1.0, 2.0, 3.0] {
            let got = LaplaceTransform::transform(
                |t| (-a * t).exp(),
                Complex64::new(s, 0.0),
                40.0,
                40_000,
            );
            assert!((got.re - 1.0 / (s + a)).abs() < 1e-5, "a={a} s={s}");
        }
    }
    for t in [0.5f64, 1.0, 2.0, 5.0] {
        let pairs: [(f64, f64); 4] = [
            (
                LaplaceTransform::inverse_transform(
                    |s| LaplaceTransform::exponential(s, 1.0),
                    t,
                    24,
                ),
                (-t).exp(),
            ),
            (
                LaplaceTransform::inverse_transform(|s| LaplaceTransform::sine(s, 1.0), t, 24),
                t.sin(),
            ),
            (
                LaplaceTransform::inverse_transform(|s| LaplaceTransform::cosine(s, 1.0), t, 24),
                t.cos(),
            ),
            (
                LaplaceTransform::inverse_transform(|s| 1.0 / (s * s), t, 24),
                t,
            ),
        ];
        for (i, (got, want)) in pairs.iter().enumerate() {
            assert!((got - want).abs() < 1e-9, "pair {i} t={t}: {got} vs {want}");
        }
    }
    let fast = LaplaceTransform::inverse_transform(|s| LaplaceTransform::sine(s, 20.0), 1.0, 24);
    assert!(
        (fast - 20.0f64.sin()).abs() > 0.5,
        "limitation no longer holds: {fast}"
    );
    let late = LaplaceTransform::inverse_transform(|s| LaplaceTransform::cosine(s, 1.0), 10.0, 16);
    assert!(
        (late - 10.0f64.cos()).abs() > 1.0,
        "limitation no longer holds: {late}"
    );
    assert!(LaplaceTransform::inverse_transform(|s| 1.0 / s, 0.0, 16).is_nan());
}

// T13: the continuous bound delta_t * delta_f >= 1/(4 pi) is NOT a theorem
// here: an impulse gives 0. A well-sampled Gaussian sits on the bound.
#[test]
fn t13_uncertainty_is_a_measurement() {
    let bound = 1.0 / (4.0 * PI);
    let mut imp = vec![Complex64::new(0.0, 0.0); 64];
    imp[10] = Complex64::new(1.0, 0.0);
    let (dt, _, prod) = FourierTransform::uncertainty(&imp, 1.0);
    assert_eq!(dt, 0.0);
    assert!(prod < bound);
    let g: Vec<Complex64> = (0..128)
        .map(|j| {
            let x = (j as f64 - 64.0) / 10.0;
            Complex64::new((-x * x / 2.0).exp(), 0.0)
        })
        .collect();
    let (_, _, prod) = FourierTransform::uncertainty(&g, 100.0);
    assert!((prod - bound).abs() < 1e-6, "{prod}");
    assert!(FourierTransform::uncertainty(&imp, 0.0).0.is_nan());
}

// T14: find_peaks with mismatched lengths is empty (0.2.3 fix; it panicked
// when freqs was shorter). A pure on-bin tone gives one peak at its bin.
#[test]
fn t14_find_peaks_contract() {
    assert!(SpectralEstimation::find_peaks(&[0.0, 1.0], &[0.0, 5.0, 1.0, 5.0], 0.0).is_empty());
    for k in 1..=32usize {
        let x: Vec<f64> = (0..64)
            .map(|i| (2.0 * PI * k as f64 * i as f64 / 64.0).cos())
            .collect();
        let (f, p) = SpectralEstimation::periodogram(&x, 64.0);
        let peaks = SpectralEstimation::find_peaks(&f, &p, 1e-6);
        assert_eq!(peaks.len(), 1, "k={k}");
        assert_eq!(peaks[0].0, k as f64);
    }
}

// T15: autocorrelation has r[0] = 1 and |r[k]| <= 1 (Cauchy-Schwarz on the
// biased estimator); constant input gives NaN. Lengths 2..=80.
#[test]
fn t15_autocorrelation_bounds() {
    for n in 2..=80 {
        let r = SignalAnalysis::autocorrelation(&noise(n, 14));
        assert!((r[0] - 1.0).abs() < 1e-12);
        assert!(r.iter().all(|v| v.abs() <= 1.0 + 1e-12), "n={n}");
    }
    assert!(SignalAnalysis::autocorrelation(&[2.0; 5])
        .iter()
        .all(|v| v.is_nan()));
    let s = SignalAnalysis::synthetic_behavior(8, 4, 0.0);
    let want = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0];
    for (a, b) in s.iter().zip(want) {
        assert!((a - b).abs() < 1e-12);
    }
}
