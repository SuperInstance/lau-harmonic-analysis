//! Checks against the slow definition and known transform pairs.
use lau_harmonic_analysis::*;
use num_complex::Complex64;

fn noise(n: usize) -> Vec<f64> {
    let mut s = 3u64 + n as u64;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 1000) as f64 / 500.0 - 1.0
        })
        .collect()
}

#[test]
fn fft_matches_the_definition_at_any_length() {
    for n in 0..70 {
        let x: Vec<Complex64> = noise(n)
            .iter()
            .map(|&v| Complex64::new(v, -v * 0.5))
            .collect();
        for (a, b) in Dft::fft(&x).iter().zip(Dft::dft(&x)) {
            assert!((a - b).norm() < 1e-9, "{n}");
        }
    }
    let a = SignalAnalysis::analyze(&SignalAnalysis::synthetic_behavior(100, 10, 0.0), 100.0);
    assert_eq!(a.dominant_period, Some(10));
}

#[test]
fn inverse_laplace_of_known_pairs() {
    let one = Complex64::new(1.0, 0.0);
    for t in [0.3, 1.0, 4.0] {
        for m in [8, 16, 32] {
            let tol = if m == 8 { 1e-3 } else { 1e-7 };
            let step = LaplaceTransform::inverse_transform(|s| one / s, t, m);
            assert!((step - 1.0).abs() < tol, "{t} {m} {step}");
        }
        let decay = LaplaceTransform::inverse_transform(|s| one / (s + 2.0), t, 24);
        assert!((decay - (-2.0 * t).exp()).abs() < 1e-7);
        let ramp = LaplaceTransform::inverse_transform(|s| one / (s * s), t, 24);
        assert!((ramp - t).abs() < 1e-7);
    }
    let sine = LaplaceTransform::inverse_transform(|s| one / (s * s + 1.0), 2.0, 24);
    assert!((sine - 2.0_f64.sin()).abs() < 1e-7);
    assert!(LaplaceTransform::inverse_transform(|s| one / s, 0.0, 16).is_nan());
}

#[test]
fn z_zeros_are_roots_of_the_response() {
    let z = ZTransform::zeros(&[1.0, -0.5]);
    assert!((z[0] - Complex64::new(0.5, 0.0)).norm() < 1e-12);
    // z^8 - 1: the eight roots of unity.
    let mut x = vec![0.0; 9];
    x[0] = 1.0;
    x[8] = -1.0;
    let z = ZTransform::zeros(&x);
    assert_eq!(z.len(), 8);
    assert!(z
        .iter()
        .all(|&r| ZTransform::transform(&x, r).norm() < 1e-10));
    for (i, a) in z.iter().enumerate() {
        assert!(z[i + 1..].iter().all(|b| (a - b).norm() > 0.5));
    }
}

#[test]
fn haar_parts_add_up_to_the_signal() {
    let x = noise(16);
    let parts = Wavelet::multiresolution(&x);
    assert_eq!(parts.len(), 5);
    for (i, v) in x.iter().enumerate() {
        assert!((parts.iter().map(|p| p[i]).sum::<f64>() - v).abs() < 1e-12);
    }
}

#[test]
fn cross_correlation_keeps_every_lag() {
    // Lags 0, 1, 2, then -2 and -1; five values do not fit a power of two.
    let got = FourierTransform::cross_correlate(&[1.0, 2.0, 3.0], &[5.0, 7.0, 11.0]);
    for (g, w) in got.iter().zip([52.0, 29.0, 11.0, 15.0, 31.0]) {
        assert!((g - w).abs() < 1e-9, "{got:?}");
    }
    assert_eq!(got.len(), 5);
}

#[test]
fn edge_sizes_do_not_panic_or_pass() {
    assert_eq!(Windowing::hann(1), vec![1.0]);
    assert!(Windowing::gaussian(0, 0.4).is_empty());
    assert!(FourierTransform::convolve(&[], &[]).is_empty());
    assert!(SpectralEstimation::welch(&[1.0; 8], 1.0, 0, 0).1.is_empty());
    assert!(SpectralEstimation::welch(&[1.0; 8], 1.0, 4, 4).1.is_empty());
    assert!(SpectralEstimation::welch(&[1.0; 8], 1.0, 16, 4)
        .1
        .is_empty());
    assert!(Wavelet::multiresolution(&[1.0, 2.0, 3.0]).is_empty());
    assert!(FourierTransform::verify_plancherel(&[]).is_nan());
}

#[test]
fn peaks_are_found_up_to_the_nyquist_bin() {
    for bin in [7, 8] {
        let x: Vec<f64> = (0..16)
            .map(|i| (std::f64::consts::TAU * (bin * i) as f64 / 16.0).cos())
            .collect();
        let (freqs, psd) = SpectralEstimation::periodogram(&x, 16.0);
        let peaks = SpectralEstimation::find_peaks(&freqs, &psd, 1e-9);
        assert_eq!(peaks.len(), 1, "{bin}");
        assert_eq!(peaks[0].0.abs(), bin as f64);
        let a = SignalAnalysis::analyze(&x, 16.0);
        assert!((a.periodicity_score - 1.0).abs() < 1e-9, "{bin}");
    }
}

#[test]
fn trailing_zeros_are_zeros_at_the_origin() {
    // A response that has died out: z^13 (z - 0.5).
    let mut x = vec![0.0; 15];
    x[0] = 1.0;
    x[1] = -0.5;
    let z = ZTransform::zeros(&x);
    assert_eq!(z.len(), 14);
    assert_eq!(z.iter().filter(|r| r.norm() == 0.0).count(), 13);
    assert!(z
        .iter()
        .any(|r| (r - Complex64::new(0.5, 0.0)).norm() < 1e-12));
}
