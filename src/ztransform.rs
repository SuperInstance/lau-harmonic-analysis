//! Z-transform for discrete systems.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Z-transform: `X(z) = sum_{n=0}^{N-1} x[n] z^{-n}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZTransform;

impl ZTransform {
    /// Compute the Z-transform of a discrete signal at a given complex point z.
    pub fn transform(signal: &[f64], z: Complex64) -> Complex64 {
        signal
            .iter()
            .enumerate()
            .map(|(n, &x)| x * z.powi(-(n as i32)))
            .sum()
    }

    /// Evaluate the Z-transform on the unit circle (z = e^{jω}), equivalent to the DTFT.
    pub fn dtft(signal: &[f64], omega: f64) -> Complex64 {
        let z = Complex64::from_polar(1.0, omega);
        Self::transform(signal, z)
    }

    /// Compute the frequency response at multiple frequencies.
    pub fn frequency_response(signal: &[f64], frequencies: &[f64]) -> Vec<Complex64> {
        frequencies
            .iter()
            .map(|&omega| Self::dtft(signal, omega))
            .collect()
    }

    /// Compute the magnitude response in dB.
    pub fn magnitude_response_db(signal: &[f64], frequencies: &[f64]) -> Vec<f64> {
        Self::frequency_response(signal, frequencies)
            .iter()
            .map(|h| 20.0 * h.norm().log10())
            .collect()
    }

    /// Compute the phase response in radians.
    pub fn phase_response(signal: &[f64], frequencies: &[f64]) -> Vec<f64> {
        Self::frequency_response(signal, frequencies)
            .iter()
            .map(|h| h.arg())
            .collect()
    }

    /// Roots of the polynomial `P(z) = z^(N-1) H(z) = x[0] z^(N-1) + ... + x[N-1]`,
    /// where `H(z) = x[0] + x[1] z^-1 + ...` and `N = len(signal)`, by the
    /// Aberth iteration.
    ///
    /// Leading zero samples lower the degree (zeros of `H` at infinity) and are
    /// left out. Each trailing zero sample gives a root at the origin; that
    /// root of `P` is cancelled by the pole of `z^-(N-1)`, so it is not a zero
    /// of `H` itself. If the roots cannot be found (or there are more than
    /// 500), every entry is NaN.
    pub fn zeros(signal: &[f64]) -> Vec<Complex64> {
        let first = signal
            .iter()
            .position(|&x| x != 0.0)
            .unwrap_or(signal.len());
        // Each trailing zero is a zero at the origin; taking them out first
        // keeps the iteration away from a repeated root.
        let last = signal
            .iter()
            .rposition(|&x| x != 0.0)
            .map_or(first, |i| i + 1);
        let mut roots = Self::find_roots(&signal[first..last]);
        roots.resize(
            roots.len() + (signal.len() - last).min(500),
            Complex64::new(0.0, 0.0),
        );
        roots
    }

    /// Roots of `c[0] z^d + ... + c[d]`, with `c[0]` not zero.
    fn find_roots(coeffs: &[f64]) -> Vec<Complex64> {
        if coeffs.len() <= 1 {
            return Vec::new();
        }
        let degree = coeffs.len() - 1;
        let lead = coeffs[0];
        let monic: Vec<f64> = coeffs.iter().map(|c| c / lead).collect();
        let unknown = vec![Complex64::new(f64::NAN, f64::NAN); degree.min(500)];
        if degree > 500 || monic.iter().any(|c| !c.is_finite()) {
            return unknown;
        }
        // Start on a circle that holds every root.
        let radius = 1.0 + monic[1..].iter().fold(0.0_f64, |m, c| m.max(c.abs()));
        let mut roots: Vec<Complex64> = (0..degree)
            .map(|k| {
                let angle = 2.0 * std::f64::consts::PI * k as f64 / degree as f64 + 0.4;
                Complex64::from_polar(radius.min(2.0), angle)
            })
            .collect();
        for _ in 0..2000 {
            let mut settled = true;
            for i in 0..degree {
                let z = roots[i];
                let (mut p, mut dp) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
                let mut size = 0.0;
                for &c in &monic {
                    dp = dp * z + p;
                    p = p * z + c;
                    size = size * z.norm() + c.abs();
                }
                if p.norm() <= 1e-14 * size {
                    continue;
                }
                settled = false;
                let ratio = p / dp;
                let others: Complex64 = (0..degree)
                    .filter(|&j| j != i)
                    .map(|j| 1.0 / (z - roots[j]))
                    .sum();
                let step = ratio / (1.0 - ratio * others);
                roots[i] = if step.re.is_finite() && step.im.is_finite() {
                    z - step
                } else {
                    z * Complex64::new(1.001, 0.001) + 0.001
                };
            }
            if settled {
                return roots;
            }
        }
        unknown
    }

    /// Transfer function of a first-order system: `H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1)`.
    pub fn first_order_transfer(z: Complex64, b0: f64, b1: f64, a1: f64) -> Complex64 {
        let num = b0 + b1 * z.powi(-1);
        let den = 1.0 + a1 * z.powi(-1);
        num / den
    }

    /// Group delay `-d arg H / d omega` in samples, by a central difference of
    /// width `d_omega` (a numerical estimate, not exact). NaN for `d_omega = 0`.
    pub fn group_delay(signal: &[f64], omega: f64, d_omega: f64) -> f64 {
        let h1 = Self::dtft(signal, omega - d_omega / 2.0);
        let h2 = Self::dtft(signal, omega + d_omega / 2.0);
        // The angle of the quotient, so that a wrap at pi is not counted.
        let phase_diff = (h2 * h1.conj()).arg();
        -phase_diff / d_omega
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ztransform_delta() {
        // δ[n]: X(z) = 1
        let signal = vec![1.0];
        let z = Complex64::new(2.0, 0.0);
        let result = ZTransform::transform(&signal, z);
        assert!((result.re - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_ztransform_unit_step() {
        // u[n] for N=4: X(z) = 1 + z^{-1} + z^{-2} + z^{-3}
        let signal = vec![1.0, 1.0, 1.0, 1.0];
        let z = Complex64::new(2.0, 0.0);
        let result = ZTransform::transform(&signal, z);
        let expected = 1.0 + 0.5 + 0.25 + 0.125;
        assert!((result.re - expected).abs() < 1e-10);
    }

    #[test]
    fn test_ztransform_geometric() {
        // a^n for N=3: X(z) = a + a²/z + a³/z²
        let a = 0.5;
        let signal = vec![a, a * a, a * a * a];
        let z = Complex64::new(1.0, 0.0);
        let result = ZTransform::transform(&signal, z);
        let expected = a + a * a + a * a * a;
        assert!((result.re - expected).abs() < 1e-10);
    }

    #[test]
    fn test_dtft_dc() {
        let signal = vec![1.0, 1.0, 1.0, 1.0];
        let result = ZTransform::dtft(&signal, 0.0);
        assert!((result.re - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_dtft_nyquist() {
        let signal = vec![1.0, -1.0, 1.0, -1.0];
        let result = ZTransform::dtft(&signal, std::f64::consts::PI);
        assert!((result.re - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_magnitude_response_db() {
        let signal = vec![1.0, 0.0, 0.0, 0.0];
        let freqs = vec![0.0, std::f64::consts::PI / 4.0];
        let db = ZTransform::magnitude_response_db(&signal, &freqs);
        // Delta has flat magnitude response (0 dB)
        assert!((db[0] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_phase_response() {
        let signal = vec![1.0, 0.0, 0.0, 0.0];
        let freqs = vec![0.0];
        let phase = ZTransform::phase_response(&signal, &freqs);
        assert!(phase[0].abs() < 1e-10);
    }

    #[test]
    fn test_first_order_transfer() {
        let z = Complex64::new(1.0, 0.0);
        let h = ZTransform::first_order_transfer(z, 1.0, 0.5, -0.3);
        let expected = (1.0 + 0.5) / (1.0 - 0.3);
        assert!((h.re - expected).abs() < 1e-10);
    }

    #[test]
    fn test_group_delay() {
        let signal = vec![1.0, 0.0, 0.0, 0.0];
        let gd = ZTransform::group_delay(&signal, 0.5, 0.01);
        // Delta has 0 group delay everywhere
        assert!(gd.abs() < 0.5, "Group delay of delta should be ~0: {gd}");
    }
}
