//! Laplace transform and inverse (numerical).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Laplace transform: L{f}(s) = integral_0^inf f(t) * e^(-st) dt
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaplaceTransform;

impl LaplaceTransform {
    /// Trapezoidal approximation of `integral_0^t_max f(t) e^{-st} dt` with
    /// `n_steps` equal steps. The tail beyond `t_max` is dropped, so the result
    /// is only close to the Laplace transform when `f(t) e^{-st}` has decayed by
    /// `t_max`. NaN for `n_steps = 0` or `n_steps > 10^8`.
    /// `f` is the time-domain function, `s` is the complex frequency variable.
    /// `t_max` is the upper integration limit, `n_steps` is the number of steps.
    pub fn transform<F>(f: F, s: Complex64, t_max: f64, n_steps: usize) -> Complex64
    where
        F: Fn(f64) -> f64,
    {
        if n_steps == 0 || n_steps > 100_000_000 {
            return Complex64::new(f64::NAN, f64::NAN);
        }
        let dt = t_max / n_steps as f64;
        let mut sum = Complex64::new(0.0, 0.0);

        for i in 0..=n_steps {
            let t = i as f64 * dt;
            let ft = f(t);
            let weight = if i == 0 || i == n_steps { 0.5 } else { 1.0 };
            sum += weight * ft * (-s * t).exp() * dt;
        }
        sum
    }

    /// Numerical inverse at `t > 0` by the fixed Talbot method (Abate and Valkó,
    /// 2004), with `n_terms` limited to 8..=24. It assumes the singularities of
    /// `F` are not far from the real axis compared with `1 / t`: a fast
    /// oscillation or a delay gives a wrong number, and this is not detected.
    pub fn inverse_transform<F>(f_laplace: F, t: f64, n_terms: usize) -> f64
    where
        F: Fn(Complex64) -> Complex64,
    {
        if !(t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        let m = n_terms.clamp(8, 24);
        let r = 2.0 * m as f64 / (5.0 * t);
        let mut sum = 0.5 * (f_laplace(Complex64::new(r, 0.0)) * (r * t).exp()).re;
        for k in 1..m {
            let theta = std::f64::consts::PI * k as f64 / m as f64;
            let cot = theta.cos() / theta.sin();
            let s = Complex64::new(r * theta * cot, r * theta);
            let sigma = theta + (theta * cot - 1.0) * cot;
            sum += ((s * t).exp() * f_laplace(s) * Complex64::new(1.0, sigma)).re;
        }
        sum * r / m as f64
    }

    /// Common transform: unit step u(t) → 1/s
    pub fn unit_step(s: Complex64) -> Complex64 {
        1.0 / s
    }

    /// Common transform: exponential e^(-at) → 1/(s+a)
    pub fn exponential(s: Complex64, a: f64) -> Complex64 {
        1.0 / (s + a)
    }

    /// Common transform: cosine cos(ωt) → s/(s²+ω²)
    pub fn cosine(s: Complex64, omega: f64) -> Complex64 {
        s / (s * s + omega * omega)
    }

    /// Common transform: sine sin(ωt) → ω/(s²+ω²)
    pub fn sine(s: Complex64, omega: f64) -> Complex64 {
        omega / (s * s + omega * omega)
    }

    /// Transfer function evaluation: H(s) = K / (s² + 2ζωₙs + ωₙ²)
    pub fn second_order_system(s: Complex64, k: f64, zeta: f64, wn: f64) -> Complex64 {
        let denom = s * s + 2.0 * zeta * wn * s + wn * wn;
        k / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_laplace_unit_step() {
        let result = LaplaceTransform::transform(|_| 1.0, Complex64::new(1.0, 0.0), 50.0, 10000);
        // L{1} at s=1 should be 1/1 = 1.0
        assert!((result.re - 1.0).abs() < 0.05, "Unit step: {}", result.re);
    }

    #[test]
    fn test_laplace_exponential() {
        let a = 2.0;
        let result =
            LaplaceTransform::transform(|t| (-a * t).exp(), Complex64::new(3.0, 0.0), 20.0, 10000);
        // L{e^(-2t)} at s=3 should be 1/(3+2) = 0.2
        assert!((result.re - 0.2).abs() < 0.01, "Exponential: {}", result.re);
    }

    #[test]
    fn test_laplace_sine() {
        let omega = 1.0;
        let result = LaplaceTransform::transform(
            |t| (omega * t).sin(),
            Complex64::new(2.0, 0.0),
            50.0,
            10000,
        );
        // L{sin(t)} at s=2 should be 1/(4+1) = 0.2
        assert!((result.re - 0.2).abs() < 0.01, "Sine: {}", result.re);
    }

    #[test]
    fn test_common_transforms() {
        let s = Complex64::new(2.0, 0.0);
        // Unit step: 1/s = 0.5
        assert!((LaplaceTransform::unit_step(s).re - 0.5).abs() < 1e-10);
        // Exponential a=1: 1/(s+1) = 1/3
        assert!((LaplaceTransform::exponential(s, 1.0).re - 1.0 / 3.0).abs() < 1e-10);
        // Cosine ω=1: s/(s²+1) = 2/5
        assert!((LaplaceTransform::cosine(s, 1.0).re - 0.4).abs() < 1e-10);
        // Sine ω=1: 1/(s²+1) = 0.2
        assert!((LaplaceTransform::sine(s, 1.0).re - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_second_order_system() {
        let s = Complex64::new(0.0, 1.0);
        let h = LaplaceTransform::second_order_system(s, 1.0, 0.5, 1.0);
        // H(j) = 1 / (j² + 2*0.5*1*j + 1) = 1 / (-1 + j + 1) = 1/j = -j
        assert!(h.im.abs() > 0.0, "Second order should be non-zero");
    }
}
