//! # lau-harmonic-analysis
//!
//! Discrete harmonic analysis on sampled data: Fourier series coefficients from
//! one period of samples, the discrete Fourier transform (naive O(n²) DFT, and
//! an FFT that is radix-2 for power-of-two lengths and Bluestein otherwise),
//! discrete checks of Fourier-transform identities (convolution, Plancherel,
//! a time–frequency spread measure), windows, numerical Laplace and Z
//! transforms, the Haar wavelet, and periodogram / Welch spectral estimates.
//!
//! Every type is a unit struct (or plain data) with associated functions; there
//! is no planner, no cached state and no `unsafe`. See the README (rendered
//! below on docs.rs as part of the doctests) for the exact conventions.

#![cfg_attr(test, allow(clippy::needless_range_loop, unused_variables))]

pub mod dft;
pub mod fourier_series;
pub mod fourier_transform;
pub mod laplace;
pub mod signal_analysis;
pub mod spectral;
pub mod wavelet;
pub mod windowing;
pub mod ztransform;

pub use dft::Dft;
pub use fourier_series::FourierSeries;
pub use fourier_transform::FourierTransform;
pub use laplace::LaplaceTransform;
pub use signal_analysis::SignalAnalysis;
pub use spectral::SpectralEstimation;
pub use wavelet::Wavelet;
pub use windowing::Windowing;
pub use ztransform::ZTransform;

/// Compiles and runs every Rust code block in `README.md` as a doctest.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
