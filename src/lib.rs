//! # lau-harmonic-analysis
//!
//! Harmonic analysis library implementing Fourier series, discrete/coroutine Fourier transforms,
//! windowing functions, Laplace/Z transforms, wavelet analysis, and spectral estimation.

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
