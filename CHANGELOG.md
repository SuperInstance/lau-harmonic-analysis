# Changelog

## 0.2.2

Hardening release: version 0.2.1->0.2.2; README install snippet version synced; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps; lib unwrap() removed (denoise).

## 0.2.1

- `find_peaks` reaches the Nyquist bin and the one below it; a tone there had no peak and a periodicity score of 0.
- `ZTransform::zeros` handles a signal that ends in zeros; it could return NaN for every zero.
- README describes the inverse Laplace method in use.

## 0.2.0

- `fft` works for any length; it panicked or was wrong when the length was not a power of two.
- Inverse Laplace returned numbers such as 7e7 for 1/s; it now uses the fixed Talbot method.
- Z-transform zeros were the reciprocals of the right ones.
- `multiresolution` panicked; it now returns the detail parts and the approximation, which add up to the signal.
- Cross-correlation dropped negative lags when padding was needed.
- Uncertainty measures frequencies above half the sample rate as negative.
- The periodicity score of a pure tone is near 1, not 0.5; peak search and spectral centroid reach the Nyquist bin.
- Empty, constant, aliased or impossible input gives NaN or an empty result instead of a panic or a plausible number.
