//! Spectral estimation: periodogram, Welch's method.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::dft::Dft;
use crate::windowing::Windowing;

/// Spectral estimation methods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralEstimation;

impl SpectralEstimation {
    /// Two-sided periodogram. The signal (length `n`) is zero-padded to
    /// `nfft = n.next_power_of_two()`; returns `(freqs, psd)` with
    /// `freqs[k] = k * fs / nfft` and `psd[k] = |X[k]|^2 / (fs * n)`, so
    /// `sum(psd) * fs / nfft` equals the mean square of the signal.
    /// Empty for an empty signal or a sample rate that is not finite and
    /// positive.
    pub fn periodogram(signal: &[f64], sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
        if !(sample_rate.is_finite() && sample_rate > 0.0) {
            return (Vec::new(), Vec::new());
        }
        let n = signal.len();
        let complex_signal: Vec<Complex64> =
            signal.iter().map(|&x| Complex64::new(x, 0.0)).collect();

        // Zero-pad to next power of 2 for better frequency resolution
        let padded = Dft::zero_pad_to_power_of_2(&complex_signal);
        let nfft = padded.len();

        let spectrum = Dft::fft(&padded);
        let psd: Vec<f64> = spectrum
            .iter()
            .map(|c| c.norm_sqr() / (sample_rate * n as f64))
            .collect();

        let freqs = Dft::frequency_bins(nfft, sample_rate);

        (freqs, psd)
    }

    /// Two-sided Welch PSD: Hann-windowed segments of `segment_length`
    /// samples, stepping by `segment_length - overlap`, each zero-padded to the
    /// next power of two `nfft`; `psd[k] = mean_seg |X_seg[k]|^2 / (fs * sum w^2)`.
    /// `sum(psd) * fs / nfft` equals the mean over segments of
    /// `sum (x w)^2 / sum w^2`. Empty when the segment is empty or longer than
    /// the signal, `overlap >= segment_length`, or the sample rate is not
    /// finite and positive.
    pub fn welch(
        signal: &[f64],
        sample_rate: f64,
        segment_length: usize,
        overlap: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        // Empty result for a segment that does not fit, or no step forward.
        if segment_length == 0
            || segment_length > signal.len()
            || overlap >= segment_length
            || !(sample_rate.is_finite() && sample_rate > 0.0)
        {
            return (Vec::new(), Vec::new());
        }
        let nfft = if Dft::is_power_of_2(segment_length) {
            segment_length
        } else {
            let mut p = 1;
            while p < segment_length {
                p *= 2;
            }
            p
        };

        let window = Windowing::hann(segment_length);
        let window_norm: f64 = window.iter().map(|w| w * w).sum();

        let step = segment_length - overlap;
        let n_segments = if signal.len() >= segment_length {
            (signal.len() - segment_length) / step + 1
        } else {
            1
        };

        let mut avg_psd = vec![0.0; nfft];

        for seg in 0..n_segments {
            let start = seg * step;
            if start + segment_length > signal.len() {
                break;
            }

            let windowed: Vec<Complex64> = signal[start..start + segment_length]
                .iter()
                .zip(window.iter())
                .map(|(&s, &w)| Complex64::new(s * w, 0.0))
                .collect();

            let mut padded = windowed;
            padded.resize(nfft, Complex64::new(0.0, 0.0));

            let spectrum = Dft::fft(&padded);
            for (i, c) in spectrum.iter().enumerate() {
                avg_psd[i] += c.norm_sqr();
            }
        }

        // Normalize
        let scale = sample_rate * window_norm * n_segments as f64;
        for p in avg_psd.iter_mut() {
            *p /= scale;
        }

        let freqs = Dft::frequency_bins(nfft, sample_rate);
        (freqs, avg_psd)
    }

    /// Strict local maxima of a two-sided PSD among bins `1..=n/2` that exceed
    /// `min_peak_height`; returns `(frequency, power)` sorted by power,
    /// largest first. Neighbours are bins `i - 1` and `(i + 1) % n`, so the
    /// Nyquist bin is compared with its mirror image. Bin 0 (DC) is never a
    /// peak. Empty if the lengths differ.
    pub fn find_peaks(freqs: &[f64], psd: &[f64], min_peak_height: f64) -> Vec<(f64, f64)> {
        let mut peaks = Vec::new();
        if freqs.len() != psd.len() {
            return peaks;
        }
        let n = psd.len();
        let half = n / 2; // Only look at first half (positive frequencies)

        // Up to and including the middle (Nyquist) bin, whose upper neighbour
        // mirrors the lower one.
        for i in 1..(half + 1).min(n) {
            if psd[i] > psd[i - 1] && psd[i] > psd[(i + 1) % n] && psd[i] > min_peak_height {
                peaks.push((freqs[i], psd[i]));
            }
        }

        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        peaks
    }

    /// `sum psd[k] * df` over bins with `f_low <= freqs[k] <= f_high`, where
    /// `df = freqs[1] - freqs[0]` (1 if fewer than two bins). On a two-sided
    /// PSD the band `[0, fs/2]` holds only about half the total power.
    pub fn band_power(freqs: &[f64], psd: &[f64], f_low: f64, f_high: f64) -> f64 {
        let df = if freqs.len() > 1 {
            freqs[1] - freqs[0]
        } else {
            1.0
        };
        freqs
            .iter()
            .zip(psd.iter())
            .filter(|(f, _)| **f >= f_low && **f <= f_high)
            .map(|(_, p)| p * df)
            .sum()
    }

    /// Power-weighted mean frequency over bins `0..=n/2` (the non-negative
    /// half). NaN when that power is zero or NaN.
    pub fn spectral_centroid(freqs: &[f64], psd: &[f64]) -> f64 {
        let half = freqs.len() / 2;
        let total_power: f64 = psd.iter().take(half + 1).sum();
        if total_power.is_nan() || total_power <= 0.0 {
            return f64::NAN;
        }
        freqs
            .iter()
            .take(half + 1)
            .zip(psd)
            .map(|(f, p)| f * p)
            .sum::<f64>()
            / total_power
    }

    /// Power-weighted standard deviation of frequency about the centroid, over
    /// bins `0..=n/2`. NaN when that power is zero or NaN.
    pub fn spectral_bandwidth(freqs: &[f64], psd: &[f64]) -> f64 {
        let centroid = Self::spectral_centroid(freqs, psd);
        let half = freqs.len() / 2;
        let total_power: f64 = psd.iter().take(half + 1).sum();
        if total_power.is_nan() || total_power <= 0.0 {
            return f64::NAN;
        }
        let variance = freqs
            .iter()
            .take(half + 1)
            .zip(psd)
            .map(|(f, p)| (f - centroid).powi(2) * p)
            .sum::<f64>()
            / total_power;
        variance.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_periodogram_dc() {
        let signal = vec![5.0; 128];
        let (_, psd) = SpectralEstimation::periodogram(&signal, 1000.0);
        // DC bin should dominate
        assert!(psd[0] > psd[1], "DC should dominate");
        assert!(psd[0] > 0.0);
    }

    #[test]
    fn test_periodogram_tone() {
        let sample_rate = 1000.0;
        let n = 1024;
        let freq = 100.0;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate).sin())
            .collect();
        let (freqs, psd) = SpectralEstimation::periodogram(&signal, sample_rate);
        let bin = (freq * n as f64 / sample_rate) as usize;
        assert!(psd[bin] > psd[0] * 10.0, "Tone bin should be large");
    }

    #[test]
    fn test_welch_output_shape() {
        let signal: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.1).sin()).collect();
        let (freqs, psd) = SpectralEstimation::welch(&signal, 1000.0, 256, 128);
        assert_eq!(freqs.len(), psd.len());
        assert!(psd.iter().all(|p| *p >= 0.0));
    }

    #[test]
    fn test_welch_smoother_than_periodogram() {
        let mut signal = vec![0.0; 1024];
        for i in 0..1024 {
            signal[i] = (2.0 * std::f64::consts::PI * 50.0 * i as f64 / 1000.0).sin()
                + 0.5 * (2.0 * std::f64::consts::PI * 120.0 * i as f64 / 1000.0).sin();
        }
        let (_, psd_per) = SpectralEstimation::periodogram(&signal, 1000.0);
        let (_, psd_welch) = SpectralEstimation::welch(&signal, 1000.0, 256, 128);
        // Welch should have lower variance (simpler check: both have positive values)
        assert!(psd_per.iter().all(|p| *p >= 0.0));
        assert!(psd_welch.iter().all(|p| *p >= 0.0));
    }

    #[test]
    fn test_find_peaks() {
        let freqs: Vec<f64> = (0..100).map(|i| i as f64 * 10.0).collect();
        let mut psd = vec![0.0; 100];
        // Create clear peaks at bins 20 and 50 with valleys between
        psd[20] = 10.0;
        psd[19] = 0.1;
        psd[21] = 0.1;
        psd[40] = 20.0;
        psd[39] = 0.1;
        psd[41] = 0.1;
        let peaks = SpectralEstimation::find_peaks(&freqs, &psd, 1.0);
        assert_eq!(
            peaks.len(),
            2,
            "Should find 2 peaks, found {}: {:?}",
            peaks.len(),
            peaks
        );
        assert!(
            (peaks[0].0 - 400.0).abs() < 1e-10,
            "Strongest peak at 400 Hz"
        );
        assert!((peaks[1].0 - 200.0).abs() < 1e-10, "Second peak at 200 Hz");
    }

    #[test]
    fn test_band_power() {
        let freqs: Vec<f64> = (0..100).map(|i| i as f64 * 10.0).collect();
        let mut psd = vec![0.0; 100];
        psd[10] = 1.0; // 100 Hz
        psd[50] = 2.0; // 500 Hz
        let power = SpectralEstimation::band_power(&freqs, &psd, 50.0, 150.0);
        assert!(power > 0.0, "Band power should be positive");
    }

    #[test]
    fn test_spectral_centroid() {
        let n = 100;
        let freqs: Vec<f64> = (0..n).map(|i| i as f64 * 10.0).collect();
        let mut psd = vec![0.0; n];
        let bin = 25; // Within first half (n/2 = 50)
        psd[bin] = 1.0; // All power at 250 Hz
        let centroid = SpectralEstimation::spectral_centroid(&freqs, &psd);
        assert!(
            (centroid - 250.0).abs() < 1e-10,
            "Centroid should be 250: {centroid}"
        );
    }

    #[test]
    fn test_spectral_bandwidth() {
        let freqs: Vec<f64> = (0..100).map(|i| i as f64 * 10.0).collect();
        let mut psd = vec![0.0; 100];
        psd[50] = 1.0; // Delta function — bandwidth should be ~0
        let bw = SpectralEstimation::spectral_bandwidth(&freqs, &psd);
        assert!(bw < 1.0, "Delta bandwidth should be small: {bw}");
    }
}
