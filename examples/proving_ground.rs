use lau_harmonic_analysis::*;
fn main() {
    let samples: Vec<f64> = (0..256)
        .map(|j| {
            let t = j as f64 * std::f64::consts::TAU / 256.0;
            t.cos() + 0.5 * (2.0 * t).sin()
        })
        .collect();
    let fs = FourierSeries::from_samples(&samples, std::f64::consts::TAU, 5);
    let err = fs.verify_parseval(&samples);
    let conv = FourierTransform::convolve_fft(&[1.0, 2.0, 3.0], &[0.5, 1.0]);
    let window = Windowing::hann(1024);
    let enbw = Windowing::enbw(&window);
    let conv_sum: f64 = conv.iter().sum();
    let checksum = ((err.abs() * 1e12) as i64)
        + ((conv_sum * 1e9).round() as i64)
        + ((enbw * 1e9).round() as i64);
    println!(
        "PROVING lau-harmonic-analysis parseval_err={:.12} conv_sum={:.9} enbw={:.9} checksum={}",
        err, conv_sum, enbw, checksum
    );
}
