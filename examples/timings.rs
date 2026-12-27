//! Single-run wall-clock timings quoted in the README.
//! Run: `cargo run --release --example timings`
use lau_harmonic_analysis::*;
use num_complex::Complex64;
use std::time::Instant;

fn sig(n: usize) -> Vec<Complex64> {
    (0..n)
        .map(|j| Complex64::new((j as f64 * 0.37).sin(), 0.0))
        .collect()
}

fn main() {
    let x = sig(1024);
    let t = Instant::now();
    let d = Dft::dft(&x);
    println!("dft  n=1024 : {:?} ({} bins)", t.elapsed(), d.len());
    for n in [1024usize, 4096, 4095, 65536, 65537] {
        let x = sig(n);
        let t = Instant::now();
        let y = Dft::fft(&x);
        let path = if n.is_power_of_two() {
            "radix-2"
        } else {
            "Bluestein"
        };
        println!(
            "fft  n={n:<6}: {:?} ({path}, {} bins)",
            t.elapsed(),
            y.len()
        );
    }
    let s = SignalAnalysis::synthetic_behavior(1 << 16, 32, 0.1);
    let t = Instant::now();
    let (f, _) = SpectralEstimation::welch(&s, 1.0, 1024, 512);
    println!(
        "welch n=65536 seg=1024 overlap=512: {:?} ({} bins)",
        t.elapsed(),
        f.len()
    );
    let t = Instant::now();
    let z = ZTransform::zeros(&s[..64]);
    println!("zeros degree 63: {:?} ({} roots)", t.elapsed(), z.len());
    let t = Instant::now();
    let a = SignalAnalysis::analyze(&s[..4096], 1.0);
    println!(
        "analyze n=4096: {:?} (dominant period {:?})",
        t.elapsed(),
        a.dominant_period
    );
}
