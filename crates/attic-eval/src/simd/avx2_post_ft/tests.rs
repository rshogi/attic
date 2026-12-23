use super::*;

/// Skip unless the CPU has AVX-VNNI (this build need not enable it: the
/// kernel is compiled regardless, so the tests run it wherever it exists).
macro_rules! require_avxvnni {
    () => {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avxvnni"))
        {
            eprintln!("skipping AVX-VNNI parity test: avxvnni unavailable");
            return;
        }
    };
}

macro_rules! require_avx2 {
    () => {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("skipping AVX2 parity test: avx2 unavailable");
            return;
        }
    };
}

mod activation;
mod affine;
mod vnni;

/// Deterministic xorshift64*, so a failure reproduces from the seed alone.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
}

/// Weights drawn so the extremes (-128 and 127) are common rather than
/// vanishingly rare: a third of the weights are pinned to one of them.
fn random_weights(rng: &mut Rng, n: usize) -> Vec<i8> {
    (0..n)
        .map(|_| match rng.below(6) {
            0 => -128i8,
            1 => 127i8,
            _ => rng.next() as i8,
        })
        .collect()
}

/// Inputs in `0..=127` with 0 and 127 over-represented.
fn random_inputs(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| match rng.below(6) {
            0 => 0u8,
            1 => 127u8,
            _ => rng.below(128) as u8,
        })
        .collect()
}

fn random_biases(rng: &mut Rng, n: usize) -> Vec<i32> {
    (0..n)
        .map(|_| match rng.below(5) {
            0 => i32::MAX,
            1 => i32::MIN,
            _ => rng.next() as i32,
        })
        .collect()
}
