//! Counter-based random numbers (SPEC.md section 2).
//!
//! Every random value is a pure function of a key and a site (pixel, frame,
//! channel, draw number), so a noise field does not depend on the order or the
//! number of threads that computed it, and any language can regenerate it.
//! The generator is Philox4x32-10 (Salmon et al., "Parallel random numbers: as
//! easy as 1, 2, 3", 2011), checked below against the Random123 test vectors.

use crate::sha256;

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Highest draw number one site can use (24 bits of the counter).
pub const MAX_DRAW: u32 = (1 << 24) - 1;

fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

fn round(c: [u32; 4], k: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mulhilo(M0, c[0]);
    let (hi1, lo1) = mulhilo(M1, c[2]);
    [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0]
}

/// Philox4x32 with 10 rounds: 128 counter bits and 64 key bits in, 128 random bits out.
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = round(counter, key);
    let mut k = key;
    for _ in 1..10 {
        k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        c = round(c, k);
    }
    c
}

/// The key of one random stream: the first 8 bytes of
/// SHA-256("gtbench-key-v1" 00 seed(8, LE) item_id 00 op_index(4, LE) purpose),
/// read as two little-endian words.
pub fn derive_key(seed: u64, item_id: &str, op_index: u32, purpose: &str) -> [u32; 2] {
    let mut msg = Vec::with_capacity(32 + item_id.len() + purpose.len());
    msg.extend_from_slice(b"gtbench-key-v1\0");
    msg.extend_from_slice(&seed.to_le_bytes());
    msg.extend_from_slice(item_id.as_bytes());
    msg.push(0);
    msg.extend_from_slice(&op_index.to_le_bytes());
    msg.extend_from_slice(purpose.as_bytes());
    let d = sha256::digest(&msg);
    [
        u32::from_le_bytes([d[0], d[1], d[2], d[3]]),
        u32::from_le_bytes([d[4], d[5], d[6], d[7]]),
    ]
}

/// Where a random value belongs: which sample of which frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub x: u32,
    pub y: u32,
    pub frame: u32,
    pub channel: u8,
}

impl Site {
    pub fn new(x: usize, y: usize, frame: u32, channel: usize) -> Self {
        Site {
            x: x as u32,
            y: y as u32,
            frame,
            channel: channel as u8,
        }
    }
}

/// One keyed random stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    key: [u32; 2],
}

const TWO_POW_52: f64 = 4_503_599_627_370_496.0;

/// 52 random bits as a number strictly inside (0, 1): (n + 0.5) / 2^52.
/// n + 0.5 is exact in a double for n < 2^52, so 0 and 1 never occur.
fn open_unit(hi: u32, lo: u32) -> f64 {
    let n = ((u64::from(hi) << 32) | u64::from(lo)) >> 12;
    (n as f64 + 0.5) / TWO_POW_52
}

impl Stream {
    pub fn new(key: [u32; 2]) -> Self {
        Stream { key }
    }

    pub fn key(&self) -> [u32; 2] {
        self.key
    }

    /// The key as 16 hex digits, word 0 first, as manifests record it.
    pub fn key_hex(&self) -> String {
        format!("{:08x}{:08x}", self.key[0], self.key[1])
    }

    /// The 128 random bits of one draw at one site.
    pub fn block(&self, site: Site, draw: u32) -> [u32; 4] {
        assert!(draw <= MAX_DRAW, "draw number {draw} exceeds 24 bits");
        let c3 = (u32::from(site.channel) << 24) | draw;
        philox4x32_10([site.x, site.y, site.frame, c3], self.key)
    }

    /// Two independent uniform numbers in (0, 1).
    pub fn uniform_pair(&self, site: Site, draw: u32) -> (f64, f64) {
        let b = self.block(site, draw);
        (open_unit(b[0], b[1]), open_unit(b[2], b[3]))
    }

    /// One uniform number in (0, 1).
    pub fn uniform(&self, site: Site, draw: u32) -> f64 {
        self.uniform_pair(site, draw).0
    }

    /// One standard normal number by the Box-Muller transform:
    /// z = sqrt(-2 ln u1) cos(2 pi u2). |z| cannot exceed sqrt(2 * 53 * ln 2) = 8.57.
    pub fn normal(&self, site: Site, draw: u32) -> f64 {
        let (u1, u2) = self.uniform_pair(site, draw);
        (-2.0 * libm::log(u1)).sqrt() * libm::cos(2.0 * std::f64::consts::PI * u2)
    }

    /// One Poisson count with mean `lambda`. Uses draws 0, 1, 2, ... of the site.
    pub fn poisson(&self, lambda: f64, site: Site) -> u64 {
        assert!(
            lambda.is_finite() && lambda >= 0.0,
            "Poisson mean must be finite and not negative, got {lambda}"
        );
        if lambda == 0.0 {
            0
        } else if lambda < 10.0 {
            self.poisson_inversion(lambda, site)
        } else {
            self.poisson_ptrs(lambda, site)
        }
    }

    /// Inversion: the smallest k whose cumulative probability reaches u.
    fn poisson_inversion(&self, lambda: f64, site: Site) -> u64 {
        let u = self.uniform(site, 0);
        let mut k = 0u64;
        let mut p = libm::exp(-lambda);
        let mut cdf = p;
        while u > cdf {
            k += 1;
            p *= lambda / k as f64;
            let next = cdf + p;
            if next == cdf {
                // The sum stopped growing just short of u: u is in the last
                // representable sliver of the tail.
                break;
            }
            cdf = next;
        }
        k
    }

    /// Hormann's transformed rejection (PTRS, 1993), for lambda >= 10. The steps
    /// and local names follow NumPy's `random_poisson_ptrs` (BSD 3-Clause; the
    /// notice is in `THIRD-PARTY-NOTICES.md`).
    fn poisson_ptrs(&self, lambda: f64, site: Site) -> u64 {
        let slam = lambda.sqrt();
        let loglam = libm::log(lambda);
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        let mut draw = 0u32;
        loop {
            let (u1, v) = self.uniform_pair(site, draw);
            draw += 1;
            let u = u1 - 0.5;
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if us >= 0.07 && v <= vr {
                return k as u64;
            }
            if k < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            let lhs = libm::log(v) + libm::log(inv_alpha) - libm::log(a / (us * us) + b);
            let rhs = -lambda + k * loglam - libm::lgamma(k + 1.0);
            if lhs <= rhs {
                return k as u64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Random123's kat_vectors file, philox4x32 with 10 rounds.
    #[test]
    fn philox_known_answers() {
        assert_eq!(
            philox4x32_10([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
        );
        assert_eq!(
            philox4x32_10(
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0]
            ),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    #[test]
    fn keys_match_an_independent_sha256() {
        // Worked out with Python's hashlib from the rule above the function, not with this crate.
        assert_eq!(
            derive_key(7, "item", 0, "noise"),
            [0xf250_3736, 0x6384_f8c6]
        );
        assert_eq!(
            derive_key(0x5eed, "disk", 3, "shot"),
            [0x80ac_2bde, 0x5323_231b]
        );
        assert_eq!(derive_key(u64::MAX, "", 0, ""), [0xbf36_05bc, 0x3362_c352]);
    }

    #[test]
    fn keys_separate_items_ops_and_purposes() {
        let base = derive_key(7, "item", 0, "noise");
        assert_eq!(base, derive_key(7, "item", 0, "noise"));
        assert_ne!(base, derive_key(8, "item", 0, "noise"));
        assert_ne!(base, derive_key(7, "item2", 0, "noise"));
        assert_ne!(base, derive_key(7, "item", 1, "noise"));
        assert_ne!(base, derive_key(7, "item", 0, "mask"));
        // "ab" + "c" must not collide with "a" + "bc": the id ends in a 0 byte.
        assert_ne!(derive_key(7, "ab", 0, "c"), derive_key(7, "a", 0, "bc"));
    }

    fn stream() -> Stream {
        Stream::new(derive_key(0x5eed, "rng-tests", 0, "t"))
    }

    fn sites(n: usize) -> impl Iterator<Item = Site> {
        (0..n).map(|i| Site::new(i % 512, i / 512, 0, 0))
    }

    #[test]
    fn uniform_is_open_and_flat() {
        let s = stream();
        let n = 200_000;
        let (mut sum, mut sum2) = (0.0, 0.0);
        let mut bins = [0u32; 16];
        for site in sites(n) {
            let (a, b) = s.uniform_pair(site, 0);
            for u in [a, b] {
                assert!(u > 0.0 && u < 1.0);
                sum += u;
                sum2 += u * u;
                bins[(u * 16.0) as usize] += 1;
            }
        }
        let m = 2.0 * n as f64;
        let mean = sum / m;
        let var = sum2 / m - mean * mean;
        // Standard errors: mean 0.00046, variance 0.00012. Limits sit at about 6 of them.
        assert!((mean - 0.5).abs() < 0.003, "mean {mean}");
        assert!((var - 1.0 / 12.0).abs() < 0.0008, "variance {var}");
        // Each of 16 bins expects 25000 with a standard deviation of 153.
        for (i, &c) in bins.iter().enumerate() {
            assert!((f64::from(c) - m / 16.0).abs() < 950.0, "bin {i}: {c}");
        }
    }

    #[test]
    fn normal_has_the_right_moments() {
        let s = stream();
        let n = 400_000;
        let (mut s1, mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0, 0.0);
        let mut inside_one = 0u32;
        for site in sites(n) {
            let z = s.normal(site, 0);
            s1 += z;
            s2 += z * z;
            s3 += z * z * z;
            s4 += z * z * z * z;
            if z.abs() < 1.0 {
                inside_one += 1;
            }
        }
        let n = n as f64;
        // Standard errors: mean 0.0016, variance 0.0022, third moment 0.0061,
        // fourth moment 0.0155, share within one sigma 0.00074.
        assert!((s1 / n).abs() < 0.01, "mean {}", s1 / n);
        assert!((s2 / n - 1.0).abs() < 0.014, "variance {}", s2 / n);
        assert!((s3 / n).abs() < 0.04, "third moment {}", s3 / n);
        assert!((s4 / n - 3.0).abs() < 0.1, "fourth moment {}", s4 / n);
        let share = f64::from(inside_one) / n;
        assert!(
            (share - 0.682_689_5).abs() < 0.0045,
            "share within one sigma {share}"
        );
    }

    // Neighbouring pixels, channels, frames and draws must not be correlated.
    #[test]
    fn neighbours_are_uncorrelated() {
        let s = stream();
        let n = 200_000usize;
        let shifts: [(&str, fn(Site) -> (Site, u32)); 5] = [
            ("x+1", |a| (Site { x: a.x + 1, ..a }, 0)),
            ("y+1", |a| (Site { y: a.y + 1, ..a }, 0)),
            ("frame+1", |a| {
                (
                    Site {
                        frame: a.frame + 1,
                        ..a
                    },
                    0,
                )
            }),
            ("channel+1", |a| {
                (
                    Site {
                        channel: a.channel + 1,
                        ..a
                    },
                    0,
                )
            }),
            ("draw+1", |a| (a, 1)),
        ];
        for (name, shift) in shifts {
            let mut acc = 0.0;
            for site in sites(n) {
                let (other, draw) = shift(site);
                acc += s.normal(site, 0) * s.normal(other, draw);
            }
            let corr = acc / n as f64;
            // Standard error 0.0022.
            assert!(corr.abs() < 0.014, "correlation with {name}: {corr}");
        }
    }

    fn poisson_pmf(lambda: f64, k: u64) -> f64 {
        libm::exp(-lambda + k as f64 * libm::log(lambda) - libm::lgamma(k as f64 + 1.0))
    }

    #[test]
    fn poisson_matches_mean_variance_and_pmf() {
        let s = stream();
        let n = 200_000usize;
        for lambda in [0.5, 3.0, 9.99, 10.0, 50.0, 1000.0] {
            let (mut s1, mut s2) = (0.0, 0.0);
            let mut counts = std::collections::BTreeMap::<u64, u32>::new();
            for site in sites(n) {
                let k = s.poisson(lambda, site);
                s1 += k as f64;
                s2 += (k * k) as f64;
                *counts.entry(k).or_default() += 1;
            }
            let nf = n as f64;
            let mean = s1 / nf;
            let var = s2 / nf - mean * mean;
            let se_mean = (lambda / nf).sqrt();
            let se_var = ((lambda + 2.0 * lambda * lambda) / nf).sqrt();
            assert!(
                (mean - lambda).abs() < 6.0 * se_mean,
                "lambda {lambda}: mean {mean}"
            );
            assert!(
                (var - lambda).abs() < 6.0 * se_var,
                "lambda {lambda}: variance {var}"
            );
            for (&k, &c) in &counts {
                let p = poisson_pmf(lambda, k);
                let se = (p * (1.0 - p) / nf).sqrt();
                let got = f64::from(c) / nf;
                assert!(
                    (got - p).abs() < 6.0 * se + 3.0 / nf,
                    "lambda {lambda}: P({k}) = {got}, expected {p}"
                );
            }
        }
        assert_eq!(s.poisson(0.0, Site::new(1, 2, 3, 0)), 0);
    }

    // The same site must give the same value on every call, and another key another field.
    #[test]
    fn values_depend_only_on_key_and_site() {
        let s = stream();
        let site = Site::new(123, 45, 6, 2);
        assert_eq!(s.normal(site, 0).to_bits(), s.normal(site, 0).to_bits());
        assert_eq!(s.poisson(37.5, site), s.poisson(37.5, site));
        let other = Stream::new(derive_key(0x5eed, "rng-tests", 1, "t"));
        let same = sites(1000)
            .filter(|&p| s.block(p, 0) == other.block(p, 0))
            .count();
        assert_eq!(same, 0);
    }

    // The moment checks above must be able to fail: a stream whose normals are
    // scaled by 1.05 is far outside the variance limit they use.
    #[test]
    fn variance_limit_rejects_a_five_percent_error() {
        let s = stream();
        let n = 400_000;
        let s2: f64 = sites(n).map(|p| (1.05 * s.normal(p, 0)).powi(2)).sum();
        assert!((s2 / n as f64 - 1.0).abs() > 0.014);
    }
}
