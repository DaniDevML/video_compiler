//! Reed-Solomon over GF(2^8), systematic, generator roots from alpha^1.
//!
//! A direct port of native/rs.c, which bench/test_rs_native.py already pins
//! against galois over randomised error patterns. The algorithm is unchanged
//! on purpose: this is the piece that has to agree bit for bit with videos
//! that are already uploaded, so it is not the place to be clever.
//!
//! Codeword layout: cw[0..n-1], where cw[i] is the coefficient of x^(n-1-i).

use crate::gf::tables;

pub const MAXN: usize = 255;
pub const MAXROOTS: usize = 64;
const SLEN: usize = MAXROOTS + 2;

/// Decode one codeword in place.
///
/// Returns the number of symbols corrected, or -1 if the codeword is beyond
/// the code's capability, in which case it is left untouched.
pub fn decode_one(cw: &mut [u8], n: usize, nroots: usize) -> i32 {
    let g = tables();
    let t = nroots / 2;

    // Syndromes: S_j = r(alpha^(1+j)), Horner over x^(n-1-i).
    let mut synd = [0u8; MAXROOTS];
    let mut any = false;
    for j in 0..nroots {
        let root = g.exp[(j + 1) % 255];
        let mut acc = 0u8;
        for i in 0..n {
            acc = g.mul(acc, root) ^ cw[i];
        }
        synd[j] = acc;
        if acc != 0 {
            any = true;
        }
    }
    if !any {
        return 0; // clean
    }

    // Berlekamp-Massey. Fixed-length polynomials over the whole working
    // degree, so no term can be dropped by a length bookkeeping slip -- the
    // bug this very code had once, which produced plausible-looking but wrong
    // corrections.
    let mut sigma = [0u8; SLEN];
    let mut prev = [0u8; SLEN];
    let mut tmp = [0u8; SLEN];
    sigma[0] = 1;
    prev[0] = 1;
    let mut l: usize = 0;
    let mut m: usize = 1;
    let mut b: u8 = 1;

    for r in 0..nroots {
        let mut delta = synd[r];
        for i in 1..=l {
            delta ^= g.mul(sigma[i], synd[r - i]);
        }

        if delta == 0 {
            m += 1;
        } else {
            tmp.copy_from_slice(&sigma);
            let coef = g.div(delta, b);
            let mut i = 0;
            while i + m < SLEN {
                sigma[i + m] ^= g.mul(coef, prev[i]);
                i += 1;
            }
            if 2 * l <= r {
                l = r + 1 - l;
                prev.copy_from_slice(&tmp);
                b = delta;
                m = 1;
            } else {
                m += 1;
            }
        }
    }

    if l > t {
        return -1; // more errors than correctable
    }
    let sigma_len = l + 1;

    // Chien search. Index i is x^(n-1-i); it is in error when
    // sigma(alpha^-(n-1-i)) == 0.
    let mut pos = [0usize; MAXROOTS];
    let mut nerr = 0usize;
    for i in 0..n {
        let exp_i = (n - 1 - i) % 255;
        let xinv = g.exp[(255 - exp_i) % 255];
        let mut acc = 0u8;
        for k in (0..sigma_len).rev() {
            acc = g.mul(acc, xinv) ^ sigma[k];
        }
        if acc == 0 {
            if nerr >= t {
                return -1;
            }
            pos[nerr] = i;
            nerr += 1;
        }
    }
    if nerr != l {
        return -1; // locator degree must match the roots found
    }

    // Forney: omega(x) = S(x) * sigma(x) mod x^nroots
    let mut omega = [0u8; SLEN];
    for i in 0..nroots {
        let mut acc = 0u8;
        let mut j = 0;
        while j <= i && j < sigma_len {
            acc ^= g.mul(sigma[j], synd[i - j]);
            j += 1;
        }
        omega[i] = acc;
    }

    for e in 0..nerr {
        let exp_i = (n - 1 - pos[e]) % 255;
        let xinv = g.exp[(255 - exp_i) % 255]; // X_i^-1

        let mut num = 0u8;
        for k in (0..nroots).rev() {
            num = g.mul(num, xinv) ^ omega[k];
        }

        // Over GF(2^m) the even-index terms of the formal derivative vanish,
        // leaving sigma'(x) = sum_{k odd} sigma[k] x^(k-1).
        let mut den = 0u8;
        let mut k = 1;
        while k < sigma_len {
            den ^= g.mul(sigma[k], g.pow(xinv, (k - 1) as i32));
            k += 2;
        }
        if den == 0 {
            return -1;
        }

        // e_i = X_i^(1-c) * omega(X_i^-1) / sigma'(X_i^-1). Generator roots
        // start at alpha^1 (galois's default c=1), so X_i^(1-c) = 1 drops out.
        cw[pos[e]] ^= g.div(num, den);
    }

    // Verify: the syndromes must now be zero. This is what turns a wrong
    // correction into a reported failure instead of silent corruption.
    for j in 0..nroots {
        let root = g.exp[(j + 1) % 255];
        let mut acc = 0u8;
        for i in 0..n {
            acc = g.mul(acc, root) ^ cw[i];
        }
        if acc != 0 {
            return -1;
        }
    }
    nerr as i32
}

/// g(x) = prod_{j=0}^{nroots-1} (x + alpha^(1+j)), with g[0] the x^nroots
/// coefficient.
pub fn gen_poly(nroots: usize, g_out: &mut [u8]) {
    let g = tables();
    for v in g_out[..=nroots].iter_mut() {
        *v = 0;
    }
    g_out[0] = 1;
    let mut deg = 0usize;
    for j in 0..nroots {
        let root = g.exp[(j + 1) % 255];
        deg += 1;
        let mut i = deg;
        while i > 0 {
            g_out[i] = g_out[i - 1] ^ g.mul(g_out[i], root);
            i -= 1;
        }
        g_out[0] = g.mul(g_out[0], root);
    }
    g_out[..=nroots].reverse();
}

/// Systematic encode of one message into a full codeword.
pub fn encode_one(msg: &[u8], cw: &mut [u8], n: usize, nroots: usize, gpoly: &[u8]) {
    let g = tables();
    let k = n - nroots;
    let mut par = [0u8; MAXROOTS];

    for i in 0..k {
        cw[i] = msg[i];
        let fb = msg[i] ^ par[0];
        for j in 0..nroots - 1 {
            par[j] = par[j + 1] ^ g.mul(fb, gpoly[j + 1]);
        }
        par[nroots - 1] = g.mul(fb, gpoly[nroots]);
    }
    cw[k..n].copy_from_slice(&par[..nroots]);
}
