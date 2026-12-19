//! GF(2^8) arithmetic for the RS(255, k) codes this project uses.
//!
//! The field must match `galois.ReedSolomon(255, k)` exactly, because videos
//! already on YouTube were encoded with it: primitive polynomial
//! x^8+x^4+x^3+x^2+1 (0x11D), primitive element alpha = 2.
//!
//! The tables are built once at first use. `EXP` is duplicated to 512 entries
//! so an index sum of two logs (each at most 254) needs no modulo.

pub const GF_POLY: u16 = 0x11D;

pub struct Tables {
    pub exp: [u8; 512],
    pub log: [u8; 256],
}

impl Tables {
    fn new() -> Self {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        for i in 0..255 {
            exp[i] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= GF_POLY;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        log[0] = 0; // never used; log(0) is undefined
        Tables { exp, log }
    }

    #[inline(always)]
    pub fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }

    #[inline(always)]
    pub fn div(&self, a: u8, b: u8) -> u8 {
        if a == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + 255 - self.log[b as usize] as usize]
        }
    }

    #[inline(always)]
    pub fn pow(&self, a: u8, n: i32) -> u8 {
        if a == 0 {
            return 0;
        }
        let mut e = (self.log[a as usize] as i32 * n) % 255;
        if e < 0 {
            e += 255;
        }
        self.exp[e as usize]
    }
}

// OnceLock keeps the one-time init race-free without the `gf_ready` flag the
// C version carries, which was only safe because every caller happened to
// initialise before threading.
static TABLES: std::sync::OnceLock<Tables> = std::sync::OnceLock::new();

#[inline]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(Tables::new)
}
