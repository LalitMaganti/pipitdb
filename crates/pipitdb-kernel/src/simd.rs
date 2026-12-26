//! Target-specific vector instructions: eight-lane comparisons, short-list
//! membership, and 32-byte pair matching for `LIKE`.

// Only to call intrinsics that need a target's features, from where the build
// has them.
#![allow(unsafe_code)]

/// Whether this target compares eight values at once.
pub(crate) const EIGHT_AT_A_TIME: bool = cfg!(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
));

/// Which of eight values a comparison is true for: the first four's as the
/// low four bits of one byte, bit `j` for the value at `at + j`, and the
/// last four's of the other. Selections write each four's rows apart, so
/// they're never packed into one byte only to be split again.
pub(crate) type Halves = (u8, u8);

/// Which of `cells` are in `lo..=lo + span`, taken as
/// `(cell - lo) as u64 <= span`.
#[inline]
pub(crate) fn in_range(cells: &[i64; 8], lo: i64, span: u64) -> Halves {
    eight::in_range(cells, lo, span)
}

/// Which of `indices` are `index`.
#[inline]
pub(crate) fn equal(indices: &[u32; 8], index: u32) -> Halves {
    eight::equal(indices, index)
}

/// Whether `cell` is one of `list`, whose length is a multiple of 4.
#[inline]
pub(crate) fn listed<const N: usize>(list: &[i64; N], cell: i64) -> bool {
    const { assert!(N.is_multiple_of(4)) };
    list_match::listed(list, cell)
}

/// Scans `text` in 32-byte blocks for places where `first` and `last` appear
/// `gap` bytes apart, calling `matches(candidate)` on each hit. Returns
/// `Ok(candidate)` on the first match, or `Err(next_at)` where scalar tail
/// scanning should resume.
#[inline]
pub(crate) fn find_pair_blocks(
    text: &[u8],
    gap: usize,
    first: u8,
    last: u8,
    mut matches: impl FnMut(usize) -> bool,
) -> Result<usize, usize> {
    let mut at = 0;
    // Where a block's last byte, `gap` on, is still in `text`.
    let blocks_end = text.len().saturating_sub(gap + 31);
    while at < blocks_end {
        // SAFETY: `at + gap + 32` is at most `text.len()`, so both 32-byte
        // blocks are in bounds.
        let (firsts, lasts) = unsafe {
            let block = |offset: usize| &*text.as_ptr().add(offset).cast::<[u8; 32]>();
            (block(at), block(at + gap))
        };
        let mut found = pairs::pairs(firsts, lasts, first, last);
        while found != 0 {
            let candidate = at + found.trailing_zeros() as usize;
            if matches(candidate) {
                return Ok(candidate);
            }
            found &= found - 1;
        }
        at += 32;
    }
    Err(at)
}

/// AVX2: four 64-bit lanes a register. Its comparisons are signed, so the
/// unsigned one flips each top bit first.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod eight {
    use core::arch::x86_64::{
        __m256i, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi64,
        _mm256_loadu_si256, _mm256_movemask_pd, _mm256_movemask_ps, _mm256_set1_epi32,
        _mm256_set1_epi64x, _mm256_sub_epi64, _mm256_xor_si256,
    };

    /// The halves of `byte`, the bits of eight values.
    #[inline]
    fn halves(byte: u8) -> super::Halves {
        (byte & 15, byte >> 4)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn in_range_with(cells: &[i64; 8], lo: i64, span: u64) -> super::Halves {
        let top = _mm256_set1_epi64x(i64::MIN);
        let lo = _mm256_set1_epi64x(lo);
        let span = _mm256_xor_si256(_mm256_set1_epi64x(span.cast_signed()), top);
        let outside = |at: usize| {
            // SAFETY: an unaligned load of four of the eight, `at` being 0 or
            // 4.
            #[expect(clippy::cast_ptr_alignment, reason = "an unaligned load")]
            let keys = unsafe { _mm256_loadu_si256(cells.as_ptr().add(at).cast::<__m256i>()) };
            let offsets = _mm256_xor_si256(_mm256_sub_epi64(keys, lo), top);
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(offsets, span)))
        };
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "4 bits")]
        let inside = |at| (outside(at) ^ 15) as u8;
        (inside(0), inside(4))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn equal_with(i: &[u32; 8], index: u32) -> super::Halves {
        // SAFETY: an unaligned load of the eight.
        #[expect(clippy::cast_ptr_alignment, reason = "an unaligned load")]
        let eight = unsafe { _mm256_loadu_si256(i.as_ptr().cast::<__m256i>()) };
        let equal = _mm256_cmpeq_epi32(eight, _mm256_set1_epi32(index.cast_signed()));
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "8 bits")]
        let byte = _mm256_movemask_ps(_mm256_castsi256_ps(equal)) as u8;
        halves(byte)
    }

    #[inline]
    pub(super) fn in_range(cells: &[i64; 8], lo: i64, span: u64) -> super::Halves {
        // SAFETY: the build has avx2, or this wouldn't be compiled.
        unsafe { in_range_with(cells, lo, span) }
    }

    #[inline]
    pub(super) fn equal(indices: &[u32; 8], index: u32) -> super::Halves {
        // SAFETY: as above.
        unsafe { equal_with(indices, index) }
    }
}

/// NEON: two 64-bit lanes a register, with unsigned comparisons. It has no
/// instruction gathering a bit a lane, so each lane's mask is narrowed to a
/// byte, kept to its own bit, and the bytes added across.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod eight {
    use core::arch::aarch64::{
        uint8x8_t, vaddv_u8, vand_u8, vceqq_u32, vcleq_u64, vcombine_u16, vcombine_u32,
        vcombine_u64, vcreate_u8, vcreate_u64, vdupq_n_s64, vdupq_n_u32, vdupq_n_u64, vmovn_u16,
        vmovn_u32, vmovn_u64, vreinterpretq_s64_u64, vreinterpretq_u32_u64, vreinterpretq_u64_s64,
        vsubq_s64,
    };

    /// The halves of `byte`, the bits of eight values.
    #[inline]
    fn halves(byte: u8) -> super::Halves {
        (byte & 15, byte >> 4)
    }

    /// Each of eight bytes, all ones or all zeros, as one bit of a byte: byte
    /// `j` kept to bit `j`, and the bytes added across.
    #[inline]
    #[target_feature(enable = "neon")]
    fn bits(eight: uint8x8_t) -> u8 {
        vaddv_u8(vand_u8(eight, vcreate_u8(0x8040_2010_0804_0201)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn in_range_with(cells: &[i64; 8], lo: i64, span: u64) -> super::Halves {
        let lo = vdupq_n_s64(lo);
        let span = vdupq_n_u64(span);
        let two = |at: usize| {
            let (a, b) = (cells[at].cast_unsigned(), cells[at + 1].cast_unsigned());
            let keys = vreinterpretq_s64_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b)));
            let offsets = vreinterpretq_u64_s64(vsubq_s64(keys, lo));
            vmovn_u64(vcleq_u64(offsets, span))
        };
        let four = |at: usize| vmovn_u32(vcombine_u32(two(at), two(at + 2)));
        halves(bits(vmovn_u16(vcombine_u16(four(0), four(4)))))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn equal_with(indices: &[u32; 8], index: u32) -> super::Halves {
        let index = vdupq_n_u32(index);
        let four = |at: usize| {
            let pair = |j: usize| u64::from(indices[j]) | u64::from(indices[j + 1]) << 32;
            let keys = vreinterpretq_u32_u64(vcombine_u64(
                vcreate_u64(pair(at)),
                vcreate_u64(pair(at + 2)),
            ));
            vmovn_u32(vceqq_u32(keys, index))
        };
        halves(bits(vmovn_u16(vcombine_u16(four(0), four(4)))))
    }

    #[inline]
    pub(super) fn in_range(cells: &[i64; 8], lo: i64, span: u64) -> super::Halves {
        // SAFETY: the build has neon, or this wouldn't be compiled.
        unsafe { in_range_with(cells, lo, span) }
    }

    #[inline]
    pub(super) fn equal(indices: &[u32; 8], index: u32) -> super::Halves {
        // SAFETY: as above.
        unsafe { equal_with(indices, index) }
    }
}

/// wasm's 128-bit SIMD: two 64-bit lanes a register, compared signed, so the
/// unsigned comparison flips each top bit first.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod eight {
    use core::arch::wasm32::{
        i32x4_bitmask, i32x4_eq, i64x2, i64x2_bitmask, i64x2_gt, i64x2_splat, i64x2_sub, u32x4,
        u32x4_splat, v128_not, v128_xor,
    };

    #[inline]
    pub(super) fn in_range(cells: &[i64; 8], lo: i64, span: u64) -> super::Halves {
        let top = i64x2_splat(i64::MIN);
        let lo = i64x2_splat(lo);
        let span = v128_xor(i64x2_splat(span.cast_signed()), top);
        let two = |at: usize| {
            let keys = i64x2(cells[at], cells[at + 1]);
            let offsets = v128_xor(i64x2_sub(keys, lo), top);
            i64x2_bitmask(v128_not(i64x2_gt(offsets, span)))
        };
        (two(0) | two(2) << 2, two(4) | two(6) << 2)
    }

    #[inline]
    pub(super) fn equal(indices: &[u32; 8], index: u32) -> super::Halves {
        let index = u32x4_splat(index);
        let four = |at: usize| {
            let eight = u32x4(indices[at], indices[at + 1], indices[at + 2], indices[at + 3]);
            i32x4_bitmask(i32x4_eq(eight, index))
        };
        (four(0), four(4))
    }
}

/// Anywhere else: not called, as `EIGHT_AT_A_TIME` is false, but defined so
/// callers compile everywhere.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
)))]
mod eight {
    pub(super) fn in_range(_: &[i64; 8], _: i64, _: u64) -> super::Halves {
        failed!()
    }

    pub(super) fn equal(_: &[u32; 8], _: u32) -> super::Halves {
        failed!()
    }
}

/// Short-list membership with each target's vector instructions.
mod list_match {
    /// AVX2: four values a register.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    pub(super) fn listed<const N: usize>(list: &[i64; N], cell: i64) -> bool {
        use core::arch::x86_64::{
            __m256i, _mm256_cmpeq_epi64, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi64x,
            _mm256_setzero_si256, _mm256_testz_si256,
        };
        // SAFETY: the build has AVX2, and each load reads 4 values of `list`.
        unsafe {
            let cell = _mm256_set1_epi64x(cell);
            let mut found = _mm256_setzero_si256();
            for four in list.as_chunks::<4>().0 {
                #[expect(clippy::cast_ptr_alignment, reason = "an unaligned load")]
                let four = _mm256_loadu_si256(four.as_ptr().cast::<__m256i>());
                found = _mm256_or_si256(found, _mm256_cmpeq_epi64(four, cell));
            }
            _mm256_testz_si256(found, found) == 0
        }
    }

    /// NEON: two values a register.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    pub(super) fn listed<const N: usize>(list: &[i64; N], cell: i64) -> bool {
        use core::arch::aarch64::{
            vceqq_s64, vdupq_n_s64, vdupq_n_u64, vld1q_s64, vmaxvq_u32, vorrq_u64,
            vreinterpretq_u32_u64,
        };
        // SAFETY: NEON is part of aarch64, and each load reads 2 values of
        // `list`.
        unsafe {
            let cell = vdupq_n_s64(cell);
            let mut found = vdupq_n_u64(0);
            for two in list.as_chunks::<2>().0 {
                found = vorrq_u64(found, vceqq_s64(vld1q_s64(two.as_ptr()), cell));
            }
            vmaxvq_u32(vreinterpretq_u32_u64(found)) != 0
        }
    }

    /// Anywhere else, wasm included: compared one by one, without a branch.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
    )))]
    #[inline]
    #[expect(clippy::needless_bitwise_bool, reason = "without a branch")]
    pub(super) fn listed<const N: usize>(list: &[i64; N], cell: i64) -> bool {
        list.iter().fold(false, |found, &value| found | (value == cell))
    }
}

/// Which places of a block of 32 bytes hold a pair of bytes, compared with
/// every byte at once with each target's vector instructions.
mod pairs {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    pub(super) fn pairs(firsts: &[u8; 32], lasts: &[u8; 32], first: u8, last: u8) -> u32 {
        use core::arch::x86_64::{
            __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
            _mm256_set1_epi8,
        };
        // SAFETY: the build has AVX2, and the loads read the blocks' 32 bytes.
        unsafe {
            let equal = |block: &[u8; 32], byte: u8| {
                #[expect(clippy::cast_ptr_alignment, reason = "an unaligned load")]
                let bytes = _mm256_loadu_si256(block.as_ptr().cast::<__m256i>());
                _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(byte.cast_signed()))
            };
            let both = _mm256_and_si256(equal(firsts, first), equal(lasts, last));
            _mm256_movemask_epi8(both).cast_unsigned()
        }
    }

    /// Anywhere else: a fold the compiler can vectorize.
    #[cfg(not(any(all(target_arch = "x86_64", target_feature = "avx2"), target_arch = "wasm32")))]
    #[inline]
    pub(super) fn pairs(firsts: &[u8; 32], lasts: &[u8; 32], first: u8, last: u8) -> u32 {
        let places = firsts.iter().zip(lasts).enumerate();
        places.fold(0, |found, (i, (&a, &b))| found | u32::from(a == first && b == last) << i)
    }

    /// Wasm with SIMD: 16 places at a time.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    pub(super) fn pairs(firsts: &[u8; 32], lasts: &[u8; 32], first: u8, last: u8) -> u32 {
        use core::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128, v128_and, v128_load};
        let half = |h: usize| {
            // SAFETY: the loads read 16 of the blocks' 32 bytes.
            let (a, b) = unsafe {
                #[expect(clippy::cast_ptr_alignment, reason = "wasm's loads are unaligned")]
                let load = |block: &[u8; 32]| v128_load(block.as_ptr().add(16 * h).cast::<v128>());
                (load(firsts), load(lasts))
            };
            let both = v128_and(u8x16_eq(a, u8x16_splat(first)), u8x16_eq(b, u8x16_splat(last)));
            u32::from(u8x16_bitmask(both))
        };
        half(0) | half(1) << 16
    }

    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    pub(super) use swar::pairs;

    /// Eight bytes at a time in a `u64`, for wasm without SIMD, where the
    /// fold runs a byte at a time.
    #[cfg_attr(
        not(any(all(target_arch = "wasm32", not(target_feature = "simd128")), test)),
        expect(dead_code, reason = "wasm without SIMD only")
    )]
    pub(super) mod swar {
        const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;

        #[inline]
        pub(in super::super) fn pairs(
            firsts: &[u8; 32],
            lasts: &[u8; 32],
            first: u8,
            last: u8,
        ) -> u32 {
            let mut found = 0;
            for w in 0..4 {
                let both =
                    zeros(word(firsts, w) ^ splat(first)) & zeros(word(lasts, w) ^ splat(last));
                let bits = ((both >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32;
                found |= bits << (8 * w);
            }
            found
        }

        /// The top bit of each byte of `v` that is zero.
        #[inline]
        fn zeros(v: u64) -> u64 {
            !(((v & LOW7) + LOW7) | v | LOW7)
        }

        #[inline]
        fn splat(byte: u8) -> u64 {
            u64::from(byte) * 0x0101_0101_0101_0101
        }

        #[inline]
        fn word(block: &[u8; 32], w: usize) -> u64 {
            let mut bytes = [0; 8];
            bytes.copy_from_slice(at!(block, 8 * w..8 * w + 8));
            u64::from_le_bytes(bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_finds_what_a_fold_does() {
        let mut seed = 1u64;
        for _ in 0..10_000 {
            let mut firsts = [0u8; 32];
            let mut lasts = [0u8; 32];
            for b in firsts.iter_mut().chain(lasts.iter_mut()) {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                *b = [b'a', b'b', 0, 0x80, 0xff][(seed >> 60) as usize % 5];
            }
            for (first, last) in [(b'a', b'b'), (0, 0x80), (0xff, b'a')] {
                let want = (0..32)
                    .fold(0u32, |f, i| f | u32::from(firsts[i] == first && lasts[i] == last) << i);
                assert_eq!(pairs::swar::pairs(&firsts, &lasts, first, last), want);
            }
        }
    }
}
