//! Comparisons of eight values at once, with each target's vector
//! instructions, answering as `Halves`. Where a target has none,
//! `EIGHT_AT_A_TIME` is false and filters don't call them.

// Only to call functions that need a target's features, from where the
// build has them.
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
    imp::in_range(cells, lo, span)
}

/// Which of `indices` are `index`.
#[inline]
pub(crate) fn equal(indices: &[u32; 8], index: u32) -> Halves {
    imp::equal(indices, index)
}

/// AVX2: four lanes a register. Its comparisons are signed, so the unsigned
/// one flips each top bit first.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod imp {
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
mod imp {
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
mod imp {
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
mod imp {
    pub(super) fn in_range(_: &[i64; 8], _: i64, _: u64) -> super::Halves {
        failed!()
    }

    pub(super) fn equal(_: &[u32; 8], _: u32) -> super::Halves {
        failed!()
    }
}
