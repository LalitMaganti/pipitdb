//! Matching strings with SQL's `LIKE` patterns, where `%` is any run of bytes
//! and `_` is any one UTF-8 character. A pattern without `_` is matched as
//! Perfetto's `GlobMatcher` matches globs: it's split at each `%` into
//! segments, the first must start the string, the last must end it, and
//! the others are found in order between. There's no escape character, as
//! in DuckDB by default.

#![allow(unsafe_code)]

use core::cell::Cell;

/// How to match strings with `pattern`: as `like`, or as `like_characters`
/// if `pattern` has a `_`, whose matches can be of different lengths.
pub fn matcher(pattern: &[u8]) -> fn(&[u8], &[u8]) -> bool {
    if pattern.contains(&b'_') { like_characters } else { like }
}

/// Whether `text` matches `pattern`, which has no `_`.
#[inline(never)]
fn like(text: &[u8], pattern: &[u8]) -> bool {
    let mut segments = pattern.split(|&byte| byte == b'%');
    let Some(first) = segments.next() else { failed!() };
    if !starts_with(text, first) {
        return false;
    }
    let rest = at!(text, first.len()..);
    let Some(last) = segments.next_back() else {
        return rest.is_empty();
    };
    let Some(mut middle) = rest.len().checked_sub(last.len()).map(|end| at!(rest, ..end)) else {
        return false;
    };
    if !starts_with(at!(rest, middle.len()..), last) {
        return false;
    }
    for segment in segments {
        let Some(at) = find(middle, segment) else { return false };
        middle = at!(middle, at + segment.len()..);
    }
    true
}

/// Whether `text` matches `pattern`, a character at a time: `%` takes one
/// byte more each time what follows it fails to match.
#[inline(never)]
fn like_characters(text: &[u8], pattern: &[u8]) -> bool {
    let next = |mut at: usize| {
        at += 1;
        while text.get(at).is_some_and(|&byte| continues(byte)) {
            at += 1;
        }
        at
    };
    let (mut t, mut p, mut star) = (0, 0, None);
    while t < text.len() {
        match pattern.get(p) {
            Some(b'%') => {
                star = Some((p + 1, t));
                p += 1;
                continue;
            }
            Some(b'_') => {
                (t, p) = (next(t), p + 1);
                continue;
            }
            Some(&want) if want == *at!(text, t) => {
                (t, p) = (t + 1, p + 1);
                continue;
            }
            _ => {}
        }
        let Some((after, from)) = star else { return false };
        (t, p, star) = (from + 1, after, Some((after, from + 1)));
    }
    at!(pattern, p..).iter().all(|&byte| byte == b'%')
}

/// Whether `byte` continues a UTF-8 character, rather than starting one.
fn continues(byte: u8) -> bool {
    byte & 0xc0 == 0x80
}

/// The middle of a pattern `%middle%`, if the middle has no `%` or `_`: the
/// strings it matches are those containing the middle.
pub fn contained(pattern: &[u8]) -> Option<&[u8]> {
    let middle = pattern.strip_prefix(b"%")?.strip_suffix(b"%")?;
    let plain = !middle.is_empty() && !middle.iter().any(|&byte| byte == b'%' || byte == b'_');
    plain.then_some(middle)
}

/// Which strings of one buffer contain a needle. Each search runs on past
/// the string it's for, to the needle's next place, which answers every
/// string between: strings in order, as a page's are, are searched in one
/// pass, not one each, as Pivot's `NeedleSearcher` does.
pub struct Contains<'a> {
    /// The strings' bytes.
    bytes: &'a [u8],
    /// What it searches for.
    needle: &'a [u8],
    /// Where the last search started.
    from: Cell<usize>,
    /// Where the last search ended: the needle's first place after `from`
    /// is `next`, if it's before here.
    until: Cell<usize>,
    /// The needle's first place after `from`, or `usize::MAX` if it isn't
    /// before `until`.
    next: Cell<usize>,
}

impl<'a> Contains<'a> {
    /// How far a search goes past the string it's for, which bounds what a
    /// batch's last search reads past its last string.
    const AHEAD: usize = 4096;

    pub fn new(bytes: &'a [u8], needle: &'a [u8]) -> Self {
        check!(!needle.is_empty());
        let (from, until, next) = (Cell::new(usize::MAX), Cell::new(0), Cell::new(usize::MAX));
        Contains { bytes, needle, from, until, next }
    }

    /// Whether `text`, a string in the bytes, contains the needle.
    #[inline(never)]
    pub fn within(&self, text: &[u8]) -> bool {
        let start = text.as_ptr().addr().wrapping_sub(self.bytes.as_ptr().addr());
        let end = start.wrapping_add(text.len());
        check!(start <= end && end <= self.bytes.len());
        let next = self.next.get();
        let known = self.from.get() <= start
            && if next == usize::MAX { end <= self.until.get() } else { next >= start };
        if !known {
            let until = end.max(start.saturating_add(Self::AHEAD).min(self.bytes.len()));
            let found = find(at!(self.bytes, start..until), self.needle);
            self.from.set(start);
            self.until.set(until);
            self.next.set(found.map_or(usize::MAX, |at| start + at));
        }
        self.next.get().saturating_add(self.needle.len()) <= end
    }
}

/// Whether `text` starts with `segment`, compared inline rather than with a
/// call to `memcmp`, as segments are short.
fn starts_with(text: &[u8], segment: &[u8]) -> bool {
    text.len() >= segment.len() && text.iter().zip(segment).all(|(&byte, &want)| byte == want)
}

/// Where `segment` first starts in `text`. It's looked for where its first
/// and last bytes are, 32 places at a time, so a common first byte alone
/// doesn't stop the search at each.
fn find(text: &[u8], segment: &[u8]) -> Option<usize> {
    let starts = text.len().checked_sub(segment.len())?;
    let (Some(&first), Some(&last)) = (segment.first(), segment.last()) else {
        return Some(0);
    };
    let gap = segment.len() - 1;
    let mut at = 0;
    // Where a block's last byte, `gap` on, is still in `text`.
    let blocks_end = text.len().saturating_sub(gap + 31);
    while at < blocks_end {
        // SAFETY: `at + gap + 32` is at most `text.len()`, so both blocks
        // are in it.
        let (firsts, lasts) = unsafe {
            let block = |at: usize| &*text.as_ptr().add(at).cast::<[u8; 32]>();
            (block(at), block(at + gap))
        };
        let mut found = block::pairs(firsts, lasts, first, last);
        while found != 0 {
            let candidate = at + found.trailing_zeros() as usize;
            if starts_with(at!(text, candidate..), segment) {
                return Some(candidate);
            }
            found &= found - 1;
        }
        at += 32;
    }
    while at <= starts {
        at += at!(text, at..=starts).iter().position(|&byte| byte == first)?;
        if starts_with(at!(text, at..), segment) {
            return Some(at);
        }
        at += 1;
    }
    None
}

/// Which places of a block of 32 bytes hold a pair of bytes, compared with
/// every byte at once with each target's vector instructions. Left to
/// itself, the compiler vectorizes the comparison or not depending on what
/// it's inlined into.
mod block {
    /// Which of 32 places hold `first`, and `last` the same distance on,
    /// in `firsts` and `lasts`: a bit each.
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
    fn matches_as_sql_does() {
        let cases: &[(&str, &str, bool)] = &[
            ("google", "google", true),
            ("google", "goog", false),
            ("www.google.com", "%google%", true),
            ("www.yandex.ru", "%google%", false),
            ("google.com", "google%", true),
            ("x.google", "%google", true),
            ("x.google.y", "%google", false),
            ("abc", "a_c", true),
            ("abbc", "a_c", false),
            ("a.b.c", "%.%.%", true),
            ("a.b", "%.%.%", false),
            ("ab", "a%%b", true),
            ("aXbYc", "a%b%c", true),
            ("acb", "a%b%c", false),
            ("", "%", true),
            ("", "", true),
            ("a", "", false),
            ("ab", "%ab%b", false),
            // The first byte, again and again before the match, and in a long
            // string past the first block.
            ("gggoogle", "%google%", true),
            ("googoogle", "%google", true),
            ("________________________________________google", "%google%", true),
            ("________________________________________googl", "%google%", false),
            // Found by its first and last bytes, 32 places at a time: across
            // blocks, among false starts, with `_`s, and in the bytes after.
            ("gegegegegegegegegegegegegegegegegegegegegegegegegegegegegegoogle", "%google%", true),
            ("gegegegegegegegegegegegegegegegegegegegegegegegegegegegegegoogl", "%google%", false),
            ("______________________________google____________________________", "%google%", true),
            ("_______________________________________________________goxgle__", "%go_gle%", true),
            ("_______________________________________________________googlx__", "%googl_%", true),
            ("_______________________________________________________xoogle__", "%_oogle%", true),
            ("________________________________________________________________", "%_x%", false),
            // Found by fuzzing: `_` is one character, of however many bytes.
            ("é", "_", true),
            ("é", "__", false),
            ("日本", "__", true),
            ("aé", "%a_", true),
            ("éa", "_%a", true),
            ("xaéb", "%a_b%", true),
            ("xaéb", "%a__b%", false),
        ];
        for &(text, pattern, expected) in cases {
            assert_eq!(
                matcher(pattern.as_bytes())(text.as_bytes(), pattern.as_bytes()),
                expected,
                "{text} LIKE {pattern}"
            );
        }
    }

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
                assert_eq!(block::swar::pairs(&firsts, &lasts, first, last), want);
            }
        }
    }

    #[test]
    fn contains_as_like_does() {
        assert_eq!(contained(b"%google%"), Some(&b"google"[..]));
        assert_eq!(contained(b"%goo_le%"), None);
        assert_eq!(contained(b"%a%b%"), None);
        assert_eq!(contained(b"%%"), None);
        assert_eq!(contained(b"google%"), None);

        // Strings back to back, one with the needle across its end, then
        // one past a search's reach, then the same again out of order.
        let mut bytes = alloc::vec::Vec::from(&b"xgooglexgoogxgooglexx"[..]);
        bytes.extend([b'_'; 2 * Contains::AHEAD]);
        bytes.extend(b"google");
        let ranges =
            [0..8, 8..12, 12..14, 14..21, 21..bytes.len() - 6, bytes.len() - 7..bytes.len()];
        let mut order: alloc::vec::Vec<usize> = (0..ranges.len()).collect();
        order.extend([5, 0, 3, 1, 4, 2]);
        let contains = Contains::new(&bytes, b"google");
        for i in order {
            let range = ranges[i].clone();
            let expected = like(&bytes[range.clone()], b"%google%");
            assert_eq!(contains.within(&bytes[range.clone()]), expected, "{range:?}");
        }
    }

    /// Whether `text` matches `pattern`, by dynamic programming: `%` any
    /// bytes, `_` one character.
    fn naive(text: &[u8], pattern: &[u8]) -> bool {
        let mut row = alloc::vec![false; text.len() + 1];
        row[0] = true;
        for &want in pattern {
            let mut next = alloc::vec![false; text.len() + 1];
            if want == b'%' {
                let mut any = false;
                for (n, &r) in next.iter_mut().zip(&row) {
                    any |= r;
                    *n = any;
                }
            } else {
                for (j, &byte) in text.iter().enumerate() {
                    if !row[j] {
                        continue;
                    }
                    if want == b'_' {
                        let end =
                            j + 1 + text[j + 1..].iter().take_while(|&&b| continues(b)).count();
                        next[end] = true;
                    } else if want == byte {
                        next[j + 1] = true;
                    }
                }
            }
            row = next;
        }
        row[text.len()]
    }

    #[test]
    fn matches_as_naive_does() {
        // Bytes that are common, `%`, `_`, `\`, and UTF-8's lead and continuation bytes.
        const BYTES: &[u8] = b"ggoole._%\\\x00\x80\xc3\xa9\xff";
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 16) as usize % n
        };
        let rounds = option_env!("LIKE_ROUNDS").map_or(2_000, |n| n.parse().unwrap());
        for _ in 0..rounds {
            let segment: alloc::vec::Vec<u8> =
                (0..=next(40)).map(|_| BYTES[next(BYTES.len())]).collect();
            let plain: alloc::vec::Vec<u8> =
                segment.iter().map(|&b| if b == b'%' || b == b'_' { b'g' } else { b }).collect();
            let mut bytes = alloc::vec::Vec::new();
            let mut ranges = alloc::vec::Vec::new();
            for _ in 0..=next(6) {
                let start = bytes.len();
                for _ in 0..next(200) {
                    match next(40) {
                        0 => bytes.extend(&plain),
                        1 => bytes.extend(&plain[..plain.len() - 1]),
                        2 => bytes.extend(&plain[1..]),
                        _ => bytes.push(BYTES[next(BYTES.len())]),
                    }
                }
                ranges.push(start..bytes.len());
            }
            if next(2) == 0 {
                bytes.extend(&plain);
                let last = ranges.len() - 1;
                ranges[last].end = bytes.len();
            }
            let patterns = [
                [&b"%"[..], &segment, b"%"].concat(),
                [&b"%"[..], &plain, b"%"].concat(),
                [&segment[..], b"%"].concat(),
                [&b"%"[..], &segment].concat(),
                segment.clone(),
                alloc::vec::Vec::new(),
                b"%%".to_vec(),
            ];
            for pattern in &patterns {
                for range in &ranges {
                    let text = &bytes[range.clone()];
                    assert_eq!(
                        matcher(pattern)(text, pattern),
                        naive(text, pattern),
                        "{text:?} {pattern:?}"
                    );
                }
            }
            let contains = Contains::new(&bytes, &plain);
            let pattern = &patterns[1];
            for _ in 0..2 * ranges.len() {
                let range = ranges[next(ranges.len())].clone();
                let text = &bytes[range.clone()];
                assert_eq!(contains.within(text), naive(text, pattern), "{text:?} {pattern:?}");
            }
        }
    }
}
