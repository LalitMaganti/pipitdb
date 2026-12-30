//! Calls into C libraries, kept here so the rest of the crate has no
//! unsafe code.

#![allow(unsafe_code)]

use pipit_kernel::containers::Unwritten;

/// Decompresses Snappy's `input` into all of `output` with Google's
/// library, or says it couldn't.
pub(crate) fn snappy(input: &[u8], output: &mut [u8]) -> bool {
    let mut len = output.len();
    // SAFETY: the C library reads `input` and writes at most `len` bytes of
    // `output`, as their lengths say.
    let status = unsafe {
        snappy_src::snappy_uncompress(
            input.as_ptr().cast(),
            input.len(),
            output.as_mut_ptr().cast(),
            &raw mut len,
        )
    };
    status == snappy_src::snappy_status_SNAPPY_OK && len == output.len()
}

/// Decompresses Snappy's `input`, `len` bytes, next into `into`, or says it
/// couldn't, writing none.
pub(crate) fn snappy_into(input: &[u8], len: usize, into: &mut Unwritten<u8>) -> bool {
    let mut done = false;
    into.write_in_place(|room| {
        let room = at_mut!(room, ..len);
        let mut written = len;
        // SAFETY: the C library reads `input` and writes at most `written`
        // bytes of `room`, as their lengths say.
        let status = unsafe {
            snappy_src::snappy_uncompress(
                input.as_ptr().cast(),
                input.len(),
                room.as_mut_ptr().cast(),
                &raw mut written,
            )
        };
        done = status == snappy_src::snappy_status_SNAPPY_OK && written == len;
        if !done {
            return &mut [];
        }
        // SAFETY: the library wrote all `len` bytes.
        unsafe { core::slice::from_raw_parts_mut(room.as_mut_ptr().cast::<u8>(), len) }
    });
    done
}
