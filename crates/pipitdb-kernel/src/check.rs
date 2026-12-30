//! TODO(#1087)

/// TODO(#1087)
pub const LINES: bool = cfg!(feature = "check-lines");

/// TODO(#1087)
#[macro_export]
macro_rules! failed {
    () => {
        if $crate::check::LINES {
            $crate::check::check_failed_at(line!())
        } else {
            $crate::check::check_failed()
        }
    };
}

#[macro_export]
macro_rules! check {
    ($condition:expr $(,)?) => {
        if cfg!(debug_assertions) {
            assert!($condition);
        } else if !$condition {
            $crate::failed!();
        }
    };
}

/// TODO(#1087)
#[macro_export]
macro_rules! at {
    ($slice:expr, $index:expr) => {
        if cfg!(debug_assertions) {
            &$slice[$index]
        } else {
            match $slice.get($index) {
                Some(item) => item,
                None => $crate::failed!(),
            }
        }
    };
}

/// TODO(#1087)
#[macro_export]
macro_rules! at_mut {
    ($slice:expr, $index:expr) => {
        if cfg!(debug_assertions) {
            &mut $slice[$index]
        } else {
            match $slice.get_mut($index) {
                Some(item) => item,
                None => $crate::failed!(),
            }
        }
    };
}

/// TODO(#1087)
#[cold]
#[inline(never)]
pub fn check_failed() -> ! {
    panic!("check failed");
}

/// TODO(#1087)
#[cold]
#[inline(never)]
pub fn check_failed_at(line: u32) -> ! {
    core::hint::black_box(line);
    panic!("check failed");
}
