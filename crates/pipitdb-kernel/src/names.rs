//! `Names`: names copied into memory of their own, each found by a `Name`.

use crate::allocator::AllocError;
use crate::containers::SmallString;
use crate::env::Env;

pub struct Names {
    text: SmallString,
}

/// Where a name is in its `Names`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Name {
    start: u32,
    len: u32,
}

impl Names {
    /// Room for up to `max_bytes` of names, a power of two.
    pub fn new(env: &Env, max_bytes: usize) -> Result<Names, AllocError> {
        Ok(Names { text: SmallString::new(env, max_bytes)? })
    }

    /// Room for exactly `bytes` of names, which never grows.
    pub fn fixed(env: &Env, bytes: usize) -> Result<Names, AllocError> {
        Ok(Names { text: SmallString::fixed(env, bytes)? })
    }

    /// Copies `name` in.
    pub fn add(&mut self, name: &str) -> Result<Name, AllocError> {
        self.add_parts(&[name])
    }

    /// Copies in the name made of `parts`, one after another. Fails, adding
    /// none of it, if there isn't room.
    #[inline]
    pub fn add_parts(&mut self, parts: &[&str]) -> Result<Name, AllocError> {
        let len: usize = parts.iter().map(|part| part.len()).sum();
        let (Ok(start), Ok(len32)) = (u32::try_from(self.text.len()), u32::try_from(len)) else {
            return Err(AllocError);
        };
        self.text.push_strs(parts)?;
        Ok(Name { start, len: len32 })
    }

    /// The name `name` is: checked to start and end where a character
    /// does, so a `Name` from other `Names` can't cut one in two.
    pub fn get(&self, name: Name) -> &str {
        let start = name.start as usize;
        let Some(name) = self.text.as_str().get(start..start + name.len as usize) else {
            failed!()
        };
        name
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn keeps_names() {
        let env = Env::current();
        let mut names = Names::new(env, 16).unwrap();
        let a = names.add("ts").unwrap();
        let b = names.add("dur").unwrap();
        assert_eq!((names.get(a), names.get(b)), ("ts", "dur"));
        assert_eq!(names.add("too long for the rest").err(), Some(AllocError));
        let c = names.add_parts(&["f(", "x)"]).unwrap();
        assert_eq!(names.get(c), "f(x)");
        // What doesn't fit isn't added in part.
        assert_eq!(names.add_parts(&["abcd", "efgh"]).err(), Some(AllocError));
        assert_eq!(names.add("abc").map(|d| names.get(d) == "abc"), Ok(true));
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "failed"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn stops_at_a_name_from_other_names() {
        let env = Env::current();
        let mut accented = Names::new(env, 16).unwrap();
        accented.add("é").unwrap();
        let mut plain = Names::new(env, 16).unwrap();
        plain.add("x").unwrap();
        let second = plain.add("y").unwrap();
        // Its range is the second byte of "é".
        let _ = accented.get(second);
    }
}
