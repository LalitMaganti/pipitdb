//! A table's local files, named by a pattern of their names.

use std::io;
use std::path::{Path, PathBuf};
use std::vec::Vec;

/// The files `pattern` names: itself, or if its file name has `*` or `?`,
/// each in its directory whose name matches, in order of their names.
pub fn paths(pattern: &str) -> io::Result<Vec<PathBuf>> {
    let path = Path::new(pattern);
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("");
    if !name.contains(['*', '?']) {
        return Ok(std::vec![path.to_path_buf()]);
    }
    let directory = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let matched = entry.file_name().to_str().is_some_and(|n| matches(name, n));
        if matched && entry.file_type()?.is_file() {
            paths.push(entry.path());
        }
    }
    if paths.is_empty() {
        return Err(io::Error::new(io::ErrorKind::NotFound, "no files match"));
    }
    paths.sort();
    Ok(paths)
}

/// Whether `name` matches `pattern`, where `*` matches any run of
/// characters and `?` any one.
fn matches(pattern: &str, name: &str) -> bool {
    let (pattern, name) = (pattern.as_bytes(), name.as_bytes());
    let (mut p, mut n) = (0, 0);
    // Where the last `*` was, and where in `name` it matches up to.
    let mut star = None;
    while n < name.len() {
        match pattern.get(p) {
            Some(b'*') => {
                star = Some((p, n));
                p += 1;
            }
            Some(&c) if c == b'?' || c == name[n] => {
                p += 1;
                n += 1;
            }
            _ => {
                let Some((star_p, star_n)) = star else { return false };
                star = Some((star_p, star_n + 1));
                (p, n) = (star_p + 1, star_n + 1);
            }
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_patterns() {
        assert!(matches("part-*.parquet", "part-0.parquet"));
        assert!(matches("*", ""));
        assert!(matches("a?c*", "abcdef"));
        assert!(!matches("part-*.parquet", "part-0.csv"));
        assert!(!matches("a?c", "ac"));
        assert!(matches("*a*b", "xaxab"));
    }
}
