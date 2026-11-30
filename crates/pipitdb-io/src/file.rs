//! `FileSource`: a `ByteSource` reading a file on local disk.

use std::fs::File;
use std::path::Path;

use pipit_kernel::bytes::{ByteSource, ReadError};
use pipit_kernel::ready::Ready;

pub struct FileSource {
    file: File,
    len: u64,
}

impl FileSource {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<FileSource> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(FileSource { file, len })
    }
}

impl ByteSource for FileSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<Ready<()>, ReadError> {
        let fits = offset.checked_add(into.len() as u64).is_some_and(|end| end <= self.len);
        if !fits {
            return Err(ReadError);
        }
        read_at(&self.file, into, offset).map_err(|_| ReadError)?;
        Ok(Ready::Now(()))
    }
}

/// Fills `into` with `file`'s bytes from `offset`.
#[cfg(unix)]
fn read_at(file: &File, into: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, into, offset)
}

#[cfg(windows)]
fn read_at(file: &File, mut into: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !into.is_empty() {
        let read = std::os::windows::fs::FileExt::seek_read(file, into, offset)?;
        if read == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        into = &mut into[read..];
        offset += read as u64;
    }
    Ok(())
}

/// Elsewhere, such as Wasm, there are no files to read.
#[cfg(not(any(unix, windows)))]
fn read_at(_: &File, _: &mut [u8], _: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ranges_of_a_file() {
        let path = std::env::temp_dir().join(std::format!("pipitdb-source-{}", std::process::id()));
        std::fs::write(&path, b"pipitdb").unwrap();
        let source = FileSource::open(&path).unwrap();
        let mut into = [0; 3];
        assert_eq!(source.len(), 7);
        assert_eq!(source.read(4, &mut into), Ok(Ready::Now(())));
        assert_eq!(&into, b"tdb");
        assert_eq!(source.read(5, &mut into), Err(ReadError));
        std::fs::remove_file(&path).unwrap();
    }
}
