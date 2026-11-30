//! Files in S3, named `s3://bucket/key`, read as `pipitdb-io` reads any
//! URL. Only public buckets for now: requests aren't signed.

#![forbid(unsafe_code)]

use std::io;
use std::sync::Arc;

use pipit_io::http::{HttpSource, Transport};

/// The object `url` names, `s3://bucket/key`, sent for with `transport`.
pub fn open(transport: Arc<dyn Transport>, url: &str) -> io::Result<HttpSource> {
    let Some(url) = https_url(url) else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "not an s3://bucket/key URL"));
    };
    HttpSource::open(transport, &url)
}

/// The HTTPS URL of the public object `url` names, if it's `s3://bucket/key`.
pub fn https_url(url: &str) -> Option<String> {
    let (bucket, key) = url.strip_prefix("s3://")?.split_once('/')?;
    Some(format!("https://{bucket}.s3.amazonaws.com/{key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_objects_to_https() {
        let url = https_url("s3://bucket/a/b.parquet");
        assert_eq!(url.as_deref(), Some("https://bucket.s3.amazonaws.com/a/b.parquet"));
        assert_eq!(https_url("s3://bucket"), None);
        assert_eq!(https_url("https://host/b.parquet"), None);
    }
}
