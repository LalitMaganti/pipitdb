//! `Ureq`: a `Transport` over HTTP/1.1 and HTTPS, with connections kept
//! open for the next request.

use std::format;
use std::io::{self, Read};
use std::thread;
use std::time::Duration;

use ureq::Agent;
use ureq::http::StatusCode;

use super::{Part, Transport, get_on_threads};

/// Parts are fetched on this many connections at once, each kept open for
/// the next request.
const CONNECTIONS: usize = 32;
/// How many times a request is tried before failing on a transient error.
const ATTEMPTS: usize = 4;
/// Wait before the first retry; each retry after doubles it.
const BACKOFF: Duration = Duration::from_millis(100);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

pub struct Ureq(Agent);

impl Ureq {
    pub fn new() -> Ureq {
        // Every connection fetching parts is kept, so none waits to connect.
        let config = Agent::config_builder()
            .max_idle_connections(CONNECTIONS)
            .max_idle_connections_per_host(CONNECTIONS)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_global(Some(REQUEST_TIMEOUT))
            .build();
        Ureq(config.into())
    }
}

impl Default for Ureq {
    fn default() -> Ureq {
        Ureq::new()
    }
}

/// Whether `error` is a transient failure worth retrying.
fn retryable(error: &ureq::Error) -> bool {
    matches!(
        error,
        ureq::Error::Timeout(_)
            | ureq::Error::Io(_)
            | ureq::Error::ConnectionFailed
            | ureq::Error::StatusCode(408 | 429 | 500..=599)
    )
}

/// Calls `send`, retrying transient errors with exponential backoff.
fn retry<T>(mut send: impl FnMut() -> Result<T, ureq::Error>) -> io::Result<T> {
    let mut wait = BACKOFF;
    for attempt in 1..=ATTEMPTS {
        match send() {
            Ok(response) => return Ok(response),
            Err(error) if attempt < ATTEMPTS && retryable(&error) => {
                thread::sleep(wait);
                wait *= 2;
            }
            Err(error) => return Err(io::Error::other(error)),
        }
    }
    Err(io::Error::other("request failed"))
}

/// The total length in a `Content-Range: bytes start-end/total` header.
fn content_range_total(header: &str) -> Option<u64> {
    let (_, total) = header.rsplit_once('/')?;
    total.trim().parse().ok()
}

impl Transport for Ureq {
    fn len(&self, url: &str) -> io::Result<u64> {
        if let Ok(response) = retry(|| self.0.head(url).call())
            && let Some(len) = response
                .headers()
                .get("content-length")
                .and_then(|len| len.to_str().ok())
                .and_then(|len| len.parse().ok())
        {
            return Ok(len);
        }
        // Servers such as presigned GET URLs may reject HEAD or omit its
        // Content-Length; fall back to a 1-byte range GET.
        let response = retry(|| self.0.get(url).header("Range", "bytes=0-0").call())?;
        if let Some(total) = response
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(content_range_total)
        {
            return Ok(total);
        }
        if response.status() == StatusCode::OK
            && let Some(len) = response
                .headers()
                .get("content-length")
                .and_then(|len| len.to_str().ok())
                .and_then(|len| len.parse().ok())
        {
            return Ok(len);
        }
        Err(io::Error::other("no Content-Length"))
    }

    fn get(&self, url: &str, offset: u64, into: &mut [u8]) -> io::Result<()> {
        let Some(last) = (into.len() as u64).checked_sub(1) else { return Ok(()) };
        let range = format!("bytes={offset}-{}", offset + last);
        let mut response = retry(|| self.0.get(url).header("Range", &range).call())?;
        // A server that ignores the range sends the whole file.
        let whole = offset == 0 && response.body().content_length() == Some(last + 1);
        if response.status() != StatusCode::PARTIAL_CONTENT && !whole {
            return Err(io::Error::other(format!("{url}: {}", response.status())));
        }
        let mut body = response.body_mut().as_reader();
        body.read_exact(into)?;
        // Read to the end, so the connection is kept for the next request.
        if body.read(&mut [0])? != 0 {
            return Err(io::Error::other(format!("{url}: more bytes than asked for")));
        }
        Ok(())
    }

    fn get_parts(&self, url: &str, parts: &mut [Part<'_>]) -> io::Result<()> {
        get_on_threads(self, url, parts, CONNECTIONS)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::string::String;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn serve_once(handler: impl Fn(String) -> String + Send + Sync + 'static) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let handler = Arc::new(handler);
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request = String::new();
                if reader.read_line(&mut request).unwrap_or(0) == 0 {
                    continue;
                }
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 2 {
                    line.clear();
                }
                let response = handler(request);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        url
    }

    #[test]
    fn falls_back_from_head_to_range_get() {
        let url = serve_once(|request| {
            if request.starts_with("HEAD") {
                "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .into()
            } else {
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-0/1234\r\nContent-Length: 1\r\nConnection: close\r\n\r\nx"
                    .into()
            }
        });
        assert_eq!(Ureq::new().len(&url).unwrap(), 1234);
    }

    #[test]
    fn retries_transient_errors() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = attempts.clone();
        let url = serve_once(move |_| {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .into()
            } else {
                "HTTP/1.1 206 Partial Content\r\nContent-Length: 4\r\nConnection: close\r\n\r\nabcd"
                    .into()
            }
        });
        let mut buf = [0u8; 4];
        Ureq::new().get(&url, 0, &mut buf).unwrap();
        assert_eq!(&buf, b"abcd");
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
    }
}
