//! `Ureq`: a `Transport` over HTTP/1.1 and HTTPS, with connections kept
//! open for the next request.

use std::format;
use std::io::{self, Read};

use ureq::Agent;
use ureq::http::StatusCode;

use super::{Part, Transport, get_on_threads};

/// Parts are fetched on this many connections at once, each kept open for
/// the next request.
const CONNECTIONS: usize = 32;

pub struct Ureq(Agent);

impl Ureq {
    pub fn new() -> Ureq {
        // Every connection fetching parts is kept, so none waits to connect.
        let config = Agent::config_builder()
            .max_idle_connections(CONNECTIONS)
            .max_idle_connections_per_host(CONNECTIONS)
            .build();
        Ureq(config.into())
    }
}

impl Default for Ureq {
    fn default() -> Ureq {
        Ureq::new()
    }
}

impl Transport for Ureq {
    fn len(&self, url: &str) -> io::Result<u64> {
        let response = self.0.head(url).call().map_err(io::Error::other)?;
        let len = response.headers().get("content-length").and_then(|len| len.to_str().ok());
        len.and_then(|len| len.parse().ok()).ok_or_else(|| io::Error::other("no Content-Length"))
    }

    fn get(&self, url: &str, offset: u64, into: &mut [u8]) -> io::Result<()> {
        let Some(last) = (into.len() as u64).checked_sub(1) else { return Ok(()) };
        let range = format!("bytes={offset}-{}", offset + last);
        let mut response =
            self.0.get(url).header("Range", range).call().map_err(io::Error::other)?;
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
