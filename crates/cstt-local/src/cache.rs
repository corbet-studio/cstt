// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Model files: where they come from, how they are verified, where they live.
//!
//! A model is a [`Pack`]: a list of files, each with the SHA-256 and size it
//! must have. Nothing is fetched unless the application calls
//! [`Pack::download`] (the application's consent, never an implicit step of a
//! build or an open); afterwards everything works offline. A file that is
//! present with the right size is used as it is; a download is verified and
//! only then moved into place.

use cstt::{Error, Result};
use std::path::{Path, PathBuf};

/// One file of a model.
#[derive(Debug)]
pub struct FileSpec {
    /// Name inside the pack's directory.
    pub name: &'static str,
    /// Path appended to the pack's base URL.
    pub url_path: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// A model in the form this library loads it.
#[derive(Debug)]
pub struct Pack {
    /// Directory name in the cache.
    pub id: &'static str,
    /// Where the files come from: an official, pinned revision.
    pub base_url: &'static str,
    pub files: &'static [FileSpec],
    /// SPDX identifier of the weights.
    pub licence: &'static str,
}

impl Pack {
    pub fn dir(&self, cache: &Path) -> PathBuf {
        cache.join(self.id)
    }

    /// Total bytes on disk.
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Whether every file is present with its size.
    pub fn is_cached(&self, cache: &Path) -> bool {
        let d = self.dir(cache);
        self.files.iter().all(|f| {
            std::fs::metadata(d.join(f.name)).is_ok_and(|m| m.is_file() && m.len() == f.size)
        })
    }

    /// The directory of a complete pack, or [`Error::NotCached`].
    pub fn locate(&self, cache: &Path) -> Result<PathBuf> {
        if self.is_cached(cache) {
            Ok(self.dir(cache))
        } else {
            Err(Error::NotCached(format!(
                "{} ({:.1} MiB) is not in {}; call download first",
                self.id,
                self.size() as f64 / 1048576.0,
                cache.display()
            )))
        }
    }

    /// Fetch what is missing from the official source, verify every file by
    /// checksum and put it into the cache. Returns the pack directory.
    #[cfg(feature = "download")]
    pub fn download(&self, cache: &Path) -> Result<PathBuf> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Write};
        let dir = self.dir(cache);
        std::fs::create_dir_all(&dir).map_err(|e| Error::Download(e.to_string()))?;
        for f in self.files {
            let target = dir.join(f.name);
            if std::fs::metadata(&target).is_ok_and(|m| m.len() == f.size) {
                continue;
            }
            let url = format!("{}/{}", self.base_url, f.url_path);
            let part = dir.join(format!("{}.part", f.name));
            let mut resp = ureq::get(&url)
                .call()
                .map_err(|e| Error::Download(format!("{url}: {e}")))?;
            let mut body = resp.body_mut().as_reader();
            let mut out =
                std::fs::File::create(&part).map_err(|e| Error::Download(e.to_string()))?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1 << 16];
            let mut total = 0u64;
            loop {
                let n = body
                    .read(&mut buf)
                    .map_err(|e| Error::Download(format!("{url}: {e}")))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                out.write_all(&buf[..n])
                    .map_err(|e| Error::Download(e.to_string()))?;
                total += n as u64;
            }
            drop(out);
            let got = hex(&hasher.finalize());
            if got != f.sha256 || total != f.size {
                let _ = std::fs::remove_file(&part);
                return Err(Error::Download(format!(
                    "{url}: checksum mismatch (got {got}, {total} bytes; want {}, {} bytes)",
                    f.sha256, f.size
                )));
            }
            std::fs::rename(&part, &target).map_err(|e| Error::Download(e.to_string()))?;
        }
        Ok(dir)
    }

    #[cfg(not(feature = "download"))]
    pub fn download(&self, _cache: &Path) -> Result<PathBuf> {
        Err(Error::Download(
            "cstt-local was built without the `download` feature".into(),
        ))
    }

    /// Check every file of a pack on disk against its checksum.
    pub fn verify(&self, cache: &Path) -> Result<()> {
        use sha2::{Digest, Sha256};
        let dir = self.locate(cache)?;
        for f in self.files {
            let bytes = std::fs::read(dir.join(f.name)).map_err(|e| Error::Model(e.to_string()))?;
            let got = hex(&Sha256::digest(&bytes));
            if got != f.sha256 {
                return Err(Error::Model(format!(
                    "{}: checksum {got}, want {}",
                    f.name, f.sha256
                )));
            }
        }
        Ok(())
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The default cache directory: `$CSTT_CACHE`, else `$XDG_CACHE_HOME/cstt`,
/// else `~/.cache/cstt`.
pub fn default_cache_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("CSTT_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(p).join("cstt");
    }
    match std::env::var_os("HOME") {
        Some(h) => PathBuf::from(h).join(".cache").join("cstt"),
        None => PathBuf::from(".cstt-cache"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static FILES: [FileSpec; 2] = [
        FileSpec {
            name: "a.bin",
            url_path: "a.bin",
            sha256: "00",
            size: 3,
        },
        FileSpec {
            name: "b.bin",
            url_path: "x/b.bin",
            sha256: "00",
            size: 2,
        },
    ];
    static PACK: Pack = Pack {
        id: "t",
        base_url: "http://example.invalid",
        files: &FILES,
        licence: "MIT",
    };

    fn tmp(n: &str) -> PathBuf {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp")
            .join(format!("cache-{n}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_missing_pack_is_reported_never_fetched() {
        let c = tmp("missing");
        assert!(!PACK.is_cached(&c));
        let e = PACK.locate(&c).unwrap_err();
        assert!(matches!(e, Error::NotCached(_)), "{e}");
        assert!(e.to_string().contains("call download first"));
        assert!(!c.join("t").exists(), "locating creates nothing");
    }

    #[test]
    fn a_complete_pack_is_found_by_size() {
        let c = tmp("complete");
        std::fs::create_dir_all(c.join("t")).unwrap();
        std::fs::write(c.join("t/a.bin"), b"abc").unwrap();
        assert!(!PACK.is_cached(&c));
        std::fs::write(c.join("t/b.bin"), b"zz").unwrap();
        assert!(PACK.is_cached(&c));
        assert_eq!(PACK.locate(&c).unwrap(), c.join("t"));
        assert_eq!(PACK.size(), 5);
        // Wrong checksum is caught by an explicit verify.
        assert!(PACK.verify(&c).is_err());
    }

    #[test]
    fn a_truncated_file_does_not_count() {
        let c = tmp("trunc");
        std::fs::create_dir_all(c.join("t")).unwrap();
        std::fs::write(c.join("t/a.bin"), b"ab").unwrap();
        std::fs::write(c.join("t/b.bin"), b"zz").unwrap();
        assert!(!PACK.is_cached(&c));
    }

    #[cfg(feature = "download")]
    #[test]
    fn a_failed_download_leaves_no_partial_file() {
        let c = tmp("fail");
        let r = PACK.download(&c);
        assert!(matches!(r, Err(Error::Download(_))));
        let left: Vec<_> = std::fs::read_dir(c.join("t")).unwrap().flatten().collect();
        assert!(left.is_empty(), "{left:?}");
    }
}
