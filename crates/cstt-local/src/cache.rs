// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Model files. The store itself is `chws::store` (explicit fetch, checksum
//! while writing, offline afterwards); [`Pack`] and [`FileSpec`] are chws's
//! types. [`PackExt`] is kept so that callers written against the first port
//! still compile: it gives a pack the calls it had then, returning cstt's own
//! error type, over chws's `dir_in`, `is_cached_in`, `locate_in`, `fetch_in`
//! and `verify_in`.

pub use chws::store::{FileSpec, Pack};
use chws::store::{Store, StoreError};
use cstt::Error;
use std::path::{Path, PathBuf};

fn error(e: StoreError) -> Error {
    match e {
        StoreError::NotCached(s) => Error::NotCached(s),
        StoreError::Download(s) => Error::Download(s),
        StoreError::Verify(s) => Error::Model(s),
    }
}

/// The methods of a pack that work on a cache directory.
pub trait PackExt {
    fn dir(&self, cache: &Path) -> PathBuf;
    /// Whether every file is present with its size.
    fn is_cached(&self, cache: &Path) -> bool;
    /// The directory of a complete pack, or [`Error::NotCached`].
    fn locate(&self, cache: &Path) -> cstt::Result<PathBuf>;
    /// Fetch what is missing from the official source and verify every file by
    /// checksum. The one call that uses the network.
    fn download(&self, cache: &Path) -> cstt::Result<PathBuf>;
    /// Check every file of a pack on disk against its checksum.
    fn verify(&self, cache: &Path) -> cstt::Result<()>;
}

impl PackExt for Pack {
    fn dir(&self, cache: &Path) -> PathBuf {
        self.dir_in(cache)
    }

    fn is_cached(&self, cache: &Path) -> bool {
        self.is_cached_in(cache)
    }

    fn locate(&self, cache: &Path) -> cstt::Result<PathBuf> {
        self.locate_in(cache).map_err(error)
    }

    #[cfg(feature = "download")]
    fn download(&self, cache: &Path) -> cstt::Result<PathBuf> {
        self.fetch_in(cache).map_err(error)
    }

    #[cfg(not(feature = "download"))]
    fn download(&self, _cache: &Path) -> cstt::Result<PathBuf> {
        Err(Error::Download(
            "cstt-local was built without the `download` feature".into(),
        ))
    }

    fn verify(&self, cache: &Path) -> cstt::Result<()> {
        self.verify_in(cache).map_err(error)
    }
}

/// The default cache directory: `$CSTT_CACHE`, else `$XDG_CACHE_HOME/cstt`,
/// else `~/.cache/cstt`.
pub fn default_cache_dir() -> PathBuf {
    Store::for_app("cstt", &["CSTT_CACHE"]).root().to_path_buf()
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
        assert!(!c.join("t").exists(), "locating creates nothing");
    }

    #[test]
    fn a_complete_pack_is_found_by_size_and_a_wrong_checksum_is_caught() {
        let c = tmp("complete");
        std::fs::create_dir_all(c.join("t")).unwrap();
        std::fs::write(c.join("t/a.bin"), b"abc").unwrap();
        assert!(!PACK.is_cached(&c));
        std::fs::write(c.join("t/b.bin"), b"zz").unwrap();
        assert!(PACK.is_cached(&c));
        assert_eq!(PACK.locate(&c).unwrap(), c.join("t"));
        assert_eq!(PACK.size(), 5);
        assert!(matches!(PACK.verify(&c), Err(Error::Model(_))));
    }

    #[test]
    fn the_default_cache_follows_the_environment_names() {
        assert!(
            default_cache_dir().to_string_lossy().contains("cstt")
                || std::env::var_os("CSTT_CACHE").is_some()
        );
    }
}
