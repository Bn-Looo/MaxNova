//! SHA-256 isolated visual patch cache keyed by `(image_bytes_sha256, max_px, model_key)`.
//! Guarantees identical follow-up images hit cache (`cached=true`) while different images of the
//! exact same resolution are 100% isolated (`cached=false`).

use crate::preprocess::{patchify_image_bytes_vimg, sha256_hex, VimgPatches};
use anyhow::Result;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VisionCacheKey {
    pub image_sha256: String,
    pub max_px: u32,
    pub model_key: String,
}

impl VisionCacheKey {
    pub fn from_bytes(raw: &[u8], max_px: u32, model_key: impl Into<String>) -> Self {
        Self {
            image_sha256: sha256_hex(raw),
            max_px,
            model_key: model_key.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CachedVimgResult {
    pub patches: Arc<VimgPatches>,
    pub cached: bool,
}

struct InnerCache {
    map: HashMap<VisionCacheKey, Arc<VimgPatches>>,
    order: VecDeque<VisionCacheKey>,
    cap: usize,
}

/// Thread-safe bounded LRU-style cache for preprocessed `VIMG` patch tensors.
pub struct VisionCache {
    inner: Mutex<InnerCache>,
}

impl Default for VisionCache {
    fn default() -> Self {
        Self::new(64)
    }
}

impl VisionCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(InnerCache {
                map: HashMap::new(),
                order: VecDeque::new(),
                cap: capacity.max(1),
            }),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.map.clear();
        inner.order.clear();
    }

    pub fn get(&self, key: &VisionCacheKey) -> Option<Arc<VimgPatches>> {
        self.inner.lock().map.get(key).cloned()
    }

    pub fn insert(&self, key: VisionCacheKey, val: Arc<VimgPatches>) {
        let mut inner = self.inner.lock();
        if inner.map.contains_key(&key) {
            return;
        }
        while inner.order.len() >= inner.cap {
            if let Some(old) = inner.order.pop_front() {
                inner.map.remove(&old);
            }
        }
        inner.order.push_back(key.clone());
        inner.map.insert(key, val);
    }

    /// Retrieve cached patches or decode+patchify and insert on miss.
    pub fn get_or_patchify(
        &self,
        raw: &[u8],
        max_px: u32,
        model_key: &str,
        use_cache: bool,
    ) -> Result<CachedVimgResult> {
        let key = VisionCacheKey::from_bytes(raw, max_px, model_key);
        if use_cache {
            if let Some(hit) = self.get(&key) {
                return Ok(CachedVimgResult {
                    patches: hit,
                    cached: true,
                });
            }
        }
        let patches = Arc::new(patchify_image_bytes_vimg(raw, max_px)?);
        if use_cache {
            self.insert(key, Arc::clone(&patches));
        }
        Ok(CachedVimgResult {
            patches,
            cached: false,
        })
    }
}
