#pragma once
// dynamic_kv_pool.hpp — On-demand segment-growing paged KV pool for MaxNova v5.0.
// Clean-room MIT C++ header (CPU-testable, zero GPU dependency in host metadata).
//
// Solves the 1M-context startup memory spike (48-78 GiB upfront allocation):
// - Logical capacity supports up to 1,048,576 tokens (4,096 x 256-token pages)
//   so rckpt, kvsnap, and PARALLEL=1..4 keep the exact same 256-token page ABI.
// - Physical backing is mounted lazily in segments (default 32K = 128 pages or
//   64K = 256 pages). Startup mounts only `min_segments` (1 segment -> ~1.21 GiB
//   BF16 or ~0.51 GiB Q8), keeping 1M startup resident <= 34 GiB.
// - A fixed-size device segment table (`MAX_SEGS` entries) stays at a constant
//   device address for the engine lifetime so HIP Graphs are never invalidated.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

namespace maxnova {

struct DynamicKvConfig {
  int max_ctx_tokens = 1048576;   // logical max context (1M)
  int page_tokens = 256;          // must match KV_PAGE for rckpt/kvsnap ABI
  int seg_tokens = 32768;         // physical growth chunk (32K or 64K)
  int min_segments = 1;           // mounted at startup (1 x 32K/64K)
  int max_segments = 32;          // hard cap (32 x 32K = 1M; 64G preset uses 8)
  uint64_t reclaim_grace_ms = 5000;
};

struct DynamicKvStats {
  int page_tokens = 256;
  int seg_tokens = 32768;
  int pages_per_seg = 128;
  int mounted_segments = 0;
  int max_segments = 0;
  int physical_pages = 0;
  int used_pages = 0;
  int free_pages = 0;
  int peak_used_pages = 0;
  int mount_events = 0;
  int reclaim_events = 0;
  int evict_events = 0;
};

class DynamicKvPool {
 public:
  using MountFn = std::function<bool(int seg_idx, int pages_per_seg)>;
  using UnmountFn = std::function<void(int seg_idx)>;
  using EvictFn = std::function<bool()>;

  bool init(const DynamicKvConfig& cfg, MountFn mount_fn, UnmountFn unmount_fn = nullptr,
            EvictFn evict_fn = nullptr) {
    if (cfg.page_tokens <= 0 || cfg.seg_tokens <= 0 || cfg.seg_tokens % cfg.page_tokens != 0)
      return false;
    cfg_ = cfg;
    pages_per_seg_ = cfg_.seg_tokens / cfg_.page_tokens;
    const int logical_segs = (cfg_.max_ctx_tokens + cfg_.seg_tokens - 1) / cfg_.seg_tokens;
    cfg_.max_segments = std::max(1, std::min(cfg_.max_segments, logical_segs));
    cfg_.min_segments = std::max(1, std::min(cfg_.min_segments, cfg_.max_segments));

    mount_fn_ = std::move(mount_fn);
    unmount_fn_ = std::move(unmount_fn);
    evict_fn_ = std::move(evict_fn);

    segs_.assign((size_t)cfg_.max_segments, SegMeta{});
    used_pages_ = 0;
    peak_used_pages_ = 0;
    mount_events_ = 0;
    reclaim_events_ = 0;
    evict_events_ = 0;

    for (int s = 0; s < cfg_.min_segments; s++) {
      if (!mount_segment_(s)) return false;
    }
    return true;
  }

  // Encode/decode global physical page ID <-> (seg_idx, local_page).
  inline int encode_page(int seg_idx, int local_page) const {
    return seg_idx * pages_per_seg_ + local_page;
  }
  inline int page_seg(int phys_page) const { return phys_page / pages_per_seg_; }
  inline int page_local(int phys_page) const { return phys_page % pages_per_seg_; }
  inline int guard_page() const { return cfg_.max_segments * pages_per_seg_; }

  // Allocate one physical page. Prefers lowest-index mounted segment for
  // contiguous locality and easier tail-segment reclamation.
  int alloc(uint64_t now_ms = 0) {
    if (int p = try_alloc_mounted_(); p >= 0) return p;

    // 1. Try mounting a new segment within budget.
    for (int s = 0; s < cfg_.max_segments; s++) {
      if (!segs_[(size_t)s].mounted) {
        if (mount_segment_(s)) {
          return try_alloc_mounted_();
        }
        break;
      }
    }

    // 2. Budget exhausted or mount failed: evict LRU checkpoints and retry.
    while (evict_fn_ && evict_fn_()) {
      evict_events_++;
      if (int p = try_alloc_mounted_(); p >= 0) return p;
    }

    (void)now_ms;
    return -1;
  }

  void addref(int phys_page) {
    SegMeta& seg = seg_for_(phys_page);
    const int lp = page_local(phys_page);
    if (!seg.mounted || seg.ref[(size_t)lp] == 0 || seg.ref[(size_t)lp] == 0xffff) return;
    seg.ref[(size_t)lp]++;
  }

  // Drop one reference; returns true when page became free.
  bool unref(int phys_page, uint64_t now_ms = 0) {
    if (phys_page < 0 || phys_page >= guard_page()) return false;
    SegMeta& seg = segs_[(size_t)page_seg(phys_page)];
    const int lp = page_local(phys_page);
    if (!seg.mounted || seg.ref[(size_t)lp] == 0) return false;
    if (--seg.ref[(size_t)lp] != 0) return false;
    seg.used--;
    used_pages_--;
    if (seg.used == 0) seg.idle_since_ms = now_ms;
    return true;
  }

  uint16_t refcount(int phys_page) const {
    if (phys_page < 0 || phys_page >= guard_page()) return 0;
    const SegMeta& seg = segs_[(size_t)page_seg(phys_page)];
    if (!seg.mounted) return 0;
    return seg.ref[(size_t)page_local(phys_page)];
  }

  // Reclaim completely idle segments above `min_segments` after grace period.
  int reclaim_idle_segments(uint64_t now_ms) {
    if (!unmount_fn_) return 0;
    int reclaimed = 0;
    int mounted = mounted_segments_();
    for (int s = cfg_.max_segments - 1; s >= 0 && mounted > cfg_.min_segments; s--) {
      SegMeta& seg = segs_[(size_t)s];
      if (!seg.mounted || seg.used != 0) continue;
      if (now_ms >= seg.idle_since_ms &&
          (now_ms - seg.idle_since_ms) >= cfg_.reclaim_grace_ms) {
        unmount_fn_(s);
        seg.mounted = false;
        seg.ref.clear();
        seg.idle_since_ms = 0;
        reclaimed++;
        reclaim_events_++;
        mounted--;
      }
    }
    return reclaimed;
  }

  DynamicKvStats stats() const {
    DynamicKvStats st;
    st.page_tokens = cfg_.page_tokens;
    st.seg_tokens = cfg_.seg_tokens;
    st.pages_per_seg = pages_per_seg_;
    st.max_segments = cfg_.max_segments;
    for (const auto& s : segs_) {
      if (s.mounted) st.mounted_segments++;
    }
    st.physical_pages = st.mounted_segments * pages_per_seg_;
    st.used_pages = used_pages_;
    st.free_pages = st.physical_pages - used_pages_;
    st.peak_used_pages = peak_used_pages_;
    st.mount_events = mount_events_;
    st.reclaim_events = reclaim_events_;
    st.evict_events = evict_events_;
    return st;
  }

 private:
  struct SegMeta {
    bool mounted = false;
    int used = 0;
    uint64_t idle_since_ms = 0;
    std::vector<uint16_t> ref;
  };

  DynamicKvConfig cfg_;
  int pages_per_seg_ = 128;
  std::vector<SegMeta> segs_;
  int used_pages_ = 0;
  int peak_used_pages_ = 0;
  int mount_events_ = 0;
  int reclaim_events_ = 0;
  int evict_events_ = 0;
  MountFn mount_fn_;
  UnmountFn unmount_fn_;
  EvictFn evict_fn_;

  SegMeta& seg_for_(int phys_page) { return segs_[(size_t)page_seg(phys_page)]; }

  int mounted_segments_() const {
    int n = 0;
    for (const auto& s : segs_) {
      if (s.mounted) n++;
    }
    return n;
  }

  bool mount_segment_(int seg_idx) {
    if (seg_idx < 0 || seg_idx >= cfg_.max_segments) return false;
    if (segs_[(size_t)seg_idx].mounted) return true;
    if (mount_fn_ && !mount_fn_(seg_idx, pages_per_seg_)) return false;
    SegMeta& seg = segs_[(size_t)seg_idx];
    seg.mounted = true;
    seg.used = 0;
    seg.idle_since_ms = 0;
    seg.ref.assign((size_t)pages_per_seg_, 0);
    mount_events_++;
    return true;
  }

  int try_alloc_mounted_() {
    for (int s = 0; s < cfg_.max_segments; s++) {
      SegMeta& seg = segs_[(size_t)s];
      if (!seg.mounted || seg.used >= pages_per_seg_) continue;
      for (int lp = 0; lp < pages_per_seg_; lp++) {
        if (seg.ref[(size_t)lp] == 0) {
          seg.ref[(size_t)lp] = 1;
          seg.used++;
          seg.idle_since_ms = 0;
          used_pages_++;
          if (used_pages_ > peak_used_pages_) peak_used_pages_ = used_pages_;
          return encode_page(s, lp);
        }
      }
    }
    return -1;
  }
};

}  // namespace maxnova
