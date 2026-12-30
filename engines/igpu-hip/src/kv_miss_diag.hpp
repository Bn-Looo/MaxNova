#pragma once
// kv_miss_diag.hpp — Structured prefix-cache hit/miss diagnostics (KV_MISS_DIAG)
// for MaxNova v5.0 server and desktop UI. Clean-room MIT C++ header.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace maxnova {

enum class KvMissReason {
  kNone = 0,
  kExactHitLive,
  kHitRckpt,
  kHitKvsnap,
  kNoHistory,
  kConnectionChanged,
  kSlotEvicted,
  kPrefixMismatch,
  kMRoPEImageMismatch,
  kMRoPEGridMismatch,
  kVisionNoCont,
  kMtpNotLockstep,
  kRckptDisabled,
  kRckptTooShort,
  kRckptEvicted,
  kKvsnapDisabled,
  kKvsnapMissing,
  kKvsnapCorrupt
};

inline const char* kv_miss_reason_str(KvMissReason r) {
  switch (r) {
    case KvMissReason::kExactHitLive:       return "exact_hit_live";
    case KvMissReason::kHitRckpt:           return "hit_rckpt";
    case KvMissReason::kHitKvsnap:          return "hit_kvsnap";
    case KvMissReason::kNoHistory:          return "no_history";
    case KvMissReason::kConnectionChanged:  return "connection_changed";
    case KvMissReason::kSlotEvicted:        return "slot_evicted";
    case KvMissReason::kPrefixMismatch:     return "prefix_mismatch";
    case KvMissReason::kMRoPEImageMismatch: return "mrope_image_mismatch";
    case KvMissReason::kMRoPEGridMismatch:  return "mrope_grid_mismatch";
    case KvMissReason::kVisionNoCont:       return "vision_nocont";
    case KvMissReason::kMtpNotLockstep:     return "mtp_not_lockstep";
    case KvMissReason::kRckptDisabled:      return "rckpt_disabled";
    case KvMissReason::kRckptTooShort:      return "rckpt_too_short";
    case KvMissReason::kRckptEvicted:       return "rckpt_evicted";
    case KvMissReason::kKvsnapDisabled:     return "kvsnap_disabled";
    case KvMissReason::kKvsnapMissing:      return "kvsnap_missing";
    case KvMissReason::kKvsnapCorrupt:      return "kvsnap_corrupt";
    default:                                return "none";
  }
}

struct KvMissDiag {
  uint64_t ts_ms = 0;
  int64_t req_id = 0;
  int slot = 0;
  size_t prompt_tokens = 0;
  size_t cached_tokens = 0;
  size_t lcp_tokens = 0;
  size_t live_hist_tokens = 0;
  int diverge_token_pos = -1;
  bool is_mrope = false;
  bool mtp_restored = false;
  KvMissReason reason = KvMissReason::kNone;
  KvMissReason secondary = KvMissReason::kNone;

  double hit_ratio() const {
    return prompt_tokens > 0 ? (double)cached_tokens / (double)prompt_tokens : 0.0;
  }

  std::string to_json() const {
    char buf[512];
    std::snprintf(
        buf, sizeof buf,
        "{\"ts_ms\":%llu,\"req\":%lld,\"slot\":%d,\"prompt_tokens\":%zu,"
        "\"cached_tokens\":%zu,\"lcp_tokens\":%zu,\"live_hist_tokens\":%zu,"
        "\"hit_ratio\":%.4f,\"diverge_pos\":%d,\"mrope\":%s,\"mtp_restored\":%s,"
        "\"reason\":\"%s\",\"secondary\":\"%s\"}",
        (unsigned long long)ts_ms, (long long)req_id, slot, prompt_tokens,
        cached_tokens, lcp_tokens, live_hist_tokens, hit_ratio(),
        diverge_token_pos, is_mrope ? "true" : "false",
        mtp_restored ? "true" : "false",
        kv_miss_reason_str(reason), kv_miss_reason_str(secondary));
    return std::string(buf);
  }
};

class KvMissDiagStore {
 public:
  void publish(KvMissDiag d) {
    if (d.ts_ms == 0) {
      d.ts_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch())
                    .count();
    }
    std::lock_guard<std::mutex> lk(mu_);
    last_ = std::move(d);
    total_reqs_++;
    if (last_.cached_tokens > 0) total_hits_++;
  }

  std::string snapshot_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    char buf[128];
    std::snprintf(buf, sizeof buf,
                  "{\"total_reqs\":%llu,\"total_hits\":%llu,\"last\":",
                  (unsigned long long)total_reqs_,
                  (unsigned long long)total_hits_);
    return std::string(buf) + last_.to_json() + "}";
  }

 private:
  mutable std::mutex mu_;
  KvMissDiag last_;
  uint64_t total_reqs_ = 0;
  uint64_t total_hits_ = 0;
};

inline KvMissDiagStore g_kvdiag_store;

}  // namespace maxnova
