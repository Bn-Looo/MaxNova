//! Multi-slot (`1..=4`) async request concurrency scheduler with session affinity & cancellation.
//! Ported from `nova_scheduler.py`.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Notify;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotSnapshot {
    pub slot_id: usize,
    pub request_id: String,
    pub session_key: String,
    pub state: String,
    pub queue_wait_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerStatus {
    pub active_count: usize,
    pub queued_count: usize,
    pub max_concurrency: usize,
    pub completed_total: u64,
    pub cancelled_total: u64,
    pub failed_total: u64,
    pub avg_queue_wait_ms: f64,
    pub slots: Vec<SlotSnapshot>,
}

/// Derive a stable KV-cache affinity key from an explicit session_id or prompt head.
pub fn compute_session_key(session_id: &str, head_text: &str) -> String {
    if !session_id.is_empty() {
        let truncated: String = session_id.chars().take(64).collect();
        return format!("sid:{truncated}");
    }
    if head_text.is_empty() {
        return String::new();
    }
    let mut hasher = Sha256::new();
    hasher.update(head_text.as_bytes());
    let h = hex::encode(hasher.finalize());
    format!("pfx:{}", &h[..12])
}

#[derive(Clone)]
pub struct TicketGuard {
    pub request_id: String,
    pub session_key: String,
    pub slot_id: usize,
    pub cancelled: Arc<AtomicBool>,
    pub queue_wait_ms: f64,
    scheduler: Arc<SchedulerInner>,
    finished: bool,
}

impl std::fmt::Debug for TicketGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TicketGuard")
            .field("request_id", &self.request_id)
            .field("session_key", &self.session_key)
            .field("slot_id", &self.slot_id)
            .field("queue_wait_ms", &self.queue_wait_ms)
            .field("finished", &self.finished)
            .finish()
    }
}

impl TicketGuard {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn mark_failed(mut self) {
        self.finished = true;
        self.scheduler.release_slot(self.slot_id, &self.request_id, false, true);
    }

    pub fn mark_cancelled(mut self) {
        self.finished = true;
        self.scheduler.release_slot(self.slot_id, &self.request_id, true, false);
    }
}

impl Drop for TicketGuard {
    fn drop(&mut self) {
        if !self.finished {
            let was_cancelled = self.is_cancelled();
            self.scheduler
                .release_slot(self.slot_id, &self.request_id, was_cancelled, false);
        }
    }
}

struct QueuedItem {
    request_id: String,
    session_key: String,
    enqueued_at: Instant,
    cancelled: Arc<AtomicBool>,
}

struct ActiveItem {
    slot_id: usize,
    request_id: String,
    session_key: String,
    queue_wait_ms: f64,
    cancelled: Arc<AtomicBool>,
}

struct SchedulerState {
    max_concurrency: usize,
    max_queue_size: usize,
    queue: VecDeque<QueuedItem>,
    active: HashMap<String, ActiveItem>,
    slot_owners: HashMap<usize, String>,
    last_session_slot: HashMap<String, usize>,
    completed_total: u64,
    cancelled_total: u64,
    failed_total: u64,
    wait_samples_ms: VecDeque<f64>,
}

struct SchedulerInner {
    state: Mutex<SchedulerState>,
    notify: Notify,
}

impl SchedulerInner {
    fn release_slot(&self, slot_id: usize, request_id: &str, cancelled: bool, failed: bool) {
        {
            let mut st = self.state.lock();
            st.active.remove(request_id);
            if st.slot_owners.get(&slot_id).map(String::as_str) == Some(request_id) {
                st.slot_owners.remove(&slot_id);
            }
            if cancelled {
                st.cancelled_total += 1;
            } else if failed {
                st.failed_total += 1;
            } else {
                st.completed_total += 1;
            }
        }
        self.notify.notify_waiters();
    }
}

#[derive(Clone)]
pub struct NovaConcurrentScheduler {
    inner: Arc<SchedulerInner>,
}

impl NovaConcurrentScheduler {
    pub fn new(max_concurrency: usize, max_queue_size: usize) -> Self {
        Self {
            inner: Arc::new(SchedulerInner {
                state: Mutex::new(SchedulerState {
                    max_concurrency: max_concurrency.clamp(1, 4),
                    max_queue_size: max_queue_size.max(1),
                    queue: VecDeque::new(),
                    active: HashMap::new(),
                    slot_owners: HashMap::new(),
                    last_session_slot: HashMap::new(),
                    completed_total: 0,
                    cancelled_total: 0,
                    failed_total: 0,
                    wait_samples_ms: VecDeque::with_capacity(200),
                }),
                notify: Notify::new(),
            }),
        }
    }

    pub fn set_max_concurrency(&self, n: usize) {
        let clamped = n.clamp(1, 4);
        self.inner.state.lock().max_concurrency = clamped;
        self.inner.notify.notify_waiters();
    }

    /// Acquire an isolated execution slot respecting FIFO order and session affinity.
    pub async fn acquire(
        &self,
        request_id: String,
        session_key: String,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> anyhow::Result<TicketGuard> {
        let cancel_flag = external_cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        {
            let mut st = self.inner.state.lock();
            if st.queue.len() >= st.max_queue_size {
                anyhow::bail!("request queue full ({})", st.max_queue_size);
            }
            st.queue.push_back(QueuedItem {
                request_id: request_id.clone(),
                session_key: session_key.clone(),
                enqueued_at: Instant::now(),
                cancelled: cancel_flag.clone(),
            });
        }
        self.inner.notify.notify_waiters();

        loop {
            if cancel_flag.load(Ordering::Acquire) {
                let mut st = self.inner.state.lock();
                if let Some(pos) = st.queue.iter().position(|q| q.request_id == request_id) {
                    st.queue.remove(pos);
                    st.cancelled_total += 1;
                }
                anyhow::bail!("request cancelled while queued");
            }
            let notified = self.inner.notify.notified();
            {
                let mut st = self.inner.state.lock();
                // Purge cancelled items from head
                while let Some(front) = st.queue.front() {
                    if front.cancelled.load(Ordering::Acquire) {
                        st.queue.pop_front();
                        st.cancelled_total += 1;
                    } else {
                        break;
                    }
                }
                if st.active.len() < st.max_concurrency {
                    let free_slot = (0..st.max_concurrency).find(|s| !st.slot_owners.contains_key(s));
                    if let Some(slot_id) = free_slot {
                        // Prefer earliest request matching this slot's last session if present
                        let my_pos = st.queue.iter().position(|q| q.request_id == request_id);
                        let is_head = my_pos == Some(0);
                        let affinity_match = !session_key.is_empty()
                            && st.last_session_slot.get(&session_key) == Some(&slot_id);
                        if is_head || (affinity_match && my_pos.is_some()) {
                            let item = st.queue.remove(my_pos.unwrap()).unwrap();
                            let wait_ms = item.enqueued_at.elapsed().as_secs_f64() * 1000.0;
                            if st.wait_samples_ms.len() >= 200 {
                                st.wait_samples_ms.pop_front();
                            }
                            st.wait_samples_ms.push_back(wait_ms);
                            st.slot_owners.insert(slot_id, item.request_id.clone());
                            if !item.session_key.is_empty() {
                                st.last_session_slot.insert(item.session_key.clone(), slot_id);
                            }
                            st.active.insert(
                                item.request_id.clone(),
                                ActiveItem {
                                    slot_id,
                                    request_id: item.request_id.clone(),
                                    session_key: item.session_key.clone(),
                                    queue_wait_ms: wait_ms,
                                    cancelled: item.cancelled.clone(),
                                },
                            );
                            return Ok(TicketGuard {
                                request_id: item.request_id,
                                session_key: item.session_key,
                                slot_id,
                                cancelled: item.cancelled,
                                queue_wait_ms: wait_ms,
                                scheduler: self.inner.clone(),
                                finished: false,
                            });
                        }
                    }
                }
            }
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep(std::time::Duration::from_millis(50)) => {}
            }
        }
    }

    pub fn cancel(&self, request_id: &str) -> bool {
        let found;
        {
            let mut st = self.inner.state.lock();
            if let Some(active) = st.active.get(request_id) {
                active.cancelled.store(true, Ordering::Release);
                found = true;
            } else if let Some(pos) = st.queue.iter().position(|q| q.request_id == request_id) {
                let item = st.queue.remove(pos).unwrap();
                item.cancelled.store(true, Ordering::Release);
                st.cancelled_total += 1;
                found = true;
            } else {
                found = false;
            }
        }
        if found {
            self.inner.notify.notify_waiters();
        }
        found
    }

    pub fn status(&self) -> SchedulerStatus {
        let st = self.inner.state.lock();
        let avg_wait = if st.wait_samples_ms.is_empty() {
            0.0
        } else {
            let sum: f64 = st.wait_samples_ms.iter().sum();
            ((sum / st.wait_samples_ms.len() as f64) * 100.0).round() / 100.0
        };
        let slots = st
            .active
            .values()
            .map(|r| SlotSnapshot {
                slot_id: r.slot_id,
                request_id: r.request_id.clone(),
                session_key: r.session_key.clone(),
                state: "active".into(),
                queue_wait_ms: (r.queue_wait_ms * 100.0).round() / 100.0,
            })
            .collect();
        SchedulerStatus {
            active_count: st.active.len(),
            queued_count: st.queue.len(),
            max_concurrency: st.max_concurrency,
            completed_total: st.completed_total,
            cancelled_total: st.cancelled_total,
            failed_total: st.failed_total,
            avg_queue_wait_ms: avg_wait,
            slots,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn scheduler_acquires_and_releases_slots() {
        let sched = NovaConcurrentScheduler::new(2, 16);
        let t1 = sched.acquire("r1".into(), "s1".into(), None).await.unwrap();
        let t2 = sched.acquire("r2".into(), "s2".into(), None).await.unwrap();
        assert_eq!(sched.status().active_count, 2);
        drop(t1);
        drop(t2);
        let st = sched.status();
        assert_eq!(st.active_count, 0);
        assert_eq!(st.completed_total, 2);
    }
}
