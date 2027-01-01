//! Multi-slot (`1..=8`) async request concurrency scheduler with session affinity & cancellation.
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
    pub discipline: String,
    pub aging_ms: u64,
    pub running_preemption: bool,
    pub active_count: usize,
    pub queued_count: usize,
    pub max_concurrency: usize, // logical request permits, not necessarily resident device slots
    #[serde(skip_serializing_if="Option::is_none")]
    pub native_resident_capacity:Option<usize>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub private_offload_lab:Option<bool>,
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

    /// A validated terminal success can race an already-queued cancel.
    /// Account its observed result, not the user's earlier desired action.
    pub(crate) fn mark_completed(mut self){
        self.finished=true;
        self.scheduler.release_slot(self.slot_id,&self.request_id,false,false);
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
    priority:i8,
    request_id: String,
    session_key: String,
    enqueued_at: Instant,
    cancelled: Arc<AtomicBool>,
}

/// A dropped acquire future must not leave a ghost at the head of the queue.
struct QueuedLease { inner: Arc<SchedulerInner>, id: String, token: Arc<AtomicBool> }
impl Drop for QueuedLease {
    fn drop(&mut self){let mut s=self.inner.state.lock(); if let Some(p)=s.queue.iter().position(|x|x.request_id==self.id&&Arc::ptr_eq(&x.cancelled,&self.token)){s.queue.remove(p);s.cancelled_total+=1;drop(s);self.inner.notify.notify_waiters();}}
}
struct ActiveItem {
    priority:i8,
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
    age_limit:std::time::Duration,
    hard_cap:usize,
    resident_cap:Option<usize>,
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
        Self::new_with_age(max_concurrency,max_queue_size,std::time::Duration::from_secs(2))
    }
    fn new_with_age(max_concurrency:usize,max_queue_size:usize,age_limit:std::time::Duration)->Self {
        Self::new_with_cap(max_concurrency,max_queue_size,age_limit,8,None)
    }
    /// Only a verified owned native LAB handshake may pass this cap.
    /// The normal constructor and production scheduler remain <=8.
    pub(crate) fn new_verified_continuous_lab(actual_slots:u32)->anyhow::Result<Self>{
        anyhow::ensure!((2..=16).contains(&actual_slots),"invalid native LAB slot receipt");
        Ok(Self::new_with_cap(actual_slots as usize,64,std::time::Duration::from_secs(2),actual_slots as usize,Some(actual_slots as usize)))
    }
    pub(crate) fn new_verified_offload_lab(actual_slots:u32)->anyhow::Result<Self>{
        anyhow::ensure!((2..=16).contains(&actual_slots),"invalid native LAB slot receipt");
        let resident=actual_slots as usize;
        // At most one extra logical admitted request. The native engine
        // still owns exactly resident physical slots plus its bounded queue.
        Ok(Self::new_with_cap(resident+1,64,std::time::Duration::from_secs(2),resident+1,Some(resident)))
    }
    fn new_with_cap(max_concurrency:usize,max_queue_size:usize,age_limit:std::time::Duration,hard_cap:usize,resident_cap:Option<usize>)->Self {
        Self {
            inner: Arc::new(SchedulerInner {
                state: Mutex::new(SchedulerState {
                    max_concurrency: max_concurrency.clamp(1, hard_cap),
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
                age_limit,
                hard_cap,
                resident_cap,
            }),
        }
    }

    pub fn set_max_concurrency(&self, n: usize) {
        let clamped = n.clamp(1, self.inner.hard_cap);
        self.inner.state.lock().max_concurrency = clamped;
        self.inner.notify.notify_waiters();
    }

    /// Select the oldest aged waiter first; otherwise take highest priority,
    /// most recent first, then prefer its previous slot when actually free.
    /// Dispatch occurs on free slots only. No ongoing generation/KV state is interrupted.
    pub async fn acquire(
        &self,
        request_id: String,
        session_key: String,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> anyhow::Result<TicketGuard> {
        self.acquire_with_priority(request_id,session_key,external_cancel,0).await
    }

    pub async fn acquire_with_priority(&self, request_id:String, session_key:String, external_cancel:Option<Arc<AtomicBool>>, priority:i8)->anyhow::Result<TicketGuard> {
        self.acquire_with_native_offload(request_id,session_key,external_cancel,priority,||false).await
    }
    /// The extra private permit is for real physical offload or a strictly
    /// higher-priority challenger, not another ordinary request waiting in
    /// native admission while an urgent waiter is blocked here. The caller
    /// supplies only actual native offloaded phase, never a desired pause.
    pub(crate) async fn acquire_with_native_offload(&self,request_id:String,session_key:String,
        external_cancel:Option<Arc<AtomicBool>>,priority:i8,has_offloaded:impl Fn()->bool)->anyhow::Result<TicketGuard>{
        if !(-2..=2).contains(&priority){anyhow::bail!("priority must be -2..=2");}
        let cancel_flag = external_cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        {
            let mut st = self.inner.state.lock();
            if st.active.contains_key(&request_id) || st.queue.iter().any(|q|q.request_id==request_id){anyhow::bail!("duplicate request ID");}
            if st.queue.len() >= st.max_queue_size {
                anyhow::bail!("request queue full ({})", st.max_queue_size);
            }
            st.queue.push_back(QueuedItem {
                priority,
                request_id: request_id.clone(),
                session_key: session_key.clone(),
                enqueued_at: Instant::now(),
                cancelled: cancel_flag.clone(),
            });
        }
        let _queued=QueuedLease{inner:self.inner.clone(),id:request_id.clone(),token:cancel_flag.clone()};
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
                    let free_slot=st.last_session_slot.get(&session_key).copied().filter(|n|*n<st.max_concurrency&&!st.slot_owners.contains_key(n)).or_else(|| (0..st.max_concurrency).find(|s| !st.slot_owners.contains_key(s)));
                    if let Some(slot_id) = free_slot {
                        // Choose a waiter before considering its preferred slot.
                        let my_pos = st.queue.iter().position(|q| q.request_id == request_id);
                        let spare_only=self.inner.resident_cap.is_some_and(|n|st.active.len()>=n);
                        let physical_spare=spare_only&&has_offloaded();
                        let eligible=|q:&QueuedItem|!q.cancelled.load(Ordering::Acquire)&&
                            (!spare_only||physical_spare||st.active.values().any(|a|a.priority<q.priority&&!a.cancelled.load(Ordering::Acquire)));
                        let next=st.queue.iter().enumerate().find(|(_,q)|eligible(q)&&q.enqueued_at.elapsed()>=self.inner.age_limit).map(|(i,_)|i)
                            .or_else(||st.queue.iter().enumerate().filter(|(_,q)|eligible(q)).max_by_key(|(i,q)|(q.priority,*i)).map(|(i,_)|i));
                        if next.is_some() && my_pos==next {
                            let item = st.queue.remove(my_pos.unwrap()).unwrap();
                            let wait_ms = item.enqueued_at.elapsed().as_secs_f64() * 1000.0;
                            if st.wait_samples_ms.len() >= 200 {
                                st.wait_samples_ms.pop_front();
                            }
                            st.wait_samples_ms.push_back(wait_ms);
                            st.slot_owners.insert(slot_id, item.request_id.clone());
                            if !item.session_key.is_empty() {
                                if st.last_session_slot.len()>=1024 && !st.last_session_slot.contains_key(&item.session_key) { if let Some(k)=st.last_session_slot.keys().next().cloned(){st.last_session_slot.remove(&k);} }
                                st.last_session_slot.insert(item.session_key.clone(), slot_id);
                            }
                            st.active.insert(
                                item.request_id.clone(),
                                ActiveItem {
                                    priority:item.priority,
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
            discipline:"priority_lifo_aged_fifo".to_owned(),aging_ms:self.inner.age_limit.as_millis() as u64,running_preemption:crate::preemption_contract::LIVE_PREEMPTION_SUPPORTED,
            active_count: st.active.len(),
            queued_count: st.queue.len(),
            max_concurrency: st.max_concurrency,
            native_resident_capacity:self.inner.resident_cap,
            private_offload_lab:self.inner.resident_cap.map(|n|self.inner.hard_cap>n),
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
    async fn verified_continuous_scheduler_admits_exactly_sixteen_and_keeps_pause_lease(){
        use std::time::Duration;
        let s=NovaConcurrentScheduler::new_verified_continuous_lab(16).unwrap();
        let mut guards=Vec::new();
        for n in 0..16{
            guards.push(s.acquire(format!("lab-{n}"),"".into(),None).await.unwrap());
        }
        assert_eq!(s.status().active_count,16);
        let mut attempt=Box::pin(s.acquire("late".into(),"".into(),None));
        assert!(tokio::time::timeout(Duration::from_millis(5),&mut attempt).await.is_err());
        // The paused request still occupies its real native slot. We do not
        // fabricate availability or offload by dropping its Rust permit.
        assert_eq!(s.status().active_count,16);
        guards.pop().unwrap().mark_cancelled();
        let new=tokio::time::timeout(Duration::from_secs(1),attempt).await.unwrap().unwrap();
        assert_eq!(s.status().active_count,16);
        drop(new);drop(guards);
        s.set_max_concurrency(99);assert_eq!(s.status().max_concurrency,16);
        let normal=NovaConcurrentScheduler::new(99,64);assert_eq!(normal.status().max_concurrency,8);
        assert!(NovaConcurrentScheduler::new_verified_continuous_lab(17).is_err());
    }

    #[tokio::test]
    async fn priority_lifo_but_aged_queue_head_is_not_starved() {
        use std::time::Duration;
        async fn run(aged:bool)->Vec<String> {
            let s=NovaConcurrentScheduler::new_with_age(1,16,if aged{Duration::from_millis(40)}else{Duration::from_secs(600)});
            let active=s.acquire("owner".into(),String::new(),None).await.unwrap();
            let (tx,mut rx)=tokio::sync::mpsc::unbounded_channel();
            for (i,(id,prio)) in [("old",-2),("high",2),("recent",0),("newest",0)].into_iter().enumerate(){
                let q=s.clone();let t=tx.clone();
                tokio::spawn(async move{let g=q.acquire_with_priority(id.into(),String::new(),None,prio).await.unwrap();t.send(id.to_owned()).unwrap();drop(g);});
                while s.status().queued_count!=i+1{tokio::task::yield_now().await;}
            }
            if aged{tokio::time::sleep(Duration::from_millis(50)).await;}
            assert!(!s.status().running_preemption);drop(active);drop(tx);
            let mut order=vec![];while let Some(id)=rx.recv().await{order.push(id);}order
        }
        assert_eq!(run(false).await,["high","newest","recent","old"]);
        assert_eq!(run(true).await,["old","high","recent","newest"]);
        let s=NovaConcurrentScheduler::new(1,8);
        assert!(s.acquire_with_priority("bad".into(),String::new(),None,-3).await.is_err());
    }

    #[tokio::test]
    async fn eight_distinct_slots_and_aborted_queue_waiter() {
        let s=NovaConcurrentScheduler::new(8,32);
        let mut batch=Vec::new();
        for n in 0..8 {batch.push(s.acquire(format!("r{n}"),String::new(),None).await.unwrap());}
        assert_eq!(s.status().active_count,8);
        assert!(s.acquire("r0".into(),"".into(),None).await.is_err());
        let clone=s.clone();
        let handle=tokio::spawn(async move{clone.acquire("dropped".into(),String::new(),None).await});
        while s.status().queued_count==0 {tokio::task::yield_now().await;}
        handle.abort();let _=handle.await; assert_eq!(s.status().queued_count,0);
        assert_eq!(s.status().active_count,8);drop(batch);assert_eq!(s.status().completed_total,8);
    }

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
