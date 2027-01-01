use super::*;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

fn engine() -> EngineIdentity {
    EngineIdentity {
        epoch: 7,
        process_id: 42,
        process_birth: 12345,
        transport_session: 88,
        model_digest: [11; 32],
        execution_digest: [22; 32],
    }
}
fn spec() -> RequestSpec {
    RequestSpec {
        input_tokens: 11,
        max_new_tokens: 20,
        request_digest: [33; 32],
        serial_text_only: true,
    }
}
fn book(slots: u8, bytes: u64) -> CheckpointBook {
    CheckpointBook::for_cpu_fixture(engine(), slots, bytes).unwrap()
}
fn cp(tx: Transaction, handle: u128, delivered: u32, bytes: u64) -> Checkpoint {
    Checkpoint {
        handle,
        owner: tx.request,
        capture_sequence: tx.sequence,
        state_digest: [44; 32],
        request_digest: spec().request_digest,
        cursor: spec().cursor(delivered).unwrap(),
        retained_bytes: bytes,
        manifest: REQUIRED_STATE,
    }
}
fn paused(c: Checkpoint, slot: u8) -> Receipt {
    Receipt::Paused {
        checkpoint: c,
        old_slot: slot,
        quiesced_and_released: true,
    }
}
fn resumed(c: Checkpoint, slot: u8) -> Receipt {
    Receipt::Resumed {
        checkpoint: c,
        new_slot: slot,
        restored_and_consumed: true,
    }
}
const CLEAN: Receipt = Receipt::Cancelled {
    prior_ops_fenced: true,
    all_resources_reclaimed: true,
};

#[test]
fn production_default_never_enables() {
    let mut b = CheckpointBook::default();
    assert!(!LIVE_PREEMPTION_SUPPORTED);
    assert!(!b.admission_available());
    assert_eq!(b.admit(1, 0, spec()), Err(Error::Disabled));
    assert_eq!(
        b.pause(
            RequestKey {
                id: 1,
                generation: 1
            },
            64
        ),
        Err(Error::Disabled)
    );
    assert_eq!(
        CheckpointBook::for_cpu_fixture(
            EngineIdentity {
                transport_session: 0,
                ..engine()
            },
            1,
            64
        )
        .err(),
        Some(Error::Invalid)
    );
    assert!(CheckpointBook::for_cpu_fixture(engine(), 9, 1024).is_err());
}

#[test]
fn pending_pause_keeps_slot_then_resume_reserves_destination() {
    let mut b = book(2, 128);
    let k = b.admit(1, 0, spec()).unwrap();
    b.delivered(engine(), k, 1).unwrap();
    let tx = b.pause(k, 100).unwrap().transaction();
    assert!(b.slot_busy(0));
    assert_eq!(b.reserved_bytes(), 100);
    assert_eq!(b.admit(2, 0, spec()), Err(Error::Full));
    // output already in flight is ordered before the eventual acknowledgement.
    b.delivered(engine(), k, 2).unwrap();
    let c = cp(tx, 7, 2, 70);
    b.acknowledge(tx, paused(c, 0)).unwrap();
    assert!(!b.slot_busy(0));
    assert_eq!(b.reserved_bytes(), 70);
    assert_eq!(b.status(k).unwrap().phase, Phase::Paused);
    let peer = b.admit(2, 0, spec()).unwrap();
    assert_eq!(b.resume(k, 0), Err(Error::Full));
    let r = b.resume(k, 1).unwrap().transaction();
    assert!(b.slot_busy(1));
    assert_eq!(b.reserved_bytes(), 70);
    b.acknowledge(r, resumed(c, 1)).unwrap();
    assert_eq!(b.status(k).unwrap().phase, Phase::Running);
    assert_eq!(b.status(k).unwrap().delivered, 2);
    assert_eq!(b.reserved_bytes(), 0);
    assert!(b.slot_busy(0));
    assert!(b.slot_busy(1));
    b.delivered(engine(), k, 3).unwrap();
    assert_eq!(b.status(peer).unwrap().delivered, 0);
}

#[test]
fn explicit_unchanged_rejection_and_duplicate_receipt() {
    let mut b = book(1, 128);
    let k = b.admit(1, 0, spec()).unwrap();
    let tx = b.pause(k, 128).unwrap().transaction();
    b.acknowledge(tx, Receipt::RejectedUnchanged).unwrap();
    assert!(b.slot_busy(0));
    assert_eq!(b.reserved_bytes(), 0);
    assert_eq!(
        b.acknowledge(tx, Receipt::RejectedUnchanged),
        Err(Error::Stale)
    );
    let p = b.pause(k, 128).unwrap().transaction();
    let c = cp(p, 7, 0, 64);
    b.acknowledge(p, paused(c, 0)).unwrap();
    let r = b.resume(k, 0).unwrap().transaction();
    b.acknowledge(r, Receipt::RejectedUnchanged).unwrap();
    assert!(!b.slot_busy(0));
    assert_eq!(b.reserved_bytes(), 64);
    let r2 = b.resume(k, 0).unwrap().transaction();
    assert_ne!(r.sequence, r2.sequence);
    b.acknowledge(r2, resumed(c, 0)).unwrap();
}

#[test]
fn all_manifest_sections_and_exact_boundary_required() {
    for bit in 0..8 {
        let mut b = book(1, 100);
        let k = b.admit(1, 0, spec()).unwrap();
        let tx = b.pause(k, 100).unwrap().transaction();
        let mut c = cp(tx, 7, 0, 32);
        c.manifest &= !(1 << bit);
        assert_eq!(b.acknowledge(tx, paused(c, 0)), Err(Error::Uncertain));
        assert!(!b.admission_available());
        assert!(b.slot_busy(0));
        assert_eq!(b.reserved_bytes(), 100);
    }
    for invalid in 0..9 {
        let mut b = book(1, 100);
        let k = b.admit(1, 0, spec()).unwrap();
        let tx = b.pause(k, 100).unwrap().transaction();
        let mut c = cp(tx, 7, 0, 32);
        match invalid {
            0 => c.cursor.delivered = 1,
            1 => c.cursor.ingested -= 1,
            2 => c.cursor.remaining -= 1,
            3 => c.request_digest = [0; 32],
            4 => c.state_digest = [0; 32],
            5 => c.retained_bytes = 101,
            6 => c.owner.generation += 1,
            7 => c.capture_sequence += 1,
            8 => c.handle = 0,
            _ => unreachable!(),
        }
        assert_eq!(b.acknowledge(tx, paused(c, 0)), Err(Error::Uncertain));
        assert!(b.slot_busy(0));
    }
}

#[test]
fn stale_epoch_model_process_session_operation_and_reused_id() {
    let mut b = book(1, 100);
    let k = b.admit(1, 0, spec()).unwrap();
    let tx = b.pause(k, 100).unwrap().transaction();
    let c = cp(tx, 7, 0, 32);
    for new in [
        EngineIdentity {
            epoch: 8,
            ..engine()
        },
        EngineIdentity {
            process_id: 43,
            ..engine()
        },
        EngineIdentity {
            process_birth: 12346,
            ..engine()
        },
        EngineIdentity {
            transport_session: 89,
            ..engine()
        },
        EngineIdentity {
            model_digest: [45; 32],
            ..engine()
        },
        EngineIdentity {
            execution_digest: [46; 32],
            ..engine()
        },
    ] {
        assert_eq!(
            b.acknowledge(Transaction { engine: new, ..tx }, paused(c, 0)),
            Err(Error::Stale)
        );
    }
    assert_eq!(
        b.acknowledge(
            Transaction {
                sequence: tx.sequence + 1,
                ..tx
            },
            paused(c, 0)
        ),
        Err(Error::Stale)
    );
    b.acknowledge(tx, paused(c, 0)).unwrap();
    let cancel = b.cancel(k).unwrap().transaction();
    b.acknowledge(cancel, CLEAN).unwrap();
    let newer = b.admit(1, 0, spec()).unwrap();
    assert_ne!(newer.generation, k.generation);
    assert_eq!(b.acknowledge(tx, paused(c, 0)), Err(Error::Stale));
    assert_eq!(b.delivered(engine(), k, 1), Err(Error::Stale));
    assert_eq!(b.status(newer).unwrap().delivered, 0);
}

#[test]
fn cancel_supersedes_pending_and_only_fenced_cleanup_releases() {
    for during_resume in [false, true] {
        let mut b = book(1, 100);
        let k = b.admit(1, 0, spec()).unwrap();
        let p = b.pause(k, 100).unwrap().transaction();
        let c = cp(p, 7, 0, 64);
        let (old, old_reply) = if during_resume {
            b.acknowledge(p, paused(c, 0)).unwrap();
            (b.resume(k, 0).unwrap().transaction(), resumed(c, 0))
        } else {
            (p, paused(c, 0))
        };
        let cancel = b.cancel(k).unwrap().transaction();
        assert_eq!(b.acknowledge(old, old_reply), Err(Error::Stale));
        assert!(b.slot_busy(0));
        assert!(b.reserved_bytes() > 0);
        assert_eq!(
            b.acknowledge(
                cancel,
                Receipt::Cancelled {
                    prior_ops_fenced: false,
                    all_resources_reclaimed: true
                }
            ),
            Err(Error::Uncertain)
        );
        assert!(b.slot_busy(0));
        let retry = b.cancel(k).unwrap().transaction();
        b.acknowledge(retry, CLEAN).unwrap();
        assert!(b.admission_available());
        assert!(!b.slot_busy(0));
        assert_eq!(b.reserved_bytes(), 0);
    }
}

#[test]
fn timeout_quarantines_multiple_until_each_cleanup() {
    let mut b = book(2, 150);
    let a = b.admit(1, 0, spec()).unwrap();
    let z = b.admit(2, 1, spec()).unwrap();
    let p = b.pause(a, 70).unwrap().transaction();
    let q = b.pause(z, 80).unwrap().transaction();
    assert_eq!(b.acknowledge(p, Receipt::Unknown), Err(Error::Uncertain));
    assert_eq!(b.acknowledge(q, Receipt::Unknown), Err(Error::Uncertain));
    let ca = b.cancel(a).unwrap().transaction();
    let cz = b.cancel(z).unwrap().transaction();
    b.acknowledge(ca, CLEAN).unwrap();
    assert!(!b.admission_available());
    assert!(b.slot_busy(1));
    assert_eq!(b.reserved_bytes(), 80);
    assert_eq!(b.admit(3, 0, spec()), Err(Error::Uncertain));
    b.acknowledge(cz, CLEAN).unwrap();
    assert!(b.admission_available());
    assert_eq!(b.reserved_bytes(), 0);
}

#[test]
fn disconnect_never_auto_unquarantines_or_promises_job_exit() {
    let mut b = book(1, 100);
    let k = b.admit(1, 0, spec()).unwrap();
    let p = b.pause(k, 100).unwrap().transaction();
    b.disconnected(engine()).unwrap();
    assert_eq!(
        b.acknowledge(p, paused(cp(p, 7, 0, 64), 0)),
        Err(Error::Stale)
    );
    assert!(b.slot_busy(0));
    assert_eq!(b.reserved_bytes(), 100);
    assert_eq!(
        b.verified_owned_process_exit(EngineIdentity {
            process_birth: 8,
            ..engine()
        }),
        Err(Error::Stale)
    );
    // No wire command can be issued through the lost IPC identity.
    assert_eq!(b.cancel(k), Err(Error::Uncertain));
    assert!(!b.admission_available());
    b.verified_owned_process_exit(engine()).unwrap();
    assert_eq!(b.reserved_bytes(), 0);
    assert!(!b.admission_available());
}

#[test]
fn normal_terminal_or_partial_release_is_not_a_checkpoint() {
    let mut b = book(1, 100);
    let k = b.admit(1, 0, spec()).unwrap();
    let tx = b.pause(k, 100).unwrap().transaction();
    assert_eq!(b.completed(engine(), k, true), Err(Error::Uncertain));
    assert_eq!(
        b.acknowledge(tx, paused(cp(tx, 7, 0, 64), 0)),
        Err(Error::Stale)
    );
    assert!(b.slot_busy(0));
    assert_eq!(b.reserved_bytes(), 100);
    let mut b = book(1, 100);
    let k = b.admit(1, 0, spec()).unwrap();
    let tx = b.pause(k, 100).unwrap().transaction();
    assert_eq!(
        b.acknowledge(
            tx,
            Receipt::Paused {
                checkpoint: cp(tx, 7, 0, 64),
                old_slot: 0,
                quiesced_and_released: false
            }
        ),
        Err(Error::Uncertain)
    );
    assert!(b.slot_busy(0));
}

#[test]
fn resume_requires_exact_snapshot_and_no_early_output() {
    for early in [false, true] {
        let mut b = book(1, 100);
        let k = b.admit(1, 0, spec()).unwrap();
        let p = b.pause(k, 100).unwrap().transaction();
        let c = cp(p, 7, 0, 64);
        b.acknowledge(p, paused(c, 0)).unwrap();
        let r = b.resume(k, 0).unwrap().transaction();
        if early {
            assert_eq!(b.delivered(engine(), k, 1), Err(Error::Uncertain));
            assert_eq!(b.acknowledge(r, resumed(c, 0)), Err(Error::Stale));
        } else {
            let bad = Checkpoint {
                state_digest: [45; 32],
                ..c
            };
            assert_eq!(b.acknowledge(r, resumed(bad, 0)), Err(Error::Uncertain));
        }
        assert!(b.slot_busy(0));
        assert_eq!(b.reserved_bytes(), 64);
    }
}

#[test]
fn reservation_overflow_duplicate_and_unsupported_requests_rejected() {
    let mut b = book(2, u64::MAX);
    assert_eq!(
        b.admit(
            9,
            0,
            RequestSpec {
                serial_text_only: false,
                ..spec()
            }
        ),
        Err(Error::Invalid)
    );
    let a = b.admit(1, 0, spec()).unwrap();
    assert_eq!(b.admit(1, 1, spec()), Err(Error::Duplicate));
    let z = b.admit(2, 1, spec()).unwrap();
    let p = b.pause(a, u64::MAX).unwrap().transaction();
    assert_eq!(b.pause(z, 1), Err(Error::Budget));
    b.acknowledge(p, paused(cp(p, 7, 0, 50), 0)).unwrap();
    let q = b.pause(z, 100).unwrap().transaction();
    // Distinct owners must not share a retained private checkpoint handle.
    assert_eq!(
        b.acknowledge(q, paused(cp(q, 7, 0, 40), 1)),
        Err(Error::Uncertain)
    );
    assert_eq!(b.reserved_bytes(), 150);
    assert!(!b.slot_busy(0));
    assert!(b.slot_busy(1));
}

#[test]
fn paused_request_count_is_bounded_even_with_free_slots() {
    let mut b = book(1, MAX_REQUESTS as u64);
    for i in 1..=MAX_REQUESTS as u64 {
        let k = b.admit(i, 0, spec()).unwrap();
        let p = b.pause(k, 1).unwrap().transaction();
        b.acknowledge(p, paused(cp(p, i.into(), 0, 1), 0)).unwrap();
    }
    assert!(!b.slot_busy(0));
    assert_eq!(b.admit(99, 0, spec()), Err(Error::Full));
}

// Independent threaded substitute with actual saved bytes: no regenerate/replay
// shortcut. This exercises ownership and transaction order, not native GPU
// numerics, IPC authentication, a production wire codec or real SHA verification.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CpuState {
    rng: u64,
    recurrent: u64,
    kv: u64,
    n: u32,
    penalty: [u32; 8],
}
impl CpuState {
    fn new(seed: u64) -> Self {
        Self {
            rng: seed,
            recurrent: seed ^ 123,
            kv: seed * 19,
            n: 0,
            penalty: [0; 8],
        }
    }
    fn step(&mut self) -> u32 {
        self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.recurrent = self.recurrent.rotate_left(5) ^ self.kv;
        let base = ((self.rng >> 32) ^ self.recurrent) % 8;
        let tok = (base as u32 + self.penalty[base as usize]) % 8;
        self.penalty[tok as usize] += 1;
        self.kv = self.kv.rotate_left(7) ^ u64::from(tok) ^ self.rng;
        self.n += 1;
        tok
    }
    fn bytes(&self) -> Vec<u8> {
        let mut v = Vec::new();
        for x in [self.rng, self.recurrent, self.kv] {
            v.extend(x.to_le_bytes());
        }
        v.extend(self.n.to_le_bytes());
        for p in self.penalty {
            v.extend(p.to_le_bytes());
        }
        v
    }
    fn from_bytes(v: &[u8]) -> Self {
        assert_eq!(v.len(), 60);
        let a = |o: usize| u64::from_le_bytes(v[o..o + 8].try_into().unwrap());
        let b = |o: usize| u32::from_le_bytes(v[o..o + 4].try_into().unwrap());
        Self {
            rng: a(0),
            recurrent: a(8),
            kv: a(16),
            n: b(24),
            penalty: std::array::from_fn(|i| b(28 + 4 * i)),
        }
    }
}
// Deliberately a test checksum only. The real adapter needs SHA-256/integrity.
fn digest(v: &[u8]) -> Digest {
    let mut d = [0u8; 32];
    for (i, &x) in v.iter().enumerate() {
        d[i % 32] = d[i % 32].wrapping_mul(31).wrapping_add(x).wrapping_add(1);
    }
    d
}
enum Work {
    Start(RequestKey, u8, u64),
    Next(RequestKey),
    Control(Command),
    State(RequestKey),
    Terminal(RequestKey),
}
#[derive(Debug)]
enum Answer {
    Ok,
    Token(u32, u32),
    Receipt(Transaction, Receipt),
    State(CpuState),
}
#[test]
fn threaded_cpu_checkpoint_actual_state_restore_exact_stream_and_slot_reuse() {
    let (mut b, mut direct_a, mut direct_b) = (book(2, 1024), CpuState::new(17), CpuState::new(42));
    let (wt, wr) = mpsc::channel::<Work>();
    let (at, ar) = mpsc::channel::<Answer>();
    let worker = thread::spawn(move || {
        let mut live = BTreeMap::<RequestKey, (u8, CpuState)>::new();
        let mut saved = BTreeMap::<RequestKey, (Checkpoint, Vec<u8>)>::new();
        while let Ok(w) = wr.recv() {
            let ans = match w {
                Work::Start(k, s, seed) => {
                    assert!(!live.values().any(|v| v.0 == s));
                    live.insert(k, (s, CpuState::new(seed)));
                    Answer::Ok
                }
                Work::Next(k) => {
                    let state = &mut live.get_mut(&k).unwrap().1;
                    let token = state.step();
                    Answer::Token(state.n, token)
                }
                Work::State(k) => Answer::State(live[&k].1.clone()),
                Work::Terminal(k) => {
                    live.remove(&k).unwrap();
                    Answer::Ok
                }
                Work::Control(cmd) => {
                    let tx = cmd.transaction();
                    let reply = match cmd {
                        Command::Pause {
                            slot,
                            reserve_bytes,
                            ..
                        } => {
                            let (s, state) = live.remove(&tx.request).unwrap();
                            assert_eq!(s, slot);
                            let bytes = state.bytes();
                            assert!((bytes.len() as u64) <= reserve_bytes);
                            let cp = Checkpoint {
                                state_digest: digest(&bytes),
                                ..cp(tx, u128::from(tx.sequence), state.n, bytes.len() as u64)
                            };
                            saved.insert(tx.request, (cp, bytes));
                            paused(cp, slot)
                        }
                        Command::Resume {
                            slot, checkpoint, ..
                        } => {
                            let (c, bytes) = saved.remove(&tx.request).unwrap();
                            assert_eq!(c, checkpoint);
                            assert_eq!(c.state_digest, digest(&bytes));
                            assert!(!live.values().any(|v| v.0 == slot));
                            let state = CpuState::from_bytes(&bytes);
                            assert_eq!(state.n, c.cursor.delivered);
                            live.insert(tx.request, (slot, state));
                            resumed(c, slot)
                        }
                        Command::Cancel { .. } => {
                            live.remove(&tx.request);
                            saved.remove(&tx.request);
                            CLEAN
                        }
                    };
                    Answer::Receipt(tx, reply)
                }
            };
            at.send(ans).unwrap();
        }
        assert!(live.is_empty() && saved.is_empty());
    });
    let exchange = |w| {
        wt.send(w).unwrap();
        ar.recv_timeout(Duration::from_secs(2)).unwrap()
    };
    let step = |b: &mut CheckpointBook, k, reference: &mut CpuState| {
        let expected = reference.step();
        if let Answer::Token(n, t) = exchange(Work::Next(k)) {
            assert_eq!(t, expected);
            assert_eq!(n, reference.n);
            b.delivered(engine(), k, n).unwrap();
        } else {
            panic!("expected token");
        }
    };
    let ack = |b: &mut CheckpointBook, cmd| {
        if let Answer::Receipt(tx, receipt) = exchange(Work::Control(cmd)) {
            b.acknowledge(tx, receipt).unwrap();
        } else {
            panic!("expected receipt");
        }
    };
    let a = b.admit(1, 0, spec()).unwrap();
    assert!(matches!(exchange(Work::Start(a, 0, 17)), Answer::Ok));
    for _ in 0..7 {
        step(&mut b, a, &mut direct_a);
    }
    let p = b.pause(a, 128).unwrap();
    ack(&mut b, p);
    assert!(!b.slot_busy(0));
    let z = b.admit(2, 0, spec()).unwrap();
    assert!(matches!(exchange(Work::Start(z, 0, 42)), Answer::Ok));
    for _ in 0..4 {
        step(&mut b, z, &mut direct_b);
    }
    let r = b.resume(a, 1).unwrap();
    ack(&mut b, r);
    for _ in 7..20 {
        step(&mut b, a, &mut direct_a);
        step(&mut b, z, &mut direct_b);
    }
    for _ in 0..3 {
        step(&mut b, z, &mut direct_b);
    }
    for (k, expected) in [(a, direct_a), (z, direct_b)] {
        match exchange(Work::State(k)) {
            Answer::State(actual) => assert_eq!(actual, expected),
            _ => panic!("state"),
        }
        assert!(matches!(exchange(Work::Terminal(k)), Answer::Ok));
        b.completed(engine(), k, true).unwrap();
    }
    assert_eq!(b.reserved_bytes(), 0);
    assert!(!b.slot_busy(0) && !b.slot_busy(1));
    drop(wt);
    worker.join().unwrap();
}
