//! Default-off checkpoint hand-off contract, isolated from the production scheduler.
//!
//! Native r6 has prefix caches and cooperative live-slot GPU yields, NOT a
//! complete request checkpoint/resume protocol. A pause acknowledgement must
//! prove request state and SLOT release, not merely acceptance or a cache hit.
//! No production worker can construct an enabled book today. The CPU fixture
//! exercises this contract; it does not certify any GPU backend.
//!
//! Transport adapter requirements: bind to a verified owned process birth/IPC
//! identity and engine epoch, read replies in stream order, use unique request
//! generations, and fence every previous operation on cancellation. Receipt
//! fields describe actual backend results, not controller-side predictions.
//! An untrusted peer or CPU fixture cannot grant native production capability.

use std::collections::BTreeMap;

pub const LIVE_PREEMPTION_SUPPORTED: bool = false;
pub const LIVE_PREEMPTION_REASON: &str = "request_checkpoint_resume_wire_missing";
pub const LAB_PROTOCOL: &str = "MN_CHECKPOINT_V1";
pub const MAX_SLOTS: u8 = 8;
pub const MAX_REQUESTS: usize = 16;
pub type Digest = [u8; 32];
// Each section must be independently captured and integrity-checked by the
// backend before acknowledgement. "Not applicable" (e.g. disabled PLE)
// also requires an explicit immutable execution-mode record.
pub const STATE_KV: u16 = 1 << 0;
pub const STATE_RECURRENT: u16 = 1 << 1;
pub const STATE_POSITION_PLE: u16 = 1 << 2;
pub const STATE_NEXT_TOKEN: u16 = 1 << 3;
pub const STATE_SAMPLER_RNG: u16 = 1 << 4;
pub const STATE_PENALTIES: u16 = 1 << 5;
pub const STATE_STREAM_STOP: u16 = 1 << 6;
pub const STATE_REQUEST_OPTIONS: u16 = 1 << 7;
pub const REQUIRED_STATE: u16 = STATE_KV
    | STATE_RECURRENT
    | STATE_POSITION_PLE
    | STATE_NEXT_TOKEN
    | STATE_SAMPLER_RNG
    | STATE_PENALTIES
    | STATE_STREAM_STOP
    | STATE_REQUEST_OPTIONS;

// Exact process/launch identity; deliberately not "same model name".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineIdentity {
    pub epoch: u64,
    pub process_id: u32,
    pub process_birth: u64,
    pub transport_session: u128,
    pub model_digest: Digest,
    pub execution_digest: Digest, // layout, precision, backend build, device identity, etc.
}
impl EngineIdentity {
    fn valid(&self) -> bool {
        self.epoch != 0
            && self.process_id != 0
            && self.process_birth != 0
            && self.transport_session != 0
            && self.model_digest != [0; 32]
            && self.execution_digest != [0; 32]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequestKey {
    pub id: u64,
    pub generation: u64,
}

// v1 only covers serial text on a completed, quiescent decode boundary.
// Vision/JGEN/speculative paths need their own extra continuation state and
// native boundary proof; they cannot receive a v1 request descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestSpec {
    pub input_tokens: u32,
    pub max_new_tokens: u32,
    pub request_digest: Digest, // prompt, tokenizer, sampling, EOS, stop/detokenizer contract
    pub serial_text_only: bool,
}
impl RequestSpec {
    fn valid(self) -> bool {
        self.serial_text_only
            && self.input_tokens > 0
            && self.max_new_tokens > 0
            && self.input_tokens.checked_add(self.max_new_tokens).is_some()
            && self.request_digest != [0; 32]
    }
    fn cursor(self, delivered: u32) -> Option<Cursor> {
        // Every delivered token must be ingested; the next token has not yet
        // been delivered. Never infer that from the native hist length alone.
        if delivered >= self.max_new_tokens {
            return None;
        }
        Some(Cursor {
            delivered,
            ingested: self.input_tokens.checked_add(delivered)?,
            remaining: self.max_new_tokens - delivered,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cursor {
    pub delivered: u32,
    pub ingested: u32,
    pub remaining: u32,
}

/// A private backend-owned handle to COMPLETE request state. Not a public file
/// path, radix node id, ordinary KV prefix, or speculative cache reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    pub handle: u128,
    pub owner: RequestKey,
    pub capture_sequence: u64,
    pub state_digest: Digest, // full serialized-state integrity
    pub request_digest: Digest,
    pub cursor: Cursor,
    pub retained_bytes: u64, // actual measured retention, not host free RAM
    pub manifest: u16,
}
impl Checkpoint {
    fn valid(self, spec: RequestSpec, delivered: u32, reserved: u64) -> bool {
        self.handle != 0
            && self.state_digest != [0; 32]
            && self.request_digest == spec.request_digest
            && spec.cursor(delivered) == Some(self.cursor)
            && self.retained_bytes > 0
            && self.retained_bytes <= reserved
            && self.manifest == REQUIRED_STATE
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transaction {
    pub engine: EngineIdentity,
    pub request: RequestKey,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Pause {
        tx: Transaction,
        slot: u8,
        reserve_bytes: u64,
    },
    Resume {
        tx: Transaction,
        slot: u8,
        checkpoint: Checkpoint,
    },
    // Backend must fence all older operations for this request, dispose of
    // any live slot and private checkpoint, and acknowledge actual reclamation.
    Cancel {
        tx: Transaction,
    },
}
impl Command {
    pub fn transaction(self) -> Transaction {
        match self {
            Self::Pause { tx, .. } | Self::Resume { tx, .. } | Self::Cancel { tx } => tx,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Receipt {
    Paused {
        checkpoint: Checkpoint,
        old_slot: u8,
        quiesced_and_released: bool,
    },
    Resumed {
        checkpoint: Checkpoint,
        new_slot: u8,
        restored_and_consumed: bool,
    },
    RejectedUnchanged, // only if backend positively proved no state mutation
    Cancelled {
        prior_ops_fenced: bool,
        all_resources_reclaimed: bool,
    },
    Unknown, // timeout, partial write, EOF, failed proof, ambiguous outcome
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Running,
    PausePending,
    Paused,
    ResumePending,
    CancelPending,
    InDoubt,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Disabled,
    Invalid,
    Full,
    Duplicate,
    Missing,
    Busy,
    Budget,
    Stale,
    Uncertain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestStatus {
    pub phase: Phase,
    pub slot: Option<u8>,
    pub delivered: u32,
    pub reserved_bytes: u64,
}
struct Entry {
    spec: RequestSpec,
    state: RequestStatus,
    operation: Option<u64>,
    uncertain: bool,
    checkpoint: Option<Checkpoint>,
}

/// A bounded ledger, NOT a scheduler or GPU allocator. It retains reservations
/// after ambiguous outcomes until authenticated cleanup or verified owned-process
/// termination. Authorization for the physical memory allocation remains the
/// worker's responsibility.
#[derive(Default)]
pub struct CheckpointBook {
    engine: Option<EngineIdentity>, // None in all production builds today
    accepting: bool,
    transport_lost: bool,
    slots: u8,
    byte_cap: u64,
    next_generation: u64,
    next_operation: u64,
    records: BTreeMap<RequestKey, Entry>,
}

impl CheckpointBook {
    // Private until a native adapter establishes a real capability handshake.
    // The only enabling constructor is compiled solely for CPU contract tests.
    #[cfg(test)]
    fn for_cpu_fixture(engine: EngineIdentity, slots: u8, byte_cap: u64) -> Result<Self, Error> {
        if !engine.valid() || !(1..=MAX_SLOTS).contains(&slots) || byte_cap == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            engine: Some(engine),
            accepting: true,
            slots,
            byte_cap,
            ..Self::default()
        })
    }

    pub fn admission_available(&self) -> bool {
        self.accepting && self.engine.is_some()
    }
    pub fn status(&self, key: RequestKey) -> Option<RequestStatus> {
        self.records.get(&key).map(|e| e.state)
    }
    pub fn reserved_bytes(&self) -> u64 {
        // Reservation additions are checked against byte_cap on admission.
        self.records.values().map(|e| e.state.reserved_bytes).sum()
    }
    pub fn slot_busy(&self, slot: u8) -> bool {
        self.records.values().any(|e| e.state.slot == Some(slot))
    }
    fn require_enabled(&self) -> Result<EngineIdentity, Error> {
        self.engine
            .filter(EngineIdentity::valid)
            .ok_or(Error::Disabled)
    }
    fn allocate_tx(&mut self, key: RequestKey) -> Result<Transaction, Error> {
        let engine = self.require_enabled()?;
        self.next_operation = self.next_operation.checked_add(1).ok_or(Error::Full)?;
        Ok(Transaction {
            engine,
            request: key,
            sequence: self.next_operation,
        })
    }
    pub fn admit(&mut self, id: u64, slot: u8, spec: RequestSpec) -> Result<RequestKey, Error> {
        self.require_enabled()?;
        if !self.accepting {
            return Err(Error::Uncertain);
        }
        if !spec.valid() || id == 0 || slot >= self.slots {
            return Err(Error::Invalid);
        }
        if self.records.keys().any(|k| k.id == id) {
            return Err(Error::Duplicate);
        }
        if self.records.len() >= MAX_REQUESTS || self.slot_busy(slot) {
            return Err(Error::Full);
        }
        self.next_generation = self.next_generation.checked_add(1).ok_or(Error::Full)?;
        let key = RequestKey {
            id,
            generation: self.next_generation,
        };
        self.records.insert(
            key,
            Entry {
                spec,
                operation: None,
                uncertain: false,
                checkpoint: None,
                state: RequestStatus {
                    phase: Phase::Running,
                    slot: Some(slot),
                    delivered: 0,
                    reserved_bytes: 0,
                },
            },
        );
        Ok(key)
    }
    /// Handle the next *delivered* T sequence, not an attempted GPU step.
    /// Other slots may continue while one is uncertain; no fresh admission is
    /// allowed until ambiguity is reconciled.
    pub fn delivered(
        &mut self,
        engine: EngineIdentity,
        key: RequestKey,
        seq: u32,
    ) -> Result<(), Error> {
        if self.require_enabled()? != engine {
            return Err(Error::Stale);
        }
        let e = self.records.get_mut(&key).ok_or(Error::Stale)?;
        if !matches!(e.state.phase, Phase::Running | Phase::PausePending)
            || e.state.delivered.checked_add(1) != Some(seq)
            || seq > e.spec.max_new_tokens
        {
            e.state.phase = Phase::InDoubt;
            e.uncertain = true;
            e.operation = None;
            self.accepting = false;
            return Err(Error::Uncertain);
        }
        e.state.delivered = seq;
        Ok(())
    }
    pub fn pause(&mut self, key: RequestKey, reserve_bytes: u64) -> Result<Command, Error> {
        self.require_enabled()?;
        if !self.accepting {
            return Err(Error::Uncertain);
        }
        let e = self.records.get(&key).ok_or(Error::Missing)?;
        if e.state.phase != Phase::Running {
            return Err(Error::Busy);
        }
        if e.spec.cursor(e.state.delivered).is_none() {
            return Err(Error::Busy);
        }
        if reserve_bytes == 0
            || self
                .reserved_bytes()
                .checked_add(reserve_bytes)
                .is_none_or(|v| v > self.byte_cap)
        {
            return Err(Error::Budget);
        }
        let slot = e.state.slot.ok_or(Error::Invalid)?;
        let tx = self.allocate_tx(key)?;
        let e = self.records.get_mut(&key).unwrap();
        e.state.reserved_bytes = reserve_bytes;
        e.state.phase = Phase::PausePending;
        e.operation = Some(tx.sequence);
        Ok(Command::Pause {
            tx,
            slot,
            reserve_bytes,
        })
    }
    pub fn resume(&mut self, key: RequestKey, slot: u8) -> Result<Command, Error> {
        self.require_enabled()?;
        if !self.accepting {
            return Err(Error::Uncertain);
        }
        let e = self.records.get(&key).ok_or(Error::Missing)?;
        if e.state.phase != Phase::Paused {
            return Err(Error::Busy);
        }
        if slot >= self.slots {
            return Err(Error::Invalid);
        }
        if self.slot_busy(slot) {
            return Err(Error::Full);
        }
        let checkpoint = e.checkpoint.ok_or(Error::Invalid)?;
        let tx = self.allocate_tx(key)?;
        let e = self.records.get_mut(&key).unwrap();
        e.state.phase = Phase::ResumePending;
        e.state.slot = Some(slot);
        e.operation = Some(tx.sequence);
        Ok(Command::Resume {
            tx,
            slot,
            checkpoint,
        })
    }
    pub fn cancel(&mut self, key: RequestKey) -> Result<Command, Error> {
        self.require_enabled()?;
        // Lost IPC identity cannot be re-authorized by an unauthenticated
        // reconnection. The existing owned-process guard must reconcile exit.
        if self.transport_lost {
            return Err(Error::Uncertain);
        }
        let e = self.records.get(&key).ok_or(Error::Missing)?;
        if e.state.phase == Phase::CancelPending {
            return Err(Error::Busy);
        }
        let tx = self.allocate_tx(key)?;
        let e = self.records.get_mut(&key).unwrap();
        e.state.phase = Phase::CancelPending;
        e.operation = Some(tx.sequence);
        // Keep both slot and checkpoint reservation until actual fenced cleanup.
        Ok(Command::Cancel { tx })
    }
    /// A mismatched process/epoch/request/operation reply never mutates others.
    /// The caller must classify I/O timeout/EOF as Unknown on the exact tx.
    pub fn acknowledge(&mut self, tx: Transaction, receipt: Receipt) -> Result<(), Error> {
        if self.require_enabled()? != tx.engine {
            return Err(Error::Stale);
        }
        if self
            .records
            .get(&tx.request)
            .is_none_or(|e| e.operation != Some(tx.sequence))
        {
            return Err(Error::Stale);
        }
        // A retained checkpoint cannot be shared between independently owned requests.
        let unique = match receipt {
            Receipt::Paused { checkpoint, .. } => !self.records.iter().any(|(k, e)| {
                *k != tx.request && e.checkpoint.is_some_and(|c| c.handle == checkpoint.handle)
            }),
            _ => true,
        };
        let e = self.records.get_mut(&tx.request).unwrap();
        let accepted = match (e.state.phase, receipt) {
            (
                Phase::PausePending,
                Receipt::Paused {
                    checkpoint,
                    old_slot,
                    quiesced_and_released: true,
                },
            ) if unique
                && e.state.slot == Some(old_slot)
                && checkpoint.owner == tx.request
                && checkpoint.capture_sequence == tx.sequence
                && checkpoint.valid(e.spec, e.state.delivered, e.state.reserved_bytes) =>
            {
                e.checkpoint = Some(checkpoint);
                e.state.reserved_bytes = checkpoint.retained_bytes;
                e.state.slot = None; // ONLY after authenticated complete checkpoint + release
                e.state.phase = Phase::Paused;
                true
            }
            (
                Phase::ResumePending,
                Receipt::Resumed {
                    checkpoint,
                    new_slot,
                    restored_and_consumed: true,
                },
            ) if e.state.slot == Some(new_slot)
                && e.checkpoint == Some(checkpoint)
                && checkpoint.valid(e.spec, e.state.delivered, e.state.reserved_bytes) =>
            {
                e.checkpoint = None;
                e.state.reserved_bytes = 0;
                e.state.phase = Phase::Running;
                true
            }
            (Phase::PausePending, Receipt::RejectedUnchanged) => {
                e.state.phase = Phase::Running;
                e.state.reserved_bytes = 0;
                true
            }
            (Phase::ResumePending, Receipt::RejectedUnchanged) => {
                e.state.phase = Phase::Paused;
                e.state.slot = None;
                true
            }
            (
                Phase::CancelPending,
                Receipt::Cancelled {
                    prior_ops_fenced: true,
                    all_resources_reclaimed: true,
                },
            ) => {
                self.records.remove(&tx.request);
                self.accepting =
                    !self.transport_lost && !self.records.values().any(|e| e.uncertain);
                return Ok(());
            }
            _ => false,
        };
        e.operation = None; // duplicate receipt is stale
        if accepted {
            Ok(())
        } else {
            e.state.phase = Phase::InDoubt;
            e.uncertain = true;
            self.accepting = false;
            Err(Error::Uncertain)
        }
    }
    /// Ordinary D never counts as a checkpoint. Only an authenticated, drained
    /// running request can finish; a competing transaction needs reconciliation.
    pub fn completed(
        &mut self,
        engine: EngineIdentity,
        key: RequestKey,
        actual_slot_released: bool,
    ) -> Result<(), Error> {
        if self.require_enabled()? != engine {
            return Err(Error::Stale);
        }
        let e = self.records.get_mut(&key).ok_or(Error::Stale)?;
        if !actual_slot_released || e.state.phase != Phase::Running {
            e.state.phase = Phase::InDoubt;
            e.uncertain = true;
            e.operation = None;
            self.accepting = false;
            return Err(Error::Uncertain);
        }
        self.records.remove(&key);
        Ok(())
    }
    /// EOF/restart is not proof the previous process is gone. Keep all possible
    /// ownership until the manager's owned-process guard separately verifies exit.
    pub fn disconnected(&mut self, engine: EngineIdentity) -> Result<(), Error> {
        if self.require_enabled()? != engine {
            return Err(Error::Stale);
        }
        self.accepting = false;
        self.transport_lost = true;
        for e in self.records.values_mut() {
            e.state.phase = Phase::InDoubt;
            e.uncertain = true;
            e.operation = None;
        }
        Ok(())
    }
    /// This is a trusted local guard event, NOT a wire reply.
    pub fn verified_owned_process_exit(&mut self, engine: EngineIdentity) -> Result<(), Error> {
        if self.require_enabled()? != engine {
            return Err(Error::Stale);
        }
        *self = Self::default();
        Ok(())
    }
}

#[cfg(test)]
#[path = "preemption_contract/tests.rs"]
mod tests;
