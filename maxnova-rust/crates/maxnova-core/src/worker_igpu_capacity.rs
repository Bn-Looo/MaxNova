//! Optional capacity LAB adapter inside the owned Fusion worker. Actual
//! socket peer already has the existing exact Child-handle/PID check.
//! No implicit enablement, no hardware permission, no GPU calls from Rust.
use super::MaxNovaFusionWorker;
use crate::capacity_admission::{EvidenceSource,PageLedger,PageSnapshot,Timed,WorkerKey,Snapshot,PressureDecision,PressureGate,Route,Reserves};
use crate::capacity_wire::{NativePostloadCapacity,parse_native_postload,parse_r6_kvstat};
use std::io::{BufRead,BufReader,Read,Write};
use std::time::{Duration,Instant,SystemTime,UNIX_EPOCH};

pub(super) struct State{
    pub enabled:bool,
    pub nonce:[u8;16],
    pub started_unix_ms:u64,
    ledger:Option<PageLedger>,
    pressure:Option<PressureGate>,
    observed:Option<Snapshot>,
    pressure_decision:PressureDecision,
}
impl Default for State{fn default()->Self{Self{enabled:false,nonce:[0;16],started_unix_ms:0,ledger:None,pressure:None,observed:None,pressure_decision:PressureDecision::HoldAdmissions}}}
impl State{
    pub(super) fn begin(enabled:bool)->Self{
        let started_unix_ms=SystemTime::now().duration_since(UNIX_EPOCH).ok()
            .and_then(|t|u64::try_from(t.as_millis()).ok()).unwrap_or(0);
        // Per launch identity, never reused after verified stop/restart.
        Self{enabled:enabled&&started_unix_ms!=0,nonce:*uuid::Uuid::new_v4().as_bytes(),started_unix_ms,ledger:None,pressure:None,observed:None,pressure_decision:PressureDecision::HoldAdmissions}
    }
}
impl MaxNovaFusionWorker{
    fn owned_capacity_key(&self,epoch:u64,nonce:[u8;16])->anyhow::Result<WorkerKey>{
        let mut proc=self.proc.lock();let c=proc.as_mut().ok_or_else(||anyhow::anyhow!("capacity worker no longer owned"))?;
        anyhow::ensure!(epoch>0 && nonce!=[0;16] && matches!(c.try_wait(),Ok(None)) &&
            self._job.lock().as_ref().is_some_and(|j|j.contains_child_checked(c)),
            "capacity owner unavailable or exact private Job membership unverified");
        Ok(WorkerKey{epoch,pid:c.id(),launch_nonce:nonce})
    }
    fn bounded_capacity_line(&self,verb:&str,limit:usize)->anyhow::Result<String>{
        anyhow::ensure!(matches!(verb,"CAPACITY"|"KVSTAT") && (1..=65536).contains(&limit),"unsupported capacity verb");
        let timeout=Duration::from_millis(800);
        let mut s=self.owned_socket(timeout)?;
        s.set_read_timeout(Some(timeout))?;s.set_write_timeout(Some(timeout))?;
        s.write_all(format!("{verb}\n").as_bytes())?;s.flush()?;
        let mut reader=BufReader::new(s).take((limit+1) as u64);
        let mut b=Vec::new();reader.read_until(b'\n',&mut b)?;
        anyhow::ensure!(b.len()<=limit && b.last()==Some(&b'\n'),"capacity line missing bounded terminal newline");
        b.pop();Ok(String::from_utf8(b)?)
    }
    /// Actual worker-local post-load receipt only. Controller independent DXGI
    /// and WDDM samples must be obtained via the bounded read-only helper and
    /// joined with this result. Never used as pre-load PeakPlan.
    pub fn sample_native_capacity(&self,epoch:u64)->anyhow::Result<(WorkerKey,NativePostloadCapacity,Instant)>{
        let state=self.capacity_state.lock();
        anyhow::ensure!(state.enabled,"capacity receipt LAB disabled");
        let k=self.owned_capacity_key(epoch,state.nonce)?;
        let line=self.bounded_capacity_line("CAPACITY",384)?;
        let receipt=parse_native_postload(k,&line).map_err(|f|anyhow::anyhow!("invalid native capacity receipt: {f:?}"))?;
        anyhow::ensure!(self.owned_capacity_key(epoch,state.nonce)?==k,"capacity worker identity changed");
        Ok((k,receipt,Instant::now()))
    }
    /// Local root/owned telemetry helper only; never exposed as user JSON
    /// setter. A controller must separately measure exact host, native CAP
    /// and WDDM ownership, then bind the pure AMD observation. Two fresh
    /// healthy observations release the initial hold, genuine hard fault
    /// returns StopOwned for the manager to act upon under same epoch.
    pub(crate) fn update_capacity_snapshot(&self,epoch:u64,snapshot:Snapshot,physical_fault:bool)->anyhow::Result<PressureDecision>{
        let mut st=self.capacity_state.lock();
        anyhow::ensure!(st.enabled,"capacity receipt LAB disabled");
        let key=self.owned_capacity_key(epoch,st.nonce)?;
        anyhow::ensure!(snapshot.worker==key,"capacity snapshot owner mismatch");
        if st.pressure.is_none(){st.pressure=Some(PressureGate::new(key));}
        let now=Instant::now();
        let d=st.pressure.as_mut().unwrap().observe_snapshot(&snapshot,Route::AmdUma,Reserves::default(),now,physical_fault);
        st.observed=Some(snapshot);st.pressure_decision=d;
        Ok(d)
    }
    pub(crate) fn capacity_lab_enabled(&self)->bool{self.capacity_state.lock().enabled}
    pub(crate) fn capacity_lab_status(&self)->serde_json::Value{
        let state=self.capacity_state.lock();
        let current=state.observed.as_ref().is_some_and(|s|s.headroom(Route::AmdUma,Reserves::default(),Instant::now()).is_ok());
        let status=if !state.enabled{"disabled"}else if state.pressure_decision==PressureDecision::StopOwned{"stop_owned"}
            else if current&&state.pressure_decision==PressureDecision::Continue{"postload_observed_admission_only"}else{"hold_admissions"};
        serde_json::json!({"enabled_at_worker_launch":state.enabled,"status":status,
            "fresh_postload_identity_budget":current,"complete_native_peak_plan":false,
            "native_hardware_accepted":false,"pending_pages":state.ledger.as_ref().map(|l|l.pending_pages()),
            "scope":"exact_postload_capacity_and_page_gate_not_model_load_or_quality_acceptance"})
    }
    /// Optional observed telemetry loop. Current trusted candidate EXE only;
    /// use the already audited bounded/private Job stdout helper, not shell
    /// or arbitrary executable path. PDH may hang inside this child without
    /// blocking the manager or leaving an unowned process.
    pub(crate) fn poll_capacity_lab(&self,epoch:u64)->anyhow::Result<Option<PressureDecision>>{
        if !self.capacity_lab_enabled(){return Ok(None);}
        let result=(||{
            let (key,native,native_at)=self.sample_native_capacity(epoch)?;
            let os_at=Instant::now(); // conservatively stamp start of OS query
            let mut cmd=std::process::Command::new(std::env::current_exe()?);
            cmd.arg("--capacity-os-probe").arg(key.pid.to_string())
                .env("MAXNOVA_CAPACITY_HELPER_PARENT_PID",std::process::id().to_string())
                .env("MAXNOVA_CAPACITY_HELPER_NONCE",hex::encode(key.launch_nonce))
                .env("MAXNOVA_ENABLE_NATIVE_WORKERS","0")
                .env("MAXNOVA_CONTROL_PLANE_ONLY","1")
                .env_remove("MAXNOVA_NATIVE_DATA_DIR").env_remove("MAXNOVA_DATA_DIR")
                .env_remove("MAXNOVA_CAPACITY_ADAPT_LAB").env_remove("MAXNOVA_ENABLE_CAPACITY_RECEIPT");
            let raw=crate::telemetry::bounded_capacity_probe_stdout(cmd,Duration::from_secs(3))
                .map_err(|e|anyhow::anyhow!("capacity OS probe: {e}"))?;
            let os=crate::capacity_os_probe::parse_readonly_json(key.pid,&raw)
                .map_err(|e|anyhow::anyhow!("capacity OS receipt invalid: {e:?}"))?;
            let hip=crate::capacity_wire::bind_pure_amd(native,native_at,&os.rows,os_at,&os.wddm,os_at)
                .map_err(|e|anyhow::anyhow!("capacity identity unavailable: {e:?}"))?;
            let snapshot=Snapshot{worker:key,host:Timed{value:os.host,at:os_at,source:EvidenceSource::WindowsOsPhysical},
                hip:Some(hip),cuda:None};
            self.update_capacity_snapshot(epoch,snapshot,false).map(Some)
        })();
        if result.is_err(){
            // Missing transient telemetry is not a physical driver fault.
            // Drop freshness for admissions immediately and require recovery
            // hysteresis; keep currently dispatched work unless the real
            // independent hard-fault/cleanup guard tells manager to stop it.
            let mut state=self.capacity_state.lock();
            if let Ok(k)=self.owned_capacity_key(epoch,state.nonce){
                if let Some(g)=state.pressure.as_mut(){
                    state.pressure_decision=g.observe(k,Instant::now(),false,false,false,true);
                }
            }
            state.observed=None;
        }
        result
    }
    /// Conservative request-level gating. Holds pending pages across duplicate
    /// snapshots, never counts idle/checkpoint pages as free. Disabled for
    /// stock worker unless explicit capacity LAB opt-in existed at startup.
    pub(crate) fn reserve_capacity_pages(&self,epoch:u64,id:&str,prompt:u32,max_new:u32,requires_vision:bool)->anyhow::Result<Option<WorkerKey>>{
        let mut state=self.capacity_state.lock();
        if !state.enabled{return Ok(None);}
        let k=self.owned_capacity_key(epoch,state.nonce)?;
        anyhow::ensure!(!requires_vision,"capacity LAB requires separately verified vision transient allocation plan");
        anyhow::ensure!(state.pressure_decision==PressureDecision::Continue &&
            state.observed.as_ref().is_some_and(|s|s.worker==k&&s.headroom(Route::AmdUma,Reserves::default(),Instant::now()).is_ok()),
            "capacity LAB has no fresh exact native/OS/WDDM capacity or is under resource pressure");
        let info=self.native_info_receipt.ok_or_else(||anyhow::anyhow!("native INFO unavailable"))?;
        let line=self.bounded_capacity_line("KVSTAT",65536)?;
        let pages:PageSnapshot=parse_r6_kvstat(k,info,&line).map_err(|f|anyhow::anyhow!("invalid native KV capacity: {f:?}"))?;
        // Native ts_ms is last publication, not socket receive time. An idle
        // unchanged snapshot can be older; its owned process and launch are
        // independently verified. Reject pre-launch or future snapshots.
        let wall=SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        anyhow::ensure!(pages.source_ms>=state.started_unix_ms && u128::from(pages.source_ms)<=wall.saturating_add(1000),
            "KV snapshot predates exact launch or has future timestamp");
        anyhow::ensure!(self.owned_capacity_key(epoch,state.nonce)?==k,"capacity worker changed");
        if state.ledger.is_none(){state.ledger=PageLedger::new(k);}
        let receipt=Timed{value:pages,at:Instant::now(),source:EvidenceSource::OwnedNativeAllocator};
        let ledger=state.ledger.as_mut().ok_or_else(||anyhow::anyhow!("capacity worker has no reservation ledger"))?;
        ledger.try_reserve(k,&receipt,Instant::now(),id,prompt,max_new)
            .map_err(|f|anyhow::anyhow!("capacity admission held: {f:?}"))?;
        Ok(Some(k))
    }
    pub(crate) fn release_capacity_terminal(&self,worker:WorkerKey,id:&str)->bool{
        self.capacity_state.lock().ledger.as_mut().is_some_and(|x|x.release_terminal(worker,id,true))
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn fixture()->MaxNovaFusionWorker{
        use crate::worker_igpu::{FusionWorkerConfig,FusionDraftControls};
        let root=std::env::temp_dir().join("maxnova-capacity-never-launch");
        MaxNovaFusionWorker::new(FusionWorkerConfig{
            exe:root.join("never-run"),model:root.join("never-run.gguf"),repo_root:root,
            scan_dirs:vec![],max_ctx:8192,chunk:1024,preferred_port:1,v5_mode:"auto".into(),
            draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},
            parallel_slots:1,kv_paged:true,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),
            cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()})
    }
    #[test]fn capacity_worker_default_is_not_an_implicit_lab(){
        // No process or disk fixture is started or created.
        let w=fixture();
        assert!(!w.capacity_lab_enabled());
        assert!(w.sample_native_capacity(1).is_err());
        assert!(w.reserve_capacity_pages(1,"req",4,8,true).unwrap().is_none());
        assert_eq!(w.poll_capacity_lab(1).unwrap(),None);
        assert_eq!(w.capacity_lab_status()["status"],"disabled");
    }
    #[test]fn explicit_lab_without_owned_worker_never_fabricates_capacity(){
        let mut w=fixture();*w.capacity_state.get_mut()=State::begin(true);
        assert!(w.capacity_lab_enabled());
        assert!(w.sample_native_capacity(1).is_err());
        assert!(w.reserve_capacity_pages(1,"req",4,8,false).is_err());
        assert!(w.poll_capacity_lab(1).is_err());
        assert_eq!(w.capacity_lab_status()["status"],"hold_admissions");
        let another=State::begin(true);
        assert_ne!(w.capacity_state.get_mut().nonce,another.nonce);
    }
}
