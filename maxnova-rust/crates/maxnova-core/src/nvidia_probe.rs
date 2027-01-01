//! Parse driver telemetry without equating an NVIDIA device with an external dock.
//! The selected UUID must also be passed as CUDA_VISIBLE_DEVICES to the worker.
use std::process::{Command, Stdio};
use std::io::Read;
use std::time::{Duration, Instant};
use std::sync::{Mutex,MutexGuard,TryLockError,atomic::{AtomicBool,Ordering},mpsc::{sync_channel,TryRecvError}};
use crate::job::{spawn_owned,stop_owned,CleanupUnverified};
use crate::capacity_identity::{GpuUuid,PciBdf};
use std::collections::BTreeSet;

pub(super) const FIELDS: &str = "--query-gpu=name,uuid,temperature.gpu,power.draw,memory.used,memory.free,memory.total,utilization.gpu,pci.bus_id,compute_cap";

/// True when `CUDA_VISIBLE_DEVICES` explicitly hides all NVIDIA devices.
/// Callers should check this BEFORE spawning `nvidia-smi.exe` or touching CUDA.
pub(super) fn is_cuda_mask_hidden(selector: Option<&str>) -> bool {
    matches!(selector.map(str::trim), Some("" | "-1"))
}

#[derive(Debug,PartialEq)]
pub(super) struct Reading {
    pub name: String, pub uuid: String, pub bdf: String, pub cc: String,
    pub temp: Option<f64>, pub watts: Option<f64>, pub used: u32, pub free: u32,
    pub total: u32, pub util: Option<u32>,
}

pub(super) fn parse(lines: &str, selector: Option<&str>) -> Result<Reading, (&'static str, usize)> {
    let rows: Vec<_> = lines.lines().filter(|s| !s.trim().is_empty()).collect();
    let n = rows.len();
    if n == 0 { return Err(("no_rows", 0)); }
    let selector = selector.map(str::trim);
    if matches!(selector,Some(""|"-1")) { return Err(("cuda_hidden", n)); }
    let mut items = Vec::new();
    let (mut seen_uuid,mut seen_pci)=(BTreeSet::new(),BTreeSet::new());
    for line in rows {
        // All following fields are numeric, UUID or PCI address; split from the right
        // so even device names containing commas cannot shift memory.free into memory.total.
        let v: Vec<_> = line.rsplitn(10, ',').map(str::trim).collect();
        if v.len() != 10 { return Err(("malformed_row",n)); }
        let uuid = v[8];
        let id=GpuUuid::parse(uuid).map_err(|_|("invalid_or_duplicate_uuid",n))?;
        if !seen_uuid.insert(id){return Err(("invalid_or_duplicate_uuid",n));}
        let bdf=PciBdf::parse(v[1]).map_err(|_|("invalid_or_duplicate_pci_bdf",n))?;
        if !seen_pci.insert(bdf){return Err(("invalid_or_duplicate_pci_bdf",n));}
        let valid_cc=v[0].split_once('.').is_some_and(|(major,minor)|{
            let part=|s:&str| !s.is_empty()&&s.bytes().all(|x|x.is_ascii_digit());
            part(major)&&part(minor)&&major.parse::<u16>().is_ok_and(|v|v>0)
                &&minor.parse::<u16>().is_ok_and(|v|v<=9)
        });
        if !valid_cc{return Err(("invalid_compute_capability",n));}
        // Still ordinary display/driver telemetry. Do not infer SM120,
        // a physical dock, or native process/device/budget authorization.
        items.push((v,uuid,id,bdf));
    }
    let select = match selector {
        Some("0") if n==1 => 0,
        None if n==1 => 0,
        Some(s) => items.iter().position(|(_,id,_,_)|id.eq_ignore_ascii_case(s)).ok_or(("unresolved_cuda_selection",n))?,
        None => return Err(("select_device_by_uuid",n)),
    };
    let (v,_,uuid,bdf) = &items[select];
    let num = |i: usize| v[i].parse::<u32>().ok();
    let (used,free,total) = match (num(5),num(4),num(3)) {
        (Some(u),Some(f),Some(t)) if t>0 && u<=t && f<=t && u as u64+f as u64<=t as u64+1 => (u,f,t),
        _ => return Err(("invalid_vram_counters",n))
    };
    let real = |i:usize|v[i].parse::<f64>().ok().filter(|x|x.is_finite()&&*x>=0.);
    Ok(Reading{name:v[9].trim_matches('"').to_owned(),uuid:uuid.canonical(),
       bdf:bdf.canonical(),cc:v[0].to_owned(),temp:real(7),watts:real(6),used,free,total,
       util:num(2).filter(|x|*x<=100)})
}

const MAX_STDOUT:usize=65536;
const READER_GRACE:Duration=Duration::from_millis(250);
const CLEANUP_UNKNOWN:&str="driver_probe_cleanup_unverified";

/// A single private probe may be in flight. If its ownership/exit (or reader
/// completion) cannot be verified, quarantine further helper launches for
/// this process; no periodic retry of potentially leaked helper trees.
struct ProbeGate {
    serial:Mutex<()>,
    uncertain:AtomicBool,
    detail:Mutex<Option<String>>,
}
impl ProbeGate {
    const fn new()->Self {Self{serial:Mutex::new(()),uncertain:AtomicBool::new(false),detail:Mutex::new(None)}}
    fn mark_uncertain(&self,reason:String){
        if !self.uncertain.swap(true,Ordering::AcqRel) {
            if let Ok(mut detail)=self.detail.lock(){*detail=Some(reason);}
        }
    }
    fn enter(&self)->Result<MutexGuard<'_,()>,&'static str>{
        if self.uncertain.load(Ordering::Acquire){return Err(CLEANUP_UNKNOWN);}
        match self.serial.try_lock(){
            Ok(g) if !self.uncertain.load(Ordering::Acquire)=>Ok(g),
            Ok(_)=>Err(CLEANUP_UNKNOWN),
            Err(TryLockError::WouldBlock)=>Err("driver_probe_busy"),
            Err(TryLockError::Poisoned(_))=>{
                self.mark_uncertain("probe ownership lock poisoned".into());Err(CLEANUP_UNKNOWN)
            }
        }
    }
}
static PROBE:ProbeGate=ProbeGate::new();

pub(super) fn cleanup_unverified_latched()->bool {
    PROBE.uncertain.load(Ordering::Acquire)
}
pub(super) fn cleanup_unverified_detail()->Option<String> {
    PROBE.detail.lock().ok().and_then(|v|v.clone())
}

fn finish_cleanup(gate:&ProbeGate,cleanup:std::io::Result<()>,reader_finished:bool)->Result<(),&'static str>{
    if let Err(e)=cleanup {
        let reader=if reader_finished{""}else{"; stdout reader did not finish"};
        gate.mark_uncertain(format!("checked driver probe Job/child cleanup failed: {e}{reader}"));
        return Err(CLEANUP_UNKNOWN);
    }
    if !reader_finished {
        gate.mark_uncertain("owned probe child cleanup confirmed, but stdout reader did not finish".into());
        return Err(CLEANUP_UNKNOWN);
    }
    Ok(())
}

/// Run a driver tool in its own checked Job, never via a shell. Bound stdout
/// while it is being generated (not after a potentially full pipe blocks the
/// child). On terminal, failure or timeout, verify tree+root-child exit and
/// reader completion. Query timeout is separate from the bounded shutdown
/// grace in stop_owned; OS calls themselves are not hard-preemptible.
pub(super) fn bounded_stdout(cmd:Command,timeout:Duration)->Result<String,&'static str>{
    bounded_stdout_with(&PROBE,cmd,timeout)
}
fn bounded_stdout_with(gate:&ProbeGate,cmd:Command,timeout:Duration)->Result<String,&'static str>{
    let bytes=bounded_stdout_bytes(gate,cmd,timeout)?;
    String::from_utf8(bytes).map_err(|_|"invalid_encoding")
}
#[allow(dead_code)]
pub(super) fn bounded_stdout_lossy(cmd:Command,timeout:Duration)->Result<String,&'static str>{
    let bytes=bounded_stdout_bytes(&PROBE,cmd,timeout)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}
fn bounded_stdout_bytes(gate:&ProbeGate,mut cmd:Command,timeout:Duration)->Result<Vec<u8>,&'static str>{
    let _serial=gate.enter()?;
    if timeout==Duration::ZERO || timeout>Duration::from_secs(10){return Err("driver_query_timeout");}
    let start=Instant::now();
    cmd.stdin(Stdio::null()).stderr(Stdio::null()).stdout(Stdio::piped());
    let (mut child,job)=match spawn_owned(&mut cmd){
        Ok(v)=>v,
        Err(e)=>{
            if e.is::<CleanupUnverified>() || e.chain().any(|c|c.downcast_ref::<CleanupUnverified>().is_some()){
                gate.mark_uncertain(format!("driver probe launch cleanup unverified: {e:#}"));
                return Err(CLEANUP_UNKNOWN);
            }
            return Err("driver_tool_unavailable");
        }
    };
    let stdout=match child.stdout.take(){
        Some(s)=>s,
        None=>{
            finish_cleanup(gate,stop_owned(Some(child),Some(job)),true)?;
            return Err("no_stdout");
        }
    };
    let(tx,rx)=sync_channel::<Result<Vec<u8>,&'static str>>(1);
    let reader=match std::thread::Builder::new().name("maxnova-driver-probe-stdout".into()).spawn(move||{
        let mut bytes=Vec::new();
        let r=stdout.take((MAX_STDOUT+1) as u64).read_to_end(&mut bytes);
        let result=match r{
            Ok(_) if bytes.len()>MAX_STDOUT=>Err("oversize_output"),
            Ok(_)=>Ok(bytes),
            Err(_)=>Err("read_failed"),
        };
        let _=tx.send(result);
    }){
        Ok(reader)=>reader,
        Err(_)=>{
            // Failed thread creation drops the captured stdout pipe.
            finish_cleanup(gate,stop_owned(Some(child),Some(job)),true)?;
            return Err("stdout_reader_unavailable");
        }
    };

    let mut out=None;
    let mut root_exited=false;
    let result=loop{
        if out.is_none(){
            match rx.try_recv(){
                Ok(Ok(v))=>out=Some(v),
                Ok(Err(e))=>break Err(e),
                Err(TryRecvError::Disconnected)=>break Err("read_failed"),
                Err(TryRecvError::Empty)=>{},
            }
        }
        if !root_exited{
            match child.try_wait() {
                Ok(Some(s)) if s.success()=>root_exited=true,
                Ok(Some(_))=>break Err("driver_query_failed"),
                Ok(None)=>{},
                Err(_)=>break Err("driver_query_readback_failed"),
            }
        }
        // Success requires BOTH actual exit and complete EOF under the query
        // deadline. A descendant-held pipe is not valid driver telemetry.
        if start.elapsed()>=timeout{break Err("driver_query_timeout");}
        if root_exited && out.is_some(){break Ok(out.take().unwrap());}
        std::thread::sleep(Duration::from_millis(5).min(timeout.saturating_sub(start.elapsed())));
    };

    // Always check the original child and private Job, including success:
    // the direct child may exit while something else still holds its pipe.
    let cleanup=stop_owned(Some(child),Some(job));
    let grace=Instant::now();
    while !reader.is_finished() && grace.elapsed()<READER_GRACE{
        std::thread::sleep(Duration::from_millis(5));
    }
    let reader_finished=reader.is_finished();
    // Join is safe only after the thread is known finished; a retained pipe
    // must never make a timed-out driver probe block indefinitely.
    let reader_panicked=if reader_finished{reader.join().is_err()}else{drop(reader);false};
    finish_cleanup(gate,cleanup,reader_finished)?;
    if reader_panicked{return Err("read_failed");}
    result
}
#[cfg(test)] mod tests {
    use super::*;
    const X:&str="GPU-a1234567-abcd-cdef-1234-0123456789ab"; const Y:&str="GPU-b1234567-abcd-cdef-1234-0123456789ab";
    fn r(id:&str,mem:&str)->String{format!("Board, edition, {id}, N/A, [N/A], {mem}, 9, 00000000:01:00.0, 12.0")}
    #[test] fn single_identity(){let a=parse(&r(X,"600, 9000, 12000"),None).unwrap();assert_eq!((a.name.as_str(),a.uuid.as_str(),a.free,a.watts,a.bdf.as_str()),("Board, edition",X,9000,None,"00000000:01:00.0"));}
    #[test] fn multi_uuid_not_index(){let both=format!("{}\n{}",r(X,"600, 9000, 12000"),r(Y,"100, 800, 1000").replace("01:00.0","02:00.0"));assert_eq!(parse(&both,Some(Y)).unwrap().free,800);for s in [None,Some("0"),Some("1"),Some("-1"),Some(""),Some("GPU-b"),Some("0,1")] {assert!(parse(&both,s).is_err());}}
    #[test] fn single_device_honors_mask(){let s=r(X,"600, 9000, 12000");assert!(parse(&s,Some(Y)).is_err());assert!(parse(&s,Some("-1")).is_err());assert!(parse(&s,Some("0")).is_ok());}
    #[test] fn invalid_budget(){for m in ["-1, 0, 5","1, N/A, 3","0, 0, 0","1, 9.5, 10","9, 9, 10","99999999999, 1, 4","1, 12, 10"] {assert!(parse(&r(X,m),None).is_err());}}
    #[test] fn exact_identity_syntax_and_duplicate_pci_negative(){
        // The legacy parser accepted both of these. Distinct UUIDs sharing
        // a canonical full BDF are contradictory for this physical-device view.
        assert_eq!(parse(&r("GPU-00000000-0000-0000-0000-000000000000","0, 6, 8"),None).err(),Some(("invalid_or_duplicate_uuid",1)));
        let a=r(X,"0, 6, 8");let b=r(Y,"0, 6, 8").replace("00000000:01:00.0","0000:01:00.0");
        assert_eq!(parse(&format!("{a}\n{b}"),Some(X)).err(),Some(("invalid_or_duplicate_pci_bdf",2)));
        for bad in ["garbage","0000:01:20.0","0000:01:00.8","0000:00:00.0","000000000:01:00.0"]{
            assert_eq!(parse(&a.replace("00000000:01:00.0",bad),None).err(),Some(("invalid_or_duplicate_pci_bdf",1)));
        }
        for bad in ["unknown","N/A","12","12.10","+12.0","0.0","1.2.3"]{
            assert_eq!(parse(&a.replace("12.0",bad),None).err(),Some(("invalid_compute_capability",1)));
        }
        // Valid older or newer capabilities remain ordinary telemetry,
        // never rejected by a product-specific SM/SKU check.
        for valid in ["6.1","8.9","12.0","12.1","13.0"]{
            let selected=parse(&a.replace("12.0",valid),None).unwrap();
            assert_eq!(selected.cc,valid);
        }
        let c=parse(&a.replace(X,&X.to_ascii_uppercase()).replace("00000000:01:00.0","0000:01:00.0"),None).unwrap();
        assert_eq!((c.uuid.as_str(),c.bdf.as_str()),(X,"00000000:01:00.0"));
    }
    #[test] fn bad_duplicate_ids(){let s=r(X,"0, 6, 8");assert!(parse(&format!("{s}\n{s}"),Some(X)).is_err());assert!(parse(&r("GPU-haw","0, 6, 8"),None).is_err());assert!(parse("",None).is_err());assert!(parse("broken",None).is_err());}
    #[cfg(unix)] #[test] fn kills_owned_probe_on_timeout(){let mut c=Command::new("sleep");c.arg("10");let t=Instant::now();assert_eq!(bounded_stdout(c,Duration::from_millis(60)),Err("driver_query_timeout"));assert!(t.elapsed()<Duration::from_secs(2));}
}

#[cfg(test)]
mod owned_probe_tests {
    use super::*;
    #[test]
    fn cleanup_unknown_is_sticky_and_prevents_repeated_helper_launch() {
        let g=ProbeGate::new();
        assert!(finish_cleanup(&g,Err(std::io::Error::other("synthetic tree remains")),true).is_err());
        assert!(g.uncertain.load(Ordering::Acquire));
        // A successful later generic empty cleanup must NOT clear a prior
        // unverified launch. No command can be admitted after the latch.
        assert!(finish_cleanup(&g,Ok(()),true).is_ok());
        let c=Command::new("this-should-never-be-spawned-mn-fixture");
        assert_eq!(bounded_stdout_with(&g,c,Duration::from_secs(1)),Err(CLEANUP_UNKNOWN));
        assert!(g.detail.lock().unwrap().as_ref().unwrap().contains("synthetic tree remains"));
    }
    #[test]
    fn retained_reader_or_poisoned_gate_also_latches_but_busy_does_not(){
        let g=ProbeGate::new();
        {let _hold=g.enter().unwrap();
        assert_eq!(g.enter().err(),Some("driver_probe_busy"));}
        assert!(!g.uncertain.load(Ordering::Acquire));
        assert_eq!(finish_cleanup(&g,Ok(()),false),Err(CLEANUP_UNKNOWN));
        assert!(g.uncertain.load(Ordering::Acquire));
        let poisoned=ProbeGate::new();
        std::thread::scope(|scope|{
            assert!(scope.spawn(||{let _g=poisoned.serial.lock().unwrap();panic!("synthetic owner unwind");}).join().is_err());
        });
        assert_eq!(poisoned.enter().err(),Some(CLEANUP_UNKNOWN));
    }
    #[cfg(target_os="linux")]
    #[test]
    fn actual_owned_cpu_probe_exact_bounded_stdout_exit_and_retry(){
        let g=ProbeGate::new();
        let mut c=Command::new("/usr/bin/printf");c.arg("ok");
        assert_eq!(bounded_stdout_with(&g,c,Duration::from_secs(1)).unwrap(),"ok");
        let mut full=Command::new("/usr/bin/printf");full.arg("x".repeat(MAX_STDOUT));
        assert_eq!(bounded_stdout_with(&g,full,Duration::from_secs(2)).unwrap().len(),MAX_STDOUT);
        let mut over=Command::new("/usr/bin/printf");over.arg("x".repeat(MAX_STDOUT+1));
        assert_eq!(bounded_stdout_with(&g,over,Duration::from_secs(2)),Err("oversize_output"));
        let mut invalid=Command::new("/usr/bin/printf");invalid.arg("\\377");
        assert_eq!(bounded_stdout_with(&g,invalid,Duration::from_secs(1)),Err("invalid_encoding"));
        assert_eq!(bounded_stdout_with(&g,Command::new("/usr/bin/false"),Duration::from_secs(1)),Err("driver_query_failed"));
        assert_eq!(bounded_stdout_with(&g,Command::new("/nonexistent-mn-probe-fixture"),Duration::from_secs(1)),Err("driver_tool_unavailable"));
        assert!(!g.uncertain.load(Ordering::Acquire));
        let mut c=Command::new("/usr/bin/printf");c.arg("after clean rejection");
        assert_eq!(bounded_stdout_with(&g,c,Duration::from_secs(1)).unwrap(),"after clean rejection");
    }
    #[cfg(target_os="linux")]
    #[test]
    fn real_owned_cpu_timeout_keeps_gate_available_only_after_cleanup(){
        let g=ProbeGate::new();
        let mut c=Command::new("/bin/sleep");c.arg("30");
        let start=Instant::now();
        assert_eq!(bounded_stdout_with(&g,c,Duration::from_millis(60)),Err("driver_query_timeout"));
        assert!(start.elapsed()<Duration::from_secs(2));
        assert!(!g.uncertain.load(Ordering::Acquire));
        let mut c=Command::new("/usr/bin/printf");c.arg("after timeout");
        assert_eq!(bounded_stdout_with(&g,c,Duration::from_secs(1)).unwrap(),"after timeout");
    }
}
