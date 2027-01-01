//! Exact legacy OV59 CUDA-tail GGUF stdio, NOT Fusion TCP and NOT Basalt.
//! An MTE_READY handshake is NOT proof of live dual dispatch. This adapter
//! stays an explicit integration candidate until validated on the exact pair,
//! pinned model, selected physical UUID, and runtime CUDA-tail activity.
use anyhow::{anyhow,bail,ensure,Context,Result};
use sha2::{Digest,Sha256};
use std::{fs::File,io::{BufRead,BufReader,Read,Write},path::{Path,PathBuf},
    process::{Command,Child,ChildStdin,Stdio},sync::mpsc::{sync_channel,Receiver,RecvTimeoutError,TrySendError,TryRecvError},
    sync::{Arc,atomic::{AtomicBool,Ordering}},time::{Duration,Instant},collections::VecDeque};
use crate::job::{spawn_owned,stop_owned,JobGuard};
#[path="dual_gguf_v6_protocol.rs"] mod v6_protocol;
pub use v6_protocol::{DualReady,DualDone};
#[path="dual_gguf_v3_correlation.rs"] mod v3_correlation;
use v3_correlation::{Challenge,CorrelatedFrame};

pub const EXE_SHA256:&str="92874caf22813a96200fcd6ac9874a1c7654903949d58bd42a03060d3c235413";
pub const DLL_SHA256:&str="7cdf90c379e48634e08b87866c4e542d0c71d1334697fe564f89b8664a9606cf";
pub const HARD_MIB:u32=1024;
pub const NORMAL_MIB:u32=1536;
const MAX_LINE:usize=16384;

fn verify_file(p:&Path,expected_size:u64,expected_hash:&str)->Result<()> {
    let mut f=File::open(p).with_context(||format!("missing {}",p.display()))?;
    ensure!(f.metadata()?.len()==expected_size,"artifact length mismatch: {}",p.display());
    let mut h=Sha256::new();let mut buf=[0;65536];
    loop {let n=f.read(&mut buf)?;if n==0 {break;}h.update(&buf[..n]);}
    ensure!(hex::encode(h.finalize())==expected_hash,"artifact identity mismatch: {}",p.display());Ok(())
}

/// Historical matched artifacts from 2026-12-29 CURRENT-CHECKPOINT, not a
/// claim that every version of mte-hip-engine.exe supports these flags.
pub struct StdioPair {exe:PathBuf}
impl StdioPair {
    pub fn inspect(dir:&Path)->Result<Self> {
        let d=dir.canonicalize()?;let exe=d.join("mte-hip-engine.exe");
        verify_file(&exe,10336256,EXE_SHA256)?;
        verify_file(&d.join("mte_cuda_tail.dll"),5276672,DLL_SHA256)?;
        Ok(Self{exe})
    }
    /// Explicit probe harness. Production must separately validate the model/shards,
    /// private Windows job, ongoing device identity, RAM and executor-specific quality.
    /// A caller cannot supply its own executable or bypass the live device query.
    pub fn open_greedy_candidate(&self,model:&Path,max_ctx:u32,chunk:u32,expected_uuid:&str,
                                  reserve:u32,runtime_dirs:&[PathBuf],timeout:Duration)->Result<StdioSession>{
        ensure!(crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED&&crate::config::native_workers_enabled(),
            "historical OV59 candidate is behind the unresolved native hardware HOLD");
        let checked=Self::inspect(self.exe.parent().context("missing executable directory")?)?;
        let eg=crate::telemetry::query_egpu_nvidia_smi();
        let cmd=checked.command(model,max_ctx,chunk,expected_uuid,&eg,reserve,runtime_dirs)?;
        StdioSession::start(cmd,max_ctx,timeout)
    }
    /// Build a shell-free plan. The host must still verify MODEL/shards and
    /// evidence of tail activation; *never* promote a READY line to dual support.
    pub fn command(&self,model:&Path,max_ctx:u32,chunk:u32,expected_uuid:&str,eg:&crate::telemetry::EgpuTelemetry,
                   reserve:u32,runtime_dirs:&[PathBuf])->Result<Command> {
        ensure!(crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED&&crate::config::native_workers_enabled(),
            "historical OV59 candidate command is behind the unresolved native hardware HOLD");
        ensure!(model.extension().is_some_and(|s|s.eq_ignore_ascii_case("gguf"))&&model.is_file(),"not an available GGUF model");
        ensure!(eg.telemetry_ok && eg.present && !eg.uuid.is_empty()&&eg.uuid.eq_ignore_ascii_case(expected_uuid),"selected NVIDIA identity missing or changed");
        ensure!(eg.compute_capability=="12.0","legacy CUDA-tail only audited for sm_120");
        ensure!((2048..=65536).contains(&max_ctx)&&chunk>0&&chunk<=4096&&chunk<=max_ctx,"unqualified legacy context/prefill");
        let reserve=reserve.max(NORMAL_MIB);
        ensure!(eg.vram_free_mib.is_some_and(|v|v>=2048&&v>reserve),"no headroom above launch reserve");
        let mut c=Command::new(&self.exe);
        let own=self.exe.parent().ok_or_else(||anyhow!("no parent"))?;
        let mut dirs=vec![own.to_owned()];
        for d in runtime_dirs{
            ensure!(d.is_absolute()&&d.is_dir(),"missing or relative runtime directory");
            dirs.push(d.canonicalize()?);
        }
        #[cfg(windows)]
        {use std::os::windows::process::CommandExt; c.creation_flags(0x08000000);
         dirs.push(PathBuf::from(std::env::var_os("SystemRoot").context("SystemRoot unavailable")?).join("System32"));}
        c.current_dir(own).env("PATH",std::env::join_paths(dirs)?).env("HIP_VISIBLE_DEVICES","0").env("CUDA_VISIBLE_DEVICES",&eg.uuid)
            .args(["--model"]).arg(model.canonicalize()?).args(["--max-ctx",&max_ctx.to_string(),"--prefill-chunk",&chunk.to_string(),
            "--serve-stdio","--dual-gguf","--cuda-vram-reserve-mib",&reserve.to_string(),"--no-spec","--graph"]);
        Ok(c)
    }
}

// The strict ABI2 path has no arbitrary public pair-launch method. The
// production manager must first construct a validated private DualLaunchPlan
// (fixed compiled pair, full bundle/model receipts and explicit hardware gate).

#[derive(Debug,PartialEq)]
pub struct Receipt {pub generated:u32,pub prefill_ms:f64,pub decode_ms:f64}
impl Receipt {
    fn parse(line:&str,observed:u32)->Result<Self>{
        let mut p=line.split_ascii_whitespace();
        ensure!(p.next()==Some("DONE"),"not a DONE line");
        let generated=p.next().context("missing token count")?.parse::<u32>()?;
        let prefill_ms=p.next().context("missing prefill duration")?.parse::<f64>()?;
        let decode_ms=p.next().context("missing decode duration")?.parse::<f64>()?;
        ensure!(generated==observed,"DONE count differs from observed tokens");
        ensure!(prefill_ms.is_finite()&&prefill_ms>=0.&&decode_ms.is_finite()&&decode_ms>=0.,"invalid timings");
        Ok(Self{generated,prefill_ms,decode_ms})
    }
}

enum Frame{Line(String),Eof,Invalid}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
enum StrictWire{Abi2OneShot,Abi3Correlated}
// Separate new EXE/review/real hardware proof is not yet available. Existing
// ABI2 launch plan and actual artifact hash MUST NOT be relabelled wire v3.
const ABI3_REAL_HARDWARE_QUALIFIED:bool=false;
const TERMINAL_RETIRE_GRACE:Duration=Duration::from_secs(8);
/// Checked helper thread cleanup (never block indefinitely on a retained pipe).
fn wait_helper_threads(threads:&mut [&mut Option<std::thread::JoinHandle<()>>])->Result<()>{
    let until=Instant::now()+Duration::from_secs(1);
    while threads.iter().any(|h|h.as_ref().is_some_and(|t|!t.is_finished()))&&Instant::now()<until{
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut failed=false;
    for h in threads {
        // Never lose an unverified helper handle. A normal send path may
        // fail this bounded wait; owned stop must be able to re-check it
        // after terminating/reaping the child and closing its pipes.
        if h.as_ref().is_some_and(|t|!t.is_finished()){failed=true;continue;}
        if let Some(t)=h.take(){if t.join().is_err(){failed=true;}}
    }
    ensure!(!failed,"owned stdio helper thread exit unconfirmed");
    Ok(())
}
/// Bounded stdout channel; a stuck, overlong or malformed peer is stopped
/// rather than being reused for a different request with stale output.
pub struct StdioSession {
    child:Option<Child>, job:Option<JobGuard>, input:Option<ChildStdin>,rx:Receiver<Frame>,
    pub max_ctx:u32, terminated:bool, stop_error:Option<String>,
    pub dual_ready:Option<DualReady>, pub last_dual_done:Option<DualDone>, strict_reserve:u32,
    strict_wire:Option<StrictWire>,next_sequence:u64,
    pub(super) reader_alive:Arc<AtomicBool>, pub(super) stderr:Arc<parking_lot::Mutex<VecDeque<String>>>, last_token:Option<u32>,
    reader_thread:Option<std::thread::JoinHandle<()>>,stderr_thread:Option<std::thread::JoinHandle<()>>,writer_thread:Option<std::thread::JoinHandle<()>>,
}
impl StdioSession {
    // A model-specific caller supplies a checked Command from StdioPair. There
    // is deliberately no generic public "launch arbitrary executable" endpoint.
    pub(crate) fn start(cmd:Command,max_ctx:u32,timeout:Duration)->Result<Self>{Self::start_inner(cmd,max_ctx,timeout,None,None)}
    pub(crate) fn start_v6(cmd:Command,max_ctx:u32,uuid:&str,reserve:u32,timeout:Duration,cancel:Option<&AtomicBool>)->Result<Self>{Self::start_inner(cmd,max_ctx,timeout,Some((uuid,reserve.max(NORMAL_MIB),StrictWire::Abi2OneShot)),cancel)}
    /// Future persistent native entry. No production launch plan points
    /// here; explicit source-level qualification and exact new build/model/
    /// device/hold validation are prerequisites. CPU tests exercise the
    /// same implementation via a test-only child, not by lowering the gate.
    #[allow(dead_code)]
    pub(crate) fn start_v3(cmd:Command,max_ctx:u32,uuid:&str,reserve:u32,timeout:Duration,cancel:Option<&AtomicBool>)->Result<Self>{
        ensure!(ABI3_REAL_HARDWARE_QUALIFIED&&crate::config::native_workers_enabled(),"ABI3 persistent worker hardware and exact EXE qualification HOLD");
        Self::start_inner(cmd,max_ctx,timeout,Some((uuid,reserve.max(NORMAL_MIB),StrictWire::Abi3Correlated)),cancel)
    }
    /// Installed Wire3 persistent entry; caller must have verified exact
    /// SHA-256 of `mte-hip-engine-wire3.exe` + `mte_cuda_tail.dll`, sm_120 UUID,
    /// and >=1536 MiB VRAM reserve.
    pub(crate) fn start_v3_installed(cmd:Command,max_ctx:u32,uuid:&str,reserve:u32,timeout:Duration,cancel:Option<&AtomicBool>)->Result<Self>{
        ensure!(crate::config::native_workers_enabled(),"native workers disabled");
        Self::start_inner(cmd,max_ctx,timeout,Some((uuid,reserve.max(NORMAL_MIB),StrictWire::Abi3Correlated)),cancel)
    }
    #[cfg(all(test,target_os="linux"))]
    pub(crate) fn start_v3_cpu_fixture(cmd:Command,max_ctx:u32,uuid:&str,reserve:u32,timeout:Duration)->Result<Self>{
        Self::start_inner(cmd,max_ctx,timeout,Some((uuid,reserve.max(NORMAL_MIB),StrictWire::Abi3Correlated)),None)
    }
    fn start_inner(mut cmd:Command,max_ctx:u32,timeout:Duration,strict:Option<(&str,u32,StrictWire)>,cancel:Option<&AtomicBool>)->Result<Self>{
        ensure!(timeout>Duration::ZERO&&timeout<=Duration::from_secs(600),"invalid startup bound");
        ensure!(!cancel.is_some_and(|a|a.load(Ordering::Acquire)),"startup cancelled");
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let (mut child, job)=spawn_owned(&mut cmd)?;
        let input=child.stdin.take();let out=match child.stdout.take(){Some(v)=>v,None=>{
            if let Err(e)=stop_owned(Some(child),Some(job)){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("missing worker stdout; {e}"))))}bail!("missing worker stdout")}};
        let input=match input {Some(v)=>Some(v),None=>{if let Err(e)=stop_owned(Some(child),Some(job)){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("missing worker stdin; {e}"))))}bail!("missing worker stdin")}};
        let Some(mut stderr_pipe)=child.stderr.take() else {if let Err(e)=stop_owned(Some(child),Some(job)){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("missing worker stderr; {e}"))))}bail!("missing worker stderr")};
        let stderr=Arc::new(parking_lot::Mutex::new(VecDeque::new()));let log=stderr.clone();
        let stderr_reader=match std::thread::Builder::new().name("dual-stderr-reader".into()).spawn(move||{let mut b=[0u8;8192];while let Ok(n)=stderr_pipe.read(&mut b){if n==0{break;}let mut q=log.lock();for line in String::from_utf8_lossy(&b[..n]).lines(){if q.len()>=128{q.pop_front();}q.push_back(line.chars().take(2048).collect());}}}){Ok(t)=>t,Err(e)=>{if let Err(clean)=stop_owned(Some(child),Some(job)){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("stderr reader {e}; cleanup {clean}"))))}return Err(e.into());}};
        let(tx,rx)=sync_channel(64);let reader_alive=Arc::new(AtomicBool::new(true));let flag=reader_alive.clone();
        let reader=std::thread::Builder::new().name("dual-stdio-reader".into()).spawn(move||{
            let mut r=BufReader::new(out);
            let terminal=loop {
                let mut b=Vec::new();
                match (&mut r).take((MAX_LINE+1) as u64).read_until(b'\n',&mut b){
                    Ok(0)=>break Frame::Eof,
                    Ok(_) if b.len()<=MAX_LINE&&b.last()==Some(&b'\n')=>{},
                    _=>break Frame::Invalid,
                }
                match String::from_utf8(b) {
                    Ok(s)=>{let mut frame=Frame::Line(s.trim_end_matches(['\r','\n']).into());loop{if !flag.load(Ordering::Acquire){return;}match tx.try_send(frame){Ok(())=>break,Err(TrySendError::Full(f))=>{frame=f;std::thread::sleep(Duration::from_millis(2));},Err(TrySendError::Disconnected(_))=>{flag.store(false,Ordering::Release);return;}}}},
                    Err(_)=>break Frame::Invalid
                }
            };
            flag.store(false,Ordering::Release);
            // If the channel is already full, there are unsolicited frames;
            // the controller will refuse them rather than invent EOF.
            let _=tx.try_send(terminal);
        });
        let reader=match reader{Ok(t)=>t,Err(e)=>{
            let stopped=stop_owned(Some(child),Some(job));let mut stderr=Some(stderr_reader);
            let joined=wait_helper_threads(&mut [&mut stderr]);
            if stopped.is_err()||joined.is_err(){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("reader start {e}; child cleanup {stopped:?}; stderr cleanup {joined:?}"))))}
            return Err(e.into());}};
        let mut x=Self{child:Some(child),job:Some(job),input,rx,max_ctx,terminated:false,stop_error:None,dual_ready:None,last_dual_done:None,strict_reserve:0,strict_wire:None,next_sequence:1,reader_alive,stderr,last_token:None,reader_thread:Some(reader),stderr_thread:Some(stderr_reader),writer_thread:None};
        let dl=Instant::now()+timeout;
        let startup=(||->Result<()> {let line=x.next(dl,cancel)?;
            if let Some((uuid,reserve,wire))=strict {
                x.dual_ready=Some(match wire{StrictWire::Abi2OneShot=>DualReady::parse(&line,uuid,max_ctx,reserve),StrictWire::Abi3Correlated=>DualReady::parse_v3(&line,uuid,max_ctx,reserve)}.map_err(anyhow::Error::msg)?);
                x.strict_reserve=reserve;x.strict_wire=Some(wire);
            }
            else {ensure!(line=="MTE_READY","wrong protocol/READY: not OV59 stdio");} ensure!(x.alive(),"worker died before READY publication"); Ok(())})();
        if let Err(err)=startup {if let Err(e)=x.stop(){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("startup {err:#}; stop {e:#}"))))}return Err(err);}Ok(x)
    }
    pub(crate) fn alive(&mut self)->bool {if self.terminated||!self.reader_alive.load(Ordering::Acquire){return false;} self.child.as_mut().is_some_and(|c|matches!(c.try_wait(),Ok(None)))}
    pub(crate) fn last_token(&self)->Option<u32>{self.last_token}
    fn next(&self,deadline:Instant,cancel:Option<&AtomicBool>)->Result<String>{
        loop{
            if cancel.is_some_and(|c|c.load(Ordering::Acquire)){bail!("request cancelled");}
            let remaining=deadline.saturating_duration_since(Instant::now());
            ensure!(!remaining.is_zero(),"response timeout");
            match self.rx.recv_timeout(remaining.min(Duration::from_millis(50))){
                Ok(Frame::Line(s))=>return Ok(s),Ok(Frame::Eof|Frame::Invalid)|Err(RecvTimeoutError::Disconnected)=>bail!("closed/malformed worker stdout"),
                Err(RecvTimeoutError::Timeout)=>()
            }
        }
    }
    /// ABI2 has no request identifier. It is NOT safe to reuse the child
    /// after DONE. Finish exactly one request by closing stdin, require a
    /// natural successful child exit and complete, clean stdout EOF, then
    /// verify private Job/reader/writer cleanup BEFORE releasing any tokens.
    /// This intentionally remains an unqualified one-shot experiment;
    /// persistent service/throughput qualification needs a nonce-bound ABI.
    fn retire_strict_terminal(&mut self,deadline:Instant,cancel:Option<&AtomicBool>)->Result<()>{
        self.input.take(); // EOF is the actual OV59 stdio loop's exit path.
        let until=deadline.min(Instant::now()+TERMINAL_RETIRE_GRACE);
        let mut eof=false;let mut exited=false;
        loop{
            ensure!(!cancel.is_some_and(|a|a.load(Ordering::Acquire)),"request cancelled before terminal retirement");
            ensure!(Instant::now()<until,"strict terminal clean EOF/exit deadline");
            if !exited{
                if let Some(s)=self.child.as_mut().context("strict owned child missing")?.try_wait()?{
                    ensure!(s.success(),"strict child failed after DONE");exited=true;
                }
            }
            if !eof{
                match self.rx.recv_timeout(until.saturating_duration_since(Instant::now()).min(Duration::from_millis(20))){
                    Ok(Frame::Eof)=>eof=true,
                    Ok(Frame::Line(_))=>bail!("unsolicited stdout after strict DONE"),
                    Ok(Frame::Invalid)=>bail!("malformed stdout tail after strict DONE"),
                    Err(RecvTimeoutError::Disconnected)=>bail!("strict terminal EOF not confirmed"),
                    Err(RecvTimeoutError::Timeout)=>{},
                }
            }
            if eof&&exited{break;}
            if eof{std::thread::sleep(Duration::from_millis(5));}
        }
        self.stop().context("strict terminal owned cleanup unverified")
    }
    /// Exact greedy scalar baseline. No silent downgrade of user sampling,
    /// vision, or draft requests: host must reject those before using this API.
    pub fn generate_greedy<F:FnMut(u32)->Result<()>>(&mut self,ids:&[u32],max_new:u32,timeout:Duration,
                                    cancel:Option<&AtomicBool>,mut on_token:F)->Result<Receipt> {
        ensure!(!self.terminated&&!ids.is_empty()&&max_new>0,"empty request or dead worker");
        ensure!(ids.iter().all(|&id|id<248320),"out-of-vocabulary token id");
        if self.dual_ready.is_some(){
            ensure!(max_new<=4096,"strict lab output limit");
            ensure!(!cancel.is_some_and(|a|a.load(Ordering::Acquire)),"request cancelled before send");
            match self.rx.try_recv(){Err(TryRecvError::Empty)=>{},_=>{
                self.stop().context("unsolicited startup stdout and cleanup unverified")?;
                bail!("unsolicited stdout before strict request");
            }}
        } self.last_dual_done=None;self.last_token=None;
        ensure!(ids.len() as u64+u64::from(max_new)+16<=u64::from(self.max_ctx),"context budget exhausted");
        ensure!(timeout>Duration::ZERO&&timeout<=Duration::from_secs(600),"invalid request bound");
        let challenge=if self.strict_wire==Some(StrictWire::Abi3Correlated){
            let seq=self.next_sequence;
            self.next_sequence=seq.checked_add(1).context("ABI3 request sequence exhausted")?;
            Some(Challenge::fresh(seq)?)
        }else{None};
        let mut line=if let Some(k)=&challenge{k.command_prefix(max_new)}else{format!("GEN {max_new} 0")};
        use std::fmt::Write as FmtWrite;
        for id in ids { write!(&mut line," {id}")?;} line.push('\n');
        let deadline=Instant::now()+timeout;
        // Even a readied worker can stop draining stdin. An input pipe may be
        // smaller than a 22K-token command. Never block the request owner.
        let pipe=match self.input.take(){Some(v)=>v,None=>{self.stop().context("missing stdin and cleanup unverified")?;bail!("worker pipe closed")}};
        let(write_tx,write_rx)=sync_channel(1);
        self.writer_thread=match std::thread::Builder::new().name("dual-stdio-writer".into()).spawn(move||{let mut p=pipe;let sent=p.write_all(line.as_bytes()).and_then(|_|p.flush());let _=write_tx.send((p,sent));}) {
            Ok(t)=>Some(t),Err(e)=>{self.stop().with_context(||format!("writer start failed ({e}); cleanup unverified"))?;return Err(e.into());}
        };
        let result=(||->Result<Receipt>{
            loop{
                if cancel.is_some_and(|c|c.load(Ordering::Acquire)){bail!("request cancelled");}
                let remain=deadline.saturating_duration_since(Instant::now());
                ensure!(!remain.is_zero(),"worker stdin timeout");
                match write_rx.recv_timeout(remain.min(Duration::from_millis(50))){
                    Ok((p,r))=>{r?;self.input=Some(p);wait_helper_threads(&mut [&mut self.writer_thread])?;break;},Err(RecvTimeoutError::Timeout)=>(),Err(_)=>bail!("worker stdin closed")
                }
            }
            let mut n=0;let mut last=0;let mut held=Vec::new();
            loop {
                let raw=self.next(deadline,cancel)?;
                let msg=if let Some(k)=&challenge{
                    match k.parse_frame(&raw)?{
                        CorrelatedFrame::Token(id)=>format!("TOK {id}"),
                        CorrelatedFrame::Done(s)=>s,
                        CorrelatedFrame::Error(reason)=>bail!("correlated native refusal: {reason}"),
                    }
                }else{raw};
                if let Some(tok)=msg.strip_prefix("TOK ") {
                    let id=tok.parse::<u32>()?;ensure!(n<max_new&&id<248320,"worker output out of bounds");
                    if self.dual_ready.is_some(){ensure!(!held.last().is_some_and(|i|matches!(*i,248044|248046)),"native worker emitted another token after EOS");}
                    n+=1;last=id;if self.dual_ready.is_some(){held.push(id);}else{on_token(id)?;}
                }else if msg.starts_with("DONE "){
                    let proof=if let Some(ready)=&self.dual_ready{Some(DualDone::parse(&msg,ready,ids.len(),n,max_new,last,self.strict_reserve).map_err(anyhow::Error::msg)?)}else{None};
                    let result=Receipt::parse(&msg,n)?;
                    if let Some(d)=proof{
                        match self.strict_wire{
                            Some(StrictWire::Abi2OneShot)=>self.retire_strict_terminal(deadline,cancel)?,
                            Some(StrictWire::Abi3Correlated)=>{
                                // A correlated terminal is the completed
                                // request boundary, intentionally retain
                                // the worker and weights for the next call.
                                // Already queued unsolicited tail frames
                                // invalidate this response; later arrivals
                                // can NEVER match the fresh next challenge.
                                match self.rx.try_recv(){Err(TryRecvError::Empty)=>{},_=>bail!("unsolicited ABI3 stdout after correlated DONE")}
                                ensure!(self.alive(),"ABI3 persistent child not alive at terminal");
                            }
                            None=>bail!("strict protocol identity missing"),
                        }
                        ensure!(!cancel.is_some_and(|a|a.load(Ordering::Acquire)),"request cancelled before delivery");
                        self.last_dual_done=Some(d);
                    }
                    // ABI2: checked one-shot retirement. ABI3: exact fresh
                    // correlation plus validated terminal; no cross-request
                    // attribution and persistent weights. A cancellation
                    // during delivery may expose only a validated prefix.
                    for id in held{if let Some(a)=cancel{ensure!(!a.load(Ordering::Acquire),"request cancelled during delivery");}on_token(id)?;}self.last_token=Some(last);
                    return Ok(result);
                }
                else if msg.starts_with("ERR "){bail!("engine refused request: {}",msg);}
                else{bail!("unexpected OV59 worker frame");}
            }
        })();
        if let Err(ref reason)=result {
            self.last_dual_done=None;self.last_token=None;self.stop().with_context(||format!("request failed ({reason:#}); could not confirm child exit"))?;
        }
        result
    }
    /// Success requires the owned Child exit and, on Windows, a zero active-process count.
    /// A failed readback is sticky: a second stop cannot turn it into an OK receipt.
    pub fn stop(&mut self)->Result<()> {
        if self.terminated {
            if let Some(err)=&self.stop_error {return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("prior stop unconfirmed: {err}"))));}
            return Ok(());
        }
        self.terminated=true;self.reader_alive.store(false,Ordering::Release);
        self.input.take();
        let child_result=stop_owned(self.child.take(),self.job.take());
        let helpers_result=wait_helper_threads(&mut [&mut self.reader_thread,&mut self.stderr_thread,&mut self.writer_thread]);
        if child_result.is_err()||helpers_result.is_err(){
            let reason=format!("owned process cleanup: {child_result:?}; helper cleanup: {helpers_result:?}");
            self.stop_error=Some(reason.clone());
            return Err(anyhow::Error::new(crate::job::CleanupUnverified(reason)));
        }
        Ok(())
    }
}
impl Drop for StdioSession{fn drop(&mut self){if !self.terminated {if let Err(e)=self.stop(){eprintln!("[dual_gguf] owned-child exit unconfirmed: {e:#}");}}}}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn historical_public_pair_probe_and_command_refuse_before_any_file_or_driver_access(){
        // Deliberately nonexistent path. Both public legacy entry points
        // must fail at HOLD, not attempt I/O or an NVIDIA driver probe.
        let pair=StdioPair{exe:PathBuf::from("this-does-not-exist-maxnova-hold/mte-hip-engine.exe")};
        let model=Path::new("this-does-not-exist-maxnova-hold/model.gguf");
        let error=pair.open_greedy_candidate(model,4096,2048,"GPU-fake",1536,&[],Duration::from_secs(1)).err().unwrap();
        assert!(error.to_string().contains("HOLD"));
        let error=pair.command(model,4096,2048,"GPU-fake",&crate::telemetry::EgpuTelemetry::default(),1536,&[]).err().unwrap();
        assert!(error.to_string().contains("HOLD"));
    }
    #[test] fn unfinished_writer_handle_retained_until_checked_stop(){
        let (open,gate)=std::sync::mpsc::channel::<()>();
        let (done,ack)=std::sync::mpsc::channel::<()>();
        let mut h=Some(std::thread::spawn(move||{gate.recv().unwrap();done.send(()).unwrap();}));
        assert!(wait_helper_threads(&mut [&mut h]).is_err());
        let retained=h.is_some();open.send(()).unwrap();ack.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(retained);wait_helper_threads(&mut [&mut h]).unwrap();assert!(h.is_none());
    }
    #[test] fn refuse_wrong_pair_even_if_named_correctly(){let root=std::env::temp_dir().join(format!("mte-pair-{}",uuid::Uuid::new_v4()));std::fs::create_dir(&root).unwrap();std::fs::write(root.join("mte-hip-engine.exe"),b"fake").unwrap();assert!(StdioPair::inspect(&root).is_err());std::fs::remove_file(root.join("mte-hip-engine.exe")).unwrap();std::fs::remove_dir(&root).unwrap();}
    #[test] fn rejects_bad_receipts(){for x in ["DONE 2 1.2 0","DONE 1 nan 0","DONE 1 -1 0","DONE 1 3 inf","DONE 1 4","DONE 1.0 2 1"]{assert!(Receipt::parse(x,1).is_err());}}
    #[cfg(unix)]
    fn sh(body:&str)->Command{let mut c=Command::new("/bin/sh");c.args(["-c",body]);c}
    #[cfg(unix)] #[test] fn actual_child_roundtrip() {
        let cmd=sh("echo MTE_READY; while IFS= read -r q; do [ \"$q\" = 'GEN 2 0 47 12' ] || exit 10; echo 'TOK 19'; echo 'TOK 8'; echo 'DONE 2 2.5 4.7 mode=t1_greedy'; done");
        let mut s=StdioSession::start(cmd,4096,Duration::from_secs(1)).unwrap();
        for _ in 0..2 {let mut ids=Vec::new();let r=s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{ids.push(i);Ok(())}).unwrap();
            assert_eq!(ids,[19,8]);assert_eq!((r.generated,r.prefill_ms,r.decode_ms),(2,2.5,4.7));}
        let pid=s.child.as_ref().unwrap().id();s.stop().unwrap();s.stop().unwrap();
        #[cfg(target_os="linux")] assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
    }
    #[cfg(unix)] #[test] fn incomplete_peer_is_not_reused(){let cmd=sh("echo MTE_READY; read q; echo 'TOK 3'; echo 'DONE 2 12 5'; read q");let mut s=StdioSession::start(cmd,4096,Duration::from_secs(1)).unwrap();let pid=s.child.as_ref().unwrap().id();assert!(s.generate_greedy(&[2],2,Duration::from_secs(1),None,|_|Ok(())).is_err());assert!(s.terminated);s.stop().unwrap();#[cfg(target_os="linux")] assert!(!PathBuf::from(format!("/proc/{pid}")).exists());}
    #[cfg(unix)] #[test] fn cancelled_stalled_peer_exits(){let cmd=sh("echo MTE_READY; read q; read q");let mut s=StdioSession::start(cmd,4096,Duration::from_secs(1)).unwrap();let a=AtomicBool::new(true);assert!(s.generate_greedy(&[7],3,Duration::from_secs(1),Some(&a),|_|Ok(())).is_err());assert!(s.terminated);}
    #[cfg(unix)] #[test] fn refusal_not_retried(){let cmd=sh("echo MTE_READY; read q; echo 'ERR unsupported'; read q");let mut s=StdioSession::start(cmd,4096,Duration::from_secs(1)).unwrap();assert!(s.generate_greedy(&[3],2,Duration::from_secs(1),None,|_|Ok(())).is_err());assert!(s.terminated);}
    #[cfg(unix)] #[test] fn hung_input_has_deadline(){let cmd=sh("echo MTE_READY; while :; do :; done");let mut s=StdioSession::start(cmd,65536,Duration::from_secs(1)).unwrap();let ids=vec![123456;60000];let t=Instant::now();assert!(s.generate_greedy(&ids,2,Duration::from_millis(50),None,|_|Ok(())).is_err());assert!(s.terminated&&t.elapsed()<Duration::from_secs(2));}
    #[cfg(unix)] const U:&str="GPU-475849f4-9851-e1a9-b8cf-e07ded4ab348";
    #[cfg(unix)] fn strict_header()->String{format!("echo 'MTE_READY V6_DUAL 2 {U} 8192 29 11 2147483648 1073741824'; ")}
    #[cfg(unix)] fn strict_done()->String{format!("DONE 2 2.50 4.70 draft_prop=0 draft_acc=0 spec_rounds=0 mode=t1_greedy tail_forward=2 tail_async=0 tail_pos=3 free_bytes=2147483648 uuid={U} split=29 tail=11")}
    #[cfg(unix)] #[test] fn qa_strict_stale_tail_never_becomes_second_request(){
        // Actual owned shell child: first response followed by a complete
        // stale extra reply BEFORE it reads the second GEN. Equal token/span
        // counts and UUID mean ABI2 cannot distinguish their ownership.
        let body=format!("{}read q; echo 'TOK 19'; echo 'TOK 8'; echo '{}'; echo 'TOK 71'; echo 'TOK 72'; echo '{}'; read q",strict_header(),strict_done(),strict_done());
        let mut s=StdioSession::start_v6(sh(&body),8192,U,1536,Duration::from_secs(1),None).unwrap();
        let mut first=Vec::new();let a=s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|x|{first.push(x);Ok(())});
        let mut second=Vec::new();let b=s.generate_greedy(&[47,13],2,Duration::from_secs(1),None,|x|{second.push(x);Ok(())});
        println!("first ok={} first={first:?}; second ok={} second={second:?}",a.is_ok(),b.is_ok());
        assert!(a.is_err()&&first.is_empty()&&b.is_err()&&second.is_empty(),"ABI2 stale tail was falsely attributed to new prompt");
        assert!(s.terminated&&s.last_dual_done.is_none());
    }
    #[cfg(unix)] #[test] fn strict_two_independent_children_retire_before_delivery_and_never_reused(){
        let body=format!("{}while IFS= read -r q; do [ \"$q\" = 'GEN 2 0 47 12' ] || exit 10; echo 'TOK 19'; echo 'TOK 8'; echo '{}'; done",strict_header(),strict_done());
        for _ in 0..2{
            let mut s=StdioSession::start_v6(sh(&body),8192,U,1536,Duration::from_secs(1),None).unwrap();assert!(s.alive());
            let pid=s.child.as_ref().unwrap().id();let mut out=Vec::new();
            let r=s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{
                #[cfg(target_os="linux")] assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
                out.push(i);Ok(())
            }).unwrap();
            assert_eq!(out,[19,8]);assert_eq!(r.generated,2);assert_eq!(s.last_dual_done.as_ref().unwrap().pos,3);assert_eq!(s.last_token(),Some(8));
            assert!(s.terminated&&!s.alive());
            let mut next=vec![];assert!(s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{next.push(i);Ok(())}).is_err());assert!(next.is_empty());
            s.stop().unwrap();s.stop().unwrap();
        }
    }
    #[cfg(unix)] #[test] fn strict_post_done_tail_nonzero_exit_partial_line_and_timeout_refused(){
        for tail in ["echo 'TOK 77'; read q","printf 'partial'","exit 17","while :; do :; done"]{
            let body=format!("{}read q; echo 'TOK 19'; echo 'TOK 8'; echo '{}'; {tail}",strict_header(),strict_done());
            let mut s=StdioSession::start_v6(sh(&body),8192,U,1536,Duration::from_secs(1),None).unwrap();
            let pid=s.child.as_ref().unwrap().id();let mut out=vec![];
            assert!(s.generate_greedy(&[47,12],2,Duration::from_millis(250),None,|i|{out.push(i);Ok(())}).is_err(),"{tail}");
            assert!(s.terminated&&out.is_empty()&&s.last_dual_done.is_none(),"{tail}");
            #[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
            s.stop().unwrap();
        }
    }
    #[cfg(unix)] #[test] fn strict_actual_child_eof_bad_terminal_and_eos_never_publish_tokens(){
        let cases=[format!("echo '{}'",strict_done().replace("tail_forward=2","tail_forward=0")),format!("echo '{}'",strict_done().replace(U,"GPU-00000000-0000-0000-0000-000000000000")),"exit 0".into(),format!("echo 'TOK 8'; echo '{}'",strict_done())];
        for (i,last) in cases.iter().enumerate(){let tok=if i==3{"248044"}else{"19"};let body=format!("{}read q; echo 'TOK {tok}'; {}; {}; read q",strict_header(),if i==3{"true"}else{"echo 'TOK 8'"},last);let mut s=StdioSession::start_v6(sh(&body),8192,U,1536,Duration::from_secs(1),None).unwrap();let pid=s.child.as_ref().unwrap().id();let mut out=vec![];assert!(s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|x|{out.push(x);Ok(())}).is_err());assert!(out.is_empty()&&s.terminated&&s.last_dual_done.is_none());#[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());}
    }
    #[cfg(unix)] #[test] fn strict_actual_child_cancels_stalled_request_without_delivering_buffer(){let body=format!("{}read q; echo 'TOK 19'; read q",strict_header());let mut s=StdioSession::start_v6(sh(&body),8192,U,1536,Duration::from_secs(1),None).unwrap();let pid=s.child.as_ref().unwrap().id();let cancel=Arc::new(AtomicBool::new(false));let ca=cancel.clone();let t=std::thread::spawn(move||{std::thread::sleep(Duration::from_millis(80));ca.store(true,Ordering::Release);});let mut out=vec![];assert!(s.generate_greedy(&[47,12],2,Duration::from_secs(2),Some(&cancel),|x|{out.push(x);Ok(())}).is_err());t.join().unwrap();assert!(out.is_empty()&&s.terminated);#[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());}
    #[cfg(unix)] #[test] fn strict_legacy_wrong_uuid_or_stalled_start_refused(){for line in ["MTE_READY".to_owned(),format!("MTE_READY V6_DUAL 2 GPU-00000000-0000-0000-0000-000000000000 8192 29 11 2147483648 1073741824"),format!("MTE_READY V6_DUAL 2 {U} 8192 40 0 2147483648 1073741824")]{assert!(StdioSession::start_v6(sh(&format!("echo '{line}'; read q")),8192,U,1536,Duration::from_secs(1),None).is_err());}let cancel=Arc::new(AtomicBool::new(false));let ca=cancel.clone();let t=std::thread::spawn(move||{std::thread::sleep(Duration::from_millis(50));ca.store(true,Ordering::Release);});let now=Instant::now();assert!(StdioSession::start_v6(sh("read q"),8192,U,1536,Duration::from_secs(3),Some(&cancel)).is_err());t.join().unwrap();assert!(now.elapsed()<Duration::from_secs(2));}
    #[cfg(unix)]
    fn v3_cpu_start(cmd:Command)->StdioSession{
        StdioSession::start_inner(cmd,8192,Duration::from_secs(2),Some((U,1536,StrictWire::Abi3Correlated)),None).unwrap()
    }
    #[test]
    fn v3_production_gate_refuses_even_if_command_constructed(){
        let cmd=Command::new("this-must-not-spawn-while-ABI3-HOLD");
        let e=StdioSession::start_v3(cmd,8192,"GPU-fake",1536,Duration::from_secs(1),None).err().unwrap();
        assert!(e.to_string().contains("HOLD"));
    }
    #[cfg(unix)] #[test] fn v3_never_accepts_v2_ready_or_generic_frames(){
        assert!(StdioSession::start_inner(sh(&format!("{}read q",strict_header())),8192,Duration::from_secs(1),Some((U,1536,StrictWire::Abi3Correlated)),None).is_err());
        let header=strict_header().replace("V6_DUAL 2","V6_DUAL 3");
        let mut s=v3_cpu_start(sh(&format!("{header}read q; echo 'TOK 19'; echo '{}'; read q",strict_done())));
        let mut out=vec![];assert!(s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{out.push(i);Ok(())}).is_err());
        assert!(out.is_empty()&&s.terminated);
    }
    #[cfg(unix)] #[test] fn v3_correlated_two_requests_same_owned_pid_dynamic_challenge(){
        let header=strict_header().replace("V6_DUAL 2","V6_DUAL 3");
        let suffix=strict_done().strip_prefix("DONE ").unwrap().to_owned();
        let body=format!(r#"{header}while IFS= read -r q; do set -- $q; [ "$1" = GENV3 ] || exit 10; case "$2:$7" in '1:12') a=19;b=8;; '2:13') a=23;b=9;; *) exit 11;; esac; echo "TOKV3 $2 $3 $a"; echo "TOKV3 $2 $3 $b"; echo "DONEV3 $2 $3 {suffix}"; done"#);
        let mut s=v3_cpu_start(sh(&body));let pid=s.child.as_ref().unwrap().id();
        for (marker,want) in [(12,[19,8]),(13,[23,9])]{
            let mut out=vec![];let r=s.generate_greedy(&[47,marker],2,Duration::from_secs(1),None,|i|{out.push(i);Ok(())}).unwrap();
            assert_eq!(out,want);assert_eq!(r.generated,2);assert!(s.alive());assert_eq!(s.child.as_ref().unwrap().id(),pid);
        }
        assert_eq!(s.next_sequence,3);s.stop().unwrap();#[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
    }
    #[cfg(unix)] #[test] fn v3_old_challenge_in_new_request_always_refuses_without_tokens(){
        let header=strict_header().replace("V6_DUAL 2","V6_DUAL 3");
        let suffix=strict_done().strip_prefix("DONE ").unwrap().to_owned();
        let body=format!(r#"{header}read q; set -- $q; oldseq=$2;oldnonce=$3; echo "TOKV3 $oldseq $oldnonce 19"; echo "TOKV3 $oldseq $oldnonce 8"; echo "DONEV3 $oldseq $oldnonce {suffix}"; read q; echo "TOKV3 $oldseq $oldnonce 71"; echo "TOKV3 $oldseq $oldnonce 72"; echo "DONEV3 $oldseq $oldnonce {suffix}"; read q"#);
        let mut s=v3_cpu_start(sh(&body));let pid=s.child.as_ref().unwrap().id();let mut first=vec![];
        s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{first.push(i);Ok(())}).unwrap();assert_eq!(first,[19,8]);
        let mut second=vec![];assert!(s.generate_greedy(&[47,13],2,Duration::from_secs(1),None,|i|{second.push(i);Ok(())}).is_err());assert!(second.is_empty()&&s.terminated);
        #[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
    }
    #[cfg(unix)] #[test] fn v3_cancellation_after_one_completed_turn_stops_only_owned_child_and_no_second_tokens(){
        let header=strict_header().replace("V6_DUAL 2","V6_DUAL 3");
        let suffix=strict_done().strip_prefix("DONE ").unwrap().to_owned();
        let body=format!(r#"{header}read q; set -- $q; echo "TOKV3 $2 $3 19"; echo "TOKV3 $2 $3 8"; echo "DONEV3 $2 $3 {suffix}"; read q; set -- $q; echo "TOKV3 $2 $3 71"; read q"#);
        let mut s=v3_cpu_start(sh(&body));let pid=s.child.as_ref().unwrap().id();
        let mut one=vec![];s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{one.push(i);Ok(())}).unwrap();assert_eq!(one,[19,8]);assert!(s.alive());
        let cancel=Arc::new(AtomicBool::new(false));let ca=cancel.clone();
        let t=std::thread::spawn(move||{std::thread::sleep(Duration::from_millis(80));ca.store(true,Ordering::Release);});
        let mut next=vec![];assert!(s.generate_greedy(&[47,13],2,Duration::from_secs(1),Some(&cancel),|i|{next.push(i);Ok(())}).is_err());
        t.join().unwrap();assert!(next.is_empty()&&s.terminated);assert!(s.last_dual_done.is_none());
        #[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
    }
    /// Optional explicit CPU integration with the actual compiled C++ v3
    /// host header. Test-only path; never exposed by product/API.
    #[cfg(unix)] #[test]
    #[ignore="compile the independently supplied CPU-only v3 peer, then set MAXNOVA_ABI3_CPU_PEER"]
    fn v3_actual_cpp_peer_persistent_two_requests_and_stale_fault(){
        let file=PathBuf::from(std::env::var_os("MAXNOVA_ABI3_CPU_PEER").expect("explicit CPU-only fixture path"));
        assert!(file.is_absolute()&&file.is_file());
        let run=|fault:bool|{
            let mut cmd=Command::new(&file);if fault{cmd.arg("stale");}
            let mut s=v3_cpu_start(cmd);let pid=s.child.as_ref().unwrap().id();let mut a=vec![];
            s.generate_greedy(&[47,12],2,Duration::from_secs(1),None,|i|{a.push(i);Ok(())}).unwrap();
            assert_eq!(a,[19,8]);assert!(s.alive());let mut b=vec![];
            let r=s.generate_greedy(&[47,13],2,Duration::from_secs(1),None,|i|{b.push(i);Ok(())});
            if fault {assert!(r.is_err()&&b.is_empty()&&s.terminated);}else{assert_eq!(b,[23,9]);assert_eq!(r.unwrap().generated,2);assert!(s.alive());assert_eq!(s.child.as_ref().unwrap().id(),pid);}
            s.stop().unwrap();#[cfg(target_os="linux")]assert!(!PathBuf::from(format!("/proc/{pid}")).exists());
        };
        run(false);run(true);
    }

}
