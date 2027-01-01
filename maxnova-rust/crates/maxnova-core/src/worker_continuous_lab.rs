//! Private native continuous-batch transport. All controls on the same
//! already-owned request socket; no reconnect/replay as "resume".
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool,AtomicU8,Ordering};
use std::sync::Arc;
use std::time::{Duration,Instant};

const MAX_RESPONSE:usize=1024;
const MAX_REQUEST:usize=16*1024*1024;
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct BatchCapabilities {resident:u32,offload:bool,packed:bool}
impl BatchCapabilities {
    pub fn resident_slots(self)->u32{self.resident}
    pub fn kernel_segments(self)->u32{8} // actual native kernel bound, not C=16
    pub fn resident_pause(self)->bool{true}
    pub fn offload(self)->bool{self.offload}
    pub fn packed_sampling(self)->bool{self.packed}
    pub(crate) fn parse(line:&str)->Result<Self,String>{
        let parts:Vec<_>=line.split_whitespace().collect();
        if !matches!(parts.len(),7|8)||parts[0]!="BATCHINFO"||parts[1]!="LAB_V1"||
            parts[3]!="segments=8"||parts[4]!="plain=1"||
            parts[5]!="resident_pause=1"||!matches!(parts[6],"offload=0"|"offload=1")||
            (parts.len()==8&&!matches!(parts[7],"packed=0"|"packed=1")){
            return Err("native continuous LAB handshake unavailable or unknown".into());
        }
        let resident=parts[2].strip_prefix("resident=").and_then(|s|s.parse::<u32>().ok())
            .filter(|n|(2..=16).contains(n)).ok_or("invalid actual resident slot count")?;
        // Historical LAB_V1 peers lacked the field: explicitly false,
        // never infer optimization availability from executable name/version.
        Ok(Self{resident,offload:parts[6]=="offload=1",packed:parts.get(7)==Some(&"packed=1")})
    }
}

#[repr(u8)]
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum BatchPhase {
    New=0,Queued=1,Running=2,PauseRequested=3,Paused=4,Resuming=5,
    PauseUnsupported=6,Finished=7,Cancelled=8,Failed=9,Offloaded=10,SpillRequested=11,
}
impl BatchPhase {
    fn from(v:u8)->Self {match v{
        0=>Self::New,1=>Self::Queued,2=>Self::Running,3=>Self::PauseRequested,
        4=>Self::Paused,5=>Self::Resuming,6=>Self::PauseUnsupported,
        7=>Self::Finished,8=>Self::Cancelled,10=>Self::Offloaded,11=>Self::SpillRequested,_=>Self::Failed,
    }}
}
/// One-use request control. Desired != observed. Only native P "paused" makes
/// phase Paused; expiry never simulates success.
pub struct BatchRequestControl {
    used:AtomicBool,queue_used:AtomicBool,desired:AtomicU8,phase:AtomicU8,native_terminal:AtomicU8,
    queue_cancel:Arc<AtomicBool>,
}
impl Default for BatchRequestControl {
    fn default()->Self{Self{used:AtomicBool::new(false),queue_used:AtomicBool::new(false),desired:AtomicU8::new(0),
        phase:AtomicU8::new(0),native_terminal:AtomicU8::new(0),queue_cancel:Arc::new(AtomicBool::new(false))}}
}
impl BatchRequestControl {
    fn set(&self,new:u8){
        let mut old=self.desired.load(Ordering::Acquire);
        while old!=2 {
            match self.desired.compare_exchange_weak(old,new,Ordering::AcqRel,Ordering::Acquire){
                Ok(_)=>break,Err(v)=>old=v,
            }
        }
    }
    pub fn pause(&self){self.set(1);}
    pub fn resume(&self){self.set(0);}
    pub fn spill_pause(&self){self.set(3);} // manual, distinguish resident fallback
    pub(crate) fn try_auto_spill(&self)->bool{
        // Never override the user's pause/cancel/resume choice with an
        // automatic high-priority preemption.
        self.phase()==BatchPhase::Running&&
            self.desired.compare_exchange(0,4,Ordering::AcqRel,Ordering::Acquire).is_ok()
    }
    pub(crate) fn resume_auto_spill(&self){
        let _=self.desired.compare_exchange(4,0,Ordering::AcqRel,Ordering::Acquire);
    }
    pub fn cancel(&self){self.desired.store(2,Ordering::Release);self.queue_cancel.store(true,Ordering::Release);}
    pub(crate) fn claim_queue(&self)->Result<Arc<AtomicBool>,String>{
        if self.queue_used.swap(true,Ordering::AcqRel)||self.used.load(Ordering::Acquire){
            return Err("request control already queued or used".into());
        }
        self.observe(BatchPhase::Queued);Ok(self.queue_cancel.clone())
    }
    pub(crate) fn queue_failed(&self){
        if !self.used.load(Ordering::Acquire){
            self.observe(if self.queue_cancel.load(Ordering::Acquire){BatchPhase::Cancelled}else{BatchPhase::Failed});
        }
    }
    pub fn phase(&self)->BatchPhase{BatchPhase::from(self.phase.load(Ordering::Acquire))}
    pub fn native_terminal_receipt(&self)->Option<&'static str>{match self.native_terminal.load(Ordering::Acquire){1=>Some("completed"),2=>Some("cancelled"),3=>Some("rejected"),_=>None}}
    pub(crate) fn dispatch_started(&self)->bool{self.used.load(Ordering::Acquire)}
    fn observe(&self,phase:BatchPhase){self.phase.store(phase as u8,Ordering::Release);}
    fn begin(&self)->Result<(),String>{
        if self.used.swap(true,Ordering::AcqRel){return Err("request control already used".into());}
        self.observe(BatchPhase::Queued);Ok(())
    }
}

#[derive(Debug,PartialEq)]
pub enum BatchEvent {
    Prefill{total:u64,cached:u64},
    Token{token_id:i32,logprob:Option<f64>},
}
#[derive(Debug)]
pub struct BatchTerminal {pub line:String,pub cancelled:bool}
#[derive(Debug)]
pub struct BatchFailure {
    pub detail:String,
    /// True if generation might still run; caller must reclaim the exact
    /// candidate-owned worker rather than admit another request on stale evidence.
    pub cleanup_unknown:bool,
}
impl std::fmt::Display for BatchFailure {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {write!(f,"{}",self.detail)}
}
impl std::error::Error for BatchFailure {}
impl BatchFailure {
    fn before(detail:impl Into<String>)->Self{Self{detail:detail.into(),cleanup_unknown:false}}
    fn after(detail:impl Into<String>)->Self{Self{detail:detail.into(),cleanup_unknown:true}}
}

struct Wire {sock:TcpStream,buf:Vec<u8>}
impl Wire {
    fn new(sock:TcpStream)->io::Result<Self>{
        // Do not use recurring SO_RCVTIMEO as a polling primitive. Winsock
        // can abort an established connection after a blocking recv timeout.
        // Explicit nonblocking mode plus monotonic deadlines works uniformly.
        sock.set_read_timeout(None)?;sock.set_write_timeout(None)?;
        sock.set_nonblocking(true)?;
        Ok(Self{sock,buf:Vec::new()})
    }
    fn send(&mut self,line:&str)->io::Result<()>{self.send_until(line,Instant::now()+Duration::from_secs(3))}
    fn send_until(&mut self,line:&str,deadline:Instant)->io::Result<()>{
        let mut bytes=line.as_bytes();
        while !bytes.is_empty(){
            if Instant::now()>=deadline{return Err(io::Error::new(io::ErrorKind::TimedOut,"bounded native write deadline"));}
            match self.sock.write(bytes){
                Ok(0)=>return Err(io::Error::new(io::ErrorKind::WriteZero,"native socket write zero")),
                Ok(n)=>bytes=&bytes[n..],
                Err(e) if e.kind()==io::ErrorKind::WouldBlock=>std::thread::sleep(Duration::from_millis(2)),
                Err(e) if e.kind()==io::ErrorKind::Interrupted=>{},
                Err(e)=>return Err(e), // 10053/connection reset/other failures stay fatal
            }
        }
        self.sock.flush()
    }
    fn poll(&mut self)->Result<Option<String>,String>{
        if let Some(i)=self.buf.iter().position(|x|*x==b'\n') {
            if i>MAX_RESPONSE{return Err("native response too long".into());}
            let raw=self.buf.drain(..=i).collect::<Vec<_>>();
            return String::from_utf8(raw).map(|s|Some(s.trim_end_matches(['\n','\r']).to_owned()))
                .map_err(|_|"invalid native UTF-8".into());
        }
        if self.buf.len()>MAX_RESPONSE{return Err("native response too long".into());}
        let mut temp=[0u8;2048];
        match self.sock.read(&mut temp){
            Ok(0)=>Err("native socket closed before terminal receipt".into()),
            Ok(n)=>{self.buf.extend_from_slice(&temp[..n]);self.poll_buffered()},
            Err(e) if e.kind()==io::ErrorKind::WouldBlock=>{std::thread::sleep(Duration::from_millis(2));Ok(None)},
            Err(e) if e.kind()==io::ErrorKind::Interrupted=>Ok(None),
            Err(e)=>Err(e.to_string()),
        }
    }
    fn poll_buffered(&mut self)->Result<Option<String>,String>{
        if self.buf.iter().any(|x|*x==b'\n'){self.poll()}
        else if self.buf.len()>MAX_RESPONSE{Err("native response too long".into())}
        else{Ok(None)}
    }
    fn hello(&mut self)->Result<BatchCapabilities,String>{
        self.send("BATCHINFO\n").map_err(|e|e.to_string())?;
        let until=Instant::now()+Duration::from_secs(2);
        while Instant::now()<until {
            if let Some(line)=self.poll()?{
                let receipt=BatchCapabilities::parse(&line)?;
                if !self.buf.is_empty(){return Err("unexpected bytes after capability receipt".into());}
                return Ok(receipt);
            }
        }
        Err("native continuous LAB handshake timed out".into())
    }
}
impl Drop for Wire {fn drop(&mut self){let _=self.sock.shutdown(Shutdown::Both);}}

pub(crate) fn probe_owned_socket(sock:TcpStream)->Result<BatchCapabilities,String>{
    Wire::new(sock).map_err(|e|e.to_string())?.hello()
}
fn bgen_line(base:&str,req:u64,priority:i8)->Result<String,String>{
    if !(-2..=2).contains(&priority)||req==0||req>i64::MAX as u64{
        return Err("invalid batch request identity/priority".into());
    }
    let rest=base.strip_prefix("GEN ").ok_or("base request must be GEN")?;
    let payload=rest.strip_suffix('\n').ok_or("GEN requires newline")?;
    if payload.contains(['\r','\n'])||payload.split_whitespace().next().and_then(|s|s.parse::<u64>().ok())!=Some(req){
        return Err("invalid batch request line".into());
    }
    let line=format!("BGEN {priority} {payload}\n");
    if line.len()>MAX_REQUEST{return Err("batch request line exceeds limit".into());}
    Ok(line)
}

fn finite_nonnegative(s:&str)->bool{s.parse::<f64>().is_ok_and(|x|x.is_finite()&&x>=0.)}
#[derive(PartialEq,Eq)]
enum TerminalKind{Success,Cancelled,Rejected}
fn validate_terminal(fields:&[&str],req:u64,prompt:u64,count:u64,asked_cancel:bool)->Result<TerminalKind,String>{
    if fields.len()<7||fields[1].parse::<u64>().ok()!=Some(req)||
        !finite_nonnegative(fields[5])||!finite_nonnegative(fields[6]){
        return Err("invalid terminal receipt".into());
    }
    let p=fields[3].parse::<u64>().map_err(|_|"invalid terminal prompt count")?;
    let n=fields[4].parse::<u64>().map_err(|_|"invalid terminal token count")?;
    if fields[2]=="error" {
        if fields.len()==7&&(p==prompt||p==0)&&n==0&&
            fields[5].parse::<f64>().ok()==Some(0.)&&fields[6].parse::<f64>().ok()==Some(0.){
            return Ok(TerminalKind::Rejected);
        }
        return Err("invalid native rejection receipt".into());
    }
    if fields[2]=="cancel" {
        if !asked_cancel||fields.len()!=7||p!=0||n!=0{return Err("unmatched cancellation receipt".into());}
        return Ok(TerminalKind::Cancelled);
    }
    if !matches!(fields[2],"done"|"length")||!matches!(fields.len(),12|15)||
        p!=prompt||n!=count||
        fields[7..].iter().any(|v|v.parse::<u64>().is_err()){
        return Err("inconsistent native generation terminal receipt".into());
    }
    // Natural completion may race a just-sent X. A valid completed D is
    // authoritative, and must not be rewritten as cancelled or kill peers.
    Ok(TerminalKind::Success)
}

/// Native generation. The caller has already proven the socket belongs to
/// its Job and checked startup model/context/memory. This function re-reads
/// capability on this exact socket before BGEN; there is no ordinary GEN fallback.
pub(crate) fn run_on_owned_socket<F>(
    sock:TcpStream,expected:BatchCapabilities,req:u64,base:&str,priority:i8,
    prompt:u64,max_tokens:u32,pause_capable:bool,control:&BatchRequestControl,
    external_cancel:Option<&AtomicBool>,timeout:Duration,mut event:F,
)->Result<BatchTerminal,BatchFailure>
where F:FnMut(BatchEvent)->bool{
    control.begin().map_err(BatchFailure::before)?;
    let result=(||{
        if max_tokens==0||prompt==0||timeout.is_zero(){return Err(BatchFailure::before("invalid generation bounds"));}
        let line=bgen_line(base,req,priority).map_err(BatchFailure::before)?;
        let mut w=Wire::new(sock).map_err(|e|BatchFailure::before(e.to_string()))?;
        let receipt=w.hello().map_err(BatchFailure::before)?;
        if receipt!=expected{return Err(BatchFailure::before("worker capability changed"));}
        let cancelled=||control.desired.load(Ordering::Acquire)==2||
            external_cancel.is_some_and(|c|c.load(Ordering::Acquire));
        if cancelled(){return Err(BatchFailure::before("request cancelled before BGEN"));}
        // write_all could have completed before error; treat uncertain writes as ongoing.
        w.send(&line).map_err(|e|BatchFailure::after(e.to_string()))?;
        let started=Instant::now();
        let overall=started+timeout.min(Duration::from_secs(1800));
        let mut next_control=started;
        let mut next_idle=overall;
        let mut cancel_at=None;
        let mut seen_token=false;
        let mut count=0u64;
        let mut observed=BatchPhase::Queued;
        let mut sent_pause=false;
        let mut sent_spill=false;
        let mut sent_resume=false;
        let mut token_after_resume=false;
        let mut in_progress_control=false;
        loop {
            let now=Instant::now();
            if now>=overall||now>=next_idle||cancelled(){
                if cancel_at.is_none(){
                    w.send(&format!("X {req}\n")).map_err(|e|BatchFailure::after(e.to_string()))?;
                    cancel_at=Some(now+Duration::from_secs(3));
                }
            }
            if cancel_at.is_some_and(|d|now>=d){return Err(BatchFailure::after("cancel terminal receipt timeout"));}
            if cancel_at.is_none()&&now>=next_control&&seen_token&&!in_progress_control{
                let desired=control.desired.load(Ordering::Acquire);
                let wants_spill=matches!(desired,3|4);
                let wants_pause=desired==1||wants_spill;
                let action=if wants_pause&&(!pause_capable||(wants_spill&&!expected.offload())){
                    control.observe(BatchPhase::PauseUnsupported);
                    if desired==4{control.resume_auto_spill();}
                    None
                }else if wants_pause{
                    if !sent_pause{
                        sent_pause=true;sent_spill=wants_spill;sent_resume=false;token_after_resume=false;
                        Some(if wants_spill{"SPILLPAUSE"}else{"PAUSE"})
                    }else{Some("PSTAT")}
                }else if sent_pause{
                    if !sent_resume{sent_resume=true;token_after_resume=false;Some("RESUME")}else{Some("PSTAT")}
                }else{None};
                if let Some(a)=action {
                    w.send(&format!("{a} {req}\n")).map_err(|e|BatchFailure::after(e.to_string()))?;
                    in_progress_control=true;next_control=now+Duration::from_millis(100);
                }
            }
            let Some(line)=w.poll().map_err(BatchFailure::after)?else{continue};
            let f:Vec<_>=line.split_whitespace().collect();
            if f.len()<2||f[1].parse::<u64>().ok()!=Some(req){return Err(BatchFailure::after("foreign/malformed native response"));}
            match f[0] {
                "C" if f.len()==4=>{
                    let total=f[2].parse::<u64>().map_err(|_|BatchFailure::after("bad prefill count"))?;
                    let cached=f[3].parse::<u64>().map_err(|_|BatchFailure::after("bad cached count"))?;
                    if total!=prompt||cached>total{return Err(BatchFailure::after("inconsistent prefill count"));}
                    if cancel_at.is_none()&&!event(BatchEvent::Prefill{total,cached}){control.cancel();}
                }
                "T" if matches!(f.len(),3|4)=>{
                    if matches!(observed,BatchPhase::Paused|BatchPhase::Offloaded)&&!sent_resume{return Err(BatchFailure::after("token received after observed pause"));}
                    if sent_resume {
                        // Native can resume and emit while its connection
                        // reader is still sending the RESUME acknowledgement.
                        token_after_resume=true;observed=BatchPhase::Running;
                        control.observe(observed);
                    }
                    let token_id=f[2].parse::<i32>().ok().filter(|v|*v>=0).ok_or_else(||BatchFailure::after("invalid token"))?;
                    let logprob=if f.len()==4{
                        Some(f[3].parse::<f64>().ok().filter(|p|p.is_finite()).ok_or_else(||BatchFailure::after("invalid logprob"))?)
                    }else{None};
                    count+=1;if count>u64::from(max_tokens){return Err(BatchFailure::after("native token budget exceeded"));}
                    seen_token=true;
                    if matches!(observed,BatchPhase::Queued|BatchPhase::Running){
                        observed=BatchPhase::Running;control.observe(observed);
                    }
                    if cancel_at.is_none()&&!event(BatchEvent::Token{token_id,logprob}){control.cancel();}
                    next_idle=overall.min(Instant::now()+Duration::from_secs(300));
                }
                "P" if f.len()==3 && in_progress_control=>{
                    in_progress_control=false;
                    match f[2]{
                        "requested"=>observed=if sent_spill{BatchPhase::SpillRequested}else{BatchPhase::PauseRequested},
                        "paused"=>{
                            observed=BatchPhase::Paused;next_idle=overall;
                            // Spill refused (e.g. host/page budget). A manual
                            // request stays resident-paused; an automatic
                            // preemption releases its request for progress.
                            if sent_spill{control.resume_auto_spill();}
                        },
                        "offloaded" if expected.offload()&&sent_spill=>{
                            observed=BatchPhase::Offloaded;next_idle=overall;
                        },
                        "resuming"=>observed=if token_after_resume{BatchPhase::Running}else{BatchPhase::Resuming},
                        "running"=>{observed=BatchPhase::Running;sent_pause=false;sent_resume=false;},
                        "inactive"|"rejected"=>{
                            // Early PAUSE can precede the native plain-decode arm.
                            // Do not report paused; retry only while this same request is active.
                            sent_pause=false;sent_resume=false;observed=BatchPhase::Running;
                        }
                        _=>return Err(BatchFailure::after("unknown pause acknowledgement")),
                    }
                    control.observe(observed);
                    if observed==BatchPhase::Running{next_idle=overall.min(Instant::now()+Duration::from_secs(300));}
                }
                "D"=>{
                    let kind=validate_terminal(&f,req,prompt,count,cancel_at.is_some()).map_err(BatchFailure::after)?;
                    control.native_terminal.store(match kind{TerminalKind::Success=>1,TerminalKind::Cancelled=>2,TerminalKind::Rejected=>3},Ordering::Release);
                    if kind==TerminalKind::Rejected{return Err(BatchFailure::before("native batch generation rejected"));}
                    return Ok(BatchTerminal{line,cancelled:kind==TerminalKind::Cancelled});
                }
                _=>return Err(BatchFailure::after("unexpected native batch response")),
            }
        }
    })();
    match &result{
        Ok(t)=>control.observe(if t.cancelled{BatchPhase::Cancelled}else{BatchPhase::Finished}),
        Err(_)=>control.observe(if (control.desired.load(Ordering::Acquire)==2||external_cancel.is_some_and(|c|c.load(Ordering::Acquire)))&&control.phase()==BatchPhase::Queued{BatchPhase::Cancelled}else{BatchPhase::Failed}),
    }
    result
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::io::{BufRead,BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::thread;
    const HELLO:&str="BATCHINFO LAB_V1 resident=16 segments=8 plain=1 resident_pause=1 offload=0\n";
    // Test-only controlled socket buffer with immediate readback; never
    // rely on a particular OS default, TCP autotuning, or queued byte count.
    #[cfg(windows)]
    fn tiny_socket_buffer(s:&impl std::os::windows::io::AsRawSocket,send:bool){
        #[link(name="Ws2_32")] extern "system" {
            fn setsockopt(s:usize,level:i32,name:i32,value:*const i32,len:i32)->i32;
            fn getsockopt(s:usize,level:i32,name:i32,value:*mut i32,len:*mut i32)->i32;
        }
        let sock=s.as_raw_socket() as usize;let name=if send{0x1001}else{0x1002};let want=4096i32;let mut actual=0i32;let mut len=4i32;
        assert_eq!(unsafe{setsockopt(sock,0xffff,name,&want,4)},0,"set test buffer");
        assert_eq!(unsafe{getsockopt(sock,0xffff,name,&mut actual,&mut len)},0,"read test buffer");assert!((1..=65536).contains(&actual)&&len==4,"buffer {actual} len {len}");
    }
    #[cfg(target_os="linux")]
    fn tiny_socket_buffer(s:&impl std::os::fd::AsRawFd,send:bool){
        extern "C"{fn setsockopt(s:i32,level:i32,name:i32,value:*const i32,len:u32)->i32;fn getsockopt(s:i32,level:i32,name:i32,value:*mut i32,len:*mut u32)->i32;}
        let sock=s.as_raw_fd();let name=if send{7}else{8};let want=4096i32;let mut actual=0i32;let mut len=4u32;
        assert_eq!(unsafe{setsockopt(sock,1,name,&want,4)},0,"set test buffer");
        assert_eq!(unsafe{getsockopt(sock,1,name,&mut actual,&mut len)},0,"read test buffer");assert!((1..=65536).contains(&actual)&&len==4,"buffer {actual} len {len}");
    }
    #[cfg(any(windows,target_os="linux"))]
    #[test]
    fn continuous_wire_nonblocking_fragmented_idle_windows_and_write_deadline(){
        let listener=TcpListener::bind(("127.0.0.1",0)).unwrap();tiny_socket_buffer(&listener,false);listener.set_nonblocking(true).unwrap();let addr=listener.local_addr().unwrap();
        let(done_tx,done_rx)=std::sync::mpsc::channel();
        let server=thread::spawn(move||{
            let until=Instant::now()+Duration::from_secs(2);
            let (mut s,_)=loop{match listener.accept(){Ok(v)=>break v,Err(e) if e.kind()==io::ErrorKind::WouldBlock=>{assert!(Instant::now()<until);thread::sleep(Duration::from_millis(2));},Err(e)=>panic!("{e}")}};
            // Accepted socket nonblocking inheritance differs across OSes.
            s.set_nonblocking(false).unwrap();tiny_socket_buffer(&s,false);s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut r=BufReader::new(s.try_clone().unwrap());let mut line=String::new();r.read_line(&mut line).unwrap();assert_eq!(line.trim(),"BATCHINFO");
            for chunk in HELLO.as_bytes().chunks(19){s.write_all(chunk).unwrap();thread::sleep(Duration::from_millis(100));}
            line.clear();r.read_line(&mut line).unwrap();assert_eq!(line.trim(),"probe");
            thread::sleep(Duration::from_millis(350));s.write_all(b"fragmented ").unwrap();thread::sleep(Duration::from_millis(125));s.write_all(b"response\n").unwrap();
            // Deliberately do NOT consume subsequent bytes; remain connected
            // until the caller has actually measured backpressure/deadline.
            let _=done_rx.recv_timeout(Duration::from_secs(4));
        });
        let socket=TcpStream::connect(addr).unwrap();tiny_socket_buffer(&socket,true);
        let mut wire=Wire::new(socket).unwrap();assert_eq!(wire.hello().unwrap().resident_slots(),16);wire.send("probe\n").unwrap();
        let deadline=Instant::now()+Duration::from_secs(2);let mut polls=0;
        loop{assert!(Instant::now()<deadline);match wire.poll().unwrap(){Some(l)=>{assert_eq!(l,"fragmented response");break},None=>polls+=1}}
        assert!(polls>5);
        // FIRST obtain a real WouldBlock receipt, rather than assume 16MiB
        // will fill a Windows socket. Bound total submitted test data to 2MiB.
        let mut filled=0usize;let fill_until=Instant::now()+Duration::from_secs(1);let chunk=[b'X';8192];
        loop{assert!(filled<2*1024*1024&&Instant::now()<fill_until,"controlled socket never backpressured");match wire.sock.write(&chunk){
            Ok(n)=>{assert!(n>0);filled+=n;},Err(e) if e.kind()==io::ErrorKind::WouldBlock=>break,Err(e) if e.kind()==io::ErrorKind::Interrupted=>{},Err(e)=>panic!("{e}")}}
        let start=Instant::now();let bytes="X".repeat(2*1024*1024);
        let err=wire.send_until(&bytes,start+Duration::from_millis(180)).unwrap_err();
        assert_eq!(err.kind(),io::ErrorKind::TimedOut);assert!(start.elapsed()>=Duration::from_millis(180)&&start.elapsed()<Duration::from_secs(2));
        done_tx.send(()).unwrap();drop(wire);server.join().unwrap();
    }
    const BASE:&str="GEN 71 2 1 9 2 1 2 0\n";
    fn server<F>(fun:F)->(TcpStream,thread::JoinHandle<()>)
    where F:FnOnce(TcpStream)+Send+'static{
        let l=TcpListener::bind(("127.0.0.1",0)).unwrap();
        let a=l.local_addr().unwrap();
        let t=thread::spawn(move||{
            let (s,_)=l.accept().unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
            fun(s);
        });
        (TcpStream::connect(a).unwrap(),t)
    }
    fn line(r:&mut BufReader<TcpStream>)->String{
        let mut out=String::new();r.read_line(&mut out).unwrap();out
    }
    fn begin(s:&mut TcpStream)->BufReader<TcpStream>{
        let mut r=BufReader::new(s.try_clone().unwrap());
        assert_eq!(line(&mut r),"BATCHINFO\n");
        s.write_all(&HELLO.as_bytes()[..17]).unwrap();
        s.write_all(&HELLO.as_bytes()[17..]).unwrap();
        assert_eq!(line(&mut r),"BGEN 2 71 2 1 9 2 1 2 0\n");
        r
    }
    fn caps()->BatchCapabilities{BatchCapabilities::parse(HELLO).unwrap()}
    fn run<F>(s:TcpStream,control:&BatchRequestControl,pause_capable:bool,event:F)->Result<BatchTerminal,BatchFailure>
    where F:FnMut(BatchEvent)->bool{
        run_on_owned_socket(s,caps(),71,BASE,2,2,2,pause_capable,control,None,Duration::from_secs(5),event)
    }
    fn wait_phase(c:&BatchRequestControl,phase:BatchPhase){
        let until=Instant::now()+Duration::from_secs(3);
        while c.phase()!=phase{
            assert!(Instant::now()<until,"phase {:?} never reached {:?}",c.phase(),phase);
            thread::sleep(Duration::from_millis(2));
        }
    }
    #[test]fn continuous_capabilities_strict_and_bound(){
        assert_eq!(caps().resident_slots(),16);
        assert!(!caps().offload());
        assert!(!caps().packed_sampling());
        assert!(BatchCapabilities::parse(&format!("{} packed=1",HELLO.trim())).unwrap().packed_sampling());
        assert!(!BatchCapabilities::parse(&format!("{} packed=0",HELLO.trim())).unwrap().packed_sampling());
        assert!(BatchCapabilities::parse(&HELLO.replace("offload=0","offload=1")).unwrap().offload());
        for bad in ["BATCHINFO OFF","BATCHINFO LAB_V1 resident=17 segments=8 plain=1 resident_pause=1 offload=0",
            "BATCHINFO LAB_V1 resident=1 segments=8 plain=1 resident_pause=1 offload=0",
            "BATCHINFO LAB_V1 resident=16 segments=16 plain=1 resident_pause=1 offload=0",
            "BATCHINFO LAB_V1 resident=16 segments=8 plain=1 resident_pause=1 offload=2",
            "BATCHINFO LAB_V1 resident=16 segments=8 plain=1 resident_pause=1 offload=0 extra"]{
            assert!(BatchCapabilities::parse(bad).is_err(),"{bad}");
        }
        let(s,t)=server(|mut s|{
            let mut r=BufReader::new(s.try_clone().unwrap());assert_eq!(line(&mut r),"BATCHINFO\n");
            s.write_all(HELLO.as_bytes()).unwrap();
        });
        assert_eq!(probe_owned_socket(s).unwrap(),caps());t.join().unwrap();
    }
    #[test]fn continuous_pause_resume_real_socket_ordering(){
        let(s,t)=server(|mut s|{
            let mut r=begin(&mut s);
            s.write_all(b"C 71 2 0\nT 71 4\n").unwrap();
            assert_eq!(line(&mut r),"PAUSE 71\n");
            s.write_all(b"P 71 requested\n").unwrap();
            assert_eq!(line(&mut r),"PSTAT 71\n");
            s.write_all(b"P 71 paused\n").unwrap();
            loop{match line(&mut r).as_str(){
                "PSTAT 71\n"=>s.write_all(b"P 71 paused\n").unwrap(),
                "RESUME 71\n"=>break,
                x=>panic!("unexpected control {x:?}"),
            }}
            // Token can race ahead of its control ack on the same socket.
            s.write_all(b"T 71 5\nP 71 resuming\nD 71 length 2 2 1 2 0 0 0 0 0\n").unwrap();
        });
        let c=Arc::new(BatchRequestControl::default());
        let waiter=c.clone();let ctl=thread::spawn(move||{wait_phase(&waiter,BatchPhase::Paused);waiter.resume();});
        let mut got=Vec::new();
        let out=run(s,&c,true,|e|{if let BatchEvent::Token{token_id,..}=e{got.push(token_id);if got.len()==1{c.pause();}}true}).unwrap();
        assert!(!out.cancelled);assert_eq!(got,[4,5]);assert_eq!(c.phase(),BatchPhase::Finished);
        ctl.join().unwrap();t.join().unwrap();
    }
    #[test]fn continuous_cancel_during_pause_same_socket(){
        let(s,t)=server(|mut s|{
            let mut r=begin(&mut s);s.write_all(b"T 71 4\n").unwrap();
            assert_eq!(line(&mut r),"PAUSE 71\n");
            s.write_all(b"P 71 paused\n").unwrap();
            loop{match line(&mut r).as_str(){
                "PSTAT 71\n"=>s.write_all(b"P 71 paused\n").unwrap(),
                "X 71\n"=>break,
                v=>panic!("{v:?}"),
            }}
            s.write_all(b"D 71 cancel 0 0 0.0 0.0\n").unwrap();
        });
        let c=Arc::new(BatchRequestControl::default());
        let p=c.clone();let ctl=thread::spawn(move||{wait_phase(&p,BatchPhase::Paused);p.cancel();});
        assert!(run(s,&c,true,|e|{if matches!(e,BatchEvent::Token{..}){c.pause();}true}).unwrap().cancelled);
        assert_eq!(c.phase(),BatchPhase::Cancelled);ctl.join().unwrap();t.join().unwrap();
    }
    #[test]fn continuous_old_or_changed_backend_never_generates(){
        for hello in ["BATCHINFO OFF\n","BATCHINFO LAB_V1 resident=8 segments=8 plain=1 resident_pause=1 offload=0\n"]{
            let(s,t)=server(move|mut s|{
                let mut r=BufReader::new(s.try_clone().unwrap());assert_eq!(line(&mut r),"BATCHINFO\n");
                s.write_all(hello.as_bytes()).unwrap();
                assert_eq!(line(&mut r),"");
            });
            let c=BatchRequestControl::default();let err=run(s,&c,true,|_|true).unwrap_err();
            assert!(!err.cleanup_unknown);assert_eq!(c.phase(),BatchPhase::Failed);t.join().unwrap();
        }
    }
    #[test]fn continuous_wrong_req_or_malformed_terminal_unknown_cleanup(){
        for reply in ["T 77 1\n","D 71 error 2 x 0 0\n","D 71 length 2 2 1 2 0 0 bad 0 0\n","T 71 -1\n"]{
            let(s,t)=server(move|mut s|{begin(&mut s);s.write_all(reply.as_bytes()).unwrap();});
            let e=run(s,&BatchRequestControl::default(),true,|_|true).unwrap_err();
            assert!(e.cleanup_unknown,"{reply}");t.join().unwrap();
        }
    }
    #[test]fn continuous_real_error_receipt_is_terminal(){
        let(s,t)=server(|mut s|{begin(&mut s);s.write_all(b"D 71 error 2 0 0 0\n").unwrap();});
        let e=run(s,&BatchRequestControl::default(),true,|_|true).unwrap_err();
        assert!(!e.cleanup_unknown);t.join().unwrap();
    }
    #[test]fn continuous_wrong_token_budget_and_lost_socket(){
        for reply in ["T 71 1\nT 71 2\nT 71 3\n","T 71 1\n"]{
            let(s,t)=server(move|mut s|{begin(&mut s);s.write_all(reply.as_bytes()).unwrap();});
            let e=run(s,&BatchRequestControl::default(),true,|_|true).unwrap_err();
            assert!(e.cleanup_unknown);t.join().unwrap();
        }
    }
    #[test]fn continuous_no_fake_paused_or_generation_replay(){
        let(s,t)=server(|mut s|{
            let mut r=begin(&mut s);s.write_all(b"T 71 4\n").unwrap();
            assert_eq!(line(&mut r),"PAUSE 71\n");
            s.write_all(b"P 71 paused\nT 71 5\n").unwrap(); // impossible token without RESUME
        });
        let c=BatchRequestControl::default();let e=run(s,&c,true,|_|{c.pause();true}).unwrap_err();
        assert!(e.cleanup_unknown);assert_eq!(c.phase(),BatchPhase::Failed);t.join().unwrap();
    }
    #[test]fn continuous_auto_spill_refusal_releases_resident_pause(){
        let(s,t)=server(|mut s|{
            let mut r=BufReader::new(s.try_clone().unwrap());assert_eq!(line(&mut r),"BATCHINFO\n");
            s.write_all(HELLO.replace("offload=0","offload=1").as_bytes()).unwrap();
            assert_eq!(line(&mut r),"BGEN 2 71 2 1 9 2 1 2 0\n");
            s.write_all(b"T 71 4\n").unwrap();
            assert_eq!(line(&mut r),"SPILLPAUSE 71\n");
            s.write_all(b"P 71 paused\n").unwrap(); // actual native memory refusal
            assert_eq!(line(&mut r),"RESUME 71\n");
            s.write_all(b"P 71 resuming\nT 71 5\nD 71 length 2 2 1 2 0 0 0 0 0\n").unwrap();
        });
        let c=BatchRequestControl::default();
        let cap=BatchCapabilities::parse(&HELLO.replace("offload=0","offload=1")).unwrap();
        let mut count=0;
        let r=run_on_owned_socket(s,cap,71,BASE,2,2,2,true,&c,None,Duration::from_secs(5),|e|{
            if matches!(e,BatchEvent::Token{..}){count+=1;if count==1{assert!(c.try_auto_spill());}}
            true
        }).unwrap();
        assert_eq!(count,2);assert!(!r.cancelled);assert_eq!(c.phase(),BatchPhase::Finished);t.join().unwrap();
    }
    #[test]fn continuous_invalid_base_and_control_reuse(){
        assert!(bgen_line("GEN 72 2\n",71,0).is_err());
        assert!(bgen_line("GEN 71\nX 72\n",71,0).is_err());
        assert!(bgen_line(BASE,71,3).is_err());
        let c=BatchRequestControl::default();c.begin().unwrap();assert!(c.begin().is_err());
        c.cancel();c.resume();assert_eq!(c.desired.load(Ordering::Acquire),2);
    }
    #[test]fn continuous_oversized_line_never_plain_fallback(){
        let(s,t)=server(|mut s|{
            begin(&mut s);let _=s.write_all(&vec![b'X';MAX_RESPONSE+1]);
        });
        let e=run(s,&BatchRequestControl::default(),true,|_|true).unwrap_err();assert!(e.cleanup_unknown);t.join().unwrap();
    }
}
