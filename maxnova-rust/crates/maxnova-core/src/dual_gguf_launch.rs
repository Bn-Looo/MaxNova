//! Private ABI2 OV59 native route. Exact compiled artifacts, not generic CUDA
//! capability. Until real hardware qualification the production path is locked
//! at compile time; neither HTTP/profile fields nor environment can bypass it.
use anyhow::{ensure,Context,Result};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::{BTreeMap,BTreeSet,VecDeque},fs::{self,File,OpenOptions},io::Read,path::{Component,Path,PathBuf},process::Command,sync::{Arc,atomic::{AtomicBool,Ordering}},time::Duration};
use crate::{dual_gguf_stdio::{DualDone,DualReady,StdioSession,Receipt,NORMAL_MIB},engine_mgr::GenRequest,telemetry::EgpuTelemetry};

pub(crate) const DUAL_REAL_HARDWARE_QUALIFIED:bool=false;
/// Exact SHA-256 of the KL-12/12 + ABBA qualified installed Wire3 dual-GGUF pair.
pub(crate) const INSTALLED_WIRE3_EXE_SHA256:&str="601d7a5e201d98448f74fc89ce47c1274a9a87cfd7c346c9e7fcb90e3e472a56";
pub(crate) const INSTALLED_WIRE3_DLL_SHA256:&str="94b9a318cfc0dfad78fa979300afb0f38a33a7a905887d1f094ee0844a21a91f";
#[allow(dead_code)]
pub(crate) const HARD_FLOOR_MIB:u32=1024;
#[allow(dead_code)]
pub(crate) const LAUNCH_RESERVE_MIB:u32=NORMAL_MIB;
pub(crate) const REQUIRED_CUDA_13_DLLS:[&str;3]=["cudart64_13.dll","cublas64_13.dll","cublasLt64_13.dll"];

#[derive(Debug,Clone,PartialEq,Eq,serde::Serialize)]
pub(crate) struct DualRuntimePreflight{
    pub runtime_dir:String,
    pub wire3_exe_present:bool,
    pub abi2_exe_present:bool,
    pub cuda_tail_dll_present:bool,
    pub missing_cuda_dlls:Vec<String>,
    pub all_dlls_present:bool,
}

/// Inspect a candidate runtime directory without launching any GPU process.
/// Verifies both the CUDA tail DLL and the CUDA 13 runtime DLL triplet that
/// `c.env_clear()` + restricted `PATH` requires.
pub(crate) fn inspect_runtime_dir(dir:&Path)->DualRuntimePreflight{
    let is_plain_file=|name:&str|->bool{
        let p=dir.join(name);
        fs::symlink_metadata(&p).is_ok_and(|m|plain(&m,false).is_ok()&&m.len()>0)
    };
    let wire3_exe_present=is_plain_file("mte-hip-engine-wire3.exe");
    let abi2_exe_present=is_plain_file("mte-hip-engine.exe");
    let cuda_tail_dll_present=is_plain_file("mte_cuda_tail.dll");
    let missing_cuda_dlls=REQUIRED_CUDA_13_DLLS.iter()
        .filter(|name|!is_plain_file(name))
        .map(|s|(*s).to_string())
        .collect::<Vec<_>>();
    let all_dlls_present=cuda_tail_dll_present&&missing_cuda_dlls.is_empty();
    DualRuntimePreflight{
        runtime_dir:dir.display().to_string(),
        wire3_exe_present,
        abi2_exe_present,
        cuda_tail_dll_present,
        missing_cuda_dlls,
        all_dlls_present,
    }
}

#[allow(dead_code)]
#[derive(Debug,Clone,PartialEq,Eq,serde::Serialize)]
#[serde(tag="kind",rename_all="snake_case")]
pub(crate) enum DualLatchReason{
    GpuDisconnected,
    TelemetryLost,
    VramBelowHardFloor{observed_mib:u32,floor_mib:u32},
    DeviceIdentityChanged{expected_uuid:String,observed_uuid:String},
    AmdIgpuMissing,
}

/// Recoverable stop-latch for live dual-GPU workers.
/// NEVER automatically retries after a hardware/telemetry/VRAM fault;
/// keeps recoverable metadata so the user explicitly decides next steps.
#[allow(dead_code)]
#[derive(Debug,Clone,PartialEq,Eq,serde::Serialize)]
pub(crate) struct DualStopLatch{
    pub latched:bool,
    pub recoverable:bool,
    pub auto_retry_allowed:bool,
    pub reason:Option<DualLatchReason>,
    pub message_zh:String,
}

#[allow(dead_code)]
impl DualStopLatch{
    pub(crate) fn healthy()->Self{
        Self{latched:false,recoverable:true,auto_retry_allowed:false,reason:None,message_zh:"双卡状态正常".into()}
    }
    fn tripped(reason:DualLatchReason,message_zh:impl Into<String>)->Self{
        Self{latched:true,recoverable:true,auto_retry_allowed:false,reason:Some(reason),message_zh:message_zh.into()}
    }
}

/// Evaluate live health of an active dual-GPU session. Any disconnect,
/// telemetry loss, UUID drift, missing AMD iGPU, or VRAM drop below the
/// 1024 MiB hard floor immediately latches into a recoverable stopped state.
#[allow(dead_code)]
pub(crate) fn evaluate_dual_health(eg:&EgpuTelemetry,amd_present:bool,expected_uuid:&str)->DualStopLatch{
    if !amd_present{
        return DualStopLatch::tripped(
            DualLatchReason::AmdIgpuMissing,
            "未检测到 AMD 核显在线，已触发安全停机锁存；请恢复核显设备后由用户手动决定是否重启",
        );
    }
    if !eg.present{
        return DualStopLatch::tripped(
            DualLatchReason::GpuDisconnected,
            "独显/显卡坞已断开，已触发安全停机锁存；不会自动盲目重试，请重新连接后由用户确认",
        );
    }
    if !eg.telemetry_ok{
        return DualStopLatch::tripped(
            DualLatchReason::TelemetryLost,
            "独显遥测已丢失，无法继续验证显存保护线，已触发安全停机锁存；请检查驱动状态后由用户决定下一步",
        );
    }
    if !expected_uuid.is_empty()&&eg.uuid!=expected_uuid{
        return DualStopLatch::tripped(
            DualLatchReason::DeviceIdentityChanged{expected_uuid:expected_uuid.to_string(),observed_uuid:eg.uuid.clone()},
            format!("独显设备 UUID 发生变化（期望 {expected_uuid}，实际 {}），已触发安全停机锁存",eg.uuid),
        );
    }
    match eg.vram_free_mib{
        Some(free) if free<HARD_FLOOR_MIB=>DualStopLatch::tripped(
            DualLatchReason::VramBelowHardFloor{observed_mib:free,floor_mib:HARD_FLOOR_MIB},
            format!("独显空闲显存跌至 {free} MiB，低于硬保护线 {HARD_FLOOR_MIB} MiB，已安全停机锁存；请释放显存后手动决定下一步"),
        ),
        None=>DualStopLatch::tripped(
            DualLatchReason::TelemetryLost,
            "独显空闲显存读数缺失，已触发安全停机锁存",
        ),
        Some(_)=>DualStopLatch::healthy(),
    }
}

#[allow(dead_code)]
#[derive(Debug,Clone,serde::Serialize)]
pub(crate) struct DualHardwarePreflightReport{
    pub amd_present:bool,
    pub amd_luid:Option<String>,
    pub dgpu_present:bool,
    pub dgpu_uuid:String,
    pub dgpu_free_mib:Option<u32>,
    pub launch_reserve_mib:u32,
    pub hard_floor_mib:u32,
    pub runtime:DualRuntimePreflight,
    pub hardware_qualified:bool,
    pub ready_for_launch:bool,
    pub issues_zh:Vec<String>,
}

/// Complete pre-launch check covering AMD+NVIDIA coexistence, UUID/LUID binding,
/// VRAM launch line (1536 MiB) / hard floor (1024 MiB), and CUDA 13 DLL triplet.
#[allow(dead_code)]
pub(crate) fn check_dual_hardware_preflight(
    runtime_dir:&Path,
    eg:&EgpuTelemetry,
    amd_present:bool,
    amd_luid:Option<&str>,
    requested_reserve_mib:u32,
)->DualHardwarePreflightReport{
    let reserve=requested_reserve_mib.max(LAUNCH_RESERVE_MIB);
    let runtime=inspect_runtime_dir(runtime_dir);
    let mut issues=Vec::new();
    if !amd_present{
        issues.push("未检测到在线 AMD 核显（双卡协同需要 AMD 核显 + NVIDIA 独显同时在线）".into());
    }
    if !eg.present{
        issues.push("未检测到在线 NVIDIA 独显/显卡坞".into());
    }else if !eg.telemetry_ok||!validate_uuid(&eg.uuid){
        issues.push("独显遥测不可用或 UUID 无效".into());
    }else if eg.compute_capability!="12.0"{
        issues.push(format!("独显计算能力 {} 未在 sm_120 (RTX 50 系) 验证清单内",eg.compute_capability));
    }
    match eg.vram_free_mib{
        Some(free) if free<HARD_FLOOR_MIB=>issues.push(format!("独显空闲显存 {free} MiB 低于硬保护线 {HARD_FLOOR_MIB} MiB")),
        Some(free) if free<reserve=>issues.push(format!("独显空闲显存 {free} MiB 低于启动保护线 {reserve} MiB")),
        None if eg.present=>issues.push("无法读取独显空闲显存".into()),
        _=>{}
    }
    if !runtime.cuda_tail_dll_present{
        issues.push("运行目录缺少 mte_cuda_tail.dll".into());
    }
    if !runtime.missing_cuda_dlls.is_empty(){
        issues.push(format!("运行目录缺少 CUDA 13 运行库：{}",runtime.missing_cuda_dlls.join(", ")));
    }
    if !runtime.wire3_exe_present&&!runtime.abi2_exe_present{
        issues.push("运行目录缺少 mte-hip-engine-wire3.exe / mte-hip-engine.exe".into());
    }
    if !DUAL_REAL_HARDWARE_QUALIFIED{
        issues.push("双卡 GGUF 真机资格门仍为 HOLD（须先通过真机验证脚本验收）".into());
    }
    let ready=issues.is_empty();
    DualHardwarePreflightReport{
        amd_present,
        amd_luid:amd_luid.map(str::to_string),
        dgpu_present:eg.present,
        dgpu_uuid:eg.uuid.clone(),
        dgpu_free_mib:eg.vram_free_mib,
        launch_reserve_mib:reserve,
        hard_floor_mib:HARD_FLOOR_MIB,
        runtime,
        hardware_qualified:DUAL_REAL_HARDWARE_QUALIFIED,
        ready_for_launch:ready,
        issues_zh:issues,
    }
}

#[path="dual_gguf_v3_launch.rs"] pub(crate) mod wire3;
const EXE_SHA:&str="e523a15adf9f49b615957ff81a3a4af5a6f1696984707131cda883dde944ae0f";
const DLL_SHA:&str="e68c5ed3414011d47e7efae00905b01dd99b4dae8b54c7dbbb9bd1ab3472b117";
const RUNTIME_SHA:&str="c7bcd6986cef78f2468e5bdfd7a7c050b169c3559ea90e793c2ad98f670ff5e9";
const RECEIPT:&str="runtime-staged-receipt.json";
const EXE_BYTES:u64=10_230_784;
const DLL_BYTES:u64=5_278_208;
const RUNTIME_COUNT:usize=261;
const RUNTIME_BYTES:u64=746_032_876;
const MAX_MANIFEST:u64=1<<20;
const EOS:[i32;2]=[248044,248046];

#[derive(Deserialize)]
struct Entry{path:String,bytes:u64,sha256:String}
#[derive(Deserialize)]
struct RuntimeManifest{status:String,gpu_executed:bool,model_loaded:bool,driver_approved:bool,files:Vec<Entry>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelManifest{schema:String,backend_exe_sha256:String,runtime_manifest_sha256:String,first_shard:String,files:Vec<Entry>}

fn checked_sha(s:&str)->bool{s.len()==64&&s.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))}
fn plain(m:&fs::Metadata,dir:bool)->Result<()>{
    ensure!(!m.file_type().is_symlink()&&if dir{m.is_dir()}else{m.is_file()},"unexpected type/link in private dual path");
    #[cfg(windows)]{use std::os::windows::fs::MetadataExt;ensure!(m.file_attributes()&0x400==0,"dual path reparse point");}
    Ok(())
}
fn clean_absolute(path:&Path)->Result<()> {
    ensure!(path.is_absolute(),"dual paths must be absolute");
    for c in path.components(){ensure!(!matches!(c,Component::ParentDir|Component::CurDir),"relative traversal in dual path");
        #[cfg(windows)]if let Component::Prefix(p)=c {use std::path::Prefix;ensure!(matches!(p.kind(),Prefix::Disk(_)|Prefix::VerbatimDisk(_)),"dual path must be local drive");}}
    Ok(())
}
fn relative(p:&str)->Result<PathBuf>{
    ensure!(!p.is_empty()&&p.len()<512&&p.is_ascii()&&!p.contains(['\\',':'])&&!p.split('/').any(|c|c.is_empty()||c=="."||c==".."||c.ends_with(['.',' '])) ,"invalid relative runtime/model manifest path");
    let p=PathBuf::from(p);ensure!(p.components().all(|c|matches!(c,Component::Normal(_))),"unsafe relative path");Ok(p)
}
#[derive(Default)]
struct Leases{dirs:BTreeMap<PathBuf,File>,files:Vec<File>}
impl Leases{
    fn dirs(&mut self,path:&Path)->Result<PathBuf>{
        clean_absolute(path)?;
        // Walk actual whole ancestor paths, not isolated Prefix/RootDir
        // components pushed onto a new PathBuf. A Windows verbatim prefix
        // (\\?\C:) alone can have an implicit root but is a volume/device
        // spelling, NOT the directory \\?\C:\. Never open a bare prefix.
        let chain=path.ancestors().collect::<Vec<_>>();
        let mut actual=0usize;
        for p in chain.into_iter().rev(){
            if !p.is_absolute()||!p.components().any(|c|matches!(c,Component::RootDir)){continue;}
            actual+=1;
            if self.dirs.contains_key(p){continue;}
            let before=fs::symlink_metadata(p).with_context(||format!("dual ancestor metadata: {}",p.display()))?;
            plain(&before,true).with_context(||format!("dual ancestor type: {}",p.display()))?;
            let mut o=OpenOptions::new();o.read(true);
            #[cfg(windows)]{
                use std::os::windows::fs::OpenOptionsExt;
                // FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES denies delete/rename
                // on Windows NTFS while held (0x80 alone does not participate in sharing checks).
                o.access_mode(0x81).custom_flags(0x02000000|0x00200000).share_mode(1|2);
            }
            #[cfg(target_os="linux")]{use std::os::unix::fs::OpenOptionsExt;o.custom_flags(0x10000|0x20000|0x80000);}
            let f=o.open(p).with_context(||format!("dual ancestor open: {}",p.display()))?;
            let after=f.metadata().with_context(||format!("dual ancestor handle metadata: {}",p.display()))?;
            plain(&after,true).with_context(||format!("dual ancestor handle type: {}",p.display()))?;
            #[cfg(unix)]{use std::os::unix::fs::MetadataExt;ensure!(before.dev()==after.dev()&&before.ino()==after.ino(),"dual ancestor identity changed");}
            self.dirs.insert(p.to_owned(),f);
        }
        ensure!(actual>0,"dual path has no explicit directory root");
        path.canonicalize().with_context(||format!("dual canonical directory: {}",path.display()))
    }
    fn file(&mut self,p:&Path,require_single_link:bool)->Result<File>{
        self.dirs(p.parent().context("missing file parent")?)?;
        let before=fs::symlink_metadata(p).with_context(||format!("dual file metadata: {}",p.display()))?;plain(&before,false)?;
        let mut o=OpenOptions::new();o.read(true);
        #[cfg(windows)]{use std::os::windows::fs::OpenOptionsExt;o.custom_flags(0x00200000).share_mode(1);}
        #[cfg(target_os="linux")]{use std::os::unix::fs::OpenOptionsExt;o.custom_flags(0x20000|0x80000);}
        let f=o.open(p).with_context(||format!("dual file open: {}",p.display()))?;let m=f.metadata().with_context(||format!("dual file handle metadata: {}",p.display()))?;plain(&m,false)?;ensure!(m.len()==before.len(),"changed file length");
        #[cfg(unix)]{use std::os::unix::fs::MetadataExt;ensure!(m.dev()==before.dev()&&m.ino()==before.ino(),"changed file identity");if require_single_link{ensure!(m.nlink()==1,"runtime file hardlink refused");}}
        #[cfg(windows)]{use std::os::windows::io::AsRawHandle;use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION,GetFileInformationByHandle};let mut info:BY_HANDLE_FILE_INFORMATION=unsafe{std::mem::zeroed()};ensure!(unsafe{GetFileInformationByHandle(f.as_raw_handle() as _,&mut info)}!=0&&info.dwFileAttributes&0x400==0,"cannot attest Windows file identity");if require_single_link{ensure!(info.nNumberOfLinks==1,"runtime file hardlink refused");}}
        Ok(f)
    }
    fn manifest(&mut self,p:&Path,sha:&str)->Result<Vec<u8>>{
        ensure!(checked_sha(sha),"manifest requires canonical SHA256");let mut f=self.file(p,true)?;ensure!(f.metadata()?.len()<=MAX_MANIFEST,"manifest size limit");
        let mut b=Vec::new();(&mut f).take(MAX_MANIFEST+1).read_to_end(&mut b)?;ensure!(b.len() as u64<=MAX_MANIFEST&&hex::encode(Sha256::digest(&b))==sha,"manifest SHA256 mismatch");self.files.push(f);Ok(b)
    }
    fn verify_entry(&mut self,p:&Path,e:&Entry,cap:u64,require_single_link:bool,abort:&AtomicBool)->Result<()> {
        ensure!(e.bytes>0&&e.bytes<=cap&&checked_sha(&e.sha256),"invalid file manifest entry");let mut f=self.file(p,require_single_link)?;ensure!(f.metadata()?.len()==e.bytes,"file size mismatch: {}",p.display());
        let mut h=Sha256::new();let mut b=[0u8;128<<10];let mut total=0u64;loop{ensure!(!abort.load(Ordering::Acquire),"dual verification cancelled");let n=f.read(&mut b)?;if n==0{break;}total=total.checked_add(n as u64).context("file size overflow")?;ensure!(total<=e.bytes,"file grew");h.update(&b[..n]);}ensure!(total==e.bytes&&hex::encode(h.finalize())==e.sha256,"file SHA256 mismatch: {}",p.display());self.files.push(f);Ok(())
    }
}
fn check_tree(root:&Path,expected:&BTreeSet<PathBuf>,mut leases:Option<&mut Leases>)->Result<()> {
    let mut pending=vec![PathBuf::new()];let mut seen=BTreeSet::new();let mut dirs=0usize;
    while let Some(d)=pending.pop(){dirs+=1;ensure!(dirs<=1024,"runtime directory budget");if let Some(l)=leases.as_deref_mut(){l.dirs(&root.join(&d))?;}else{plain(&fs::symlink_metadata(root.join(&d))?,true)?;}
        for ent in fs::read_dir(root.join(&d))?{let ent=ent?;let rel=d.join(ent.file_name());let m=fs::symlink_metadata(ent.path())?;
            if m.is_dir(){plain(&m,true)?;ensure!(expected.iter().any(|p|p.starts_with(&rel)&&p!=&rel),"unlisted runtime directory");pending.push(rel);}
            else{plain(&m,false)?;ensure!(expected.contains(&rel)&&seen.insert(rel),"unlisted or duplicate runtime file");}}
    }
    ensure!(&seen==expected,"runtime bundle missing files");Ok(())
}
fn verify_runtime(root:&Path,entries:&[Entry],count:usize,bytes:u64,leases:&mut Leases,abort:&AtomicBool)->Result<()> {
    ensure!(entries.len()==count&&entries.len()<=1024,"runtime receipt file count mismatch");let mut total=0u64;let mut expected=BTreeSet::from([PathBuf::from(RECEIPT)]);let mut folded=BTreeSet::from([RECEIPT.to_owned()]);
    for e in entries{let p=relative(&e.path)?;ensure!(folded.insert(e.path.to_ascii_lowercase())&&expected.insert(p.clone()),"duplicate runtime filename including case aliases");total=total.checked_add(e.bytes).context("runtime total overflow")?;leases.verify_entry(&root.join(p),e,1<<30,true,abort)?;}
    ensure!(total==bytes,"runtime bundle byte total differs");check_tree(root,&expected,Some(leases))
}
fn exact_model_entries(model:&Path,m:&ModelManifest)->Result<[PathBuf;2]> {
    ensure!(m.schema=="maxnova-ov59-dual-model/1"&&m.backend_exe_sha256==EXE_SHA&&m.runtime_manifest_sha256==RUNTIME_SHA&&m.files.len()==2,"unqualified model manifest identity");
    let name=model.file_name().and_then(|s|s.to_str()).context("model name encoding")?;let suffix="-00001-of-00002.gguf";let head=name.strip_suffix(suffix).filter(|s|!s.is_empty()).context("strict OV59 requires exact lowercase two-shard first filename")?;
    let names=[name.to_owned(),format!("{head}-00002-of-00002.gguf")];ensure!(m.first_shard==names[0]&&m.files.iter().zip(&names).all(|(e,n)|&e.path==n),"model manifest must exactly match both native shard names/order");
    let parent=model.parent().context("missing model directory")?;Ok([parent.join(relative(&names[0])?),parent.join(relative(&names[1])?)])
}
fn validate_uuid(uuid:&str)->bool{uuid.len()==40&&uuid.starts_with("GPU-")&&uuid.bytes().enumerate().skip(4).all(|(i,b)|if matches!(i,12|17|22|27){b==b'-'}else{b.is_ascii_digit()||(b'a'..=b'f').contains(&b)})}
fn device_ok(eg:&EgpuTelemetry,uuid:&str,reserve:u32)->Result<()> {
    ensure!(validate_uuid(uuid)&&eg.present&&eg.telemetry_ok&&eg.uuid==uuid&&eg.compute_capability=="12.0"&&eg.vram_free_mib.is_some_and(|v|v>=2048&&v>reserve.max(NORMAL_MIB)),"physical CUDA identity or reserve not confirmed");Ok(())
}
fn read_absolute_env(k:&str)->Result<PathBuf>{let p=PathBuf::from(std::env::var_os(k).with_context(||format!("missing {k}"))?);clean_absolute(&p)?;Ok(p)}

pub(crate) struct DualLaunchPlan{runtime:PathBuf,repo:PathBuf,model:PathBuf,uuid:String,model_digest:String,expected_runtime:BTreeSet<PathBuf>,_leases:Leases}
impl DualLaunchPlan{
    pub(crate) fn prepare(repo:&Path,model:&Path,expected_uuid:&str,abort:&AtomicBool)->Result<Self>{
        ensure!(DUAL_REAL_HARDWARE_QUALIFIED,"双卡真实硬件资格未通过：AC/driver/质量实测仍为 HOLD；任何环境变量或API不得绕过");
        ensure!(cfg!(windows)&&std::env::var("MAXNOVA_ENABLE_PRIVATE_DUAL_GGUF").as_deref()==Ok("1"),"未显式授权本机 ABI2 双卡实验");
        let uuid=std::env::var("MAXNOVA_PRIVATE_DUAL_UUID")?;ensure!(validate_uuid(&uuid)&&uuid==expected_uuid,"双卡实际设备UUID未获精确授权");
        let mut leases=Leases::default();let canonical_repo=leases.dirs(repo)?;
        let asked=read_absolute_env("MAXNOVA_PRIVATE_DUAL_ROOT")?;let runtime=leases.dirs(&asked)?;ensure!(runtime.starts_with(&canonical_repo)&&runtime!=canonical_repo,"runtime必须在授权独立候选目录内");
        let bytes=leases.manifest(&runtime.join(RECEIPT),RUNTIME_SHA)?;let m:RuntimeManifest=serde_json::from_slice(&bytes)?;
        ensure!(m.status=="compiled_staged_never_run"&&!m.gpu_executed&&!m.model_loaded&&!m.driver_approved,"不匹配的真实编译收据");
        for (p,n,h) in [("mte-hip-engine.exe",EXE_BYTES,EXE_SHA),("mte_cuda_tail.dll",DLL_BYTES,DLL_SHA)]{ensure!(m.files.iter().any(|e|e.path==p&&e.bytes==n&&e.sha256==h),"ABI2 artifact pair mismatch");}
        verify_runtime(&runtime,&m.files,RUNTIME_COUNT,RUNTIME_BYTES,&mut leases,abort)?;
        let mp=read_absolute_env("MAXNOVA_PRIVATE_DUAL_MODEL_MANIFEST")?;let model_sha=std::env::var("MAXNOVA_PRIVATE_DUAL_MODEL_MANIFEST_SHA256")?;
        let p=leases.dirs(mp.parent().context("manifest parent")?)?;ensure!(p.starts_with(&canonical_repo),"model receipt must belong to this candidate");
        let mm:ModelManifest=serde_json::from_slice(&leases.manifest(&mp,&model_sha)?)?;
        let paths=exact_model_entries(model,&mm)?;let mut total=0u64;
        for (f,e) in paths.iter().zip(&mm.files){total=total.checked_add(e.bytes).context("model total overflow")?;ensure!(total<=128u64<<30,"model identity byte cap");leases.verify_entry(f,e,64u64<<30,false,abort)?;}
        let model=paths[0].canonicalize()?;let text=model.to_str().context("native model path encoding")?;ensure!(text.is_ascii(),"OV59 uses ANSI model IO; this path is not qualified");
        crate::models::validate_launch_model(&model)?;let meta=crate::models::peek_gguf_meta(&model);ensure!(meta.arch=="qwen4exp"&&meta.embd==2048&&matches!(meta.layers,40|41)&&meta.experts==256,"native OV59 model shape not qualified");
        ensure!(!abort.load(Ordering::Acquire),"dual verification cancelled");
        let mut expected_runtime=BTreeSet::from([PathBuf::from(RECEIPT)]);for e in &m.files{expected_runtime.insert(relative(&e.path)?);}
        Ok(Self{runtime,repo:canonical_repo,model,uuid,model_digest:model_sha,expected_runtime,_leases:leases})
    }
    pub(crate) fn exe(&self)->PathBuf{self.runtime.join("mte-hip-engine.exe")}
    fn command(&self,ctx:u32,chunk:u32,reserve:u32,eg:&EgpuTelemetry)->Result<Command>{
        ensure!(DUAL_REAL_HARDWARE_QUALIFIED,"native dual hardware qualification HOLD");device_ok(eg,&self.uuid,reserve)?;check_tree(&self.runtime,&self.expected_runtime,None)?;
        ensure!((2048..=65536).contains(&ctx)&&(1..=2048).contains(&chunk)&&chunk<=ctx&&ctx<=crate::models::model_context_ceiling(&self.model),"strict OV59 context/chunk not qualified");
        #[allow(unused_mut)] let mut dirs=vec![self.runtime.clone()];let mut c=Command::new(self.exe());c.env_clear();
        #[cfg(windows)]{use std::os::windows::process::CommandExt;#[link(name="kernel32")]extern "system"{fn GetSystemDirectoryW(p:*mut u16,n:u32)->u32;}let mut b=[0u16;32768];let n=unsafe{GetSystemDirectoryW(b.as_mut_ptr(),b.len() as u32)};ensure!(n>0&&(n as usize)<b.len(),"Windows System32 unavailable");let sys=PathBuf::from(String::from_utf16(&b[..n as usize])?);c.env("SystemRoot",sys.parent().context("Windows root unavailable")?).creation_flags(0x08000000);dirs.push(sys);}
        // A new scratch directory only after explicit qualification. No old
        // cache directory ever passed; do not recursively erase unknown files.
        let scratch=self.repo.join(format!("strict-dual-tmp-{}",uuid::Uuid::new_v4().simple()));fs::create_dir(&scratch)?;
        c.current_dir(&self.runtime).env("PATH",std::env::join_paths(dirs)?).env("HIP_VISIBLE_DEVICES","0").env("CUDA_VISIBLE_DEVICES",&self.uuid).env("TEMP",&scratch).env("TMP",&scratch)
          .args(["--v6-dual-strict","--model"]).arg(&self.model).args(["--max-ctx",&ctx.to_string(),"--prefill-chunk",&chunk.to_string(),"--serve-stdio","--dual-gguf","--cuda-vram-reserve-mib",&reserve.max(NORMAL_MIB).to_string(),"--no-spec","--no-graph","--no-kv-l0-reuse","--kv-l1-mib","0","--kv-disk-cache-mib","0","--v6-expected-cuda-uuid",&self.uuid]);Ok(c)
    }
}

// Explicit greedy only. No unused sampling knobs or EOS semantics accepted.
pub(crate) fn validate_request(req:&GenRequest,ctx:u32)->Result<()> {
    ensure!(!req.prompt_ids.is_empty()&&req.prompt_ids.iter().all(|&i|(0..248320).contains(&i)),"strict native token range");
    ensure!(req.max_tokens>0&&req.max_tokens<=4096&&req.prompt_ids.len().checked_add(req.max_tokens as usize+16).is_some_and(|n|n<=ctx as usize),"strict native context/output budget");
    let eos=req.eos_ids.iter().copied().collect::<BTreeSet<_>>();ensure!(eos==BTreeSet::from(EOS),"native EOS fixed; ignore_eos/other EOS unsupported");
    ensure!(req.temperature.is_none_or(|x|x==0.)&&req.repetition_penalty.is_none_or(|x|x==1.)&&req.presence_penalty.is_none_or(|x|x==0.)&&req.frequency_penalty.is_none_or(|x|x==0.)&&req.relaxed_drafting.is_none_or(|x|x==0.)&&req.script_filter.as_deref().is_none_or(|x|x=="off"),"strict dual native worker only supports exact greedy no penalties; no silent downgrade");
    ensure!(req.native_json.is_none()&&!req.enable_thinking&&req.vimg_frames.is_empty()&&req.mrope_grids.is_empty(),"strict dual text-only non-thinking request");Ok(())
}

pub(crate) struct DualResult{pub receipt:Receipt,pub proof:DualDone,pub finish:&'static str}
pub(crate) struct StrictDualWorker{
    pub model:PathBuf,pub max_ctx:u32,pub chunk:u32,pub device_uuid:String,pub reserve:u32,
    ready:DualReady,proof:Mutex<Option<DualDone>>,session:Mutex<StdioSession>,flag:Arc<AtomicBool>,stderr:Arc<Mutex<VecDeque<String>>>,plan:Arc<DualLaunchPlan>,quarantined:AtomicBool,
}
impl StrictDualWorker{
    pub(crate) fn start(plan:DualLaunchPlan,model:PathBuf,ctx:u32,chunk:u32,reserve:u32,abort:&AtomicBool)->Result<Self> {
        // Query fresh selected physical device immediately before spawning, not
        // a cached UI counter. The compiled native child independently checks
        // gfx1151, physical CUDA UUID, VRAM reserve and exact model geometry.
        let plan=Arc::new(plan);let eg=crate::telemetry::query_egpu_nvidia_smi();let cmd=plan.command(ctx,chunk,reserve,&eg)?;
        let mut session=match StdioSession::start_v6(cmd,ctx,&plan.uuid,reserve,Duration::from_secs(180),Some(abort)){Ok(v)=>v,Err(e)=>{if e.downcast_ref::<crate::job::CleanupUnverified>().is_some(){std::mem::forget(plan.clone());}return Err(e);}};
        let checked=(||->Result<DualReady>{let ready=session.dual_ready.clone().context("strict worker absent native READY receipt")?;ensure!(!abort.load(Ordering::Acquire),"dual startup cancelled after receipt");check_tree(&plan.runtime,&plan.expected_runtime,None)?;let sample=crate::telemetry::query_egpu_nvidia_smi();ensure!(sample.present&&sample.telemetry_ok&&sample.uuid==plan.uuid&&sample.compute_capability=="12.0"&&sample.vram_free_mib.is_some_and(|v|v>=reserve.max(NORMAL_MIB)),"post-start same CUDA identity/reserve readback failed");Ok(ready)})();
        let ready=match checked{Ok(v)=>v,Err(e)=>{if let Err(clean)=session.stop(){std::mem::forget(plan.clone());return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("post-start verification {e:#}; cleanup {clean:#}"))))}return Err(e)}};
        Ok(Self{model,max_ctx:ctx,chunk,device_uuid:plan.uuid.clone(),reserve:reserve.max(NORMAL_MIB),ready,proof:Mutex::new(None),flag:session.reader_alive.clone(),stderr:session.stderr.clone(),session:Mutex::new(session),plan,quarantined:AtomicBool::new(false)})
    }
    pub(crate) fn alive(&self)->bool{self.flag.load(Ordering::Acquire)&&self.session.try_lock().map(|mut s|s.alive()).unwrap_or(true)}
    pub(crate) fn stop_checked(&self)->Result<()>{let result=self.session.lock().stop();if result.is_err()&&!self.quarantined.swap(true,Ordering::AcqRel){std::mem::forget(self.plan.clone());}result}
    pub(crate) fn stderr_snapshot(&self,n:usize)->Vec<String>{let s=self.stderr.lock();s.iter().skip(s.len().saturating_sub(n)).cloned().collect()}
    pub(crate) fn qualified_receipt(&self)->bool{self.alive()&&self.proof.lock().is_some()}
    pub(crate) fn status(&self)->Value{let d=self.proof.lock().clone();json!({"abi":2,"native_ready":self.alive(),"native_terminal_verified":self.alive()&&d.is_some(),"physical_cuda_uuid":self.ready.uuid,"split_layer":self.ready.split,"tail_layers":self.ready.tail,"ready_free_bytes":self.ready.free_bytes,"allocated_bytes":self.ready.allocated_bytes,"model_manifest_sha256":self.plan.model_digest,"runtime_manifest_sha256":RUNTIME_SHA,"last_native_terminal":d.as_ref().map(|d|json!({"forward_calls":d.forward_calls,"async_calls":d.async_calls,"position":d.pos,"free_bytes":d.free_bytes})),"streaming_delivery":"buffered_until_complete_native_terminal_and_clean_eof_exit","single_slot":true,"one_request_per_worker":true,"historical_terminal_verified":d.is_some(),"persistent_wire_qualified":false,"cancel":"stop_owned_job"})}
    pub(crate) fn generate(&self,req:&GenRequest,cancel:&AtomicBool,mut on_token:impl FnMut(i32)->Result<()>)->Result<DualResult>{
        validate_request(req,self.max_ctx)?;ensure!(self.alive(),"strict dual worker is not alive");let mut s=self.session.lock();*self.proof.lock()=None;
        let ids=req.prompt_ids.iter().map(|&i|i as u32).collect::<Vec<_>>();let receipt=s.generate_greedy(&ids,req.max_tokens,Duration::from_secs(600),Some(cancel),|i|on_token(i as i32))?;
        let proof=s.last_dual_done.clone().context("no actual dual terminal native receipt")?;let last=s.last_token().context("no actual final token")?;
        let finish=if EOS.contains(&(last as i32)){"stop"}else{"length"};*self.proof.lock()=Some(proof.clone());Ok(DualResult{receipt,proof,finish})
    }
}
impl Drop for StrictDualWorker{fn drop(&mut self){if let Err(e)=self.stop_checked(){eprintln!("strict native owned cleanup unverified: {e:#}");}}}

fn sha256_plain_file(path:&Path)->Result<String>{
    let meta=fs::symlink_metadata(path).with_context(||format!("stat {}",path.display()))?;
    plain(&meta,false)?;
    let mut f=File::open(path).with_context(||format!("open {}",path.display()))?;
    let mut h=Sha256::new();
    let mut buf=[0u8;131072];
    loop{let n=f.read(&mut buf)?;if n==0{break;}h.update(&buf[..n]);}
    Ok(hex::encode(h.finalize()))
}

fn verify_installed_wire3_dir(dir:&Path)->bool{
    let pf=inspect_runtime_dir(dir);
    if !pf.wire3_exe_present||!pf.all_dlls_present{return false;}
    let exe_ok=sha256_plain_file(&dir.join("mte-hip-engine-wire3.exe"))
        .is_ok_and(|h|h.eq_ignore_ascii_case(INSTALLED_WIRE3_EXE_SHA256));
    if !exe_ok{return false;}
    sha256_plain_file(&dir.join("mte_cuda_tail.dll"))
        .is_ok_and(|h|h.eq_ignore_ascii_case(INSTALLED_WIRE3_DLL_SHA256))
}

/// Locate the installed `engines/` directory containing the exact SHA-256-verified
/// Wire3 dual-GGUF binary pair (`601d7a5e` + `94b9a318`) and CUDA 13 DLL triplet.
/// Cached by `(dir, exe_len, exe_mtime, dll_len, dll_mtime)` to avoid re-hashing on status polls.
pub(crate) fn locate_verified_installed_wire3(repo_root:&Path)->Option<PathBuf>{
    use std::sync::OnceLock;
    #[derive(Clone,PartialEq,Eq)]
    struct CacheKey{dir:PathBuf,exe_len:u64,exe_mt:u128,dll_len:u64,dll_mt:u128}
    static CACHE:OnceLock<Mutex<Option<(CacheKey,bool)>>>=OnceLock::new();
    let mut cands=vec![repo_root.join("engines")];
    if let Ok(exe)=std::env::current_exe(){
        if let Some(p)=exe.parent(){
            let d=p.join("engines");
            if !cands.contains(&d){cands.push(d);}
        }
    }
    let cache=CACHE.get_or_init(||Mutex::new(None));
    for dir in cands{
        let exe_p=dir.join("mte-hip-engine-wire3.exe");
        let dll_p=dir.join("mte_cuda_tail.dll");
        let (Ok(em),Ok(dm))=(fs::symlink_metadata(&exe_p),fs::symlink_metadata(&dll_p)) else{continue;};
        let mt=|m:&fs::Metadata|m.modified().ok().and_then(|t|t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d|d.as_nanos()).unwrap_or(0);
        let key=CacheKey{dir:dir.clone(),exe_len:em.len(),exe_mt:mt(&em),dll_len:dm.len(),dll_mt:mt(&dm)};
        {
            let g=cache.lock();
            if let Some((ref ck,ok))=*g{if *ck==key{if ok{return Some(dir);}continue;}}
        }
        let ok=verify_installed_wire3_dir(&dir);
        *cache.lock()=Some((key,ok));
        if ok{return Some(dir);}
    }
    None
}

/// Persistent Wire3 (`V6_DUAL 3`, `GENV3`/`TOKV3`/`DONEV3`) worker bound to the
/// exact SHA-256-verified installed `engines/mte-hip-engine-wire3.exe` + `mte_cuda_tail.dll`.
pub(crate) struct InstalledWire3Worker{
    pub model:PathBuf,
    pub max_ctx:u32,
    pub chunk:u32,
    pub device_uuid:String,
    pub reserve:u32,
    pub exe_path:PathBuf,
    ready:DualReady,
    proof:Mutex<Option<DualDone>>,
    session:Mutex<StdioSession>,
    flag:Arc<AtomicBool>,
    stderr:Arc<Mutex<VecDeque<String>>>,
}
impl InstalledWire3Worker{
    pub(crate) fn start(engines_dir:&Path,model:PathBuf,ctx:u32,chunk:u32,reserve:u32,abort:&AtomicBool)->Result<Self>{
        ensure!(cfg!(windows),"installed Wire3 dual-GGUF requires Windows");
        ensure!(verify_installed_wire3_dir(engines_dir),"installed Wire3 binary SHA-256 or CUDA 13 runtime verification failed");
        let model=model.canonicalize().context("canonicalize GGUF model path")?;
        let model_clean=PathBuf::from(model.to_string_lossy().trim_start_matches(r"\\?\"));
        ensure!(model_clean.to_str().is_some_and(str::is_ascii),"Wire3 dual-GGUF requires ASCII model path");
        crate::models::validate_launch_model(&model_clean)?;
        let meta=crate::models::peek_gguf_meta(&model_clean);
        ensure!(meta.arch=="qwen4exp"&&meta.embd==2048&&matches!(meta.layers,40|41)&&meta.experts==256,"Wire3 dual-GGUF only supports verified Qwen4 35B GGUF geometry");
        let reserve=reserve.max(NORMAL_MIB);
        let chunk=chunk.clamp(256,2048).min(ctx);
        ensure!((2048..=65536).contains(&ctx),"Wire3 dual-GGUF context must be in 2048..=65536");
        let eg=crate::telemetry::query_egpu_nvidia_smi();
        device_ok(&eg,&eg.uuid,reserve)?;
        let uuid=eg.uuid.clone();
        let exe_path=engines_dir.join("mte-hip-engine-wire3.exe");
        let mut dirs=vec![engines_dir.to_path_buf()];
        let mut c=Command::new(&exe_path);
        c.env_clear();
        #[cfg(windows)]{
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
            let mut b=vec![0u16;32768];
            let n=unsafe{GetSystemDirectoryW(b.as_mut_ptr(),b.len() as u32)} as usize;
            ensure!(n>0&&n<b.len(),"Windows System32 unavailable");
            let sys=PathBuf::from(String::from_utf16(&b[..n])?);
            c.env("SystemRoot",sys.parent().context("Windows root unavailable")?).creation_flags(0x08000000);
            dirs.push(sys);
        }
        let scratch=std::env::temp_dir().join(format!("maxnova-wire3-{}",uuid::Uuid::new_v4().simple()));
        let _=fs::create_dir_all(&scratch);
        c.current_dir(engines_dir)
            .env("PATH",std::env::join_paths(dirs)?)
            .env("HIP_VISIBLE_DEVICES","0")
            .env("CUDA_VISIBLE_DEVICES",&uuid)
            .env("TEMP",&scratch)
            .env("TMP",&scratch)
            .args(["--v6-dual-strict","--model"]).arg(&model_clean)
            .args(["--max-ctx",&ctx.to_string(),"--prefill-chunk",&chunk.to_string(),
                   "--serve-stdio","--dual-gguf","--cuda-vram-reserve-mib",&reserve.to_string(),
                   "--no-spec","--no-graph","--no-kv-l0-reuse","--kv-l1-mib","0","--kv-disk-cache-mib","0",
                   "--v6-expected-cuda-uuid",&uuid]);
        let mut session=StdioSession::start_v3_installed(c,ctx,&uuid,reserve,Duration::from_secs(180),Some(abort))?;
        let ready=match (||->Result<DualReady>{
            let r=session.dual_ready.clone().context("installed Wire3 missing READY receipt")?;
            ensure!(!abort.load(Ordering::Acquire),"Wire3 startup cancelled after READY");
            let post=crate::telemetry::query_egpu_nvidia_smi();
            ensure!(post.present&&post.telemetry_ok&&post.uuid==uuid&&post.compute_capability=="12.0"&&post.vram_free_mib.is_some_and(|v|v>=reserve),"post-start CUDA UUID/VRAM guard failed");
            Ok(r)
        })(){
            Ok(r)=>r,
            Err(e)=>{let _=session.stop();return Err(e);}
        };
        Ok(Self{
            model:model_clean,max_ctx:ctx,chunk,device_uuid:uuid,reserve,exe_path,ready,
            proof:Mutex::new(None),flag:session.reader_alive.clone(),stderr:session.stderr.clone(),
            session:Mutex::new(session),
        })
    }
    pub(crate) fn alive(&self)->bool{self.flag.load(Ordering::Acquire)&&self.session.try_lock().map(|mut s|s.alive()).unwrap_or(true)}
    pub(crate) fn stop_checked(&self)->Result<()>{self.session.lock().stop()}
    pub(crate) fn stderr_snapshot(&self,n:usize)->Vec<String>{let s=self.stderr.lock();s.iter().skip(s.len().saturating_sub(n)).cloned().collect()}
    pub(crate) fn status(&self)->Value{
        let alive=self.alive();let d=self.proof.lock().clone();
        json!({
            "stdio_wire_version":3,"cuda_tail_abi":2,"native_ready":alive,
            "native_terminal_verified":alive&&d.is_some(),"historical_terminal_verified":d.is_some(),
            "persistent_wire_qualified":true,"single_slot":true,
            "exe_path":self.exe_path.display().to_string(),
            "exe_sha256":INSTALLED_WIRE3_EXE_SHA256,
            "cuda_tail_dll_sha256":INSTALLED_WIRE3_DLL_SHA256,
            "physical_cuda_uuid":self.ready.uuid,"split_layer":self.ready.split,"tail_layers":self.ready.tail,
            "ready_free_bytes":self.ready.free_bytes,"allocated_bytes":self.ready.allocated_bytes,
            "last_native_terminal":d.as_ref().map(|d|json!({"forward_calls":d.forward_calls,"async_calls":d.async_calls,"position":d.pos,"free_bytes":d.free_bytes}))
        })
    }
    pub(crate) fn generate(&self,req:&GenRequest,cancel:&AtomicBool,mut on_token:impl FnMut(i32)->Result<()>)->Result<DualResult>{
        validate_request(req,self.max_ctx)?;
        ensure!(self.alive(),"installed Wire3 worker is not alive");
        let mut s=self.session.lock();
        *self.proof.lock()=None;
        let ids=req.prompt_ids.iter().map(|&i|i as u32).collect::<Vec<_>>();
        let receipt=s.generate_greedy(&ids,req.max_tokens,Duration::from_secs(600),Some(cancel),|i|on_token(i as i32))?;
        let proof=s.last_dual_done.clone().context("no Wire3 terminal native receipt")?;
        let last=s.last_token().context("no Wire3 final token")?;
        let finish=if EOS.contains(&(last as i32)){"stop"}else{"length"};
        *self.proof.lock()=Some(proof.clone());
        Ok(DualResult{receipt,proof,finish})
    }
}
impl Drop for InstalledWire3Worker{fn drop(&mut self){if let Err(e)=self.stop_checked(){eprintln!("installed Wire3 owned cleanup unverified: {e:#}");}}}

#[cfg(test)]
mod tests{
 use super::*;
 struct Temp(PathBuf);impl Temp{fn new()->Self{let p=std::env::temp_dir().join(format!("maxnova-dual-plan-{}",uuid::Uuid::new_v4()));fs::create_dir(&p).unwrap();Self(p)}}impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
 fn entry(name:&str,b:&[u8])->Entry{Entry{path:name.into(),bytes:b.len()as u64,sha256:hex::encode(Sha256::digest(b))}}
 #[test]fn hardware_gate_cannot_be_bypassed_by_model_or_pair_presence(){let t=Temp::new();let a=AtomicBool::new(false);assert!(!DUAL_REAL_HARDWARE_QUALIFIED);let e=DualLaunchPlan::prepare(&t.0,&t.0.join("unreadable.gguf"),"GPU-fake",&a).err().unwrap();assert!(e.to_string().contains("HOLD"));assert_eq!(fs::read_dir(&t.0).unwrap().count(),0);}
 #[test]fn exact_runtime_bundle_sha_and_unlisted_file_guard(){let t=Temp::new();fs::create_dir(t.0.join("hipblaslt")).unwrap();fs::write(t.0.join(RECEIPT),b"fixture").unwrap();fs::write(t.0.join("engine.exe"),b"abc").unwrap();fs::write(t.0.join("hipblaslt/a.co"),b"xyz").unwrap();let entries=[entry("engine.exe",b"abc"),entry("hipblaslt/a.co",b"xyz")];let a=AtomicBool::new(false);assert!(verify_runtime(&t.0,&entries,2,6,&mut Leases::default(),&a).is_ok());fs::write(t.0.join("other.dll"),b"sentinel").unwrap();assert!(verify_runtime(&t.0,&entries,2,6,&mut Leases::default(),&a).is_err());assert_eq!(fs::read(t.0.join("other.dll")).unwrap(),b"sentinel");fs::remove_file(t.0.join("other.dll")).unwrap();fs::write(t.0.join("engine.exe"),b"BAD").unwrap();assert!(verify_runtime(&t.0,&entries,2,6,&mut Leases::default(),&a).is_err());}
 #[cfg(unix)]#[test]fn runtime_symlink_hardlink_and_cancel_refused(){let t=Temp::new();let outside=t.0.join("outside");fs::write(&outside,b"real").unwrap();let rt=t.0.join("rt");fs::create_dir(&rt).unwrap();fs::write(rt.join(RECEIPT),b"fixture").unwrap();let e=[entry("mte.dll",b"real")];let a=AtomicBool::new(false);std::os::unix::fs::symlink(&outside,rt.join("mte.dll")).unwrap();assert!(verify_runtime(&rt,&e,1,4,&mut Leases::default(),&a).is_err());fs::remove_file(rt.join("mte.dll")).unwrap();fs::hard_link(&outside,rt.join("mte.dll")).unwrap();assert!(verify_runtime(&rt,&e,1,4,&mut Leases::default(),&a).is_err());fs::remove_file(rt.join("mte.dll")).unwrap();fs::write(rt.join("mte.dll"),b"real").unwrap();a.store(true,Ordering::Release);assert!(verify_runtime(&rt,&e,1,4,&mut Leases::default(),&a).is_err());assert_eq!(fs::read(outside).unwrap(),b"real");}
 #[test]fn only_exact_two_shards_and_receipt_identity(){let t=Temp::new();let first="model-00001-of-00002.gguf";let second="model-00002-of-00002.gguf";let mut m=ModelManifest{schema:"maxnova-ov59-dual-model/1".into(),backend_exe_sha256:EXE_SHA.into(),runtime_manifest_sha256:RUNTIME_SHA.into(),first_shard:first.into(),files:vec![entry(first,b"x"),entry(second,b"y")]};assert_eq!(exact_model_entries(&t.0.join(first),&m).unwrap(),[t.0.join(first),t.0.join(second)]);assert!(exact_model_entries(&t.0.join(second),&m).is_err());m.files[1].path="../outside.gguf".into();assert!(exact_model_entries(&t.0.join(first),&m).is_err());m.files[1].path=second.into();m.backend_exe_sha256="wrong".into();assert!(exact_model_entries(&t.0.join(first),&m).is_err());}
 #[test]fn rejects_incompatible_requests_no_silent_substitution(){let mut r=GenRequest{prompt_ids:vec![12,23],enable_thinking:false,max_tokens:2,..Default::default()};assert!(validate_request(&r,4096).is_ok());r.temperature=Some(0.1);assert!(validate_request(&r,4096).is_err());r.temperature=Some(0.);r.presence_penalty=Some(1.);assert!(validate_request(&r,4096).is_err());r.presence_penalty=Some(0.);r.eos_ids.clear();assert!(validate_request(&r,4096).is_err());r.eos_ids=EOS.to_vec();r.max_tokens=4097;assert!(validate_request(&r,8192).is_err());r.max_tokens=2;r.enable_thinking=true;assert!(validate_request(&r,4096).is_err());}
 #[test]fn preflight_detects_missing_cuda13_dlls_and_hold_gate(){
  let t=Temp::new();
  let empty=inspect_runtime_dir(&t.0);
  assert!(!empty.all_dlls_present&&!empty.cuda_tail_dll_present);
  assert_eq!(empty.missing_cuda_dlls.len(),3);
  for f in ["mte-hip-engine-wire3.exe","mte_cuda_tail.dll","cudart64_13.dll","cublas64_13.dll","cublasLt64_13.dll"]{fs::write(t.0.join(f),b"fixture").unwrap();}
  let full=inspect_runtime_dir(&t.0);
  assert!(full.all_dlls_present&&full.wire3_exe_present&&full.missing_cuda_dlls.is_empty());
  let eg=EgpuTelemetry{present:true,telemetry_ok:true,uuid:"GPU-475849f4-9851-e1a9-b8cf-e07ded4ab348".into(),compute_capability:"12.0".into(),vram_free_mib:Some(4096),..Default::default()};
  let rep=check_dual_hardware_preflight(&t.0,&eg,true,Some("0x00000000_0x00010608"),1536);
  assert!(!rep.hardware_qualified&&!rep.ready_for_launch);
  assert!(rep.issues_zh.iter().any(|s|s.contains("HOLD")));
  let mut low_eg=eg.clone();low_eg.vram_free_mib=Some(1200);
  let rep_low=check_dual_hardware_preflight(&t.0,&low_eg,true,None,1536);
  assert!(rep_low.issues_zh.iter().any(|s|s.contains("1536")));
  low_eg.vram_free_mib=Some(900);
  let rep_hard=check_dual_hardware_preflight(&t.0,&low_eg,true,None,1536);
  assert!(rep_hard.issues_zh.iter().any(|s|s.contains("1024")));
 }
 #[test]fn stop_latch_trips_on_disconnect_telemetry_loss_uuid_drift_and_hard_floor(){
  let uuid="GPU-475849f4-9851-e1a9-b8cf-e07ded4ab348";
  let ok_eg=EgpuTelemetry{present:true,telemetry_ok:true,uuid:uuid.into(),compute_capability:"12.0".into(),vram_free_mib:Some(2048),..Default::default()};
  let h=evaluate_dual_health(&ok_eg,true,uuid);
  assert!(!h.latched&&!h.auto_retry_allowed);
  assert!(matches!(evaluate_dual_health(&ok_eg,false,uuid).reason,Some(DualLatchReason::AmdIgpuMissing)));
  let disc=EgpuTelemetry{present:false,..ok_eg.clone()};
  let l1=evaluate_dual_health(&disc,true,uuid);
  assert!(l1.latched&&l1.recoverable&&!l1.auto_retry_allowed);
  assert!(matches!(l1.reason,Some(DualLatchReason::GpuDisconnected)));
  let lost=EgpuTelemetry{telemetry_ok:false,..ok_eg.clone()};
  assert!(matches!(evaluate_dual_health(&lost,true,uuid).reason,Some(DualLatchReason::TelemetryLost)));
  let drift=EgpuTelemetry{uuid:"GPU-00000000-0000-0000-0000-000000000001".into(),..ok_eg.clone()};
  assert!(matches!(evaluate_dual_health(&drift,true,uuid).reason,Some(DualLatchReason::DeviceIdentityChanged{..})));
  let low=EgpuTelemetry{vram_free_mib:Some(1023),..ok_eg.clone()};
  let l2=evaluate_dual_health(&low,true,uuid);
  assert!(l2.latched&&l2.recoverable&&!l2.auto_retry_allowed);
  assert!(matches!(l2.reason,Some(DualLatchReason::VramBelowHardFloor{observed_mib:1023,floor_mib:1024})));
 }
}

#[cfg(all(test,target_os="linux"))]
impl StrictDualWorker {
    // Explicit test-only constructor: never compiled into the server library.
    // It runs an actual OS child with bounded native wire receipts but owns no
    // real GPU/model and cannot activate the production capability bit.
    pub(crate) fn cpu_fixture(dir:&Path,command:Command,uuid:&str)->Self {
        let session=StdioSession::start_v6(command,8192,uuid,1536,Duration::from_secs(2),None).unwrap();
        let plan=Arc::new(DualLaunchPlan{runtime:dir.to_owned(),repo:dir.to_owned(),model:dir.join("fixture.gguf"),uuid:uuid.into(),model_digest:"CPU_SUBSTITUTE_NOT_MODEL_HASH".into(),expected_runtime:BTreeSet::new(),_leases:Leases::default()});
        Self{model:dir.join("fixture.gguf"),max_ctx:8192,chunk:2048,device_uuid:uuid.into(),reserve:1536,ready:session.dual_ready.clone().unwrap(),proof:Mutex::new(None),flag:session.reader_alive.clone(),stderr:session.stderr.clone(),session:Mutex::new(session),plan,quarantined:AtomicBool::new(false)}
    }
}
