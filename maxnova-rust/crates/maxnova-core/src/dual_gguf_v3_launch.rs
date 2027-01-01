//! New persistent OV59 **stdio wire revision 3**, CUDA-tail DLL ABI 2.
//! Cannot reuse old ABI2 executable/receipt/paths. Build inputs were frozen
//! from actual recovered v6 source, but new Windows binary/link identity is
//! not yet known. No runtime launch can be authorized by an environment file,
//! a self-hashed manifest, an old pair or CPU fixture.
use super::*;
use std::io::{Seek,SeekFrom};

const EXE_NAME:&str="mte-hip-engine-wire3.exe";
const DLL_NAME:&str="mte_cuda_tail.dll";
const RUNTIME_RECEIPT:&str="runtime-wire3-receipt.json";
const BUILD_RECEIPT:&str="hip-wire3-build-receipt.json";
const SOURCE_MANIFEST:&str="wire3-source-manifest.json";
const DEP_MANIFEST:&str="wire3-dependency-manifest.json";
const SOURCE_SHA:&str="30b85ecfa1a1417401684860b7d79717d820eaf2b0a92b4ab9fdca3c1f5cdb99";
const DEP_SHA:&str="ef764e8337ec28a80583d7e381453fc25a4e5e057bd805fe6497b14b062bb197";
const DEP_DIGEST:&str="71c3ec9646d4c9ecb682986364997525b45f503bc4e168408e640f28b28a2a44";
const COMPILER_SHA:&str="8a004399d6281a0921d6d68e632a4d5fee82bb5a81e5ba753e48a9bdc9a8ff46";
const NATIVE_PATCH_SHA:&str="9b8e3b603ac2c2446a96e14f3ab86bc00d0e0926f6e00f72310f76e5948588de";
const BASE_MAIN_SHA:&str="7675eb3db5abd3269f9ddba023fe06599bc9abb8017aba6649892bed9bdac6b4";
const UNITS:[&str;18]=["mte_hip_engine.hip","basalt_model.cpp","basalt_model_gguf_qwen4.cpp","hip_kernels.hip",
    "gdn_chunkwise_hip.hip","qsa_wmma_hip.hip","moe_wmma_hip.hip","gguf_qwen4_moe.hip","gguf_model.cpp",
    "gguf_kernels.hip","gguf_iq4xs_dynamic.hip","gguf_mtp_hip.hip","step1_t8_fused.hip","t8_wmma_kernels.hip",
    "sudot4_t8_kernels.hip","iu8_gemm_hip.hip","fp8_wmma_gemm_hip.hip","dflash2_hip.hip"];
/// Separate hardware and source/build qualification; no environment override.
pub(crate) const ABI3_NATIVE_REAL_HARDWARE_QUALIFIED:bool=false;
struct ReviewedBuild {
    runtime_receipt_sha:&'static str,
    hip_build_receipt_sha:&'static str,
    new_exe_sha:&'static str,
    new_exe_bytes:u64,
}
// Deliberately ABSENT until the actual new Windows compilation/link, staged
// bytes and independent receipts are reviewed. Do NOT fill from user/API/env.
const REVIEWED_BUILD:Option<ReviewedBuild>=None;

#[derive(Debug,Clone,PartialEq,Eq,serde::Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct FileEntry {path:String,bytes:u64,sha256:String}
impl FileEntry {
    fn old_entry(&self)->Entry{Entry{path:self.path.clone(),bytes:self.bytes,sha256:self.sha256.clone()}}
    fn checked(&self,cap:u64)->Result<()>{
        relative(&self.path)?;
        ensure!(self.bytes>0&&self.bytes<=cap&&checked_sha(&self.sha256),"invalid wire3 file entry");
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceManifest{
    schema:String,wire_version:u32,cuda_tail_abi:u32,arch:String,windows_sdk:String,
    hipcc_sha256:String,native_patch_sha256:String,base_v6_main_sha256:String,
    units:Vec<String>,source_file_count:usize,source_bytes:u64,gpu_execution:bool,model_access:bool,compile_ok:bool,files:Vec<FileEntry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DependencyManifest{
    schema:String,wire_version:u32,cuda_tail_abi:u32,prior_runtime_receipt_sha256:String,
    dependency_digest:String,file_count:usize,total_bytes:u64,companion:FileEntry,files:Vec<FileEntry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UnitReceipt{
    unit:String,exit_code:i32,sha256:String,command:Vec<String>,log_sha256:String,object_sha256:String,object_bytes:u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BuildReceipt{
    schema:String,wire_version:u32,cuda_tail_abi:u32,arch:String,windows_sdk:String,
    source_manifest_sha256:String,dependency_manifest_sha256:String,hipcc_sha256:String,serial_compile:bool,
    gpu_execution:bool,model_access:bool,runtime_approved:bool,compile_ok:bool,units:Vec<String>,units_receipt:Vec<UnitReceipt>,
    exe_name:String,link_exit:i32,exe_sha256:String,exe_bytes:u64,link_log_sha256:String,link_command:Vec<String>,
    started_utc:String,finished_utc:String,failure:Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimeV3Manifest{
    schema:String,wire_version:u32,cuda_tail_abi:u32,status:String,
    gpu_executed:bool,model_loaded:bool,driver_approved:bool,runtime_approved:bool,private_runtime_not_distribution_clearance:bool,
    source_manifest_sha256:String,dependency_manifest_sha256:String,dependency_digest:String,build_receipt_sha256:String,
    exe:FileEntry,companion:FileEntry,file_count:usize,total_bytes:u64,files:Vec<FileEntry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelV3Manifest{
    schema:String,wire_version:u32,cuda_tail_abi:u32,backend_exe_sha256:String,companion_dll_sha256:String,
    runtime_manifest_sha256:String,first_shard:String,files:Vec<FileEntry>,
}

/// Verify the CUDA 13 runtime DLL triplet and `mte_cuda_tail.dll` exist in a
/// wire3 runtime directory before spawning (since `env_clear()` limits `PATH`
/// to `[runtime, System32]`).
#[allow(dead_code)]
pub(crate) fn check_wire3_runtime_dlls(runtime_dir:&Path)->Result<()>{
    let report=inspect_runtime_dir(runtime_dir);
    ensure!(report.cuda_tail_dll_present,"wire3 运行目录缺少 mte_cuda_tail.dll");
    ensure!(report.missing_cuda_dlls.is_empty(),"wire3 运行目录缺少 CUDA 13 运行库：{}",report.missing_cuda_dlls.join(", "));
    Ok(())
}

/// Private validation contract. Production constructs it only from source
/// constants and a separately reviewed actual Windows build. CPU fixture
/// may construct its own under cfg(test), with no production launch permit.
#[derive(Clone)]
struct Pins {
    runtime_sha:String,build_sha:String,exe_sha:String,exe_bytes:u64,
    source_sha:String,dep_sha:String,dep_digest:String,source_count:usize,source_bytes:u64,dep_count:usize,dep_bytes:u64,
    compiler_sha:String,native_patch_sha:String,base_main_sha:String,prior_runtime_sha:String,companion_sha:String,companion_bytes:u64,
}
impl Pins {
    fn reviewed()->Result<Self>{
        let r=REVIEWED_BUILD.as_ref().context("ABI3 exact new Windows compile/exe/companion review missing; HOLD")?;
        Ok(Self{
            runtime_sha:r.runtime_receipt_sha.into(),build_sha:r.hip_build_receipt_sha.into(),exe_sha:r.new_exe_sha.into(),exe_bytes:r.new_exe_bytes,
            source_sha:SOURCE_SHA.into(),dep_sha:DEP_SHA.into(),dep_digest:DEP_DIGEST.into(),source_count:141,source_bytes:4_039_697,
            dep_count:260,dep_bytes:735_802_092,compiler_sha:COMPILER_SHA.into(),native_patch_sha:NATIVE_PATCH_SHA.into(),
            base_main_sha:BASE_MAIN_SHA.into(),prior_runtime_sha:RUNTIME_SHA.into(),companion_sha:DLL_SHA.into(),companion_bytes:DLL_BYTES,
        })
    }
    fn validate(&self)->Result<()>{
        for s in [&self.runtime_sha,&self.build_sha,&self.exe_sha,&self.source_sha,&self.dep_sha,&self.dep_digest,
            &self.compiler_sha,&self.native_patch_sha,&self.base_main_sha,&self.prior_runtime_sha,&self.companion_sha]{
            ensure!(checked_sha(s)&&s.bytes().any(|b|b!=b'0'),"invalid reviewed wire3 SHA pin");
        }
        ensure!(self.exe_sha!=EXE_SHA&&self.runtime_sha!=RUNTIME_SHA,"old ABI2 artifact cannot authorize wire3");
        ensure!(self.exe_bytes>0&&self.exe_bytes<=128<<20&&self.companion_bytes>0&&self.companion_bytes<=128<<20&&
            self.source_count>0&&self.source_count<=1024&&self.dep_count>0&&self.dep_count<=1020&&self.source_bytes>0&&self.dep_bytes>0,
            "invalid reviewed wire3 geometry");
        Ok(())
    }
}

fn unique_entries<'a>(files:&'a [FileEntry],cap:u64)->Result<(BTreeMap<&'a str,&'a FileEntry>,u64)>{
    let mut by=BTreeMap::new();let mut folded=BTreeSet::new();let mut total=0u64;
    for e in files{
        e.checked(cap)?;
        ensure!(folded.insert(e.path.to_ascii_lowercase())&&by.insert(e.path.as_str(),e).is_none(),"duplicate/case aliased wire3 file");
        total=total.checked_add(e.bytes).context("wire3 byte total overflow")?;
    }
    Ok((by,total))
}
fn deps_digest(files:&[FileEntry])->String{
    let mut ordered:Vec<_>=files.iter().collect();ordered.sort_by(|a,b|a.path.cmp(&b.path));
    let mut h=Sha256::new();
    for f in ordered{
        h.update(f.path.as_bytes());h.update([0]);h.update(f.bytes.to_string().as_bytes());h.update([0]);h.update(f.sha256.as_bytes());h.update(b"\n");
    }
    hex::encode(h.finalize())
}
fn units_exact(u:&[String])->bool{u.iter().map(String::as_str).eq(UNITS)}
fn windows_suffix(p:&str,name:&str)->bool{
    // Receipt generated on Windows. Reject embedded control chars and
    // relative/UNC paths for compile/link artifacts. No path is executed
    // based on the receipt; actual compiled bytes receive independent pins.
    let bytes=p.as_bytes();
    bytes.len()>3&&bytes[0].is_ascii_alphabetic()&&bytes[1]==b':'&&bytes[2]==b'\\'&&
        p.is_ascii()&&p.bytes().all(|x|x>=32&&x<=126)&&p.rsplit('\\').next()==Some(name)
}
fn validate_source(s:&SourceManifest,p:&Pins)->Result<BTreeMap<String,String>>{
    ensure!(s.schema=="maxnova.ov59-wire3-source/1"&&s.wire_version==3&&s.cuda_tail_abi==2&&s.arch=="gfx1151"&&s.windows_sdk=="10.0.26100.0"&&
        s.hipcc_sha256==p.compiler_sha&&s.native_patch_sha256==p.native_patch_sha&&s.base_v6_main_sha256==p.base_main_sha&&
        !s.gpu_execution&&!s.model_access&&!s.compile_ok&&units_exact(&s.units),"wrong exact wire3 source input contract");
    let (map,total)=unique_entries(&s.files,16<<20)?;
    ensure!(s.source_file_count==p.source_count&&map.len()==p.source_count&&s.source_bytes==p.source_bytes&&total==p.source_bytes,"wire3 source inventory differs");
    ensure!(map.contains_key("ov59-maxnova-final/v6_dual_wire_v3.hpp"),"wire3 host framing header absent");
    let mut units=BTreeMap::new();
    for u in UNITS{let key=format!("ov59-maxnova-final/{u}");
        let e=map.get(key.as_str()).context("wire3 source unit missing")?;
        units.insert(u.to_owned(),e.sha256.clone());
    }
    Ok(units)
}
fn validate_dependencies(d:&DependencyManifest,p:&Pins)->Result<()>{
    ensure!(d.schema=="maxnova.ov59-wire3-companions/1"&&d.wire_version==3&&d.cuda_tail_abi==2&&
        d.prior_runtime_receipt_sha256==p.prior_runtime_sha&&d.dependency_digest==p.dep_digest,"wrong companion manifest identity");
    let (map,total)=unique_entries(&d.files,1<<30)?;
    ensure!(map.len()==p.dep_count&&d.file_count==p.dep_count&&d.total_bytes==p.dep_bytes&&total==p.dep_bytes&&deps_digest(&d.files)==p.dep_digest,"companion exact dependency digest differs");
    ensure!(!map.contains_key("mte-hip-engine.exe")&&!map.contains_key(EXE_NAME)&&!map.contains_key(RUNTIME_RECEIPT)&&
        !map.contains_key(BUILD_RECEIPT)&&!map.contains_key(SOURCE_MANIFEST)&&!map.contains_key(DEP_MANIFEST),"dependency manifest must not carry a main engine or self receipts");
    ensure!(d.companion.path==DLL_NAME&&d.companion.sha256==p.companion_sha&&d.companion.bytes==p.companion_bytes&&
        map.get(DLL_NAME).is_some_and(|e|**e==d.companion),"wrong exact CUDA companion DLL");
    Ok(())
}
fn validate_build(b:&BuildReceipt,p:&Pins,units:&BTreeMap<String,String>)->Result<()>{
    ensure!(b.schema=="maxnova.ov59-wire3-hip-compile/1"&&b.wire_version==3&&b.cuda_tail_abi==2&&b.arch=="gfx1151"&&b.windows_sdk=="10.0.26100.0"&&
        b.source_manifest_sha256==p.source_sha&&b.dependency_manifest_sha256==p.dep_sha&&b.hipcc_sha256==p.compiler_sha&&b.serial_compile&&
        !b.gpu_execution&&!b.model_access&&!b.runtime_approved&&b.compile_ok&&b.failure.is_none()&&b.link_exit==0&&
        b.exe_name==EXE_NAME&&b.exe_sha256==p.exe_sha&&b.exe_bytes==p.exe_bytes&&checked_sha(&b.link_log_sha256)&&units_exact(&b.units)&&b.units_receipt.len()==UNITS.len(),
        "wrong actual wire3 compile/link receipt");
    let start=chrono::DateTime::parse_from_rfc3339(&b.started_utc).context("wire3 build start timestamp")?;
    let finish=chrono::DateTime::parse_from_rfc3339(&b.finished_utc).context("wire3 build finish timestamp")?;
    ensure!(finish>=start,"wire3 build chronology invalid");
    let mut objects=Vec::new();
    for (r,u) in b.units_receipt.iter().zip(UNITS){
        ensure!(r.unit==u&&r.exit_code==0&&units.get(u)==Some(&r.sha256)&&checked_sha(&r.log_sha256)&&checked_sha(&r.object_sha256)&&r.object_bytes>0,
            "wire3 unit compile receipt mismatch");
        let a=&r.command;
        ensure!(a.len()==9&&a[..7]==["-O3","--offload-arch=gfx1151","-std=c++17","-D_CRT_SECURE_NO_WARNINGS","-I.","-c",u]&&
            a[7]=="-o"&&windows_suffix(&a[8],&format!("{u}.obj")),"wire3 unit compile command mismatch");
        objects.push(a[8].as_str());
    }
    let a=&b.link_command;
    ensure!(a.len()==UNITS.len()+9&&a[..2]==["-O3","--offload-arch=gfx1151"]&&
        a[2..2+UNITS.len()].iter().map(String::as_str).eq(objects)&&
        a[20]=="-lrocblas"&&a[21]=="-Xlinker"&&windows_suffix(&a[22],"libhipblaslt.dll.a")&&a[23]=="-Xlinker"&&
        a[24]=="bcrypt.lib"&&a[25]=="-o"&&windows_suffix(&a[26],EXE_NAME),"wire3 exact link command mismatch");
    Ok(())
}
fn validate_runtime(r:&RuntimeV3Manifest,d:&DependencyManifest,p:&Pins)->Result<()>{
    ensure!(r.schema=="maxnova.ov59-wire3-runtime/1"&&r.wire_version==3&&r.cuda_tail_abi==2&&r.status=="compiled_staged_never_run"&&
        !r.gpu_executed&&!r.model_loaded&&!r.driver_approved&&!r.runtime_approved&&r.private_runtime_not_distribution_clearance&&
        r.source_manifest_sha256==p.source_sha&&r.dependency_manifest_sha256==p.dep_sha&&r.build_receipt_sha256==p.build_sha&&r.dependency_digest==p.dep_digest,
        "wire3 runtime receipt is not exact compiled-only artifact");
    let (map,total)=unique_entries(&r.files,1<<30)?;
    ensure!(r.file_count==p.dep_count+4&&map.len()==r.file_count&&r.total_bytes==total,"wire3 runtime member/byte count mismatch");
    for e in &d.files{ensure!(map.get(e.path.as_str()).is_some_and(|actual|**actual==*e),"wire3 companion/dependency differs: {}",e.path);}
    ensure!(r.exe.path==EXE_NAME&&r.exe.sha256==p.exe_sha&&r.exe.bytes==p.exe_bytes&&map.get(EXE_NAME).is_some_and(|v|**v==r.exe),"new wire3 executable not pinned");
    ensure!(r.companion==d.companion&&map.get(DLL_NAME).is_some_and(|v|**v==r.companion),"wire3 DLL receipt mismatch");
    for (n,h) in [(BUILD_RECEIPT,&p.build_sha),(SOURCE_MANIFEST,&p.source_sha),(DEP_MANIFEST,&p.dep_sha)]{
        ensure!(map.get(n).is_some_and(|v|v.sha256==*h&&v.bytes<=MAX_MANIFEST),"wire3 embedded receipt mismatch {n}");
    }
    ensure!(!map.contains_key("mte-hip-engine.exe"),"existing ABI2 executable must not appear in wire3 runtime");
    Ok(())
}

fn verify_x64_exe(leases:&mut Leases,path:&Path)->Result<()> {
    // No PE execution. Exact SHA/held file is already independently
    // verified; check basic format/architecture to reject wrong product.
    let mut f=leases.file(path,true)?;
    let size=f.metadata()?.len();let mut dos=[0u8;64];
    f.read_exact(&mut dos)?;ensure!(&dos[..2]==b"MZ","wire3 main is not PE");
    let offset=u32::from_le_bytes(dos[60..64].try_into().unwrap()) as u64;
    ensure!(offset>=64&&offset.checked_add(26).is_some_and(|v|v<=size),"wire3 PE header outside executable");
    f.seek(SeekFrom::Start(offset))?;let mut head=[0u8;26];f.read_exact(&mut head)?;
    let machine=u16::from_le_bytes(head[4..6].try_into().unwrap());
    let optlen=u16::from_le_bytes(head[20..22].try_into().unwrap());
    let flags=u16::from_le_bytes(head[22..24].try_into().unwrap());
    let magic=u16::from_le_bytes(head[24..26].try_into().unwrap());
    ensure!(&head[..4]==b"PE\0\0"&&machine==0x8664&&magic==0x20b&&optlen>=2&&flags&0x0002!=0&&flags&0x2000==0&&
        offset.checked_add(24+u64::from(optlen)).is_some_and(|v|v<=size),"wire3 main is not x64 executable image");
    leases.files.push(f);Ok(())
}

pub(crate) struct DualLaunchPlanV3{
    runtime:PathBuf,repo:PathBuf,model:PathBuf,uuid:String,model_digest:String,runtime_digest:String,expected_runtime:BTreeSet<PathBuf>,_leases:Leases,
}
impl DualLaunchPlanV3{
    /// Future reviewed entry: runtime path and model receipt hash come from
    /// the bound explicit selection. A runtime-supplied digest is never a
    /// native executable trust pin. No production caller today.
    #[allow(dead_code)]
    pub(crate) fn prepare(repo:&Path,runtime:&Path,model:&Path,model_manifest:&Path,approved_model_sha:&str,uuid:&str,abort:&AtomicBool)->Result<Self>{
        ensure!(ABI3_NATIVE_REAL_HARDWARE_QUALIFIED&&crate::config::native_workers_enabled(),"ABI3 new native build/hardware qualification HOLD");
        ensure!(cfg!(windows),"native wire3 requires Windows");
        let pins=Pins::reviewed()?;
        Self::prepare_checked(repo,runtime,model,model_manifest,approved_model_sha,uuid,abort,&pins)
    }
    fn prepare_checked(repo:&Path,runtime:&Path,model:&Path,model_manifest:&Path,approved_model_sha:&str,uuid:&str,abort:&AtomicBool,p:&Pins)->Result<Self>{
        p.validate()?;ensure!(checked_sha(approved_model_sha)&&validate_uuid(uuid)&&uuid.bytes().skip(4).any(|x|x!=b'0'&&x!=b'-'),"missing explicit wire3 model/device identity");
        ensure!(!abort.load(Ordering::Acquire),"wire3 plan cancelled");
        let mut leases=Leases::default();let repo=leases.dirs(repo)?;let runtime=leases.dirs(runtime)?;
        ensure!(runtime.starts_with(&repo)&&runtime!=repo&&runtime.file_name().and_then(|n|n.to_str())==Some("runtime-wire3"),
            "wire3 requires independent runtime-wire3 below candidate root");
        // Authenticate all four receipts on held handles before reading the
        // model or trusting the new EXE. Build result is never self-approval.
        let r:RuntimeV3Manifest=serde_json::from_slice(&leases.manifest(&runtime.join(RUNTIME_RECEIPT),&p.runtime_sha)?)?;
        let s:SourceManifest=serde_json::from_slice(&leases.manifest(&runtime.join(SOURCE_MANIFEST),&p.source_sha)?)?;
        let d:DependencyManifest=serde_json::from_slice(&leases.manifest(&runtime.join(DEP_MANIFEST),&p.dep_sha)?)?;
        let b:BuildReceipt=serde_json::from_slice(&leases.manifest(&runtime.join(BUILD_RECEIPT),&p.build_sha)?)?;
        let units=validate_source(&s,p)?;validate_dependencies(&d,p)?;validate_build(&b,p,&units)?;validate_runtime(&r,&d,p)?;
        let mut expected=BTreeSet::from([PathBuf::from(RUNTIME_RECEIPT)]);
        for e in &r.files{
            let rel=relative(&e.path)?;ensure!(expected.insert(rel.clone()),"wire3 duplicate runtime member");
            leases.verify_entry(&runtime.join(rel),&e.old_entry(),1<<30,true,abort)?;
        }
        check_tree(&runtime,&expected,Some(&mut leases))?;
        verify_x64_exe(&mut leases,&runtime.join(EXE_NAME))?;
        let mfparent=leases.dirs(model_manifest.parent().context("wire3 model manifest parent")?)?;
        ensure!(mfparent.starts_with(&repo)&&!mfparent.starts_with(&runtime),"wire3 model receipt must be in candidate outside runtime");
        let mm:ModelV3Manifest=serde_json::from_slice(&leases.manifest(model_manifest,approved_model_sha)?)?;
        ensure!(mm.schema=="maxnova-ov59-dual-model/3"&&mm.wire_version==3&&mm.cuda_tail_abi==2&&mm.backend_exe_sha256==p.exe_sha&&
            mm.companion_dll_sha256==p.companion_sha&&mm.runtime_manifest_sha256==p.runtime_sha&&mm.files.len()==2,"wrong wire3 model receipt identity");
        let name=model.file_name().and_then(|s|s.to_str()).context("model name encoding")?;
        let head=name.strip_suffix("-00001-of-00002.gguf").filter(|p|!p.is_empty()).context("wire3 requires exact two-shard first file")?;
        let names=[name.to_owned(),format!("{head}-00002-of-00002.gguf")];
        ensure!(mm.first_shard==names[0]&&mm.files.iter().zip(&names).all(|(f,n)|&f.path==n),"wire3 two-shard order mismatch");
        let parent=model.parent().context("wire3 model parent")?;let mp=leases.dirs(parent)?;
        ensure!(!mp.starts_with(&runtime),"model cannot be embedded in executable runtime");
        let mut total=0u64;
        for e in &mm.files{
            total=total.checked_add(e.bytes).context("wire3 model total overflow")?;
            ensure!(total<=128u64<<30,"wire3 model byte limit");
            leases.verify_entry(&mp.join(relative(&e.path)?),&e.old_entry(),64u64<<30,false,abort)?;
        }
        let model=mp.join(&names[0]).canonicalize()?;
        ensure!(model.to_str().is_some_and(str::is_ascii),"native wire3 uses ANSI model IO; path not qualified");
        crate::models::validate_launch_model(&model)?;
        let meta=crate::models::peek_gguf_meta(&model);
        ensure!(meta.arch=="qwen4exp"&&meta.embd==2048&&matches!(meta.layers,40|41)&&meta.experts==256,"native wire3 model shape not qualified");
        ensure!(!abort.load(Ordering::Acquire),"wire3 verification cancelled");
        Ok(Self{runtime,repo,model,uuid:uuid.into(),model_digest:approved_model_sha.into(),runtime_digest:p.runtime_sha.clone(),expected_runtime:expected,_leases:leases})
    }
    fn command(&self,ctx:u32,chunk:u32,reserve:u32,eg:&EgpuTelemetry)->Result<Command>{
        ensure!(ABI3_NATIVE_REAL_HARDWARE_QUALIFIED&&crate::config::native_workers_enabled(),"wire3 native launch remains HOLD");
        device_ok(eg,&self.uuid,reserve)?;
        check_tree(&self.runtime,&self.expected_runtime,None)?;
        ensure!((2048..=65536).contains(&ctx)&&(1..=2048).contains(&chunk)&&chunk<=ctx&&ctx<=crate::models::model_context_ceiling(&self.model),"wire3 context/chunk refused");
        #[allow(unused_mut)] let mut dirs=vec![self.runtime.clone()];
        let mut c=Command::new(self.runtime.join(EXE_NAME));c.env_clear();
        #[cfg(windows)]{
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
            let mut b=vec![0u16;32768];let n=unsafe{GetSystemDirectoryW(b.as_mut_ptr(),b.len() as u32)} as usize;
            ensure!(n>0&&n<b.len(),"Windows system directory unavailable");
            let sys=PathBuf::from(String::from_utf16(&b[..n])?);
            ensure!(sys.is_absolute()&&sys.is_dir(),"system directory invalid");
            c.env("SystemRoot",sys.parent().context("Windows root missing")?).creation_flags(0x08000000);dirs.push(sys);
        }
        let scratch=self.repo.join(format!("strict-wire3-tmp-{}",uuid::Uuid::new_v4().simple()));
        fs::create_dir(&scratch)?;
        c.current_dir(&self.runtime).env("PATH",std::env::join_paths(dirs)?).env("HIP_VISIBLE_DEVICES","0").env("CUDA_VISIBLE_DEVICES",&self.uuid).env("TEMP",&scratch).env("TMP",&scratch)
            .args(["--v6-dual-strict","--model"]).arg(&self.model).args(["--max-ctx",&ctx.to_string(),"--prefill-chunk",&chunk.to_string(),"--serve-stdio","--dual-gguf","--cuda-vram-reserve-mib",&reserve.max(NORMAL_MIB).to_string(),"--no-spec","--no-graph","--no-kv-l0-reuse","--kv-l1-mib","0","--kv-disk-cache-mib","0","--v6-expected-cuda-uuid",&self.uuid]);
        Ok(c)
    }
}

/// Actual persistent session object, separate from old ABI2 worker until the
/// manager explicitly integrates a qualified new native artifact. CPU tests
/// use the identical session/receipt logic with an owned non-GPU peer.
#[allow(dead_code)]
pub(crate) struct StrictDualWorkerV3{
    plan:Arc<DualLaunchPlanV3>,session:Mutex<StdioSession>,ready:DualReady,proof:Mutex<Option<DualDone>>,
    quarantined:AtomicBool,flag:Arc<AtomicBool>,ctx:u32,reserve:u32,
}
#[allow(dead_code)]
impl StrictDualWorkerV3{
    pub(crate) fn start(plan:DualLaunchPlanV3,ctx:u32,chunk:u32,reserve:u32,abort:&AtomicBool)->Result<Self>{
        ensure!(ABI3_NATIVE_REAL_HARDWARE_QUALIFIED&&crate::config::native_workers_enabled(),"wire3 hardware qualification HOLD");
        let plan=Arc::new(plan);let eg=crate::telemetry::query_egpu_nvidia_smi();let cmd=plan.command(ctx,chunk,reserve,&eg)?;
        let mut session=match StdioSession::start_v3(cmd,ctx,&plan.uuid,reserve,Duration::from_secs(180),Some(abort)){
            Ok(s)=>s,Err(e)=>{if e.is::<crate::job::CleanupUnverified>()||e.chain().any(|c|c.is::<crate::job::CleanupUnverified>()){std::mem::forget(plan.clone());}return Err(e);}
        };
        let checked=(||->Result<DualReady>{
            let d=session.dual_ready.clone().context("wire3 READY absent")?;
            ensure!(!abort.load(Ordering::Acquire),"wire3 cancelled after READY");
            check_tree(&plan.runtime,&plan.expected_runtime,None)?;
            let readback=crate::telemetry::query_egpu_nvidia_smi();
            ensure!(readback.present&&readback.telemetry_ok&&readback.uuid==plan.uuid&&readback.compute_capability=="12.0"&&readback.vram_free_mib.is_some_and(|v|v>=reserve.max(NORMAL_MIB)),"wire3 post-start device reserve/UUID mismatch");
            Ok(d)
        })();
        let ready=match checked{Ok(d)=>d,Err(e)=>{
            if let Err(clean)=session.stop(){std::mem::forget(plan.clone());return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("wire3 startup {e:#}; cleanup {clean:#}"))));}
            return Err(e);
        }};
        Ok(Self::from_verified_session(plan,session,ready,ctx,reserve))
    }
    fn from_verified_session(plan:Arc<DualLaunchPlanV3>,session:StdioSession,ready:DualReady,ctx:u32,reserve:u32)->Self{
        Self{plan,flag:session.reader_alive.clone(),session:Mutex::new(session),ready,proof:Mutex::new(None),quarantined:AtomicBool::new(false),ctx,reserve:reserve.max(NORMAL_MIB)}
    }
    pub(crate) fn alive(&self)->bool{self.flag.load(Ordering::Acquire)&&self.session.try_lock().map(|mut s|s.alive()).unwrap_or(true)}
    pub(crate) fn stop_checked(&self)->Result<()>{
        let result=self.session.lock().stop();
        if result.is_err()&&!self.quarantined.swap(true,Ordering::AcqRel){std::mem::forget(self.plan.clone());}
        result
    }
    pub(crate) fn status(&self)->Value{
        let alive=self.alive();let proof=self.proof.lock().clone();
        json!({"stdio_wire_version":3,"cuda_tail_abi":2,"native_ready":alive,"native_terminal_verified":alive&&proof.is_some(),
            "historical_terminal_verified":proof.is_some(),"persistent_transport":true,"native_hardware_qualified":ABI3_NATIVE_REAL_HARDWARE_QUALIFIED,
            "runtime_manifest_sha256":self.plan.runtime_digest,"model_manifest_sha256":self.plan.model_digest,
            "physical_cuda_uuid":self.ready.uuid,"context":self.ctx,"reserve_mib":self.reserve,
            "last_native_terminal":proof.map(|d|json!({"forward_calls":d.forward_calls,"position":d.pos,"free_bytes":d.free_bytes})),
            "scope":"correlated_native_receipt_not_hardware_or_quality_acceptance"})
    }
    pub(crate) fn generate(&self,req:&GenRequest,cancel:&AtomicBool,mut on_token:impl FnMut(i32)->Result<()>)->Result<DualResult>{
        validate_request(req,self.ctx)?;ensure!(self.alive(),"wire3 persistent worker not alive");
        let mut s=self.session.lock();*self.proof.lock()=None;
        let ids=req.prompt_ids.iter().map(|&i|i as u32).collect::<Vec<_>>();
        let receipt=s.generate_greedy(&ids,req.max_tokens,Duration::from_secs(600),Some(cancel),|i|on_token(i as i32))?;
        let proof=s.last_dual_done.clone().context("wire3 terminal receipt missing")?;
        let last=s.last_token().context("wire3 final token missing")?;
        let finish=if EOS.contains(&(last as i32)){"stop"}else{"length"};*self.proof.lock()=Some(proof.clone());
        Ok(DualResult{receipt,proof,finish})
    }
}
impl Drop for StrictDualWorkerV3{fn drop(&mut self){if let Err(e)=self.stop_checked(){eprintln!("wire3 checked owned cleanup unverified: {e:#}");}}}

#[cfg(test)]
#[path="dual_gguf_v3_launch_tests.rs"]
mod tests;
