//! Disk KV cache inspector/evict/clear, paged KV stderr parser, and session prefix manager.
//! Ported from `nova_session_cache.py` and disk KV helpers in `mte_server.py`.

use std::sync::LazyLock;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use anyhow::{bail, ensure, Context, Result};
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{Read, Write, ErrorKind};
use std::path::Component;

static KV_L0_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"KV_L0_HIT\s+reused=(\d+)\s+suffix=(\d+)").unwrap());
static KV_L1_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"KV_L1_HIT\s+reused=(\d+)\s+suffix=(\d+)").unwrap());
static KV_L2_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"KV_PREFIX_HIT\s+reused=(\d+)\s+suffix=(\d+)").unwrap());
static KV_STATS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"KV_CACHE_STATS\s+l0_hits=(\d+)\s+l0_reused=(\d+)\s+",
        r"l1_hits=(\d+)\s+l1_reused=(\d+)\s+l1_ckpts=(\d+)\s+",
        r"l1_used_bytes=(\d+)\s+l1_logical_bytes=(\d+)\s+l1_evictions=(\d+)\s+",
        r"async_written=(\d+)\s+async_pending=(\d+)\s+async_failed=(\d+)"
    ))
    .unwrap()
});
static KV_PAGED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([a-zA-Z_][a-zA-Z0-9_]*)=([0-9]+(?:\.[0-9]+)?)").unwrap());

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KvHitInfo {
    pub tier: String,
    pub reused_tokens: u64,
    pub suffix_tokens: u64,
}

pub fn parse_kv_stderr_line(line: &str) -> Option<KvHitInfo> {
    if let Some(c) = KV_L0_RE.captures(line) {
        return Some(KvHitInfo {
            tier: "l0".into(),
            reused_tokens: c[1].parse().ok()?,
            suffix_tokens: c[2].parse().ok()?,
        });
    }
    if let Some(c) = KV_L1_RE.captures(line) {
        return Some(KvHitInfo {
            tier: "l1".into(),
            reused_tokens: c[1].parse().ok()?,
            suffix_tokens: c[2].parse().ok()?,
        });
    }
    if let Some(c) = KV_L2_RE.captures(line) {
        return Some(KvHitInfo {
            tier: "l2".into(),
            reused_tokens: c[1].parse().ok()?,
            suffix_tokens: c[2].parse().ok()?,
        });
    }
    None
}

pub fn parse_kv_stats_line(line: &str) -> Option<BTreeMap<String, u64>> {
    let c = KV_STATS_RE.captures(line)?;
    let keys = [
        "l0_hits",
        "l0_reused",
        "l1_hits",
        "l1_reused",
        "l1_ckpts",
        "l1_used_bytes",
        "l1_logical_bytes",
        "l1_evictions",
        "async_written",
        "async_pending",
        "async_failed",
    ];
    let mut map = BTreeMap::new();
    for (i, k) in keys.iter().enumerate() {
        map.insert((*k).to_string(), c[i + 1].parse().ok()?);
    }
    Some(map)
}

/// Parse `KV_PAGED used_mib=... blocks=...` diagnostic lines from `maxnova-igpu-engine.exe` stderr.
pub fn parse_kv_paged_line(line: &str) -> Option<BTreeMap<String, serde_json::Value>> {
    if !line.starts_with("KV_PAGED") {
        return None;
    }
    let mut out = BTreeMap::new();
    for cap in KV_PAGED_RE.captures_iter(line) {
        let key = cap[1].to_string();
        let val_s = &cap[2];
        if val_s.contains('.') {
            if let Ok(f) = val_s.parse::<f64>() {
                out.insert(key, serde_json::json!(f));
            }
        } else if let Ok(n) = val_s.parse::<u64>() {
            out.insert(key, serde_json::json!(n));
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

pub fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

pub fn compute_prefix_key(tokens: &[i32]) -> String {
    let mut hasher = Sha256::new();
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    let hex_s = hex::encode(hasher.finalize());
    hex_s[..16].to_string()
}

#[derive(Debug, Clone)]
struct SessionSlot {
    session_id: String,
    tokens: Vec<i32>,
    last_access: Instant,
    turn_count: u64,
    total_reused_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionPrefixSummary {
    pub sessions: usize,
    pub active_session_id: Option<String>,
    pub l0_predicted_hits: u64,
    pub l1_predicted_hits: u64,
    pub predicted_misses: u64,
}

/// Tracks active multi-turn sessions to predict L0/L1 KV cache reuse.
pub struct SessionPrefixManager {
    max_sessions: usize,
    min_persist_tokens: usize,
    slots: VecDeque<SessionSlot>,
    active_session_id: Option<String>,
    pub l0_predicted_hits: u64,
    pub l1_predicted_hits: u64,
    pub predicted_misses: u64,
}

impl SessionPrefixManager {
    pub fn new(max_sessions: usize, min_persist_tokens: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            min_persist_tokens: min_persist_tokens.max(1),
            slots: VecDeque::new(),
            active_session_id: None,
            l0_predicted_hits: 0,
            l1_predicted_hits: 0,
            predicted_misses: 0,
        }
    }

    pub fn plan_request(&mut self, session_id: &str, prompt_tokens: &[i32]) -> (&'static str, usize) {
        let sid = if session_id.is_empty() { "default" } else { session_id };
        if self.active_session_id.as_deref() == Some(sid) {
            if let Some(slot) = self.slots.iter().find(|s| s.session_id == sid) {
                if !slot.tokens.is_empty()
                    && prompt_tokens.len() > slot.tokens.len()
                    && prompt_tokens[..slot.tokens.len()] == slot.tokens[..]
                {
                    self.l0_predicted_hits += 1;
                    return ("l0", slot.tokens.len());
                }
            }
        }
        let mut best_lcp = 0usize;
        for slot in &self.slots {
            let mut lcp = longest_common_prefix(&slot.tokens, prompt_tokens);
            if lcp >= prompt_tokens.len() {
                lcp = prompt_tokens.len().saturating_sub(1);
            }
            if lcp > best_lcp {
                best_lcp = lcp;
            }
        }
        if best_lcp >= 64 {
            self.l1_predicted_hits += 1;
            return ("l1", best_lcp);
        }
        self.predicted_misses += 1;
        ("none", 0)
    }

    pub fn record_turn_end(
        &mut self,
        session_id: &str,
        committed_tokens: &[i32],
        reused_tokens: u64,
    ) -> bool {
        let sid = if session_id.is_empty() { "default" } else { session_id };
        let prev_len;
        if let Some(pos) = self.slots.iter().position(|s| s.session_id == sid) {
            let mut slot = self.slots.remove(pos).unwrap();
            prev_len = slot.tokens.len();
            slot.tokens = committed_tokens.to_vec();
            slot.last_access = Instant::now();
            slot.turn_count += 1;
            slot.total_reused_tokens += reused_tokens;
            self.slots.push_back(slot);
        } else {
            prev_len = 0;
            self.slots.push_back(SessionSlot {
                session_id: sid.to_string(),
                tokens: committed_tokens.to_vec(),
                last_access: Instant::now(),
                turn_count: 1,
                total_reused_tokens: reused_tokens,
            });
        }
        self.active_session_id = Some(sid.to_string());
        while self.slots.len() > self.max_sessions {
            self.slots.pop_front();
        }
        committed_tokens.len() >= self.min_persist_tokens
            && (committed_tokens.len().saturating_sub(prev_len) >= self.min_persist_tokens
                || prev_len == 0)
    }

    pub fn reset_active(&mut self) {
        self.active_session_id = None;
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.active_session_id = None;
    }

    pub fn summary(&self) -> SessionPrefixSummary {
        SessionPrefixSummary {
            sessions: self.slots.len(),
            active_session_id: self.active_session_id.clone(),
            l0_predicted_hits: self.l0_predicted_hits,
            l1_predicted_hits: self.l1_predicted_hits,
            predicted_misses: self.predicted_misses,
        }
    }
}

// Ownership is a local safety boundary, not authentication against a
// malicious same-user process. The caller supplies a trusted authorized root
// and stable owner identity, never an HTTP/user-config supplied "root".
const MARKER:&str=".maxnova-owned-kv-v1.json";
const MAX_MARKER_BYTES:u64=8192;
const MAX_ENTRIES:usize=1_000_000;

#[derive(Debug, Clone, Copy, Serialize, Deserialize,PartialEq,Eq)]
struct FileId {volume:u64,node:u64}
fn plain_metadata(m:&Metadata, directory:bool)->Result<()>{
    ensure!(!m.file_type().is_symlink(),"cache path is a symlink");
    #[cfg(windows)] {
        use std::os::windows::fs::MetadataExt;
        ensure!(m.file_attributes()&0x400==0,"cache path is a reparse point");
    }
    ensure!(if directory{m.is_dir()}else{m.is_file()},"unexpected cache file type");
    Ok(())
}
fn handle_id(file:&File)->Result<(FileId,u64)>{
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        let m=file.metadata()?;
        return Ok((FileId{volume:m.dev(),node:m.ino()},m.nlink()));
    }
    #[cfg(windows)] {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle,BY_HANDLE_FILE_INFORMATION};
        let mut x:BY_HANDLE_FILE_INFORMATION=unsafe{std::mem::zeroed()};
        ensure!(unsafe{GetFileInformationByHandle(file.as_raw_handle() as _,&mut x)}!=0,"cannot verify cache file identity: {}",std::io::Error::last_os_error());
        ensure!(x.dwFileAttributes&0x400==0,"cache handle is a reparse point");
        let node=(u64::from(x.nFileIndexHigh)<<32)|u64::from(x.nFileIndexLow);
        ensure!(node!=0,"invalid cache file identity");
        return Ok((FileId{volume:u64::from(x.dwVolumeSerialNumber),node},u64::from(x.nNumberOfLinks)));
    }
    #[cfg(not(any(unix,windows)))]{let _=file;bail!("cache identity unsupported on this platform")}
}
fn absolute_clean(path:&Path)->Result<()>{
    ensure!(path.is_absolute(),"cache path must be absolute");
    for c in path.components(){
        ensure!(!matches!(c,Component::ParentDir|Component::CurDir),"cache path contains relative traversal");
        #[cfg(windows)] if let Component::Prefix(p)=c {
            use std::path::Prefix;
            ensure!(matches!(p.kind(),Prefix::Disk(_)|Prefix::VerbatimDisk(_)),"cache path must be local drive");
        }
    }
    Ok(())
}
fn open_dir(path:&Path)->Result<File>{
    let before=fs::symlink_metadata(path)?;plain_metadata(&before,true)?;
    let mut opts=OpenOptions::new();opts.read(true);
    #[cfg(target_os="linux")] {use std::os::unix::fs::OpenOptionsExt;opts.custom_flags(0x10000|0x20000|0x80000);}
    #[cfg(windows)] {use std::os::windows::fs::OpenOptionsExt;
        // Backup semantics + open the reparse point itself. Do not share
        // deletion on directory ancestors: prevents substitution by rename.
        opts.custom_flags(0x02000000|0x00200000).share_mode(1|2);}
    #[cfg(not(any(windows,target_os="linux")))] bail!("safe owned cache operations only supported on Windows and Linux");
    let f=opts.open(path)?;
    plain_metadata(&f.metadata()?,true)?;
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        let now=f.metadata()?;
        ensure!(before.dev()==now.dev()&&before.ino()==now.ino(),"cache directory replaced");
    }
    Ok(f)
}
fn anchored_path(f:&File, physical:&Path)->PathBuf{
    #[cfg(target_os="linux")] {
        use std::os::fd::AsRawFd;
        let _=physical;
        PathBuf::from(format!("/proc/self/fd/{}",f.as_raw_fd()))
    }
    #[cfg(not(target_os="linux"))] {let _=f;physical.to_path_buf()}
}
struct DirNode {file:File, canonical:PathBuf,id:FileId}
impl DirNode {
    fn open(path:&Path)->Result<Self>{
        let file=open_dir(path)?;
        let canonical=fs::canonicalize(anchored_path(&file,path))?;
        let (id,_)=handle_id(&file)?;
        Ok(Self{file,canonical,id})
    }
    fn anchor(&self)->PathBuf{anchored_path(&self.file,&self.canonical)}
    fn validate(&self)->Result<()>{
        ensure!(fs::canonicalize(self.anchor())?==self.canonical,"cache directory moved/replaced");
        let (id,_)=handle_id(&self.file)?;
        ensure!(id==self.id,"cache directory identity changed");
        plain_metadata(&fs::symlink_metadata(&self.canonical)?,true)
    }
}
struct DirLease {nodes:Vec<DirNode>,root_index:usize}
impl DirLease{
    // Open every ancestor without following links. On Linux resolve each
    // child through a held parent FD, not through the changeable pathname.
    // On Windows all ancestor handles deny delete sharing until operations end.
    fn acquire(root:&Path,dir:&Path,create:bool)->Result<Self>{
        absolute_clean(root)?;absolute_clean(dir)?;
        let rel=dir.strip_prefix(root).context("cache must be under authorized candidate root")?;
        ensure!(!rel.as_os_str().is_empty(),"cannot use candidate root itself as cache");
        let mut root_components=root.components().peekable();
        let mut base=PathBuf::new();
        while root_components.peek().is_some_and(|c|matches!(c,Component::RootDir|Component::Prefix(_))){
            base.push(root_components.next().unwrap().as_os_str());
        }
        ensure!(base.is_absolute(),"invalid cache path root");
        let mut nodes=vec![DirNode::open(&base)?];
        for c in root_components{
            let Component::Normal(name)=c else{bail!("invalid candidate path component")};
            let child=nodes.last().unwrap().anchor().join(name);
            nodes.push(DirNode::open(&child)?);
        }
        let root_index=nodes.len()-1;
        for c in rel.components(){
            let Component::Normal(name)=c else{bail!("invalid cache subdirectory")};
            let child=nodes.last().unwrap().anchor().join(name);
            match fs::symlink_metadata(&child) {
                Ok(m)=>plain_metadata(&m,true)?,
                Err(e) if e.kind()==ErrorKind::NotFound && create=>{
                    fs::create_dir(&child).context("create dedicated cache directory")?;
                }
                Err(e)=>return Err(e.into()),
            }
            nodes.push(DirNode::open(&child)?);
        }
        let lease=Self{nodes,root_index};
        lease.validate()?;
        ensure!(lease.dir().canonical.starts_with(&lease.root().canonical) && lease.dir().canonical!=lease.root().canonical,"resolved cache outside authorized root");
        Ok(lease)
    }
    fn root(&self)->&DirNode{&self.nodes[self.root_index]}
    fn dir(&self)->&DirNode{self.nodes.last().unwrap()}
    fn validate(&self)->Result<()>{
        // If an ancestor was renamed, even a held Linux descriptor is not
        // accepted for new work. Delete still addresses only this descriptor.
        for n in &self.nodes{n.validate()?;}Ok(())
    }
}
fn open_plain(path:&Path,delete:bool)->Result<(File,FileId,Metadata)>{
    let before=fs::symlink_metadata(path)?;plain_metadata(&before,false)?;
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        ensure!(before.nlink()==1,"linked cache file");
    }
    let mut opts=OpenOptions::new();opts.read(true);
    #[cfg(target_os="linux")] {
        use std::os::unix::fs::OpenOptionsExt;
        let _=delete;opts.custom_flags(0x20000|0x800|0x80000);
    }
    #[cfg(windows)] {
        use std::os::windows::fs::OpenOptionsExt;
        // Open final component without following a link and deny writes and
        // rename/delete by other handles. For mutation request DELETE access.
        opts.custom_flags(0x00200000).share_mode(1);
        if delete{opts.access_mode(0x80000000|0x00010000);}
    }
    let f=opts.open(path)?;let meta=f.metadata()?;plain_metadata(&meta,false)?;
    let(id,links)=handle_id(&f)?;ensure!(links==1,"linked cache file");
    #[cfg(unix)]{
        use std::os::unix::fs::MetadataExt;
        ensure!(before.dev()==meta.dev()&&before.ino()==meta.ino(),"cache file replaced");
    }
    Ok((f,id,meta))
}
#[derive(Debug,Clone,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
struct Marker {version:u32,owner:String,root:String,dir:String,root_id:FileId,dir_id:FileId}
impl Marker{
    fn expected(lease:&DirLease,owner:&str)->Result<Self>{
        ensure!(!owner.is_empty()&&owner.len()<=1024&&!owner.contains('\0'),"invalid cache owner");
        let root=lease.root();let dir=lease.dir();
        Ok(Self{version:1,owner:owner.to_owned(),
            root:root.canonical.to_str().context("non-Unicode candidate root")?.to_owned(),
            dir:dir.canonical.to_str().context("non-Unicode cache path")?.to_owned(),
            root_id:root.id,dir_id:dir.id})
    }
}
fn read_marker(lease:&DirLease)->Result<Marker>{
    let (f,_,meta)=open_plain(&lease.dir().anchor().join(MARKER),false)?;
    ensure!(meta.len()<=MAX_MARKER_BYTES,"invalid cache marker size");
    let mut data=Vec::new();f.take(MAX_MARKER_BYTES+1).read_to_end(&mut data)?;
    ensure!(data.len() as u64<=MAX_MARKER_BYTES,"invalid cache marker size");
    Ok(serde_json::from_slice(&data).context("invalid owned cache marker")?)
}
fn verify_marker(lease:&DirLease,expected:&Marker)->Result<()>{
    lease.validate()?;
    // A copied marker is not proof of the newly opened directory. Rebuild
    // the binding from ACTUAL held root + cache handles on every check,
    // including existing OwnedDiskCache values and native lease reuse.
    ensure!(Marker::expected(lease,&expected.owner)?==*expected,"actual cache root/directory identity changed");
    ensure!(read_marker(lease)?==*expected,"cache owner/path/file identity marker does not match");
    Ok(())
}

#[derive(Debug, Clone)]
pub struct OwnedDiskCache{root:PathBuf,dir:PathBuf,marker:Marker}
/// Keep this guard until the exact native worker Job is confirmed stopped
/// (or retain until candidate shutdown). Windows holds ancestor no-delete
/// handles through activation; Linux protects management operations by FD
/// but a hostile same-user rename while native uses lexical paths remains
/// outside the portable guarantee. Never expose untrusted mutable paths.
pub struct NativeCacheLease {lease:DirLease,binding:OwnedDiskCache}
impl NativeCacheLease{
    pub fn path(&self)->&Path{self.binding.path()}
    pub fn verify(&self,backend:&str)->Result<()>{
        validate_native_contents(&self.lease,&self.binding.marker,backend)
    }
}

impl OwnedDiskCache{
    /// Claim only a dedicated empty subdirectory under a trusted candidate
    /// root, or reopen an already-owned exact match. Never adopt legacy or
    /// unmarked nonempty directories and never accept a client-supplied root.
    pub fn claim(root:&Path,dir:&Path,owner:&str)->Result<Self>{
        let lease=DirLease::acquire(root,dir,true)?;
        let marker=Marker::expected(&lease,owner)?;
        let path=lease.dir().anchor().join(MARKER);
        match fs::symlink_metadata(&path){
            Ok(_)=>verify_marker(&lease,&marker)?,
            Err(e) if e.kind()==ErrorKind::NotFound=>{
                ensure!(fs::read_dir(lease.dir().anchor())?.next().is_none(),"refuse unmarked nonempty cache directory");
                lease.validate()?;
                let mut opts=OpenOptions::new();opts.write(true).create_new(true);
                #[cfg(target_os="linux")] {use std::os::unix::fs::OpenOptionsExt;opts.mode(0o600).custom_flags(0x20000|0x80000);}
                #[cfg(windows)] {use std::os::windows::fs::OpenOptionsExt;opts.custom_flags(0x00200000).share_mode(0);}
                let data=serde_json::to_vec(&marker)?;
                ensure!(data.len() as u64+1<=MAX_MARKER_BYTES,"cache marker exceeds bound");
                let mut f=opts.open(&path)?;
                f.write_all(&data)?;f.write_all(b"\n")?;f.sync_all()?;drop(f);
                verify_marker(&lease,&marker)?;
            }
            Err(e)=>return Err(e.into()),
        }
        Ok(Self{root:root.to_owned(),dir:dir.to_owned(),marker})
    }
    /// Non-creating check used by inspection and all management actions.
    pub fn open(root:&Path,dir:&Path,owner:&str)->Result<Self>{
        let lease=DirLease::acquire(root,dir,false)?;
        let marker=Marker::expected(&lease,owner)?;
        verify_marker(&lease,&marker)?;
        Ok(Self{root:root.to_owned(),dir:dir.to_owned(),marker})
    }
    pub fn path(&self)->&Path{&self.dir}
    fn lease(&self)->Result<DirLease>{
        let lease=DirLease::acquire(&self.root,&self.dir,false)?;
        verify_marker(&lease,&self.marker)?;Ok(lease)
    }
}
#[derive(Clone,Copy)]
enum Kind{Chunk(u64),Mtp(u64),Checkpoint(u32,u64),Basalt(u64,u64,u32)}
impl Kind{fn basalt(self)->bool{matches!(self,Self::Basalt(..))}}
fn exact_hex(s:&str)->Option<u64>{
    if s.len()==16&&s.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b)){
        u64::from_str_radix(s,16).ok()
    }else{None}
}
fn known_name(name:&str)->Option<Kind>{
    if let Some(key)=name.strip_prefix("c_").and_then(|n|n.strip_suffix(".kvc")).and_then(exact_hex){return Some(Kind::Chunk(key));}
    if let Some(key)=name.strip_prefix("m_").and_then(|n|n.strip_suffix(".kvm")).and_then(exact_hex){return Some(Kind::Mtp(key));}
    if let Some((n,key))=name.strip_prefix("k_").and_then(|n|n.strip_suffix(".kck")).and_then(|n|n.split_once('_')){
        let v=n.parse::<u32>().ok()?;
        if v>0&&v<(1<<24)&&n==v.to_string(){return Some(Kind::Checkpoint(v,exact_hex(key)?));}
    }
    // Exact v0.11.0 MIT Basalt conversation_store_format writer names:
    // identity-key.bcs, identity-b<key>.bcs, identity-s<key>.bcs.
    if let Some((identity,key))=name.strip_suffix(".bcs").and_then(|n|n.split_once('-')){
        let ident=exact_hex(identity)?;
        let(k,kind)=if key.len()==17&&key.starts_with('b'){(&key[1..],1)}
            else if key.len()==17&&key.starts_with('s'){(&key[1..],2)}else{(key,0)};
        return Some(Kind::Basalt(ident,exact_hex(k)?,kind));
    }
    None
}
// Recognize real r6 header magic and embedded filename identity, not simply
// extensions. These are producer layouts (51_host_cfg.inc ChHdr/CkHdr).
// No documented producer filename contract was found for old .mnkv/.conv,
// therefore these, tmp, damaged/foreign files and subdirectories are preserved.
fn row_bytes(tag:i32)->Option<u64>{
    // 05_config.inc: kv_format_row_bytes and native block sizeof checks.
    match tag {2|16=>Some(1024),4=>Some(2048),8=>Some(544),32=>Some(320),_=>None}
}
fn index_block_bytes(tag:i32)->Option<u64>{match tag{0=>Some(0),1=>Some(512),2=>Some(132),_=>None}}
fn valid_header(f:&mut File,size:u64,k:Kind)->bool{
    let mut h=[0u8;336];
    let need=match k{Kind::Checkpoint(..)=>128,Kind::Basalt(..)=>336,_=>48};
    if f.read_exact(&mut h[..need]).is_err(){return false;}
    let u64at=|i:usize|u64::from_le_bytes(h[i..i+8].try_into().unwrap());
    let i32at=|i:usize|i32::from_le_bytes(h[i..i+4].try_into().unwrap());
    match k{
        Kind::Chunk(key)|Kind::Mtp(key)=>{
            let mtp=matches!(k,Kind::Mtp(_));
            let magic=if mtp{b"GDKVM1\0\0"}else{b"GDKVC1\0\0"};
            let (nl,kvb,ik,look)=(i32at(32),i32at(36),i32at(40),i32at(44));
            let (Some(rb),Some(ib))=(row_bytes(kvb),index_block_bytes(ik))else{return false;};
            // ChHdr exactly 1072 bytes; body = nl*(K,V 256 rows +64 index blocks).
            &h[..8]==magic&&u64at(8)==key&&
                ((mtp&&nl==1&&look>=0)||(!mtp&&(1..=64).contains(&nl)&&look== -1))&&
                size==1072+nl as u64*(512*rb+64*ib)
        }
        Kind::Checkpoint(n,id)=>{
            let(nh,nc,nl,kvb,ring,mtp,mtp_pos,nik,ik,mkvb)=(
                i32at(40),i32at(44),i32at(48),i32at(52),i32at(56),i32at(60),i32at(64),i32at(68),i32at(72),i32at(76));
            if &h[..8]!=b"GDKCK1\0\0"||u64at(24)!=id||nh!=n as i32||
                nh<=0||nh>=(1<<24)||nc!=(nh-1)/256||!(1..=64).contains(&nl)||
                !(0..=8).contains(&ring)||!(0..=1).contains(&mtp)||!(0..=128).contains(&nik)||
                (mtp==1&&(nl<2||mtp_pos<0||mtp_pos>nh))||(mtp==0&&mtp_pos!=0){return false;}
            let(Some(rb),Some(mrb),Some(ib))=(row_bytes(kvb),row_bytes(if mkvb==0{kvb}else{mkvb}),index_block_bytes(ik))else{return false;};
            // CkHdr exactly 128 bytes. Reproduce ck_sane bounds and ck_body_b;
            // u128 prevents wrap. Header structure only, not a payload checksum.
            let mut extra=0u128;
            for off in (80..128).step_by(8){
                let len=u64at(off);if len>=(1u64<<36){return false;}extra+=u128::from(len);
            }
            let nt=(nh-nc*256) as u128;let ib=nik as u128*u128::from(ib);
            let body=nc as u128*16+nt*4+extra+(nl-mtp) as u128*(2*nt*u128::from(rb)+ib)
                +mtp as u128*(2*nt*u128::from(mrb)+ib);
            u128::from(size)==128+body
        }
        // Basalt v0.11 Header (336 bytes) and file layout. For kind 0 the
        // filename's snapshot key folds checkpoint metadata into header.key,
        // so equality is ONLY valid for block/state kinds 1/2. Validate the
        // identity and bounded table/hash geometry; no unbounded body reads.
        Kind::Basalt(identity,key,kind)=>{
            let sections=i32at(272);
            let align=|n:u128|(n+4095)&!4095u128;
            let table_at=u128::from(u64at(280));let table_bytes=u128::from(u64at(288));
            let hash_at=u128::from(u64at(296));let hash_count=u128::from(u64at(304));
            size>=8192&&size%4096==0&&u64at(48)==size&&&h[..8]==b"BASALTCV"&&
                i32at(8)==2&&i32at(12)==4096&&i32at(16)==kind as i32&&
                u64at(24)==identity&&(kind==0||u64at(32)==key)&&
                (1..=100000).contains(&sections)&&table_at==4096&&table_bytes==sections as u128*96&&
                hash_at==align(table_at+table_bytes)&&align(hash_at+hash_count*8)<=u128::from(size)
        }
    }
}
// Only the proven Basalt v0.11 lock namespace: a plain .shared directory
// with regular, single-link, zero-byte lock and/or writer files. No deletion.
fn valid_shared(lease:&DirLease)->Result<()> {
    let dir=DirNode::open(&lease.dir().anchor().join(".shared"))?;
    for e in fs::read_dir(dir.anchor())?{
        let e=e?;let n=e.file_name();
        ensure!(n=="lock"||n=="writer","unrecognized Basalt shared entry");
        let(_,_,m)=open_plain(&dir.anchor().join(n),false)?;
        ensure!(m.len()==0,"nonempty Basalt lock metadata");
    }
    dir.validate()
}
struct Entry {name:String,id:FileId,size:u64,modified:SystemTime,kind:Kind}
struct Scan{entries:Vec<Entry>,skipped:u64,known_bytes:u64,has_shared:bool}
fn scan(lease:&DirLease,marker:&Marker)->Result<Scan>{
    verify_marker(lease,marker)?;
    let mut out=Scan{entries:Vec::new(),skipped:0,known_bytes:0,has_shared:false};
    for (i,e) in fs::read_dir(lease.dir().anchor())?.enumerate(){
        ensure!(i<MAX_ENTRIES,"cache directory entry limit");
        let e=e?;let name=e.file_name();
        if name==MARKER{continue;}
        if name==".shared"{
            if valid_shared(lease).is_ok(){out.has_shared=true;}else{out.skipped+=1;}
            continue;
        }
        let Some(name)=name.to_str() else{out.skipped+=1;continue;};
        let Some(k)=known_name(name) else{out.skipped+=1;continue;};
        let path=lease.dir().anchor().join(name);
        let Ok((mut f,id,m))=open_plain(&path,false) else{out.skipped+=1;continue;};
        let Ok(modified)=m.modified() else{out.skipped+=1;continue;};
        if !valid_header(&mut f,m.len(),k){out.skipped+=1;continue;}
        out.known_bytes=out.known_bytes.checked_add(m.len()).context("cache size overflow")?;
        out.entries.push(Entry{name:name.to_owned(),id,size:m.len(),modified,kind:k});
    }
    verify_marker(lease,marker)?;
    Ok(out)
}
fn validate_native_contents(lease:&DirLease,marker:&Marker,backend:&str)->Result<()>{
    ensure!(matches!(backend,"gguf"|"basalt"|"basalt-v0.11"),"unknown cache backend");
    let s=scan(lease,marker)?;
    ensure!(s.skipped==0,"cache contains unverified entry/format; refuse native startup");
    match backend {
        "gguf"=>ensure!(s.entries.iter().all(|e|!e.kind.basalt())&&!s.has_shared,
            "cross-backend content; refuse GGUF native startup"),
        "basalt-v0.11"=>ensure!(s.entries.iter().all(|e|e.kind.basalt()),
            "cross-backend content; refuse Basalt native startup"),
        "basalt"=>ensure!(s.entries.is_empty()&&!s.has_shared,
            "Basalt binary format unverified; only fresh owned empty cache may start"),
        _=>unreachable!(),
    }
    Ok(())
}
fn remove_owned_file(lease:&DirLease,marker:&Marker,e:&Entry)->Result<()>{
    verify_marker(lease,marker)?;
    let path=lease.dir().anchor().join(&e.name);
    let(mut f,id,m)=open_plain(&path,true)?;
    ensure!(id==e.id&&m.len()==e.size&&m.modified()?==e.modified,"cache file changed before deletion");
    let k=known_name(&e.name).context("cache name invalidated")?;
    ensure!(valid_header(&mut f,m.len(),k),"cache header changed");
    verify_marker(lease,marker)?;
    let(cur,links)=handle_id(&f)?;
    ensure!(cur==e.id&&links==1,"cache file identity/link count changed");
    #[cfg(target_os="linux")]{
        use std::os::unix::fs::MetadataExt;
        let m=fs::symlink_metadata(&path)?;plain_metadata(&m,false)?;
        ensure!(m.dev()==id.volume&&m.ino()==id.node&&m.nlink()==1,"cache entry replaced");
        // Parent is the held directory FD; unlink never follows a replaced
        // final symlink. A hostile same-user in-directory name swap between
        // last lstat and unlink cannot be made perfectly atomic portably.
        fs::remove_file(&path)?;
    }
    #[cfg(windows)]{
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{SetFileInformationByHandle,FileDispositionInfo,FILE_DISPOSITION_INFO};
        let d=FILE_DISPOSITION_INFO{DeleteFile:1};
        ensure!(unsafe{SetFileInformationByHandle(f.as_raw_handle() as _,FileDispositionInfo,&d as *const _ as _,std::mem::size_of_val(&d) as u32)}!=0,"cache delete failed: {}",std::io::Error::last_os_error());
    }
    drop(f);
    match fs::symlink_metadata(&path){Err(e) if e.kind()==ErrorKind::NotFound=>Ok(()),_=>bail!("cache removal could not be confirmed")}
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskKvCacheInfo{
    pub ok:bool,pub error:Option<String>,pub enabled:bool,pub dir:String,pub exists:bool,
    pub file_count:u64,pub size_mb:f64,pub size_bytes:u64,pub quota_mib:u32,pub quota_bytes:u64,pub usage_pct:f64,
    pub gguf_files:u64,pub gguf_bytes:u64,pub basalt_files:u64,pub basalt_bytes:u64,
    pub unified:bool,pub legacy_dirs:Vec<String>,pub unverified_entries:u64,pub coverage_complete:bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvictResult{
    pub ok:bool,pub error:Option<String>,pub dir:String,pub quota_mib:u32,pub evicted_files:u64,pub evicted_bytes:u64,
    pub remaining_bytes:u64,pub unverified_entries:u64,pub coverage_complete:bool,pub quota_met:bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearResult{
    pub ok:bool,pub error:Option<String>,pub dir:String,pub scope:String,pub removed_files:u64,pub freed_bytes:u64,
    pub freed_mb:f64,pub unverified_entries:u64,pub coverage_complete:bool,
}
fn mib(n:u64)->f64{((n as f64/1048576.0)*100.0).round()/100.0}
const UNSUPPORTED:&str="unverified entries preserved; only proven r6 GGUF and Basalt v0.11 BCS v2 cache formats are supported";
impl OwnedDiskCache{
    pub fn info(&self,enabled:bool,quota_mib:u32)->Result<DiskKvCacheInfo>{
        let lease=self.lease()?;let s=scan(&lease,&self.marker)?;
        let q=u64::from(quota_mib)*1048576;let complete=s.skipped==0;
        let b=s.entries.iter().filter(|e|e.kind.basalt()).count() as u64;
        let bb=s.entries.iter().filter(|e|e.kind.basalt()).map(|e|e.size).sum::<u64>();
        Ok(DiskKvCacheInfo{ok:complete,error:(!complete).then(||UNSUPPORTED.into()),enabled,dir:self.dir.to_string_lossy().into_owned(),
            exists:true,file_count:s.entries.len() as u64,size_mb:mib(s.known_bytes),size_bytes:s.known_bytes,
            quota_mib,quota_bytes:q,usage_pct:if q>0{((s.known_bytes as f64/q as f64)*10000.0).round()/100.0}else{0.0},
            gguf_files:s.entries.len() as u64-b,gguf_bytes:s.known_bytes-bb,basalt_files:b,basalt_bytes:bb,
            unified:false,legacy_dirs:Vec::new(),unverified_entries:s.skipped,coverage_complete:complete})
    }
    /// Mandatory before passing the path to a native writer, while holding
    /// the caller's exclusive lifecycle lock. Native r6/Basalt delete stale
    /// temp names themselves, so refuse *all* unknown entries rather than
    /// assume management operations' preservation policy applies to native.
    /// This validates the proven BCS v2 v0.11 format, not unknown v0.12
    /// formats. An empty correctly owned directory may be used for a new
    /// backend, but unknown files created later refuse reuse.
    pub fn acquire_for_native(&self,backend:&str)->Result<NativeCacheLease>{
        let lease=self.lease()?;
        validate_native_contents(&lease,&self.marker,backend)?;
        Ok(NativeCacheLease{lease,binding:self.clone()})
    }
    /// Immediate check only. Prefer acquire_for_native and keep the returned
    /// guard throughout native process lifetime.
    pub fn verify_for_native(&self,backend:&str)->Result<()>{
        self.acquire_for_native(backend).map(|_|())
    }
    /// Caller must ensure the worker and all native cache writers are stopped
    /// and no concurrent cache mutation is possible under its lifecycle lock.
    pub fn clear(&self,scope:&str)->Result<ClearResult>{
        let norm=scope.trim().to_ascii_lowercase();
        ensure!(matches!(norm.as_str(),"gguf"|"basalt"|"all"),"unknown cache clear scope");
        let lease=self.lease()?;let s=scan(&lease,&self.marker)?;
        let(mut removed,mut freed)=(0,0);
        let mut err=if s.skipped>0{Some(UNSUPPORTED.to_owned())}else{None};
        for e in &s.entries{
            if norm!="all" && e.kind.basalt()!=(norm=="basalt"){continue;}
            match remove_owned_file(&lease,&self.marker,e){
            Ok(())=>{removed+=1;freed+=e.size;},
            Err(x)=>{err=Some(format!("cache removal stopped: {x}"));break;}
        }}
        Ok(ClearResult{ok:err.is_none(),coverage_complete:s.skipped==0&&err.is_none(),error:err,
            dir:self.dir.to_string_lossy().into_owned(),scope:norm,removed_files:removed,freed_bytes:freed,freed_mb:mib(freed),unverified_entries:s.skipped})
    }
    /// Offline only; quota 0 disables eviction (not an instruction to erase).
    pub fn evict_lru(&self,quota_mib:u32)->Result<EvictResult>{
        let lease=self.lease()?;let mut s=scan(&lease,&self.marker)?;
        let q=u64::from(quota_mib)*1048576;let mut remain=s.known_bytes;
        let(mut files,mut freed)=(0,0);
        let mut err=if s.skipped>0{Some(UNSUPPORTED.to_owned())}else{None};
        s.entries.sort_by(|a,b|(a.modified,&a.name).cmp(&(b.modified,&b.name)));
        for e in &s.entries{
            if q==0||remain<=q{break;}
            if e.kind.basalt(){
                err=Some("Basalt selective eviction dependency order unverified; use explicit clear or native owned-store quota".into());
                continue;
            }
            match remove_owned_file(&lease,&self.marker,e){
                Ok(())=>{files+=1;freed+=e.size;remain-=e.size;},
                Err(x)=>{err=Some(format!("cache eviction stopped: {x}"));break;}
            }
        }
        let met=s.skipped==0&&(q==0||remain<=q)&&err.is_none();
        Ok(EvictResult{ok:err.is_none(),error:err,dir:self.dir.to_string_lossy().into_owned(),quota_mib,evicted_files:files,evicted_bytes:freed,
            remaining_bytes:remain,unverified_entries:s.skipped,coverage_complete:s.skipped==0&&met,quota_met:met})
    }
}
// Legacy call sites without trusted root/owner must be safe during migration.
// These never touch disk. Replace with OwnedDiskCache and surface the error.
pub fn get_disk_kv_cache_info(dir:&Path,_enabled:bool,quota_mib:u32)->DiskKvCacheInfo{
    DiskKvCacheInfo{ok:false,error:Some("owned cache binding required".into()),enabled:false,dir:dir.to_string_lossy().into_owned(),
        exists:false,file_count:0,size_mb:0.,size_bytes:0,quota_mib,quota_bytes:u64::from(quota_mib)*1048576,
        usage_pct:0.,gguf_files:0,gguf_bytes:0,basalt_files:0,basalt_bytes:0,unified:false,legacy_dirs:Vec::new(),unverified_entries:0,coverage_complete:false}
}
pub fn clear_disk_kv_cache(dir:&Path,scope:&str)->ClearResult{
    ClearResult{ok:false,error:Some("owned cache binding required".into()),dir:dir.to_string_lossy().into_owned(),
        scope:scope.to_owned(),removed_files:0,freed_bytes:0,freed_mb:0.,unverified_entries:0,coverage_complete:false}
}
pub fn evict_disk_kv_cache_lru(dir:&Path,quota_mib:u32)->EvictResult{
    EvictResult{ok:false,error:Some("owned cache binding required".into()),dir:dir.to_string_lossy().into_owned(),
        quota_mib,evicted_files:0,evicted_bytes:0,remaining_bytes:0,unverified_entries:0,coverage_complete:false,quota_met:false}
}

#[cfg(test)]
mod tests{
    use super::*;
    struct Sandbox(PathBuf);
    impl Sandbox{
        fn new()->Self{
            let p=std::env::temp_dir().join(format!("maxnova-owned-kv-test-{}",uuid::Uuid::new_v4()));
            fs::create_dir(&p).unwrap();
            Self(fs::canonicalize(p).unwrap())
        }
        fn root(&self)->&Path{&self.0}
        fn cache(&self)->PathBuf{self.0.join("kv-cache").join("gguf")}
        fn owned(&self)->OwnedDiskCache{OwnedDiskCache::claim(self.root(),&self.cache(),"test-owner-123").unwrap()}
    }
    impl Drop for Sandbox{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
    fn ch(path:&Path,key:u64,layers:u32){
        let mut data=vec![0u8;1072+layers as usize*512*320];
        data[..8].copy_from_slice(b"GDKVC1\0\0");data[8..16].copy_from_slice(&key.to_le_bytes());
        data[32..36].copy_from_slice(&layers.to_le_bytes());data[36..40].copy_from_slice(&32u32.to_le_bytes());
        data[44..48].copy_from_slice(&(-1i32).to_le_bytes());
        fs::write(path,data).unwrap();
    }
    fn ck(path:&Path,n:u32,id:u64){
        let mut data=vec![0u8;128+n as usize*4+n as usize*2*320];
        data[..8].copy_from_slice(b"GDKCK1\0\0");data[24..32].copy_from_slice(&id.to_le_bytes());
        data[40..44].copy_from_slice(&n.to_le_bytes());data[48..52].copy_from_slice(&1u32.to_le_bytes());
        data[52..56].copy_from_slice(&32u32.to_le_bytes());
        fs::write(path,data).unwrap();
    }
    fn bcs(path:&Path,identity:u64,key:u64,kind:u32){
        let mut data=vec![0u8;8192];data[..8].copy_from_slice(b"BASALTCV");
        data[8..12].copy_from_slice(&2u32.to_le_bytes());data[12..16].copy_from_slice(&4096u32.to_le_bytes());
        data[16..20].copy_from_slice(&kind.to_le_bytes());data[24..32].copy_from_slice(&identity.to_le_bytes());data[32..40].copy_from_slice(&key.to_le_bytes());
        data[48..56].copy_from_slice(&8192u64.to_le_bytes());data[272..276].copy_from_slice(&1u32.to_le_bytes());
        data[280..288].copy_from_slice(&4096u64.to_le_bytes());data[288..296].copy_from_slice(&96u64.to_le_bytes());
        data[296..304].copy_from_slice(&8192u64.to_le_bytes());
        fs::write(path,data).unwrap();
    }
    #[test]
    fn parse_kv_lines_and_prefix_manager(){
        let h=parse_kv_stderr_line("KV_L1_HIT reused=2048 suffix=128").unwrap();
        assert_eq!(h.tier,"l1");assert_eq!(h.reused_tokens,2048);assert_eq!(h.suffix_tokens,128);
        let pkv=parse_kv_paged_line("KV_PAGED used_mib=123.5 blocks=32").unwrap();
        assert_eq!(pkv["used_mib"],serde_json::json!(123.5));assert_eq!(pkv["blocks"],serde_json::json!(32));
        let mut mgr=SessionPrefixManager::new(4,64);let base:Vec<i32>=(0..100).collect();
        assert_eq!(mgr.plan_request("s1",&base),("none",0));assert!(mgr.record_turn_end("s1",&base,0));
        let mut next=base.clone();next.extend(100..120);assert_eq!(mgr.plan_request("s1",&next),("l0",100));
    }
    #[test]
    fn disk_kv_cache_inspect_and_clear(){
        let t=Sandbox::new();let c=t.owned();let d=c.path();
        // Old regression a.mnkv+b.conv+c.tmp asserted unsafe indiscriminate
        // deletion. Retain these exact fixtures as negative sentinels: no
        // producer filename/magic evidence for those names.
        fs::write(d.join("a.mnkv"),vec![0;1024]).unwrap();
        fs::write(d.join("b.conv"),vec![0;2048]).unwrap();
        fs::write(d.join("c.tmp"),vec![0;512]).unwrap();
        fs::write(d.join("c_0000000000000009.kvc"),vec![0;2048]).unwrap();
        ch(&d.join("c_0000000000000001.kvc"),1,1);
        let i=c.info(true,16).unwrap();
        assert_eq!(i.file_count,1);assert_eq!(i.gguf_files,1);assert_eq!(i.basalt_files,0);
        assert_eq!(i.unverified_entries,4);assert!(!i.coverage_complete);
        assert!(c.verify_for_native("gguf").is_err());
        assert!(c.clear("typo").is_err());assert!(d.join("c_0000000000000001.kvc").exists());
        let r=c.clear("gguf").unwrap();assert_eq!(r.removed_files,1);assert_eq!(r.freed_bytes,1072+512*320);assert!(!r.ok);
        for n in ["a.mnkv","b.conv","c.tmp","c_0000000000000009.kvc",MARKER]{assert!(d.join(n).exists(),"{n}");}
        assert_eq!(c.clear("all").unwrap().removed_files,0);
    }
    #[test]
    fn refuse_unmarked_wrong_owner_and_path(){
        let t=Sandbox::new();let d=t.cache();fs::create_dir_all(&d).unwrap();
        fs::write(d.join("personal.txt"),"untouched").unwrap();
        assert!(OwnedDiskCache::claim(t.root(),&d,"owner").is_err());
        assert!(OwnedDiskCache::open(t.root(),&d,"owner").is_err());
        assert!(!d.join(MARKER).exists());assert!(!clear_disk_kv_cache(&d,"all").ok);
        assert!(!evict_disk_kv_cache_lru(&d,1).ok);assert!(!get_disk_kv_cache_info(&d,true,1).ok);
        assert_eq!(fs::read_to_string(d.join("personal.txt")).unwrap(),"untouched");
        let c=OwnedDiskCache::claim(t.root(),&t.root().join("good"),"owner-full").unwrap();
        assert!(OwnedDiskCache::open(t.root(),c.path(),"owner-other").is_err());
        assert!(OwnedDiskCache::claim(t.root(),t.root(),"owner").is_err());
        assert!(OwnedDiskCache::claim(t.root(),&t.root().join("..").join("escape"),"owner").is_err());
        assert!(OwnedDiskCache::claim(t.root(),Path::new("relative"),"owner").is_err());
        let old=t.root().join("renamed");fs::rename(c.path(),&old).unwrap();
        assert!(OwnedDiskCache::open(t.root(),&old,"owner-full").is_err());
        assert!(c.clear("all").is_err());
    }
    #[test]
    fn verify_backend_and_bounded_eviction(){
        let t=Sandbox::new();let c=t.owned();let d=c.path();
        ch(&d.join("c_0000000000000001.kvc"),1,5);
        std::thread::sleep(std::time::Duration::from_millis(15));
        ch(&d.join("c_0000000000000002.kvc"),2,5);
        assert!(c.verify_for_native("gguf").is_ok());assert!(c.verify_for_native("basalt").is_err());
        let r=c.evict_lru(1).unwrap();assert!(r.ok&&r.quota_met);assert_eq!(r.evicted_files,1);
        assert!(d.join("c_0000000000000002.kvc").exists());
        let bass=OwnedDiskCache::claim(t.root(),&t.root().join("kv-cache/basalt"),"test-basalt-owner").unwrap();
        bcs(&bass.path().join("0000000000000001-b0000000000000002.bcs"),1,2,1);
        // Conversation name key is derived snapshot key, != base header key.
        bcs(&bass.path().join("0000000000000001-b000000000000003.bcs"),1,4,0);
        let badsize=bass.path().join("0000000000000001-s0000000000000007.bcs");
        bcs(&badsize,1,7,2);OpenOptions::new().append(true).open(&badsize).unwrap().write_all(b"x").unwrap();
        assert!(bass.verify_for_native("basalt-v0.11").is_err());fs::remove_file(badsize).unwrap();
        bcs(&bass.path().join("0000000000000001- b000000000000000.bcs"),1,2,1); // malformed name
        assert!(bass.verify_for_native("basalt-v0.11").is_err());
        fs::remove_file(bass.path().join("0000000000000001- b000000000000000.bcs")).unwrap();
        fs::create_dir(bass.path().join(".shared")).unwrap();fs::write(bass.path().join(".shared/lock"),[]).unwrap();
        assert!(bass.verify_for_native("basalt-v0.11").is_ok());assert!(bass.verify_for_native("basalt").is_err());assert!(bass.verify_for_native("gguf").is_err());
        assert!(bass.clear("basalt").unwrap().ok);assert!(bass.path().join(".shared/lock").exists());
        fs::write(bass.path().join(".shared/writer"),b"unexpected").unwrap();
        assert!(bass.verify_for_native("basalt-v0.11").is_err());
        let fresh=OwnedDiskCache::claim(t.root(),&t.root().join("kv-cache/basalt-new"),"unverified-basalt").unwrap();
        let native=fresh.acquire_for_native("basalt").unwrap();
        assert_eq!(native.path(),fresh.path());assert!(native.verify("basalt").is_ok());
    }
    #[test]
    fn hardlink_and_symlink_cache_sentinels_are_not_touched(){
        let t=Sandbox::new();let c=t.owned();let d=c.path();
        let external=t.root().join("external.kvc");ch(&external,3,1);
        let link=d.join("c_0000000000000003.kvc");fs::hard_link(&external,&link).unwrap();
        assert!(c.verify_for_native("gguf").is_err());
        assert_eq!(c.clear("all").unwrap().removed_files,0);
        assert!(external.exists()&&link.exists());
        #[cfg(unix)]{
            use std::os::unix::fs::symlink;
            symlink(t.root(),d.join("outside")).unwrap();symlink(&external,d.join("c_0000000000000004.kvc")).unwrap();
            assert!(c.verify_for_native("gguf").is_err());assert_eq!(c.clear("all").unwrap().removed_files,0);
            assert!(external.exists());
            let a=t.root().join("alias");symlink(d,&a).unwrap();
            assert!(OwnedDiskCache::open(t.root(),&a,"test-owner-123").is_err());
        }
    }
    #[test]
    fn malformed_r6_geometry_and_wrong_length_are_preserved(){
        let t=Sandbox::new();let c=t.owned();let d=c.path();
        let bad=d.join("c_0000000000000001.kvc");
        let mut data=vec![0u8;2048];data[..8].copy_from_slice(b"GDKVC1\0\0");
        data[8..16].copy_from_slice(&1u64.to_le_bytes());fs::write(&bad,&data).unwrap();
        let wrong=d.join("c_0000000000000002.kvc");ch(&wrong,2,1);
        OpenOptions::new().append(true).open(&wrong).unwrap().write_all(b"x").unwrap();
        let good=d.join("k_2_0000000000000003.kck");ck(&good,2,3);
        let wrongck=d.join("k_2_0000000000000004.kck");ck(&wrongck,2,4);
        OpenOptions::new().append(true).open(&wrongck).unwrap().write_all(b"x").unwrap();
        assert!(c.verify_for_native("gguf").is_err());
        let i=c.info(true,16).unwrap();assert_eq!(i.file_count,1);assert_eq!(i.unverified_entries,3);
        let r=c.clear("gguf").unwrap();assert_eq!(r.removed_files,1);assert!(!r.ok);
        assert!(!good.exists()&&bad.exists()&&wrong.exists()&&wrongck.exists());
    }
    #[test]
    fn copied_marker_on_replacement_directory_cannot_revive_old_binding(){
        let t=Sandbox::new();let c=t.owned();let d=c.path();
        let mk=fs::read(d.join(MARKER)).unwrap();
        let retired=t.root().join("old-dir");fs::rename(d,&retired).unwrap();fs::create_dir(d).unwrap();
        fs::write(d.join(MARKER),mk).unwrap();
        let sentinel=d.join("c_0000000000000001.kvc");ch(&sentinel,1,1);
        assert!(OwnedDiskCache::open(t.root(),d,"test-owner-123").is_err());
        assert!(OwnedDiskCache::claim(t.root(),d,"test-owner-123").is_err());
        assert!(c.info(true,1).is_err());assert!(c.clear("all").is_err());
        assert!(c.evict_lru(1).is_err());assert!(c.acquire_for_native("gguf").is_err());
        assert!(sentinel.exists());
        // Same relative cache path but replaced authorized root identity.
        let r=t.root().join("root-a");fs::create_dir(&r).unwrap();
        let dir=r.join("cache");let c2=OwnedDiskCache::claim(&r,&dir,"other-owner").unwrap();
        let mk=fs::read(dir.join(MARKER)).unwrap();fs::rename(&r,t.root().join("root-old")).unwrap();
        fs::create_dir_all(&dir).unwrap();fs::write(dir.join(MARKER),mk).unwrap();
        let p=dir.join("c_0000000000000002.kvc");ch(&p,2,1);
        assert!(c2.clear("gguf").is_err());assert!(p.exists());
    }
    #[test]
    fn marker_swap_and_directory_move_block_existing_handle(){
        let t=Sandbox::new();let c=t.owned();let d=c.path();
        ch(&d.join("c_0000000000000001.kvc"),1,1);
        fs::write(d.join(MARKER),b"{}").unwrap();
        assert!(c.clear("all").is_err());assert!(d.join("c_0000000000000001.kvc").exists());
    }
}
