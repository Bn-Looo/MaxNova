//! Windows Job Object guard and process-tree termination utilities.
//! Windows assigns before resume and checks tree/root-process cleanup receipts.
//! Kill-on-close is a final fallback, not by itself evidence of zero residual processes.

use std::{
    io,
    process::Child,
    time::{Duration, Instant},
};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(windows)]
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, JobObjectExtendedLimitInformation, SetInformationJobObject,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(lp_job_attributes: *const std::ffi::c_void, lp_name: *const u16) -> HANDLE;
}

/// Owns a Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// Dropping this guard closes the job handle, terminating all assigned child processes.
#[derive(Debug)]
pub struct JobGuard {
    #[cfg(windows)]
    handle: HANDLE,
    #[cfg(not(windows))]
    _dummy: (),
}

// Windows Job handles are safe to send/share across threads for closing.
unsafe impl Send for JobGuard {}
unsafe impl Sync for JobGuard {}

impl JobGuard {
    /// Create a new anonymous Job Object with KILL_ON_JOB_CLOSE.
    pub fn new() -> Option<Self> {
        Self::try_new().ok()
    }

    fn try_new() -> anyhow::Result<Self> {
        #[cfg(windows)]
        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return Err(io::Error::last_os_error().into());
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) == 0
            {
                // Capture the actual SetInformation failure before CloseHandle
                // can alter GetLastError. No child has been spawned at this point.
                let original = io::Error::last_os_error();
                if CloseHandle(handle) == 0 {
                    let close = io::Error::last_os_error();
                    return Err(anyhow::Error::new(CleanupUnverified(format!(
                        "SetInformationJobObject: {original}; empty job handle release unverified: {close}"))));
                }
                return Err(original.into());
            }
            Ok(Self { handle })
        }
        #[cfg(not(windows))]
        {
            Ok(Self { _dummy: () })
        }
    }

    /// Verify original Child membership in THIS private job, not simply
    /// that a PID appears to belong to some Job. No process or job writes.
    pub(crate) fn contains_child_checked(&self,child:&Child)->bool {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::JobObjects::IsProcessInJob;
            let mut yes=0;
            !self.handle.is_null() && IsProcessInJob(child.as_raw_handle() as HANDLE,self.handle,&mut yes)!=0 && yes!=0
        }
        #[cfg(not(windows))]
        {let _=child;false}
    }

    /// Compatibility wrapper; spawn_owned uses the checked form to preserve
    /// the real operating-system assignment error.
    pub fn assign_child(&self, child: &Child) -> bool {
        self.assign_child_checked(child).is_ok()
    }
    fn assign_child_checked(&self, child: &Child) -> io::Result<()> {
        #[cfg(windows)]
        unsafe {
            let proc_handle = child.as_raw_handle() as HANDLE;
            if proc_handle.is_null() {
                return Err(io::Error::other("spawned child has no process handle"));
            }
            if AssignProcessToJobObject(self.handle, proc_handle) == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = child;
            Ok(())
        }
    }

    /// Explicit close result. A failed close cannot be reported as a clean
    /// release. Do not close a potentially reused raw handle a second time.
    fn close_checked(mut self) -> io::Result<()> {
        #[cfg(windows)]
        unsafe {
            let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
            if !handle.is_null() && CloseHandle(handle) == 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(not(windows))]
        {
            let _ = &mut self;
        }
        Ok(())
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        // Best-effort last resort on unwinding/parent exit. The normal/failure
        // paths must use checked termination and release before claiming success.
        #[cfg(windows)]
        unsafe {
            if !self.handle.is_null() {
                CloseHandle(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct CleanupUnverified(pub String);
impl std::fmt::Display for CleanupUnverified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for CleanupUnverified {}

// A post-spawn failure is ordinary ONLY when our owned process and job have
// been verified cleaned. Use an actual typed anyhow error, not io::Error's
// custom payload (which std Error::source may skip). Keep both the original
// stage/OS cause and cleanup cause in the receipt.
fn failed_spawn(stage: &str, original: io::Error, cleanup: io::Result<()>) -> anyhow::Error {
    match cleanup {
        Ok(()) => anyhow::Error::new(original).context(stage.to_owned()),
        Err(e) => anyhow::Error::new(CleanupUnverified(format!(
            "{stage}: {original}; owned launch cleanup unverified: {e}"
        ))),
    }
}

/// Spawn a worker in our private anonymous job. Never identify a process by
/// PID, image name or path. A child gets no user-mode instruction before the
/// job is configured and assigned. Windows requires Rust >= 1.100 for the
/// owned child's original primary thread handle.
pub fn spawn_owned(cmd: &mut std::process::Command) -> anyhow::Result<(Child, JobGuard)> {
    let job = JobGuard::try_new().map_err(|e| e.context("create private KILL_ON_JOB_CLOSE job"))?;
    #[cfg(windows)]
    {
        use std::os::windows::process::{ChildExt, CommandExt};
        use windows_sys::Win32::System::Threading::{
            ResumeThread, CREATE_NO_WINDOW, CREATE_SUSPENDED,
        };
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_SUSPENDED);
        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                return Err(failed_spawn(
                    "CreateProcess suspended",
                    e,
                    job.close_checked(),
                ))
            }
        };
        if let Err(e) = job.assign_child_checked(&child) {
            // Assignment failed: the suspended original child may not be in
            // the job. Still check both the job and the exact child separately.
            return Err(failed_spawn(
                "AssignProcessToJobObject",
                e,
                stop_owned(Some(child), Some(job)),
            ));
        }
        let before = unsafe { ResumeThread(child.main_thread_handle().as_raw_handle() as HANDLE) };
        if before != 1 {
            let e = if before == u32::MAX {
                io::Error::last_os_error()
            } else {
                io::Error::other(format!(
                    "unexpected previous primary-thread suspend count {before}"
                ))
            };
            return Err(failed_spawn(
                "ResumeThread",
                e,
                stop_owned(Some(child), Some(job)),
            ));
        }
        Ok((child, job))
    }
    #[cfg(not(windows))]
    {
        // CPU fixtures only. Unix tests do not establish Windows job containment.
        match cmd.spawn() {
            Ok(child) => Ok((child, job)),
            Err(e) => Err(failed_spawn("spawn CPU fixture", e, job.close_checked())),
        }
    }
}

// Terminal evidence, not return from TerminateProcess/TerminateJobObject,
// determines success. If the initial query itself failed, still attempt
// termination on the *owned handle*, then retry readback up to the deadline.
// A transient API failure does not invalidate a later verified zero.
fn terminate_and_confirm<T>(
    target: &mut T,
    mut query: impl FnMut(&mut T) -> io::Result<u32>,
    mut terminate: impl FnMut(&mut T) -> io::Result<()>,
    timeout: Duration,
    label: &str,
) -> io::Result<()> {
    let initial_error = match query(target) {
        Ok(0) => return Ok(()),
        Ok(_) => None,
        Err(e) => Some(e),
    };
    let terminate_error = terminate(target).err();
    let start = Instant::now();
    let last = loop {
        let observed = match query(target) {
            Ok(0) => return Ok(()),
            Ok(n) => format!("{n} active process(es)"),
            Err(e) => format!("readback failed: {e}"),
        };
        if start.elapsed() >= timeout {
            break observed;
        }
        std::thread::sleep(Duration::from_millis(50).min(timeout.saturating_sub(start.elapsed())));
    };
    let initial = initial_error
        .map(|e| format!("; initial readback: {e}"))
        .unwrap_or_default();
    let action = terminate_error
        .map(|e| format!("; termination: {e}"))
        .unwrap_or_default();
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        format!("{label} exit could not be verified ({last}){initial}{action}"),
    ))
}

#[cfg(windows)]
fn terminate_job_checked(job: &mut JobGuard) -> io::Result<()> {
    use windows_sys::Win32::System::JobObjects::{
        JobObjectBasicAccountingInformation, QueryInformationJobObject, TerminateJobObject,
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
    };
    terminate_and_confirm(
        job,
        |job| unsafe {
            if job.handle.is_null() {
                return Err(io::Error::other("missing private job handle"));
            }
            let mut stats: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = std::mem::zeroed();
            if QueryInformationJobObject(
                job.handle,
                JobObjectBasicAccountingInformation,
                (&mut stats as *mut JOBOBJECT_BASIC_ACCOUNTING_INFORMATION).cast(),
                std::mem::size_of_val(&stats) as u32,
                std::ptr::null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(stats.ActiveProcesses)
        },
        |job| unsafe {
            if job.handle.is_null() {
                return Err(io::Error::other("missing private job handle"));
            }
            if TerminateJobObject(job.handle, 1) == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        },
        Duration::from_secs(10),
        "private job",
    )
}

fn terminate_child_checked(mut child: Child) -> io::Result<()> {
    terminate_and_confirm(
        &mut child,
        |c| Ok(u32::from(c.try_wait()?.is_none())),
        |c| c.kill(),
        Duration::from_secs(10),
        "owned child",
    )
}

/// Snapshot of an owned child's OS exit status captured with a brief grace poll.
/// Prevents racing to `None` when a worker closes stdout (EOF) milliseconds before
/// the OS finishes recording its exit code / NTSTATUS.
#[derive(Debug, Clone)]
pub struct ChildExitSnapshot {
    pub exit_code: Option<i32>,
    pub exited: bool,
    pub timed_out: bool,
    pub io_error: Option<String>,
}

/// Poll `child.try_wait()` up to `grace` to reliably capture a terminating child's exit code.
/// Never kills the child; purely read-only status observation.
pub fn wait_child_exit_brief(child: &mut Child, grace: Duration) -> ChildExitSnapshot {
    let deadline = Instant::now() + grace;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return ChildExitSnapshot {
                    exit_code: status.code(),
                    exited: true,
                    timed_out: false,
                    io_error: None,
                };
            }
            Ok(None) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return ChildExitSnapshot {
                        exit_code: None,
                        exited: false,
                        timed_out: true,
                        io_error: None,
                    };
                }
                std::thread::sleep(remaining.min(Duration::from_millis(10)));
            }
            Err(e) => {
                return ChildExitSnapshot {
                    exit_code: None,
                    exited: false,
                    timed_out: false,
                    io_error: Some(e.to_string()),
                };
            }
        }
    }
}

fn cleanup_results(
    tree: io::Result<()>,
    close: io::Result<()>,
    child: io::Result<()>,
) -> io::Result<()> {
    let mut causes = Vec::new();
    for (label, result) in [
        ("job tree", tree),
        ("job release", close),
        ("owned child", child),
    ] {
        if let Err(e) = result {
            causes.push(format!("{label}: {e}"));
        }
    }
    if causes.is_empty() {
        Ok(())
    } else {
        Err(io::Error::other(causes.join("; ")))
    }
}

/// Kill/reap a specific owned child (never a PID or image-name lookup). On
/// Windows require the private Job's active process count to reach zero AND
/// verify the exact child exit AND report handle-release errors. Do not let
/// an early failure skip the remaining cleanup or lose an earlier cause.
pub fn stop_owned(child: Option<Child>, mut job: Option<JobGuard>) -> io::Result<()> {
    #[cfg(windows)]
    let tree = match job.as_mut() {
        Some(job) => terminate_job_checked(job),
        None if child.is_some() => Err(io::Error::other(
            "owned child lacks private job; descendant cleanup unverified",
        )),
        None => Ok(()),
    };
    #[cfg(not(windows))]
    let tree: io::Result<()> = Ok(()); // explicit CPU-child-only platform
                                       // Kill-on-close is fallback even when accounting/probing failed, but a
                                       // checked tree error will still quarantine the owning manager.
    let close = job.take().map_or(Ok(()), JobGuard::close_checked);
    let child = child.map_or(Ok(()), terminate_child_checked);
    cleanup_results(tree, close, child)
}

/// Verify the accepted half of this exact TCP flow belongs to our live Child,
/// before sending prompts or control data. A reserved port alone is not proof.
pub(crate) fn peer_is_owned(stream:&std::net::TcpStream,pid:u32)->bool {
    use std::net::{Ipv4Addr,SocketAddr};
    let (Ok(SocketAddr::V4(client)),Ok(SocketAddr::V4(server)))=(stream.local_addr(),stream.peer_addr()) else{return false;};
    if client.ip()!=&Ipv4Addr::LOCALHOST || server.ip()!=&Ipv4Addr::LOCALHOST {return false;}
    #[cfg(windows)]
    {
        // MIB_TCPTABLE_OWNER_PID for IPv4. Use aligned DWORD storage and
        // process only one exact 4-tuple; do not retain any other endpoint.
        #[link(name="iphlpapi")]
        extern "system"{fn GetExtendedTcpTable(table:*mut std::ffi::c_void,bytes:*mut u32,order:i32,af:u32,class:i32,reserved:u32)->u32;}
        const TCP_TABLE_OWNER_PID_CONNECTIONS:i32=4;
        let mut bytes=0;
        let probe=unsafe{GetExtendedTcpTable(std::ptr::null_mut(),&mut bytes,0,2,TCP_TABLE_OWNER_PID_CONNECTIONS,0)};
        if probe!=122 || bytes<4 || bytes>32*1024*1024 {return false;}
        let mut table=vec![0u32;(bytes as usize).div_ceil(4)];
        if unsafe{GetExtendedTcpTable(table.as_mut_ptr().cast(),&mut bytes,0,2,TCP_TABLE_OWNER_PID_CONNECTIONS,0)}!=0{return false;}
        let n=table[0] as usize;
        let rows=&table[1..];if n>rows.len()/6{return false;}
        return rows.chunks_exact(6).take(n).any(|r|r[0]==5 && r[5]==pid
            && r[1].to_ne_bytes()==server.ip().octets() && u16::from_be(r[2] as u16)==server.port()
            && r[3].to_ne_bytes()==client.ip().octets() && u16::from_be(r[4] as u16)==client.port());
    }
    #[cfg(target_os="linux")]
    {
        let endpoint=|s:&std::net::SocketAddrV4|format!("{:08X}:{:04X}",u32::from_ne_bytes(s.ip().octets()),s.port());
        let local=endpoint(&server);let remote=endpoint(&client);
        let Ok(tcp)=std::fs::read_to_string(format!("/proc/{pid}/net/tcp")) else{return false;};
        let Some(inode)=tcp.lines().skip(1).find_map(|line|{
            let c:Vec<_>=line.split_whitespace().collect();
            (c.len()>=10&&c[1]==local&&c[2]==remote&&c[3]=="01"&&c[9]!="0").then(||c[9])
        }) else{return false;};
        let expected=std::ffi::OsString::from(format!("socket:[{inode}]"));
        return std::fs::read_dir(format!("/proc/{pid}/fd")).ok().into_iter().flatten().flatten()
            .any(|entry|std::fs::read_link(entry.path()).is_ok_and(|f|f.as_os_str()==expected));
    }
    #[cfg(not(any(windows,target_os="linux")))]{let _=pid;false}
}
#[cfg(test)]
mod tests {
    #[test] fn job_guard_creates_and_drops_cleanly() { assert!(super::JobGuard::new().is_some()); }
}

#[cfg(test)]
mod cleanup_contract_tests {
    use super::*;
    use std::collections::VecDeque;
    struct Substitute {
        observed: VecDeque<io::Result<u32>>,
        kills: u32,
        denial: bool,
    }
    fn run(s: &mut Substitute) -> io::Result<()> {
        terminate_and_confirm(
            s,
            |s| s.observed.pop_front().unwrap_or(Ok(1)),
            |s| {
                s.kills += 1;
                if s.denial {
                    Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "synthetic terminate rejected",
                    ))
                } else {
                    Ok(())
                }
            },
            Duration::ZERO,
            "synthetic owned process",
        )
    }
    #[test]
    fn already_exited_never_terminates() {
        let mut s = Substitute {
            observed: VecDeque::from([Ok(0)]),
            kills: 0,
            denial: false,
        };
        assert!(run(&mut s).is_ok());
        assert_eq!(s.kills, 0);
    }
    #[test]
    fn failed_initial_query_still_terminates_and_requires_readback() {
        let mut s = Substitute {
            observed: VecDeque::from([Err(io::Error::other("query lost")), Ok(0)]),
            kills: 0,
            denial: false,
        };
        assert!(run(&mut s).is_ok());
        assert_eq!(s.kills, 1);
    }
    #[test]
    fn terminate_return_or_query_failure_is_not_exit_receipt() {
        let mut s = Substitute {
            observed: VecDeque::from([Ok(1), Ok(1)]),
            kills: 0,
            denial: false,
        };
        let e = run(&mut s).unwrap_err();
        assert_eq!(s.kills, 1);
        assert!(e.to_string().contains("1 active"));
        let mut s = Substitute {
            observed: VecDeque::from([
                Err(io::Error::other("initial unknown")),
                Err(io::Error::other("final unknown")),
            ]),
            kills: 0,
            denial: true,
        };
        let e = run(&mut s).unwrap_err().to_string();
        assert_eq!(s.kills, 1);
        for detail in [
            "initial unknown",
            "final unknown",
            "synthetic terminate rejected",
        ] {
            assert!(e.contains(detail), "{e}");
        }
    }
    #[test]
    fn denied_terminate_with_actual_zero_is_confirmed() {
        let mut s = Substitute {
            observed: VecDeque::from([Ok(2), Ok(0)]),
            kills: 0,
            denial: true,
        };
        assert!(run(&mut s).is_ok());
        assert_eq!(s.kills, 1);
    }
    #[test]
    fn all_cleanup_causes_preserved_and_typed_launch_failure() {
        let c = cleanup_results(
            Err(io::Error::other("tree residual")),
            Err(io::Error::other("handle close denied")),
            Err(io::Error::other("child residual")),
        )
        .unwrap_err();
        let e = failed_spawn("ResumeThread", io::Error::from_raw_os_error(5), Err(c));
        assert!(e.is::<CleanupUnverified>());
        let contextual=anyhow::Error::new(CleanupUnverified("empty job release".into())).context("create private job");
        assert!(contextual.is::<CleanupUnverified>());
        assert!(contextual.chain().any(|cause|cause.downcast_ref::<CleanupUnverified>().is_some()));
        assert!(e
            .chain()
            .any(|cause| cause.downcast_ref::<CleanupUnverified>().is_some()));
        for detail in [
            "ResumeThread",
            "tree residual",
            "handle close denied",
            "child residual",
        ] {
            assert!(e.to_string().contains(detail), "{e}");
        }
        let original = failed_spawn(
            "AssignProcessToJobObject",
            io::Error::from_raw_os_error(5),
            Ok(()),
        );
        assert!(!original.is::<CleanupUnverified>());
        assert!(original.chain().any(|c| c
            .downcast_ref::<io::Error>()
            .is_some_and(|e| e.raw_os_error() == Some(5))));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn actual_cpu_fixture_child_reaped_and_missing_executable_is_ordinary() {
        let mut cmd = std::process::Command::new("/bin/sleep");
        cmd.arg("30");
        let (child, job) = spawn_owned(&mut cmd).unwrap();
        let pid = child.id();
        stop_owned(Some(child), Some(job)).unwrap();
        assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
        let nonexistent = std::env::temp_dir().join(format!("mn-test-nonexistent-{pid}"));
        assert!(!nonexistent.exists());
        let e = spawn_owned(&mut std::process::Command::new(nonexistent)).unwrap_err();
        assert!(!e.is::<CleanupUnverified>());
        assert!(e.chain().any(|c| c
            .downcast_ref::<io::Error>()
            .is_some_and(|e| e.kind() == io::ErrorKind::NotFound)));
    }
}
