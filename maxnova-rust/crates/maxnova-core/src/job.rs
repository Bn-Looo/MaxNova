//! Windows Job Object guard and process-tree termination utilities.
//! Guarantees child engine processes are killed when the parent exits, even on hard crash.

use std::process::Child;

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(windows)]
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(
        lp_job_attributes: *const std::ffi::c_void,
        lp_name: *const u16,
    ) -> HANDLE;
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
    /// Create a new anonymous Job Object with `KILL_ON_JOB_CLOSE`.
    pub fn new() -> Option<Self> {
        #[cfg(windows)]
        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(handle);
                return None;
            }
            Some(Self { handle })
        }
        #[cfg(not(windows))]
        {
            Some(Self { _dummy: () })
        }
    }

    /// Assign a spawned `std::process::Child` to this Job Object.
    pub fn assign_child(&self, child: &Child) -> bool {
        #[cfg(windows)]
        unsafe {
            let proc_handle = child.as_raw_handle() as HANDLE;
            if proc_handle.is_null() {
                return false;
            }
            AssignProcessToJobObject(self.handle, proc_handle) != 0
        }
        #[cfg(not(windows))]
        {
            let _ = child;
            true
        }
    }

    /// Create a Job Object and immediately assign the child process to it.
    pub fn for_child(child: &Child) -> Option<Self> {
        let guard = Self::new()?;
        if guard.assign_child(child) {
            Some(guard)
        } else {
            None
        }
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.handle.is_null() {
                CloseHandle(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

/// Forcefully terminate a process tree by PID using `taskkill /F /T /PID`.
pub fn kill_process_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status();
    }
}

/// Gracefully stop a child process (wait up to `grace_ms`), then kill its process tree.
pub fn stop_child_graceful(mut child: Child, grace_ms: u64) {
    let pid = child.id();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(grace_ms);
    while std::time::Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
            Err(_) => break,
        }
    }
    kill_process_tree(pid);
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_guard_creates_and_drops_cleanly() {
        let j = JobGuard::new();
        assert!(j.is_some());
        drop(j);
    }

    #[test]
    fn kill_process_tree_zero_pid_is_noop() {
        kill_process_tree(0);
    }
}
