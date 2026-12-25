//! Windows ends the backend, and everything it started, when the app ends in any way: also
//! when it crashes or is ended in the Task Manager, where no code of the app runs any more.
//! (On Linux the backend watches the app itself: `ruinedfooocus/app/desktop_parent.py`.)

use std::os::windows::io::AsRawHandle;
use std::process::Child;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

/// A job whose processes end with its last handle; 0 when Windows refused to make it.
fn new_job() -> usize {
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return 0;
        }
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &limits as *const _ as *const _,
            std::mem::size_of_val(&limits) as u32,
        );
        if set == 0 {
            return 0;
        }
        job as usize
    }
}

fn attach(job: usize, child: &Child) -> bool {
    job != 0
        && unsafe { AssignProcessToJobObject(job as HANDLE, child.as_raw_handle() as HANDLE) } != 0
}

/// Tie a process to the app's life. The handle is never closed: Windows does that.
pub fn end_with_the_app(child: &Child) -> bool {
    static JOB: OnceLock<usize> = OnceLock::new();
    attach(*JOB.get_or_init(new_job), child)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};
    use windows_sys::Win32::Foundation::CloseHandle;

    #[test]
    fn the_process_ends_with_the_last_handle() {
        let job = new_job();
        let mut child = Command::new("ping")
            .args(["-n", "60", "127.0.0.1"])
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        assert!(attach(job, &child));
        assert!(child.try_wait().unwrap().is_none());
        unsafe { CloseHandle(job as HANDLE) }; // What Windows does when the app is gone.
        let started = std::time::Instant::now();
        child.wait().unwrap();
        assert!(started.elapsed().as_secs() < 10);
    }
}
