mod close_guard;
mod remote;
mod reveal;
#[cfg(windows)]
mod session_job;

use close_guard::{Click, CloseGuard};
use serde::Serialize;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager, RunEvent, WindowEvent};
use uuid::Uuid;

const MAX_LOG_LINES: usize = 500;

#[derive(Debug, Clone, Serialize)]
pub struct BackendInfo {
    pub url: String,
    pub token: String,
    pub status: String, // "starting" | "ready" | "error"
    pub is_remote: bool,
    pub error: Option<String>,
    pub logs: Vec<String>,
}

struct InnerState {
    info: BackendInfo,
    logs: VecDeque<String>,
    child: Option<Child>,
    generation: u64,
}

#[derive(Clone)]
pub struct BackendProcessManager {
    inner: Arc<Mutex<InnerState>>,
    /// Held while a start prepares files and packages: two at once would copy the bundled
    /// files, or make the Python environment, over each other.
    preparing: Arc<Mutex<()>>,
}

impl BackendProcessManager {
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(InnerState {
                info: BackendInfo {
                    url: String::new(),
                    token: String::new(),
                    status: "starting".into(),
                    is_remote: false,
                    error: None,
                    logs: Vec::new(),
                },
                logs: VecDeque::with_capacity(MAX_LOG_LINES),
                child: None,
                generation: 0,
            })),
            preparing: Arc::default(),
        }
    }

    fn push_log(&self, app: &AppHandle, line: String) {
        self.push_log_record(app, line, false, false);
    }

    fn push_log_record(&self, app: &AppHandle, raw: String, is_stderr: bool, is_cr: bool) {
        let frames = clean_terminal_frames(&raw);
        for (idx, cleaned) in frames.into_iter().enumerate() {
            let line = if is_stderr {
                format!("[stderr] {}", cleaned)
            } else {
                cleaned
            };
            let frame_cr = is_cr || idx > 0;
            {
                let mut state = self.inner.lock().unwrap();
                apply_log_record(&mut state.logs, line.clone(), frame_cr);
            }
            let _ = app.emit("backend-log", line);
        }
    }

    fn emit_status(&self, app: &AppHandle) {
        let snapshot = self.snapshot();
        let _ = app.emit("backend-status", snapshot);
    }

    fn snapshot(&self) -> BackendInfo {
        let state = self.inner.lock().unwrap();
        let mut info = state.info.clone();
        info.logs = state.logs.iter().cloned().collect();
        info
    }

    /// Stop the running backend. Returns the number of the start that may follow: a
    /// later stop or start makes it out of date.
    fn kill_child(&self) -> u64 {
        let (child, generation) = {
            let mut state = self.inner.lock().unwrap();
            state.generation += 1;
            (state.child.take(), state.generation)
        };
        if let Some(child) = child {
            end_process(child);
        }
        generation
    }

    /// Whether another start, a remote connection or the end of the app came since.
    fn outdated(&self, generation: u64) -> bool {
        self.inner.lock().unwrap().generation != generation
    }

    fn start_local(&self, app: AppHandle) {
        self.start_backend(app, false);
    }

    /// The first start: this PC's backend, or the other PC the user chose. The page asks
    /// that one whether it answers, and offers the way back when it does not.
    fn start_first(&self, app: AppHandle) {
        let forced = std::env::var("RF_BACKEND_URL").is_ok_and(|url| !url.trim().is_empty());
        let address = remote_file(&app).and_then(|file| remote::read(&file));
        let Some(url) = address.filter(|_| !forced) else {
            return self.start_local(app);
        };
        {
            let mut state = self.inner.lock().unwrap();
            state.info.url = url;
            state.info.is_remote = true;
        }
        self.emit_status(&app);
    }

    /// Whether closing the app would end a backend that can be working.
    fn works_here(&self) -> bool {
        let state = self.inner.lock().unwrap();
        state.child.is_some() && state.info.status == "ready"
    }

    /// A start failed: say why, unless another start or connection has taken its place.
    fn fail(&self, app: &AppHandle, generation: u64, message: String) {
        {
            let mut state = self.inner.lock().unwrap();
            if state.generation != generation {
                return;
            }
            state.info.status = "error".into();
            state.info.error = Some(message.clone());
        }
        self.push_log(app, message);
        self.emit_status(app);
    }

    /// Start the local backend; `repair` reinstalls every package first.
    fn start_backend(&self, app: AppHandle, repair: bool) {
        let generation = self.kill_child();

        if let Ok(remote_url) = std::env::var("RF_BACKEND_URL") {
            let trimmed = remote_url.trim().trim_end_matches('/').to_string();
            if !trimmed.is_empty() {
                let token = std::env::var("RF_SESSION_TOKEN").unwrap_or_default();
                {
                    let mut state = self.inner.lock().unwrap();
                    state.info = BackendInfo {
                        url: trimmed,
                        token,
                        status: "ready".into(),
                        is_remote: true,
                        error: None,
                        logs: Vec::new(),
                    };
                }
                self.emit_status(&app);
                return;
            }
        }

        {
            let mut state = self.inner.lock().unwrap();
            if state.generation != generation {
                return;
            }
            state.info.status = "starting".into();
            state.info.error = None;
            state.info.url = String::new();
            state.info.token = String::new();
            state.info.is_remote = false;
        }
        self.emit_status(&app);

        let _preparing = self.preparing.lock().unwrap();
        if self.outdated(generation) {
            return; // Another start came while this one waited for its turn.
        }
        let mut copy_error = None;
        let found = find_repo_root(&app).or_else(|| {
            // An installed app (MSI, setup.exe, .deb, AppImage) carries RF itself.
            self.push_log(&app, "Preparing the bundled RuinedFooocus files...".into());
            match installed_root(&app) {
                Ok(root) => root,
                Err(error) => {
                    copy_error = Some(format!("Could not prepare the bundled files: {error}"));
                    None
                }
            }
        });
        let Some(root) = found else {
            let msg = copy_error.unwrap_or_else(|| "Could not find the RuinedFooocus folder. Choose the folder that contains launch.py.".to_string());
            return self.fail(&app, generation, msg);
        };

        if self.outdated(generation) {
            return;
        }
        if let Err(error) = ensure_venv(&root) {
            return self.fail(&app, generation, error);
        }
        let python = find_python(&root);
        let port = pick_free_port().unwrap_or(7860);
        let token = Uuid::new_v4().to_string();
        let url = format!("http://127.0.0.1:{}", port);

        {
            let mut state = self.inner.lock().unwrap();
            if state.generation != generation {
                return; // Restart was clicked again: that start goes on.
            }
            state.logs.clear();
            state.info = BackendInfo {
                url: url.clone(),
                token: token.clone(),
                status: "starting".into(),
                is_remote: false,
                error: None,
                logs: Vec::new(),
            };
        }
        self.push_log(
            &app,
            format!("Starting backend ({}) on {} ...", python.display(), url),
        );
        self.emit_status(&app);

        // The launchers' entry point: it installs the base packages a fresh folder
        // lacks (an installed app's bundled Python has none) and repairs damaged ones
        // before the same bootstrap launch.py runs.
        let entry = if root.join("entry_with_update.py").is_file() {
            "entry_with_update.py"
        } else {
            "launch.py"
        };
        let mut cmd = Command::new(&python);
        cmd.current_dir(&root)
            .args(["-u", entry, "--backend-only", "--port", &port.to_string()])
            // Extra launch.py options, e.g. "--settings dev --skip-dependency-install".
            .args(
                std::env::var("RF_BACKEND_ARGS")
                    .unwrap_or_default()
                    .split_whitespace(),
            )
            .args(if repair { vec!["--repair"] } else { vec![] })
            .env("RF_SESSION_TOKEN", &token)
            // With the API, MCP or network access on, the backend moves to the saved
            // port and its RF_SERVER_READY line names the address in use.
            .env("RF_DESKTOP", "1")
            // On Linux the backend ends itself when this process is gone.
            .env("RF_DESKTOP_PID", std::process::id().to_string())
            // UTF-8 output on every Windows code page; the readers below decode lossily.
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("NO_COLOR", "1")
            .env("CLICOLOR", "0")
            // Nobody can type an answer: a question must end, not wait.
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        // Its own process group, so stopping the backend also stops what it started
        // (the audio.cpp server, installers), as taskkill /T does on Windows.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                #[cfg(windows)]
                session_job::end_with_the_app(&child);
                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                {
                    let mut state = self.inner.lock().unwrap();
                    if state.generation == generation {
                        state.child = Some(child);
                    } else {
                        drop(state);
                        end_process(child); // Nobody would stop it later.
                        return;
                    }
                }

                if let Some(out) = stdout {
                    let mgr = self.clone();
                    let app_handle = app.clone();
                    std::thread::spawn(move || {
                        for (raw, is_cr) in lossy_terminal_records(out) {
                            for (idx, cleaned) in
                                clean_terminal_frames(&raw).into_iter().enumerate()
                            {
                                if let Some(rest) = cleaned.strip_prefix("RF_SERVER_READY ") {
                                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                                    {
                                        let ready_url = val
                                            .get("url")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or(&url)
                                            .to_string();
                                        let mut state = mgr.inner.lock().unwrap();
                                        if state.generation == generation {
                                            state.info.url = ready_url;
                                            state.info.status = "ready".into();
                                            state.info.error = None;
                                        }
                                        drop(state);
                                        mgr.emit_status(&app_handle);
                                    }
                                }
                                mgr.push_log_record(&app_handle, cleaned, false, is_cr || idx > 0);
                            }
                        }
                        // Its output closed without a stop or restart: it ended by itself.
                        let mut state = mgr.inner.lock().unwrap();
                        if state.generation == generation && state.info.status != "error" {
                            let message = if state.info.status == "starting" {
                                "Backend process exited before becoming ready."
                            } else {
                                "RuinedFooocus stopped unexpectedly. Restart it to go on."
                            };
                            state.info.status = "error".into();
                            state.info.error = Some(message.into());
                            drop(state);
                            mgr.emit_status(&app_handle);
                        }
                    });
                }

                if let Some(err) = stderr {
                    let mgr = self.clone();
                    let app_handle = app.clone();
                    std::thread::spawn(move || {
                        for (raw, is_cr) in lossy_terminal_records(err) {
                            mgr.push_log_record(&app_handle, raw, true, is_cr);
                        }
                    });
                }
            }
            Err(err) => {
                let msg = format!(
                    "Failed to spawn Python backend ({}): {}",
                    python.display(),
                    err
                );
                self.fail(&app, generation, msg);
            }
        }
    }
}

/// End a backend and everything it started.
fn end_process(mut child: Child) {
    let pid = child.id();
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x08000000) // No console window.
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        // The backend leads its own process group (see `start_backend`): end all of it.
        let _ = Command::new("kill")
            .args(["-KILL", "--", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Records of a child's output, decoded lossily and split on `\n` or `\r`
/// (with `\r\n` collapsed into a normal newline) so progress updates (`tqdm`, `hf_xet`)
/// flush immediately instead of accumulating onto one line.
fn lossy_terminal_records<R: Read>(stream: R) -> impl Iterator<Item = (String, bool)> {
    const MAX_RECORD_BYTES: usize = 16 * 1024;
    let mut reader = BufReader::new(stream);
    std::iter::from_fn(move || {
        let mut record = Vec::new();
        loop {
            let byte = match reader.fill_buf() {
                Ok([first, ..]) => *first,
                Ok([]) if !record.is_empty() => {
                    return Some((String::from_utf8_lossy(&record).to_string(), false));
                }
                _ => return None,
            };
            reader.consume(1);

            if byte == b'\n' {
                return Some((String::from_utf8_lossy(&record).to_string(), false));
            }
            if byte == b'\r' {
                if let Ok(buf) = reader.fill_buf() {
                    if buf.first() == Some(&b'\n') {
                        reader.consume(1);
                        return Some((String::from_utf8_lossy(&record).to_string(), false));
                    }
                }
                return Some((String::from_utf8_lossy(&record).to_string(), true));
            }
            record.push(byte);
            if record.len() >= MAX_RECORD_BYTES {
                return Some((String::from_utf8_lossy(&record).to_string(), false));
            }
        }
    })
}

/// Strips ANSI CSI/OSC/ESC sequences and stray C0 control bytes, splitting frames
/// whenever cursor-positioning/erase CSI sequences (such as `\x1b[A` from `hf_xet`)
/// appear inside one chunk.
fn clean_terminal_frames(raw: &str) -> Vec<String> {
    let mut frames = Vec::new();
    let mut current = String::new();
    let bytes = raw.as_bytes();
    let mut i = 0;

    let flush = |frames: &mut Vec<String>, current: &mut String| {
        let trimmed = current.trim_end().trim_start_matches(['\r', '\n']);
        let trimmed_clean = trimmed.trim();
        if !trimmed_clean.is_empty() {
            frames.push(trimmed_clean.to_string());
        }
        current.clear();
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == 0x1b {
            // Escape sequence
            if i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                // CSI sequence: ESC [ ... final byte (0x40..=0x7E)
                let mut j = i + 2;
                while j < bytes.len() && !(0x40..=0x7E).contains(&bytes[j]) {
                    j += 1;
                }
                if j < bytes.len() {
                    let final_byte = bytes[j];
                    if matches!(
                        final_byte,
                        b'A' | b'B' | b'E' | b'F' | b'G' | b'H' | b'J' | b'K' | b'f'
                    ) {
                        flush(&mut frames, &mut current);
                    }
                    i = j + 1;
                    continue;
                }
                break;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b']' {
                // OSC sequence: ESC ] ... (BEL | ESC \)
                let mut j = i + 2;
                while j < bytes.len() {
                    if bytes[j] == 0x07 {
                        j += 1;
                        break;
                    }
                    if bytes[j] == 0x1b && j + 1 < bytes.len() && bytes[j + 1] == b'\\' {
                        j += 2;
                        break;
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
            if i + 1 < bytes.len() && (0x40..=0x5F).contains(&bytes[i + 1]) {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if b == b'\r' {
            flush(&mut frames, &mut current);
            i += 1;
            continue;
        }
        let ch = raw[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if !ch.is_control() || ch == '\t' {
            current.push(ch);
        }
        i += ch_len;
    }
    flush(&mut frames, &mut current);
    frames
}

/// Identifies a progress-bar track so repeated `\r`/cursor-up ticks update in place.
fn progress_key(line: &str) -> Option<String> {
    let body = line.strip_prefix("[stderr] ").unwrap_or(line).trim();
    for marker in [
        ": downloading bytes:",
        ": reconstructing file:",
        ": hashing",
    ] {
        if let Some(pos) = body.find(marker) {
            return Some(format!("xet:{}{}", &body[..pos], marker));
        }
    }
    if let Some(pct_pos) = body.find("%|") {
        let prefix = body[..pct_pos].trim_end();
        let label = prefix
            .rfind(|c: char| !c.is_ascii_digit() && c != ' ')
            .map(|idx| prefix[..=idx].trim())
            .unwrap_or("tqdm");
        return Some(format!("tqdm:{label}"));
    }
    None
}

fn apply_log_record(logs: &mut VecDeque<String>, line: String, is_cr: bool) {
    let key = progress_key(&line);
    if key.is_some() || is_cr {
        let search_start = logs.len().saturating_sub(8);
        if let Some(pos) = (search_start..logs.len()).rev().find(|&idx| {
            let existing = &logs[idx];
            match (&key, progress_key(existing)) {
                (Some(k), Some(ek)) => k == &ek,
                (None, None) if is_cr => true,
                _ => false,
            }
        }) {
            logs[pos] = line;
            return;
        }
    }
    if logs.len() >= MAX_LOG_LINES {
        logs.pop_front();
    }
    logs.push_back(line);
}

/// Where the other PC's address is kept, to connect to it at the start.
fn remote_file(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|dir| dir.join("remote.txt"))
}

/// Where the folder chosen with "Choose RuinedFooocus folder" is remembered.
fn saved_root_file(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|dir| dir.join("app_root.txt"))
}

fn find_repo_root(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("RF_APP_ROOT") {
        let p = PathBuf::from(explicit);
        if p.join("launch.py").is_file() {
            return Some(p);
        }
    }
    if let Some(saved) = saved_root_file(app).and_then(|f| std::fs::read_to_string(f).ok()) {
        let p = PathBuf::from(saved.trim());
        if p.join("launch.py").is_file() {
            return Some(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    for start in candidates {
        let mut cursor: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cursor {
            if dir.join("launch.py").is_file() {
                return Some(dir.to_path_buf());
            }
            cursor = dir.parent();
        }
    }
    None
}

/// The RF files an installer carries (`$RESOURCE/payload`), copied to a writable
/// per-user folder: the backend writes its venv, models, outputs and settings next
/// to launch.py. A new install refreshes the code and keeps all of those.
fn installed_root(app: &AppHandle) -> Result<Option<PathBuf>, String> {
    use tauri::path::BaseDirectory;
    let Ok(payload) = app.path().resolve("payload", BaseDirectory::Resource) else {
        return Ok(None);
    };
    if !payload.join("launch.py").is_file() {
        return Ok(None);
    }
    let target = app
        .path()
        .app_local_data_dir()
        .map_err(|e| e.to_string())?
        .join("RuinedFooocus");
    refresh_payload(&payload, &target).map_err(|e| {
        format!(
            "{e} ({}). Check free disk space and start RuinedFooocus again.",
            target.display()
        )
    })?;
    Ok(Some(target))
}

const PAYLOAD_STAMP: &str = "PAYLOAD_VERSION";

/// Copy the payload when the target has another version. The stamp goes first and comes
/// back last: a copy that was cut off (closed app, power cut, full disk) starts again.
fn refresh_payload(payload: &Path, target: &Path) -> std::io::Result<()> {
    let stamp = |dir: &Path| std::fs::read_to_string(dir.join(PAYLOAD_STAMP)).ok();
    let version = stamp(payload);
    if version == stamp(target) && target.join("launch.py").is_file() {
        return Ok(());
    }
    match std::fs::remove_file(target.join(PAYLOAD_STAMP)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    // Old code goes; user data (venv, python packages, models, outputs,
    // settings) is never in the payload, so copying over keeps it.
    let _ = std::fs::remove_dir_all(target.join("ruinedfooocus"));
    clear_bundled_packages(payload, target);
    copy_tree(payload, target)?;
    if let Some(version) = version {
        std::fs::write(target.join(PAYLOAD_STAMP), version)?;
    }
    Ok(())
}

/// Packages the payload ships in the bundled Python (pip) may have been upgraded
/// since the last install. Copying an older version over a newer one leaves the
/// newer version's extra files behind and breaks the package, so remove each
/// bundled package and every installed version of it first.
fn clear_bundled_packages(payload: &Path, target: &Path) {
    let rel = Path::new("python").join("Lib").join("site-packages");
    let (Ok(bundled), Ok(installed)) = (
        std::fs::read_dir(payload.join(&rel)),
        std::fs::read_dir(target.join(&rel)),
    ) else {
        return;
    };
    let installed: Vec<_> = installed.flatten().map(|e| e.path()).collect();
    for entry in bundled.flatten() {
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if entry.path().is_dir() && !name.ends_with(".dist-info") {
            let _ = std::fs::remove_dir_all(target.join(&rel).join(entry.file_name()));
            continue;
        }
        let Some(project) = name
            .strip_suffix(".dist-info")
            .and_then(|n| n.split('-').next())
        else {
            continue;
        };
        let prefix = format!("{project}-");
        for path in &installed {
            let other = path.file_name().map(|n| n.to_string_lossy().to_lowercase());
            if other.is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".dist-info")) {
                let _ = std::fs::remove_dir_all(path);
            }
        }
    }
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_name() == PAYLOAD_STAMP {
            continue; // Written by `refresh_payload` once everything is there.
        }
        let dest = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &dest)?;
        } else {
            std::fs::copy(entry.path(), &dest)?;
        }
    }
    Ok(())
}

/// Linux keeps RF's packages in `venv`: create it when a folder has none
/// (the launcher scripts do the same). Windows uses the bundled `python` folder.
fn ensure_venv(root: &Path) -> Result<(), String> {
    let windows = cfg!(windows);
    if std::env::var("PYTHON").is_ok()
        || root.join("python").join("python.exe").is_file()
        || root
            .join("venv")
            .join("Scripts")
            .join("python.exe")
            .is_file()
        || root.join("venv").join("bin").join("python").is_file()
    {
        return Ok(());
    }
    // A fresh clone: make its venv with a real Python 3.10 to 3.14 (on Windows a bare
    // `python` may be the Microsoft Store placeholder, which this check skips).
    let Some((program, prefix)) = system_python() else {
        return Err(if windows {
            "No Python from 3.10 to 3.14 was found. Install Python 3.13 from https://www.python.org/downloads/windows/ and restart RuinedFooocus.".into()
        } else {
            "No Python from 3.10 to 3.14 was found. Install python3 (for example 3.13) and python3-venv, then restart."
                .into()
        });
    };
    let mut cmd = Command::new(&program);
    cmd.args(&prefix)
        .args(["-m", "venv", "venv"])
        .current_dir(root);
    hide_window(&mut cmd);
    let status = cmd
        .status()
        .map_err(|e| format!("Could not start Python ({e})."))?;
    if status.success() {
        Ok(())
    } else if windows {
        Err("Could not create the Python environment (venv). Check that the RuinedFooocus folder is writable and restart.".into())
    } else {
        Err("Could not create the Python environment. Install python3-venv (for example `sudo apt install python3-venv`) and restart.".into())
    }
}

/// The versions PyTorch and ONNX Runtime publish packages for, the preferred one first.
const PYTHON_VERSIONS: [&str; 5] = ["3.13", "3.12", "3.14", "3.11", "3.10"];

/// A system Python 3.10 to 3.14 as (program, leading arguments), checked by running it.
fn system_python() -> Option<(PathBuf, Vec<String>)> {
    let mut candidates: Vec<(PathBuf, Vec<String>)> = Vec::new();
    if cfg!(windows) {
        for version in PYTHON_VERSIONS {
            candidates.push((PathBuf::from("py"), vec![format!("-{version}")]));
        }
        candidates.push((PathBuf::from("python"), vec![]));
        // python.org's per-user and all-users installs, newest first.
        let mut installed: Vec<PathBuf> = Vec::new();
        let bases = [
            std::env::var("LOCALAPPDATA")
                .ok()
                .map(|d| PathBuf::from(d).join("Programs").join("Python")),
            std::env::var("ProgramFiles").ok().map(PathBuf::from),
        ];
        for base in bases.into_iter().flatten() {
            if let Ok(entries) = std::fs::read_dir(&base) {
                for entry in entries.flatten() {
                    let exe = entry.path().join("python.exe");
                    let name = entry.file_name().to_string_lossy().to_lowercase();
                    if name.starts_with("python3") && exe.is_file() {
                        installed.push(exe);
                    }
                }
            }
        }
        installed.sort();
        installed.reverse();
        candidates.extend(installed.into_iter().map(|exe| (exe, vec![])));
    } else {
        candidates.push((PathBuf::from("python3"), vec![]));
        candidates.push((PathBuf::from("python"), vec![]));
        for version in PYTHON_VERSIONS {
            candidates.push((PathBuf::from(format!("python{version}")), vec![]));
        }
    }
    candidates.into_iter().find(|(program, prefix)| {
        let mut cmd = Command::new(program);
        cmd.args(prefix)
            .args([
                "-c",
                "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        hide_window(&mut cmd);
        cmd.status().map(|s| s.success()).unwrap_or(false)
    })
}

/// No console window flashes up for a helper process on Windows.
fn hide_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

fn find_python(root: &Path) -> PathBuf {
    if let Ok(explicit) = std::env::var("PYTHON") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let candidates = [
        root.join("python").join("python.exe"),
        root.join("venv").join("Scripts").join("python.exe"),
        root.join("venv").join("bin").join("python"),
    ];
    for c in candidates {
        if c.is_file() {
            return c;
        }
    }
    // Linux installs Python 3 as `python3`; a bare `python` often does not exist.
    if cfg!(windows) {
        PathBuf::from("python")
    } else {
        PathBuf::from("python3")
    }
}

fn pick_free_port() -> Option<u16> {
    TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|listener| listener.local_addr().ok())
        .map(|addr| addr.port())
}

#[tauri::command]
fn get_backend_info(state: tauri::State<BackendProcessManager>) -> BackendInfo {
    state.snapshot()
}

/// Run blocking process work (stopping the old backend waits for it to exit) off the
/// main thread, so the window stays responsive.
async fn off_main_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn connect_remote_backend(
    app: AppHandle,
    state: tauri::State<'_, BackendProcessManager>,
    url: String,
    token: String,
) -> Result<BackendInfo, String> {
    let mgr = state.inner().clone();
    off_main_thread(move || {
        let generation = mgr.kill_child();
        {
            let mut inner = mgr.inner.lock().unwrap();
            if inner.generation != generation {
                drop(inner);
                return mgr.snapshot(); // This PC's backend was started meanwhile.
            }
            inner.info = BackendInfo {
                url: url.trim().trim_end_matches('/').to_string(),
                token: token.trim().to_string(),
                status: "ready".into(),
                is_remote: true,
                error: None,
                logs: Vec::new(),
            };
        }
        mgr.emit_status(&app);
        mgr.snapshot()
    })
    .await
}

#[tauri::command]
async fn set_app_root(
    app: AppHandle,
    state: tauri::State<'_, BackendProcessManager>,
    path: String,
) -> Result<BackendInfo, String> {
    let root = PathBuf::from(path.trim());
    if !root.join("launch.py").is_file() {
        return Err("This folder has no launch.py. Choose the RuinedFooocus folder.".into());
    }
    let file = saved_root_file(&app).ok_or("Could not resolve the app settings folder.")?;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(&file, root.display().to_string()).map_err(|e| e.to_string())?;
    let mgr = state.inner().clone();
    off_main_thread(move || {
        mgr.start_local(app);
        mgr.snapshot()
    })
    .await
}

#[tauri::command]
async fn restart_backend(
    app: AppHandle,
    state: tauri::State<'_, BackendProcessManager>,
) -> Result<BackendInfo, String> {
    let mgr = state.inner().clone();
    off_main_thread(move || {
        mgr.start_local(app);
        mgr.snapshot()
    })
    .await
}

/// Restart the backend after reinstalling every package (a failed or broken install).
#[tauri::command]
async fn repair_backend(
    app: AppHandle,
    state: tauri::State<'_, BackendProcessManager>,
) -> Result<BackendInfo, String> {
    let mgr = state.inner().clone();
    off_main_thread(move || {
        mgr.start_backend(app, true);
        mgr.snapshot()
    })
    .await
}

/// The other PC's address the app connects to when it starts, if the user chose one.
#[tauri::command]
fn get_start_remote(app: AppHandle) -> Option<String> {
    remote_file(&app).and_then(|file| remote::read(&file))
}

/// Keep that address (never a token or password), or forget it.
#[tauri::command]
fn set_start_remote(app: AppHandle, url: Option<String>) -> Result<Option<String>, String> {
    let file = remote_file(&app).ok_or("Could not resolve the app settings folder.")?;
    remote::write(&file, url.as_deref())?;
    Ok(remote::read(&file))
}

/// What the page says to the question whether to close: "shown", "keep" or "close".
#[tauri::command]
fn answer_close(
    window: tauri::WebviewWindow,
    guard: tauri::State<CloseGuard>,
    number: u64,
    answer: String,
) -> Result<(), String> {
    match answer.as_str() {
        "shown" => guard.shown(number),
        "keep" => guard.keep(number),
        _ => window.destroy().map_err(|e| e.to_string())?,
    }
    Ok(())
}

/// The window's X, Alt+F4 or the taskbar: ask first while this PC's backend is at work.
fn on_close_requested(window: &tauri::Window, api: &tauri::CloseRequestApi) {
    let app = window.app_handle();
    if !app.state::<BackendProcessManager>().works_here() {
        return;
    }
    match app.state::<CloseGuard>().click(Instant::now()) {
        Click::Close => {}
        Click::Same => api.prevent_close(),
        Click::Ask(number) => {
            if window.emit("close-asked", number).is_err() {
                return;
            }
            api.prevent_close();
            if window.is_minimized().unwrap_or(false) {
                let _ = window.unminimize();
            }
            let _ = window.set_focus();
            let window = window.clone();
            std::thread::spawn(move || {
                std::thread::sleep(close_guard::PAGE_ANSWER);
                if window.state::<CloseGuard>().silent(number) {
                    let _ = window.destroy();
                }
            });
        }
    }
}

#[tauri::command]
async fn reveal_in_folder(path: String) -> Result<(), String> {
    off_main_thread(move || reveal::reveal(&path)).await?
}

/// WebKitGTK offers a page no microphone until its media stream setting is on.
#[cfg(target_os = "linux")]
fn offer_microphone(window: &tauri::WebviewWindow) {
    use webkit2gtk::{SettingsExt, WebViewExt};
    let _ = window.with_webview(|webview| {
        if let Some(settings) = webview.inner().settings() {
            settings.set_enable_media_stream(true);
        }
    });
}

/// WebKitGTK refuses the microphone unless the app says yes, and it has no question of its
/// own: RF's page asks for it only after a click on its microphone button. WebView2 asks the
/// user itself.
fn on_permission(
    webview: tauri::Webview,
    kind: tauri::webview::PermissionKind,
) -> tauri::webview::PermissionResponse {
    use tauri::webview::{PermissionKind, PermissionResponse};
    if cfg!(target_os = "linux")
        && kind == PermissionKind::Microphone
        && webview.url().is_ok_and(|url| own_page(&url))
    {
        return PermissionResponse::Allow;
    }
    PermissionResponse::Default
}

/// The page the app carries, or the development server's.
fn own_page(url: &tauri::Url) -> bool {
    matches!(
        (url.scheme(), url.host_str(), url.port()),
        ("tauri", Some("localhost"), None) | ("http" | "https", Some("tauri.localhost"), None)
    ) || (cfg!(debug_assertions)
        && matches!(
            (url.scheme(), url.host_str(), url.port()),
            ("http", Some("localhost"), Some(5173))
        ))
}

/// Copy a result to a place the user chose (Save As, local backend). The source
/// must be a file; a target that is the source itself is refused.
fn copy_result(from: &Path, to: &Path) -> Result<(), String> {
    if !from.is_file() {
        return Err("The file is no longer there.".into());
    }
    if let (Ok(a), Ok(b)) = (from.canonicalize(), to.canonicalize()) {
        if a == b {
            return Err("Choose a different place than the original file.".into());
        }
    }
    place_result(to, |temp| std::fs::copy(from, temp).map(|_| ()))
}

/// The path itself, or "name (2).png" and so on while a file has that name: several
/// copies go into one folder without a question, so none may replace a file there.
fn free_path(to: PathBuf) -> PathBuf {
    let stem = to
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let suffix = to
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    let mut free = to.clone();
    let mut number = 2;
    while free.exists() {
        free = to.with_file_name(format!("{stem} ({number}){suffix}"));
        number += 1;
    }
    free
}

/// Make a file at the chosen path. `write` fills a temporary one beside it first, so a
/// failure (a full disk) leaves neither half a file under that name nor the temporary one.
fn place_result(to: &Path, write: impl FnOnce(&Path) -> std::io::Result<()>) -> Result<(), String> {
    let parent = to
        .parent()
        .filter(|p| p.is_dir())
        .ok_or_else(|| "The chosen folder does not exist.".to_string())?;
    let name = to
        .file_name()
        .ok_or_else(|| "Choose a file name.".to_string())?
        .to_string_lossy()
        .to_string();
    let temp = parent.join(format!(".{name}.{}.part", Uuid::new_v4()));
    write(&temp)
        .and_then(|()| std::fs::rename(&temp, to))
        .map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            e.to_string()
        })
}

/// Undo encodeURIComponent: header values carry the path as ASCII.
fn percent_decode(text: &str) -> Result<String, String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes
                .get(i + 1..i + 3)
                .and_then(|pair| std::str::from_utf8(pair).ok())
                .ok_or_else(|| "Bad path encoding.".to_string())?;
            out.push(u8::from_str_radix(hex, 16).map_err(|_| "Bad path encoding.".to_string())?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "Bad path encoding.".to_string())
}

#[tauri::command]
async fn save_result_copy(from: String, to: String, keep: Option<bool>) -> Result<(), String> {
    off_main_thread(move || {
        let to = PathBuf::from(to);
        let to = if keep == Some(true) {
            free_path(to)
        } else {
            to
        };
        copy_result(Path::new(&from), &to)
    })
    .await?
}

/// Save downloaded bytes (a remote backend's result) to the path in the
/// `x-rf-path` header (percent-encoded). The body is the raw file. Off the main thread: a
/// video takes seconds on a slow disk, and the window stood still meanwhile.
#[tauri::command(async)]
fn save_result_bytes(request: tauri::ipc::Request<'_>) -> Result<(), String> {
    let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
        return Err("Expected the file's bytes.".into());
    };
    let path = request
        .headers()
        .get("x-rf-path")
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| "Missing the target path.".to_string())?;
    let to = PathBuf::from(percent_decode(path)?);
    let keep = request.headers().contains_key("x-rf-keep");
    let to = if keep { free_path(to) } else { to };
    place_result(&to, |temp| std::fs::write(temp, bytes))
}

pub fn run() {
    let manager = BackendProcessManager::new();
    let mgr_setup = manager.clone();
    let mgr_exit = manager.clone();

    let app = tauri::Builder::default()
        // First: a second launch focuses this window instead of starting another
        // backend on the same GPU.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(manager)
        .manage(CloseGuard::default())
        .on_permission_request(on_permission)
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                on_close_requested(window, api);
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_info,
            connect_remote_backend,
            restart_backend,
            repair_backend,
            set_app_root,
            reveal_in_folder,
            get_start_remote,
            set_start_remote,
            answer_close,
            save_result_copy,
            save_result_bytes,
        ])
        .setup(move |app| {
            #[cfg(target_os = "linux")]
            if let Some(window) = app.get_webview_window("main") {
                offer_microphone(&window);
            }
            let handle = app.handle().clone();
            // Off the main thread: the first start copies the bundled files, and the
            // window should show that instead of standing still.
            std::thread::spawn(move || mgr_setup.start_first(handle));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building RuinedFooocus Tauri application");

    app.run(move |_app_handle, event| {
        if let RunEvent::Exit = event {
            mgr_exit.kill_child();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_apps_own_page_is_its_own() {
        for (address, own) in [
            ("tauri://localhost/", true),
            ("http://tauri.localhost/index.html", true),
            ("http://tauri.localhost:8080/", false),
            ("http://tauri.localhost.evil.example/", false),
            ("https://evil.example/", false),
            ("tauri://evil/", false),
        ] {
            assert_eq!(own_page(&address.parse().unwrap()), own, "{address}");
        }
    }

    /// Copies of several files never replace one that is already in the folder.
    #[test]
    fn a_taken_name_gets_a_number() {
        let dir = std::env::temp_dir().join(format!("rf-free-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let wanted = dir.join("a.b.png");
        assert_eq!(free_path(wanted.clone()), wanted);
        std::fs::write(&wanted, b"1").unwrap();
        assert_eq!(free_path(wanted.clone()), dir.join("a.b (2).png"));
        std::fs::write(dir.join("a.b (2).png"), b"2").unwrap();
        assert_eq!(free_path(wanted), dir.join("a.b (3).png"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A fresh clone gets its venv from a real system Python (never the Windows Store
    /// placeholder). Needs Python 3.10+ installed, as the app itself does.
    #[test]
    fn fresh_folder_gets_a_venv() {
        let dir = std::env::temp_dir().join(format!("rf-venv-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let found = system_python();
        assert!(found.is_some(), "no Python 3.10+ on this machine");
        ensure_venv(&dir).unwrap();
        let python = find_python(&dir);
        assert!(python.starts_with(&dir), "{}", python.display());
        assert!(python.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A first copy that was cut off is done again, and user data stays.
    #[test]
    fn an_interrupted_payload_copy_starts_again() {
        let dir = temp_dir("payload");
        let (payload, target) = (dir.join("payload"), dir.join("target"));
        for (file, text) in [
            ("PAYLOAD_VERSION", "v2\n"),
            ("launch.py", "new"),
            ("ruinedfooocus/a.py", "new"),
        ] {
            let path = payload.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        // A folder where the file belongs makes the copy fail half way.
        std::fs::create_dir_all(target.join("launch.py")).unwrap();
        std::fs::create_dir_all(target.join("outputs")).unwrap();
        std::fs::write(target.join("PAYLOAD_VERSION"), "v1\n").unwrap();
        assert!(refresh_payload(&payload, &target).is_err());
        assert!(!target.join("PAYLOAD_VERSION").exists());

        std::fs::remove_dir(target.join("launch.py")).unwrap();
        refresh_payload(&payload, &target).unwrap();
        let read = |file: &str| std::fs::read_to_string(target.join(file)).unwrap();
        assert_eq!(read("PAYLOAD_VERSION"), "v2\n");
        assert_eq!(read("ruinedfooocus/a.py"), "new");
        assert!(target.join("outputs").is_dir());

        // The same version again: nothing is copied.
        std::fs::write(target.join("launch.py"), "kept").unwrap();
        refresh_payload(&payload, &target).unwrap();
        assert_eq!(read("launch.py"), "kept");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rf-save-{name}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn copies_to_paths_with_spaces_and_unicode() {
        let dir = temp_dir("unicode");
        let from = dir.join("result 01.png");
        std::fs::write(&from, b"png-bytes").unwrap();
        let to = dir.join("Ünïcode 名前 copy.png");
        copy_result(&from, &to).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"png-bytes");
        // Saving again over an existing copy replaces it.
        std::fs::write(&from, b"newer").unwrap();
        copy_result(&from, &to).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"newer");
        // No temporary files are left behind.
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".part"))
            .collect();
        assert!(leftovers.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn refuses_missing_sources_folders_and_the_original() {
        let dir = temp_dir("refuse");
        let from = dir.join("a.wav");
        assert!(copy_result(&from, &dir.join("b.wav")).is_err());
        std::fs::write(&from, b"x").unwrap();
        assert!(copy_result(&from, &dir.join("missing").join("b.wav")).is_err());
        assert!(copy_result(&from, &from).is_err());
        assert_eq!(std::fs::read(&from).unwrap(), b"x");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A full disk, for example: nothing of the attempt stays in the user's folder.
    #[test]
    fn a_failed_write_leaves_nothing_behind() {
        let dir = temp_dir("failed");
        let to = dir.join("clip.mp4");
        std::fs::write(&to, b"earlier").unwrap();
        let done = place_result(&to, |temp| {
            std::fs::write(temp, b"half")?;
            Err(std::io::Error::other("disk full"))
        });
        assert_eq!(done, Err("disk full".into()));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(std::fs::read(&to).unwrap(), b"earlier");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn decodes_percent_encoded_paths() {
        assert_eq!(
            percent_decode("C%3A%5CUsers%5Cme%5C%E5%90%8D%20x.png").unwrap(),
            "C:\\Users\\me\\名 x.png"
        );
        assert!(percent_decode("%ZZ").is_err());
        assert!(percent_decode("abc%4").is_err());
    }

    #[test]
    fn cleans_ansi_and_splits_cursor_up_progress_frames() {
        let sample = "\x1b[32msplit_files/text_encoders/mistral_3_smal(..): reconstructing file: 10% | 1.80GB / 18.0GB\x1b[Asplit_files/text_encoders/mistral_3_smal(..): downloading bytes: 5% | 0.53GB, 82.2MB/s\x1b[0m";
        let frames = clean_terminal_frames(sample);
        assert_eq!(
            frames,
            vec![
                "split_files/text_encoders/mistral_3_smal(..): reconstructing file: 10% | 1.80GB / 18.0GB",
                "split_files/text_encoders/mistral_3_smal(..): downloading bytes: 5% | 0.53GB, 82.2MB/s",
            ]
        );
    }

    #[test]
    fn splits_cr_and_crlf_records_and_updates_progress_in_place() {
        let data = b"Starting backend\r\nsplit_files/a: downloading bytes: 1% | 0.1GB\rsplit_files/a: downloading bytes: 50% | 5.0GB\rsplit_files/a: reconstructing file: 10% | 1.0GB\rsplit_files/a: downloading bytes: 100% | 10.0GB\n";
        let records: Vec<_> = lossy_terminal_records(&data[..]).collect();
        assert_eq!(records.len(), 5);
        assert!(!records[0].1);
        assert!(records[1].1);

        let mut logs = VecDeque::new();
        for (raw, is_cr) in records {
            for frame in clean_terminal_frames(&raw) {
                apply_log_record(&mut logs, format!("[stderr] {frame}"), is_cr);
            }
        }
        assert_eq!(
            logs.into_iter().collect::<Vec<_>>(),
            vec![
                "[stderr] Starting backend",
                "[stderr] split_files/a: downloading bytes: 100% | 10.0GB",
                "[stderr] split_files/a: reconstructing file: 10% | 1.0GB",
            ]
        );
    }
}
