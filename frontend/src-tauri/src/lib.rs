use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, RunEvent};
use uuid::Uuid;

const MAX_LOG_LINES: usize = 500;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub url: String,
    pub token: String,
    pub status: String, // "starting" | "ready" | "error" | "remote" | "stopped"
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
        }
    }

    fn push_log(&self, app: &AppHandle, line: String) {
        let mut state = self.inner.lock().unwrap();
        if state.logs.len() >= MAX_LOG_LINES {
            state.logs.pop_front();
        }
        state.logs.push_back(line.clone());
        let _ = app.emit("backend-log", line);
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

    fn kill_child(&self) {
        let mut child_opt = {
            let mut state = self.inner.lock().unwrap();
            state.generation += 1;
            state.child.take()
        };
        if let Some(mut child) = child_opt.take() {
            let pid = child.id();
            #[cfg(target_os = "windows")]
            {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn start_local(&self, app: AppHandle) {
        self.start_backend(app, false);
    }

    /// Start the local backend; `repair` reinstalls every package first.
    fn start_backend(&self, app: AppHandle, repair: bool) {
        self.kill_child();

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

        let Some(root) = find_repo_root(&app) else {
            let msg = "Could not find the RuinedFooocus folder. Choose the folder that contains launch.py.".to_string();
            {
                let mut state = self.inner.lock().unwrap();
                state.info.status = "error".into();
                state.info.error = Some(msg.clone());
            }
            self.push_log(&app, msg);
            self.emit_status(&app);
            return;
        };

        let python = find_python(&root);
        let port = pick_free_port().unwrap_or(7860);
        let token = Uuid::new_v4().to_string();
        let url = format!("http://127.0.0.1:{}", port);

        let generation = {
            let mut state = self.inner.lock().unwrap();
            state.logs.clear();
            state.info = BackendInfo {
                url: url.clone(),
                token: token.clone(),
                status: "starting".into(),
                is_remote: false,
                error: None,
                logs: Vec::new(),
            };
            state.generation
        };
        self.push_log(
            &app,
            format!("Starting backend ({}) on {} ...", python.display(), url),
        );
        self.emit_status(&app);

        let mut cmd = Command::new(&python);
        cmd.current_dir(&root)
            .args([
                "-u",
                "launch.py",
                "--backend-only",
                "--port",
                &port.to_string(),
            ])
            // Extra launch.py options, e.g. "--settings dev --skip-dependency-install".
            .args(
                std::env::var("RF_BACKEND_ARGS")
                    .unwrap_or_default()
                    .split_whitespace(),
            )
            .args(if repair { vec!["--repair"] } else { vec![] })
            .env("RF_SESSION_TOKEN", &token)
            // UTF-8 output on every Windows code page; the readers below decode lossily.
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                {
                    let mut state = self.inner.lock().unwrap();
                    state.child = Some(child);
                }

                if let Some(out) = stdout {
                    let mgr = self.clone();
                    let app_handle = app.clone();
                    std::thread::spawn(move || {
                        for line in lossy_lines(out) {
                            if let Some(rest) = line.strip_prefix("RF_SERVER_READY ") {
                                if let Ok(val) = serde_json::from_str::<serde_json::Value>(rest) {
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
                            mgr.push_log(&app_handle, line);
                        }
                        // Process stdout closed — check if it exited unexpectedly.
                        let mut state = mgr.inner.lock().unwrap();
                        if state.generation == generation && state.info.status == "starting" {
                            state.info.status = "error".into();
                            state.info.error =
                                Some("Backend process exited before becoming ready.".into());
                            drop(state);
                            mgr.emit_status(&app_handle);
                        }
                    });
                }

                if let Some(err) = stderr {
                    let mgr = self.clone();
                    let app_handle = app.clone();
                    std::thread::spawn(move || {
                        for line in lossy_lines(err) {
                            mgr.push_log(&app_handle, format!("[stderr] {}", line));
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
                {
                    let mut state = self.inner.lock().unwrap();
                    if state.generation == generation {
                        state.info.status = "error".into();
                        state.info.error = Some(msg.clone());
                    }
                }
                self.push_log(&app, msg);
                self.emit_status(&app);
            }
        }
    }
}

/// Lines of a child's output, decoded lossily: one invalid byte must not stop the
/// reader, or the pipe fills and the backend blocks on its next write.
fn lossy_lines<R: Read>(stream: R) -> impl Iterator<Item = String> {
    let mut reader = BufReader::new(stream);
    std::iter::from_fn(move || {
        let mut buf = Vec::new();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(
                String::from_utf8_lossy(&buf)
                    .trim_end_matches(['\r', '\n'])
                    .to_string(),
            ),
        }
    })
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
    PathBuf::from("python")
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
        mgr.kill_child();
        {
            let mut inner = mgr.inner.lock().unwrap();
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

#[tauri::command]
fn reveal_in_folder(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.exists() {
        return Err("File or folder does not exist.".into());
    }
    #[cfg(target_os = "windows")]
    {
        let arg = if target.is_file() {
            format!("/select,{}", target.display())
        } else {
            target.display().to_string()
        };
        Command::new("explorer")
            .arg(arg)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .args(["-R", &target.display().to_string()])
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dir = if target.is_file() {
            target.parent().unwrap_or(&target)
        } else {
            &target
        };
        Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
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
        .invoke_handler(tauri::generate_handler![
            get_backend_info,
            connect_remote_backend,
            restart_backend,
            repair_backend,
            set_app_root,
            reveal_in_folder,
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            mgr_setup.start_local(handle);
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
