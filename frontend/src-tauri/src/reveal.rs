//! "Show in folder" and "Open this folder".

use std::path::{Path, PathBuf};

/// Explorer refuses paths of 260 characters and more, also where the file system takes them.
#[cfg(any(windows, test))]
const SHELL_PATH: usize = 247;

/// The path in the system's own spelling (`D:/a/../b` becomes `D:\b`), if it exists.
fn existing(path: &str) -> Result<PathBuf, String> {
    let gone = || "This file or folder is no longer there.".to_string();
    if path.trim().is_empty() {
        return Err(gone());
    }
    let target = std::path::absolute(path).map_err(|_| gone())?;
    if target.exists() {
        Ok(target)
    } else {
        Err(gone())
    }
}

/// The nearest folder above whose path Explorer takes.
#[cfg(any(windows, test))]
fn shell_folder(path: &Path) -> &Path {
    path.ancestors()
        .find(|p| p.as_os_str().len() <= SHELL_PATH)
        .unwrap_or(path)
}

pub fn reveal(path: &str) -> Result<(), String> {
    let target = existing(path)?;
    show(&target)
}

#[cfg(windows)]
fn show(target: &Path) -> Result<(), String> {
    // The shell's own calls, not explorer.exe with arguments: that splits at a comma and
    // takes "/" for an option, and then opens Documents.
    if target.is_file()
        && target.as_os_str().len() <= SHELL_PATH
        && tauri_plugin_opener::reveal_item_in_dir(target).is_ok()
    {
        return Ok(());
    }
    let folder = if target.is_file() {
        target.parent().unwrap_or(target)
    } else {
        target
    };
    open_folder(shell_folder(folder))
}

#[cfg(windows)]
fn open_folder(folder: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    let path: Vec<u16> = folder.as_os_str().encode_wide().chain([0]).collect();
    let verb: Vec<u16> = "explore\0".encode_utf16().collect();
    let done = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            path.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    if done as usize > 32 {
        Ok(())
    } else {
        Err("The folder could not be opened.".into())
    }
}

#[cfg(not(windows))]
fn show(target: &Path) -> Result<(), String> {
    let folder = if target.is_file() {
        target.parent().unwrap_or(target)
    } else {
        target
    };
    std::process::Command::new("xdg-open")
        .arg(folder)
        .spawn()
        .map(|mut child| {
            // Its end is taken note of, or it stays in the process list until the app ends.
            std::thread::spawn(move || child.wait());
        })
        .map_err(|_| "The folder could not be opened.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_any_spelling_and_refuses_what_is_gone() {
        let dir = std::env::temp_dir().join(format!("rf-reveal-{}", uuid::Uuid::new_v4()));
        let deep = dir.join("a, b & c").join("Ünï 名前");
        std::fs::create_dir_all(&deep).unwrap();
        let file = deep.join("result, 1.png");
        std::fs::write(&file, b"x").unwrap();
        let slashes = file.to_string_lossy().replace('\\', "/");
        assert_eq!(existing(&slashes).unwrap(), file);
        assert_eq!(existing(&format!("{slashes}/../")).unwrap(), {
            let mut folder = deep.clone();
            folder.push("");
            folder
        });
        for gone in ["", "  ", &format!("{slashes}.gone")] {
            assert!(existing(gone).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_very_long_path_opens_the_nearest_folder_explorer_takes() {
        let dir = std::env::temp_dir().join(format!("rf-long-{}", uuid::Uuid::new_v4()));
        let mut deep = dir.clone();
        while deep.as_os_str().len() < 300 {
            deep.push("a folder with a long name");
        }
        std::fs::create_dir_all(&deep).unwrap();
        let found = existing(&deep.to_string_lossy()).unwrap();
        assert_eq!(found, deep);
        let shown = shell_folder(&found);
        assert!(shown.as_os_str().len() <= SHELL_PATH && shown.starts_with(&dir));
        assert_eq!(shell_folder(&dir), dir);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
