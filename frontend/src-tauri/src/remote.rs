//! The RuinedFooocus on another PC that the app connects to when it starts. Only its
//! address is kept: the file never holds a token, a name or a password.

use std::path::Path;
use tauri::Url;

/// The address without anything secret or needless in it.
pub fn clean_address(text: &str) -> Result<String, String> {
    let wrong = || "Enter an address such as http://192.168.1.50:7860.".to_string();
    let mut url = Url::parse(text.trim()).map_err(|_| wrong())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(wrong());
    }
    url.set_username("").map_err(|_| wrong())?;
    url.set_password(None).map_err(|_| wrong())?;
    url.set_query(None);
    url.set_fragment(None);
    Ok(url.to_string().trim_end_matches('/').to_string())
}

pub fn read(file: &Path) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    clean_address(text.lines().next()?).ok()
}

/// Keep this address, or forget it (`None`).
pub fn write(file: &Path, address: Option<&str>) -> Result<(), String> {
    let Some(address) = address else {
        return match std::fs::remove_file(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        };
    };
    let address = clean_address(address)?;
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    }
    std::fs::write(file, address).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_secret_is_kept() {
        for (given, kept) in [
            (" http://pc:7860/ ", "http://pc:7860"),
            (
                "http://me:secret@pc:7860/?token=secret#secret",
                "http://pc:7860",
            ),
            ("https://home.example/rf/", "https://home.example/rf"),
        ] {
            assert_eq!(clean_address(given).unwrap(), kept);
        }
        for wrong in ["", "pc:7860", "file:///C:/secret", "javascript:alert(1)"] {
            assert!(clean_address(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn kept_and_forgotten() {
        let dir = std::env::temp_dir().join(format!("rf-remote-{}", uuid::Uuid::new_v4()));
        let file = dir.join("remote.txt");
        assert_eq!(read(&file), None);
        write(&file, Some("http://me:secret@pc:7860")).unwrap();
        assert!(!std::fs::read_to_string(&file).unwrap().contains("secret"));
        assert_eq!(read(&file).as_deref(), Some("http://pc:7860"));
        write(&file, None).unwrap();
        write(&file, None).unwrap();
        assert_eq!(read(&file), None);
        // A damaged file starts this PC's own backend.
        std::fs::write(&file, "\u{0}\u{0}").unwrap();
        assert_eq!(read(&file), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
