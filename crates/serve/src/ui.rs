use std::fs;
use std::path::{Component, Path};

const INDEX_HTML: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/frontend/index.html"));
const STYLE_CSS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/frontend/style.css"));
const APP_JS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/frontend/app.js"));

pub fn lookup_asset(path: &str, ui_dir: Option<&Path>) -> Option<(Vec<u8>, &'static str)> {
    let rel = match path {
        "/" | "/index.html" => "index.html",
        "/style.css" => "style.css",
        "/app.js" => "app.js",
        other => other.trim_start_matches('/'),
    };
    let mime = mime_for(rel)?;

    if let Some(dir) = ui_dir {
        let rel_path = Path::new(rel);
        if rel_path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
        {
            return None;
        }
        let target = dir.join(rel_path);
        if let Ok(bytes) = fs::read(target) {
            return Some((bytes, mime));
        }
    }

    match rel {
        "index.html" => Some((INDEX_HTML.to_vec(), mime)),
        "style.css" => Some((STYLE_CSS.to_vec(), mime)),
        "app.js" => Some((APP_JS.to_vec(), mime)),
        _ => None,
    }
}

fn mime_for(rel: &str) -> Option<&'static str> {
    if rel.ends_with(".html") {
        Some("text/html; charset=utf-8")
    } else if rel.ends_with(".css") {
        Some("text/css; charset=utf-8")
    } else if rel.ends_with(".js") {
        Some("application/javascript; charset=utf-8")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_rejects_traversal_and_serves_embedded_assets() {
        assert!(lookup_asset("/../etc/passwd", None).is_none());
        assert!(lookup_asset("/../etc/passwd.html", Some(Path::new("/tmp"))).is_none());
        let (html, mime) = lookup_asset("/", None).expect("embedded index.html");
        assert!(mime.starts_with("text/html"));
        assert!(String::from_utf8_lossy(&html).contains("scoria"));
    }
}
