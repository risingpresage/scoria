use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use scoria_engine::session::{InferenceSession, SessionOptions};
use scoria_serve::{ServeConfig, serve_session_factory};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: i32) {
    STOP_REQUESTED.store(true, Ordering::Relaxed);
}

fn install_signal_handlers() {
    unsafe extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe {
        let _ = signal(SIGINT, handle_signal);
        let _ = signal(SIGTERM, handle_signal);
    }
}

fn help() {
    println!(
        "Usage: scoria serve [<model.gguf>] [options]\n\n\
         Model selection (in order):\n\
         \x20 -m, --model <path>      Path to GGUF model\n\
         \x20 <model.gguf>            Positional path\n\
         \x20 $SCORIA_MODEL           Fallback environment variable\n\n\
         Options:\n\
         \x20 --listen <addr>         TCP bind address or unix:///path.sock (default: 127.0.0.1:8080)\n\
         \x20 --unix-socket <path>    Also (or solely) listen on a Unix domain socket\n\
         \x20 --ui-dir <dir>          Serve web UI files from disk instead of bundled assets\n\
         \x20 --no-ui                 Disable web UI routes (API only)\n\
         \x20 --no-gpu                Force CPU execution (inkling2_loop only)\n\
         \x20 --max-seq <N>           Maximum context length (default: 2048)\n\
         \x20 --kv-f16                Use F16 KV cache on Qwen2/3\n\
         \x20 -h, --help              Show this help"
    );
}

pub fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        help();
        return Ok(());
    }

    let mut model_flag: Option<PathBuf> = None;
    let mut listen_arg: Option<String> = None;
    let mut unix_arg: Option<PathBuf> = None;
    let mut ui_dir: Option<PathBuf> = None;
    let mut no_ui = false;
    let mut no_gpu = false;
    let mut max_seq = 2048usize;
    let mut kv_f16 = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, Box<dyn Error>> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}").into())
        };
        match a {
            "-m" | "--model" => model_flag = Some(PathBuf::from(next(&mut i, a)?)),
            "--listen" => listen_arg = Some(next(&mut i, a)?),
            "--unix-socket" => unix_arg = Some(PathBuf::from(next(&mut i, a)?)),
            "--ui-dir" => ui_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--max-seq" => max_seq = next(&mut i, a)?.parse()?,
            "--no-ui" => no_ui = true,
            "--no-gpu" => no_gpu = true,
            "--kv-f16" => kv_f16 = true,
            _ if a.starts_with('-') => return Err(format!("unknown flag: {a}").into()),
            _ => positionals.push(args[i].clone()),
        }
        i += 1;
    }

    let (model_path, rest) = crate::resolve_model_and_rest(model_flag, &positionals)?;
    if !rest.is_empty() {
        return Err(format!("unexpected positional argument: {}", rest[0]).into());
    }

    let (tcp, unix) = match (listen_arg, unix_arg) {
        (None, None) => (Some("127.0.0.1:8080".to_string()), None),
        (Some(l), u) if l.starts_with("unix://") => {
            let sock = PathBuf::from(l.trim_start_matches("unix://"));
            if u.is_some() {
                return Err("cannot pass --unix-socket alongside --listen unix://...".into());
            }
            (None, Some(sock))
        }
        (Some(l), u) => (Some(l), u),
        (None, Some(u)) => (None, Some(u)),
    };

    STOP_REQUESTED.store(false, Ordering::SeqCst);
    install_signal_handlers();

    let model_name = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scoria-model")
        .to_string();
    let handle = serve_session_factory(
        move || {
            InferenceSession::open(
                &model_path,
                SessionOptions {
                    no_gpu,
                    max_seq,
                    kv_f16,
                },
            )
            .map_err(|e| e.to_string())
        },
        ServeConfig {
            tcp,
            unix,
            ui_dir,
            no_ui,
        },
    )?;

    eprintln!(
        "scoria serve: {model_name} (backend: {})",
        if no_gpu { "cpu" } else { "gpu" }
    );
    for ep in &handle.endpoints {
        eprintln!("  listen: {ep}");
        if !no_ui && ep.starts_with("http://") {
            eprintln!("  web ui: {ep}/");
        }
    }
    eprintln!(
        "  api:    POST /v1/chat/completions, POST /v1/completions, GET /v1/models, GET /health"
    );

    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(50));
    }
    handle.shutdown();
    Ok(())
}
