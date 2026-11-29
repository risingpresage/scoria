pub mod http;
pub mod json;
pub mod transport;
pub mod ui;

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use scoria_engine::session::{ChatMessage, GenParams, GenStats, InferenceSession};

use crate::http::{ParseError, read_request, write_response, write_sse_data, write_sse_headers};
use crate::json::{JsonValue, escape_json_str, parse_json};
use crate::transport::{ByteStream, ListenerHandle};

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub model_id: String,
    pub architecture: String,
    pub backend: String,
}

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub tcp: Option<String>,
    pub unix: Option<PathBuf>,
    pub ui_dir: Option<PathBuf>,
    pub no_ui: bool,
}

pub enum StreamEvent {
    Delta(String),
    Done(GenStats),
    Error(String),
}

pub struct Job {
    pub messages: Option<Vec<ChatMessage>>,
    pub raw_prompt: Option<String>,
    pub params: GenParams,
    pub tx: Sender<StreamEvent>,
}

pub struct ServerHandle {
    pub endpoints: Vec<String>,
    shutdown: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl ServerHandle {
    pub fn shutdown(self) {
        self.shutdown.store(true, Ordering::SeqCst);
        for t in self.threads {
            let _ = t.join();
        }
    }

    pub fn wait(self) {
        for t in self.threads {
            let _ = t.join();
        }
    }
}

pub trait WorkerBackend: Send + 'static {
    fn info(&self) -> BackendInfo;
    fn run_job(&mut self, job: Job);
}

fn run_session_job(sess: &mut InferenceSession, job: Job) {
    let prompt = if let Some(msgs) = job.messages.as_ref() {
        sess.format_chat(msgs)
    } else {
        job.raw_prompt.unwrap_or_default()
    };
    let tx = job.tx.clone();
    match sess.generate_stream(&prompt, &job.params, |delta, _| {
        tx.send(StreamEvent::Delta(delta.to_string())).is_ok()
    }) {
        Ok(stats) => {
            let _ = job.tx.send(StreamEvent::Done(stats));
        }
        Err(e) => {
            let _ = job.tx.send(StreamEvent::Error(e.to_string()));
        }
    }
}

/// Runs the blocking HTTP + UDS server using a factory that opens [`InferenceSession`]
/// directly on the dedicated engine thread (keeping `!Send` HIP/Rc state thread-local).
pub fn serve_session_factory<F>(make_session: F, cfg: ServeConfig) -> io::Result<ServerHandle>
where
    F: FnOnce() -> Result<InferenceSession, String> + Send + 'static,
{
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<BackendInfo, String>>(1);
    let (job_tx, job_rx) = mpsc::channel::<Job>();

    let engine_thread = thread::Builder::new()
        .name("scoria-engine".into())
        .spawn(move || {
            let mut sess = match make_session() {
                Ok(s) => s,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            let info = BackendInfo {
                model_id: sess.model_name.clone(),
                architecture: sess.config.architecture.clone(),
                backend: if sess.gpu_active { "gpu" } else { "cpu" }.into(),
            };
            if init_tx.send(Ok(info)).is_err() {
                return;
            }
            while let Ok(job) = job_rx.recv() {
                run_session_job(&mut sess, job);
            }
        })?;

    let info = init_rx
        .recv()
        .map_err(|_| io::Error::other("engine worker exited during initialization"))?
        .map_err(io::Error::other)?;

    start_listeners_with_channel(info, job_tx, vec![engine_thread], cfg)
}

/// Runs the server directly with a preconstructed [`InferenceSession`] if it was already
/// opened on a caller willing to pass a `Box<dyn FnOnce() -> ...>` or inside single-thread test.
pub fn start_with_backend<B: WorkerBackend>(
    mut backend: B,
    cfg: ServeConfig,
) -> io::Result<ServerHandle> {
    let info = backend.info();
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let worker_thread = thread::Builder::new()
        .name("scoria-worker".into())
        .spawn(move || {
            while let Ok(job) = job_rx.recv() {
                backend.run_job(job);
            }
        })?;
    start_listeners_with_channel(info, job_tx, vec![worker_thread], cfg)
}

fn start_listeners_with_channel(
    info: BackendInfo,
    job_tx: Sender<Job>,
    mut threads: Vec<JoinHandle<()>>,
    cfg: ServeConfig,
) -> io::Result<ServerHandle> {
    let mut listeners = Vec::new();
    if let Some(addr) = &cfg.tcp {
        listeners.push(ListenerHandle::bind_tcp(addr)?);
    }
    if let Some(sock) = &cfg.unix {
        listeners.push(ListenerHandle::bind_unix(sock)?);
    }
    if listeners.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "at least one TCP or Unix socket listener must be configured",
        ));
    }

    let endpoints: Vec<String> = listeners.iter().map(|l| l.describe()).collect();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shared_info = Arc::new(info);
    let ui_dir = Arc::new(cfg.ui_dir);

    for listener in listeners {
        listener.set_nonblocking(true)?;
        let tx = job_tx.clone();
        let shut = shutdown.clone();
        let inf = shared_info.clone();
        let ui = ui_dir.clone();
        let no_ui = cfg.no_ui;
        let handle = thread::Builder::new()
            .name(format!("scoria-accept-{}", listener.describe()))
            .spawn(move || {
                while !shut.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok(stream) => {
                            let tx_conn = tx.clone();
                            let inf_conn = inf.clone();
                            let ui_conn = ui.clone();
                            thread::spawn(move || {
                                handle_connection(
                                    stream,
                                    &inf_conn,
                                    &tx_conn,
                                    ui_conn.as_deref(),
                                    no_ui,
                                );
                            });
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(20));
                        }
                        Err(_) => break,
                    }
                }
            })?;
        threads.push(handle);
    }

    Ok(ServerHandle {
        endpoints,
        shutdown,
        threads,
    })
}

fn handle_connection(
    mut stream: Box<dyn ByteStream>,
    info: &BackendInfo,
    job_tx: &Sender<Job>,
    ui_dir: Option<&std::path::Path>,
    no_ui: bool,
) {
    let req = match read_request(&mut stream) {
        Ok(r) => r,
        Err(ParseError::Eof) | Err(ParseError::Io(_)) => return,
        Err(ParseError::PayloadTooLarge) => {
            let _ = write_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                br#"{"error":{"message":"payload too large"}}"#,
            );
            return;
        }
        Err(ParseError::BadRequest(msg)) => {
            let mut body = String::from(r#"{"error":{"message":"#);
            escape_json_str(msg, &mut body);
            body.push_str("}}");
            let _ = write_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                body.as_bytes(),
            );
            return;
        }
    };

    if req.method == "OPTIONS" {
        let _ = write_response(&mut stream, 204, "No Content", "text/plain", b"");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let mut body = String::from(r#"{"status":"ok","model":"#);
            escape_json_str(&info.model_id, &mut body);
            body.push_str(r#","architecture":"#);
            escape_json_str(&info.architecture, &mut body);
            body.push_str(r#","backend":"#);
            escape_json_str(&info.backend, &mut body);
            body.push('}');
            let _ = write_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/models") => {
            let mut body = String::from(r#"{"object":"list","data":[{"id":"#);
            escape_json_str(&info.model_id, &mut body);
            body.push_str(r#","object":"model","owned_by":"scoria","architecture":"#);
            escape_json_str(&info.architecture, &mut body);
            body.push_str(r#","backend":"#);
            escape_json_str(&info.backend, &mut body);
            body.push_str("}]}");
            let _ = write_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("POST", "/v1/chat/completions") => {
            handle_completion(&mut stream, info, job_tx, &req.body, true);
        }
        ("POST", "/v1/completions") => {
            handle_completion(&mut stream, info, job_tx, &req.body, false);
        }
        ("GET", path) if !no_ui => {
            if let Some((bytes, mime)) = ui::lookup_asset(path, ui_dir) {
                let _ = write_response(&mut stream, 200, "OK", mime, &bytes);
            } else {
                let _ = write_response(
                    &mut stream,
                    404,
                    "Not Found",
                    "application/json",
                    br#"{"error":{"message":"not found"}}"#,
                );
            }
        }
        _ => {
            let _ = write_response(
                &mut stream,
                404,
                "Not Found",
                "application/json",
                br#"{"error":{"message":"not found"}}"#,
            );
        }
    }
}

fn handle_completion(
    stream: &mut Box<dyn ByteStream>,
    info: &BackendInfo,
    job_tx: &Sender<Job>,
    body: &[u8],
    is_chat: bool,
) {
    let text = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            let _ = write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"body must be UTF-8"}}"#,
            );
            return;
        }
    };
    let json = match parse_json(text) {
        Ok(v) => v,
        Err(e) => {
            let mut body = String::from(r#"{"error":{"message":"#);
            escape_json_str(&e, &mut body);
            body.push_str("}}");
            let _ = write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                body.as_bytes(),
            );
            return;
        }
    };

    let want_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonValue::as_f64)
        .map(|n| n.clamp(1.0, 16384.0) as usize)
        .unwrap_or(512);
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = json
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;
    let stop = match json.get("stop") {
        Some(JsonValue::String(s)) => vec![s.clone()],
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    };

    let (messages, raw_prompt) = if is_chat {
        let Some(arr) = json.get("messages").and_then(JsonValue::as_array) else {
            let _ = write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"missing messages array"}}"#,
            );
            return;
        };
        let mut msgs = Vec::with_capacity(arr.len());
        for m in arr {
            let role = m
                .get("role")
                .and_then(JsonValue::as_str)
                .unwrap_or("user")
                .to_string();
            let content = m
                .get("content")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            msgs.push(ChatMessage { role, content });
        }
        (Some(msgs), None)
    } else {
        let Some(p) = json.get("prompt").and_then(JsonValue::as_str) else {
            let _ = write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"missing prompt string"}}"#,
            );
            return;
        };
        (None, Some(p.to_string()))
    };

    let (tx, rx) = mpsc::channel();
    if job_tx
        .send(Job {
            messages,
            raw_prompt,
            params: GenParams {
                max_tokens,
                temperature,
                top_p,
                ignore_eos: false,
                stop,
                seed: 0x9e37_79b9_7f4a_7c15,
            },
            tx,
        })
        .is_err()
    {
        let _ = write_response(
            stream,
            503,
            "Service Unavailable",
            "application/json",
            br#"{"error":{"message":"engine stopped"}}"#,
        );
        return;
    }

    if want_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Delta(delta) => {
                    let payload = format_sse_chunk(&info.model_id, &delta, is_chat, None);
                    if write_sse_data(stream, &payload).is_err() {
                        return;
                    }
                }
                StreamEvent::Done(stats) => {
                    let payload = format_sse_chunk(&info.model_id, "", is_chat, Some(&stats));
                    let _ = write_sse_data(stream, &payload);
                    let _ = write_sse_data(stream, "[DONE]");
                    return;
                }
                StreamEvent::Error(e) => {
                    let mut payload = String::from(r#"{"error":{"message":"#);
                    escape_json_str(&e, &mut payload);
                    payload.push_str("}}");
                    let _ = write_sse_data(stream, &payload);
                    return;
                }
            }
        }
    } else {
        let mut full = String::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Delta(d) => full.push_str(&d),
                StreamEvent::Done(stats) => {
                    let resp = format_completion_json(&info.model_id, &full, is_chat, &stats);
                    let _ = write_response(stream, 200, "OK", "application/json", resp.as_bytes());
                    return;
                }
                StreamEvent::Error(e) => {
                    let mut body = String::from(r#"{"error":{"message":"#);
                    escape_json_str(&e, &mut body);
                    body.push_str("}}");
                    let _ = write_response(
                        stream,
                        500,
                        "Internal Server Error",
                        "application/json",
                        body.as_bytes(),
                    );
                    return;
                }
            }
        }
    }
}

fn format_sse_chunk(model: &str, delta: &str, is_chat: bool, stats: Option<&GenStats>) -> String {
    let mut s = String::from(r#"{"id":"scoria-1","object":"#);
    s.push_str(if is_chat {
        r#""chat.completion.chunk""#
    } else {
        r#""text_completion""#
    });
    s.push_str(r#","model":"#);
    escape_json_str(model, &mut s);
    if let Some(st) = stats {
        s.push_str(r#","choices":[{"index":0,"#);
        if is_chat {
            s.push_str(r#""delta":{}"#);
        } else {
            s.push_str(r#""text":"""#);
        }
        s.push_str(r#","finish_reason":"stop"}],"usage":{"prompt_tokens":"#);
        s.push_str(&st.prompt_tokens.to_string());
        s.push_str(r#","completion_tokens":"#);
        s.push_str(&st.generated_tokens.to_string());
        s.push_str(r#","total_tokens":"#);
        s.push_str(&(st.prompt_tokens + st.generated_tokens).to_string());
        s.push_str("}}");
    } else {
        s.push_str(r#","choices":[{"index":0,"#);
        if is_chat {
            s.push_str(r#""delta":{"content":"#);
            escape_json_str(delta, &mut s);
            s.push('}');
        } else {
            s.push_str(r#""text":"#);
            escape_json_str(delta, &mut s);
        }
        s.push_str(r#","finish_reason":null}]}"#);
    }
    s
}

fn format_completion_json(model: &str, text: &str, is_chat: bool, stats: &GenStats) -> String {
    let mut s = String::from(r#"{"id":"scoria-1","object":"#);
    s.push_str(if is_chat {
        r#""chat.completion""#
    } else {
        r#""text_completion""#
    });
    s.push_str(r#","model":"#);
    escape_json_str(model, &mut s);
    s.push_str(r#","choices":[{"index":0,"#);
    if is_chat {
        s.push_str(r#""message":{"role":"assistant","content":"#);
        escape_json_str(text, &mut s);
        s.push('}');
    } else {
        s.push_str(r#""text":"#);
        escape_json_str(text, &mut s);
    }
    s.push_str(r#","finish_reason":"stop"}],"usage":{"prompt_tokens":"#);
    s.push_str(&stats.prompt_tokens.to_string());
    s.push_str(r#","completion_tokens":"#);
    s.push_str(&stats.generated_tokens.to_string());
    s.push_str(r#","total_tokens":"#);
    s.push_str(&(stats.prompt_tokens + stats.generated_tokens).to_string());
    s.push_str("}}");
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::os::unix::net::UnixStream;

    struct MockBackend;

    impl WorkerBackend for MockBackend {
        fn info(&self) -> BackendInfo {
            BackendInfo {
                model_id: "mock-model".into(),
                architecture: "qwen2".into(),
                backend: "cpu".into(),
            }
        }

        fn run_job(&mut self, job: Job) {
            let reply = if let Some(msgs) = job.messages {
                format!(
                    "echo:{}",
                    msgs.last().map(|m| m.content.as_str()).unwrap_or("")
                )
            } else {
                format!("raw:{}", job.raw_prompt.unwrap_or_default())
            };
            let _ = job.tx.send(StreamEvent::Delta(reply));
            let _ = job.tx.send(StreamEvent::Done(GenStats {
                prompt_tokens: 4,
                generated_tokens: 1,
                ..GenStats::default()
            }));
        }
    }

    fn exchange<S: Read + Write>(mut stream: S, req: &str) -> String {
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut out = String::new();
        stream.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn tcp_and_uds_serve_health_ui_and_streaming_chat() {
        let sock =
            std::env::temp_dir().join(format!("scoria_srv_test_{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock);

        let srv = start_with_backend(
            MockBackend,
            ServeConfig {
                tcp: Some("127.0.0.1:0".into()),
                unix: Some(sock.clone()),
                ui_dir: None,
                no_ui: false,
            },
        )
        .expect("start dual listener server");

        let tcp_addr = srv.endpoints[0]
            .strip_prefix("http://")
            .unwrap()
            .to_string();

        // 1. TCP GET /health & GET /
        let health = exchange(
            TcpStream::connect(&tcp_addr).unwrap(),
            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(
            health.contains("200 OK") && health.contains("\"mock-model\""),
            "{health}"
        );

        let index = exchange(
            TcpStream::connect(&tcp_addr).unwrap(),
            "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(
            index.contains("200 OK") && index.contains("text/html"),
            "{index}"
        );

        let not_found = exchange(
            TcpStream::connect(&tcp_addr).unwrap(),
            "GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(not_found.contains("404 Not Found"), "{not_found}");

        // 2. Unix domain socket POST /v1/chat/completions (streaming SSE)
        let body = r#"{"messages":[{"role":"user","content":"ping"}],"stream":true}"#;
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let sse = exchange(UnixStream::connect(&sock).unwrap(), &sse_req);
        assert!(
            sse.contains("text/event-stream")
                && sse.contains("echo:ping")
                && sse.contains("[DONE]"),
            "{sse}"
        );

        srv.shutdown();
        assert!(
            !sock.exists(),
            "socket file should be cleaned up on shutdown"
        );
    }
}
