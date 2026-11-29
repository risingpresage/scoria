use std::error::Error;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;

use scoria_engine::session::{ChatMessage, GenParams, InferenceSession, SessionOptions};

fn help() {
    println!(
        "Usage: scoria ask [<model.gguf>] [prompt...]\n\n\
         Model selection (in order):\n\
         \x20 -m, --model <path>     Path to GGUF model\n\
         \x20 <model.gguf>           First positional arg if .gguf or an existing file\n\
         \x20 $SCORIA_MODEL          Fallback environment variable\n\n\
         Options:\n\
         \x20 -n, --max-tokens <N>   Maximum tokens to generate (default: 512)\n\
         \x20 -t, --temp <F>         Sampling temperature; 0 = greedy (default: 0.0)\n\
         \x20     --top-p <F>        Nucleus sampling cutoff (default: 0.95)\n\
         \x20 -s, --system <text>    System prompt\n\
         \x20     --raw              Send prompt without ChatML formatting\n\
         \x20     --chat             Interactive multi-turn chat REPL (/reset, /exit)\n\
         \x20     --no-gpu           Force CPU execution (inkling2_loop only)\n\
         \x20     --max-seq <N>      Maximum context length (default: 2048)\n\
         \x20     --kv-f16           Use F16 KV cache on Qwen2/3\n\
         \x20     --stats            Always print token rate summary to stderr\n\
         \x20 -q, --quiet            Suppress stats summary\n\
         \x20 -h, --help             Show this help"
    );
}

pub fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        help();
        return Ok(());
    }

    let mut model_flag: Option<PathBuf> = None;
    let mut max_tokens = 512usize;
    let mut temperature = 0.0f32;
    let mut top_p = 0.95f32;
    let mut system: Option<String> = None;
    let mut raw = false;
    let mut chat_mode = false;
    let mut no_gpu = false;
    let mut max_seq = 2048usize;
    let mut kv_f16 = false;
    let mut force_stats = false;
    let mut quiet = false;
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
            "-n" | "--max-tokens" => max_tokens = next(&mut i, a)?.parse()?,
            "-t" | "--temp" | "--temperature" => temperature = next(&mut i, a)?.parse()?,
            "--top-p" => top_p = next(&mut i, a)?.parse()?,
            "-s" | "--system" => system = Some(next(&mut i, a)?),
            "--max-seq" => max_seq = next(&mut i, a)?.parse()?,
            "--raw" => raw = true,
            "--chat" => chat_mode = true,
            "--no-gpu" => no_gpu = true,
            "--kv-f16" => kv_f16 = true,
            "--stats" => force_stats = true,
            "-q" | "--quiet" => quiet = true,
            _ if a.starts_with('-') => return Err(format!("unknown flag: {a}").into()),
            _ => positionals.push(args[i].clone()),
        }
        i += 1;
    }

    let (model_path, prompt_parts) = crate::resolve_model_and_rest(model_flag, &positionals)?;

    let mut stdin_text = String::new();
    let stdin_is_tty = io::stdin().is_terminal();
    if !stdin_is_tty && !chat_mode {
        io::stdin().read_to_string(&mut stdin_text)?;
    }
    let arg_prompt = prompt_parts.join(" ");
    let combined_prompt = match (stdin_text.trim().is_empty(), arg_prompt.trim().is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdin_text.trim_end().to_string(),
        (true, false) => arg_prompt,
        (false, false) => format!("{}\n\n{}", stdin_text.trim_end(), arg_prompt),
    };

    let mut session = InferenceSession::open(
        &model_path,
        SessionOptions {
            no_gpu,
            max_seq,
            kv_f16,
        },
    )?;

    let params = GenParams {
        max_tokens,
        temperature,
        top_p,
        ignore_eos: false,
        stop: vec!["<|im_end|>".into(), "<|endoftext|>".into()],
        seed: 0x9e37_79b9_7f4a_7c15,
    };

    let show_stats = !quiet && (force_stats || io::stdout().is_terminal());

    if chat_mode || (combined_prompt.is_empty() && stdin_is_tty) {
        return run_repl(&mut session, system.as_deref(), &params, show_stats);
    }
    if combined_prompt.is_empty() {
        return Err("empty prompt on stdin and no prompt arguments provided".into());
    }

    let formatted = if raw {
        combined_prompt
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = &system {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: sys.clone(),
            });
        }
        msgs.push(ChatMessage {
            role: "user".into(),
            content: combined_prompt,
        });
        session.format_chat(&msgs)
    };

    let mut stdout = io::stdout();
    let stats = session.generate_stream(&formatted, &params, |delta, _| {
        let _ = stdout.write_all(delta.as_bytes());
        let _ = stdout.flush();
        true
    })?;
    println!();

    if show_stats {
        let tps = if stats.decode_ms > 0.0 {
            stats.generated_tokens as f64 / (stats.decode_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "{} tok | {:.1} tok/s | ttft {:.0} ms",
            stats.generated_tokens, tps, stats.ttft_ms
        );
    }
    Ok(())
}

fn run_repl(
    session: &mut InferenceSession,
    system: Option<&str>,
    params: &GenParams,
    show_stats: bool,
) -> Result<(), Box<dyn Error>> {
    eprintln!(
        "scoria chat: {} ({}, {}) — /reset clears context, /exit quits",
        session.model_name,
        session.config.architecture,
        if session.gpu_active { "gpu" } else { "cpu" }
    );
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = system {
        history.push(ChatMessage {
            role: "system".into(),
            content: sys.to_string(),
        });
    }

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        eprint!("\n> ");
        io::stderr().flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/exit" || trimmed == "/quit" {
            break;
        }
        if trimmed == "/reset" {
            history.retain(|m| m.role == "system");
            session.reset();
            eprintln!("[context cleared]");
            continue;
        }
        history.push(ChatMessage {
            role: "user".into(),
            content: trimmed.to_string(),
        });
        let prompt = session.format_chat(&history);
        let mut reply = String::new();
        let mut stdout = io::stdout();
        let stats = session.generate_stream(&prompt, params, |delta, _| {
            reply.push_str(delta);
            let _ = stdout.write_all(delta.as_bytes());
            let _ = stdout.flush();
            true
        })?;
        println!();
        history.push(ChatMessage {
            role: "assistant".into(),
            content: reply,
        });
        if show_stats {
            let tps = if stats.decode_ms > 0.0 {
                stats.generated_tokens as f64 / (stats.decode_ms / 1000.0)
            } else {
                0.0
            };
            eprintln!(
                "{} tok | {:.1} tok/s | ttft {:.0} ms",
                stats.generated_tokens, tps, stats.ttft_ms
            );
        }
    }
    Ok(())
}
