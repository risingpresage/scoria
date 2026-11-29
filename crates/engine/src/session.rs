use std::error::Error;
use std::path::Path;
use std::time::Instant;

use scoria_gguf::{BpeTokenizer, GgufFile, ModelConfig};

use crate::EngineContext;
use crate::inkling2_model::Model as Inkling2Model;
use crate::qwen2::{ModelOpts as Qwen2Opts, Qwen2Model, argmax_f32};

#[derive(Debug, Clone)]
pub struct SessionOptions {
    pub no_gpu: bool,
    pub max_seq: usize,
    pub kv_f16: bool,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            no_gpu: false,
            max_seq: 2048,
            kv_f16: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub ignore_eos: bool,
    pub stop: Vec<String>,
    pub seed: u64,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.0,
            top_p: 0.95,
            ignore_eos: false,
            stop: Vec::new(),
            seed: 0x9e37_79b9_7f4a_7c15,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

enum LoadedModel {
    Qwen2 {
        ctx: Box<EngineContext>,
        model: Box<Qwen2Model>,
        max_seq: usize,
    },
    Inkling2(Box<Inkling2Model>),
}

pub struct InferenceSession {
    model: LoadedModel,
    pub tokenizer: BpeTokenizer,
    pub config: ModelConfig,
    pub model_name: String,
    pub gpu_active: bool,
}

impl InferenceSession {
    pub fn open(path: &Path, opts: SessionOptions) -> Result<Self, Box<dyn Error>> {
        let gguf = GgufFile::open(path)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
        let model_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scoria-model")
            .to_string();

        if config.architecture == "inkling2_loop" {
            let mut m = Inkling2Model::open(path)?;
            let mut gpu_active = false;
            if !opts.no_gpu {
                m.enable_gpu()
                    .map_err(|e| format!("gpu init failed: {e}"))?;
                gpu_active = m.gpu_active();
            }
            return Ok(Self {
                model: LoadedModel::Inkling2(Box::new(m)),
                tokenizer,
                config,
                model_name,
                gpu_active,
            });
        }

        if opts.no_gpu {
            return Err(format!(
                "--no-gpu is currently only supported for inkling2_loop (got {})",
                config.architecture
            )
            .into());
        }
        let ctx = EngineContext::init(0).map_err(|e| format!("HIP init: {e:?}"))?;
        let model = Qwen2Model::load_with(
            &ctx,
            &gguf,
            opts.max_seq,
            Qwen2Opts {
                kv_f16: opts.kv_f16,
            },
        )?;
        Ok(Self {
            model: LoadedModel::Qwen2 {
                ctx: Box::new(ctx),
                model: Box::new(model),
                max_seq: opts.max_seq,
            },
            tokenizer,
            config,
            model_name,
            gpu_active: true,
        })
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        format_chatml(messages)
    }

    pub fn reset(&mut self) {
        match &mut self.model {
            LoadedModel::Qwen2 { model, .. } => model.reset(),
            LoadedModel::Inkling2(model) => model.reset(),
        }
    }

    /// Runs prefill + decode for `prompt`, streaming valid UTF-8 text deltas to `on_token`.
    /// Stops early if `on_token` returns `false`, EOS is sampled, or a stop string matches.
    pub fn generate_stream<F>(
        &mut self,
        prompt: &str,
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, Box<dyn Error>>
    where
        F: FnMut(&str, u32) -> bool,
    {
        self.reset();
        let mut prompt_ids = self.tokenizer.encode(prompt, self.tokenizer.add_bos_token);
        if prompt_ids.is_empty() {
            prompt_ids.push(self.tokenizer.bos_token_id.unwrap_or(0));
        }
        let prompt_tokens = prompt_ids.len();
        if params.max_tokens == 0 {
            return Ok(GenStats {
                prompt_tokens,
                ..GenStats::default()
            });
        }

        let t0 = Instant::now();
        let greedy = params.temperature <= 0.0;
        let mut rng_state = if params.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            params.seed
        };

        let mut next_tok: u32;
        let prefill_ms: f64;
        let mut qwen_graph = None;

        match &mut self.model {
            LoadedModel::Qwen2 {
                ctx,
                model,
                max_seq,
            } => {
                if prompt_ids.len() + params.max_tokens > *max_seq {
                    return Err(format!(
                        "prompt ({}) + max_tokens ({}) exceeds max_seq ({})",
                        prompt_ids.len(),
                        params.max_tokens,
                        max_seq
                    )
                    .into());
                }
                let logits = model.forward_tokens(ctx, &prompt_ids, None)?;
                prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                next_tok = sample_token(&logits, params.temperature, params.top_p, &mut rng_state);
                if greedy
                    && params.max_tokens > 1
                    && let Ok(graph) = model.capture_decode_graph(ctx)
                {
                    let _ = model.seed_decode_token(ctx, next_tok);
                    qwen_graph = Some(graph);
                }
            }
            LoadedModel::Inkling2(model) => {
                let all_logits = model.prefill(&prompt_ids, 32);
                prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let last_logits = all_logits
                    .last()
                    .ok_or("inkling2 prefill produced no logits")?;
                next_tok = sample_token(
                    last_logits,
                    params.temperature,
                    params.top_p,
                    &mut rng_state,
                );
            }
        }

        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_decode = Instant::now();
        let mut emitter = StreamEmitter::new(&params.stop);
        let mut gen_ids: Vec<u32> = Vec::with_capacity(params.max_tokens);
        let eos = if params.ignore_eos {
            None
        } else {
            self.tokenizer.eos_token_id
        };

        for step in 0..params.max_tokens {
            if Some(next_tok) == eos {
                break;
            }
            gen_ids.push(next_tok);
            let decoded = self.tokenizer.decode(&gen_ids);
            let (delta, hit_stop) = emitter.push_decoded(&decoded);
            if !delta.is_empty() && !on_token(&delta, next_tok) {
                return Ok(GenStats {
                    prompt_tokens,
                    generated_tokens: gen_ids.len(),
                    prefill_ms,
                    decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
                    ttft_ms,
                });
            }
            if hit_stop {
                return Ok(GenStats {
                    prompt_tokens,
                    generated_tokens: gen_ids.len(),
                    prefill_ms,
                    decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
                    ttft_ms,
                });
            }
            if step + 1 >= params.max_tokens {
                break;
            }

            next_tok = match &mut self.model {
                LoadedModel::Qwen2 {
                    ctx,
                    model,
                    max_seq,
                } => {
                    if let Some(graph) = &qwen_graph {
                        match model.decode_graph_next(graph, *max_seq)? {
                            Some(tok) => tok,
                            None => break,
                        }
                    } else {
                        let logits = model.forward_tokens(ctx, &[next_tok], None)?;
                        sample_token(&logits, params.temperature, params.top_p, &mut rng_state)
                    }
                }
                LoadedModel::Inkling2(model) => {
                    if greedy {
                        model.forward_argmax(next_tok)
                    } else {
                        let logits = model.forward(next_tok);
                        sample_token(&logits, params.temperature, params.top_p, &mut rng_state)
                    }
                }
            };
        }

        let tail = emitter.finish(&self.tokenizer.decode(&gen_ids));
        if !tail.is_empty() {
            let last_tok = *gen_ids.last().unwrap_or(&0);
            let _ = on_token(&tail, last_tok);
        }

        Ok(GenStats {
            prompt_tokens,
            generated_tokens: gen_ids.len(),
            prefill_ms,
            decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
        })
    }
}

pub fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(m.role.trim());
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Incremental UTF-8 & stop-string delta tracker over cumulatively decoded token text.
pub struct StreamEmitter {
    stop_strings: Vec<String>,
    holdback_bytes: usize,
    emitted_bytes: usize,
}

impl StreamEmitter {
    pub fn new(stop: &[String]) -> Self {
        let stop_strings: Vec<String> = stop.iter().filter(|s| !s.is_empty()).cloned().collect();
        let holdback_bytes = stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stop_strings,
            holdback_bytes,
            emitted_bytes: 0,
        }
    }

    pub fn push_decoded(&mut self, full: &str) -> (String, bool) {
        // Hold back trailing U+FFFD replacement chars produced by split multi-byte tokens.
        let complete = full.trim_end_matches('\u{FFFD}');
        if let Some(cut) = self.earliest_stop(complete) {
            let delta = if cut > self.emitted_bytes && complete.is_char_boundary(cut) {
                let s = complete[self.emitted_bytes..cut].to_string();
                self.emitted_bytes = cut;
                s
            } else {
                String::new()
            };
            return (delta, true);
        }

        let safe_end = if self.holdback_bytes == 0 {
            complete.len()
        } else {
            floor_char_boundary(
                complete,
                complete
                    .len()
                    .saturating_sub(self.holdback_bytes.saturating_sub(1)),
            )
        };
        if safe_end > self.emitted_bytes && complete.is_char_boundary(self.emitted_bytes) {
            let delta = complete[self.emitted_bytes..safe_end].to_string();
            self.emitted_bytes = safe_end;
            (delta, false)
        } else {
            (String::new(), false)
        }
    }

    pub fn finish(mut self, full: &str) -> String {
        let end = self.earliest_stop(full).unwrap_or(full.len());
        if end > self.emitted_bytes && full.is_char_boundary(self.emitted_bytes) {
            let out = full[self.emitted_bytes..end].to_string();
            self.emitted_bytes = end;
            out
        } else {
            String::new()
        }
    }

    fn earliest_stop(&self, text: &str) -> Option<usize> {
        let start =
            floor_char_boundary(text, self.emitted_bytes.saturating_sub(self.holdback_bytes));
        let slice = &text[start..];
        let mut best: Option<usize> = None;
        for s in &self.stop_strings {
            if let Some(pos) = slice.find(s.as_str()) {
                let abs = start + pos;
                best = Some(best.map_or(abs, |b| b.min(abs)));
            }
        }
        best
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

pub fn sample_token(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.0 || !temperature.is_finite() {
        return argmax_f32(logits);
    }

    let inv_t = 1.0 / temperature;
    let max_l = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        return 0;
    }

    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            if v.is_finite() {
                let p = ((v - max_l) * inv_t).exp();
                (p > 0.0 && p.is_finite()).then_some((i as u32, p))
            } else {
                None
            }
        })
        .collect();
    if probs.is_empty() {
        return 0;
    }

    if top_p > 0.0 && top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f32 = probs.iter().map(|x| x.1).sum();
        let cutoff = sum * top_p;
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= cutoff {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let total: f32 = probs.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() {
        return probs[0].0;
    }
    let u = next_uniform_f32(rng_state) * total;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    probs[probs.len() - 1].0
}

fn next_uniform_f32(state: &mut u64) -> f32 {
    // SplitMix64 step -> [0, 1)
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u64 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_format_matches_template() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Be concise.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
        ];
        assert_eq!(
            format_chatml(&msgs),
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn stream_emitter_holds_replacement_char_and_stop_string() {
        let stops = vec!["<|end|>".to_string()];
        let mut em = StreamEmitter::new(&stops);

        // Incomplete UTF-8 ends in U+FFFD; nothing before it is dropped, U+FFFD is held.
        let (d1, stop1) = em.push_decoded("hello world\u{FFFD}");
        assert!(!stop1);
        let (d2, stop2) = em.push_decoded("hello world😀<|e");
        assert!(!stop2);
        let (d3, stop3) = em.push_decoded("hello world😀<|end|>extra");
        assert!(stop3);
        let tail = em.finish("hello world😀<|end|>extra");
        let combined = format!("{d1}{d2}{d3}{tail}");
        assert_eq!(combined, "hello world😀");
    }

    #[test]
    fn sampling_invariants_greedy_and_top_p() {
        let mut seed = 42u64;
        let logits = [0.1f32, f32::NAN, 4.5, f32::NEG_INFINITY, 2.0];
        assert_eq!(sample_token(&logits, 0.0, 0.95, &mut seed), 2);
        assert_eq!(sample_token(&[], 1.0, 0.95, &mut seed), 0);

        // Very skewed logits with tight top_p only draw index 1.
        let skewed = [-50.0f32, 20.0, -50.0];
        for _ in 0..16 {
            assert_eq!(sample_token(&skewed, 0.8, 0.5, &mut seed), 1);
        }
    }
}
