//! `falcon repl`: interactive chat. Loads the model once, then
//! reads turns from stdin until /quit or EOF. The full message
//! list goes through the model's own chat template every turn,
//! and the reply streams to stdout as it arrives.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use falcon_backends::{
    CancellationToken, ChatMessage, ChatRole, GenerationEvent, GenerationRequest, GenerationStream,
    ModelFormat, ModelSpec, StreamPoll,
};
use falcon_core::error::{FalconError, Result};
use falcon_core::{init_logging, load_config};
use falcon_inference::{GeneratedText, InferenceEngine};
use falcon_telemetry::{BackendTimings, GenerationTiming, WaitTimer};

use super::{SamplingArgs, generation_record, model_label, record_run_quiet, resolve_gpu_layers};

/// Set by the SIGINT handler. The drain loop polls it and cancels
/// the running generation; the prompt loop treats it as a fresh
/// prompt. Only the flag write happens in the handler, which is
/// async-signal-safe.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_sigint(_signum: i32) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

/// Install the SIGINT handler for the session, with `sigaction`
/// and no SA_RESTART. Without SA_RESTART a SIGINT at the idle
/// prompt interrupts the `read` with EINTR instead of
/// restarting it, so the prompt loop notices at once and prints a
/// fresh prompt. The old install used raw `signal(2)`, which
/// glibc gives SA_RESTART semantics, so Ctrl-C did nothing until
/// Enter. Only the flag write happens in the handler, which is
/// async-signal-safe. `signal-hook` is not used here: it installs
/// SA_RESTART too.
#[cfg(unix)]
fn install_sigint_handler() {
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigint as *const () as usize;
        libc::sigemptyset(&mut action.sa_mask);
        // No flags: in particular no SA_RESTART and no
        // SA_SIGINFO. The handler runs as a plain `sa_handler`.
        action.sa_flags = 0;
        libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
fn install_sigint_handler() {}

/// Read one line from stdin, returning on EINTR. std's
/// `read_line` retries an interrupted read (`read_until` loops
/// on `ErrorKind::Interrupted`), so even a handler installed
/// without SA_RESTART would keep blocking until Enter. A raw
/// `read` returns EINTR at once, and the prompt loop treats it
/// as a fresh prompt. Reads one byte at a time: the prompt is
/// interactive input, and a byte loop needs no leftover state
/// for a partial line. Invalid UTF-8 is replaced instead of
/// ending the session the way std `read_line` would.
#[cfg(unix)]
fn read_prompt_line(line: &mut String) -> std::io::Result<usize> {
    line.clear();
    let mut bytes = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        let n = unsafe {
            libc::read(
                libc::STDIN_FILENO,
                byte.as_mut_ptr() as *mut libc::c_void,
                1,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                // Ctrl-C mid-line: drop the partial line.
                line.clear();
            }
            return Err(err);
        }
        if n == 0 {
            // EOF: what was read stays (0 when nothing).
            break;
        }
        bytes.push(byte[0]);
        if byte[0] == b'\n' {
            break;
        }
    }
    if !bytes.is_empty() {
        *line = String::from_utf8_lossy(&bytes).into_owned();
    }
    Ok(line.len())
}

#[cfg(not(unix))]
fn read_prompt_line(line: &mut String) -> std::io::Result<usize> {
    std::io::stdin().read_line(line)
}

/// One in-session command, parsed from a line starting with `/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    Quit,
    Save(Option<String>),
    Clear,
    Model,
    Unknown(String),
}

/// Parse a line as a slash command. `None` when the line is not a
/// command at all (plain user text, or just `/`).
pub fn parse_slash_command(line: &str) -> Option<SlashCommand> {
    let line = line.trim();
    if !line.starts_with('/') || line.len() < 2 {
        return None;
    }
    let mut parts = line[1..].splitn(2, char::is_whitespace);
    let name = parts.next().unwrap_or("");
    let arg = parts.next().map(str::trim).filter(|a| !a.is_empty());
    Some(match name {
        "help" => SlashCommand::Help,
        "quit" | "exit" => SlashCommand::Quit,
        "save" => SlashCommand::Save(arg.map(str::to_string)),
        "clear" => SlashCommand::Clear,
        "model" => SlashCommand::Model,
        other => SlashCommand::Unknown(other.to_string()),
    })
}

/// Title for a saved session: the given name, or the first 40
/// chars of the first user message. An empty name falls back too.
pub fn repl_title(name: Option<&str>, messages: &[ChatMessage]) -> String {
    if let Some(name) = name.filter(|n| !n.is_empty()) {
        return name.to_string();
    }
    match messages.iter().find(|m| m.role == ChatRole::User) {
        Some(first) => first.content.chars().take(40).collect(),
        None => "repl session".to_string(),
    }
}

/// The in-session transcript plus save state. The model stays
/// loaded outside this struct; the session only owns messages.
pub struct ReplSession {
    pub model_name: String,
    pub system: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub project: Option<String>,
    /// Title given by --save or /save; None means untitled until
    /// the first user message supplies one.
    pub save_name: Option<String>,
    /// Conversation id once saved; later saves append to it.
    saved_id: Option<String>,
    /// Messages already stored in `saved_id`.
    saved_messages: usize,
}

impl ReplSession {
    pub fn new(
        model_name: String,
        system: Option<String>,
        project: Option<String>,
        save_name: Option<String>,
    ) -> Self {
        let mut messages = Vec::new();
        if let Some(system) = &system {
            messages.push(ChatMessage::system(system));
        }
        Self {
            model_name,
            system,
            messages,
            project,
            save_name,
            saved_id: None,
            saved_messages: 0,
        }
    }

    /// True once at least one user turn exists.
    pub fn has_turns(&self) -> bool {
        self.messages.iter().any(|m| m.role == ChatRole::User)
    }

    /// Clear the transcript, keeping the system prompt and the
    /// model loaded. A save afterwards starts a new conversation:
    /// the cleared turns stay in the old one.
    pub fn clear(&mut self) {
        self.messages.clear();
        if let Some(system) = &self.system {
            self.messages.push(ChatMessage::system(system));
        }
        self.saved_id = None;
        self.saved_messages = 0;
    }

    /// Drop the oldest turns until the estimated history fits
    /// `budget` tokens, or until only the system prompt and the
    /// newest user message are left. Turns drop as user/assistant
    /// pairs, so the transcript stays valid pairs; the system
    /// prompt is never dropped, and the newest user message (the
    /// turn about to run) is never dropped either. Returns the
    /// number of messages dropped. `estimate` re-counts the
    /// remaining history each round. Saved-message bookkeeping
    /// moves with the drop: the dropped messages are the oldest,
    /// so they are the first ones saved, and the count shrinks
    /// by the same number (floored at zero).
    pub fn trim_to_budget(
        &mut self,
        budget: usize,
        estimate: &mut dyn FnMut(&[ChatMessage]) -> Option<usize>,
    ) -> usize {
        let mut dropped = 0;
        while let Some(tokens) = estimate(&self.messages) {
            if tokens <= budget {
                break;
            }
            let Some(first) = self
                .messages
                .iter()
                .position(|m| m.role != ChatRole::System)
            else {
                break;
            };
            // Stop when the newest user message is the only
            // non-system message left: there is nothing older
            // to drop.
            if first == self.messages.len() - 1 {
                break;
            }
            self.messages.remove(first);
            dropped += 1;
            // Drop its assistant reply too, when the next
            // message is one, so turns drop as pairs.
            if first < self.messages.len() && self.messages[first].role == ChatRole::Assistant {
                self.messages.remove(first);
                dropped += 1;
            }
        }
        self.saved_messages = self.saved_messages.saturating_sub(dropped);
        dropped
    }

    /// Save the transcript so far. The first save creates the
    /// conversation (with the project when one was given); later
    /// saves append only the turns that are not stored yet.
    /// A name given here overrides the session's save name.
    pub fn save(&mut self, name: Option<&str>) -> Result<falcon_history::Conversation> {
        self.save_to(&falcon_core::config::resolved_data_dir(), name)
    }

    /// `save`, rooted at the given data dir. The test seam: unit
    /// tests pass a temp dir instead of the real data dir.
    pub fn save_to(
        &mut self,
        data_dir: &std::path::Path,
        name: Option<&str>,
    ) -> Result<falcon_history::Conversation> {
        if let Some(name) = name {
            self.save_name = Some(name.to_string());
        }
        if !self.has_turns() {
            return Err(FalconError::Internal(
                "nothing to save yet: no turns".to_string(),
            ));
        }
        let store = falcon_history::ConversationStore::open(data_dir)?;
        let title = repl_title(self.save_name.as_deref(), &self.messages);
        let mut conv = match &self.saved_id {
            Some(id) => store.get(id)?.ok_or_else(|| {
                FalconError::Internal(format!("saved conversation '{id}' is gone"))
            })?,
            None => {
                let conv =
                    store.create_with_project(&self.model_name, &title, self.project.as_deref())?;
                self.saved_id = Some(conv.id.clone());
                conv
            }
        };
        for message in self.messages.iter().skip(self.saved_messages) {
            conv = store.append(
                &conv.id,
                falcon_history::Message::new(message.role.as_str(), &message.content),
            )?;
        }
        self.saved_messages = self.messages.len();
        Ok(conv)
    }
}

/// Tokens of chat-template framing per message, a rough
/// allowance for `<|im_start|>role`, `<|im_end|>` and the
/// generation-prompt suffix. The history count is an
/// approximation for trimming and warnings only, never for
/// admission; overestimating trims early, the safe direction.
const TEMPLATE_OVERHEAD_TOKENS_PER_MESSAGE: usize = 8;

/// Estimate the tokens the rendered history costs: each
/// message's content through the given counter, plus the
/// template framing per message. `None` when any content fails
/// to tokenize, so the caller skips the trim instead of acting
/// on a partial count.
fn estimate_history_tokens(
    messages: &[ChatMessage],
    count: &mut dyn FnMut(&str) -> Option<usize>,
) -> Option<usize> {
    let mut total = 0usize;
    for message in messages {
        total += count(&message.content)?;
        total += TEMPLATE_OVERHEAD_TOKENS_PER_MESSAGE;
    }
    Some(total)
}

/// Warn and trim before a turn, from the real tokenizer. The
/// history must leave room for the reply (`max_tokens`) inside
/// the window (`context`); at 80% of the window a warning
/// prints. Tokenizing is best effort: a tokenizer failure skips
/// the trim and lets the backend refuse an over-long prompt
/// with a clean error instead of crashing.
fn trim_history_for_turn(
    session: &mut ReplSession,
    engine: &mut InferenceEngine,
    context: u32,
    max_tokens: u32,
) {
    let mut count = |text: &str| engine.tokenize(text).ok().map(|tokens| tokens.len());
    let mut estimate = |messages: &[ChatMessage]| estimate_history_tokens(messages, &mut count);
    let Some(tokens) = estimate(&session.messages) else {
        return;
    };
    let window = context as usize;
    let budget = window.saturating_sub(max_tokens as usize);
    if tokens > budget {
        let dropped = session.trim_to_budget(budget, &mut estimate);
        if dropped > 0 {
            println!(
                "history trimmed: dropped {dropped} older message(s) to fit the {window}-token window (about {tokens} tokens before the trim)."
            );
        } else {
            eprintln!(
                "warning: history is about {tokens} tokens in a {window}-token window and nothing older can be dropped; this turn may fail. /clear shrinks the history."
            );
        }
    } else if tokens > window * 4 / 5 {
        eprintln!(
            "warning: history is about {tokens} tokens of a {window}-token window; /clear drops the older turns."
        );
    }
}

fn print_help() {
    println!("commands:");
    println!("  /help        list these commands");
    println!("  /quit, /exit leave the session");
    println!("  /save [name] save the conversation so far");
    println!("  /clear       clear the history, keep the model loaded");
    println!("  /model       show the loaded model");
}

/// Drain a chat stream, printing each token as it arrives. Same
/// rules as `falcon_inference::drain_controlled`: stop sequences
/// cut the text, the timeout and the cancellation token end the
/// drain, and the timing splits backend wait from FALCON work.
/// Ctrl-C sets the shared flag, which cancels the token here.
fn drain_printing(
    stream: &mut GenerationStream,
    stop_sequences: &[String],
    timeout: Option<Duration>,
    token: &CancellationToken,
) -> Result<GeneratedText> {
    let started = Instant::now();
    let deadline = timeout.map(|t| started + t);
    let mut wait = WaitTimer::new();
    let mut text = String::new();
    let mut tokens_generated = 0;
    let mut prompt_tokens = None;
    let mut context_settings_mismatches = Vec::new();
    let mut backend = None;
    let mut finished = false;
    let mut cancelled = false;
    let mut first_token_at: Option<Instant> = None;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    loop {
        // Ctrl-C during a generation cancels the token; the drain
        // notices it here and the loop returns to the prompt.
        if INTERRUPTED.load(Ordering::SeqCst) {
            token.cancel();
        }
        if token.is_cancelled() {
            cancelled = true;
            break;
        }
        if let Some(deadline) = deadline {
            if Instant::now() >= deadline {
                token.cancel();
                cancelled = true;
                break;
            }
        }
        // Wait briefly so cancellation is noticed even if the
        // backend never sends again.
        wait.begin();
        let event = match stream.poll_timeout(Duration::from_millis(100)) {
            StreamPoll::Event(event) => Some(event),
            StreamPoll::Timeout => {
                wait.end();
                continue;
            }
            StreamPoll::Closed => None,
        };
        wait.end();
        let Some(event) = event else {
            break;
        };
        match event {
            GenerationEvent::Token(piece) => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                // Cut at a stop sequence before printing, so the
                // printed text matches the stored text. A stop
                // that spans two pieces is cut at the boundary:
                // the part already printed stays, the rest does
                // not print.
                let mut keep = piece.as_str();
                let mut hit_stop = false;
                for stop in stop_sequences {
                    if stop.is_empty() {
                        continue;
                    }
                    if let Some(pos) = format!("{text}{piece}").find(stop.as_str()) {
                        if pos >= text.len() {
                            keep = &piece[..pos - text.len()];
                        } else {
                            keep = "";
                        }
                        hit_stop = true;
                        break;
                    }
                }
                if !keep.is_empty() {
                    let _ = write!(out, "{keep}");
                    let _ = out.flush();
                }
                text.push_str(keep);
                tokens_generated += 1;
                if hit_stop {
                    break;
                }
            }
            GenerationEvent::PromptTokens { count } => {
                prompt_tokens = Some(count);
            }
            GenerationEvent::ContextSettingsMismatch { mismatches } => {
                context_settings_mismatches = mismatches;
            }
            GenerationEvent::BackendTimings {
                prompt_eval_ms,
                prompt_tokens: backend_prompt_tokens,
                eval_ms,
                eval_tokens,
                sample_ms,
            } => {
                backend = Some(BackendTimings {
                    prompt_eval_ms,
                    prompt_tokens: backend_prompt_tokens,
                    eval_ms,
                    eval_tokens,
                    sample_ms,
                });
            }
            GenerationEvent::Finished { .. } => {
                finished = true;
                break;
            }
            GenerationEvent::Cancelled { .. } => {
                cancelled = true;
                break;
            }
            GenerationEvent::Error { message } => {
                return Err(FalconError::Internal(message));
            }
        }
    }
    // Same post-truncation as the non-streaming drain, so the
    // stored text never holds a stop sequence.
    let mut cut = text.len();
    for stop in stop_sequences {
        if !stop.is_empty() {
            if let Some(pos) = text.find(stop.as_str()) {
                cut = cut.min(pos);
            }
        }
    }
    text.truncate(cut);
    let total = started.elapsed();
    let backend_wait = wait.total();
    let time_to_first_token = first_token_at
        .map(|t| t.duration_since(started))
        .unwrap_or(total);
    Ok(GeneratedText {
        text,
        tokens_generated,
        prompt_tokens,
        context_settings_mismatches,
        finished,
        cancelled,
        timing: GenerationTiming {
            setup: Duration::ZERO,
            time_to_first_token,
            backend_wait,
            falcon_work: total.saturating_sub(backend_wait),
            total,
            tokens_generated,
            prompt_tokens,
            backend,
        },
    })
}

/// One turn: send the full message list through the model's chat
/// template and stream the reply to stdout. The model stays
/// loaded; only this turn's generation runs.
fn generate_turn(
    engine: &mut InferenceEngine,
    messages: &[ChatMessage],
    sampling: &SamplingArgs,
) -> Result<GeneratedText> {
    let token = CancellationToken::new();
    let base = GenerationRequest {
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        repeat_penalty: sampling.repeat_penalty,
        min_p: sampling.min_p,
        seed: sampling.seed,
        threads: sampling.threads,
        threads_batch: sampling.resolved_batch_threads(),
        flash_attn: sampling.flash_attn,
        stop_sequences: sampling.stop.clone(),
        timeout: sampling.timeout_secs.map(Duration::from_secs),
        cancellation: Some(token.clone()),
        ..Default::default()
    };
    let setup_started = Instant::now();
    let mut stream = engine.generate_chat_stream(messages, &base)?;
    let mut out = drain_printing(&mut stream, &base.stop_sequences, base.timeout, &token)?;
    out.timing.setup = setup_started.elapsed();
    engine.record_generated(out.tokens_generated);
    println!();
    Ok(out)
}

/// `--project` names a project that must exist, and it implies
/// saving the session under it. Same rule as `falcon chat`:
/// check before the model loads, so a typo fails fast instead
/// of after a session.
fn check_project_exists(name: &str) -> Result<()> {
    let data_dir = falcon_core::config::resolved_data_dir();
    let store = falcon_history::ProjectStore::open(&data_dir)?;
    if store.get(name)?.is_none() {
        let known = store.names()?;
        let list = if known.is_empty() {
            "no projects exist yet; create one with `falcon project create <name>`".to_string()
        } else {
            format!("projects: {}", known.join(", "))
        };
        return Err(FalconError::Internal(format!(
            "unknown project '{name}' ({list})"
        )));
    }
    Ok(())
}

/// Run the REPL: load the model once, then loop on stdin until
/// /quit or EOF. A failed generation prints an error and returns
/// to the prompt; the failed turn's user message is kept, so the
/// user does not retype it. Before each turn the history is
/// trimmed to fit the window, oldest turns first.
#[allow(clippy::too_many_arguments)]
pub fn run_repl(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    system: Option<String>,
    sampling: SamplingArgs,
    context: u32,
    gpu_layers: Option<u32>,
    save: Option<String>,
    project: Option<String>,
) -> Result<()> {
    let config = load_config(config_path)?;
    if let Some(name) = &project {
        check_project_exists(name)?;
    }
    init_logging(&config.logging.level)?;
    // Install before the load, so Ctrl-C during the load sets
    // the flag instead of killing the process with the default
    // disposition; the prompt loop clears the stale flag.
    install_sigint_handler();
    let hardware = falcon_hardware::detect()?;
    let mut engine = InferenceEngine::with_default_backends();
    engine.set_memory_manager(falcon_memory::MemoryManager::new(config.memory.clone()));
    let spec = ModelSpec {
        path: model,
        format: ModelFormat::Gguf,
        context_tokens: context,
        gpu_layers: resolve_gpu_layers(gpu_layers, &config),
    };
    let backend_id = engine.load(&spec, &hardware)?;
    let model_name = model_label(&spec.path);
    eprintln!("loaded model on backend '{backend_id}'");
    println!("FALCON.rs repl - model '{model_name}' (backend '{backend_id}')");
    println!("Type /help for commands, /quit to leave.");
    println!();

    let mut session = ReplSession::new(model_name.clone(), system, project, save);
    loop {
        // A Ctrl-C at the prompt just gives a fresh prompt.
        if INTERRUPTED.swap(false, Ordering::SeqCst) {
            println!();
        }
        print!("> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match read_prompt_line(&mut line) {
            Ok(0) => break, // EOF / Ctrl-D ends the session.
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                // Ctrl-C at the prompt: the handler set the flag
                // and the read failed with EINTR (no SA_RESTART).
                // Loop back for a fresh prompt.
                continue;
            }
            Err(e) => {
                eprintln!("error: failed to read input: {e}");
                break;
            }
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            continue;
        }
        match parse_slash_command(line) {
            Some(SlashCommand::Help) => print_help(),
            Some(SlashCommand::Quit) => break,
            Some(SlashCommand::Save(name)) => match session.save(name.as_deref()) {
                Ok(conv) => println!("saved conversation '{}' ({})", conv.title, conv.id),
                Err(e) => eprintln!("error: could not save: {e}"),
            },
            Some(SlashCommand::Clear) => {
                session.clear();
                println!("history cleared (model still loaded).");
            }
            Some(SlashCommand::Model) => {
                println!("model: {model_name} (backend '{backend_id}')");
            }
            Some(SlashCommand::Unknown(name)) => {
                eprintln!("unknown command '/{name}'; /help lists the commands.");
            }
            None => {
                session.messages.push(ChatMessage::user(line));
                // A Ctrl-C pressed at the prompt sets the flag
                // while the read was in progress; it meant
                // "abandon this line", not "cancel the turn that
                // follows it". Clear it before generating.
                INTERRUPTED.store(false, Ordering::SeqCst);
                // Trim the oldest turns before the history no
                // longer fits the window, and warn while it
                // approaches the limit.
                trim_history_for_turn(&mut session, &mut engine, context, sampling.max_tokens);
                match generate_turn(&mut engine, &session.messages, &sampling) {
                    Ok(reply) if reply.cancelled => {
                        // The user message stays: the user can
                        // retry the turn without retyping it.
                        println!("(generation cancelled; your message was kept)");
                    }
                    Ok(reply) => {
                        record_run_quiet(&generation_record("repl", &model_name, &reply));
                        session.messages.push(ChatMessage::assistant(&reply.text));
                    }
                    Err(e) => {
                        // Same rule as a cancel: keep the message.
                        eprintln!("error: generation failed: {e}");
                        eprintln!(
                            "your message was kept; /clear shrinks the history if it no longer fits."
                        );
                    }
                }
            }
        }
    }
    // End of session: save first when --save was given, or when
    // --project was given (it implies saving, as in `falcon chat`).
    if (session.save_name.is_some() || session.project.is_some()) && session.has_turns() {
        match session.save(None) {
            Ok(conv) => println!("saved conversation '{}' ({})", conv.title, conv.id),
            Err(e) => eprintln!("warning: could not save session: {e}"),
        }
    }
    engine.shutdown()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Commands;
    use clap::Parser;

    #[test]
    fn repl_parses_flags() {
        let cli = crate::Cli::try_parse_from([
            "falcon",
            "repl",
            "--model",
            "qwen.gguf",
            "--system",
            "be brief",
            "--save",
            "my chat",
            "--project",
            "falcon",
            "--max-tokens",
            "64",
        ])
        .unwrap();
        match cli.command {
            Some(Commands::Repl {
                model,
                system,
                context,
                gpu_layers,
                save,
                project,
                sampling,
            }) => {
                assert_eq!(model, PathBuf::from("qwen.gguf"));
                assert_eq!(system.as_deref(), Some("be brief"));
                assert_eq!(context, 4096);
                assert!(gpu_layers.is_none());
                assert_eq!(save.as_deref(), Some("my chat"));
                assert_eq!(project.as_deref(), Some("falcon"));
                assert_eq!(sampling.max_tokens, 64);
            }
            other => panic!("expected Repl, got {other:?}"),
        }
    }

    #[test]
    fn repl_save_without_a_name_is_allowed() {
        let cli = crate::Cli::try_parse_from(["falcon", "repl", "--model", "qwen.gguf", "--save"])
            .unwrap();
        match cli.command {
            Some(Commands::Repl { save, .. }) => {
                assert_eq!(save.as_deref(), Some(""));
            }
            other => panic!("expected Repl, got {other:?}"),
        }
    }

    fn messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage::system("be brief"),
            ChatMessage::user("hello there, this is a long first message for titling"),
            ChatMessage::assistant("hi"),
        ]
    }

    #[test]
    fn slash_commands_parse() {
        assert_eq!(parse_slash_command("/help"), Some(SlashCommand::Help));
        assert_eq!(parse_slash_command("  /help  "), Some(SlashCommand::Help));
        assert_eq!(parse_slash_command("/quit"), Some(SlashCommand::Quit));
        assert_eq!(parse_slash_command("/exit"), Some(SlashCommand::Quit));
        assert_eq!(parse_slash_command("/save"), Some(SlashCommand::Save(None)));
        assert_eq!(
            parse_slash_command("/save my chat"),
            Some(SlashCommand::Save(Some("my chat".to_string())))
        );
        assert_eq!(parse_slash_command("/clear"), Some(SlashCommand::Clear));
        assert_eq!(parse_slash_command("/model"), Some(SlashCommand::Model));
        assert_eq!(
            parse_slash_command("/nope"),
            Some(SlashCommand::Unknown("nope".to_string()))
        );
        assert_eq!(parse_slash_command("hello"), None);
        assert_eq!(parse_slash_command("/"), None);
        assert_eq!(parse_slash_command(""), None);
        assert_eq!(parse_slash_command("/help me"), Some(SlashCommand::Help));
    }

    #[test]
    fn title_prefers_a_name_then_the_first_user_message() {
        assert_eq!(
            repl_title(Some("my chat"), &messages()),
            "my chat".to_string()
        );
        assert_eq!(
            repl_title(Some(""), &messages()),
            "hello there, this is a long first messag".to_string()
        );
        assert_eq!(
            repl_title(None, &messages()),
            "hello there, this is a long first messag".to_string()
        );
        assert_eq!(
            repl_title(None, &[ChatMessage::system("only system")]),
            "repl session".to_string()
        );
        assert_eq!(repl_title(None, &[]), "repl session".to_string());
    }

    #[test]
    fn clear_keeps_the_system_prompt_and_resets_save_state() {
        let mut session =
            ReplSession::new("qwen".to_string(), Some("be brief".to_string()), None, None);
        session.messages.push(ChatMessage::user("hi"));
        session.messages.push(ChatMessage::assistant("hello"));
        session.clear();
        assert_eq!(session.messages.len(), 1);
        assert_eq!(session.messages[0].role, ChatRole::System);
        assert!(!session.has_turns());
    }

    /// Fake estimator for trim tests: each message costs its
    /// word count plus the template framing, like the real one
    /// but without a tokenizer.
    fn word_estimate(messages: &[ChatMessage]) -> Option<usize> {
        Some(
            messages
                .iter()
                .map(|m| {
                    m.content.split_whitespace().count() + TEMPLATE_OVERHEAD_TOKENS_PER_MESSAGE
                })
                .sum(),
        )
    }

    fn session_with_turns(turns: usize) -> ReplSession {
        let mut session =
            ReplSession::new("qwen".to_string(), Some("be brief".to_string()), None, None);
        for n in 0..turns {
            session
                .messages
                .push(ChatMessage::user(format!("question {n}")));
            session
                .messages
                .push(ChatMessage::assistant(format!("answer {n}")));
        }
        session
    }

    #[test]
    fn estimate_counts_content_plus_framing() {
        let messages = vec![
            ChatMessage::system("be brief"),
            ChatMessage::user("hello world"),
        ];
        let mut count = |text: &str| Some(text.split_whitespace().count());
        assert_eq!(
            estimate_history_tokens(&messages, &mut count),
            Some(
                2 + TEMPLATE_OVERHEAD_TOKENS_PER_MESSAGE + 2 + TEMPLATE_OVERHEAD_TOKENS_PER_MESSAGE
            )
        );
    }

    #[test]
    fn estimate_is_none_when_a_message_fails_to_count() {
        let messages = vec![ChatMessage::user("hello")];
        let mut count = |_: &str| None;
        assert_eq!(estimate_history_tokens(&messages, &mut count), None);
    }

    #[test]
    fn trim_drops_oldest_pairs_and_keeps_system_and_newest() {
        // System (2 words) + 3 turns of 2-word messages: each
        // message costs 2 + 8 framing = 10, total 80.
        let mut session = session_with_turns(3);
        session.messages.push(ChatMessage::user("new question"));
        let dropped = session.trim_to_budget(40, &mut word_estimate);
        // 80 down to 40: drop turn 0 and turn 1 (4 messages),
        // leaving system + turn 2 + the new user message.
        assert_eq!(dropped, 4);
        assert_eq!(session.messages.len(), 4);
        assert_eq!(session.messages[0].role, ChatRole::System);
        assert_eq!(session.messages[1].content, "question 2");
        assert_eq!(session.messages[2].content, "answer 2");
        assert_eq!(session.messages[3].content, "new question");
    }

    #[test]
    fn trim_never_drops_the_system_prompt_or_newest_message() {
        let mut session =
            ReplSession::new("qwen".to_string(), Some("be brief".to_string()), None, None);
        session.messages.push(ChatMessage::user("only question"));
        // Budget zero: nothing older exists to drop.
        let dropped = session.trim_to_budget(0, &mut word_estimate);
        assert_eq!(dropped, 0);
        assert_eq!(session.messages.len(), 2);
    }

    #[test]
    fn trim_that_fits_drops_nothing() {
        let mut session = session_with_turns(1);
        let dropped = session.trim_to_budget(10_000, &mut word_estimate);
        assert_eq!(dropped, 0);
        assert_eq!(session.messages.len(), 3);
    }

    #[test]
    fn trim_keeps_saved_bookkeeping_right() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = session_with_turns(2);
        session.messages.push(ChatMessage::user("third question"));
        let first = session.save_to(dir.path(), None).unwrap();
        assert_eq!(first.messages.len(), 6);
        // Drop the first turn (2 messages) from the session.
        // The saved conversation keeps it; the next save must
        // append only the turns after the trim, not re-append
        // the first turn.
        let dropped = session.trim_to_budget(40, &mut word_estimate);
        assert_eq!(dropped, 2);
        session
            .messages
            .push(ChatMessage::assistant("third answer"));
        let second = session.save_to(dir.path(), None).unwrap();
        assert_eq!(second.id, first.id);
        assert_eq!(second.messages.len(), 7);
        assert_eq!(second.messages[5].content, "third question");
        assert_eq!(second.messages[6].content, "third answer");
        // No duplicate of the first turn.
        assert_eq!(
            second
                .messages
                .iter()
                .filter(|m| m.content == "question 0")
                .count(),
            1
        );
    }

    #[test]
    fn save_creates_then_appends_to_the_same_conversation() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = ReplSession::new(
            "qwen".to_string(),
            Some("be brief".to_string()),
            Some("falcon".to_string()),
            None,
        );
        session
            .messages
            .push(ChatMessage::user("first question here"));
        let first = session.save_to(dir.path(), None).unwrap();
        assert_eq!(first.title, "first question here");
        assert_eq!(first.project.as_deref(), Some("falcon"));
        assert_eq!(first.messages.len(), 2);
        session
            .messages
            .push(ChatMessage::assistant("first answer"));
        session.messages.push(ChatMessage::user("second question"));
        let second = session.save_to(dir.path(), Some("renamed")).unwrap();
        assert_eq!(second.id, first.id);
        assert_eq!(second.messages.len(), 4);
        // The title stays the first one: a later /save name does
        // not rename a conversation that already exists.
        assert_eq!(second.title, "first question here");
        let store = falcon_history::ConversationStore::open(dir.path()).unwrap();
        assert_eq!(store.list().unwrap().len(), 1);
    }

    #[test]
    fn save_with_no_turns_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut session =
            ReplSession::new("qwen".to_string(), None, None, Some("empty".to_string()));
        assert!(session.save_to(dir.path(), None).is_err());
    }

    #[test]
    fn drain_printing_streams_tokens_and_cuts_at_a_stop() {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(GenerationEvent::Token("Hello".to_string()))
            .unwrap();
        tx.send(GenerationEvent::Token(" world\nbye".to_string()))
            .unwrap();
        tx.send(GenerationEvent::Finished {
            tokens_generated: 2,
            reason: falcon_backends::FinishReason::Stop,
        })
        .unwrap();
        drop(tx);
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::new();
        let out = drain_printing(&mut stream, &["\n".to_string()], None, &token).unwrap();
        assert_eq!(out.text, "Hello world");
        assert_eq!(out.tokens_generated, 2);
        assert!(!out.finished);
        assert!(!out.cancelled);
    }

    #[test]
    fn drain_printing_reports_cancellation() {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(GenerationEvent::Token("partial".to_string()))
            .unwrap();
        drop(tx);
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::cancelled();
        let out = drain_printing(&mut stream, &[], None, &token).unwrap();
        assert!(out.cancelled);
        assert!(!out.finished);
    }
}
