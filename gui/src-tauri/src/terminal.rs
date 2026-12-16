// Integrated terminal: run shell commands, stream output, kill.
// Commands run as the user's own user on his own machine, no sandbox:
// that is the explicit user request. Every run stays visible in the
// Terminal panel with live output. This module only executes processes;
// the agent loop that turns chat into proposals lives elsewhere and
// calls window.FalconTerminal.propose() on the frontend.
//
// Approval is enforced here, not just in the panel: a run needs a
// one-time token from falcon_terminal_approve, bound to the exact
// command text and the signed-in account, valid for a minute. The
// frontend asks for a token only after the user clicks Approve, or,
// for auto-run, only while the backend auto-run opt-in is on for this
// account. Auto-run tokens are never issued for destructive commands,
// and that check runs here against is_destructive, not in the page.
// Honest limit: a manual-approval token still trusts the frontend to
// have shown the card and seen the click. What the token buys is that
// falcon_terminal_run on its own executes nothing, a token cannot be
// replayed or swapped onto another command or account, and auto-run
// cannot be switched on from page state alone.
// A future screen-control module (v0.1.0) hooks in beside this one,
// it does not belong inside process execution.
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::session;

const MAX_LINES_PER_RUN: usize = 2000;
const MAX_LINE_CHARS: usize = 4096;
const MAX_HISTORY_ENTRIES: usize = 100;
// Finished runs kept in memory for output polling. Older finished
// runs are evicted; running runs are never evicted.
const MAX_RETAINED_FINISHED_RUNS: usize = 50;
// Approval tokens live this long and work exactly once.
const APPROVAL_TTL_SECS: u64 = 60;
const MAX_PENDING_APPROVALS: usize = 64;
// A run that outlives this is killed (whole process group). Long
// enough for a slow build on weak hardware; override with
// FALCON_TERMINAL_TIMEOUT_SECS (1 to 86400) when launching the app.
const DEFAULT_RUN_TIMEOUT_SECS: u64 = 30 * 60;
const HISTORY_FILE: &str = "terminal-history.json";

// Targets that `rm -rf` must never touch.
const RM_FORBIDDEN_TARGETS: [&str; 8] = ["/", "~", "/*", "/home", "$home", "${home}", "~/*", "~/"];
// System dirs that `mv` must never move.
const SYSTEM_DIRS: [&str; 11] = [
    "/", "/bin", "/sbin", "/usr", "/etc", "/lib", "/lib64", "/boot", "/sys", "/proc", "/dev",
];

#[derive(Serialize, Clone)]
pub struct TerminalLine {
    pub seq: u64,
    pub stream: String,
    pub text: String,
}

#[derive(Serialize)]
pub struct TerminalRun {
    pub run_id: String,
    pub command: String,
    pub started_unix: i64,
    pub status: String,
    // True when the command matches the destructive list. The frontend
    // always asks before running one; this just carries the verdict
    // so the run card can show it.
    pub destructive: bool,
}

#[derive(Serialize)]
pub struct TerminalOutput {
    pub lines: Vec<TerminalLine>,
    pub done: bool,
    pub exit_code: Option<i32>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct TerminalHistoryEntry {
    pub run_id: String,
    pub command: String,
    pub started_unix: i64,
    pub exit_code: Option<i32>,
    pub killed: bool,
}

struct RunState {
    child: Child,
    lines: VecDeque<TerminalLine>,
    next_seq: u64,
    done: bool,
    exit_code: Option<i32>,
    killed: bool,
    command: String,
    started_unix: i64,
    // Reader threads bump this when their stream ends, so the
    // watcher can wait for the pipes to drain before marking done.
    readers_done: std::sync::Arc<AtomicUsize>,
    readers_expected: usize,
    // Insertion order, for evicting the oldest finished runs.
    insert_seq: u64,
    deadline: Instant,
    timed_out: bool,
    // Process group id on Unix (the child leads its own group), so
    // kill reaches grandchildren too. None elsewhere.
    pgid: Option<i32>,
}

static RUNS: OnceLock<Mutex<HashMap<String, RunState>>> = OnceLock::new();
static RUN_COUNTER: AtomicU64 = AtomicU64::new(0);

fn runs() -> &'static Mutex<HashMap<String, RunState>> {
    RUNS.get_or_init(|| Mutex::new(HashMap::new()))
}

struct Approval {
    command: String,
    account: String,
    expires: Instant,
}

static APPROVALS: OnceLock<Mutex<HashMap<String, Approval>>> = OnceLock::new();
// Account that opted in to auto-run this session, if any. Held here,
// not in the page, default off, and tied to the account name so an
// account switch turns it off in effect even if nobody cleared it.
static AUTO_RUN_ACCOUNT: Mutex<Option<String>> = Mutex::new(None);

fn approvals() -> &'static Mutex<HashMap<String, Approval>> {
    APPROVALS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn auto_run_enabled_for(account: &str) -> bool {
    AUTO_RUN_ACCOUNT
        .lock()
        .map(|slot| slot.as_deref() == Some(account))
        .unwrap_or(false)
}

fn issue_approval_at(
    command: &str,
    account: &str,
    now: Instant,
    ttl: Duration,
) -> Result<String, String> {
    let mut map = approvals()
        .lock()
        .map_err(|_| "terminal state locked".to_string())?;
    map.retain(|_, a| a.expires > now);
    if map.len() >= MAX_PENDING_APPROVALS {
        return Err("too many pending approvals, run or wait for one to expire".to_string());
    }
    let token = format!("{}{}", new_run_id(), new_run_id());
    map.insert(
        token.clone(),
        Approval {
            command: command.to_string(),
            account: account.to_string(),
            expires: now + ttl,
        },
    );
    Ok(token)
}

// Single use even on a mismatch: the entry is removed before any
// check, so a token cannot be probed against other commands.
fn consume_approval_at(
    token: &str,
    command: &str,
    account: &str,
    now: Instant,
) -> Result<(), String> {
    let mut map = approvals()
        .lock()
        .map_err(|_| "terminal state locked".to_string())?;
    let approval = map.remove(token).ok_or_else(|| {
        "approval token missing, used, or expired; approve the command again".to_string()
    })?;
    if approval.expires <= now {
        return Err("approval expired; approve the command again".to_string());
    }
    if approval.account != account {
        return Err("approval was issued to a different account".to_string());
    }
    if approval.command != command {
        return Err("approval does not match this command".to_string());
    }
    Ok(())
}

// Which finished runs to evict so at most `keep` remain, oldest
// first. Input is (run_id, insert_seq) for finished runs only.
fn runs_to_evict(finished: &[(String, u64)], keep: usize) -> Vec<String> {
    if finished.len() <= keep {
        return Vec::new();
    }
    let mut sorted: Vec<&(String, u64)> = finished.iter().collect();
    sorted.sort_by_key(|(_, seq)| *seq);
    sorted[..finished.len() - keep]
        .iter()
        .map(|(id, _)| id.clone())
        .collect()
}

fn prune_finished_runs(map: &mut HashMap<String, RunState>) {
    let finished: Vec<(String, u64)> = map
        .iter()
        .filter(|(_, state)| state.done)
        .map(|(id, state)| (id.clone(), state.insert_seq))
        .collect();
    for id in runs_to_evict(&finished, MAX_RETAINED_FINISHED_RUNS) {
        map.remove(&id);
    }
}

fn run_timeout() -> Duration {
    let secs = std::env::var("FALCON_TERMINAL_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|v| (1..=86_400).contains(v))
        .unwrap_or(DEFAULT_RUN_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

// Kill the whole process group on Unix so grandchildren (a sleep or
// compiler the shell started) die with the shell. The direct child
// is reaped by the watcher's try_wait; grandchildren are reparented
// to init, which reaps them. Without a group (non-Unix) this falls
// back to killing the direct child only.
fn kill_run_process(state: &mut RunState) -> Result<(), String> {
    #[cfg(unix)]
    if let Some(pgid) = state.pgid {
        extern "C" {
            fn killpg(pgrp: i32, sig: i32) -> i32;
        }
        const SIGKILL: i32 = 9;
        if unsafe { killpg(pgid, SIGKILL) } == 0 {
            return Ok(());
        }
        // Group already gone (command just exited): fall through and
        // let child.kill report the real state.
    }
    state
        .child
        .kill()
        .map_err(|e| format!("failed to kill process: {e}"))
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn new_run_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let n = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mixed = nanos ^ (n.wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ (std::process::id() as u64) << 32;
    format!("{mixed:016x}")
}

// One reader thread per stream. Lines are appended with a sequence
// number so the frontend can poll for only the new ones.
fn spawn_reader(
    run_id: String,
    reader: impl BufRead + Send + 'static,
    stream: &'static str,
    done: std::sync::Arc<AtomicUsize>,
) {
    std::thread::spawn(move || {
        for line in reader.lines() {
            let text = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            let text: String = text
                .trim_end_matches('\r')
                .chars()
                .take(MAX_LINE_CHARS)
                .collect();
            if let Ok(mut map) = runs().lock() {
                if let Some(state) = map.get_mut(&run_id) {
                    if state.lines.len() >= MAX_LINES_PER_RUN {
                        state.lines.pop_front();
                    }
                    let seq = state.next_seq;
                    state.next_seq += 1;
                    state.lines.push_back(TerminalLine {
                        seq,
                        stream: stream.to_string(),
                        text,
                    });
                } else {
                    break;
                }
            }
        }
        done.fetch_add(1, Ordering::Release);
    });
}

// Watcher thread: polls try_wait so the Child stays in the map and
// kill() can reach it. Once the child exits it waits for the reader
// threads to drain the pipes (so the final lines land before the run
// is marked done), then marks the run done and records the history
// entry (command + time + exit code, not full output).
fn spawn_watcher(run_id: String) {
    std::thread::spawn(move || {
        let mut exit_code: Option<Option<i32>> = None;
        let mut readers: Option<std::sync::Arc<AtomicUsize>> = None;
        let mut expected = 0usize;
        loop {
            std::thread::sleep(Duration::from_millis(50));
            match runs().lock() {
                Ok(mut map) => match map.get_mut(&run_id) {
                    None => return,
                    Some(state) => {
                        if state.done {
                            return;
                        }
                        if !state.timed_out && Instant::now() >= state.deadline {
                            state.timed_out = true;
                            state.killed = true;
                            let seq = state.next_seq;
                            state.next_seq += 1;
                            state.lines.push_back(TerminalLine {
                                seq,
                                stream: "err".to_string(),
                                text: "[falcon] run timed out and was killed".to_string(),
                            });
                            let _ = kill_run_process(state);
                        }
                        match state.child.try_wait() {
                            Ok(Some(status)) => {
                                exit_code = Some(status.code());
                                readers = Some(state.readers_done.clone());
                                expected = state.readers_expected;
                            }
                            Ok(None) => {}
                            Err(_) => {
                                exit_code = Some(None);
                                readers = Some(state.readers_done.clone());
                                expected = state.readers_expected;
                            }
                        }
                    }
                },
                Err(_) => return,
            }
            if let Some(counter) = readers.take() {
                for _ in 0..200 {
                    if counter.load(Ordering::Acquire) >= expected {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                let mut finished: Option<TerminalHistoryEntry> = None;
                if let Ok(mut map) = runs().lock() {
                    if let Some(state) = map.get_mut(&run_id) {
                        state.done = true;
                        state.exit_code = exit_code.flatten();
                        finished = Some(TerminalHistoryEntry {
                            run_id: run_id.clone(),
                            command: state.command.clone(),
                            started_unix: state.started_unix,
                            exit_code: state.exit_code,
                            killed: state.killed,
                        });
                    }
                    prune_finished_runs(&mut map);
                }
                if let Some(entry) = finished {
                    record_history_entry(entry);
                }
                return;
            }
        }
    });
}

// Issue a one-time approval token for this exact command. With
// auto=true this is the auto-run path: it needs the backend opt-in
// for this account and refuses destructive commands outright. With
// auto=false the frontend calls it only after the user clicked
// Approve on the card showing this command.

// Flatpak sandbox gate. The Flatpak manifest sets
// FALCON_FLATPAK=1 and deliberately grants no host shell
// access: terminal control would either run inside the
// sandbox (useless, confusing) or need flatpak-spawn host
// access (breaks the sandbox model). Refuse plainly in
// both approve and run, so no token is ever issued there.
fn flatpak_terminal_refusal() -> Option<String> {
    if std::env::var_os("FALCON_FLATPAK").is_some() {
        Some(
            "terminal control is disabled in the Flatpak build:              the sandbox has no host shell access. Use the              .deb, .rpm, pacman or AppImage build for terminal              control."
                .to_string(),
        )
    } else {
        None
    }
}

#[tauri::command]
pub fn falcon_terminal_approve(command: String, auto: bool) -> Result<String, String> {
    if let Some(reason) = flatpak_terminal_refusal() {
        return Err(reason);
    }
    let account = session::require_session()?;
    let command = command.trim().to_string();
    if command.is_empty() {
        return Err("empty command".to_string());
    }
    if auto {
        if !auto_run_enabled_for(&account) {
            return Err("auto-run is off for this account".to_string());
        }
        if is_destructive(&command) {
            return Err("destructive commands always need manual approval".to_string());
        }
    }
    issue_approval_at(
        &command,
        &account,
        Instant::now(),
        Duration::from_secs(APPROVAL_TTL_SECS),
    )
}

// Session opt-in for auto-run, held backend-side. Default off. The
// frontend toggle calls this; page state alone cannot enable it.
#[tauri::command]
pub fn falcon_terminal_set_auto_run(enabled: bool) -> Result<bool, String> {
    let account = session::require_session()?;
    let mut slot = AUTO_RUN_ACCOUNT
        .lock()
        .map_err(|_| "terminal state locked".to_string())?;
    *slot = if enabled { Some(account) } else { None };
    Ok(enabled)
}

#[tauri::command]
pub fn falcon_terminal_run(command: String, approval_token: String) -> Result<TerminalRun, String> {
    if let Some(reason) = flatpak_terminal_refusal() {
        return Err(reason);
    }
    let account = session::require_session()?;
    let command = command.trim().to_string();
    if command.is_empty() {
        return Err("empty command".to_string());
    }
    // The token is spent here, before spawn: a spawn failure means
    // approving again, never reusing a token.
    consume_approval_at(&approval_token, &command, &account, Instant::now())?;
    let home = std::env::var("HOME").unwrap_or_else(|_| "/".to_string());
    let mut shell = Command::new("/bin/bash");
    shell
        .arg("-c")
        .arg(&command)
        // No stdin: a command reading input gets EOF instead of
        // hanging on, or eating, the app's own stdin.
        .stdin(Stdio::null())
        .current_dir(&home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Own process group, so kill and the run timeout reach the
    // whole tree the shell starts, not just the shell.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        shell.process_group(0);
    }
    let mut child = shell
        .spawn()
        .map_err(|e| format!("failed to spawn shell: {e}"))?;
    #[cfg(unix)]
    let pgid = Some(child.id() as i32);
    #[cfg(not(unix))]
    let pgid: Option<i32> = None;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let run_id = new_run_id();
    let started_unix = now_unix();
    let readers_done = std::sync::Arc::new(AtomicUsize::new(0));
    let mut readers_expected = 0usize;
    if stdout.is_some() {
        readers_expected += 1;
    }
    if stderr.is_some() {
        readers_expected += 1;
    }
    let state = RunState {
        child,
        lines: VecDeque::new(),
        next_seq: 1, // polling asks for seq > after, and starts at 0
        done: false,
        exit_code: None,
        killed: false,
        command: command.clone(),
        started_unix,
        readers_done: readers_done.clone(),
        readers_expected,
        insert_seq: RUN_COUNTER.fetch_add(1, Ordering::Relaxed),
        deadline: Instant::now() + run_timeout(),
        timed_out: false,
        pgid,
    };
    match runs().lock() {
        Ok(mut map) => {
            map.insert(run_id.clone(), state);
            prune_finished_runs(&mut map);
        }
        Err(_) => return Err("terminal state locked".to_string()),
    }
    if let Some(out) = stdout {
        spawn_reader(
            run_id.clone(),
            BufReader::new(out),
            "out",
            readers_done.clone(),
        );
    }
    if let Some(err) = stderr {
        spawn_reader(run_id.clone(), BufReader::new(err), "err", readers_done);
    }
    spawn_watcher(run_id.clone());
    Ok(TerminalRun {
        run_id,
        command: command.clone(),
        started_unix,
        status: "running".to_string(),
        destructive: is_destructive(&command),
    })
}

#[tauri::command]
pub fn falcon_terminal_kill(run_id: String) -> Result<(), String> {
    session::require_session()?;
    let mut map = runs()
        .lock()
        .map_err(|_| "terminal state locked".to_string())?;
    let state = map
        .get_mut(&run_id)
        .ok_or_else(|| format!("unknown run: {run_id}"))?;
    if state.done {
        return Err("run already finished".to_string());
    }
    state.killed = true;
    // Whole process group on Unix, direct child elsewhere. The
    // watcher reaps the child and marks the run done.
    kill_run_process(state)
}

#[tauri::command]
pub fn falcon_terminal_output(run_id: String, after: u64) -> Result<TerminalOutput, String> {
    session::require_session()?;
    let map = match runs().lock() {
        Ok(m) => m,
        Err(_) => {
            return Ok(TerminalOutput {
                lines: Vec::new(),
                done: true,
                exit_code: None,
            })
        }
    };
    Ok(match map.get(&run_id) {
        None => TerminalOutput {
            lines: Vec::new(),
            done: true,
            exit_code: None,
        },
        Some(state) => TerminalOutput {
            lines: state
                .lines
                .iter()
                .filter(|l| l.seq > after)
                .cloned()
                .collect(),
            done: state.done,
            exit_code: state.exit_code,
        },
    })
}

#[tauri::command]
pub fn falcon_terminal_history() -> Result<Vec<TerminalHistoryEntry>, String> {
    session::require_session()?;
    Ok(match history_path() {
        Some(path) => load_history(&path),
        None => Vec::new(),
    })
}

fn history_path() -> Option<PathBuf> {
    // Test hook: point history at a temp dir so unit tests never touch
    // the user's real history file.
    if let Ok(dir) = std::env::var("FALCON_TERMINAL_HISTORY_DIR") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir).join(HISTORY_FILE));
        }
    }
    // Signed out there is no account history; never use the shared dir.
    session::require_account_data_dir()
        .ok()
        .map(|dir| dir.join(HISTORY_FILE))
}

fn load_history(path: &PathBuf) -> Vec<TerminalHistoryEntry> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn save_history(path: &PathBuf, entries: &[TerminalHistoryEntry]) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let text = match serde_json::to_string(entries) {
        Ok(t) => t,
        Err(_) => return,
    };
    // Atomic write: temp file in the same dir, then rename.
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, text).is_err() {
        return;
    }
    let _ = std::fs::rename(&tmp, path);
}

fn record_history_entry(entry: TerminalHistoryEntry) {
    let Some(path) = history_path() else {
        return; // signed out: no account history to record into
    };
    let mut entries = load_history(&path);
    entries.retain(|e| e.run_id != entry.run_id);
    entries.insert(0, entry);
    entries.truncate(MAX_HISTORY_ENTRIES);
    save_history(&path, &entries);
}

// Conservative destructive-command detector. Fail closed: when in
// doubt, flag it. The frontend mirrors these rules in terminal.js
// for the auto-run gate; this copy is the tested reference.
pub fn is_destructive(cmd: &str) -> bool {
    let lower = cmd.to_lowercase();
    // Fork bomb, whitespace-insensitive.
    let squashed: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
    if squashed.contains(":(){:|:&};:") {
        return true;
    }
    let tokens = tokenize(&lower);
    for (i, token) in tokens.iter().enumerate() {
        match token.as_str() {
            "mkfs" => return true,
            "shred" | "shutdown" | "reboot" | "poweroff" | "halt" => return true,
            "dd" => {
                if tokens.iter().any(|t| t.starts_with("of=/dev/")) {
                    return true;
                }
            }
            "rm" => {
                if rm_targets_root(&tokens[i + 1..]) {
                    return true;
                }
            }
            "chmod" | "chown" => {
                if recursive_flag(&tokens[i + 1..])
                    && tokens[i + 1..].iter().any(|t| t == "/" || t == "/*")
                {
                    return true;
                }
            }
            "mv" => {
                if tokens[i + 1..]
                    .iter()
                    .filter(|t| !t.starts_with('-'))
                    .any(|t| SYSTEM_DIRS.contains(&t.as_str()))
                {
                    return true;
                }
            }
            ">" => {
                if let Some(next) = tokens.get(i + 1) {
                    if next.starts_with("/dev/sd") || next.starts_with("/dev/nvme") {
                        return true;
                    }
                }
            }
            _ => {
                if token.starts_with("mkfs.") {
                    return true;
                }
                if token.starts_with("of=/dev/") {
                    return true;
                }
            }
        }
    }
    false
}

fn tokenize(cmd: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in cmd.chars() {
        if ch.is_whitespace() || ";|&<>()".contains(ch) || ch == '`' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            if ch == '>' {
                tokens.push(">".to_string());
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
        .into_iter()
        .map(|t| t.trim_matches(|c| c == '"' || c == '\'').to_string())
        .collect()
}

fn has_flag(args: &[String], short: char, long: &str) -> bool {
    args.iter()
        .any(|a| (a.starts_with('-') && !a.starts_with("--") && a.contains(short)) || a == long)
}

fn recursive_flag(args: &[String]) -> bool {
    // Note: is_destructive lowercases the command first, so -R
    // arrives here as -r.
    has_flag(args, 'r', "--recursive")
}

// `rm` with recursive (and usually force) flags aimed at /, ~ or /*.
fn rm_targets_root(args: &[String]) -> bool {
    if !has_flag(args, 'r', "--recursive") {
        return false;
    }
    args.iter()
        .filter(|a| !a.starts_with('-'))
        .any(|t| RM_FORBIDDEN_TARGETS.contains(&t.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    // Unit tests share one process, so serialize the env-var override.
    // Recover from poisoning: a failed test must not fail the rest.
    static TEST_ENV_LOCK: StdMutex<()> = StdMutex::new(());

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    // Points history at a temp dir for one test, restores on drop.
    struct HistoryDirGuard;
    impl HistoryDirGuard {
        fn new(dir: &PathBuf) -> Self {
            std::env::set_var("FALCON_TERMINAL_HISTORY_DIR", dir);
            HistoryDirGuard
        }
    }
    impl Drop for HistoryDirGuard {
        fn drop(&mut self) {
            std::env::remove_var("FALCON_TERMINAL_HISTORY_DIR");
        }
    }

    // Approve then run, the way the frontend does after a click.
    fn approved_run(command: &str) -> Result<TerminalRun, String> {
        let token = falcon_terminal_approve(command.to_string(), false)?;
        falcon_terminal_run(command.to_string(), token)
    }

    fn wait_done(run_id: &str) -> TerminalOutput {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut out = falcon_terminal_output(run_id.to_string(), 0).expect("output");
        while !out.done && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            out = falcon_terminal_output(run_id.to_string(), 0).expect("output");
        }
        out
    }

    fn temp_history_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("falcon-term-test-{}-{}", std::process::id(), tag));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn destructive_commands_are_flagged() {
        let bad = [
            "rm -rf /",
            "sudo rm -rf /*",
            "rm -fr ~",
            "rm -r /",
            "rm --recursive --force /home",
            "mkfs.ext4 /dev/sda1",
            "mkfs /dev/sda",
            "dd if=/dev/zero of=/dev/sda bs=1M",
            "shutdown -h now",
            "reboot",
            "poweroff",
            "halt",
            "chmod -R 777 /",
            "chown -R root:root /",
            "shred -u secret.txt",
            ":(){:|:&};:",
            "echo oops > /dev/sda",
            "cat file > /dev/nvme0n1",
            "mv /etc /tmp/etc-backup",
            "rm -rf $HOME",
            "rm -rf /",
        ];
        for cmd in bad {
            assert!(is_destructive(cmd), "missed destructive: {cmd}");
        }
    }

    #[test]
    fn safe_commands_pass() {
        let ok = [
            "echo hello",
            "ls -la /",
            "rm -rf ./build",
            "rm -rf ~/project",
            "rm -rf target/debug",
            "rm file.txt",
            "cargo test",
            "dd if=file.bin of=out.img",
            "chmod -R 755 ./app",
            "chmod 644 /tmp/note.txt",
            "mv notes.txt /tmp/notes.txt",
            "cat /etc/hostname",
            "mkdir -p ~/workspace/test",
        ];
        for cmd in ok {
            assert!(!is_destructive(cmd), "false positive: {cmd}");
        }
    }

    #[test]
    fn history_round_trip_in_temp_dir() {
        let _guard = test_lock();
        let dir = temp_history_dir("history");
        let path = dir.join(HISTORY_FILE);
        assert!(load_history(&path).is_empty());
        let entry = TerminalHistoryEntry {
            run_id: "abcdef0123456789".to_string(),
            command: "echo hi".to_string(),
            started_unix: 1_700_000_000,
            exit_code: Some(0),
            killed: false,
        };
        save_history(&path, &[entry.clone()]);
        let back = load_history(&path);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].run_id, entry.run_id);
        assert_eq!(back[0].command, "echo hi");
        assert_eq!(back[0].exit_code, Some(0));
        assert!(!back[0].killed);
        // Cap at 100 entries.
        let many: Vec<TerminalHistoryEntry> = (0..150)
            .map(|i| TerminalHistoryEntry {
                run_id: format!("{i:016x}"),
                command: format!("echo {i}"),
                started_unix: 1_700_000_000 + i,
                exit_code: Some(0),
                killed: false,
            })
            .collect();
        let mut capped = many.clone();
        capped.truncate(MAX_HISTORY_ENTRIES);
        save_history(&path, &capped);
        assert_eq!(load_history(&path).len(), 100);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn echo_run_streams_output() {
        let _guard = test_lock();
        let _session = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        session::set_current_account(Some("test".to_string()));
        let dir = temp_history_dir("echo");
        let _history = HistoryDirGuard::new(&dir);
        let run = approved_run("echo hello-falcon").expect("spawn echo");
        assert_eq!(run.status, "running");
        assert_eq!(run.run_id.len(), 16);
        assert!(run.run_id.chars().all(|c| c.is_ascii_hexdigit()));
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut out = falcon_terminal_output(run.run_id.clone(), 0).expect("output");
        while !out.done && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            out = falcon_terminal_output(run.run_id.clone(), 0).expect("output");
        }
        assert!(out.done, "echo run did not finish");
        assert_eq!(out.exit_code, Some(0));
        assert!(out
            .lines
            .iter()
            .any(|l| l.stream == "out" && l.text.contains("hello-falcon")));
        // Polling with `after` only returns newer lines.
        let last = out.lines.last().map(|l| l.seq).unwrap_or(0);
        let again = falcon_terminal_output(run.run_id.clone(), last).expect("output");
        assert!(again.lines.is_empty());
        assert!(again.done);
        session::set_current_account(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kill_stops_a_running_command() {
        let _guard = test_lock();
        let _session = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        session::set_current_account(Some("test".to_string()));
        let dir = temp_history_dir("kill");
        let _history = HistoryDirGuard::new(&dir);
        let run = approved_run("sleep 30").expect("spawn sleep");
        std::thread::sleep(Duration::from_millis(200));
        falcon_terminal_kill(run.run_id.clone()).expect("kill sleep");
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut out = falcon_terminal_output(run.run_id.clone(), 0).expect("output");
        while !out.done && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            out = falcon_terminal_output(run.run_id.clone(), 0).expect("output");
        }
        assert!(out.done, "killed run was not marked done");
        assert_eq!(out.exit_code, None);
        // Killing a finished run is an error.
        assert!(falcon_terminal_kill(run.run_id.clone()).is_err());
        // History recorded the kill.
        std::thread::sleep(Duration::from_millis(200));
        let history = load_history(&dir.join(HISTORY_FILE));
        let entry = history.iter().find(|e| e.run_id == run.run_id);
        assert!(entry.is_some(), "killed run missing from history");
        assert!(entry.unwrap().killed);
        session::set_current_account(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn token_is_bound_single_use_and_expires() {
        let now = Instant::now();
        let ttl = Duration::from_secs(60);
        // Happy path, then reuse of the spent token fails.
        let token = issue_approval_at("echo bound", "alice", now, ttl).unwrap();
        assert!(consume_approval_at(&token, "echo bound", "alice", now).is_ok());
        assert!(consume_approval_at(&token, "echo bound", "alice", now).is_err());
        // Wrong command: rejected, and the token is spent anyway.
        let token = issue_approval_at("echo one", "alice", now, ttl).unwrap();
        assert!(consume_approval_at(&token, "echo two", "alice", now).is_err());
        assert!(consume_approval_at(&token, "echo one", "alice", now).is_err());
        // Wrong account.
        let token = issue_approval_at("echo acct", "alice", now, ttl).unwrap();
        assert!(consume_approval_at(&token, "echo acct", "bob", now).is_err());
        // Expired.
        let token = issue_approval_at("echo old", "alice", now, ttl).unwrap();
        let later = now + Duration::from_secs(61);
        assert!(consume_approval_at(&token, "echo old", "alice", later).is_err());
        // Never issued.
        assert!(consume_approval_at("deadbeef", "echo x", "alice", now).is_err());
    }

    #[test]
    fn run_without_approval_and_auto_run_gate() {
        let _guard = test_lock();
        let _session = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        session::set_current_account(Some("test".to_string()));
        let dir = temp_history_dir("gate");
        let _history = HistoryDirGuard::new(&dir);
        // No token, no run. A made-up token, no run.
        assert!(falcon_terminal_run("echo nope".to_string(), String::new()).is_err());
        assert!(falcon_terminal_run("echo nope".to_string(), "f".repeat(32)).is_err());
        // Auto-run token refused while the backend opt-in is off,
        // even though the caller asks nicely.
        let _ = falcon_terminal_set_auto_run(false);
        assert!(falcon_terminal_approve("echo auto".to_string(), true).is_err());
        // Opt in: safe command gets a token, destructive never does.
        assert_eq!(falcon_terminal_set_auto_run(true).unwrap(), true);
        let token = falcon_terminal_approve("echo auto".to_string(), true).unwrap();
        let run = falcon_terminal_run("echo auto".to_string(), token).expect("auto run");
        assert!(wait_done(&run.run_id).done);
        assert!(falcon_terminal_approve("rm -rf /".to_string(), true).is_err());
        // Opt back out: auto tokens stop again. Manual still works.
        assert_eq!(falcon_terminal_set_auto_run(false).unwrap(), false);
        assert!(falcon_terminal_approve("echo auto".to_string(), true).is_err());
        assert!(falcon_terminal_approve("echo manual".to_string(), false).is_ok());
        session::set_current_account(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn retention_evicts_oldest_finished_only() {
        let finished: Vec<(String, u64)> = (0..60).map(|i| (format!("run{i}"), i)).collect();
        let evict = runs_to_evict(&finished, MAX_RETAINED_FINISHED_RUNS);
        assert_eq!(evict.len(), 10);
        assert_eq!(evict.first().map(|s| s.as_str()), Some("run0"));
        assert_eq!(evict.last().map(|s| s.as_str()), Some("run9"));
        // At or under the bound nothing is evicted, any order.
        assert!(runs_to_evict(&finished[..50], 50).is_empty());
        let shuffled: Vec<(String, u64)> = vec![
            ("b".to_string(), 7),
            ("a".to_string(), 3),
            ("c".to_string(), 9),
        ];
        assert_eq!(runs_to_evict(&shuffled, 2), vec!["a".to_string()]);
    }

    #[test]
    fn run_timeout_kills_the_command() {
        let _guard = test_lock();
        let _session = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        session::set_current_account(Some("test".to_string()));
        let dir = temp_history_dir("timeout");
        let _history = HistoryDirGuard::new(&dir);
        std::env::set_var("FALCON_TERMINAL_TIMEOUT_SECS", "1");
        let run = approved_run("sleep 30").expect("spawn sleep");
        std::env::remove_var("FALCON_TERMINAL_TIMEOUT_SECS");
        let out = wait_done(&run.run_id);
        assert!(out.done, "timed out run was not marked done");
        assert_eq!(out.exit_code, None);
        assert!(out.lines.iter().any(|l| l.text.contains("timed out")));
        session::set_current_account(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn kill_reaches_grandchildren() {
        let _guard = test_lock();
        let _session = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        session::set_current_account(Some("test".to_string()));
        let dir = temp_history_dir("grandchild");
        let _history = HistoryDirGuard::new(&dir);
        let run = approved_run("sleep 30 & echo grandchild:$!; wait").expect("spawn");
        // Wait for the grandchild pid line.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut pid: Option<u32> = None;
        while pid.is_none() && std::time::Instant::now() < deadline {
            let out = falcon_terminal_output(run.run_id.clone(), 0).expect("output");
            for line in &out.lines {
                if let Some(rest) = line.text.strip_prefix("grandchild:") {
                    pid = rest.trim().parse().ok();
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let pid = pid.expect("grandchild pid line");
        assert!(PathBuf::from(format!("/proc/{pid}")).exists());
        falcon_terminal_kill(run.run_id.clone()).expect("kill");
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while PathBuf::from(format!("/proc/{pid}")).exists() && std::time::Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            !PathBuf::from(format!("/proc/{pid}")).exists(),
            "grandchild {pid} survived the kill"
        );
        assert!(wait_done(&run.run_id).done);
        session::set_current_account(None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
