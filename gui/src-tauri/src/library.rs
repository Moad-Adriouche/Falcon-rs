// Conversation and project library operations for the GUI:
// search, star, tags, export, pagination, and project create,
// open-scope and delete with a keep-or-delete choice.
//
// Framework-free like api.rs: plain std plus serde, no Tauri
// types, so commands.rs can wrap each function in a guarded
// blocking command. Every function takes the signed-in
// account's data dir explicitly (session::require_account_
// data_dir in the wrapper) and touches nothing outside it,
// except write_export, whose destination is a file the user
// picked. Nothing here reads the session, the clock of another
// account, or a shared fallback dir.
//
// On-disk format is the falcon-history store format, shared
// with the CLI: one JSON file per conversation in
// <account dir>/conversations/<id>.json and one project.json
// per <account dir>/projects/<name>/. The GUI crate does not
// depend on falcon-history yet, so the small store logic is
// mirrored here; unknown JSON fields are preserved on rewrite
// so a newer writer's fields survive an older reader. When
// the crate gains the dependency, these internals can delegate
// to ConversationStore and ProjectStore without changing the
// public shapes below.
//
// Until commands.rs registers these, some items are unused.
// Remove this allow once the wrappers land.
#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Page size used when a query asks for 0.
pub const DEFAULT_PAGE_LIMIT: usize = 50;
/// Largest page a query may ask for; bigger asks are clamped.
pub const MAX_PAGE_LIMIT: usize = 200;
/// Most tags one conversation may carry. Matches falcon-history.
pub const MAX_TAGS: usize = 32;
/// Longest single tag, in characters. Matches falcon-history.
pub const MAX_TAG_CHARS: usize = 48;
/// Most conversations one export may contain.
pub const MAX_EXPORT_IDS: usize = 500;

// --- public shapes (what the frontend receives) ---

/// One conversation row, without message bodies. `preview` is
/// the last message, flattened to one line and cut to 120
/// characters; empty when the conversation has no messages.
#[derive(Debug, Clone, Serialize)]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    pub model: String,
    pub project: Option<String>,
    pub tags: Vec<String>,
    pub starred: bool,
    pub message_count: usize,
    pub preview: String,
    pub created_unix: i64,
    pub updated_unix: i64,
}

/// Filters plus paging for list and search. All fields are
/// optional in the payload; missing means no filter, offset 0,
/// limit DEFAULT_PAGE_LIMIT. `project` scopes to one project;
/// `unassigned_only` scopes to conversations in no project;
/// asking for both is an error.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ConversationQuery {
    pub query: Option<String>,
    pub project: Option<String>,
    pub unassigned_only: bool,
    pub starred_only: bool,
    pub tag: Option<String>,
    pub offset: usize,
    pub limit: usize,
}

/// One page of summaries, newest first. `total` counts every
/// match before paging, so the frontend can render real page
/// numbers instead of guessing.
#[derive(Debug, Clone, Serialize)]
pub struct ConversationPage {
    pub conversations: Vec<ConversationSummary>,
    pub total: usize,
    pub offset: usize,
    pub limit: usize,
    pub has_more: bool,
}

/// Export format, as sent by the frontend: "markdown" or
/// "json".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Markdown,
    Json,
}

impl ExportFormat {
    fn extension(self) -> &'static str {
        match self {
            ExportFormat::Markdown => "md",
            ExportFormat::Json => "json",
        }
    }
}

/// A rendered export, ready to save or download. `filename` is
/// a plain file name, never a path. One conversation exports
/// as itself; several export as one combined markdown document
/// or one JSON array, in the order the ids were given.
#[derive(Debug, Clone, Serialize)]
pub struct ExportBundle {
    pub format: ExportFormat,
    pub filename: String,
    pub content: String,
    pub conversation_ids: Vec<String>,
}

/// Result of write_export: where the bundle landed.
#[derive(Debug, Clone, Serialize)]
pub struct WrittenExport {
    pub path: String,
    pub filename: String,
    pub format: ExportFormat,
    pub conversation_ids: Vec<String>,
    pub bytes: u64,
}

/// One project row. `id` equals `name`, matching the existing
/// Project shape in api.rs. `updated_unix` is the newest
/// conversation in the project, or None when it has none.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectSummary {
    pub id: String,
    pub name: String,
    pub model: Option<String>,
    pub created_unix: i64,
    pub conversation_count: usize,
    pub starred_count: usize,
    pub updated_unix: Option<i64>,
}

/// Everything the open-project view needs: the project, its
/// default model for new chats, and one page of its
/// conversations. New chats started from this scope must be
/// persisted with `project` set to the project name; that
/// wiring lives in the chat path, not here.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectScope {
    pub project: ProjectSummary,
    pub default_model: Option<String>,
    pub conversations: ConversationPage,
}

/// What happens to a deleted project's conversations, as sent
/// by the frontend: "keep_conversations" unassigns them,
/// "delete_conversations" removes them with the project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectDeleteMode {
    KeepConversations,
    DeleteConversations,
}

/// Result of delete_project. `deleted` is false when no such
/// project existed; orphan conversations naming it are still
/// kept-unassigned or deleted, and counted.
#[derive(Debug, Clone, Serialize)]
pub struct DeleteProjectResult {
    pub name: String,
    pub deleted: bool,
    pub conversations_kept: usize,
    pub conversations_deleted: usize,
}

// --- validation ---

/// Conversation ids are file names: letters, digits, '-' and
/// '_' only, so an id can never escape the conversations dir.
pub fn validate_conversation_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(format!("invalid conversation id '{id}'"));
    }
    Ok(())
}

/// Project names are directory names: lowercase letters,
/// digits, '-' and '_' only. Same rule as falcon-history.
pub fn validate_project_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("project name must not be empty".to_string());
    }
    if name.len() > 64
        || !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    {
        return Err(format!(
            "invalid project name '{name}': use lowercase letters, digits, '-' and '_' only"
        ));
    }
    Ok(())
}

/// Turn free-form input ("My Project!") into a valid project
/// name ("my-project"), or None when nothing usable remains.
/// The frontend shows the slug before creating.
pub fn slugify_project_name(input: &str) -> Option<String> {
    let mut slug = String::new();
    for c in input.trim().chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.is_empty() && !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug: String = slug.trim_matches('-').chars().take(64).collect();
    let slug = slug.trim_end_matches('-').to_string();
    if slug.is_empty() {
        None
    } else {
        Some(slug)
    }
}

/// Clean a tag list for storage: trim, drop a leading '#',
/// drop empties, dedupe case-insensitively keeping the first
/// spelling. Overlong tags, control characters and more than
/// MAX_TAGS tags are errors, never silent truncation.
pub fn normalize_tags(tags: &[String]) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for raw in tags {
        let tag = raw.trim().trim_start_matches('#').trim();
        if tag.is_empty() {
            continue;
        }
        if tag.chars().count() > MAX_TAG_CHARS {
            return Err(format!(
                "tag '{tag}' is longer than {MAX_TAG_CHARS} characters"
            ));
        }
        if tag.chars().any(|c| c.is_control()) {
            return Err(format!("tag '{tag}' contains control characters"));
        }
        if !out.iter().any(|kept| kept.eq_ignore_ascii_case(tag)) {
            out.push(tag.to_string());
        }
    }
    if out.len() > MAX_TAGS {
        return Err(format!("a conversation may carry at most {MAX_TAGS} tags"));
    }
    Ok(out)
}

// --- stored format (mirrors falcon-history plus GUI marks) ---

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredMessage {
    role: String,
    content: String,
    // Cut-off reply mark written by the chat path in api.rs.
    #[serde(default, skip_serializing_if = "is_false")]
    incomplete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    incomplete_reason: Option<String>,
    // Fields a newer writer added; kept verbatim on rewrite.
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredConversation {
    id: String,
    title: String,
    #[serde(default)]
    model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    project: Option<String>,
    #[serde(default)]
    created_unix: i64,
    #[serde(default)]
    updated_unix: i64,
    #[serde(default)]
    starred: bool,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    messages: Vec<StoredMessage>,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredProject {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(default)]
    created_unix: i64,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

// --- small filesystem helpers ---

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Suffix unique across processes and threads, for temp file
/// and lock token names.
fn unique_suffix() -> String {
    let n = UNIQUE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let mut bytes = [0u8; 8];
    let read_ok = fs::File::open("/dev/urandom")
        .and_then(|mut f| {
            use std::io::Read;
            f.read_exact(&mut bytes)
        })
        .is_ok();
    if !read_ok {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        bytes = ((now as u64) ^ ((std::process::id() as u64) << 32)).to_le_bytes();
    }
    let mut hex = String::with_capacity(16);
    for b in bytes {
        hex.push_str(&format!("{b:02x}"));
    }
    format!("{}-{n}-{hex}", std::process::id())
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_symlink())
        .unwrap_or(false)
}

/// Create `dir` when missing. A symlinked store dir points
/// outside the account dir, so it is refused, not followed.
fn ensure_store_dir(dir: &Path) -> Result<(), String> {
    if is_symlink(dir) {
        return Err(format!(
            "'{}' is a symbolic link; refusing to use it as a store directory",
            dir.display()
        ));
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create '{}': {e}", dir.display()))?;
    if is_symlink(dir) {
        return Err(format!(
            "'{}' is a symbolic link; refusing to use it as a store directory",
            dir.display()
        ));
    }
    Ok(())
}

/// Write bytes so readers only see the old file or the new
/// one: unique temp file in the same directory, fsync,
/// rename, fsync of the directory. Store files are created
/// owner-only on Unix; user-picked export files keep default
/// permissions.
fn atomic_write(path: &Path, bytes: &[u8], owner_only: bool) -> Result<(), String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let mut tmp_name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".tmp-{}", unique_suffix()));
    let tmp = path.with_file_name(tmp_name);
    let write = |tmp: &Path| -> Result<(), String> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        if owner_only {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = owner_only;
        let mut file = options
            .open(tmp)
            .map_err(|e| format!("cannot create '{}': {e}", tmp.display()))?;
        file.write_all(bytes)
            .map_err(|e| format!("cannot write '{}': {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("cannot sync '{}': {e}", tmp.display()))?;
        Ok(())
    };
    if let Err(e) = write(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("cannot replace '{}': {e}", path.display())
    })?;
    if let Some(parent) = parent {
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

/// Advisory lock file, same name and idea as falcon-history:
/// `<file>.lock` created with create_new, holding a unique
/// token. Dropping removes it only when the token still
/// matches, so a stolen lock is never deleted from under its
/// new holder. A lock older than 30 seconds is treated as
/// abandoned and stolen by rename, with the content checked
/// before the renamed copy is dropped.
struct FileLock {
    path: PathBuf,
    content: String,
}

impl Drop for FileLock {
    fn drop(&mut self) {
        if fs::read_to_string(&self.path).is_ok_and(|raw| raw == self.content) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn acquire_lock(path: &Path) -> Result<FileLock, String> {
    let content = format!("{}\n{}\n", std::process::id(), unique_suffix());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(mut file) => {
                if let Err(e) = file.write_all(content.as_bytes()) {
                    drop(file);
                    let _ = fs::remove_file(path);
                    return Err(format!("cannot write lock '{}': {e}", path.display()));
                }
                let _ = file.sync_all();
                return Ok(FileLock {
                    path: path.to_path_buf(),
                    content,
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "timed out waiting for the lock on '{}'; another falcon process may be writing it",
                        path.display()
                    ));
                }
                let stale = fs::metadata(path)
                    .and_then(|meta| meta.modified())
                    .map(|t| {
                        t.elapsed()
                            .map(|age| age > Duration::from_secs(30))
                            .unwrap_or(false)
                    })
                    .unwrap_or(false);
                if stale {
                    if let Ok(raw) = fs::read_to_string(path) {
                        let trash = path.with_extension(format!("stale-{}", unique_suffix()));
                        if fs::rename(path, &trash).is_ok() {
                            let same = fs::read_to_string(&trash).is_ok_and(|moved| moved == raw);
                            if !same {
                                // Displaced a live lock; put it
                                // back when the path is still free.
                                let _ = fs::hard_link(&trash, path);
                            }
                            let _ = fs::remove_file(&trash);
                            continue;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                return Err(format!("cannot create lock '{}': {e}", path.display()));
            }
        }
    }
}

fn conversations_dir(account_dir: &Path) -> PathBuf {
    account_dir.join("conversations")
}

fn projects_dir(account_dir: &Path) -> PathBuf {
    account_dir.join("projects")
}

fn conversation_path(account_dir: &Path, id: &str) -> Result<PathBuf, String> {
    validate_conversation_id(id)?;
    Ok(conversations_dir(account_dir).join(format!("{id}.json")))
}

fn lock_path_for(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".lock");
    path.with_file_name(name)
}

// --- loading ---

fn parse_conversation(path: &Path) -> Result<StoredConversation, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("conversation file '{}' is corrupt: {e}", path.display()))
}

/// Every readable conversation in the account, newest first.
/// Corrupt files, symlinks and files whose stored id does not
/// match the file name are skipped, so one bad file never
/// hides the rest and a listed id always names its own file.
/// Reads never create directories.
fn load_conversations(account_dir: &Path) -> Vec<StoredConversation> {
    let dir = conversations_dir(account_dir);
    if is_symlink(&dir) {
        return Vec::new();
    }
    let mut convs = Vec::new();
    let Ok(entries) = fs::read_dir(&dir) else {
        return convs;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") || is_symlink(&path) {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if validate_conversation_id(stem).is_err() {
            continue;
        }
        if let Ok(conv) = parse_conversation(&path) {
            if conv.id == stem {
                convs.push(conv);
            }
        }
    }
    convs.sort_by(|a, b| {
        b.updated_unix
            .cmp(&a.updated_unix)
            .then_with(|| b.created_unix.cmp(&a.created_unix))
            .then_with(|| a.id.cmp(&b.id))
    });
    convs
}

fn load_one(account_dir: &Path, id: &str) -> Result<StoredConversation, String> {
    let path = conversation_path(account_dir, id)?;
    if is_symlink(&path) {
        return Err(format!(
            "conversation '{id}' is a symbolic link; refusing to follow it"
        ));
    }
    match parse_conversation(&path) {
        Ok(conv) => {
            if conv.id != id {
                return Err(format!(
                    "conversation file for '{id}' holds a different id; refusing to use it"
                ));
            }
            Ok(conv)
        }
        Err(e) => {
            if !path.exists() {
                Err(format!("conversation '{id}' not found"))
            } else {
                Err(e)
            }
        }
    }
}

fn save_conversation(account_dir: &Path, conv: &StoredConversation) -> Result<(), String> {
    let path = conversation_path(account_dir, &conv.id)?;
    let text = serde_json::to_string_pretty(conv)
        .map_err(|e| format!("cannot render conversation JSON: {e}"))?;
    atomic_write(&path, text.as_bytes(), true)
}

/// Locked load-modify-save for metadata edits. `bump` moves
/// updated_unix for user edits; bookkeeping (unassigning a
/// deleted project's conversations) leaves list order alone.
fn update_conversation(
    account_dir: &Path,
    id: &str,
    bump: bool,
    edit: impl FnOnce(&mut StoredConversation) -> Result<(), String>,
) -> Result<ConversationSummary, String> {
    validate_conversation_id(id)?;
    ensure_store_dir(&conversations_dir(account_dir))?;
    let path = conversation_path(account_dir, id)?;
    let _lock = acquire_lock(&lock_path_for(&path))?;
    let mut conv = load_one(account_dir, id)?;
    edit(&mut conv)?;
    if bump {
        conv.updated_unix = now_unix();
    }
    save_conversation(account_dir, &conv)?;
    Ok(summarize(&conv))
}

fn summarize(conv: &StoredConversation) -> ConversationSummary {
    let preview = conv
        .messages
        .last()
        .map(|m| {
            let flat: String = m.content.split_whitespace().collect::<Vec<_>>().join(" ");
            let mut cut: String = flat.chars().take(120).collect();
            if flat.chars().count() > 120 {
                cut.push_str("...");
            }
            cut
        })
        .unwrap_or_default();
    ConversationSummary {
        id: conv.id.clone(),
        title: conv.title.clone(),
        model: conv.model.clone(),
        project: conv.project.clone(),
        tags: conv.tags.clone(),
        starred: conv.starred,
        message_count: conv.messages.len(),
        preview,
        created_unix: conv.created_unix,
        updated_unix: conv.updated_unix,
    }
}

// --- list, search, pagination ---

fn matches_query(conv: &StoredConversation, terms: &[String]) -> bool {
    terms.iter().all(|term| {
        conv.title.to_lowercase().contains(term)
            || conv.model.to_lowercase().contains(term)
            || conv
                .project
                .as_deref()
                .is_some_and(|p| p.to_lowercase().contains(term))
            || conv.tags.iter().any(|t| t.to_lowercase().contains(term))
            || conv.messages.iter().any(|m| {
                m.role.to_lowercase().contains(term) || m.content.to_lowercase().contains(term)
            })
    })
}

fn page_of(convs: Vec<StoredConversation>, offset: usize, limit: usize) -> ConversationPage {
    let limit = if limit == 0 {
        DEFAULT_PAGE_LIMIT
    } else {
        limit.min(MAX_PAGE_LIMIT)
    };
    let total = convs.len();
    let conversations: Vec<ConversationSummary> = convs
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|conv| summarize(&conv))
        .collect();
    let has_more = offset.saturating_add(conversations.len()) < total;
    ConversationPage {
        conversations,
        total,
        offset,
        limit,
        has_more,
    }
}

/// List or search conversations with filters and real
/// pagination. Search is case-insensitive; the query splits
/// on whitespace and every term must match the title, model,
/// project, a tag, or a message role or body.
pub fn list_conversations(
    account_dir: &Path,
    query: &ConversationQuery,
) -> Result<ConversationPage, String> {
    if query.project.is_some() && query.unassigned_only {
        return Err("choose a project or unassigned only, not both".to_string());
    }
    if let Some(project) = &query.project {
        validate_project_name(project)?;
    }
    let terms: Vec<String> = query
        .query
        .as_deref()
        .unwrap_or_default()
        .split_whitespace()
        .map(|term| term.to_lowercase())
        .collect();
    let wanted_tag = query
        .tag
        .as_deref()
        .map(|tag| tag.trim().trim_start_matches('#').trim().to_lowercase())
        .filter(|tag| !tag.is_empty());
    let convs: Vec<StoredConversation> = load_conversations(account_dir)
        .into_iter()
        .filter(|conv| matches_query(conv, &terms))
        .filter(|conv| match &query.project {
            Some(project) => conv.project.as_deref() == Some(project.as_str()),
            None => !query.unassigned_only || conv.project.is_none(),
        })
        .filter(|conv| !query.starred_only || conv.starred)
        .filter(|conv| match &wanted_tag {
            Some(tag) => conv.tags.iter().any(|kept| kept.to_lowercase() == *tag),
            None => true,
        })
        .collect();
    Ok(page_of(convs, query.offset, query.limit))
}

/// Content search without filters, one page at a time.
pub fn search_conversations(
    account_dir: &Path,
    query: &str,
    offset: usize,
    limit: usize,
) -> Result<ConversationPage, String> {
    list_conversations(
        account_dir,
        &ConversationQuery {
            query: Some(query.to_string()),
            offset,
            limit,
            ..ConversationQuery::default()
        },
    )
}

// --- star, tags, move ---

/// Star or unstar one conversation. Returns its new summary.
pub fn set_conversation_starred(
    account_dir: &Path,
    id: &str,
    starred: bool,
) -> Result<ConversationSummary, String> {
    update_conversation(account_dir, id, true, |conv| {
        conv.starred = starred;
        Ok(())
    })
}

/// Flip the star on one conversation.
pub fn toggle_conversation_starred(
    account_dir: &Path,
    id: &str,
) -> Result<ConversationSummary, String> {
    update_conversation(account_dir, id, true, |conv| {
        conv.starred = !conv.starred;
        Ok(())
    })
}

/// Replace the tag list (normalized; see normalize_tags).
pub fn set_conversation_tags(
    account_dir: &Path,
    id: &str,
    tags: &[String],
) -> Result<ConversationSummary, String> {
    let tags = normalize_tags(tags)?;
    update_conversation(account_dir, id, true, |conv| {
        conv.tags = tags;
        Ok(())
    })
}

/// Add one tag; a no-op when already present in any case.
pub fn add_conversation_tag(
    account_dir: &Path,
    id: &str,
    tag: &str,
) -> Result<ConversationSummary, String> {
    let tag = tag.to_string();
    update_conversation(account_dir, id, true, |conv| {
        let mut tags = conv.tags.clone();
        tags.push(tag);
        conv.tags = normalize_tags(&tags)?;
        Ok(())
    })
}

/// Remove one tag, matched case-insensitively; removing a tag
/// that is not there is a no-op.
pub fn remove_conversation_tag(
    account_dir: &Path,
    id: &str,
    tag: &str,
) -> Result<ConversationSummary, String> {
    let wanted = tag.trim().trim_start_matches('#').trim().to_string();
    update_conversation(account_dir, id, true, |conv| {
        conv.tags.retain(|kept| !kept.eq_ignore_ascii_case(&wanted));
        Ok(())
    })
}

/// Move a conversation into a project, or out of any project
/// with None. A named project must exist in this account.
pub fn move_conversation_to_project(
    account_dir: &Path,
    id: &str,
    project: Option<&str>,
) -> Result<ConversationSummary, String> {
    if let Some(name) = project {
        validate_project_name(name)?;
        load_project(account_dir, name)?.ok_or_else(|| format!("project '{name}' not found"))?;
    }
    let project = project.map(str::to_string);
    update_conversation(account_dir, id, true, |conv| {
        conv.project = project;
        Ok(())
    })
}

// --- export ---

fn slug_for_filename(title: &str) -> String {
    let mut slug = String::new();
    for c in title.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.is_empty() && !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug: String = slug.trim_matches('-').chars().take(48).collect();
    let slug = slug.trim_end_matches('-').to_string();
    if slug.is_empty() {
        "conversation".to_string()
    } else {
        slug
    }
}

fn render_markdown(conv: &StoredConversation) -> String {
    let title: String = conv.title.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = format!("# {title}\n\n");
    out.push_str(&format!("- model: {}\n", conv.model));
    out.push_str(&format!("- id: {}\n", conv.id));
    if let Some(project) = &conv.project {
        out.push_str(&format!("- project: {project}\n"));
    }
    if !conv.tags.is_empty() {
        out.push_str(&format!("- tags: {}\n", conv.tags.join(", ")));
    }
    if conv.starred {
        out.push_str("- starred: yes\n");
    }
    out.push_str(&format!("- created_unix: {}\n", conv.created_unix));
    out.push_str(&format!("- updated_unix: {}\n", conv.updated_unix));
    out.push('\n');
    for message in &conv.messages {
        out.push_str(&format!("## {}\n\n", message.role));
        if message.incomplete {
            out.push_str("> incomplete reply\n\n");
        }
        out.push_str(&message.content);
        out.push_str("\n\n");
    }
    out
}

/// Render one or more conversations as markdown or JSON.
/// Ids are deduped keeping order; any unknown or invalid id
/// fails the whole export, so a partial file is never
/// presented as the selection. JSON is the stored format: a
/// single object for one conversation, an array for several.
pub fn export_conversations(
    account_dir: &Path,
    ids: &[String],
    format: ExportFormat,
) -> Result<ExportBundle, String> {
    let mut wanted: Vec<String> = Vec::new();
    for id in ids {
        validate_conversation_id(id)?;
        if !wanted.contains(id) {
            wanted.push(id.clone());
        }
    }
    if wanted.is_empty() {
        return Err("select at least one conversation to export".to_string());
    }
    if wanted.len() > MAX_EXPORT_IDS {
        return Err(format!(
            "export at most {MAX_EXPORT_IDS} conversations at once"
        ));
    }
    let mut convs = Vec::with_capacity(wanted.len());
    for id in &wanted {
        convs.push(load_one(account_dir, id)?);
    }
    let (filename, content) = if convs.len() == 1 {
        let conv = &convs[0];
        let filename = format!(
            "{}-{}.{}",
            slug_for_filename(&conv.title),
            conv.id,
            format.extension()
        );
        let content = match format {
            ExportFormat::Markdown => render_markdown(conv),
            ExportFormat::Json => serde_json::to_string_pretty(conv)
                .map_err(|e| format!("cannot render conversation JSON: {e}"))?,
        };
        (filename, content)
    } else {
        let filename = format!(
            "falcon-conversations-{}.{}",
            convs.len(),
            format.extension()
        );
        let content = match format {
            ExportFormat::Markdown => convs
                .iter()
                .map(render_markdown)
                .collect::<Vec<_>>()
                .join("---\n\n"),
            ExportFormat::Json => serde_json::to_string_pretty(&convs)
                .map_err(|e| format!("cannot render conversation JSON: {e}"))?,
        };
        (filename, content)
    };
    Ok(ExportBundle {
        format,
        filename,
        content,
        conversation_ids: wanted,
    })
}

/// Export to a file the user picked (save dialog). The write
/// is atomic and replaces an existing file, which is what a
/// save dialog promises. Refused: a destination inside the
/// account's conversations or projects store (it would
/// corrupt the store), a directory, or a symlink.
pub fn write_export(
    account_dir: &Path,
    ids: &[String],
    format: ExportFormat,
    destination: &Path,
) -> Result<WrittenExport, String> {
    let bundle = export_conversations(account_dir, ids, format)?;
    let file_name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| "export destination has no file name".to_string())?
        .to_string();
    if destination.is_dir() || is_symlink(destination) {
        return Err(format!(
            "export destination '{}' is not a regular file path",
            destination.display()
        ));
    }
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_real = parent
        .canonicalize()
        .map_err(|e| format!("export folder '{}' is not usable: {e}", parent.display()))?;
    for store in [conversations_dir(account_dir), projects_dir(account_dir)] {
        if let Ok(store_real) = store.canonicalize() {
            if parent_real == store_real || parent_real.starts_with(&store_real) {
                return Err(
                    "export destination is inside the conversation store; pick a folder outside it"
                        .to_string(),
                );
            }
        }
    }
    atomic_write(destination, bundle.content.as_bytes(), false)?;
    Ok(WrittenExport {
        path: destination.display().to_string(),
        filename: file_name,
        format: bundle.format,
        conversation_ids: bundle.conversation_ids,
        bytes: bundle.content.len() as u64,
    })
}

// --- projects ---

fn project_path(account_dir: &Path, name: &str) -> Result<PathBuf, String> {
    validate_project_name(name)?;
    Ok(projects_dir(account_dir).join(name).join("project.json"))
}

/// Load one project: Ok(None) when absent, Err when present
/// but corrupt, symlinked, or holding a different name.
fn load_project(account_dir: &Path, name: &str) -> Result<Option<StoredProject>, String> {
    let path = project_path(account_dir, name)?;
    let dir = path.parent().expect("project path has a parent");
    if is_symlink(dir) || is_symlink(&path) {
        return Err(format!(
            "project '{name}' is a symbolic link; refusing to follow it"
        ));
    }
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read '{}': {e}", path.display())),
    };
    let project: StoredProject = serde_json::from_str(&text)
        .map_err(|e| format!("project file '{}' is corrupt: {e}", path.display()))?;
    if project.name != name {
        return Err(format!(
            "project file for '{name}' holds a different name; refusing to use it"
        ));
    }
    Ok(Some(project))
}

fn summarize_project(project: &StoredProject, convs: &[StoredConversation]) -> ProjectSummary {
    let mine: Vec<&StoredConversation> = convs
        .iter()
        .filter(|conv| conv.project.as_deref() == Some(project.name.as_str()))
        .collect();
    ProjectSummary {
        id: project.name.clone(),
        name: project.name.clone(),
        model: project.model.clone(),
        created_unix: project.created_unix,
        conversation_count: mine.len(),
        starred_count: mine.iter().filter(|conv| conv.starred).count(),
        updated_unix: mine.iter().map(|conv| conv.updated_unix).max(),
    }
}

/// All projects in the account, sorted by name, with live
/// conversation counts. Corrupt or symlinked project dirs are
/// skipped, like corrupt conversations.
pub fn list_projects(account_dir: &Path) -> Vec<ProjectSummary> {
    let dir = projects_dir(account_dir);
    if is_symlink(&dir) {
        return Vec::new();
    }
    let mut projects = Vec::new();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if validate_project_name(&name).is_err() {
                continue;
            }
            if let Ok(Some(project)) = load_project(account_dir, &name) {
                projects.push(project);
            }
        }
    }
    projects.sort_by(|a, b| a.name.cmp(&b.name));
    let convs = load_conversations(account_dir);
    projects
        .iter()
        .map(|project| summarize_project(project, &convs))
        .collect()
}

/// Create a project with an optional default model. The name
/// must already be a valid slug (see slugify_project_name);
/// a duplicate name is an error. An empty model means none.
pub fn create_project(
    account_dir: &Path,
    name: &str,
    model: Option<&str>,
) -> Result<ProjectSummary, String> {
    validate_project_name(name)?;
    let model = model.map(str::trim).filter(|m| !m.is_empty());
    if let Some(model) = model {
        if model.chars().count() > 512 || model.chars().any(|c| c.is_control()) {
            return Err(
                "project model name is too long or contains control characters".to_string(),
            );
        }
    }
    ensure_store_dir(&projects_dir(account_dir))?;
    let dir = projects_dir(account_dir).join(name);
    if is_symlink(&dir) {
        return Err(format!(
            "project '{name}' is a symbolic link; refusing to use it"
        ));
    }
    match fs::create_dir(&dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(format!("project '{name}' already exists"));
        }
        Err(e) => return Err(format!("cannot create '{}': {e}", dir.display())),
    }
    let project = StoredProject {
        name: name.to_string(),
        model: model.map(str::to_string),
        created_unix: now_unix(),
        extra: serde_json::Map::new(),
    };
    let text = match serde_json::to_string_pretty(&project) {
        Ok(text) => text,
        Err(e) => {
            let _ = fs::remove_dir_all(&dir);
            return Err(format!("cannot render project JSON: {e}"));
        }
    };
    // A failed write must not leave a half-created project.
    if let Err(e) = atomic_write(&dir.join("project.json"), text.as_bytes(), true) {
        let _ = fs::remove_dir_all(&dir);
        return Err(e);
    }
    Ok(summarize_project(
        &project,
        &load_conversations(account_dir),
    ))
}

/// Open one project: its summary, default model, and a page
/// of its conversations (newest first). Unknown name is an
/// error, so the UI never scopes chats to a phantom project.
pub fn open_project(
    account_dir: &Path,
    name: &str,
    offset: usize,
    limit: usize,
) -> Result<ProjectScope, String> {
    validate_project_name(name)?;
    let project =
        load_project(account_dir, name)?.ok_or_else(|| format!("project '{name}' not found"))?;
    let convs = load_conversations(account_dir);
    let summary = summarize_project(&project, &convs);
    let mine: Vec<StoredConversation> = convs
        .into_iter()
        .filter(|conv| conv.project.as_deref() == Some(name))
        .collect();
    Ok(ProjectScope {
        default_model: project.model.clone(),
        project: summary,
        conversations: page_of(mine, offset, limit),
    })
}

/// Delete a project, keeping its conversations unassigned or
/// deleting them too, as `mode` says. Conversations are
/// handled first and the project dir last, so a failure in
/// the middle leaves the project in place and the operation
/// can be retried. Orphan conversations naming a missing
/// project are handled the same way, with deleted=false.
pub fn delete_project(
    account_dir: &Path,
    name: &str,
    mode: ProjectDeleteMode,
) -> Result<DeleteProjectResult, String> {
    validate_project_name(name)?;
    let dir = projects_dir(account_dir).join(name);
    if is_symlink(&dir) {
        return Err(format!(
            "project '{name}' is a symbolic link; refusing to delete through it"
        ));
    }
    let mine: Vec<StoredConversation> = load_conversations(account_dir)
        .into_iter()
        .filter(|conv| conv.project.as_deref() == Some(name))
        .collect();
    let mut kept = 0;
    let mut deleted_convs = 0;
    match mode {
        ProjectDeleteMode::KeepConversations => {
            for conv in &mine {
                update_conversation(account_dir, &conv.id, false, |stored| {
                    stored.project = None;
                    Ok(())
                })?;
                kept += 1;
            }
        }
        ProjectDeleteMode::DeleteConversations => {
            ensure_store_dir(&conversations_dir(account_dir))?;
            for conv in &mine {
                let path = conversation_path(account_dir, &conv.id)?;
                let _lock = acquire_lock(&lock_path_for(&path))?;
                match fs::remove_file(&path) {
                    Ok(()) => deleted_convs += 1,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(format!("cannot delete '{}': {e}", path.display()));
                    }
                }
            }
        }
    }
    let deleted = match fs::remove_dir_all(&dir) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(format!("cannot delete '{}': {e}", dir.display())),
    };
    Ok(DeleteProjectResult {
        name: name.to_string(),
        deleted,
        conversations_kept: kept,
        conversations_deleted: deleted_convs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Throwaway account dir under the system temp dir; the
    /// GUI crate has no tempfile dependency. Removed on drop.
    struct TempAccount(PathBuf);

    impl TempAccount {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("falcon-library-test-{}", unique_suffix()));
            fs::create_dir_all(dir.join("conversations")).unwrap();
            fs::create_dir_all(dir.join("projects")).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn seed(&self, value: serde_json::Value) {
            let id = value["id"].as_str().unwrap().to_string();
            fs::write(
                self.0.join("conversations").join(format!("{id}.json")),
                serde_json::to_string_pretty(&value).unwrap(),
            )
            .unwrap();
        }

        fn seed_basic(&self) {
            self.seed(serde_json::json!({
                "id": "aaaa1111",
                "title": "Rust borrow questions",
                "model": "qwen",
                "project": "alpha",
                "created_unix": 100,
                "updated_unix": 300,
                "starred": true,
                "tags": ["Rust"],
                "messages": [
                    {"role": "user", "content": "how do I borrow a value?"},
                    {"role": "assistant", "content": "use a reference", "incomplete": true}
                ],
                "future_field": {"kept": true}
            }));
            self.seed(serde_json::json!({
                "id": "bbbb2222",
                "title": "Pasta night",
                "model": "llama",
                "created_unix": 100,
                "updated_unix": 200,
                "messages": [
                    {"role": "user", "content": "pasta recipe please"}
                ]
            }));
            self.seed(serde_json::json!({
                "id": "cccc3333",
                "title": "Rust async",
                "model": "qwen",
                "project": "alpha",
                "created_unix": 100,
                "updated_unix": 100,
                "tags": ["async"],
                "messages": []
            }));
        }
    }

    impl Drop for TempAccount {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn search_filters_and_pagination() {
        let account = TempAccount::new();
        account.seed_basic();
        // Newest first, real totals.
        let page = list_conversations(account.path(), &ConversationQuery::default()).unwrap();
        assert_eq!(page.total, 3);
        assert_eq!(page.conversations[0].id, "aaaa1111");
        assert_eq!(page.conversations[0].message_count, 2);
        assert_eq!(page.conversations[0].preview, "use a reference");
        assert!(!page.has_more);
        // Body term, case-insensitive, multi-term narrowing.
        assert_eq!(
            search_conversations(account.path(), "BORROW", 0, 10)
                .unwrap()
                .total,
            1
        );
        assert_eq!(
            search_conversations(account.path(), "rust borrow", 0, 10)
                .unwrap()
                .total,
            1
        );
        assert!(search_conversations(account.path(), "rust pasta", 0, 10)
            .unwrap()
            .conversations
            .is_empty());
        // Filters compose.
        let query = ConversationQuery {
            project: Some("alpha".to_string()),
            starred_only: true,
            ..ConversationQuery::default()
        };
        let page = list_conversations(account.path(), &query).unwrap();
        assert_eq!(page.total, 1);
        assert_eq!(page.conversations[0].id, "aaaa1111");
        let query = ConversationQuery {
            tag: Some("#rust".to_string()),
            ..ConversationQuery::default()
        };
        assert_eq!(list_conversations(account.path(), &query).unwrap().total, 1);
        let query = ConversationQuery {
            unassigned_only: true,
            ..ConversationQuery::default()
        };
        let page = list_conversations(account.path(), &query).unwrap();
        assert_eq!(page.total, 1);
        assert_eq!(page.conversations[0].id, "bbbb2222");
        // Pagination walks the whole list exactly once.
        let first = list_conversations(
            account.path(),
            &ConversationQuery {
                offset: 0,
                limit: 2,
                ..ConversationQuery::default()
            },
        )
        .unwrap();
        assert_eq!(first.conversations.len(), 2);
        assert!(first.has_more);
        let second = list_conversations(
            account.path(),
            &ConversationQuery {
                offset: 2,
                limit: 2,
                ..ConversationQuery::default()
            },
        )
        .unwrap();
        assert_eq!(second.conversations.len(), 1);
        assert!(!second.has_more);
        assert_eq!(second.total, 3);
        // Limit 0 means the default, huge limits clamp.
        let page = list_conversations(
            account.path(),
            &ConversationQuery {
                limit: 0,
                ..ConversationQuery::default()
            },
        )
        .unwrap();
        assert_eq!(page.limit, DEFAULT_PAGE_LIMIT);
        let page = list_conversations(
            account.path(),
            &ConversationQuery {
                limit: 9999,
                ..ConversationQuery::default()
            },
        )
        .unwrap();
        assert_eq!(page.limit, MAX_PAGE_LIMIT);
        // Contradictory scope is an error.
        let query = ConversationQuery {
            project: Some("alpha".to_string()),
            unassigned_only: true,
            ..ConversationQuery::default()
        };
        assert!(list_conversations(account.path(), &query).is_err());
    }

    #[test]
    fn star_tags_and_move_persist_and_preserve_unknown_fields() {
        let account = TempAccount::new();
        account.seed_basic();
        create_project(account.path(), "alpha", Some("qwen")).unwrap();
        let summary = toggle_conversation_starred(account.path(), "bbbb2222").unwrap();
        assert!(summary.starred);
        let summary = set_conversation_starred(account.path(), "bbbb2222", false).unwrap();
        assert!(!summary.starred);
        let summary = set_conversation_tags(
            account.path(),
            "aaaa1111",
            &[
                " Rust ".to_string(),
                "#rust".to_string(),
                "borrow".to_string(),
            ],
        )
        .unwrap();
        assert_eq!(summary.tags, vec!["Rust", "borrow"]);
        let summary = add_conversation_tag(account.path(), "aaaa1111", "async").unwrap();
        assert_eq!(summary.tags.len(), 3);
        let summary = remove_conversation_tag(account.path(), "aaaa1111", "#Async").unwrap();
        assert_eq!(summary.tags.len(), 2);
        // Unknown fields and the incomplete mark survive edits.
        let raw =
            fs::read_to_string(account.path().join("conversations").join("aaaa1111.json")).unwrap();
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(value["future_field"]["kept"], true);
        assert_eq!(value["messages"][1]["incomplete"], true);
        assert_eq!(value["project"], "alpha");
        // Move in and out; unknown project is refused.
        let summary =
            move_conversation_to_project(account.path(), "bbbb2222", Some("alpha")).unwrap();
        assert_eq!(summary.project.as_deref(), Some("alpha"));
        assert!(move_conversation_to_project(account.path(), "bbbb2222", Some("ghost")).is_err());
        let summary = move_conversation_to_project(account.path(), "bbbb2222", None).unwrap();
        assert!(summary.project.is_none());
        // Unknown conversation and bad tags are errors.
        assert!(set_conversation_starred(account.path(), "dddd4444", true).is_err());
        let many: Vec<String> = (0..=MAX_TAGS).map(|n| format!("t{n}")).collect();
        assert!(set_conversation_tags(account.path(), "aaaa1111", &many).is_err());
        // No temp or lock files left behind.
        let leftovers: Vec<String> = fs::read_dir(account.path().join("conversations"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-") || name.ends_with(".lock"))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    }

    #[test]
    fn export_markdown_and_json_single_and_many() {
        let account = TempAccount::new();
        account.seed_basic();
        let bundle = export_conversations(
            account.path(),
            &["aaaa1111".to_string()],
            ExportFormat::Markdown,
        )
        .unwrap();
        assert_eq!(bundle.filename, "rust-borrow-questions-aaaa1111.md");
        assert!(bundle.content.starts_with("# Rust borrow questions\n"));
        assert!(bundle.content.contains("- project: alpha\n"));
        assert!(bundle.content.contains("- tags: Rust\n"));
        assert!(bundle.content.contains("- starred: yes\n"));
        assert!(bundle
            .content
            .contains("## user\n\nhow do I borrow a value?\n"));
        assert!(bundle.content.contains("> incomplete reply\n"));
        let bundle = export_conversations(
            account.path(),
            &[
                "aaaa1111".to_string(),
                "bbbb2222".to_string(),
                "aaaa1111".to_string(),
            ],
            ExportFormat::Json,
        )
        .unwrap();
        assert_eq!(bundle.filename, "falcon-conversations-2.json");
        assert_eq!(bundle.conversation_ids.len(), 2);
        let value: serde_json::Value = serde_json::from_str(&bundle.content).unwrap();
        assert_eq!(value.as_array().unwrap().len(), 2);
        assert_eq!(value[0]["id"], "aaaa1111");
        let bundle = export_conversations(
            account.path(),
            &["bbbb2222".to_string()],
            ExportFormat::Json,
        )
        .unwrap();
        let value: serde_json::Value = serde_json::from_str(&bundle.content).unwrap();
        assert_eq!(value["id"], "bbbb2222");
        // All-or-nothing: one bad id fails the export.
        assert!(export_conversations(account.path(), &[], ExportFormat::Json).is_err());
        assert!(export_conversations(
            account.path(),
            &["aaaa1111".to_string(), "dddd4444".to_string()],
            ExportFormat::Markdown,
        )
        .is_err());
    }

    #[test]
    fn write_export_writes_outside_the_store_only() {
        let account = TempAccount::new();
        account.seed_basic();
        let outside = account.path().join("picked.md");
        let written = write_export(
            account.path(),
            &["aaaa1111".to_string()],
            ExportFormat::Markdown,
            &outside,
        )
        .unwrap();
        assert_eq!(written.filename, "picked.md");
        assert!(written.bytes > 0);
        assert!(fs::read_to_string(&outside)
            .unwrap()
            .starts_with("# Rust borrow questions"));
        // Inside the store is refused, so an export can never
        // overwrite a conversation file.
        let inside = account.path().join("conversations").join("aaaa1111.json");
        assert!(write_export(
            account.path(),
            &["aaaa1111".to_string()],
            ExportFormat::Json,
            &inside,
        )
        .is_err());
        assert!(load_one(account.path(), "aaaa1111").is_ok());
    }

    #[test]
    fn project_create_open_and_list() {
        let account = TempAccount::new();
        account.seed_basic();
        assert_eq!(
            slugify_project_name("My Project!").as_deref(),
            Some("my-project")
        );
        assert_eq!(slugify_project_name("!!!"), None);
        let created = create_project(account.path(), "alpha", Some(" qwen ")).unwrap();
        assert_eq!(created.id, "alpha");
        assert_eq!(created.model.as_deref(), Some("qwen"));
        assert_eq!(created.conversation_count, 2);
        assert_eq!(created.starred_count, 1);
        assert_eq!(created.updated_unix, Some(300));
        assert!(create_project(account.path(), "alpha", None).is_err());
        assert!(create_project(account.path(), "Bad Name", None).is_err());
        let plain = create_project(account.path(), "plain", Some("  ")).unwrap();
        assert!(plain.model.is_none());
        assert_eq!(plain.conversation_count, 0);
        assert_eq!(plain.updated_unix, None);
        let listed = list_projects(account.path());
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "alpha");
        // Open scope: default model plus paged conversations.
        let scope = open_project(account.path(), "alpha", 0, 1).unwrap();
        assert_eq!(scope.default_model.as_deref(), Some("qwen"));
        assert_eq!(scope.conversations.total, 2);
        assert_eq!(scope.conversations.conversations.len(), 1);
        assert!(scope.conversations.has_more);
        assert!(open_project(account.path(), "ghost", 0, 10).is_err());
        // project.json keeps the shared store shape.
        let raw = fs::read_to_string(
            account
                .path()
                .join("projects")
                .join("alpha")
                .join("project.json"),
        )
        .unwrap();
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(value["name"], "alpha");
        assert_eq!(value["model"], "qwen");
        assert!(value["created_unix"].is_number());
    }

    #[test]
    fn delete_project_keep_and_delete_modes() {
        let account = TempAccount::new();
        account.seed_basic();
        create_project(account.path(), "alpha", None).unwrap();
        let result = delete_project(
            account.path(),
            "alpha",
            ProjectDeleteMode::KeepConversations,
        )
        .unwrap();
        assert!(result.deleted);
        assert_eq!(result.conversations_kept, 2);
        assert_eq!(result.conversations_deleted, 0);
        assert!(list_projects(account.path()).is_empty());
        // Kept conversations survive, unassigned, order kept.
        let page = list_conversations(account.path(), &ConversationQuery::default()).unwrap();
        assert_eq!(page.total, 3);
        assert!(page.conversations.iter().all(|c| c.project.is_none()));
        assert_eq!(page.conversations[0].updated_unix, 300);
        // Delete mode removes the scoped conversations only.
        create_project(account.path(), "beta", None).unwrap();
        move_conversation_to_project(account.path(), "aaaa1111", Some("beta")).unwrap();
        let result = delete_project(
            account.path(),
            "beta",
            ProjectDeleteMode::DeleteConversations,
        )
        .unwrap();
        assert!(result.deleted);
        assert_eq!(result.conversations_deleted, 1);
        let page = list_conversations(account.path(), &ConversationQuery::default()).unwrap();
        assert_eq!(page.total, 2);
        assert!(page.conversations.iter().all(|c| c.id != "aaaa1111"));
        // Missing project with orphans: cleaned, deleted=false.
        account.seed(serde_json::json!({
            "id": "eeee5555",
            "title": "orphan",
            "model": "qwen",
            "project": "ghost",
            "created_unix": 100,
            "updated_unix": 400,
            "messages": []
        }));
        let result = delete_project(
            account.path(),
            "ghost",
            ProjectDeleteMode::KeepConversations,
        )
        .unwrap();
        assert!(!result.deleted);
        assert_eq!(result.conversations_kept, 1);
        assert!(load_one(account.path(), "eeee5555")
            .unwrap()
            .project
            .is_none());
    }

    #[test]
    fn traversal_and_bad_files_are_refused_or_skipped() {
        let account = TempAccount::new();
        account.seed_basic();
        for bad in ["../registry", "a/b", "", "..", "a b"] {
            assert!(
                set_conversation_starred(account.path(), bad, true).is_err(),
                "{bad}"
            );
            assert!(
                export_conversations(account.path(), &[bad.to_string()], ExportFormat::Json)
                    .is_err()
            );
        }
        for bad in ["../x", "a/b", "", "UPPER", "has space", ".."] {
            assert!(create_project(account.path(), bad, None).is_err(), "{bad}");
            assert!(
                delete_project(account.path(), bad, ProjectDeleteMode::KeepConversations).is_err()
            );
        }
        // Corrupt file and id mismatch are skipped by listing.
        fs::write(
            account.path().join("conversations").join("bad.json"),
            "{not json",
        )
        .unwrap();
        account.seed(serde_json::json!({
            "id": "ffff6666",
            "title": "mismatch",
            "model": "qwen",
            "messages": []
        }));
        fs::rename(
            account.path().join("conversations").join("ffff6666.json"),
            account.path().join("conversations").join("gggg7777.json"),
        )
        .unwrap();
        let page = list_conversations(account.path(), &ConversationQuery::default()).unwrap();
        assert_eq!(page.total, 3);
        assert!(set_conversation_starred(account.path(), "gggg7777", true).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_conversation_is_not_followed() {
        let account = TempAccount::new();
        account.seed_basic();
        let outside = account.path().join("outside.json");
        fs::write(
            &outside,
            serde_json::to_string(&serde_json::json!({
                "id": "hhhh8888",
                "title": "outside",
                "model": "qwen",
                "messages": []
            }))
            .unwrap(),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            &outside,
            account.path().join("conversations").join("hhhh8888.json"),
        )
        .unwrap();
        let page = list_conversations(account.path(), &ConversationQuery::default()).unwrap();
        assert_eq!(page.total, 3);
        assert!(set_conversation_starred(account.path(), "hhhh8888", true).is_err());
    }

    #[test]
    fn accounts_are_isolated_by_directory() {
        let alice = TempAccount::new();
        let bob = TempAccount::new();
        alice.seed_basic();
        let page = list_conversations(bob.path(), &ConversationQuery::default()).unwrap();
        assert_eq!(page.total, 0);
        assert!(set_conversation_starred(bob.path(), "aaaa1111", true).is_err());
        assert!(list_projects(bob.path()).is_empty());
    }

    #[test]
    fn payload_shapes_serialize_as_documented() {
        let account = TempAccount::new();
        account.seed_basic();
        create_project(account.path(), "alpha", Some("qwen")).unwrap();
        let page = list_conversations(account.path(), &ConversationQuery::default()).unwrap();
        let value = serde_json::to_value(&page).unwrap();
        assert_eq!(value["total"].as_u64(), Some(3));
        assert_eq!(value["conversations"][0]["project"], "alpha");
        assert_eq!(value["conversations"][0]["tags"][0], "Rust");
        assert_eq!(value["has_more"], false);
        let scope = open_project(account.path(), "alpha", 0, 10).unwrap();
        let value = serde_json::to_value(&scope).unwrap();
        assert_eq!(value["project"]["conversation_count"].as_u64(), Some(2));
        assert_eq!(value["default_model"], "qwen");
        // Frontend enum spellings round-trip.
        let mode: ProjectDeleteMode = serde_json::from_str("\"keep_conversations\"").unwrap();
        assert_eq!(mode, ProjectDeleteMode::KeepConversations);
        let format: ExportFormat = serde_json::from_str("\"markdown\"").unwrap();
        assert_eq!(format, ExportFormat::Markdown);
        let query: ConversationQuery =
            serde_json::from_str("{\"query\":\"rust\",\"limit\":2}").unwrap();
        assert_eq!(query.query.as_deref(), Some("rust"));
        assert_eq!(query.limit, 2);
        assert_eq!(query.offset, 0);
    }
}
