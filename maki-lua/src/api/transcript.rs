use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use maki_agent::cancel::CancelToken;
use maki_agent::{BufferSnapshot, SpanStyle};
use maki_lua_macro::{lua_fn, lua_table};
use maki_providers::plugin::DeclAuthority;
use mlua::{Function, Lua, Result as LuaResult, Table, Value};
use tokio::time::timeout;

use crate::api::ui::buf::{buf_from_reply, parse_style};
use crate::api::util::convert::TableExt;
use crate::plugin_permissions::{Permission, PluginReach};
use crate::runtime::{
    ConfigScope, INTERRUPT_DEADLINE_MSG, plugin_loaded, run_abandonable, strip_traceback,
    warn_plugin_once,
};

const USER_PREFIX: &str = "user";
const MAKI_PREFIX: &str = "maki";
const KIND_MESSAGE: &str = "message";
const KIND_GROUP: &str = "group";
const KIND_CUSTOM: &str = "custom";
const REGISTER_VIEW: &str = "register_transcript_view";
const INVALID_VIEW_NAME_ERR: &str = "a transcript view name must be non-empty and have no `.`";
const INVALID_LAYOUT_ERR: &str = "transcript view `layout` must be a function";
const RESERVED_PLUGIN_ERR: &str =
    "a plugin named '{plugin}' cannot register transcript views: that prefix is reserved";
const DUPLICATE_VIEW_ERR: &str = "transcript view '{view}' is already registered";
const MISSING_VIEW_ERR: &str = "transcript view '{view}' is not registered";
const THREW_ERR: &str = "transcript view '{view}' failed: {error}";
const TIMED_OUT_ERR: &str = "transcript view '{view}' exceeded its deadline";
const INVALID_ITEM_ERR: &str = "transcript view '{view}' returned an invalid item: {why}";
const REDACTED_WARNING: &str = "transcript view '{view}' runs without `session_read`: its rows \
     carry kinds, tools, statuses and counts but no headers, commands, paths, diffs, or \
     instruction paths";
const GUTTER_TEXT_KEY: &str = "text";
const GUTTER_STYLE_KEY: &str = "style";
const GUTTER_SPINS_KEY: &str = "spins";
const LIST_ERR: &str = "`layout` must return a list of items";
const ITEM_TABLE_ERR: &str = "every item must be a table";
const ITEM_KIND_ERR: &str = "every item needs a `kind`";
const MESSAGE_INDEX_ERR: &str = "a message needs a numeric `index`";
const ITEM_ORDER_ERR: &str = "an item is out of order, repeats a row, or is out of bounds";
const GROUP_ID_ERR: &str = "a group needs a string `id`";
const GROUP_EMPTY_ID_ERR: &str = "a group needs a non-empty `id`";
const GROUP_BOUNDS_ERR: &str = "a group needs numeric `first` and `last`";
const GROUP_RANGE_ERR: &str = "a group range is out of bounds";
const GROUP_BODY_ERR: &str = "a group needs a Buf `body`";
const GROUP_REPEATED_ID_ERR: &str = "a group `id` is repeated";
const GUTTER_TEXT_ERR: &str = "a group `gutter` needs a string `text`";
const GUTTER_STYLE_ERR: &str = "a group `gutter` has an invalid style";
const GUTTER_TABLE_ERR: &str = "a group `gutter` must be a table";
const CUSTOM_ITEM_ERR: &str = "`custom` items are reserved and not supported yet";
const UNKNOWN_KIND_ERR: &str = "unknown item kind";
const COVERAGE_ERR: &str = "the items do not cover every received row";

pub const LAYOUT_DEADLINE: Duration = Duration::from_millis(500);

const ROW_ALWAYS_FIELDS: usize = 6;

/// The kinds a transcript row can have, as `layout` sees them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowKind {
    #[default]
    User,
    Assistant,
    Thinking,
    Tool,
    Notice,
    Error,
    Done,
    PluginItem,
}

impl RowKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Thinking => "thinking",
            Self::Tool => "tool",
            Self::Notice => "notice",
            Self::Error => "error",
            Self::Done => "done",
            Self::PluginItem => "plugin_item",
        }
    }
}

/// One message as the provider sees it: enough metadata to group and
/// summarize, never a message or tool output body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TranscriptRow {
    pub index: usize,
    pub kind: RowKind,
    pub tool: Option<Arc<str>>,
    pub status: Option<&'static str>,
    pub running: bool,
    pub failed: bool,
    pub header: Option<Arc<str>>,
    pub command: Option<Arc<str>>,
    pub annotation: Option<Arc<str>>,
    pub path: Option<Arc<str>>,
    pub diff: Option<(usize, usize)>,
    pub lines: Option<usize>,
    pub instructions: Arc<[Arc<str>]>,
    pub usage: Option<Arc<str>>,
    pub timestamp: Option<Arc<str>>,
    pub task_end: Option<&'static str>,
    pub background: bool,
    pub progress_update: bool,
}

/// Where a layout starts and what it draws against.
#[derive(Clone, Debug, Default)]
pub struct TranscriptCtx {
    pub view: Arc<str>,
    /// Absolute index of the first row passed to `layout`.
    pub start: usize,
    /// Body columns available after the gutter.
    pub width: u16,
    pub reason: &'static str,
    pub live_thinking: bool,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
    /// Group ids the reader has expanded.
    pub expanded: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptGroup {
    pub id: String,
    pub first: usize,
    pub last: usize,
    pub body: BufferSnapshot,
    pub gutter: Option<String>,
    pub gutter_style: SpanStyle,
    pub gutter_spins: bool,
    /// The group claims the streaming thought, so the host hides its own row.
    pub live: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TranscriptItem {
    Message { index: usize },
    Group(TranscriptGroup),
}

impl TranscriptItem {
    pub fn first(&self) -> usize {
        match self {
            Self::Message { index } => *index,
            Self::Group(group) => group.first,
        }
    }

    pub fn last(&self) -> usize {
        match self {
            Self::Message { index } => *index,
            Self::Group(group) => group.last,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TranscriptLayoutReply {
    Layout(Vec<TranscriptItem>),
    Declined,
    Missing,
    Invalid(String),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptViewInfo {
    pub name: Arc<str>,
    pub incremental: bool,
    pub redacted: bool,
}

#[derive(Clone, Default)]
pub struct TranscriptViewSnapshot {
    pub views: Vec<TranscriptViewInfo>,
    pub generation: u64,
}

impl TranscriptViewSnapshot {
    pub fn names(&self) -> impl Iterator<Item = &Arc<str>> {
        self.views.iter().map(|view| &view.name)
    }
}

#[derive(Clone)]
pub struct TranscriptViewReader(Arc<ArcSwap<TranscriptViewSnapshot>>);

impl TranscriptViewReader {
    pub fn empty() -> Self {
        Self(Arc::new(ArcSwap::from_pointee(
            TranscriptViewSnapshot::default(),
        )))
    }

    pub fn load(&self) -> arc_swap::Guard<Arc<TranscriptViewSnapshot>> {
        self.0.load()
    }
}

pub(crate) struct TranscriptViewWriter {
    store: Arc<ArcSwap<TranscriptViewSnapshot>>,
    generation: AtomicU64,
}

impl TranscriptViewWriter {
    pub fn new() -> (Self, TranscriptViewReader) {
        let inner = Arc::new(ArcSwap::from_pointee(TranscriptViewSnapshot::default()));
        (
            Self {
                store: Arc::clone(&inner),
                generation: AtomicU64::new(0),
            },
            TranscriptViewReader(inner),
        )
    }

    fn publish(&self, views: Vec<TranscriptViewInfo>) {
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        self.store
            .store(Arc::new(TranscriptViewSnapshot { views, generation }));
    }
}

struct TranscriptView {
    plugin: Arc<str>,
    layout: Function,
    incremental: bool,
    redacted: bool,
}

#[derive(Default)]
pub(crate) struct TranscriptViewStore(BTreeMap<Arc<str>, TranscriptView>);

fn publish(lua: &Lua) {
    let Some(store) = lua.app_data_ref::<TranscriptViewStore>() else {
        return;
    };
    let views = store
        .0
        .iter()
        .map(|(name, view)| TranscriptViewInfo {
            name: Arc::clone(name),
            incremental: view.incremental,
            redacted: view.redacted,
        })
        .collect();
    if let Some(writer) = lua.app_data_ref::<TranscriptViewWriter>() {
        writer.publish(views);
    }
}

pub(crate) fn clear_plugin_views(lua: &Lua, plugin: &str) {
    if let Some(mut store) = lua.app_data_mut::<TranscriptViewStore>() {
        store.0.retain(|_, view| view.plugin.as_ref() != plugin);
    }
    publish(lua);
}

/// The prefix a plugin's view names start with. Both `init.lua` files share
/// `user.`, built-ins ship as `maki.`, and everything else keeps its own
/// name. `user` and `maki` are refused to plugins so none can take the
/// names another plugin or the user's configs compose keys against.
fn view_prefix(plugin: &str, authority: DeclAuthority) -> Option<&str> {
    if plugin == ConfigScope::Global.label() || plugin == ConfigScope::Project.label() {
        return Some(USER_PREFIX);
    }
    if plugin == USER_PREFIX || plugin == MAKI_PREFIX {
        return None;
    }
    match authority {
        DeclAuthority::Bundled => Some(MAKI_PREFIX),
        DeclAuthority::ThirdParty | DeclAuthority::Config => Some(plugin),
    }
}

/// Registers a transcript view that decides how the chat groups rows and
/// what a collapsed group shows. The TUI keeps scrolling, search, expansion,
/// selection and streaming. A view only returns the layout.
///
/// The name is namespaced after your plugin, like `register_action`:
/// `register_transcript_view({ name = "quiet", ... })` in `init.lua` becomes
/// `"user.quiet"`, in a package `acme` it becomes `"acme.quiet"`, and a
/// built-in plugin registers under `"maki."`. Set `ui.transcript_view` to
/// the returned full name to select it. An empty value or `none` shows every
/// row.
///
/// `layout(rows, ctx)` runs without async I/O and must return within the
/// deadline. The host waits 500ms for the call and fails it when the deadline
/// passes. A long loop must yield with `maki.async.sleep(0)`. Return `nil` to
/// leave the transcript as it is, or a list of `message` and `group` items
/// that covers every row you received, in order:
///
/// ```lua
/// { kind = "message", index = 3 }
/// { kind = "group", id = "run-3", first = 3, last = 6,
///   body = maki.ui.buf({ scratch = true }):line("3 commands"),
///   gutter = { text = "●", style = "tool_success", spins = true } }
/// ```
///
/// A group hides `first..last` and shows `body`, a Buf the host snapshots
/// when `layout` returns. Named span styles follow the active theme.
/// `gutter.spins` marks a live gutter the host animates. Clicking a summary
/// expands the hidden rows, which the host renders itself. `live = true` on
/// the last group claims the streaming thought.
///
/// Each row carries `index` and `kind` (`user`, `assistant`, `thinking`,
/// `tool`, `notice`, `error`, `done`, `plugin_item`), and when the host has
/// them `tool`, `status`, `running`, `failed`, `header`, `command`,
/// `annotation`, `path`, `diff` (`added`/`removed`), `lines`, `instructions`,
/// `usage`, `timestamp`, `task_end`, `background`, and `progress_update`.
/// Rows never carry message or tool output bodies.
///
/// `ctx` carries `start` (the absolute index of `rows[1]`), `width` (body
/// columns after the gutter), `reason` (`load`, `append`, `update`, `resize`,
/// `toggle`, `select`), `live_thinking`, `session_id`, `task_id`, and
/// `ctx:is_expanded(id)`.
///
/// `incremental = true` lets the host pass only the rows after a change,
/// starting at `ctx.start`. Return items for those rows only. The host may
/// still ask for the full transcript, so handle both.
///
/// Without `session_read` the content fields (`header`, `command`, `path`,
/// `diff`, `instructions`) are withheld and the host warns once. The view
/// still works from the structural fields.
///
/// @param opts table `{ name = "quiet", layout = fn, incremental = false }`.
/// @return (string) The full name to set in `ui.transcript_view`, like `"user.quiet"`.
/// @example
/// -- One summary for each run of thinking and tool rows.
/// maki.api.register_transcript_view({
///   name = "quiet",
///   incremental = true,
///   layout = function(rows, ctx)
///     local items, run = {}, nil
///     local function flush()
///       if not run then return end
///       local body = maki.ui.buf({ scratch = true })
///       body:line(string.format("%d steps", run.count))
///       items[#items + 1] = {
///         kind = "group",
///         id = "run-" .. run.first,
///         first = run.first,
///         last = run.last,
///         body = body,
///       }
///       run = nil
///     end
///     for i = 1, #rows do
///       local row = rows[i]
///       if row.kind == "thinking" or row.kind == "tool" then
///         run = run or { first = row.index, last = row.index, count = 0 }
///         run.last = row.index
///         run.count = run.count + 1
///       else
///         flush()
///         items[#items + 1] = { kind = "message", index = row.index }
///       end
///     end
///     flush()
///     return items
///   end,
/// })
#[lua_fn]
fn register_transcript_view(
    lua: &Lua,
    #[ctx] plugin: Arc<str>,
    #[ctx] reach: PluginReach,
    #[ctx] authority: DeclAuthority,
    opts: Table,
) -> LuaResult<String> {
    let Some(prefix) = view_prefix(&plugin, authority) else {
        return Err(mlua::Error::runtime(
            RESERVED_PLUGIN_ERR.replace("{plugin}", &plugin),
        ));
    };
    let name: String = opts.get("name")?;
    if name.is_empty() || name.contains('.') {
        return Err(mlua::Error::runtime(INVALID_VIEW_NAME_ERR));
    }
    let layout: Function = opts
        .get("layout")
        .map_err(|_| mlua::Error::runtime(INVALID_LAYOUT_ERR))?;
    let incremental = opts.opt_bool("incremental").unwrap_or(false);
    let full = Arc::<str>::from(format!("{prefix}.{name}"));
    let redacted = !reach.is_allowed(Permission::SessionRead);
    if !plugin_loaded(lua, &plugin) {
        tracing::debug!(view = %full, plugin = %plugin, "transcript view dropped: plugin unloaded");
        return Ok(full.to_string());
    }
    {
        let Some(mut store) = lua.app_data_mut::<TranscriptViewStore>() else {
            return Err(mlua::Error::runtime(
                MISSING_VIEW_ERR.replace("{view}", &full),
            ));
        };
        if store.0.contains_key(&full) {
            return Err(mlua::Error::runtime(
                DUPLICATE_VIEW_ERR.replace("{view}", &full),
            ));
        }
        store.0.insert(
            Arc::clone(&full),
            TranscriptView {
                plugin: Arc::clone(&plugin),
                layout,
                incremental,
                redacted,
            },
        );
    }
    if redacted {
        warn_plugin_once(lua, &plugin, REGISTER_VIEW, || {
            REDACTED_WARNING.replace("{view}", &full)
        });
    }
    publish(lua);
    Ok(full.to_string())
}

fn row_field_count(row: &TranscriptRow, redacted: bool) -> usize {
    let mut fields = usize::from(row.tool.is_some())
        + usize::from(row.status.is_some())
        + usize::from(row.annotation.is_some())
        + usize::from(row.lines.is_some())
        + usize::from(row.usage.is_some())
        + usize::from(row.timestamp.is_some())
        + usize::from(row.task_end.is_some())
        + ROW_ALWAYS_FIELDS;
    if !redacted {
        fields += usize::from(row.header.is_some())
            + usize::from(row.command.is_some())
            + usize::from(row.path.is_some())
            + usize::from(row.diff.is_some())
            + usize::from(!row.instructions.is_empty());
    }
    fields
}

fn row_to_lua(lua: &Lua, row: &TranscriptRow, redacted: bool) -> LuaResult<Table> {
    let t = lua.create_table_with_capacity(row_field_count(row, redacted), 0)?;
    t.set("index", row.index)?;
    t.set("kind", row.kind.as_str())?;
    if let Some(tool) = &row.tool {
        t.set("tool", &**tool)?;
    }
    if let Some(status) = row.status {
        t.set("status", status)?;
    }
    t.set("running", row.running)?;
    t.set("failed", row.failed)?;
    if !redacted {
        if let Some(header) = &row.header {
            t.set("header", &**header)?;
        }
        if let Some(command) = &row.command {
            t.set("command", &**command)?;
        }
        if let Some(path) = &row.path {
            t.set("path", &**path)?;
        }
        if let Some((added, removed)) = row.diff {
            let diff = lua.create_table()?;
            diff.set("added", added)?;
            diff.set("removed", removed)?;
            t.set("diff", diff)?;
        }
        if !row.instructions.is_empty() {
            let paths = lua.create_table_with_capacity(row.instructions.len(), 0)?;
            for (i, path) in row.instructions.iter().enumerate() {
                paths.raw_set(i + 1, &**path)?;
            }
            t.set("instructions", paths)?;
        }
    }
    if let Some(annotation) = &row.annotation {
        t.set("annotation", &**annotation)?;
    }
    if let Some(lines) = row.lines {
        t.set("lines", lines)?;
    }
    if let Some(usage) = &row.usage {
        t.set("usage", &**usage)?;
    }
    if let Some(timestamp) = &row.timestamp {
        t.set("timestamp", &**timestamp)?;
    }
    if let Some(task_end) = row.task_end {
        t.set("task_end", task_end)?;
    }
    t.set("background", row.background)?;
    t.set("progress_update", row.progress_update)?;
    Ok(t)
}

/// `rows` is a lazy table whose `__index` materializes one row and caches it
/// in the proxy: repeated reads in one layout call reuse the same table, while
/// a provider reading only the tail never pays for the rest.
fn rows_table(lua: &Lua, rows: Arc<Vec<TranscriptRow>>, redacted: bool) -> LuaResult<Table> {
    let table = lua.create_table()?;
    let len = rows.len();
    let index = lua.create_function(move |lua, (t, key): (Table, Value)| {
        let Value::Integer(key) = key else {
            return Ok(Value::Nil);
        };
        let Ok(one_based) = usize::try_from(key) else {
            return Ok(Value::Nil);
        };
        let Some(row) = one_based.checked_sub(1).and_then(|i| rows.get(i)) else {
            return Ok(Value::Nil);
        };
        let materialized = row_to_lua(lua, row, redacted)?;
        t.raw_set(key, &materialized)?;
        Ok(Value::Table(materialized))
    })?;
    let meta = lua.create_table()?;
    meta.set("__index", index)?;
    meta.set("__len", lua.create_function(move |_, _: Table| Ok(len))?)?;
    table.set_metatable(Some(meta))?;
    Ok(table)
}

fn ctx_table(lua: &Lua, ctx: &TranscriptCtx) -> LuaResult<Table> {
    let t = lua.create_table()?;
    t.set("start", ctx.start)?;
    t.set("width", ctx.width)?;
    t.set("reason", ctx.reason)?;
    t.set("live_thinking", ctx.live_thinking)?;
    if let Some(session) = &ctx.session_id {
        t.set("session_id", session.as_str())?;
    }
    if let Some(task) = &ctx.task_id {
        t.set("task_id", task.as_str())?;
    }
    let expanded: HashSet<String> = ctx.expanded.iter().cloned().collect();
    t.set(
        "is_expanded",
        lua.create_function(move |_, args: mlua::Variadic<Value>| {
            let id = args.last().and_then(|value| match value {
                Value::String(text) => text.to_str().ok(),
                _ => None,
            });
            Ok(id.is_some_and(|id| expanded.contains(&*id)))
        })?,
    )?;
    Ok(t)
}

fn group_from_lua(
    table: &Table,
    view: &str,
    start: usize,
    end: usize,
) -> Result<TranscriptGroup, String> {
    let Ok(id) = table.get::<String>("id") else {
        return Err(invalid_item(view, GROUP_ID_ERR));
    };
    if id.is_empty() {
        return Err(invalid_item(view, GROUP_EMPTY_ID_ERR));
    }
    let (Ok(first), Ok(last)) = (table.get::<usize>("first"), table.get::<usize>("last")) else {
        return Err(invalid_item(view, GROUP_BOUNDS_ERR));
    };
    if first < start || last < first || last >= end {
        return Err(invalid_item(view, GROUP_RANGE_ERR));
    }
    if first != start {
        return Err(invalid_item(view, ITEM_ORDER_ERR));
    }
    let Ok(body) = table.get::<Value>("body") else {
        return Err(invalid_item(view, GROUP_BODY_ERR));
    };
    let Some(buf) = buf_from_reply(&body) else {
        return Err(invalid_item(view, GROUP_BODY_ERR));
    };
    let gutter = match table.opt::<Table>("gutter") {
        Ok(None) => None,
        Ok(Some(gutter)) => {
            let Ok(text) = gutter.get::<String>(GUTTER_TEXT_KEY) else {
                return Err(invalid_item(view, GUTTER_TEXT_ERR));
            };
            let style = match gutter.opt::<Value>(GUTTER_STYLE_KEY) {
                Ok(Some(style)) => match parse_style(&style) {
                    Ok(style) => style,
                    Err(_) => return Err(invalid_item(view, GUTTER_STYLE_ERR)),
                },
                Ok(None) => SpanStyle::Default,
                Err(_) => return Err(invalid_item(view, GUTTER_STYLE_ERR)),
            };
            Some((
                text,
                style,
                gutter.opt_bool(GUTTER_SPINS_KEY).unwrap_or(false),
            ))
        }
        Err(_) => return Err(invalid_item(view, GUTTER_TABLE_ERR)),
    };
    let (gutter, gutter_style, gutter_spins) = gutter
        .map_or((None, SpanStyle::Default, false), |(text, style, spins)| {
            (Some(text), style, spins)
        });
    Ok(TranscriptGroup {
        id,
        first,
        last,
        body: buf.take(),
        gutter,
        gutter_style,
        gutter_spins,
        live: table.opt_bool("live").unwrap_or(false),
    })
}

fn invalid_item(view: &str, why: &str) -> String {
    INVALID_ITEM_ERR
        .replace("{view}", view)
        .replace("{why}", why)
}

/// Parses the list `layout` returned and checks it covers exactly
/// `start..end`, in order, without overlaps.
fn items_from_lua(
    value: Value,
    view: &str,
    start: usize,
    end: usize,
) -> Result<Vec<TranscriptItem>, String> {
    let Value::Table(items) = value else {
        return Err(invalid_item(view, LIST_ERR));
    };
    let mut out = Vec::new();
    let mut ids = HashSet::new();
    let mut expected = start;
    for i in 1..=items.raw_len() {
        let Ok(item) = items.raw_get::<Table>(i) else {
            return Err(invalid_item(view, ITEM_TABLE_ERR));
        };
        let Ok(kind) = item.get::<String>("kind") else {
            return Err(invalid_item(view, ITEM_KIND_ERR));
        };
        let parsed = match kind.as_str() {
            KIND_MESSAGE => {
                let Ok(index) = item.get::<usize>("index") else {
                    return Err(invalid_item(view, MESSAGE_INDEX_ERR));
                };
                if index != expected || index >= end {
                    return Err(invalid_item(view, ITEM_ORDER_ERR));
                }
                TranscriptItem::Message { index }
            }
            KIND_GROUP => {
                let group = group_from_lua(&item, view, expected, end)?;
                if !ids.insert(group.id.clone()) {
                    return Err(invalid_item(view, GROUP_REPEATED_ID_ERR));
                }
                expected = group.last;
                TranscriptItem::Group(group)
            }
            KIND_CUSTOM => return Err(invalid_item(view, CUSTOM_ITEM_ERR)),
            _ => return Err(invalid_item(view, UNKNOWN_KIND_ERR)),
        };
        expected += 1;
        out.push(parsed);
    }
    if expected != end {
        return Err(invalid_item(view, COVERAGE_ERR));
    }
    Ok(out)
}

/// Runs a view's `layout` for the rows the UI sent. The reply is all or
/// nothing: a throw, a timeout, a decline, or an invalid list never leaves a
/// partial transcript.
pub(crate) async fn layout(
    lua: &Lua,
    ctx: TranscriptCtx,
    rows: Arc<Vec<TranscriptRow>>,
) -> TranscriptLayoutReply {
    let view = ctx.view.clone();
    let Some((function, redacted)) = lua.app_data_ref::<TranscriptViewStore>().and_then(|store| {
        store
            .0
            .get(view.as_ref())
            .map(|entry| (entry.layout.clone(), entry.redacted))
    }) else {
        let msg = MISSING_VIEW_ERR.replace("{view}", &view);
        tracing::warn!(view = view.as_ref(), "{msg}");
        return TranscriptLayoutReply::Missing;
    };
    let start = ctx.start;
    let end = start + rows.len();
    let rows_value = match rows_table(lua, rows, redacted) {
        Ok(table) => Value::Table(table),
        Err(e) => {
            return TranscriptLayoutReply::Failed(
                THREW_ERR
                    .replace("{view}", &view)
                    .replace("{error}", &e.to_string()),
            );
        }
    };
    let ctx_value = match ctx_table(lua, &ctx) {
        Ok(table) => Value::Table(table),
        Err(e) => {
            return TranscriptLayoutReply::Failed(
                THREW_ERR
                    .replace("{view}", &view)
                    .replace("{error}", &e.to_string()),
            );
        }
    };
    let call = function.call_async::<Value>((rows_value, ctx_value));
    let answer = timeout(LAYOUT_DEADLINE, call).await;
    let returned = match answer {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => {
            let error = strip_traceback(&e);
            if error.contains(INTERRUPT_DEADLINE_MSG) {
                tracing::warn!(view = view.as_ref(), "transcript view timed out");
                return TranscriptLayoutReply::Failed(TIMED_OUT_ERR.replace("{view}", &view));
            }
            tracing::warn!(view = view.as_ref(), error = %error, "transcript view failed");
            return TranscriptLayoutReply::Failed(
                THREW_ERR
                    .replace("{view}", &view)
                    .replace("{error}", &error),
            );
        }
        Err(_) => {
            tracing::warn!(view = view.as_ref(), "transcript view timed out");
            return TranscriptLayoutReply::Failed(TIMED_OUT_ERR.replace("{view}", &view));
        }
    };
    if returned.is_nil() {
        return TranscriptLayoutReply::Declined;
    }
    match items_from_lua(returned, &view, start, end) {
        Ok(items) => TranscriptLayoutReply::Layout(items),
        Err(why) => {
            tracing::warn!(
                view = view.as_ref(),
                why,
                "transcript view returned an invalid layout"
            );
            TranscriptLayoutReply::Invalid(why)
        }
    }
}

/// Runs a view in a task of its own so `maki.ui.buf` works inside `layout`
/// and the buf store is swept when the call ends. The task carries the layout
/// deadline, so the watchdog can interrupt a provider that never yields and
/// abandonment handles one parked in an await.
pub(crate) async fn run_layout(
    lua: &Lua,
    ctx: TranscriptCtx,
    rows: Arc<Vec<TranscriptRow>>,
) -> TranscriptLayoutReply {
    let view = Arc::clone(&ctx.view);
    let deadline = Some(Instant::now() + LAYOUT_DEADLINE);
    match run_abandonable(lua, CancelToken::none(), deadline, layout(lua, ctx, rows)).await {
        Ok(reply) => reply,
        Err(_) => {
            tracing::warn!(view = view.as_ref(), "transcript view timed out");
            TranscriptLayoutReply::Failed(TIMED_OUT_ERR.replace("{view}", &view))
        }
    }
}

lua_table! {
    extend "maki.api" => pub(crate) fn add_transcript_methods(plugin: Arc<str>, reach: PluginReach, authority: DeclAuthority), DOCS [
        register_transcript_view(plugin, reach, authority),
    ]
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use maki_agent::tools::ToolRegistry;
    use test_case::test_case;
    use tokio::time::Instant;

    use super::*;
    use crate::PluginHost;
    use crate::api::util::command::UiAction;
    use crate::plugin_permissions::PluginPermissions;
    use crate::runtime::ConfigScope;
    use crate::test_support::{
        BundledLoad, fire_autocmd, load_source_as_bundled, wait_next, wait_reply,
    };

    const VIEW: &str = "quiet";
    const PACKAGE: &str = "acme";
    const INVALID_NAME: &str = "";
    const DOTTED_NAME: &str = "a.b";
    const RAISED: &str = "boom";
    const UPDATE_REASON: &str = "update";
    const SESSION_ID: &str = "session-1";
    const TASK_ID: &str = "task-1";
    const EXPANDED_ID: &str = "run-3";
    const WIDTH: u16 = 80;
    const REASON: &str = "load";
    const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
    const NO_REPLY: &str = "the transcript layout request never answered";
    const CONTENT_FIELDS: [&str; 5] = ["header", "command", "path", "diff", "instructions"];
    const SPIN_VIEW_PLUGIN: &str = "spinview";
    const SPIN_VIEW: &str = "spinview.spin";
    const SAFE_VIEW: &str = "spinview.safe";
    const SPIN_STARTED: &str = "spin started";
    const PROBE_DONE: &str = "probe done";
    const SPINNING_SOURCE: &str = r#"
maki.api.register_transcript_view({
  name = "spin",
  layout = function(rows, ctx)
    local body = maki.ui.buf({ scratch = true })
    body:line("stale")
    maki.ui.flash("spin started")
    while true do end
  end,
})
maki.api.register_transcript_view({
  name = "safe",
  layout = function(rows, ctx)
    local body = maki.ui.buf({ scratch = true })
    body:line("ok")
    return { { kind = "group", id = "safe", first = rows[1].index, last = rows[1].index, body = body } }
  end,
})
maki.api.create_autocmd("Probe", { callback = function()
  maki.ui.flash("probe done")
end })
"#;

    fn new_host() -> PluginHost {
        PluginHost::new(Arc::new(ToolRegistry::new())).unwrap()
    }

    fn full_view() -> String {
        format!("{PACKAGE}.{VIEW}")
    }

    fn register(name: &str) -> String {
        format!(
            "maki.api.register_transcript_view({{ name = '{name}', layout = function(rows, ctx) return nil end }})\n"
        )
    }

    fn names(host: &PluginHost) -> Vec<String> {
        host.transcript_view_reader()
            .load()
            .names()
            .map(ToString::to_string)
            .collect()
    }

    fn row(index: usize, kind: RowKind) -> TranscriptRow {
        TranscriptRow {
            index,
            kind,
            ..TranscriptRow::default()
        }
    }

    fn ctx_for(view: &str, start: usize) -> TranscriptCtx {
        TranscriptCtx {
            view: Arc::from(view),
            start,
            width: WIDTH,
            reason: REASON,
            ..Default::default()
        }
    }

    fn layout_rows(
        host: &PluginHost,
        ctx: TranscriptCtx,
        rows: Vec<TranscriptRow>,
    ) -> TranscriptLayoutReply {
        let rx = host
            .event_handle()
            .request_transcript_layout(ctx, Arc::new(rows));
        wait_reply(rx, REQUEST_TIMEOUT).expect(NO_REPLY)
    }

    fn only_group(reply: TranscriptLayoutReply) -> TranscriptGroup {
        let TranscriptLayoutReply::Layout(mut items) = reply else {
            panic!("expected a layout, got {reply:?}");
        };
        assert_eq!(items.len(), 1, "{items:?}");
        let TranscriptItem::Group(group) = items.remove(0) else {
            panic!("expected a group, got {items:?}");
        };
        group
    }

    fn group_text(reply: TranscriptLayoutReply) -> String {
        only_group(reply).body.text()
    }

    #[test]
    fn a_user_init_registers_under_user() {
        let host = new_host();
        host.send_global_init_lua(register(VIEW), None).unwrap();
        assert_eq!(names(&host), [format!("{USER_PREFIX}.{VIEW}")]);
    }

    #[test]
    fn a_package_registers_under_its_name() {
        let host = new_host();
        host.load_source(PACKAGE, &register(VIEW)).unwrap();
        assert_eq!(names(&host), [full_view()]);
    }

    #[test]
    fn a_bundled_plugin_registers_under_maki() {
        let host = new_host();
        assert!(
            host.transcript_view_reader().load().names().count() == 0,
            "no views before a builtin loads"
        );
        let source = register(VIEW);
        load_source_as_bundled(&host, PACKAGE, &source, BundledLoad::default()).unwrap();
        assert_eq!(names(&host), [format!("{MAKI_PREFIX}.{VIEW}")]);
    }

    #[test_case(INVALID_NAME ; "empty_name")]
    #[test_case(DOTTED_NAME ; "dotted_name")]
    fn an_invalid_name_is_refused(name: &str) {
        let host = new_host();
        let err = host.load_source(PACKAGE, &register(name)).unwrap_err();
        assert!(err.to_string().contains(INVALID_VIEW_NAME_ERR), "{err}");
        assert!(names(&host).is_empty());
    }

    #[test_case("" ; "missing_layout")]
    #[test_case("layout = 1" ; "layout_not_a_function")]
    fn a_missing_or_invalid_layout_is_refused(fields: &str) {
        let host = new_host();
        let source =
            format!("maki.api.register_transcript_view({{ name = '{VIEW}', {fields} }})\n");
        let err = host.load_source(PACKAGE, &source).unwrap_err();
        assert!(err.to_string().contains(INVALID_LAYOUT_ERR), "{err}");
        assert!(names(&host).is_empty());
    }

    #[test]
    fn a_duplicate_name_is_refused_and_the_first_stays_available() {
        let host = new_host();
        host.send_global_init_lua(register(VIEW), None).unwrap();
        let err = host
            .send_run_init_lua(
                register(VIEW),
                ConfigScope::Project.label().to_owned(),
                None,
            )
            .unwrap_err();
        let expected = DUPLICATE_VIEW_ERR.replace("{view}", &format!("{USER_PREFIX}.{VIEW}"));
        assert!(err.to_string().contains(&expected), "{err}");
        assert_eq!(names(&host), [format!("{USER_PREFIX}.{VIEW}")]);
    }

    #[test_case(USER_PREFIX ; "user")]
    #[test_case(MAKI_PREFIX ; "maki")]
    fn a_reserved_prefix_is_refused(plugin: &str) {
        let host = new_host();
        let err = host.load_source(plugin, &register(VIEW)).unwrap_err();
        let expected = RESERVED_PLUGIN_ERR.replace("{plugin}", plugin);
        assert!(err.to_string().contains(&expected), "{err}");
        assert!(names(&host).is_empty());
    }

    #[test]
    fn publication_carries_incremental_and_generation() {
        let host = new_host();
        let empty = host.transcript_view_reader().load();
        let initial_generation = empty.generation;
        assert!(empty.views.is_empty());
        drop(empty);

        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', incremental = true, layout = function() return nil end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let full = full_view();
        let published = host.transcript_view_reader().load();
        assert!(published.generation > initial_generation);
        assert_eq!(
            published.views,
            [TranscriptViewInfo {
                name: Arc::from(full.as_str()),
                incremental: true,
                redacted: false,
            }]
        );
        let loaded_generation = published.generation;
        drop(published);

        host.unload(PACKAGE).unwrap();
        let unloaded = host.transcript_view_reader().load();
        assert!(unloaded.views.is_empty());
        assert!(unloaded.generation > loaded_generation);
    }

    #[test]
    fn reload_replaces_the_layout_and_unload_removes_it() {
        let host = new_host();
        let full = full_view();
        host.load_source(PACKAGE, &register(VIEW)).unwrap();
        let replacement = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx)\n\
               return {{ {{ kind = 'message', index = rows[1].index }} }}\n\
             end }})\n"
        );
        host.load_source(PACKAGE, &replacement).unwrap();
        assert_eq!(names(&host), vec![full.clone()]);
        assert_eq!(
            host.layout_for_test(full.clone(), 1, 1).unwrap(),
            TranscriptLayoutReply::Layout(vec![TranscriptItem::Message { index: 1 }])
        );
        host.unload(PACKAGE).unwrap();
        assert!(names(&host).is_empty());
        assert_eq!(
            host.layout_for_test(full, 1, 1).unwrap(),
            TranscriptLayoutReply::Missing
        );
    }

    #[test]
    fn a_raising_layout_is_a_failure() {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function() error('{RAISED}') end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let reply = host.layout_for_test(full_view(), 1, 1).unwrap();
        let TranscriptLayoutReply::Failed(why) = reply else {
            panic!("expected a failure, got {reply:?}");
        };
        let prefix = THREW_ERR
            .replace("{view}", &full_view())
            .replace("{error}", "");
        assert!(why.starts_with(&prefix), "{why}");
        assert!(why.contains(RAISED), "{why}");
    }

    #[test]
    fn a_missing_view_is_reported() {
        let host = new_host();
        let reply = host.layout_for_test("user.ghost".into(), 1, 1).unwrap();
        assert_eq!(reply, TranscriptLayoutReply::Missing);
    }

    #[test]
    fn a_nil_layout_declines() {
        let host = new_host();
        host.load_source(PACKAGE, &register(VIEW)).unwrap();
        let reply = host.layout_for_test(full_view(), 1, 1).unwrap();
        assert_eq!(reply, TranscriptLayoutReply::Declined);
    }

    #[test]
    fn messages_pass_through_in_order() {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx)\n\
               local items = {{}}\n\
               for i = 1, #rows do\n\
                 items[#items + 1] = {{ kind = 'message', index = rows[i].index }}\n\
               end\n\
               return items\n\
             end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let reply = host.layout_for_test(full_view(), 3, 2).unwrap();
        assert_eq!(
            reply,
            TranscriptLayoutReply::Layout(vec![
                TranscriptItem::Message { index: 3 },
                TranscriptItem::Message { index: 4 },
            ])
        );
    }

    #[test]
    fn a_valid_group_is_accepted_and_snapshotted() {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx)\n\
               local body = maki.ui.buf({{ scratch = true }})\n\
               body:line('2 tools')\n\
               return {{ {{ kind = 'group', id = 'run', first = rows[1].index, last = rows[#rows].index,\n\
                 body = body, gutter = {{ text = '.', style = 'tool_success', spins = true }}, live = true }} }}\n\
             end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let reply = host.layout_for_test(full_view(), 1, 1).unwrap();
        let group = only_group(reply);
        assert_eq!(group.id, "run");
        assert_eq!((group.first, group.last), (1, 1));
        assert_eq!(group.body.first_line_text(), "2 tools");
        assert_eq!(group.gutter.as_deref(), Some("."));
        assert_eq!(group.gutter_style, SpanStyle::Named("tool_success".into()));
        assert!(group.gutter_spins);
        assert!(group.live);
    }

    #[test]
    fn a_suffix_layout_keeps_absolute_row_indices() {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx)\n\
               local body = maki.ui.buf({{ scratch = true }})\n\
               return {{ {{ kind = 'group', id = 'tail', first = rows[1].index, last = rows[#rows].index, body = body }} }}\n\
             end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let reply = host.layout_for_test(full_view(), 4, 2).unwrap();
        let group = only_group(reply);
        assert_eq!((group.first, group.last), (4, 5));
    }

    #[test]
    fn layout_receives_context_and_expansion() {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx)\n\
               local body = maki.ui.buf({{ scratch = true }})\n\
               body:line(table.concat({{\n\
                 tostring(ctx.start), tostring(ctx.width), ctx.reason, tostring(ctx.live_thinking),\n\
                 tostring(ctx.session_id), tostring(ctx.task_id),\n\
                 tostring(ctx:is_expanded('{EXPANDED_ID}')), tostring(ctx:is_expanded('other')),\n\
               }}, '|'))\n\
               return {{ {{ kind = 'group', id = 'run', first = rows[1].index, last = rows[1].index, body = body }} }}\n\
             end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let mut ctx = ctx_for(&full_view(), 4);
        ctx.reason = UPDATE_REASON;
        ctx.live_thinking = true;
        ctx.session_id = Some(SESSION_ID.into());
        ctx.task_id = Some(TASK_ID.into());
        ctx.expanded = vec![EXPANDED_ID.into()];
        let reply = layout_rows(&host, ctx, vec![row(4, RowKind::Tool)]);
        assert_eq!(
            group_text(reply),
            format!("4|{WIDTH}|{UPDATE_REASON}|true|{SESSION_ID}|{TASK_ID}|true|false")
        );
    }

    #[test_case(
        "return { { kind = 'message', index = 2 } }",
        ITEM_ORDER_ERR ;
        "missing_a_row"
    )]
    #[test_case(
        "return { { kind = 'message', index = 1 }, { kind = 'message', index = 1 } }",
        ITEM_ORDER_ERR ;
        "repeating_a_row"
    )]
    #[test_case("return {}", COVERAGE_ERR ; "no_items")]
    #[test_case("return 1", LIST_ERR ; "not_a_list")]
    #[test_case("return { 1 }", ITEM_TABLE_ERR ; "item_not_a_table")]
    #[test_case("return { {} }", ITEM_KIND_ERR ; "missing_kind")]
    #[test_case("return { { kind = 'message' } }", MESSAGE_INDEX_ERR ; "missing_index")]
    #[test_case("return { { kind = 'custom' } }", CUSTOM_ITEM_ERR ; "reserved_custom")]
    #[test_case("return { { kind = 'bogus' } }", UNKNOWN_KIND_ERR ; "unknown_kind")]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = '', first = 1, last = 2, body = body } }",
        GROUP_EMPTY_ID_ERR ;
        "empty_group_id"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', first = 1, last = 2, body = body } }",
        GROUP_ID_ERR ;
        "missing_group_id"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = 1, last = 1, body = body }, { kind = 'group', id = 'run', first = 2, last = 2, body = body } }",
        GROUP_REPEATED_ID_ERR ;
        "repeated_group_id"
    )]
    #[test_case(
        "return { { kind = 'group', id = 'run', first = 1, last = 2, body = 'not a buf' } }",
        GROUP_BODY_ERR ;
        "non_buf_body"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = 1, last = 4, body = body } }",
        GROUP_RANGE_ERR ;
        "out_of_bounds_group"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = 2, last = 2, body = body } }",
        ITEM_ORDER_ERR ;
        "leading_gap_before_group"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'message', index = 1 }, { kind = 'group', id = 'run', first = 3, last = 3, body = body } }",
        ITEM_ORDER_ERR ;
        "gap_before_group"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = {'1'}, last = 2, body = body } }",
        GROUP_BOUNDS_ERR ;
        "non_numeric_bounds"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = 1, last = 2, body = body, gutter = 1 } }",
        GUTTER_TABLE_ERR ;
        "gutter_not_a_table"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = 1, last = 2, body = body, gutter = {} } }",
        GUTTER_TEXT_ERR ;
        "gutter_missing_text"
    )]
    #[test_case(
        "local body = maki.ui.buf({ scratch = true }) return { { kind = 'group', id = 'run', first = 1, last = 2, body = body, gutter = { text = '.', style = 1 } } }",
        GUTTER_STYLE_ERR ;
        "gutter_invalid_style"
    )]
    fn an_invalid_layout_is_rejected(source: &str, why: &str) {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx) {source} end }})\n"
        );
        host.load_source(PACKAGE, &source).unwrap();
        let full = full_view();
        let reply = host.layout_for_test(full.clone(), 1, 3).unwrap();
        assert_eq!(
            reply,
            TranscriptLayoutReply::Invalid(invalid_item(&full, why))
        );
    }

    #[test]
    fn a_view_registers_without_session_read() {
        let host = new_host();
        host.load_source_with_permissions(PACKAGE, &register(VIEW), PluginPermissions::denied())
            .unwrap();
        assert_eq!(names(&host), [full_view()]);
        let reply = host.layout_for_test(full_view(), 1, 1).unwrap();
        assert_eq!(reply, TranscriptLayoutReply::Declined);
    }

    fn content_row() -> TranscriptRow {
        TranscriptRow {
            index: 1,
            kind: RowKind::Tool,
            tool: Some(Arc::from("bash")),
            header: Some("run".into()),
            command: Some("ls".into()),
            path: Some("/tmp".into()),
            diff: Some((1, 2)),
            instructions: Arc::from([Arc::from("AGENTS.md")]),
            lines: Some(3),
            progress_update: true,
            ..TranscriptRow::default()
        }
    }

    #[test_case(false, "false|false|false|false|false|tool|3|true" ; "without_session_read")]
    #[test_case(true, "true|true|true|true|true|tool|3|true" ; "with_session_read")]
    fn layout_rows_follow_session_read(granted: bool, expected: &str) {
        let host = new_host();
        let source = format!(
            "maki.api.register_transcript_view({{ name = '{VIEW}', layout = function(rows, ctx)\n\
               local row = rows[1]\n\
               local body = maki.ui.buf({{ scratch = true }})\n\
               body:line(table.concat({{\n\
                 tostring(row.header ~= nil), tostring(row.command ~= nil), tostring(row.path ~= nil),\n\
                 tostring(row.diff ~= nil), tostring(row.instructions ~= nil), row.kind,\n\
                 tostring(row.lines), tostring(row.progress_update),\n\
               }}, '|'))\n\
               return {{ {{ kind = 'group', id = 'run', first = row.index, last = row.index, body = body }} }}\n\
             end }})\n"
        );
        let permissions = if granted {
            PluginPermissions::trusted()
        } else {
            PluginPermissions::denied()
        };
        host.load_source_with_permissions(PACKAGE, &source, permissions)
            .unwrap();
        let reply = layout_rows(&host, ctx_for(&full_view(), 1), vec![content_row()]);
        assert_eq!(group_text(reply), expected);
    }

    #[test]
    fn a_redacted_view_warns_once() {
        let mut host = new_host();
        let mut ui = host.take_ui_action_rx().unwrap();
        let permissions = PluginPermissions::denied();
        let source = register(VIEW);
        host.load_source_with_permissions(PACKAGE, &source, permissions.clone())
            .unwrap();
        let expected = REDACTED_WARNING.replace("{view}", &full_view());
        let Some(UiAction::Flash(msg)) = ui.try_recv().ok() else {
            panic!("a redacted view did not flash a warning");
        };
        assert_eq!(msg, expected);
        host.load_source_with_permissions(PACKAGE, &source, permissions)
            .unwrap();
        let mut repeated = 0;
        while let Ok(action) = ui.try_recv() {
            if let UiAction::Flash(msg) = action
                && msg == expected
            {
                repeated += 1;
            }
        }
        assert_eq!(repeated, 0, "the warning repeated on reload");
    }

    #[test]
    fn rows_are_lazy_and_indexed_by_absolute_position() {
        let lua = Lua::new();
        let rows = Arc::new(vec![
            TranscriptRow {
                index: 4,
                kind: RowKind::Tool,
                tool: Some(Arc::from("bash")),
                running: true,
                ..TranscriptRow::default()
            },
            TranscriptRow {
                index: 5,
                kind: RowKind::Thinking,
                ..TranscriptRow::default()
            },
        ]);
        let table = rows_table(&lua, rows, false).unwrap();
        let row: Table = lua
            .load("local rows = ...; local row = rows[1]; return row")
            .call(&table)
            .unwrap();
        assert_eq!(row.get::<usize>("index").unwrap(), 4);
        assert_eq!(row.get::<String>("kind").unwrap(), "tool");
        assert_eq!(row.get::<String>("tool").unwrap(), "bash");
        assert!(row.get::<bool>("running").unwrap());
        let raw: Value = lua
            .load("local rows = ...; return rawget(rows, 2)")
            .call(&table)
            .unwrap();
        assert!(raw.is_nil(), "an unread row was materialized eagerly");
        let len: usize = lua
            .load("local rows = ...; return #rows")
            .call(table)
            .unwrap();
        assert_eq!(len, 2);
    }

    #[test]
    fn repeated_reads_reuse_materialized_row_tables() {
        let lua = Lua::new();
        let rows = Arc::new(vec![row(1, RowKind::Tool), row(2, RowKind::Thinking)]);
        let table = rows_table(&lua, Arc::clone(&rows), false).unwrap();
        let same: bool = lua
            .load("local rows = ...; local first = rows[1]; return rawequal(first, rows[1])")
            .call(&table)
            .unwrap();
        assert!(same, "repeated reads rebuilt the row table");
        let cached: bool = lua
            .load("local rows = ...; return rawequal(rawget(rows, 1), rows[1])")
            .call(&table)
            .unwrap();
        assert!(cached, "the materialized row table was not cached");

        let first_row: Table = lua
            .load("local rows = ...; return rows[1]")
            .call(&table)
            .unwrap();
        let fresh = rows_table(&lua, rows, false).unwrap();
        let shared: bool = lua
            .load("local first, fresh = ...; return rawequal(first, fresh[1])")
            .call((first_row, fresh))
            .unwrap();
        assert!(!shared, "a fresh layout call reused an earlier row table");
    }

    #[test]
    fn tail_only_access_stays_lazy_and_grows_with_touched_rows() {
        let lua = Lua::new();
        let rows = Arc::new(vec![
            row(1, RowKind::User),
            row(2, RowKind::Assistant),
            row(3, RowKind::Tool),
        ]);
        let table = rows_table(&lua, rows, false).unwrap();
        let tail: bool = lua
            .load("local rows = ...; local last = rows[3]; return rawget(rows, 1) == nil and rawget(rows, 2) == nil and rawget(rows, 3) ~= nil")
            .call(&table)
            .unwrap();
        assert!(tail, "reading the tail materialized earlier rows");
        let middle: bool = lua
            .load("local rows = ...; local row = rows[2]; return rawget(rows, 1) == nil and rawget(rows, 2) ~= nil and rawget(rows, 3) ~= nil")
            .call(&table)
            .unwrap();
        assert!(middle);
        let len: usize = lua
            .load("local rows = ...; return #rows")
            .call(table)
            .unwrap();
        assert_eq!(len, 3);
    }

    #[test]
    fn a_spinning_layout_is_interrupted_and_queued_requests_run() {
        let mut host = new_host();
        let mut ui = host.take_ui_action_rx().unwrap();
        host.load_source(SPIN_VIEW_PLUGIN, SPINNING_SOURCE).unwrap();
        let spin_rx = host.event_handle().request_transcript_layout(
            ctx_for(SPIN_VIEW, 1),
            Arc::new(vec![row(1, RowKind::Tool)]),
        );
        let Some(UiAction::Flash(started)) = wait_next(&mut ui, REQUEST_TIMEOUT) else {
            panic!("the spinning layout never started");
        };
        assert_eq!(started, SPIN_STARTED);

        fire_autocmd(&host.event_handle(), "Probe", serde_json::Value::Null);
        let safe_rx = host.event_handle().request_transcript_layout(
            ctx_for(SAFE_VIEW, 1),
            Arc::new(vec![row(1, RowKind::Tool)]),
        );

        let reply = wait_reply(spin_rx, REQUEST_TIMEOUT).expect(NO_REPLY);
        assert_eq!(
            reply,
            TranscriptLayoutReply::Failed(TIMED_OUT_ERR.replace("{view}", SPIN_VIEW))
        );
        let safe = wait_reply(safe_rx, REQUEST_TIMEOUT).expect(NO_REPLY);
        assert_eq!(only_group(safe).body.text(), "ok");
        let Some(UiAction::Flash(done)) = wait_next(&mut ui, REQUEST_TIMEOUT) else {
            panic!("the queued autocmd never ran");
        };
        assert_eq!(done, PROBE_DONE);
    }

    #[test]
    fn row_metadata_is_exposed_and_content_fields_are_redacted() {
        let lua = Lua::new();
        let row = TranscriptRow {
            index: 7,
            kind: RowKind::Tool,
            tool: Some(Arc::from("bash")),
            status: Some("running"),
            running: true,
            failed: true,
            header: Some("run".into()),
            command: Some("ls".into()),
            annotation: Some("+".into()),
            path: Some("/tmp".into()),
            diff: Some((1, 2)),
            lines: Some(3),
            instructions: Arc::from([Arc::from("AGENTS.md")]),
            usage: Some("1k".into()),
            timestamp: Some("12:00".into()),
            task_end: Some("done"),
            background: true,
            progress_update: true,
        };
        let redacted = row_to_lua(&lua, &row, true).unwrap();
        for field in CONTENT_FIELDS {
            let value = redacted.get::<Value>(field).unwrap();
            assert!(value.is_nil(), "{field} leaked through redaction");
        }
        assert_eq!(redacted.get::<usize>("index").unwrap(), 7);
        assert_eq!(redacted.get::<String>("kind").unwrap(), "tool");
        assert_eq!(redacted.get::<String>("tool").unwrap(), "bash");
        assert_eq!(redacted.get::<String>("status").unwrap(), "running");
        assert!(redacted.get::<bool>("running").unwrap());
        assert!(redacted.get::<bool>("failed").unwrap());
        assert_eq!(redacted.get::<String>("annotation").unwrap(), "+");
        assert_eq!(redacted.get::<usize>("lines").unwrap(), 3);
        assert_eq!(redacted.get::<String>("usage").unwrap(), "1k");
        assert_eq!(redacted.get::<String>("timestamp").unwrap(), "12:00");
        assert_eq!(redacted.get::<String>("task_end").unwrap(), "done");
        assert!(redacted.get::<bool>("background").unwrap());
        assert!(redacted.get::<bool>("progress_update").unwrap());

        let full = row_to_lua(&lua, &row, false).unwrap();
        assert_eq!(full.get::<String>("header").unwrap(), "run");
        assert_eq!(full.get::<String>("command").unwrap(), "ls");
        assert_eq!(full.get::<String>("path").unwrap(), "/tmp");
        let diff: Table = full.get("diff").unwrap();
        assert_eq!(diff.get::<usize>("added").unwrap(), 1);
        assert_eq!(diff.get::<usize>("removed").unwrap(), 2);
        let instructions: Table = full.get("instructions").unwrap();
        assert_eq!(instructions.raw_get::<String>(1).unwrap(), "AGENTS.md");
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_layout_times_out() {
        let lua = Lua::new();
        let park = lua
            .create_async_function(|_, ()| std::future::pending::<LuaResult<()>>())
            .unwrap();
        lua.globals().set("park", park).unwrap();
        let function: Function = lua
            .load("return function(rows, ctx) return park() end")
            .eval()
            .unwrap();
        let full = full_view();
        let mut store = TranscriptViewStore::default();
        store.0.insert(
            Arc::from(full.as_str()),
            TranscriptView {
                plugin: Arc::from(PACKAGE),
                layout: function,
                incremental: false,
                redacted: false,
            },
        );
        lua.set_app_data(store);
        let started = Instant::now();
        let reply = layout(
            &lua,
            ctx_for(&full, 1),
            Arc::new(vec![row(1, RowKind::Tool)]),
        )
        .await;
        assert_eq!(started.elapsed(), LAYOUT_DEADLINE);
        assert_eq!(
            reply,
            TranscriptLayoutReply::Failed(TIMED_OUT_ERR.replace("{view}", &full))
        );
    }
}
