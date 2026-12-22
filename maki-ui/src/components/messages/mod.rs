mod render;
mod scroll;
mod segment;
mod selection;
#[cfg(test)]
mod tests;
mod view;

pub use self::scroll::ScrollPos;

use self::render::RenderCursor;
use self::scroll::Layout;
use self::segment::{Segment, SegmentCache, body_width};
use self::view::{PendingView, PreparedRows, ViewState};

use super::tool_display::{
    MOVABLE_HINT, RenderCtx, RoleLabels, RoleStyle, ToolLines, append_annotation,
    append_right_info, assistant_style, build_instructions_lines, build_tool_lines, done_style,
    error_style, format_timestamp_now, hint_columns, instructions_search_text, notice_style,
    outcome_glyph, replace_header, search_text_for, thinking_style, truncate_to_header, user_style,
};
use super::{
    BackgroundBadge, BackgroundOutcome, DisplayMessage, DisplayRole, IMAGE_PLACEHOLDER,
    NoticeDetail, PluginItemRole, ToolRole, ToolStatus, code_view::SectionFlags,
};
use crate::animation::spinner_str;
use crate::components::keybindings::key;
use crate::markdown::{hr_line, plain_lines, text_to_lines, truncate_output};
use crate::render_worker::RenderWorker;
use crate::selection::{DocPos, RowPos, Selection};
use crate::splash::{ColorTransition, Splash};
use crate::terminal_image;
use crate::theme;
use crate::update;
use maki_config::{ClockFormat, MessageLayout, ThinkingLines, ToolOutputLines, UiConfig};
use ratatui_image::picker::Picker;

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::scrollbar::{self, render_vertical_scrollbar};
use super::streaming_content::StreamingContent;
use super::thinking;
use maki_agent::{
    BufWatch, BufferSnapshot, EventSender, ImageSource, InstructionBlock, NO_FILES_FOUND,
    SharedBuf, ToolDoneEvent, ToolOutput, ToolStartEvent,
};
use maki_lua::{
    ChatItem, ChatItemStatus, EventHandle, LuaCommandInfo, TranscriptCtx, TranscriptItem,
    TranscriptLayoutReply, WARM_TOOL_CAP, WinView,
};
use maki_storage::id::{MakiId, SessionRef};

use ratatui::Frame;
use ratatui::layout::Rect;

use crate::repaint::{Cadence, Dirty};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use tracing::warn;

const REFLOW_MARGIN_VIEWPORTS: u32 = 1;
/// How far outside the drawn range an image keeps its encoded protocol.
const IMAGE_KEEP_MARGIN_SEGMENTS: usize = 8;
/// A click on transcript thinking expands or collapses it.
const CLICKABLE: bool = true;
const NOTICE_COLLAPSED_MARK: &str = " ▸";
const NOTICE_EXPANDED_MARK: &str = " ▾";
const NOTICE_DETAIL_DIM: f32 = 0.25;
const VIEW_LOAD: &str = "load";
const VIEW_APPEND: &str = "append";
const VIEW_UPDATE: &str = "update";
const VIEW_RESIZE: &str = "resize";
const VIEW_TOGGLE: &str = "toggle";
const VIEW_SELECT: &str = "select";
/// A view that keeps failing is dropped for the session, so a plugin bug
/// cannot cost a layout call per frame.
pub(crate) const MAX_VIEW_FAILURES: u32 = 3;
pub(crate) const MISSING_VIEW_PROBLEM: &str = "not registered";
pub(crate) const VIEW_PROBLEM_FORMAT: &str = "transcript view '{view}': {problem}";
pub(crate) const HOST_GONE_PROBLEM: &str = "the Lua host is gone";

enum ViewFailure {
    Missing,
    HostGone,
    Reported(String),
}

/// What a click in the transcript asks of the app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClickOutcome {
    None,
    Handled,
    /// A moved row: open its task tab.
    OpenTask(String),
    /// A running row's hint: move only this call.
    MoveCall(String),
}

#[derive(Clone, Copy)]
pub struct PromptProgress {
    pub processed: u32,
    pub total: u32,
    pub cache: u32,
}

pub struct MessagesPanel {
    messages: Vec<DisplayMessage>,
    streaming_thinking: StreamingContent,
    streaming_text: StreamingContent,
    started_at: Instant,
    scroll: ScrollPos,
    auto_scroll: bool,
    viewport_height: u16,
    viewport_width: u16,
    cache: SegmentCache,
    /// The active transcript view, by full name. `None` renders every row.
    view: Option<Arc<str>>,
    view_state: ViewState,
    row_cache: PreparedRows,
    /// Set when a view could not lay out, for the app to flash once.
    view_problem: Option<String>,
    view_problem_reported: bool,
    expanded_groups: HashSet<usize>,
    hl_worker: RenderWorker,
    image_picker: Option<Picker>,
    inline_images: bool,
    image_generation: u64,
    theme_generation: u64,
    highlight_segment: Option<usize>,
    idle_splash: Splash,
    accent: ColorTransition,
    expanded_tools: HashMap<String, SectionFlags>,
    /// Per-tool log of post-completion click rows, replayed on restore.
    lua_clicks: HashMap<String, Vec<usize>>,
    /// Bufs of rows that stream, kept apart from `watched_bufs` by
    /// [`Self::sync_buf`] alone.
    live_bufs: HashMap<String, BufWatch>,
    /// Bufs of finished tools we keep polling so runtime-side warm
    /// clicks stay visible. Purely local: every finished-tool click
    /// carries a restore fallback, so we never track the runtime's
    /// warm cache.
    watched_bufs: VecDeque<(String, BufWatch)>,
    tool_output_lines: ToolOutputLines,
    lua_event_handle: EventHandle,
    restore_event_tx: Option<EventSender>,
    /// Calls whose restore waits until their segment nears the viewport, so
    /// loading a long transcript costs what is on screen, not every call in
    /// it. Ids only: the item is built when it goes out, so the output of a
    /// call nobody scrolls to is never copied.
    pending_restores: HashSet<String>,
    thinking_lines: ThinkingLines,
    labels: RoleLabels,
    /// The reader's click on the live thinking, handed to its message by
    /// [`Self::flush_thinking`].
    live_thinking_expanded: bool,
    clock_format: ClockFormat,
    /// One re-bake per tool per generation; `snapshot_theme_gen`
    /// only bumps when colors actually land.
    rebake_requested: HashMap<String, u64>,
    prompt_progress: Option<PromptProgress>,
    /// The chat this panel shows, stamped on every restore it requests so a
    /// plugin files the call where the live one went.
    session_id: Option<SessionRef>,
    task_id: Option<Arc<str>>,
    /// Where the streaming segments start. `view` drops and rebuilds them
    /// every frame, so they always sit at the end of the cache.
    live_start: usize,
}

impl MessagesPanel {
    pub fn new(ui_config: UiConfig, lua_event_handle: EventHandle) -> Self {
        let thinking = thinking_style();
        let assistant = assistant_style();
        let labels = RoleLabels::from(&ui_config);
        let ms = ui_config.typewriter_ms_per_char;
        Self {
            messages: Vec::new(),
            streaming_thinking: StreamingContent::new(
                thinking.label,
                thinking.text_style,
                thinking.label_style(),
                ms,
            ),
            streaming_text: StreamingContent::new(
                labels.assistant_prefix(),
                assistant.text_style,
                assistant.label_style(),
                ms,
            ),
            started_at: Instant::now(),
            scroll: ScrollPos::default(),
            auto_scroll: true,
            viewport_height: 24,
            viewport_width: crossterm::terminal::size().map_or(80, |(w, _)| w.saturating_sub(1)),
            cache: SegmentCache::new(),
            view: None,
            view_state: ViewState {
                force_full: true,
                ..ViewState::default()
            },
            row_cache: PreparedRows::default(),
            view_problem: None,
            view_problem_reported: false,
            expanded_groups: HashSet::new(),
            hl_worker: RenderWorker::new(),
            image_picker: terminal_image::picker(ui_config.inline_images),
            inline_images: ui_config.inline_images,
            image_generation: terminal_image::generation(),
            theme_generation: theme::generation(),
            highlight_segment: None,
            idle_splash: Splash::new(ui_config.splash_animation),
            accent: ColorTransition::new(theme::current().mode_build),
            expanded_tools: HashMap::new(),
            lua_clicks: HashMap::new(),
            live_bufs: HashMap::new(),
            watched_bufs: VecDeque::new(),
            tool_output_lines: ui_config.tool_output_lines,
            lua_event_handle,
            restore_event_tx: None,
            pending_restores: HashSet::new(),
            thinking_lines: ui_config.thinking_lines,
            labels,
            live_thinking_expanded: false,
            clock_format: ui_config.clock_format,
            rebake_requested: HashMap::new(),
            prompt_progress: None,
            session_id: None,
            task_id: None,
            live_start: 0,
        }
    }

    pub fn set_restore_channel(&mut self, event_tx: Option<EventSender>) {
        self.restore_event_tx = event_tx;
    }

    /// Selects the transcript view by full name, or `None` for every row.
    /// A change drops the laid-out items and asks for a fresh full layout.
    pub(crate) fn set_view(&mut self, view: Option<Arc<str>>, incremental: bool, redacted: bool) {
        if self.view == view
            && self.view_state.incremental == incremental
            && self.row_cache.redacted() == redacted
        {
            return;
        }
        let had_content = !self.messages.is_empty();
        self.view = view;
        self.view_state.incremental = incremental;
        self.view_state.reset();
        self.view_state.reason = if had_content { VIEW_SELECT } else { "" };
        self.row_cache.clear();
        self.row_cache.set_redacted(redacted);
        self.view_problem = None;
        self.view_problem_reported = false;
        self.expanded_groups.clear();
        self.cache.clear();
    }

    pub(crate) fn active_view(&self) -> Option<&Arc<str>> {
        self.view.as_ref()
    }

    /// Re-reads the active view's published metadata after a generation change.
    /// A missing view, a changed incremental flag, or a view that failed and
    /// was disabled all reset the layout so the next request starts clean.
    pub(crate) fn sync_view(&mut self, incremental: bool, redacted: bool, registered: bool) {
        if self.view.is_none() {
            return;
        }
        if !registered
            || self.view_state.incremental != incremental
            || self.row_cache.redacted() != redacted
            || self.view_state.disabled
        {
            self.reset_view_layout();
            self.view_state.incremental = incremental;
            self.row_cache.set_redacted(redacted);
        }
    }

    /// Drops the laid-out items and asks again. Used when the published view
    /// names changed, so an unloaded view falls back without waiting for the
    /// next message.
    pub(crate) fn reset_view_layout(&mut self) {
        self.view_state.reset();
        self.row_cache.clear();
        self.view_problem = None;
        self.view_problem_reported = false;
        self.expanded_groups.clear();
        self.cache.clear();
    }

    /// The last layout failure, for the app to flash once.
    pub(crate) fn take_view_problem(&mut self) -> Option<String> {
        self.view_problem.take()
    }

    #[cfg(test)]
    pub(crate) fn view_incremental(&self) -> bool {
        self.view_state.incremental
    }

    #[cfg(test)]
    pub(crate) fn view_redacted(&self) -> bool {
        self.row_cache.redacted()
    }

    #[cfg(test)]
    pub(crate) fn view_disabled(&self) -> bool {
        self.view_state.disabled
    }

    #[cfg(test)]
    pub(crate) fn view_generation(&self) -> u64 {
        self.view_state.generation
    }

    pub(crate) fn set_chat(&mut self, session_id: MakiId, task_id: Option<Arc<str>>) {
        self.session_id = Some(SessionRef::from(session_id));
        self.task_id = task_id;
    }

    pub(crate) fn session_id(&self) -> Option<MakiId> {
        self.session_id.as_ref().map(SessionRef::id)
    }

    fn stamp_chat(&self, item: &mut maki_lua::RestoreItem) {
        item.session_id = self.session_id.clone();
        item.task_id = self.task_id.clone();
    }

    pub(crate) fn task_id(&self) -> Option<&Arc<str>> {
        self.task_id.as_ref()
    }

    /// The tail goes out now, because a loaded chat opens pinned to the bottom
    /// and the restore spinner waits for what is sent before it. A call takes
    /// at least a row, so a viewport's worth fills the screen. If the panel
    /// guessed its height short, the first frame sends the rest.
    pub(crate) fn request_restores(&mut self) {
        self.defer_restores();
        let tail: Vec<String> = self
            .tool_ids()
            .rev()
            .take(usize::from(self.viewport_height))
            .map(str::to_owned)
            .collect();
        for id in tail {
            self.pending_restores.remove(&id);
            self.send_restore(&id);
        }
    }

    pub(crate) fn defer_restores(&mut self) {
        self.pending_restores = self.tool_ids().map(str::to_owned).collect();
    }

    pub(crate) fn tool_ids(&self) -> impl DoubleEndedIterator<Item = &str> {
        self.messages.iter().filter_map(|msg| match &msg.role {
            DisplayRole::Tool(role) => Some(role.id.as_str()),
            _ => None,
        })
    }

    fn send_restore(&self, tool_id: &str) {
        let (Some(tx), Some(mut item)) = (&self.restore_event_tx, self.lua_restore_item(tool_id))
        else {
            return;
        };
        item.reason = maki_lua::RestoreReason::Load;
        self.lua_event_handle.request_restore(item, tx.clone());
    }

    /// Hands back the index of the message, which [`Self::replace`] needs to
    /// correct it later.
    pub fn push(&mut self, msg: DisplayMessage) -> usize {
        self.messages.push(msg);
        let index = self.messages.len() - 1;
        self.row_cache.invalidate(index);
        index
    }

    /// Drops the whole segment cache, so keep it for one-off corrections and
    /// never for streaming. Marking the message stale is not enough: only the
    /// segments the viewport reaches get reflowed, so a fix above it would
    /// keep painting the old bubble.
    pub fn replace(&mut self, index: usize, msg: DisplayMessage) {
        let Some(slot) = self.messages.get_mut(index) else {
            return;
        };
        *slot = msg;
        self.row_cache.invalidate(index);
        self.cache.clear();
        self.clear_groups();
    }

    pub fn load_messages(&mut self, msgs: Vec<DisplayMessage>) {
        self.messages = msgs;
        self.row_cache.clear();
        self.cache.clear();
        self.clear_groups();
        self.expanded_tools.clear();
        self.lua_clicks.clear();
        self.live_bufs.clear();
        self.watched_bufs.clear();
        self.rebake_requested.clear();
        self.pending_restores.clear();
        self.highlight_segment = None;
        self.live_thinking_expanded = false;
    }

    fn clear_groups(&mut self) {
        self.expanded_groups.clear();
        self.view_state.clear_layout();
    }

    pub fn thinking_delta(&mut self, text: &str) {
        let started = self.streaming_thinking.is_empty();
        self.streaming_thinking.push(text);
        if self.view.is_some() && started {
            self.view_state
                .mark_dirty(self.view_state.covered().saturating_sub(1));
        }
    }

    pub fn text_delta(&mut self, text: &str) {
        self.flush_thinking();
        self.streaming_text.push(text);
    }

    pub fn progress_update(&mut self, text: String) {
        self.flush();
        let mut message = DisplayMessage::new(DisplayRole::Assistant, text);
        message.progress_update = true;
        self.messages.push(message);
    }

    pub fn tool_pending(&mut self, id: String, name: &str) {
        self.flush();
        let role = DisplayRole::Tool(Box::new(ToolRole {
            id,
            status: ToolStatus::InProgress,
            name: Arc::from(name),
        }));
        let mut msg = DisplayMessage::new(role, String::new());
        msg.timestamp = Some(format_timestamp_now(self.clock_format));
        self.messages.push(msg);
    }

    pub fn tool_start(&mut self, event: ToolStartEvent) {
        if let Some(msg) = self.find_tool_msg_mut(&event.id) {
            if let DisplayRole::Tool(t) = &mut msg.role {
                t.name = Arc::clone(&event.tool);
            }
            msg.text = event.summary;
            msg.tool_input = event.input.map(Arc::new);
            msg.tool_raw_input = event.raw_input.map(Arc::new);
            msg.tool_output = event.output.map(Arc::new);
            msg.annotation = event.annotation;
            msg.render_header = event.render_header;
            self.rebuild_tool_segment(&event.id);
            return;
        }
        self.flush();
        let mut msg = DisplayMessage::new(
            DisplayRole::Tool(Box::new(ToolRole {
                id: event.id,
                status: ToolStatus::InProgress,
                name: Arc::clone(&event.tool),
            })),
            event.summary,
        );
        msg.tool_input = event.input.map(Arc::new);
        msg.tool_raw_input = event.raw_input.map(Arc::new);
        msg.tool_output = event.output.map(Arc::new);
        msg.annotation = event.annotation;
        msg.render_header = event.render_header;
        msg.timestamp = Some(format_timestamp_now(self.clock_format));
        self.messages.push(msg);
    }

    pub fn tool_output(&mut self, tool_id: &str, content: &str) {
        let Some(msg) = self
            .messages
            .iter_mut()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
        else {
            return;
        };
        let tool_name = msg.role.tool_name().unwrap_or("");
        truncate_to_header(&mut msg.text);
        let truncated = truncate_output(content, self.tool_output_lines.get(tool_name));
        msg.truncated_lines = truncated.skipped;
        msg.text.push('\n');
        msg.text.push_str(&truncated.kept);
        msg.live_output = Some(content.to_owned());
        self.rebuild_tool_segment(tool_id);
    }

    pub fn tool_done(&mut self, event: ToolDoneEvent) {
        if let Some(msg) = self.find_tool_msg_mut(&event.id) {
            if let DisplayRole::Tool(t) = &mut msg.role {
                t.status = if event.is_error {
                    ToolStatus::Error
                } else {
                    ToolStatus::Success
                };
            }
            msg.movable = false;
            if event.backgrounded && msg.background.is_none() {
                msg.background = Some(BackgroundBadge::moved(&event));
            }
        }
        let had_buf = self.sync_buf(&event.id);
        let max_output_lines = self.tool_output_lines.get(&event.tool);
        let Some(msg) = self.find_tool_msg_mut(&event.id) else {
            return;
        };
        truncate_to_header(&mut msg.text);
        let done_annotation = event
            .annotation
            .as_deref()
            .map(str::to_owned)
            .or_else(|| event.output.annotation());
        if let Some(suffix) = &done_annotation {
            append_annotation(&mut msg.annotation, suffix);
        }

        match event.output.as_ref() {
            ToolOutput::Plain(text) | ToolOutput::Markdown(text) | ToolOutput::ReadDir(text)
                if msg.render_snapshot.is_none() =>
            {
                if had_buf && !event.backgrounded {
                    // The plugin streamed a body buf but no snapshot ever
                    // landed: this is the raw llm_output glitch users report.
                    warn!(
                        tool_id = %event.id,
                        tool = %event.tool,
                        is_error = event.is_error,
                        "live buf had no snapshot at tool_done; falling back to llm_output"
                    );
                }
                let tr = truncate_output(&text.text, max_output_lines);
                msg.truncated_lines = tr.skipped;
                if !tr.kept.is_empty() {
                    msg.text = format!("{}\n{}", msg.text, tr.kept);
                }
            }
            ToolOutput::GrepResult { entries } if entries.is_empty() => {
                msg.text = format!("{}\n{NO_FILES_FOUND}", msg.text);
            }
            _ => {}
        }
        msg.tool_output = Some(event.output);
        msg.live_output = None;
        self.rebuild_tool_segment(&event.id);
    }

    /// Ends a row that no `ToolDone` will reach.
    pub fn settle_tool(&mut self, tool_id: &str, status: ToolStatus) {
        self.update_tool(tool_id, |msg| {
            if let DisplayRole::Tool(tool) = &mut msg.role {
                tool.status = status;
            }
        });
        self.sync_buf(tool_id);
    }

    /// A plugin's own item: it starts running, and its title may track
    /// progress while it runs. It is not a tool call, so a turn settling or
    /// an Esc leaves it alone.
    pub fn plugin_item_start(&mut self, item: &ChatItem) {
        if let Some(index) = self.plugin_item_index(&item.id) {
            let Some(msg) = self.messages.get_mut(index) else {
                return;
            };
            if let DisplayRole::PluginItem(role) = &mut msg.role {
                role.status = ChatItemStatus::Running;
                role.name = Arc::clone(&item.label);
            }
            msg.text = item.title.clone();
            self.reflow_msg_segment(index);
            return;
        }
        self.flush();
        let msg = DisplayMessage::new(
            DisplayRole::PluginItem(Box::new(PluginItemRole {
                id: item.id.to_string(),
                status: ChatItemStatus::Running,
                name: Arc::clone(&item.label),
            })),
            item.title.clone(),
        );
        self.messages.push(msg);
    }

    /// Closes a plugin's item. A terminal call for an id the transcript
    /// never showed creates the item already closed, so a job that finished
    /// before its running call reached the screen still gets a row.
    pub fn plugin_item_finish(&mut self, item: &ChatItem) {
        if self.plugin_item_index(&item.id).is_none() {
            self.flush();
            let msg = DisplayMessage::new(
                DisplayRole::PluginItem(Box::new(PluginItemRole {
                    id: item.id.to_string(),
                    status: item.status,
                    name: Arc::clone(&item.label),
                })),
                item.detail.clone().unwrap_or_else(|| item.title.clone()),
            );
            self.messages.push(msg);
            return;
        }
        let index = self
            .plugin_item_index(&item.id)
            .expect("the item was found");
        let Some(msg) = self.messages.get_mut(index) else {
            return;
        };
        if let DisplayRole::PluginItem(role) = &mut msg.role {
            role.status = item.status;
            role.name = Arc::clone(&item.label);
        }
        msg.text = item.detail.clone().unwrap_or_else(|| item.title.clone());
        self.reflow_msg_segment(index);
    }

    fn plugin_item_index(&self, id: &str) -> Option<usize> {
        self.messages
            .iter()
            .rposition(|m| matches!(&m.role, DisplayRole::PluginItem(item) if item.id == id))
    }

    /// Draws a message that changed in place again, so its row shows the new
    /// text. A message the transcript has not drawn yet needs no redraw: the
    /// next draw builds it from the message.
    fn reflow_msg_segment(&mut self, msg_index: usize) {
        self.refresh_view_row(msg_index);
        if let Some(seg_idx) = self.cache.find_by_msg_index(msg_index) {
            self.reflow_text_segment(seg_idx, self.viewport_width);
        }
    }

    pub fn set_tool_movable(&mut self, tool_id: &str, movable: bool) {
        self.update_tool(tool_id, |msg| msg.movable = movable);
    }

    pub fn set_tool_background(&mut self, tool_id: &str, badge: BackgroundBadge) {
        self.update_tool(tool_id, |msg| msg.background = Some(badge));
        self.sync_buf(tool_id);
    }

    pub fn set_background_outcome(&mut self, tool_id: &str, outcome: BackgroundOutcome) {
        self.update_tool(tool_id, |msg| {
            if let Some(badge) = &mut msg.background {
                badge.outcome = Some(outcome);
            }
        });
        self.sync_buf(tool_id);
    }

    pub fn has_background_badge(&self, tool_id: &str) -> bool {
        self.find_tool_msg(tool_id)
            .is_some_and(|m| m.background.is_some())
    }

    pub fn background_badges(&self) -> Vec<BackgroundBadge> {
        self.messages
            .iter()
            .filter_map(|m| m.background.clone())
            .collect()
    }

    /// A copy of the tool's row, for a task tab that shows the same call.
    pub fn tool_message(&self, tool_id: &str) -> Option<DisplayMessage> {
        self.find_tool_msg(tool_id).cloned()
    }

    pub fn tool_name(&self, tool_id: &str) -> Option<Arc<str>> {
        match &self.find_tool_msg(tool_id)?.role {
            DisplayRole::Tool(tool) => Some(Arc::clone(&tool.name)),
            _ => None,
        }
    }

    /// The buf a running tool streams into, live or still watched.
    pub fn live_buf(&self, tool_id: &str) -> Option<Arc<SharedBuf>> {
        self.live_bufs
            .get(tool_id)
            .or_else(|| {
                self.watched_bufs
                    .iter()
                    .find_map(|(id, watch)| (id == tool_id).then_some(watch))
            })
            .map(|watch| Arc::clone(watch.buf()))
    }

    pub fn update_tool_summary(&mut self, tool_id: &str, summary: &str) {
        self.update_tool(tool_id, |msg| msg.text = summary.to_owned());
    }

    pub fn annotate_tool(&mut self, tool_id: &str, note: &str) {
        self.update_tool(tool_id, |msg| append_annotation(&mut msg.annotation, note));
    }

    pub fn has_tool(&self, tool_id: &str) -> bool {
        self.find_tool_msg(tool_id).is_some()
    }

    pub fn tool_snapshot(
        &mut self,
        tool_id: &str,
        snapshot: BufferSnapshot,
        theme_gen: Option<u64>,
    ) {
        self.store_snapshot(tool_id, snapshot, false, theme_gen);
    }

    pub fn tool_header_snapshot(
        &mut self,
        tool_id: &str,
        snapshot: BufferSnapshot,
        theme_gen: Option<u64>,
    ) {
        self.store_snapshot(tool_id, snapshot, true, theme_gen);
    }

    /// A subagent stamps its own cumulative usage on the task header, and that
    /// header is usually the last tool of the turn, so an existing stamp wins.
    pub fn set_turn_usage_on_last_tool(&mut self, usage: String) {
        let last_tool = self.messages.iter().rev().find_map(|msg| match &msg.role {
            DisplayRole::Tool(tool) => Some((tool.id.clone(), msg.turn_usage.is_none())),
            _ => None,
        });
        if let Some((id, unstamped)) = last_tool
            && unstamped
        {
            self.set_tool_turn_usage(&id, usage);
        }
    }

    pub fn set_tool_turn_usage(&mut self, tool_id: &str, usage: String) {
        self.update_tool(tool_id, |msg| msg.turn_usage = Some(usage));
    }

    fn upsert_instruction_segment(&mut self, parent_id: &str, blocks: &[InstructionBlock]) {
        if blocks.is_empty() {
            return;
        }
        let inst_id = segment::instruction_id(parent_id);
        let Some(seg_idx) = self.cache.find_by_tool_id(&inst_id) else {
            return;
        };
        let exp = self
            .expanded_tools
            .get(&inst_id)
            .copied()
            .unwrap_or_default();
        let tl = build_instructions_lines(blocks, body_width(self.viewport_width), exp.output);

        // The spacer gets its line only now. Empty means no rows, so a tool
        // that never sends instructions leaves no gap behind.
        if let Some(spacer) = self.cache.get_mut(seg_idx - 1)
            && spacer.lines().is_empty()
        {
            spacer.set_lines(vec![Line::default()]);
        }
        let seg = self.cache.get_mut(seg_idx).unwrap();
        seg.update_with_reuse(tl, &self.hl_worker);
    }

    fn update_tool(&mut self, tool_id: &str, update_msg: impl FnOnce(&mut DisplayMessage)) {
        let Some(msg) = self.find_tool_msg_mut(tool_id) else {
            return;
        };
        update_msg(msg);
        self.rebuild_tool_segment(tool_id);
    }

    pub fn stream_reset(&mut self) {
        self.streaming_thinking.clear();
        self.streaming_text.clear();
        self.live_thinking_expanded = false;
        self.cancel_in_progress();
    }

    pub fn fail_in_progress_with_message(&mut self, message: String) {
        self.fail_in_progress_except(message, &HashSet::new());
    }

    pub fn fail_in_progress_except(&mut self, message: String, excluded: &HashSet<String>) {
        let ids: Vec<(String, Arc<str>)> = self
            .messages
            .iter()
            .filter_map(|m| {
                if let DisplayRole::Tool(t) = &m.role
                    && t.status == ToolStatus::InProgress
                    && !excluded.contains(&t.id)
                {
                    Some((t.id.clone(), Arc::clone(&t.name)))
                } else {
                    None
                }
            })
            .collect();
        for (id, tool) in ids {
            self.tool_done(ToolDoneEvent {
                call: None,
                id,
                tool,
                output: Arc::new(ToolOutput::Plain(message.clone().into())),
                is_error: true,
                annotation: None,
                written_path: None,
                backgrounded: false,
            });
        }
    }

    pub fn cancel_in_progress(&mut self) {
        let affected_ids: Vec<String> = self
            .messages
            .iter_mut()
            .filter_map(|msg| {
                if let DisplayRole::Tool(t) = &mut msg.role
                    && t.status == ToolStatus::InProgress
                {
                    t.status = ToolStatus::Error;
                    Some(t.id.clone())
                } else {
                    None
                }
            })
            .collect();

        for id in &affected_ids {
            // The stale-run_id filter drops these tools' ToolDone events,
            // so their bufs settle here.
            self.sync_buf(id);
            self.rebuild_tool_segment(id);
        }
    }

    pub fn in_progress_count(&self) -> usize {
        self.messages
            .iter()
            .filter(
                |m| matches!(&m.role, DisplayRole::Tool(t) if t.status == ToolStatus::InProgress),
            )
            .count()
    }

    #[cfg(test)]
    pub fn toggle_expansion(&mut self, tool_id: &str) -> bool {
        let Some(seg) = self
            .cache
            .segments()
            .iter()
            .find(|s| s.tool_id.as_deref() == Some(tool_id))
        else {
            return false;
        };
        let exp = self
            .expanded_tools
            .get(tool_id)
            .copied()
            .unwrap_or_default();
        if !seg.truncation.any() && !exp.any() {
            return false;
        }
        let tool_id = tool_id.to_owned();
        let entry = self.expanded_tools.entry(tool_id.clone()).or_default();
        entry.script = !entry.script;
        entry.output = !entry.output;
        self.rebuild_expanded_tool(&tool_id);
        true
    }

    #[cfg(test)]
    pub fn message_count(&self) -> usize {
        self.messages.len()
    }

    #[doc(hidden)]
    pub fn prepared_rows(&mut self, start: usize) -> Vec<maki_lua::TranscriptRow> {
        self.row_cache.rows(&self.messages, start)
    }

    #[doc(hidden)]
    pub fn view_pending(&self) -> bool {
        self.view_state.pending.is_some()
    }

    #[cfg(test)]
    pub fn message_at(&self, index: usize) -> Option<&DisplayMessage> {
        self.messages.get(index)
    }

    pub fn has_user_message(&self) -> bool {
        self.messages.iter().any(|m| m.role == DisplayRole::User)
    }

    pub fn last_message_text(&self) -> &str {
        self.messages.last().map(|m| m.text.as_str()).unwrap_or("")
    }

    #[cfg(test)]
    pub fn last_message_is_plan(&self) -> bool {
        self.messages.last().is_some_and(|m| m.plan_path.is_some())
    }

    #[cfg(test)]
    pub fn last_message_role(&self) -> Option<&DisplayRole> {
        self.messages.last().map(|m| &m.role)
    }

    #[cfg(test)]
    pub fn rebake_requested_gen(&self, tool_id: &str) -> Option<u64> {
        self.rebake_requested.get(tool_id).copied()
    }

    #[cfg(test)]
    pub fn snapshot_gen_of(&self, tool_id: &str) -> Option<u64> {
        self.current_snapshot_gen(tool_id)
    }

    #[cfg(test)]
    pub fn streaming_text_is_empty(&self) -> bool {
        self.streaming_text.is_empty()
    }

    #[cfg(test)]
    pub fn streaming_thinking_is_empty(&self) -> bool {
        self.streaming_thinking.is_empty()
    }

    #[cfg(test)]
    pub fn tool_turn_usage(&self, tool_id: &str) -> Option<&str> {
        self.messages.iter().rev().find_map(|msg| match &msg.role {
            DisplayRole::Tool(tool) if tool.id == tool_id => msg.turn_usage.as_deref(),
            _ => None,
        })
    }

    #[cfg(test)]
    pub fn tool_annotation(&self, tool_id: &str) -> Option<&str> {
        self.messages.iter().rev().find_map(|msg| match &msg.role {
            DisplayRole::Tool(tool) if tool.id == tool_id => msg.annotation.as_deref(),
            _ => None,
        })
    }

    pub fn set_prompt_progress(&mut self, progress: Option<PromptProgress>) {
        self.prompt_progress = progress;
    }

    pub fn clear_prompt_progress(&mut self) {
        self.prompt_progress = None;
    }

    pub fn flush(&mut self) {
        self.flush_thinking();
        self.prompt_progress = None;
        if !self.streaming_text.is_empty() {
            self.messages.push(DisplayMessage::new(
                DisplayRole::Assistant,
                self.streaming_text.take_all(),
            ));
        }
    }

    fn layout(&self) -> Layout<'_> {
        Layout::new(&self.cache, self.viewport_width)
    }

    /// Positive scrolls up. Clamping is immediate rather than deferred to the
    /// next `view`, so scrolling back up starts from the bottom row and not
    /// from wherever an overscroll left the position.
    pub fn scroll(&mut self, delta: i32) {
        let rows = delta.unsigned_abs();
        let layout = self.layout();
        let moved = if delta >= 0 {
            layout.retreat(self.scroll, rows)
        } else {
            layout.advance(self.scroll, rows)
        };
        let clamped = moved.min(layout.bottom(self.viewport_height));
        self.scroll_to(clamped);
    }

    /// Always unpins, and the next `view` re-pins if this lands on the
    /// bottom line.
    fn scroll_to(&mut self, pos: ScrollPos) {
        self.scroll = pos;
        self.auto_scroll = false;
    }

    pub fn auto_scroll(&self) -> bool {
        self.auto_scroll
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll_to(ScrollPos::default());
    }

    pub fn enable_auto_scroll(&mut self) {
        self.auto_scroll = true;
    }

    pub fn scroll_to_segment(&mut self, segment_index: usize) {
        if let Some(key) = self.cache.get(segment_index).and_then(|seg| seg.group) {
            self.expand_group(key);
        }
        self.scroll_to(ScrollPos {
            seg: segment_index,
            row: 0,
        });
    }

    /// Backs `maki.fn.winrestview`, the one caller that still speaks in
    /// document rows.
    pub fn scroll_to_row(&mut self, doc_row: u32) {
        self.scroll_to(self.layout().at_row(doc_row));
    }

    pub fn restore_scroll(&mut self, scroll: ScrollPos, auto_scroll: bool) {
        self.scroll = scroll;
        self.auto_scroll = auto_scroll;
    }

    pub fn set_highlight_segment(&mut self, idx: Option<usize>) {
        self.highlight_segment = idx;
    }

    pub fn half_page(&self) -> i32 {
        self.viewport_height as i32 / 2
    }

    pub fn page(&self) -> i32 {
        self.viewport_height.max(1) as i32
    }

    pub fn set_accent(&mut self, color: ratatui::style::Color) {
        self.accent.set(color);
    }

    /// {col} is the screen column, for the right-aligned move hint.
    pub fn handle_click(&mut self, row: u16, col: u16, area: Rect) -> ClickOutcome {
        self.tool_target_at(row, col, area)
            .unwrap_or_else(|| self.toggle_click(row, area))
    }

    /// The click a row takes when it targets no task, for a moved row whose
    /// task is gone.
    pub fn toggle_click(&mut self, row: u16, area: Rect) -> ClickOutcome {
        if self.toggle_at(row, area) {
            ClickOutcome::Handled
        } else {
            ClickOutcome::None
        }
    }

    /// A moved row opens its task from anywhere on it. On a running row only
    /// the hint moves that one call, so the rest of the row keeps its clicks.
    fn tool_target_at(&self, row: u16, col: u16, area: Rect) -> Option<ClickOutcome> {
        if area.height == 0 {
            return None;
        }
        let pos = self
            .layout()
            .advance(self.scroll, u32::from(row.saturating_sub(area.y)));
        if pos.seg >= self.live_start {
            return None;
        }
        let seg = self.cache.get(pos.seg)?;
        let tool_id = seg.tool_id.as_deref()?;
        let msg = self.find_tool_msg(tool_id)?;
        if let Some(badge) = &msg.background {
            return Some(ClickOutcome::OpenTask(badge.id.clone()));
        }
        let col = col.checked_sub(area.x + seg.gutter_cols(area.width))?;
        (pos.row == 0 && hint_columns(seg.lines().first()?)?.contains(&col))
            .then(|| ClickOutcome::MoveCall(tool_id.to_owned()))
    }

    fn toggle_at(&mut self, row: u16, area: Rect) -> bool {
        if area.height == 0 {
            return false;
        }
        let pos = self
            .layout()
            .advance(self.scroll, u32::from(row.saturating_sub(area.y)));
        let width = self.viewport_width;
        if pos.seg >= self.live_start {
            return self.try_toggle_live_thinking(pos);
        }
        let Some(seg) = self.cache.get(pos.seg) else {
            return false;
        };
        if !seg.images.is_empty() && pos.row >= seg.text_height(width) {
            return false;
        }
        let group_key = seg.group;
        if let Some(key) = group_key {
            return self.toggle_group(key);
        }
        let Some(tool_id) = seg.tool_id.as_deref() else {
            return self.try_toggle_cached_thinking(pos.seg, width)
                || self.try_toggle_cached_notice(pos.seg, width);
        };
        // A moved row unfolds in its task's tab, not here.
        if self
            .find_tool_msg(tool_id)
            .is_some_and(|msg| msg.background.is_some())
        {
            return false;
        }

        if self.has_snapshot(tool_id) {
            let buf_row = seg
                .source_line_at(pos.row, width)
                .map_or(0, |l| seg.buf_row(l));
            if self.tool_in_progress(tool_id) {
                self.lua_event_handle
                    .request_click(tool_id.to_owned(), buf_row);
                return true;
            }
            // Recorded even when the warm path serves the click: theme
            // rebake and session restore replay the full sequence.
            self.lua_clicks
                .entry(tool_id.to_owned())
                .or_default()
                .push(buf_row);
            let item = self.lua_restore_item(tool_id).map(|mut item| {
                item.clicks = self.lua_clicks[tool_id].clone();
                item
            });
            let Some(tx) = self.restore_event_tx.clone() else {
                return true;
            };
            let eh = &self.lua_event_handle;
            // Watching the buf means a runtime-side warm click would be
            // visible here, so try the fast path; the fallback item lets
            // the runtime degrade to restore+replay if its cache is cold.
            // Without the buf only a fresh restore can show the result.
            match (self.watching(tool_id), item) {
                (true, Some(item)) => {
                    eh.request_click_with_fallback(tool_id.to_owned(), buf_row, item, tx);
                }
                (true, None) => eh.request_click(tool_id.to_owned(), buf_row),
                (false, Some(item)) => eh.request_restore(item, tx),
                (false, None) => {}
            }
            return true;
        }

        let exp = self
            .expanded_tools
            .get(tool_id)
            .copied()
            .unwrap_or_default();
        if !seg.truncation.any() && !exp.any() {
            return false;
        }
        let tool_id = tool_id.to_owned();
        let truncation = seg.truncation;

        let entry = self.expanded_tools.entry(tool_id.clone()).or_default();
        if truncation.output || entry.output {
            entry.output = !entry.output;
        } else if truncation.script || entry.script {
            entry.script = !entry.script;
        }
        self.rebuild_expanded_tool(&tool_id);
        true
    }

    fn toggle_group(&mut self, key: usize) -> bool {
        if self.view_state.group_at(key).is_none() {
            return false;
        }
        let expanding = if self.expanded_groups.remove(&key) {
            false
        } else {
            self.expanded_groups.insert(key);
            true
        };
        let was_pinned = self.auto_scroll;
        self.view_state.force_full = true;
        self.view_state.reason = VIEW_TOGGLE;
        self.view_state.mark_dirty(key);
        if expanding {
            self.view_state.live_group = None;
            if was_pinned {
                self.auto_scroll = false;
            }
        }
        true
    }

    fn expand_group(&mut self, key: usize) {
        if self.expanded_groups.contains(&key) || self.view_state.group_at(key).is_none() {
            return;
        }
        self.expanded_groups.insert(key);
        self.view_state.force_full = true;
        self.view_state.reason = VIEW_TOGGLE;
        self.view_state.mark_dirty(key);
        self.view_state.live_group = None;
    }

    fn rebuild_expanded_tool(&mut self, tool_id: &str) {
        if segment::is_instruction_segment(tool_id) {
            if let Some(parent_id) = segment::instruction_parent(tool_id)
                && let Some(blocks) = self.get_instructions_for_tool(parent_id)
            {
                self.upsert_instruction_segment(parent_id, &blocks);
            }
        } else {
            self.rebuild_tool_segment(tool_id);
        }
    }

    fn get_instructions_for_tool(&self, tool_id: &str) -> Option<Vec<InstructionBlock>> {
        let msg = self
            .messages
            .iter()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))?;
        msg.tool_output.as_deref()?.owned_instructions()
    }

    /// Drains the highlight worker, every live tool buffer and the finished
    /// image decodes. These used to run inside [`Self::view`], which is why a
    /// running tool had to claim it was animating: it was the only way to keep
    /// them fed.
    pub fn tick(&mut self) -> Dirty {
        let mut dirty = self.drain_highlights() | self.poll_live_bufs() | self.refresh_images();
        if self.view.is_some() || self.view_state.pending.is_some() {
            dirty |= self.poll_view_layout();
        }
        if self.show_idle_splash() {
            dirty |= self.idle_splash.poll_update(update::latest_version());
        }
        dirty
    }

    pub fn cadence(&self) -> Cadence {
        let smooth = self.streaming_text.is_animating()
            || self.accent.is_animating()
            || self.cache.segments().iter().any(Segment::reveals_animating)
            || (self.streaming_thinking.is_animating()
                && self.live_thinking_rows_shown()
                && thinking::reveals_text(self.thinking_lines, self.live_thinking_expanded));
        Cadence::any([
            // A running tool draws a spinner, and so may a moved row. Its
            // output arriving is data, and `tick` reports that separately.
            Cadence::when(
                self.in_progress_count() > 0
                    || self
                        .cache
                        .segments()
                        .iter()
                        .any(|seg| !seg.spinner_lines.is_empty()),
                Cadence::SPINNER,
            ),
            // A live thought draws the group summary's spinner.
            Cadence::when(self.live_thought_spins(), Cadence::SPINNER),
            // A moved row's elapsed time only changes once a second, and it
            // may tick for hours.
            self.elapsed_due().map_or(Cadence::IDLE, Cadence::clock),
            Cadence::when(smooth, Cadence::SMOOTH),
            Cadence::when(self.show_idle_splash(), self.idle_splash.cadence()),
        ])
    }

    fn show_idle_splash(&self) -> bool {
        self.messages.is_empty()
            && self.streaming_thinking.is_empty()
            && self.streaming_text.is_empty()
    }

    /// A resume can come back to a terminal whose font size changed while we
    /// were suspended, and the picker caches those cell metrics, so rebuild it
    /// and drop every protocol encoded against the old ones.
    fn refresh_images(&mut self) -> Dirty {
        let generation = terminal_image::generation();
        if generation == self.image_generation {
            return Dirty::any(
                self.cache
                    .segments_mut()
                    .iter_mut()
                    .map(Segment::poll_images),
            );
        }
        self.image_generation = generation;
        self.image_picker = terminal_image::picker(self.inline_images);
        for seg in self.cache.segments_mut() {
            seg.release_images();
        }
        Dirty::YES
    }

    /// Rebuilding an encoded protocol costs a decode, a resize and, on kitty, a
    /// retransmit of megabytes. Releasing exactly at the viewport edge would
    /// make a one row scroll thrash, so segments just outside keep theirs.
    fn release_images_outside(&mut self, last_drawn: usize) {
        let keep = self.scroll.seg.saturating_sub(IMAGE_KEEP_MARGIN_SEGMENTS)
            ..=last_drawn.saturating_add(IMAGE_KEEP_MARGIN_SEGMENTS);
        for (i, seg) in self.cache.segments_mut().iter_mut().enumerate() {
            if !keep.contains(&i) {
                seg.release_images();
            }
        }
    }

    pub fn view(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        has_selection: bool,
        images_visible: bool,
        lua_commands: &[LuaCommandInfo],
    ) {
        self.viewport_height = area.height;
        let width = area.width.saturating_sub(1);
        let theme_gen = theme::generation();
        let theme_changed = self.theme_generation != theme_gen;
        let needs_reflow = self.viewport_width != width || theme_changed;
        if needs_reflow {
            if self.viewport_width != width && self.view.is_some() {
                self.view_state.force_full = true;
                self.view_state.reason = VIEW_RESIZE;
            }
            self.viewport_width = width;
            self.theme_generation = theme_gen;
        }
        if theme_changed {
            self.rebake_stale_snapshots(theme_gen);
        }

        // Last frame's streaming segments go first. Otherwise a message that
        // `flush` just committed would be built after them and show up twice.
        self.cache.truncate(self.live_start);
        if self.show_idle_splash() {
            let accent = self.accent.resolve();
            self.idle_splash
                .render(area, frame.buffer_mut(), accent, lua_commands);
            return;
        }

        if needs_reflow {
            self.cache.mark_all_stale();
            let thinking = thinking_style();
            let assistant = assistant_style();
            self.streaming_thinking.set_style(
                thinking.label,
                thinking.text_style,
                thinking.label_style(),
            );
            self.streaming_text.set_style(
                self.labels.assistant_prefix(),
                assistant.text_style,
                assistant.label_style(),
            );
        }
        self.rebuild_line_cache();
        if needs_reflow {
            self.rebake_view_summaries();
        }
        self.rebuild_live_segments(width);
        // After the live segments, so a summary that `rebuild_live_segments`
        // just pushed gets the current spinner frame instead of frame zero.
        if self.in_progress_count() > 0 || self.elapsed_due().is_some() || self.live_thought_spins()
        {
            self.update_spinners();
        }

        // The reflow window is picked from `scroll` and the bottom pin, and
        // the reflow changes the heights both are derived from: resolve
        // before to aim the window, and after to place the result.
        self.resolve_scroll(has_selection);
        self.reflow_viewport(width);
        self.resolve_scroll(has_selection);
        // After the reflow, whose rebuilds bake every reveal in full.
        for seg in self.cache.segments_mut() {
            seg.tick_reveals();
        }

        let viewport = Rect::new(area.x, area.y, width, area.height);
        let mut cursor = RenderCursor::new(self.scroll.row, viewport);

        let mut last_drawn = self.scroll.seg;
        for (i, seg) in self
            .cache
            .segments_mut()
            .iter_mut()
            .enumerate()
            .skip(self.scroll.seg)
        {
            if cursor.past_bottom() {
                break;
            }
            let highlight = self.highlight_segment == Some(i);
            let style = if seg.tool_id.is_some() {
                Some(theme::current().tool_bg)
            } else if seg.msg_index.is_some_and(|idx| {
                self.messages
                    .get(idx)
                    .is_some_and(|m| matches!(&m.role, DisplayRole::User))
            }) {
                Some(theme::current().user_bg)
            } else {
                None
            };
            cursor.render_segment(seg, style, highlight, frame);
            for image in &mut seg.images {
                cursor.render_image(image, self.image_picker.as_ref(), images_visible, frame);
            }
            last_drawn = i;
        }
        self.release_images_outside(last_drawn);

        if let Some(pp) = self.prompt_progress
            && pp.total > 0
        {
            let ratio = pp.processed as f64 / pp.total as f64;
            let bar_width = (width as f64 * 0.1).round() as u16;
            let label = " Processing ";
            let label_width = label.len() as u16;
            let total_width = label_width + bar_width;
            let bar_x = area.x + width.saturating_sub(total_width);
            let bar_y = area.y + area.height.saturating_sub(1);
            let bar_area = Rect::new(bar_x, bar_y, total_width, 1);
            crate::components::progress_bar::render(
                frame,
                bar_area,
                &crate::components::progress_bar::ProgressBarConfig {
                    ratio,
                    style: theme::current().progress_bar,
                    cache_ratio: pp.cache as f64 / pp.total as f64,
                    cache_style: Style::new().fg(Color::Green),
                    label: Some(label),
                    label_style: Some(theme::current().tool_dim),
                    bar_width,
                },
            );
        }

        // Both walks are O(transcript) and a resize makes each one re-wrap
        // every segment it touches, so they stay behind the toggle that
        // decides whether anything is drawn from them.
        if scrollbar::is_enabled() {
            let layout = self.layout();
            let total_rows = layout.total_rows();
            if total_rows > u32::from(area.height) {
                render_vertical_scrollbar(frame, area, total_rows, layout.doc_row(self.scroll));
            }
        }
    }

    /// Same order and spacers as `rebuild_line_cache` builds once they flush,
    /// so a [`ScrollPos`] still points at the same text after the flush.
    fn rebuild_live_segments(&mut self, width: u16) {
        self.live_start = self.cache.len();
        self.push_uncovered_messages();
        let thinking_gutter = self.labels.gutter("", &thinking_style());
        let text_gutter = self
            .labels
            .gutter(&self.labels.assistant, &assistant_style());
        let width = message_body_width(text_gutter.as_ref(), width);
        if !self.streaming_thinking.is_empty() && self.live_thinking_rows_shown() {
            let collapsed = thinking::collapsed_view(
                thinking::tail_rows(self.thinking_lines, self.live_thinking_expanded),
                self.streaming_thinking.line_count(),
                CLICKABLE,
                |rows| {
                    self.streaming_thinking
                        .render_tail(rows, width)
                        .map(<[_]>::to_vec)
                },
            );
            let drawn_collapsed = collapsed.is_some();
            let lines =
                collapsed.unwrap_or_else(|| self.streaming_thinking.render_lines(width).to_vec());
            self.push_live_segment(lines, drawn_collapsed, thinking_gutter);
        }
        if !self.streaming_text.is_empty() {
            let lines = self.streaming_text.render_lines(width).to_vec();
            self.push_live_segment(lines, false, text_gutter);
        }
    }

    /// Flushed text has left the stream but waits for the view's reply, so it
    /// would vanish until then. Tools and thoughts wait, as the view may fold them.
    fn push_uncovered_messages(&mut self) {
        if self.view_state.items.is_empty() {
            return;
        }
        for i in self.view_state.covered()..self.messages.len() {
            if !matches!(
                self.messages[i].role,
                DisplayRole::Tool(_) | DisplayRole::Thinking
            ) {
                self.push_message_segment(i);
            }
        }
    }

    /// A view that claims the streaming thought in its last collapsed group
    /// keeps the host from drawing a standalone row for it.
    fn live_thinking_rows_shown(&self) -> bool {
        self.view_state.live_group.is_none()
    }

    fn live_thought_spins(&self) -> bool {
        !self.streaming_thinking.is_empty() && !self.live_thinking_rows_shown()
    }

    fn push_live_segment(
        &mut self,
        lines: Vec<Line<'static>>,
        collapsed: bool,
        gutter: Option<Span<'static>>,
    ) {
        self.cache.push_spacer_if_needed();
        let mut seg = Segment::with_lines(lines, None);
        seg.gutter = gutter;
        seg.truncation.output = collapsed;
        self.cache.push(seg);
    }

    pub fn scroll_pos(&self) -> ScrollPos {
        self.scroll
    }

    /// Where a click at `rel_row` rows into the viewport lands, as a place a
    /// resize cannot move.
    pub fn doc_pos_at(&self, rel_row: u16, col: u16) -> DocPos {
        let pos = self.layout().advance(self.scroll, u32::from(rel_row));
        DocPos {
            seg: pos.seg,
            row: pos.row,
            col,
        }
    }

    /// Walks at most a viewport worth of segments, so a live selection costs
    /// O(viewport) per frame rather than O(transcript).
    pub fn project_row(&self, pos: DocPos) -> RowPos {
        let at = ScrollPos {
            seg: pos.seg,
            row: pos.row,
        };
        if at < self.scroll {
            return RowPos::Above;
        }
        let rows = self.layout().rows_from(self.scroll, at);
        if rows >= u32::from(self.viewport_height) {
            RowPos::Below
        } else {
            RowPos::At(rows as u16)
        }
    }

    /// Backs `maki.fn.winsaveview`. The clamp matters: a pinned or restored
    /// scroll position can sit past the end until the next `view` resolves it
    /// against the current line count.
    pub fn win_view(&self) -> WinView {
        let layout = self.layout();
        let bottom = layout.bottom(self.viewport_height);
        WinView {
            scroll_top: layout.doc_row(layout.clamp(self.scroll.min(bottom))),
            line_count: layout.total_rows(),
            height: self.viewport_height,
            auto_scroll: self.auto_scroll,
        }
    }

    /// Built on demand rather than retained: a plain-text copy of the whole
    /// transcript, sitting beside the rendered one, was the second largest
    /// thing the panel held. Entry `i` must describe segment `i`, because
    /// `SearchAction::Select` feeds the index straight back to
    /// [`Self::scroll_to_segment`].
    pub fn segment_search_texts(&self) -> Vec<String> {
        let by_tool: HashMap<&str, &DisplayMessage> = self
            .messages
            .iter()
            .filter_map(|m| match &m.role {
                DisplayRole::Tool(t) => Some((t.id.as_str(), m)),
                _ => None,
            })
            .collect();
        let tool_text = |id: &str| match segment::instruction_parent(id) {
            Some(parent) => by_tool
                .get(parent)
                .and_then(|m| m.tool_output.as_deref())
                .and_then(ToolOutput::instructions)
                .map(instructions_search_text),
            None => by_tool.get(id).map(|m| search_text_for(m)),
        };
        self.cache
            .segments()
            .iter()
            .map(|seg| {
                if let Some(key) = seg.group {
                    return if self.expanded_groups.contains(&key) {
                        self.view_state
                            .group_at(key)
                            .map(|group| group.summary_text.clone())
                            .unwrap_or_default()
                    } else {
                        self.view_group_search_text(key)
                    };
                }
                match seg.tool_id.as_deref() {
                    Some(id) => tool_text(id),
                    None => seg
                        .msg_index
                        .and_then(|i| self.messages.get(i))
                        .map(|msg| message_search_text(msg, &self.labels)),
                }
                .unwrap_or_default()
            })
            .collect()
    }

    pub fn extract_selection_text(&self, sel: &Selection, msg_area: Rect) -> String {
        selection::extract_selection_text(&self.cache, self.viewport_width, sel, msg_area)
    }

    fn tool_in_progress(&self, tool_id: &str) -> bool {
        self.messages
            .iter()
            .rev()
            .find_map(|m| match &m.role {
                DisplayRole::Tool(t) if t.id == tool_id => Some(t.status),
                _ => None,
            })
            .is_some_and(|s| s == ToolStatus::InProgress)
    }

    fn watching(&self, tool_id: &str) -> bool {
        self.watched_bufs.iter().any(|(id, _)| id == tool_id)
    }

    fn stop_watching(&mut self, tool_id: &str) {
        self.watched_bufs.retain(|(id, _)| id != tool_id);
    }

    /// Files {id}'s buf by what its row is now, after flushing its last
    /// lines: in `live_bufs` while the row [streams](DisplayMessage::streams),
    /// else last in the capped watched set. Whatever changes whether a row
    /// streams calls this, so a buf is live exactly while its call writes
    /// to it: none outlives its call, and no cap evicts one still in use.
    /// Returns whether {id} had a buf.
    fn sync_buf(&mut self, id: &str) -> bool {
        let watch = self.live_bufs.remove(id).or_else(|| {
            let pos = self
                .watched_bufs
                .iter()
                .position(|(watched, _)| watched == id)?;
            self.watched_bufs.remove(pos).map(|(_, watch)| watch)
        });
        let Some(mut watch) = watch else {
            return false;
        };
        if let Some(snapshot) = watch.changed() {
            self.store_snapshot(id, snapshot, false, None);
        }
        if self.find_tool_msg(id).is_some_and(DisplayMessage::streams) {
            self.live_bufs.insert(id.to_owned(), watch);
        } else {
            self.watched_bufs.push_back((id.to_owned(), watch));
            if self.watched_bufs.len() > WARM_TOOL_CAP {
                self.watched_bufs.pop_front();
            }
        }
        true
    }

    fn has_snapshot(&self, tool_id: &str) -> bool {
        self.messages
            .iter()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
            .is_some_and(|m| m.render_snapshot.is_some())
    }

    fn lua_restore_item(&self, tool_id: &str) -> Option<maki_lua::RestoreItem> {
        let msg = self
            .messages
            .iter()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))?;
        self.restore_item_for(msg, self.theme_generation)
    }

    fn restore_item_for(
        &self,
        msg: &DisplayMessage,
        theme_gen: u64,
    ) -> Option<maki_lua::RestoreItem> {
        let mut item = crate::chat::restore_item_for(msg, self.tool_output_lines, theme_gen)?;
        self.stamp_chat(&mut item);
        Some(item)
    }

    /// Re-restores every snapshot still painted with old-theme colors.
    /// Replies carry a generation so stale ones can't overwrite fresher colors.
    fn rebake_stale_snapshots(&mut self, current_gen: u64) {
        let Some(tx) = self.restore_event_tx.clone() else {
            return;
        };
        let eh = &self.lua_event_handle;
        self.rebake_requested.retain(|_, g| *g >= current_gen);
        let mut requested = Vec::new();
        for msg in &self.messages {
            let DisplayRole::Tool(role) = &msg.role else {
                continue;
            };
            if !self.should_request_rebake(
                &role.id,
                msg.snapshot_is_stale(current_gen),
                current_gen,
            ) {
                continue;
            }
            if let Some(mut item) = self.restore_item_for(msg, current_gen) {
                item.clicks = self.lua_clicks.get(&role.id).cloned().unwrap_or_default();
                eh.request_restore(item, tx.clone());
                requested.push(role.id.clone());
            }
        }
        for id in requested {
            // The watched buf still carries old-theme lines; clicks in
            // the rebake window must go through restore, not warm.
            self.stop_watching(&id);
            self.rebake_requested.insert(id, current_gen);
        }
    }

    fn should_request_rebake(&self, tool_id: &str, stale: bool, current_gen: u64) -> bool {
        stale && self.rebake_requested.get(tool_id) != Some(&current_gen)
    }

    /// Live snapshots (`None`) get the panel's current generation.
    /// Re-bake replies are monotonic: drop if something newer landed.
    fn resolve_snapshot_gen(&self, tool_id: &str, incoming: Option<u64>) -> Option<u64> {
        let Some(incoming_gen) = incoming else {
            return Some(self.theme_generation);
        };
        match self.current_snapshot_gen(tool_id) {
            Some(applied) if applied > incoming_gen => None,
            _ => Some(incoming_gen),
        }
    }

    fn current_snapshot_gen(&self, tool_id: &str) -> Option<u64> {
        self.messages
            .iter()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
            .map(|m| m.snapshot_theme_gen)
    }

    fn store_snapshot(
        &mut self,
        tool_id: &str,
        snapshot: BufferSnapshot,
        is_header: bool,
        theme_gen: Option<u64>,
    ) {
        if theme_gen.is_some() {
            // A generation only comes with restore replies. The restore
            // superseded the old live view (and evicted the runtime's
            // warm handle), so its buf must not overwrite this snapshot.
            self.stop_watching(tool_id);
        }
        let Some(applied_gen) = self.resolve_snapshot_gen(tool_id, theme_gen) else {
            return;
        };
        if let Some(msg) = self.find_tool_msg_mut(tool_id) {
            if is_header {
                replace_header(&mut msg.text, &snapshot.first_line_text());
                msg.render_header = Some(snapshot);
            } else {
                truncate_to_header(&mut msg.text);
                msg.render_snapshot = Some(snapshot);
            }
            msg.snapshot_theme_gen = applied_gen;
            self.rebuild_tool_segment(tool_id);
        } else {
            warn!(
                tool_id,
                is_header, "snapshot dropped: no tool message with this id"
            );
        }
    }

    fn find_tool_msg(&self, tool_id: &str) -> Option<&DisplayMessage> {
        self.messages
            .iter()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
    }

    fn find_tool_msg_mut(&mut self, tool_id: &str) -> Option<&mut DisplayMessage> {
        self.messages
            .iter_mut()
            .rfind(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
    }

    fn rctx(&self) -> RenderCtx<'_> {
        RenderCtx {
            started_at: self.started_at,
            width: body_width(self.viewport_width),
            tool_output_lines: &self.tool_output_lines,
        }
    }

    /// A buf that comes before its row stays live until the row settles it,
    /// see [`Self::sync_buf`]. A part's tab registers the same buf again on
    /// every report.
    pub fn register_live_buf(&mut self, id: String, body: Arc<SharedBuf>) {
        self.stop_watching(&id);
        self.live_bufs.insert(id.clone(), BufWatch::new(body));
        if self.find_tool_msg(&id).is_some() {
            self.sync_buf(&id);
        }
    }

    /// Snapshots are baked at the last width `view` saw, and a resize
    /// invalidates every segment anyway (see `width_changed` in `view`), so
    /// polling ahead of the frame that reflows them is safe.
    fn poll_live_bufs(&mut self) -> Dirty {
        let updated: Vec<_> = self
            .live_bufs
            .iter_mut()
            .chain(
                self.watched_bufs
                    .iter_mut()
                    .map(|(id, watch)| (&*id, watch)),
            )
            .filter_map(|(id, watch)| watch.changed().map(|snapshot| (id.clone(), snapshot)))
            .collect();
        let dirty = Dirty::from(!updated.is_empty());
        for (tool_id, snapshot) in updated {
            self.store_snapshot(&tool_id, snapshot, false, None);
        }
        dirty
    }

    fn build_tool_segment_lines(
        msg: &DisplayMessage,
        status: ToolStatus,
        rctx: &RenderCtx,
        exp: SectionFlags,
    ) -> ToolLines {
        let mut tl = build_tool_lines(msg, status, rctx, exp);
        if let Some(header) = tl.lines.first_mut() {
            let running = status == ToolStatus::InProgress;
            let hint = (msg.movable && running).then_some(MOVABLE_HINT);
            let usage = msg
                .turn_usage
                .as_deref()
                .filter(|_| msg.timestamp.is_some());
            append_right_info(header, hint, usage, msg.timestamp.as_deref(), rctx.width);
        }
        tl
    }

    fn flush_thinking(&mut self) {
        if self.streaming_thinking.is_empty() {
            return;
        }
        let mut msg =
            DisplayMessage::new(DisplayRole::Thinking, self.streaming_thinking.take_all());
        msg.thinking_expanded = mem::take(&mut self.live_thinking_expanded);
        self.messages.push(msg);
    }

    fn try_toggle_live_thinking(&mut self, pos: ScrollPos) -> bool {
        // Thinking is always the first live segment, so it sits right after
        // the spacer that separates it from whatever came before.
        let thinking_seg = self.live_start + usize::from(self.live_start > 0);
        if pos.seg != thinking_seg || self.streaming_thinking.is_empty() {
            return false;
        }
        let drawn_collapsed = self.cache.get(pos.seg).is_some_and(|s| s.truncation.output);
        if !thinking::click_toggles(self.live_thinking_expanded, drawn_collapsed) {
            return false;
        }
        self.live_thinking_expanded = !self.live_thinking_expanded;
        true
    }

    fn try_toggle_cached_thinking(&mut self, seg_idx: usize, width: u16) -> bool {
        let Some(seg) = self.cache.get(seg_idx) else {
            return false;
        };
        let drawn_collapsed = seg.truncation.output;
        let Some(msg) = seg
            .msg_index
            .and_then(|idx| self.messages.get_mut(idx))
            .filter(|m| matches!(m.role, DisplayRole::Thinking))
        else {
            return false;
        };
        if !thinking::click_toggles(msg.thinking_expanded, drawn_collapsed) {
            return false;
        }
        msg.thinking_expanded = !msg.thinking_expanded;
        self.reflow_text_segment(seg_idx, width);
        true
    }

    fn try_toggle_cached_notice(&mut self, seg_idx: usize, width: u16) -> bool {
        let msg_index = self.cache.get(seg_idx).and_then(|seg| seg.msg_index);
        let Some(msg) = msg_index
            .and_then(|idx| self.messages.get_mut(idx))
            .filter(|m| matches!(m.role, DisplayRole::Notice) && m.detail.is_some())
        else {
            return false;
        };
        msg.detail_expanded = !msg.detail_expanded;
        self.reflow_text_segment(seg_idx, width);
        true
    }

    fn elapsed_due(&self) -> Option<Duration> {
        self.cache
            .segments()
            .iter()
            .filter_map(Segment::elapsed_due)
            .min()
    }

    fn update_spinners(&mut self) {
        let spinner_span = Span::styled(
            spinner_str(self.started_at.elapsed().as_millis()),
            theme::current().spinner,
        );
        for seg in self.cache.segments_mut() {
            seg.update_spinners(&spinner_span);
            seg.update_elapsed();
        }
    }

    fn drain_highlights(&mut self) -> Dirty {
        let mut dirty = Dirty::NO;
        while let Some(result) = self.hl_worker.try_recv() {
            if let Some(seg) = self
                .cache
                .segments_mut()
                .iter_mut()
                .find(|s| s.matches_pending_highlight(result.id))
            {
                seg.apply_highlight_result(result.lines);
                dirty = Dirty::YES;
            }
        }
        dirty
    }

    fn rebuild_tool_segment(&mut self, tool_id: &str) {
        let Some(msg_index) = self
            .messages
            .iter()
            .rposition(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
        else {
            return;
        };
        self.refresh_view_row(msg_index);
        self.rebuild_tool_row(msg_index);
    }

    fn refresh_view_row(&mut self, index: usize) -> bool {
        if self.view.is_none() {
            return false;
        }
        let changed = self.row_cache.refresh(&self.messages, index);
        if changed {
            self.view_state.mark_dirty(index);
        }
        changed
    }

    fn rebuild_tool_row(&mut self, msg_index: usize) {
        let msg = &self.messages[msg_index];
        let DisplayRole::Tool(t) = &msg.role else {
            return;
        };
        let status = t.status;
        let Some(seg_idx) = self.cache.find_by_tool_id(&t.id) else {
            return;
        };
        let tool_id = t.id.clone();
        let exp = self
            .expanded_tools
            .get(&tool_id)
            .copied()
            .unwrap_or_default();
        let rctx = self.rctx();
        let tl = Self::build_tool_segment_lines(msg, status, &rctx, exp);
        let instructions = msg
            .tool_output
            .as_deref()
            .and_then(|o| o.owned_instructions());
        let seg = self.cache.get_mut(seg_idx).unwrap();
        seg.update_with_reuse(tl, &self.hl_worker);
        seg.sync_reveals(self.streaming_text.ms_per_char());
        seg.set_images(message_images(msg));
        if let Some(blocks) = instructions {
            self.upsert_instruction_segment(&tool_id, &blocks);
        }
    }

    fn rebuild_line_cache(&mut self) {
        if self.view.is_some() && !self.view_state.inactive() {
            self.rebuild_view();
            return;
        }
        self.rebuild_full_rows();
    }

    fn rebuild_full_rows(&mut self) {
        let start = self.cache.msg_count();
        if !self.cache.needs_rebuild(self.messages.len()) {
            return;
        }
        for i in start..self.messages.len() {
            self.push_message_segment(i);
        }
        self.cache.mark_built(self.messages.len());
    }

    fn push_message_segment(&mut self, i: usize) {
        let msg = &self.messages[i];
        if let DisplayRole::Tool(t) = &msg.role {
            let exp = self.expanded_tools.get(&t.id).copied().unwrap_or_default();
            let status = t.status;
            let tl = Self::build_tool_segment_lines(msg, status, &self.rctx(), exp);
            let id = t.id.clone();
            self.cache.push_spacer_if_needed();
            let mut seg = Segment::with_tool(id.clone());
            seg.apply_highlight(tl, &self.hl_worker);
            seg.sync_reveals(self.streaming_text.ms_per_char());
            seg.set_images(message_images(msg));
            self.cache.push(seg);
            self.cache.reserve_instructions(&id);

            let blocks = msg
                .tool_output
                .as_deref()
                .and_then(|o| o.owned_instructions());
            if let Some(blocks) = blocks {
                self.upsert_instruction_segment(&id, &blocks);
            }
        } else {
            let view = message_view(msg, &self.labels, self.thinking_lines, self.viewport_width);
            self.cache.push_spacer_if_needed();
            let mut seg = Segment::with_lines(view.lines, Some(i));
            seg.gutter = view.gutter;
            seg.truncation.output = view.collapsed;
            seg.set_images(message_images(msg));
            self.cache.push(seg);
        }
    }

    /// Builds from the last applied layout when it still covers the
    /// transcript, and otherwise asks the view for a suffix or a full one.
    /// Until the first reply lands the full transcript stands in.
    fn rebuild_view(&mut self) {
        let Some(view) = self.view.clone() else {
            return;
        };
        if self.messages.is_empty() {
            return;
        }
        if self.view_state.pending.is_some() {
            if self.view_state.items.is_empty() {
                self.rebuild_full_rows();
            }
            return;
        }
        let dirty = self.view_state.dirty_from.take();
        let covered = self.view_state.covered();
        let appended = self.messages.len() > covered
            && self.view_state.stalled_at != Some(self.messages.len());
        let explicit = self.view_state.reason;
        let force = self.view_state.force_full;
        if dirty.is_none() && !appended && !force && explicit.is_empty() {
            if self.view_state.items.is_empty() {
                self.rebuild_full_rows();
            }
            return;
        }
        let had_layout = !self.view_state.items.is_empty();
        let full = force || !had_layout || !self.view_state.incremental || !explicit.is_empty();
        let start = if full {
            0
        } else {
            match dirty.into_iter().chain(appended.then_some(covered)).min() {
                Some(first) => self.view_state.suffix_start(first),
                None => {
                    self.rebuild_full_rows();
                    return;
                }
            }
        };
        let reason = if !explicit.is_empty() {
            explicit
        } else if !had_layout {
            VIEW_LOAD
        } else if dirty.is_some() {
            VIEW_UPDATE
        } else {
            VIEW_APPEND
        };
        self.view_state.reason = "";
        self.request_view_layout(&view, start, reason);
        if self.view_state.items.is_empty() {
            self.rebuild_full_rows();
        }
    }

    fn request_view_layout(&mut self, view: &Arc<str>, start: usize, reason: &'static str) {
        if start >= self.messages.len() {
            return;
        }
        let rows = self.row_cache.rows(&self.messages, start);
        let end = start + rows.len();
        let expanded = self
            .view_state
            .groups
            .iter()
            .filter(|group| self.expanded_groups.contains(&group.start_msg))
            .map(|group| group.id.clone())
            .collect();
        let ctx = TranscriptCtx {
            view: Arc::clone(view),
            start: start + 1,
            width: body_width(self.viewport_width),
            reason,
            live_thinking: !self.streaming_thinking.is_empty(),
            session_id: self.session_id().map(|id| id.to_string()),
            task_id: self.task_id().map(ToString::to_string),
            expanded,
        };
        let generation = self.view_state.generation;
        let rx = self
            .lua_event_handle
            .request_transcript_layout(ctx, Arc::new(rows));
        self.view_state.pending = Some(PendingView {
            rx,
            start,
            end,
            generation,
        });
        self.view_state.force_full = false;
        self.view_state.stalled_at = None;
    }

    fn poll_view_layout(&mut self) -> Dirty {
        let reply = match self.view_state.pending.as_mut() {
            Some(pending) => match pending.rx.try_recv() {
                Ok(reply) => Some(reply),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => return Dirty::NO,
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => None,
            },
            None => return Dirty::NO,
        };
        let PendingView {
            start,
            end,
            generation,
            ..
        } = self.view_state.pending.take().expect("pending view layout");
        if generation != self.view_state.generation {
            return Dirty::NO;
        }
        match reply {
            Some(reply) => self.apply_view_reply(reply, start, end),
            None => self.view_layout_failed(ViewFailure::HostGone),
        }
    }

    fn apply_view_reply(
        &mut self,
        reply: TranscriptLayoutReply,
        start: usize,
        end: usize,
    ) -> Dirty {
        let items = match reply {
            TranscriptLayoutReply::Layout(items) => {
                self.view_state.failures = 0;
                self.view_state.stalled_at = None;
                self.view_problem = None;
                self.view_problem_reported = false;
                items
            }
            TranscriptLayoutReply::Declined => {
                self.abandon_view_layout();
                return Dirty::YES;
            }
            TranscriptLayoutReply::Missing => {
                return self.view_layout_failed(ViewFailure::Missing);
            }
            TranscriptLayoutReply::Invalid(why) | TranscriptLayoutReply::Failed(why) => {
                return self.view_layout_failed(ViewFailure::Reported(why));
            }
        };
        let dirty = self.view_state.dirty_from.take();
        let seg_start = self.view_state.segment_start_for(start, self.cache.len());
        self.cache.truncate_for_rebuild(seg_start, start);
        self.view_state.items.retain(|item| item.end_msg < start);
        self.view_state.groups.retain(|group| group.end_msg < start);
        self.view_state.live_group = None;
        for item in items {
            self.push_view_item(item);
        }
        if let Some(dirty) = dirty {
            self.view_state.mark_dirty(dirty);
        }
        self.cache.mark_built(end);
        self.live_start = self.cache.len();
        Dirty::YES
    }

    fn view_layout_failed(&mut self, failure: ViewFailure) -> Dirty {
        self.view_state.failures += 1;
        self.view_state.dirty_from = None;
        self.view_state.reason = "";
        self.view_state.stalled_at = Some(self.messages.len());
        let missing = matches!(&failure, ViewFailure::Missing);
        let disable = missing || self.view_state.failures >= MAX_VIEW_FAILURES;
        if disable || self.view_state.items.is_empty() {
            self.abandon_view_layout();
        }
        if !self.view_problem_reported {
            let view = self.view.as_deref().unwrap_or_default();
            let problem = match failure {
                ViewFailure::Missing => VIEW_PROBLEM_FORMAT
                    .replace("{view}", view)
                    .replace("{problem}", MISSING_VIEW_PROBLEM),
                ViewFailure::HostGone => VIEW_PROBLEM_FORMAT
                    .replace("{view}", view)
                    .replace("{problem}", HOST_GONE_PROBLEM),
                ViewFailure::Reported(why) => why,
            };
            self.view_problem = Some(problem);
            self.view_problem_reported = true;
        }
        if disable {
            self.view_state.disabled = true;
            self.view_problem_reported = false;
        }
        Dirty::YES
    }

    fn abandon_view_layout(&mut self) {
        self.view_state.items.clear();
        self.view_state.groups.clear();
        self.view_state.live_group = None;
        self.view_state.dirty_from = None;
        self.view_state.stalled_at = Some(self.messages.len());
        self.expanded_groups.clear();
        self.cache.clear();
        self.rebuild_full_rows();
        self.live_start = self.cache.len();
    }

    fn push_view_item(&mut self, item: TranscriptItem) {
        let (start_msg, end_msg) = view::item_bounds(&item);
        let seg_start = self.cache.len();
        if let Some(group) = view::group(&item) {
            self.cache.push_spacer_if_needed();
            let summary_seg = self.cache.len();
            let lines = view::snapshot_lines(&group.body);
            let gutter = view::group_gutter(group.gutter.as_deref(), &group.gutter_style);
            let expanded = self.expanded_groups.contains(&start_msg);
            let live = group.live && !expanded;
            self.cache.push(Segment::summary(
                Some(start_msg),
                lines,
                gutter,
                group.gutter_spins,
            ));
            self.view_state.groups.push(view::ViewGroup {
                id: group.id.clone(),
                start_msg,
                end_msg,
                summary_seg,
                body: group.body.clone(),
                summary_text: view::snapshot_text(&group.body),
                gutter: group.gutter.clone(),
                gutter_style: group.gutter_style.clone(),
            });
            if live {
                self.view_state.live_group = Some(start_msg);
            }
            if expanded {
                for msg in start_msg..=end_msg {
                    self.push_message_segment(msg);
                }
            }
        } else {
            self.push_message_segment(start_msg);
        }
        self.view_state.record_item(start_msg, end_msg, seg_start);
    }

    fn rebake_view_summaries(&mut self) {
        let rebakes: Vec<(usize, Vec<Line<'static>>, Span<'static>)> = self
            .view_state
            .groups
            .iter()
            .map(|group| {
                (
                    group.summary_seg,
                    view::snapshot_lines(&group.body),
                    view::group_gutter(group.gutter.as_deref(), &group.gutter_style),
                )
            })
            .collect();
        for (seg, lines, gutter) in rebakes {
            if let Some(seg) = self.cache.get_mut(seg) {
                seg.rebake_summary(lines, gutter);
            }
        }
    }

    fn view_group_search_text(&self, key: usize) -> String {
        let Some(group) = self.view_state.group_at(key) else {
            return String::new();
        };
        let end = group.end_msg.min(self.messages.len().saturating_sub(1));
        let mut out = String::new();
        for msg in &self.messages[group.start_msg..=end] {
            out.push_str(&message_and_instruction_text(msg, &self.labels));
            out.push('\n');
        }
        out.push_str(&group.summary_text);
        out
    }

    /// Clamps the scroll position against the document end and applies the
    /// bottom pin.
    fn resolve_scroll(&mut self, has_selection: bool) {
        let bottom = self.layout().bottom(self.viewport_height);
        self.scroll = self.layout().clamp(self.scroll.min(bottom));
        if !has_selection {
            if self.scroll >= bottom {
                self.auto_scroll = true;
            }
            if self.auto_scroll {
                self.scroll = bottom;
            }
        }
    }

    /// Re-lays out the stale segments the viewport plus its margin reaches.
    /// The scroll position names a segment, so reflowing cannot slide the
    /// content the reader is looking at; the window only has to cover what is
    /// on screen. Skipping the rest only costs fidelity, see
    /// [`Segment::stale`].
    ///
    /// Heights are counted after each segment is reflowed, so the window is
    /// right the first time.
    fn reflow_viewport(&mut self, width: u16) {
        let viewport = u32::from(self.viewport_height);
        let margin = viewport.saturating_mul(REFLOW_MARGIN_VIEWPORTS);
        // The first visible row sits `scroll.row` rows into the starting
        // segment, so the downward window has to clear those before it starts
        // covering the viewport.
        let below = viewport
            .saturating_add(margin)
            .saturating_add(u32::from(self.scroll.row));
        let start = self.scroll.seg.min(self.cache.len().saturating_sub(1));

        self.reflow_run(start..self.cache.len(), below, width);
        self.reflow_run((0..start).rev(), margin, width);
    }

    fn reflow_run(&mut self, indices: impl Iterator<Item = usize>, row_budget: u32, width: u16) {
        let mut rows = 0;
        for i in indices {
            if rows >= row_budget {
                return;
            }
            rows += self.reflowed_height(i, width);
            self.send_pending_restore(i);
        }
    }

    /// Reflows `seg_idx` if it is stale, then reports the height it draws at.
    fn reflowed_height(&mut self, seg_idx: usize, width: u16) -> u32 {
        // A tool segment and its instruction segment both map back to the
        // same parent, and one `rebuild_tool_segment` clears both flags.
        // Re-check so the parent is not rebuilt twice.
        if self.cache.get(seg_idx).is_some_and(|s| s.stale) {
            self.reflow_segment(seg_idx, width);
        }
        self.cache
            .get(seg_idx)
            .map_or(0, |s| s.height(width) as u32)
    }

    /// The reflow window is what the reader is about to see, which makes it
    /// the moment a held back restore becomes worth its cost.
    fn send_pending_restore(&mut self, seg_idx: usize) {
        if let Some(id) = self
            .cache
            .get(seg_idx)
            .and_then(|s| s.tool_id.as_deref())
            .and_then(|id| self.pending_restores.take(id))
        {
            self.send_restore(&id);
        }
    }

    fn reflow_segment(&mut self, seg_idx: usize, width: u16) {
        // Clear up front so a reflow that bails early (message gone, empty
        // instructions) costs one frame of old-width lines instead of
        // retrying forever.
        let Some(seg) = self.cache.get_mut(seg_idx) else {
            return;
        };
        seg.stale = false;
        if seg.group.is_some() {
            self.rebake_view_summaries();
            return;
        }
        let Some(tid) = seg.tool_id.clone() else {
            self.reflow_text_segment(seg_idx, width);
            return;
        };
        let parent = segment::instruction_parent(&tid)
            .map(str::to_string)
            .unwrap_or(tid);
        self.rebuild_tool_segment(&parent);
    }

    fn reflow_text_segment(&mut self, seg_idx: usize, width: u16) {
        let Some(msg_idx) = self.cache.get(seg_idx).and_then(|s| s.msg_index) else {
            return;
        };
        let Some(msg) = self.messages.get(msg_idx) else {
            return;
        };
        let view = message_view(msg, &self.labels, self.thinking_lines, width);
        let Some(seg) = self.cache.get_mut(seg_idx) else {
            return;
        };
        seg.gutter = view.gutter;
        seg.set_lines(view.lines);
        seg.truncation.output = view.collapsed;
    }
}

/// An image the message carries is all there is to see, so a terminal without
/// graphics gets an `[image]` line in its place. A tool's image already has a
/// header naming the file above it, so it needs no stand-in.
fn message_images(
    msg: &DisplayMessage,
) -> impl Iterator<Item = (ImageSource, Option<&'static str>)> + '_ {
    msg.images
        .iter()
        .map(|source| (source.clone(), Some(IMAGE_PLACEHOLDER)))
        .chain(
            msg.tool_output
                .iter()
                .flat_map(|output| output.images())
                .map(|source| (source.clone(), None)),
        )
}

fn message_style(role: &DisplayRole) -> RoleStyle {
    match role {
        DisplayRole::User => user_style(),
        DisplayRole::Assistant => assistant_style(),
        DisplayRole::Thinking => thinking_style(),
        DisplayRole::Error => error_style(),
        DisplayRole::Done => done_style(),
        DisplayRole::Notice => notice_style(),
        DisplayRole::PluginItem(item) => plugin_item_style(item.status),
        DisplayRole::Tool(_) => unreachable!(),
    }
}

/// A plugin item draws its own row: it is not a tool call, so it must not
/// look like one.
fn plugin_item_style(status: ChatItemStatus) -> RoleStyle {
    let (accent, text_style) = match status {
        ChatItemStatus::Running => (theme::current().tool_dim, theme::current().tool_dim),
        ChatItemStatus::Done => (theme::current().tool_success, theme::current().assistant),
        ChatItemStatus::Failed => (theme::current().tool_error, theme::current().error),
        ChatItemStatus::Cancelled => (
            theme::current().todo_cancelled,
            theme::current().todo_cancelled,
        ),
    };
    RoleStyle {
        accent,
        label: "",
        text_style,
        use_markdown: false,
        max_line_bytes: None,
    }
}

/// The label's text and whether the gutter draws it. A plan message draws its
/// own rule and path instead of the role label.
fn message_label<'a>(
    msg: &DisplayMessage,
    style: &RoleStyle,
    labels: &'a RoleLabels,
) -> (&'a str, bool) {
    if msg.plan_path.is_some() {
        return ("", false);
    }
    let in_gutter = labels.layout == MessageLayout::Gutter;
    match msg.role {
        DisplayRole::User => (&labels.user, in_gutter),
        DisplayRole::Assistant => (&labels.assistant, in_gutter),
        _ => (style.label, false),
    }
}

/// A finished task's outcome dot, or what the layout puts beside the text. Plan
/// rules span the full width, so a plan gets no gutter.
fn message_gutter(
    msg: &DisplayMessage,
    style: &RoleStyle,
    labels: &RoleLabels,
) -> Option<Span<'static>> {
    if let Some(end) = msg.task_end {
        return Some(outcome_glyph(end));
    }
    if msg.plan_path.is_some() {
        return None;
    }
    let (label, in_gutter) = message_label(msg, style, labels);
    labels.gutter(if in_gutter { label } else { "" }, style)
}

fn message_body_width(gutter: Option<&Span<'static>>, width: u16) -> u16 {
    if gutter.is_some() {
        body_width(width)
    } else {
        width
    }
}

fn message_and_instruction_text(msg: &DisplayMessage, labels: &RoleLabels) -> String {
    let mut text = match &msg.role {
        DisplayRole::Tool(_) => search_text_for(msg),
        _ => message_search_text(msg, labels),
    };
    if let Some(blocks) = msg
        .tool_output
        .as_deref()
        .and_then(ToolOutput::instructions)
    {
        text.push('\n');
        text.push_str(&instructions_search_text(blocks));
    }
    text
}

/// Starts with the label the reader sees, so a query for "you>" or
/// "thinking>" lands on it too. Collapsed thinking draws its header from the
/// same label, so it needs no case of its own.
fn message_search_text(msg: &DisplayMessage, labels: &RoleLabels) -> String {
    if let DisplayRole::PluginItem(item) = &msg.role {
        return format!("{}{}", item.name, msg.text);
    }
    let style = message_style(&msg.role);
    format!("{}{}", message_label(msg, &style, labels).0, msg.text)
}

struct MessageView {
    lines: Vec<Line<'static>>,
    gutter: Option<Span<'static>>,
    /// Thinking drawn collapsed, which is what makes a click on it expand it.
    collapsed: bool,
}

/// A non-Tool message's lines, with the gutter they sit behind, if any.
fn message_view(
    msg: &DisplayMessage,
    labels: &RoleLabels,
    mode: ThinkingLines,
    width: u16,
) -> MessageView {
    let style = message_style(&msg.role);
    let gutter = message_gutter(msg, &style, labels);
    let body = message_body_width(gutter.as_ref(), width);
    if let DisplayRole::PluginItem(item) = &msg.role {
        let label = format!("{}  ", item.name);
        return MessageView {
            lines: plain_lines(
                &msg.text,
                &label,
                style.text_style,
                theme::current().tool_dim,
            ),
            gutter,
            collapsed: false,
        };
    }
    if matches!(msg.role, DisplayRole::Thinking)
        && let Some(lines) = thinking::collapsed_view(
            thinking::tail_rows(mode, msg.thinking_expanded),
            thinking::line_count(&msg.text),
            CLICKABLE,
            |rows| thinking::render_tail(&msg.text, rows, body, style.text_style, None),
        )
    {
        return MessageView {
            lines,
            gutter,
            collapsed: true,
        };
    }
    let mut lines = build_message_lines(msg, &style, labels, body, width);
    if matches!(msg.role, DisplayRole::Notice)
        && let Some(detail) = &msg.detail
    {
        push_notice_detail(&mut lines, detail, msg.detail_expanded, body);
    }
    MessageView {
        lines,
        gutter,
        collapsed: false,
    }
}

fn push_notice_detail(
    lines: &mut Vec<Line<'static>>,
    detail: &NoticeDetail,
    expanded: bool,
    width: u16,
) {
    let mark = if expanded {
        NOTICE_EXPANDED_MARK
    } else {
        NOTICE_COLLAPSED_MARK
    };
    if let Some(last) = lines.last_mut() {
        last.spans
            .push(Span::styled(mark, notice_style().text_style));
    }
    if expanded {
        lines.extend(notice_detail_lines(detail, width));
    }
}

/// Fading every span, highlights too, keeps the output quieter than the
/// conversation while it stays easy to read.
fn notice_detail_lines(detail: &NoticeDetail, width: u16) -> impl Iterator<Item = Line<'static>> {
    let text_style = theme::current().assistant;
    let lines = if detail.markdown {
        text_to_lines(&detail.text, "", text_style, text_style, width, None)
    } else {
        plain_lines(&detail.text, "", text_style, text_style)
    };
    lines.into_iter().map(|mut line| {
        for span in &mut line.spans {
            span.style = theme::dim_style(span.style, NOTICE_DETAIL_DIM);
        }
        line
    })
}

/// Builds ratatui lines for a non-Tool message shown in full at the given
/// width. Shared by `rebuild_line_cache` (new messages) and
/// `reflow_text_segment` (stale-on-resize messages) so both paths produce
/// identical segments. Plan rules span the full `width`, prose the `body`.
fn build_message_lines(
    msg: &DisplayMessage,
    style: &RoleStyle,
    labels: &RoleLabels,
    body: u16,
    width: u16,
) -> Vec<Line<'static>> {
    let prefix = match message_label(msg, style, labels) {
        (_, true) => "",
        (label, false) => label,
    };
    let text = if !msg.images.is_empty() && msg.text == IMAGE_PLACEHOLDER {
        ""
    } else {
        &msg.text
    };
    let mut lines = if style.use_markdown {
        text_to_lines(
            text,
            prefix,
            style.text_style,
            style.label_style(),
            body,
            style.max_line_bytes,
        )
    } else {
        plain_lines(text, prefix, style.text_style, style.label_style())
    };
    if let Some(pp) = &msg.plan_path {
        if !msg.text.is_empty() {
            let rule = hr_line(width, theme::current().plan_rule);
            lines.insert(0, rule.clone());
            lines.push(rule);
        } else {
            lines.clear();
        }
        if !msg.text.is_empty() {
            lines.push(Line::from(""));
        }
        lines.push(Line::from(Span::styled(
            pp.to_owned(),
            theme::current().plan_path,
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "{} to open in editor ($VISUAL / $EDITOR)",
                key::OPEN_EDITOR.label
            ),
            theme::current().tool_dim,
        )));
    }
    lines
}
