use std::collections::HashMap;
use std::sync::Arc;

use maki_agent::{BufferSnapshot, InstructionBlock, SpanStyle, ToolOutput};
use maki_lua::{
    ChatItemStatus, RowKind, TranscriptGroup, TranscriptItem, TranscriptLayoutReply, TranscriptRow,
};
use ratatui::text::{Line, Span};
use tokio::sync::oneshot;

use super::super::tool_display::resolve_span_style;
use super::super::{BackgroundOutcome, DisplayMessage, DisplayRole, ToolStatus};

const STATUS_IN_PROGRESS: &str = "in_progress";
const STATUS_SUCCESS: &str = "success";
const STATUS_ERROR: &str = "error";
const STATUS_CANCELLED: &str = "cancelled";
const OUTCOME_DONE: &str = "done";
const OUTCOME_ERROR: &str = "error";
const OUTCOME_CANCELLED: &str = "cancelled";
const OUTCOME_LOST: &str = "lost";
const COMMAND_KEY: &str = "command";
const PATH_KEYS: &[&str] = &["path", "file_path", "filePath"];
const NEWLINE: char = '\n';

pub(super) struct PendingView {
    pub rx: oneshot::Receiver<TranscriptLayoutReply>,
    pub start: usize,
    pub end: usize,
    pub generation: u64,
}

pub(super) struct ViewGroup {
    pub id: String,
    pub start_msg: usize,
    pub end_msg: usize,
    pub summary_seg: usize,
    pub body: BufferSnapshot,
    pub summary_text: String,
    pub gutter: Option<String>,
    pub gutter_style: SpanStyle,
}

pub(super) struct ViewItem {
    pub start_msg: usize,
    pub end_msg: usize,
    pub seg_start: usize,
}

#[derive(Default)]
pub(super) struct ViewState {
    pub items: Vec<ViewItem>,
    pub groups: Vec<ViewGroup>,
    pub dirty_from: Option<usize>,
    pub force_full: bool,
    pub pending: Option<PendingView>,
    pub generation: u64,
    pub failures: u32,
    pub disabled: bool,
    /// Transcript length of a failed or declined layout, so an unchanged
    /// transcript is not requested again immediately.
    pub stalled_at: Option<usize>,
    /// Why the next request is a full one, for `ctx.reason`.
    pub reason: &'static str,
    /// The collapsed group whose `live = true` claims the streaming thought.
    pub live_group: Option<usize>,
    pub incremental: bool,
}

impl ViewState {
    pub fn inactive(&self) -> bool {
        self.disabled
    }

    pub fn clear_layout(&mut self) {
        self.items.clear();
        self.groups.clear();
        self.dirty_from = None;
        self.force_full = true;
        self.pending = None;
        self.generation += 1;
        self.reason = "";
        self.live_group = None;
        self.stalled_at = None;
    }

    pub fn covered(&self) -> usize {
        self.items.last().map_or(0, |item| item.end_msg + 1)
    }

    pub fn reset(&mut self) {
        self.clear_layout();
        self.failures = 0;
        self.disabled = false;
    }

    /// Where a suffix request has to start so that the item holding
    /// {dirty_msg} can grow: its first row, or the row itself when no item
    /// holds it. A row appended after a group joins that group.
    pub fn suffix_start(&self, dirty_msg: usize) -> usize {
        if let Some(item) = self
            .items
            .iter()
            .find(|item| item.start_msg <= dirty_msg && dirty_msg <= item.end_msg)
        {
            return item.start_msg;
        }
        match self.items.last() {
            Some(last) if last.end_msg + 1 == dirty_msg => last.start_msg,
            _ => dirty_msg,
        }
    }

    /// First segment a reply replacing `start_msg..` has to rewrite.
    pub fn segment_start_for(&self, start_msg: usize, cache_len: usize) -> usize {
        if self.items.is_empty() {
            return 0;
        }
        self.items
            .iter()
            .find(|item| item.end_msg >= start_msg)
            .map_or(cache_len, |item| item.seg_start)
    }

    pub fn group_at(&self, start_msg: usize) -> Option<&ViewGroup> {
        self.groups
            .iter()
            .find(|group| group.start_msg == start_msg)
    }

    pub fn mark_dirty(&mut self, msg: usize) {
        self.dirty_from = Some(self.dirty_from.map_or(msg, |dirty| dirty.min(msg)));
    }

    pub fn record_item(&mut self, start_msg: usize, end_msg: usize, seg_start: usize) {
        self.items.push(ViewItem {
            start_msg,
            end_msg,
            seg_start,
        });
    }
}

pub(super) fn item_bounds(item: &TranscriptItem) -> (usize, usize) {
    (
        item.first().saturating_sub(1),
        item.last().saturating_sub(1),
    )
}

pub(super) fn group(item: &TranscriptItem) -> Option<&TranscriptGroup> {
    match item {
        TranscriptItem::Group(group) => Some(group),
        TranscriptItem::Message { .. } => None,
    }
}

/// A summary body as the host draws it. Named styles resolve against the
/// active theme, so a theme switch re-bakes these lines from the snapshot.
pub(super) fn snapshot_lines(body: &BufferSnapshot) -> Vec<Line<'static>> {
    body.lines
        .iter()
        .map(|line| {
            Line::from(
                line.spans
                    .iter()
                    .map(|span| Span::styled(span.text.clone(), resolve_span_style(&span.style)))
                    .collect::<Vec<_>>(),
            )
        })
        .collect()
}

pub(super) fn snapshot_text(body: &BufferSnapshot) -> String {
    let mut out = String::new();
    for (i, line) in body.lines.iter().enumerate() {
        if i > 0 {
            out.push(NEWLINE);
        }
        for span in &line.spans {
            out.push_str(&span.text);
        }
    }
    out
}

pub(super) fn group_gutter(gutter: Option<&str>, style: &SpanStyle) -> Span<'static> {
    gutter.map_or_else(Span::default, |text| {
        Span::styled(text.to_owned(), resolve_span_style(style))
    })
}

/// The rows the UI hands to a layout call, from `start` (0-based) to the end
/// of the transcript.
pub(super) fn rows(messages: &[DisplayMessage], start: usize) -> Vec<TranscriptRow> {
    messages
        .iter()
        .enumerate()
        .skip(start)
        .map(|(i, msg)| row(i, msg))
        .collect()
}

fn row(index: usize, msg: &DisplayMessage) -> TranscriptRow {
    let mut row = TranscriptRow {
        index: index + 1,
        kind: kind(msg),
        annotation: msg.annotation.clone(),
        usage: msg.turn_usage.clone(),
        timestamp: msg.timestamp.clone(),
        task_end: msg.task_end.map(outcome),
        background: msg.background.is_some(),
        progress_update: msg.progress_update,
        ..TranscriptRow::default()
    };
    match &msg.role {
        DisplayRole::Tool(tool) => {
            let (running, failed) = state(msg, tool.status);
            row.tool = Some(Arc::clone(&tool.name));
            row.status = Some(status(tool.status));
            row.running = running;
            row.failed = failed;
            row.header = header(msg);
            row.command = raw_string(msg, COMMAND_KEY);
            row.path = path(msg);
            row.diff = diff_counts(msg);
            row.lines = line_count(msg);
            row.instructions = instruction_paths(msg);
        }
        DisplayRole::PluginItem(item) => {
            row.tool = Some(Arc::clone(&item.name));
            row.status = Some(match item.status {
                ChatItemStatus::Running => STATUS_IN_PROGRESS,
                ChatItemStatus::Done => STATUS_SUCCESS,
                ChatItemStatus::Failed => STATUS_ERROR,
                ChatItemStatus::Cancelled => STATUS_CANCELLED,
            });
            row.running = item.status == ChatItemStatus::Running;
            row.failed = item.status == ChatItemStatus::Failed;
        }
        _ => {}
    }
    row
}

fn kind(msg: &DisplayMessage) -> RowKind {
    match &msg.role {
        DisplayRole::User => RowKind::User,
        DisplayRole::Assistant => RowKind::Assistant,
        DisplayRole::Thinking => RowKind::Thinking,
        DisplayRole::Tool(_) => RowKind::Tool,
        DisplayRole::PluginItem(_) => RowKind::PluginItem,
        DisplayRole::Notice => RowKind::Notice,
        DisplayRole::Error => RowKind::Error,
        DisplayRole::Done => RowKind::Done,
    }
}

fn status(status: ToolStatus) -> &'static str {
    match status {
        ToolStatus::InProgress => STATUS_IN_PROGRESS,
        ToolStatus::Success => STATUS_SUCCESS,
        ToolStatus::Error => STATUS_ERROR,
    }
}

fn outcome(outcome: BackgroundOutcome) -> &'static str {
    match outcome {
        BackgroundOutcome::Done => OUTCOME_DONE,
        BackgroundOutcome::Error => OUTCOME_ERROR,
        BackgroundOutcome::Cancelled => OUTCOME_CANCELLED,
        BackgroundOutcome::Lost => OUTCOME_LOST,
    }
}

fn state(msg: &DisplayMessage, status: ToolStatus) -> (bool, bool) {
    let running = msg
        .background
        .as_ref()
        .map_or(status == ToolStatus::InProgress, |badge| {
            badge.outcome.is_none()
        });
    let failed = !running
        && msg
            .background
            .as_ref()
            .map_or(status == ToolStatus::Error, |badge| {
                badge.outcome == Some(BackgroundOutcome::Error)
            });
    (running, failed)
}

fn header(msg: &DisplayMessage) -> Option<String> {
    msg.text
        .split(NEWLINE)
        .next()
        .filter(|header| !header.is_empty())
        .map(str::to_owned)
}

fn raw_string(msg: &DisplayMessage, key: &str) -> Option<String> {
    msg.tool_raw_input
        .as_deref()
        .and_then(|input| input.get(key))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn path(msg: &DisplayMessage) -> Option<String> {
    if let Some(path) = msg.tool_output.as_deref().and_then(output_path) {
        return Some(path);
    }
    PATH_KEYS.iter().find_map(|key| raw_string(msg, key))
}

fn output_path(output: &ToolOutput) -> Option<String> {
    match output {
        ToolOutput::ReadCode { path, .. }
        | ToolOutput::Diff { path, .. }
        | ToolOutput::WriteCode { path, .. } => Some(path.clone()),
        _ => None,
    }
}

fn line_count(msg: &DisplayMessage) -> Option<usize> {
    match msg.tool_output.as_deref()? {
        ToolOutput::Plain(output) | ToolOutput::Markdown(output) | ToolOutput::ReadDir(output) => {
            Some(output.text.lines().count())
        }
        ToolOutput::ReadCode { lines, .. } | ToolOutput::WriteCode { lines, .. } => {
            Some(lines.len())
        }
        ToolOutput::Diff { after, .. } => Some(after.lines().count()),
        _ => None,
    }
}

fn diff_counts(msg: &DisplayMessage) -> Option<(usize, usize)> {
    let ToolOutput::Diff { before, after, .. } = msg.tool_output.as_deref()? else {
        return None;
    };
    let mut counts: HashMap<&str, isize> = HashMap::new();
    for line in before.lines() {
        *counts.entry(line).or_default() -= 1;
    }
    for line in after.lines() {
        *counts.entry(line).or_default() += 1;
    }
    let added = counts
        .values()
        .filter(|n| **n > 0)
        .map(|n| *n as usize)
        .sum();
    let removed = counts
        .values()
        .filter(|n| **n < 0)
        .map(|n| (-*n) as usize)
        .sum();
    Some((added, removed))
}

fn instruction_paths(msg: &DisplayMessage) -> Vec<String> {
    let Some(blocks): Option<&[InstructionBlock]> = msg
        .tool_output
        .as_deref()
        .and_then(ToolOutput::instructions)
    else {
        return Vec::new();
    };
    blocks.iter().map(|block| block.path.clone()).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use maki_agent::TextOutput;
    use maki_agent::tools::BASH_TOOL_NAME;
    use test_case::test_case;

    use super::*;
    use crate::components::{BackgroundBadge, PluginItemRole, ToolRole};

    const HEADER: &str = "run";
    const USAGE: &str = "10 tokens";
    const ANNOTATION: &str = "edited";
    const TIMESTAMP: &str = "12:34";

    fn tool(name: &str, status: ToolStatus) -> DisplayMessage {
        DisplayMessage::new(
            DisplayRole::Tool(Box::new(ToolRole {
                id: name.into(),
                status,
                name: Arc::from(name),
            })),
            HEADER.to_owned(),
        )
    }

    #[test_case(DisplayRole::User, RowKind::User ; "user")]
    #[test_case(DisplayRole::Assistant, RowKind::Assistant ; "assistant")]
    #[test_case(DisplayRole::Thinking, RowKind::Thinking ; "thinking")]
    #[test_case(DisplayRole::Notice, RowKind::Notice ; "notice")]
    #[test_case(DisplayRole::Error, RowKind::Error ; "error")]
    #[test_case(DisplayRole::Done, RowKind::Done ; "done")]
    fn kind_follows_the_role(role: DisplayRole, expected: RowKind) {
        let msg = DisplayMessage::new(role, String::new());
        assert_eq!(kind(&msg), expected);
    }

    #[test]
    fn a_tool_row_carries_status_and_header() {
        let msg = tool(BASH_TOOL_NAME, ToolStatus::InProgress);
        let row = row(3, &msg);
        assert_eq!(row.index, 4);
        assert_eq!(row.kind, RowKind::Tool);
        assert_eq!(row.tool.as_deref(), Some(BASH_TOOL_NAME));
        assert_eq!(row.status, Some(STATUS_IN_PROGRESS));
        assert!(row.running);
        assert!(!row.failed);
        assert_eq!(row.header.as_deref(), Some(HEADER));
        assert!(!row.progress_update);
    }

    #[test_case(ToolStatus::InProgress, STATUS_IN_PROGRESS, true, false ; "in_progress")]
    #[test_case(ToolStatus::Success, STATUS_SUCCESS, false, false ; "success")]
    #[test_case(ToolStatus::Error, STATUS_ERROR, false, true ; "error")]
    fn a_tool_row_maps_its_status(status: ToolStatus, expected: &str, running: bool, failed: bool) {
        let msg = tool(BASH_TOOL_NAME, status);
        let row = row(0, &msg);
        assert_eq!(row.status, Some(expected));
        assert_eq!(row.running, running);
        assert_eq!(row.failed, failed);
    }

    #[test]
    fn a_moved_call_reads_its_badge() {
        let mut msg = tool(BASH_TOOL_NAME, ToolStatus::Success);
        msg.background = Some(BackgroundBadge {
            id: "task".into(),
            started_at: None,
            outcome: Some(BackgroundOutcome::Error),
        });
        let row = row(0, &msg);
        assert!(!row.running);
        assert!(row.failed);
        assert!(row.background);
    }

    #[test]
    fn a_progress_update_keeps_its_flag() {
        let mut msg = DisplayMessage::new(DisplayRole::Assistant, "checking".into());
        msg.progress_update = true;
        let row = row(0, &msg);
        assert_eq!(row.kind, RowKind::Assistant);
        assert!(row.progress_update);
    }

    #[test]
    fn an_ordinary_row_is_not_a_progress_update() {
        let msg = DisplayMessage::new(DisplayRole::Assistant, "note".into());
        assert!(!row(0, &msg).progress_update);
    }

    #[test_case(BackgroundOutcome::Done, OUTCOME_DONE, false ; "done")]
    #[test_case(BackgroundOutcome::Error, OUTCOME_ERROR, true ; "error")]
    #[test_case(BackgroundOutcome::Cancelled, OUTCOME_CANCELLED, false ; "cancelled")]
    #[test_case(BackgroundOutcome::Lost, OUTCOME_LOST, false ; "lost")]
    fn a_background_outcome_maps_to_the_row(
        outcome: BackgroundOutcome,
        expected: &str,
        failed: bool,
    ) {
        let mut msg = tool(BASH_TOOL_NAME, ToolStatus::Success);
        msg.background = Some(BackgroundBadge {
            id: "task".into(),
            started_at: None,
            outcome: Some(outcome),
        });
        let moved = row(0, &msg);
        assert!(!moved.running);
        assert_eq!(moved.failed, failed);
        let mut notice = DisplayMessage::new(DisplayRole::Notice, "done".into());
        notice.task_end = Some(outcome);
        assert_eq!(row(0, &notice).task_end, Some(expected));
    }

    #[test]
    fn a_task_notice_carries_its_outcome() {
        let mut msg = DisplayMessage::new(DisplayRole::Notice, "done".into());
        msg.task_end = Some(BackgroundOutcome::Done);
        let row = row(0, &msg);
        assert_eq!(row.kind, RowKind::Notice);
        assert_eq!(row.task_end, Some(OUTCOME_DONE));
    }

    #[test_case(ChatItemStatus::Running, STATUS_IN_PROGRESS, true, false ; "running")]
    #[test_case(ChatItemStatus::Done, STATUS_SUCCESS, false, false ; "done")]
    #[test_case(ChatItemStatus::Failed, STATUS_ERROR, false, true ; "failed")]
    #[test_case(ChatItemStatus::Cancelled, STATUS_CANCELLED, false, false ; "cancelled")]
    fn a_plugin_item_maps_its_status(
        status: ChatItemStatus,
        expected: &str,
        running: bool,
        failed: bool,
    ) {
        let msg = DisplayMessage::new(
            DisplayRole::PluginItem(Box::new(PluginItemRole {
                id: "job".into(),
                status,
                name: Arc::from("monitor"),
            })),
            String::new(),
        );
        let row = row(0, &msg);
        assert_eq!(row.kind, RowKind::PluginItem);
        assert_eq!(row.tool.as_deref(), Some("monitor"));
        assert_eq!(row.status, Some(expected));
        assert_eq!(row.running, running);
        assert_eq!(row.failed, failed);
    }

    #[test]
    fn a_bash_row_exposes_its_command() {
        let mut msg = tool(BASH_TOOL_NAME, ToolStatus::Success);
        msg.tool_raw_input = Some(Arc::new(serde_json::json!({ "command": "ls -la" })));
        assert_eq!(row(0, &msg).command.as_deref(), Some("ls -la"));
    }

    #[test]
    fn a_read_row_carries_path_lines_and_instructions() {
        let mut msg = tool("read", ToolStatus::Success);
        msg.tool_output = Some(Arc::new(ToolOutput::ReadCode {
            path: "/tmp/agents.md".into(),
            start_line: 1,
            lines: vec!["one".into(), "two".into()],
            total_lines: 2,
            instructions: Some(vec![InstructionBlock {
                path: "AGENTS.md".into(),
                content: "follow".into(),
            }]),
        }));
        let row = row(0, &msg);
        assert_eq!(row.path.as_deref(), Some("/tmp/agents.md"));
        assert_eq!(row.lines, Some(2));
        assert_eq!(row.instructions, ["AGENTS.md"]);
        assert!(row.diff.is_none());
    }

    #[test]
    fn a_usage_stamp_is_metadata_only() {
        let mut msg = tool("read", ToolStatus::Success);
        msg.turn_usage = Some(USAGE.into());
        let row = row(0, &msg);
        assert_eq!(row.usage.as_deref(), Some(USAGE));
        assert!(row.header.is_some());
    }

    #[test]
    fn a_row_carries_annotation_and_timestamp() {
        let mut msg = tool("read", ToolStatus::Success);
        msg.annotation = Some(ANNOTATION.into());
        msg.timestamp = Some(TIMESTAMP.into());
        let row = row(0, &msg);
        assert_eq!(row.annotation.as_deref(), Some(ANNOTATION));
        assert_eq!(row.timestamp.as_deref(), Some(TIMESTAMP));
    }

    #[test]
    fn a_diff_reports_added_and_removed_lines() {
        let mut msg = tool("edit", ToolStatus::Success);
        msg.tool_output = Some(Arc::new(ToolOutput::Diff {
            path: "/tmp/x".into(),
            before: "a\nb\nc".into(),
            after: "a\nB\nc\nd".into(),
            summary: String::new(),
        }));
        let row = row(0, &msg);
        assert_eq!(row.diff, Some((2, 1)));
    }

    #[test]
    fn no_row_carries_output_text() {
        let mut msg = tool("read", ToolStatus::Success);
        let body = "line\n".repeat(1000);
        msg.tool_output = Some(Arc::new(ToolOutput::Plain(TextOutput {
            text: body,
            instructions: None,
            state: None,
            loaded_tools: Vec::new(),
            images: Vec::new(),
        })));
        let row = row(0, &msg);
        assert!(row.lines.is_some());
        assert!(!format!("{row:?}").contains("line\nline"));
    }
}
