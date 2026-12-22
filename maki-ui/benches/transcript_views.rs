use std::hint::black_box;
use std::sync::LazyLock;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use maki_storage::StateDir;
use maki_ui::app::App;
use maki_ui::bench_support::{self, TranscriptLayoutBench, TranscriptRowsBench};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use tempfile::TempDir;
use tokio::runtime::Runtime;

const ROWS: usize = 1_000;
const TAIL_START: usize = ROWS - 1;
const SAMPLE_SIZE: usize = 10;
const MEASUREMENT_TIME: Duration = Duration::from_secs(1);
const WARM_UP_TIME: Duration = Duration::from_millis(300);
const DEFAULT_WIDTH: u16 = 80;
const DEFAULT_HEIGHT: u16 = 24;
const NO_RUNTIME: &str = "tokio runtime for the default-path bench";

static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| Runtime::new().expect(NO_RUNTIME));

struct DefaultFixture {
    app: App,
    terminal: Terminal<TestBackend>,
    _storage: TempDir,
}

impl DefaultFixture {
    fn new() -> Self {
        let storage = TempDir::new().unwrap();
        let _runtime = RUNTIME.enter();
        Self {
            app: bench_support::app(StateDir::from_path(storage.path().to_path_buf())),
            terminal: Terminal::new(TestBackend::new(DEFAULT_WIDTH, DEFAULT_HEIGHT)).unwrap(),
            _storage: storage,
        }
    }

    fn frame(&mut self) {
        let Self { app, terminal, .. } = self;
        terminal
            .draw(|frame| {
                let _ = app.view(frame);
            })
            .unwrap();
    }
}

fn rows(c: &mut Criterion) {
    let mut group = c.benchmark_group("transcript_rows");
    group.sample_size(SAMPLE_SIZE);
    group.measurement_time(MEASUREMENT_TIME);
    group.warm_up_time(WARM_UP_TIME);

    let mut cached = TranscriptRowsBench::new(ROWS, false);
    let _ = cached.rows(0);
    group.bench_function("cached_full", |b| b.iter(|| black_box(cached.rows(0))));

    let mut tail = TranscriptRowsBench::new(ROWS, false);
    let _ = tail.rows(TAIL_START);
    group.bench_function("cached_tail", |b| {
        b.iter(|| black_box(tail.rows(TAIL_START)))
    });

    let mut update = TranscriptRowsBench::new(ROWS, false);
    let _ = update.rows(0);
    let mut step = 0;
    group.bench_function("structured_update_tail", |b| {
        b.iter(|| {
            step += 1;
            black_box(update.update_tail(step))
        })
    });

    let mut stream = TranscriptRowsBench::new(ROWS, false);
    let _ = stream.rows(0);
    let mut chunk = 0;
    group.bench_function("stream_output_tail", |b| {
        b.iter(|| {
            chunk += 1;
            black_box(stream.stream_tail(chunk))
        })
    });

    let mut redacted = TranscriptRowsBench::new(ROWS, true);
    let _ = redacted.rows(0);
    group.bench_function("redacted_full", |b| b.iter(|| black_box(redacted.rows(0))));

    group.finish();
}

fn layouts(c: &mut Criterion) {
    let mut group = c.benchmark_group("transcript_layout");
    group.sample_size(SAMPLE_SIZE);
    group.measurement_time(MEASUREMENT_TIME);
    group.warm_up_time(WARM_UP_TIME);

    let mut full = TranscriptLayoutBench::new(ROWS, "full", false);
    full.update_tail();
    group.bench_function("full_update", |b| b.iter(|| full.update_tail()));

    let mut tail = TranscriptLayoutBench::new(ROWS, "tail", true);
    tail.update_tail();
    group.bench_function("incremental_tail_update", |b| b.iter(|| tail.update_tail()));

    group.finish();
}

fn default_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("transcript_default_path");
    group.sample_size(SAMPLE_SIZE);
    group.measurement_time(MEASUREMENT_TIME);
    group.warm_up_time(WARM_UP_TIME);

    let mut fixture = DefaultFixture::new();
    fixture.frame();
    let _ = fixture.app.tick();
    group.bench_function("frame", |b| b.iter(|| fixture.frame()));
    group.bench_function("idle_tick", |b| b.iter(|| black_box(fixture.app.tick())));

    group.finish();
}

criterion_group!(benches, rows, layouts, default_path);
criterion_main!(benches);
