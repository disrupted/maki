use std::sync::Arc;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use maki_agent::tools::ToolRegistry;
use maki_lua::test_support::wait_reply;
use maki_lua::{PluginHost, RowKind, TranscriptCtx, TranscriptRow};

const PLUGIN: &str = "transcript_bench";
const VIEWS: [&str; 5] = ["decline", "peek", "scan", "passthrough", "grouped"];
const ROW_COUNTS: [usize; 2] = [1_000, 10_000];
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const SAMPLE_SIZE: usize = 10;
const MEASUREMENT_TIME: Duration = Duration::from_secs(1);
const WARM_UP_TIME: Duration = Duration::from_millis(300);
const SOURCE: &str = r#"
maki.api.register_transcript_view({
  name = "decline",
  layout = function(rows, ctx) return nil end,
})
maki.api.register_transcript_view({
  name = "peek",
  layout = function(rows, ctx)
    local first = rows[1]
    local body = maki.ui.buf({ scratch = true })
    body:line(first.kind .. ":" .. tostring(first.index))
    return { {
      kind = "group",
      id = "peek",
      first = first.index,
      last = first.index + #rows - 1,
      body = body,
    } }
  end,
})
maki.api.register_transcript_view({
  name = "scan",
  layout = function(rows, ctx)
    local count = 0
    for i = 1, #rows do
      local row = rows[i]
      if row.kind then count = count + 1 end
    end
    return nil
  end,
})
maki.api.register_transcript_view({
  name = "passthrough",
  layout = function(rows, ctx)
    local items = {}
    for i = 1, #rows do
      items[i] = { kind = "message", index = rows[i].index }
    end
    return items
  end,
})
maki.api.register_transcript_view({
  name = "grouped",
  layout = function(rows, ctx)
    local items = {}
    local i = 1
    while i <= #rows do
      local first = rows[i].index
      local last = first
      if i + 1 <= #rows then last = rows[i + 1].index end
      local body = maki.ui.buf({ scratch = true })
      body:line((last - first + 1) .. " rows")
      items[#items + 1] = {
        kind = "group",
        id = "g" .. first,
        first = first,
        last = last,
        body = body,
      }
      i = i + 2
    end
    return items
  end,
})
"#;

fn layout_throughput(c: &mut Criterion) {
    let host = PluginHost::new(Arc::new(ToolRegistry::new())).unwrap();
    host.load_source(PLUGIN, SOURCE).unwrap();
    let mut group = c.benchmark_group("transcript_layout_lua");
    group.sample_size(SAMPLE_SIZE);
    group.measurement_time(MEASUREMENT_TIME);
    group.warm_up_time(WARM_UP_TIME);
    for count in ROW_COUNTS {
        let rows: Arc<Vec<TranscriptRow>> = Arc::new(
            (1..=count)
                .map(|index| TranscriptRow {
                    index,
                    kind: RowKind::Assistant,
                    ..TranscriptRow::default()
                })
                .collect(),
        );
        for view in VIEWS {
            let full = format!("{PLUGIN}.{view}");
            let ctx = TranscriptCtx {
                view: Arc::from(full.as_str()),
                start: 1,
                width: 80,
                reason: "load",
                ..TranscriptCtx::default()
            };
            group.bench_function(format!("{view}/{count}"), |b| {
                b.iter(|| {
                    let rx = host
                        .event_handle()
                        .request_transcript_layout(ctx.clone(), Arc::clone(&rows));
                    let reply = wait_reply(rx, REQUEST_TIMEOUT);
                    std::hint::black_box(reply);
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, layout_throughput);
criterion_main!(benches);
