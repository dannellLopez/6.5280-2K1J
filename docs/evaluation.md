# Evaluation

Primary objective: reduce client input-to-presentation latency. Report latency,
input coverage, smoothness, and bandwidth separately; do not combine them into
an arbitrary QoE score. Audio is out of scope.

The client selects the display and input rate with `--display-fps`. At nominal
30 fps, expect one sample per two native GBA ticks. Intermediate ticks deliberately
reuse held input. Compare reuse on display boundaries when measuring late samples.
Session metadata records simulation, display and input rates and the tick stride.

## Record a session

Start the server with the same ROM, frame rate, and quality for every comparison:

```bash
python -m cloudpac.server --source mgba --rom roms/pacman.gba \
  --quality 80 --scheduler off
```

On the client:

```bash
python -m cloudpac.client --host SERVER_IP --windowed --display-fps 30 --duration 30 \
  --evaluation captures/baseline/run-001.jsonl --run-label baseline \
  --record captures/baseline/inputs.jsonl
```

Use a new log path for each run. The client writes JSONL events and a
`run-001.summary.json` sidecar when it closes. The sidecar includes the exit
reason; exclude disconnected, interrupted, or unexpectedly short runs from
comparisons. `complete` means the log was closed normally, not that the workload
completed successfully.

For a single-command smoke test using your Pac-Man ROM:

```bash
python -m cloudpac.play --source mgba --rom roms/pacman.gba --display-fps 30 \
  --windowed --duration 10 \
  --evaluation captures/smoke.jsonl --run-label pacman
```

`traces/gba-evaluation.jsonl` uses GBA button IDs and includes presses, direction
changes, and releases. It tests input delivery with the fixture; it is not a
validated gameplay trace for arbitrary ROMs. Record a representative trace for
the game being evaluated, including menu navigation and rapid changes. The
existing `traces/example.jsonl` uses stub controls and is not a GBA trace.

## Repeat and compare

Keep the server running. Each client connection starts a new game session.
Run five repetitions using a recorded trace:

```bash
python -m cloudpac.evaluation run --host SERVER_IP --runs 5 --duration 30 \
  --replay captures/baseline/inputs.jsonl --windowed --display-fps 30 \
  --output captures/baseline-repeats --label baseline
```

The output directory must be new. Keep trace events inside the requested duration.
Omit `--windowed` for headless delivery tests. Headless runs report input-to-decode
latency and **cannot measure experienced display latency**.

Repeat with `--scheduler minimal`, using a different output directory and label.
Compare against the speculative mode by adding `--speculative-branches 4` to
the server command. Keep its branch count, ordering, and stream budget recorded.
Compare modes using
the same trace, network profile, ROM, frame rate, and machine configuration.
Run one client at a time. Alternate mode order across repeated experiments.

The server limits preview computation to a fraction of each display interval
(`--preview-compute-budget-fraction`, default 0.25 on the CLI) and reserves a
margin before the next display frame (`--preview-deadline-margin-ms`, default
1 ms). Its periodic logs separate
`base_work_ms`, `preview_ms`, and `preview_branch_ms`, and include preview stop
reasons and tick overruns. `--scheduler minimal` adapts to the network queue.
With `--stream-budget-kbps`, the server deducts confirmed-frame bytes from the
per-interval budget before admitting previews.

Regenerate reports from any collection of logs:

```bash
python -m cloudpac.evaluation report captures/baseline-repeats/run-*.jsonl \
  --output captures/baseline-report
```

Reports contain one row per run in CSV and detailed JSON. Report median and p95
latency per run and variation across runs. Do not average p95 values and label
that number a pooled p95. Include input response counts and unmeasured inputs
beside latency results. Use longer representative traces for final results;
a smoke test has too few inputs for a reliable tail-latency estimate.

## Metrics and interpretation

| Output | Definition |
| --- | --- |
| `input_to_presentation_ms` | Input timestamp to return from `pygame.display.flip()` for the first presented frame carrying exactly that input sequence; nearest-rank p50/p95/p99 and maximum. GUI only. |
| `input_to_decode_ms` | Input timestamp to completion of decoding the first frame carrying exactly that sequence. Available headlessly. |
| `inputs_superseded_before_step` | Server confirms a newer input replaced this input before simulation applied it. |
| `inputs_applied_without_decode` | Server confirms application, but no frame with that sequence was decoded before session end. |
| `inputs_applied_without_presentation` | Server confirms application, but no matching frame was presented. GUI only. |
| `inputs_unconfirmed` | Neither application/supersession nor a matching decoded frame was observed. Includes inputs still in flight at exit. |
| `client_input_samples` | Full held-state samples emitted at the negotiated game frame rate. |
| `server_input_ticks` | Emulator ticks with an explicit input-state record. |
| `server_input_ticks_reusing_sample` | Ticks where the server had no newer client sample and reused the previous one. |
| `server_input_reuse_pct` | Share of server ticks that reused the previous sample. |
| `client_samples_per_server_tick` | Client sample count divided by recorded server ticks; network timing can make this differ from 1. |
| `decoded_fps`, `presented_fps` | Decoded or newly presented game ticks divided by connected session time. Presenting the same tick repeatedly does not increase presented FPS. |
| `presentation_interval_ms` | Time between newly presented game ticks. GUI only. |
| `stall_count`, `stall_excess_ms` | Gaps longer than 100 ms and their excess beyond 100 ms. Includes a frozen final frame through session end; excludes initial startup. GUI only. |
| `first_presentation_ms` | Session start to first presented frame; report startup separately. |
| `decode_time_ms` | Time spent decoding each authoritative frame. |
| `application_kbit_s` | Received FRAME messages, including their protocol headers, divided by session duration. Excludes TCP/IP, input, status, and feedback overhead. |
| `wire_bytes_total`, `wire_bytes_confirmed`, `wire_bytes_preview` | Received FRAME bytes (with protocol headers), split into authoritative frames and speculative previews. |
| `preview_frames_received`, `preview_bytes_mean`, `preview_bytes_p50` | Count and size of speculative FRAME messages, aliases included. |
| `correct_frames_displayed`, `correct_frame_basis` | Frames the client displayed correctly. In a GUI run (`presented`): every confirmed frame shown, plus each speculative frame shown whose tick was later confirmed with the same input sequence. A headless run never displays previews, so it counts decoded confirmed frames (`decoded`). |
| `bytes_per_correct_frame_displayed` | `wire_bytes_total / correct_frames_displayed`. All speculative bytes, including previews that were wrong or never shown, are charged to the frames that were displayed correctly. This is the bandwidth price of the latency that speculation saves. |
| `predictor` | Server input predictor (`markov` or `pacman`), from HELLO. |
| `preview_hit_rate`, `preview_hits` | Share of inputs whose exact preview was ready before the confirmed frame. |
| `preview_hit_rate_on_changes`, `preview_inputs_changed` | The same, only for inputs that change the held buttons. Repeating a hold is easy for any predictor, so compare predictors here. |

All durations use the client's monotonic clock. No clock synchronization is
needed for input-to-decode/presentation latency. GUI input timing begins when
an event is handled, before handoff to the networking thread; replay timing
begins when the event is emitted. Presentation timing is a software proxy:
it excludes physical keyboard delay, event waiting before handling, compositor
latency, and monitor scanout. It is not button-to-photon latency.

A matching input sequence proves the frame was simulated with that held-button
state. It does not prove pixels changed: an action may be blocked by a wall or
ignored by a menu. Validate visible responses with the test ROM and manual
gameplay. Do not claim automatic detection of visible gameplay response.

The legacy console/HUD `input_to_frame_ms` remains a decode metric, not a display
metric. Evaluation mode fixes its old attribution behavior: a later frame no
longer counts all earlier pending inputs as answered.

## Preview patch encoding

By default a preview is one intra-coded rectangle that covers every pixel that
differs from its parent frame. Two distant changes (Pac-Man and a ghost) make
that rectangle span both. `--preview-delta` (server and `cloudpac.play`) sends
only the 8x8 blocks that differ, coded as one small mosaic plus a list of block
positions; it falls back to the rectangle when the rectangle is smaller. The
client advertises `preview_delta_v1` in HELLO and the server enables the format
only when both sides agree, so mixed versions keep working. Patches are
self-describing, so cached and rebased patches need no extra bookkeeping. Each
patch is applied to the parent the client holds: the confirmed frame, or the
parent tree node when a path is applied one step at a time.

The server's periodic log reports `preview_delta`, `preview_bytes_mean` and
`preview_bytes_total` per interval. To compare the two encoders without a
network, run the same input walk through both:

```bash
python -m tools.preview_bytes --source mgba --rom roms/pacman.gba --ticks 600 --stride 2 --depth 2
```

Measured with `tools.preview_bytes` (quality 90, stride 2, seeded random walk of
directions, depth-1 previews of five branches each):

| Source | Previews | Rectangle, mean | Changed blocks, mean | Saved |
| --- | --- | --- | --- | --- |
| Stub Pac-Man | 1,573 | 11,597 B | 1,406 B | 87.9% |
| mGBA `pacman.gba`, after warm-up into gameplay (`--warmup 600`) | 1,500 | 11,564 B | 3,213 B | 72.2% |
| mGBA `pacman.gba`, no warm-up (title and intro screens) | 490 | 10,288 B | 10,121 B | 1.6% |

The saving depends on how much of the screen changes. On the title screen nearly
every block changes, so blocks match the rectangle. Measure from gameplay.
Block patches decode in about 0.1 ms (stub) to 0.7 ms (ROM). The largest
per-pixel error against the child frame is 33 to 36 levels either way: the patch
is lossy at the chosen quality, as the rectangle is.

An end-to-end A/B on the 2-vCPU VM (60 ms RTT, 12 Mbit/s, depth 2) was too noisy to
report. The VM also hosts the live service, most runs received fewer than 25
previews, and some had p50 latency above 1 s. Rerun it on an idle machine
before quoting `bytes_per_correct_frame_displayed` for the two encoders.
## Input predictor

The server ranks the speculative branches with a predictor, so that when compute
or bytes run out the likeliest inputs are previewed first. `--predictor markov`
(default) is the sticky Markov model learned online from the session.
`--predictor pacman` is a fixed Pac-Man prior: keep the held direction, then turn
at a junction, then release, and reverse least often. A source that can see its
maze (`FrameSource.legal_buttons`, implemented by the stub) also lets it drop wall
moves, boost the turns that are open and discount a blocked keep. The mGBA source
exposes no RAM, so on `pacman.gba` the Pac-Man predictor ranks by direction
persistence alone.

Both predictors only reorder the branches. When the budget covers every branch
the order does not change which previews exist, so expect a difference only where
preview compute or bytes are the limit (`--preview-compute-budget-fraction`,
`--stream-budget-kbps`, a deeper tree). The prior also assumes the player rarely
reverses; a trace that alternates left and right every few ticks, like the one
`tools/model_sweep.py` writes, is the case it handles worst.

The server logs `predictor_top1` and `predictor_changes_top1` (how often the
actual input was ranked first, overall and on changes), `tree_hit_rate` (inputs
whose child was already expanded) and a session total on disconnect. The client
log yields `preview_hit_rate` and `preview_hit_rate_on_changes` in the summary.

Compare the two on the same trace:

```bash
for p in markov pacman; do
  python -m tools.model_sweep --output captures/predictor-$p --predictor $p \
    --rtt-ms 60 --repeats 3
done
```

`results.json` carries `predictor` and `preview_hit_rate` per row. For a single
session, pass `--predictor` to `cloudpac.server` or `cloudpac.play` and read the
hit rates from the client's `--evaluation` summary.

## Logging and reproducibility

Events are `session`, `input`, `input_status`, `input_tick`, `received`, `decoded`,
`presented`, and `end`. Time `t` is seconds since the evaluation session began.
Correlate by input sequence and game tick, not by cross-machine wall clocks.
The server sends input-status and per-tick input records only when the client
requests evaluation.

Session metadata records the profile label, client platform/Python, client Git
revision and dirty flag, trace hash (for replay), requested duration, server
HELLO configuration, and ROM/worker hashes for mGBA. Also save the server Git
revision, any uncommitted diff, network commands/counters, hardware, display
refresh rate, and mGBA library version alongside final experiments. A label is
only a label: it does not apply or verify a network profile.

Record all compared modes with evaluation enabled, since logging and status
messages have overhead. Session FPS includes GUI startup; input percentiles
include all emitted inputs without an implicit warmup exclusion. Place gameplay
inputs after startup/menu navigation when designing the final trace, and retain
the raw events for explicitly defined analysis windows.

Current netmon feedback is not ground truth for network experiments: its RTT
estimate includes frame age, its loss estimate compares frame counts in
unaligned intervals over TCP, and its uplink-named bandwidth field counts
server-sent bytes. Do not report those as measured packet loss, pure RTT, or
uplink throughput. Client evaluation does not use those estimates for latency.

## Compare speculation at a target RTT

```bash
python -m tools.model_sweep --output captures/model --rtt-ms 40 60 \
  --downlink-kbps 12000 --fps 20 --repeats 2
```

The local runner uses `roms/pacman.gba` and pairs depth zero with a model-selected
depth at each total RTT and downlink rate. It measures unloaded TCP echo RTT
through the relay, tunes one-way delay to reach the target within 2 ms, and
checks the downlink with a bulk transfer. It keeps the input lead and replay
fixed within each pair and alternates the order between repeats.

For a display interval `T` in ms, the model estimates delivery time as measured
RTT plus a processing and queueing margin plus `8 * bundle_bytes / downlink_kbps`.
With one interval from sampling to the requested flip, the network depth is
`max(0, ceil(delivery_ms / T) - 1)`. The input lead is
`ceil((measured_rtt_ms + T + margin_ms) / T)`, which allows one display interval
for the age of the last confirmed frame in addition to RTT and margin. The
runner picks the largest of network depth, input lead, and Pac-Man's sampled
response allowance. Its planning defaults are a 45,000-byte bundle and 4 ms of
margin. The link can sustain a bundle of up to `downlink_kbps * T / 8` bytes per
interval. A bundle above that limit has to shrink to fit the sustained rate.

`results.json` records the calibrated RTT, bulk rate, assumptions, observed
bundle sizes, preview wire bytes, cached patches reused after confirmation,
and exact input-to-flip latency and coverage. Presentation is
timestamped after the software display flip returns, with SDL's dummy driver.

## Network control on Linux server egress

Use server-side `tc`/`netem` for the first experiments. This requires no Mininet
or client changes. Apply a fixed profile before a run and remove it afterward.
Profiles shape **server-to-client IPv4 TCP traffic from port 5280**. Uplink
remains unchanged. Added downlink delay increases the application round trip but
does not create a symmetric RTT. TCP ACKs for client inputs also leave this
server port and follow the filter. **macOS loopback cannot use this path** —
run impairments on the Linux VM.

### Helper script

```bash
# On the VM, from the repo root:
chmod +x tools/netem.sh
tools/netem.sh list

# Interface that reaches the client (or export GAME_IFACE=ens4):
ip route get CLIENT_IP

sudo tools/netem.sh apply delay80 --iface ens4
tools/netem.sh status --iface ens4

# After the run:
sudo tools/netem.sh clear --iface ens4
# or: sudo tools/netem.sh apply unshaped --iface ens4
```

Named profiles (see `tools/netem.sh list`):

| Profile | Impairment |
| --- | --- |
| `unshaped` | clear qdisc |
| `delay40` / `delay80` / `delay120` | added downlink delay |
| `rate1m` / `rate2m` / `rate5m` | downlink rate cap |
| `delay80_rate5m` / `delay80_rate2m` | delay + rate |
| `jitter20` | 80 ms ± 20 ms uniform |
| `loss1` / `loss3` / `delay80_loss1` | packet loss (± delay) |

Use a dedicated test VM/interface with no custom root traffic-control policy.
The helper installs a root `prio` qdisc; nonmatching traffic stays unshaped.
Confirm counters move on handle `30:`:

```bash
tools/netem.sh status --iface ens4
```

Measure total unloaded RTT with small TCP probes through the shaped path and
tune the added delay to reach the target. Use qdisc counters and a bulk transfer
through the same path to verify the rate cap. ICMP ping bypasses the port filter.
The 100-packet `limit` includes delayed packets; record it because queueing and
drops affect results. `netem` rate timing is approximate and may be bursty.
Avoid other traffic during measurements. Two-sided (client uplink) shaping is
still out of scope.

### Suggested sweep matrix

Keep ROM, FPS, quality, scheduler mode, and replay trace fixed. Alternate mode
order across repetitions. Record the profile name in `--run-label`.

1. Sweep total RTT at an ample downlink rate.
2. Sweep downlink rates at a fixed total RTT.
3. Add loss or jitter at a fixed total RTT and rate.

After shaping the server interface and measuring total RTT, run from the client:

```bash
python -m cloudpac.evaluation run --host SERVER_IP --runs 5 --duration 30 \
  --replay captures/baseline/inputs.jsonl \
  --output captures/net-profile --label total-rtt-MEASURED_MS
```

References: [netem](https://man7.org/linux/man-pages/man8/tc-netem.8.html),
[PRIO](https://man7.org/linux/man-pages/man8/tc-prio.8.html),
[u32 filtering](https://man7.org/linux/man-pages/man8/tc-u32.8.html).

## Remaining evaluation work

1. Collect paired fixed, adaptive, and speculative results under verified network
   profiles, including useful prediction hits and correction rate/duration.
2. Add matched-reference image quality and comprehensive server compute/memory
   measurements.
3. Evaluate deeper prediction horizons and bound retained emulator state history.

The tooling measures authoritative and speculative presentation latency,
delivery, smoothness, and frame bandwidth. It does not claim a complete
perceptual QoE model.
