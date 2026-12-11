# 6.5280 (Cloudpac) — Cloud-gaming networks project

A server hosts a game (simplified to pacman), captures a frame every tick, encodes it and
streams it over the network. A thin client on the player's machine displays the
frames and sends button presses back. A **minimal** deadline/network-aware frame
scheduler can lower codec quality and skip sends under congestion (`--scheduler minimal`).
An opt-in speculative renderer sends alternative next frames for local input previews.

![stub frame](docs/stub-frame.png)

## Quick start

Requires Python 3.10+, a C++17 compiler, and zlib development headers
(`zlib1g-dev` on Debian/Ubuntu). Build the C++ codec on each machine that runs
the server or client.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # numpy, Pillow, pygame, pytest
make codec
```

**Server**

```bash
python -m cloudpac.server --host 0.0.0.0 --port 5280
```

**Client** (your local machine; opens a window):

```bash
python -m cloudpac.client --host <SERVER_IP_OR_HOSTNAME> --port 5280
```

The window shows the streamed frames and one button for each control the server
advertises.

Press **\`** (backtick) to toggle the netgraph (live values +
sparklines). Keys **1–6** toggle FPS / NET / LAT / JIT / CPU / MEM while it is
visible. LAT is input→frame latency.

Can use

```bash
python -m cloudpac.play
```

to test locally. This launches both the server and client processes.

The client needs `numpy`, `Pillow` and `pygame`; the server only `numpy` and `Pillow`.

### Speculative input previews

```bash
python -m cloudpac.play --speculative-branches 4
# optional: --preview-order roundrobin  (default is probability)
# optional: --preview-compute-budget-fraction 0.4
```

For remote play, pass the same flag to `cloudpac.server` and connect with the
usual client. The default branch count is zero. Four covers the stub's four
directions. For mGBA, five covers the four directions plus release; larger
counts add other single-button inputs. Button combinations still run through
normal authoritative simulation.

Set `--preview-tree-depth` to limit how far ahead the server computes and sends
previews. Set `--stream-budget-kbps` to cap the per-interval budget available to
previews.

```bash
python -m cloudpac.play --source mgba --rom roms/pacman.gba --windowed \
  --display-fps 20 --speculative-branches 5 --preview-tree-depth 2 \
  --stream-budget-kbps 8000
```

See [Design](#design) for timing, path selection, and cache reuse.

### Headless client, traces and tests

```bash
# no window; random inputs for 10 s; prints fps / bandwidth / input->frame latency
python -m cloudpac.client --host <SERVER_IP> --headless --duration 10 --random-inputs --screenshot last.png
# record a session's inputs, replay them later
python -m cloudpac.client --host <SERVER_IP> --record traces/my-run.jsonl
python -m cloudpac.client --host <SERVER_IP> --headless --replay traces/example.jsonl
pytest
```

## Evaluation

See [evaluation instructions](docs/evaluation.md) for latency logging, repeated
runs, CSV/JSON reports, and Linux server-side rate/delay controls
(`tools/netem.sh` named `tc`/`netem` profiles on the VM).

## Play a GBA ROM

Place your GBA ROM at `roms/pacman.gba`. Build the mGBA
worker using the instructions under **Headless GBA emulation** below.
Run these commands from the repository directory.

**Server:**

```bash
source .venv/bin/activate
python -m cloudpac.server --host 0.0.0.0 --port 5280 \
  --source mgba --rom roms/pacman.gba
```

**Client window:**

```bash
source .venv/bin/activate
python -m cloudpac.client --host SERVER_IP --port 5280 --windowed
```

Replace `SERVER_IP` with the server's address (`127.0.0.1` if running on the
same computer). Allow TCP port 5280 in the server's firewall.

Directions are the arrow keys and WASD. The other keys follow
[mGBA defaults](https://github.com/mgba-emu/mgba#controls): X/Z = A/B,
Enter = Start, Backspace = Select. L and R stay on the on-screen buttons.
Esc quits; backtick toggles network metrics.

Keep the ROM on the server. Audio streaming is out of scope.

## Shared cloud server

A GCP VM runs the server so we can measure real network RTTs.

- **Host:** `136.70.204.5:5280`, VM `cloudpac-east` in `us-east4-a`, GCP project `cloudpac-65280-kp`.
- TODO: the source should play the pacman rom
- **Source:** `mgba` with `tests/fixtures/test.gba` at 30 fps, run as the `cloudpac` systemd service.
- **Connect:**

```bash
python -m cloudpac.client --host 136.70.204.5 --windowed
```

- **Firewall:** the rule `allow-cloudpac` only admits listed IPs. Ask the project owner to add yours.
- **Access:** SSH needs a Google account with Compute Instance Admin on the project.

```bash
gcloud config set project cloudpac-65280-kp
gcloud compute ssh cloudpac-east --zone=us-east4-a
```

Deploy new server code on the VM (the repo lives in `~/cloudpac`):

```bash
cd ~/cloudpac && git pull && sudo systemctl restart cloudpac
systemctl status cloudpac        # journalctl -u cloudpac -f for logs
```

The server has no authentication. Don't expose it beyond the firewall list. The VM costs
about $0.07/hr; stop it with `gcloud compute instances stop cloudpac-east --zone=us-east4-a`
if it won't be used for a while (the IP stays reserved). I think its fine to keep it running, I set a spend limit on my account so might just be easier. 

## Design

The server runs the authoritative emulator. The client samples controls, sends
each sample with a target display tick, and presents streamed frames. Confirmed
video and speculative patches share one ordered TCP connection.

### Frame and input timing

The emulator runs at $F$ ticks per second (about 59.73 Hz for mGBA). At display
stride $k$, the client samples and displays at $F/k$. The server keeps the
previous input for the first $k-1$ native ticks and applies the next sample on
the final tick. At stride 3, a change from Right to Left runs Right, Right, then
Left and sends the resulting display frame.

The default input lead targets two display ticks past the last confirmation.
Later samples advance the target one tick at a time. Each target is due one
display interval after sampling. The server moves late samples to the next
eligible tick. The client uses a matching preview when the target frame is due
and confirmation is still pending. A miss falls back to confirmed video, and
the next deadline stays on schedule.

### Prediction and cache reuse

A separate emulator worker expands paths breadth-first while the server receives
inputs. Each tree edge spans one display interval. Branches share the first
$k-1$ native ticks and differ on the final tick. Expansion stops at the
configured depth, the compute deadline, or the optional node cap. The server
sends confirmed video first and uses the remaining bandwidth for patches.

When the server confirms a predicted branch, it promotes that subtree and tells
the client which branch won. A cached path such as **Right → Left → Up**
becomes **Left → Up** after Right is confirmed. Each retained patch still
references its parent, with the new confirmed image as the root. The server
skips patches the client already has and sends missing descendants. A gap in
confirmations or a fresh authoritative state clears the cache. Both sides
negotiate cache reuse at connection time.

### Latency and bandwidth

The display interval is $T=k/F$. A bundle of $S$ bits takes $S/B$ seconds to
send over a downlink of $B$ bits per second. A stream that sends one bundle per
interval can sustain $S \le BT$. Estimate delivery time $D$ from measured total
RTT, $S/B$, and a processing and queueing allowance. With one display interval
between sampling and presentation, the network model calls for at least
$\max(0, \lceil D/T \rceil - 1)$ intervals of lookahead. The tree must also
span the distance from the confirmed state to the input target. Timely coverage
depends on which branches fit the compute and byte budgets.

### Codebase layout for Cloudpac

- `cloudpac/sources/base.py` — `FrameSource`: `controls / reset / step(held button ids) / render / snapshot / restore`. The only thing the server knows about the game. Speculation uses `snapshot()` → `step(guessed inputs)` → `render()` → `restore()`.
- `cloudpac/sources/stub_pacman.py` — default, ROM-free Pac-Man-like game (own maze/sprites, 2 ghosts, lives, score).
- `cloudpac/sources/mame.py` — placeholder for an emulator-backed source; raises `NotImplementedError`.
- `cloudpac/protocol.py` — wire format (length-prefixed binary messages over one TCP connection; documented at the top of the file). INPUT carries a set of button ids. HELLO carries the control catalog. Unknown keys, unknown message types, and trailing payload bytes are ignored.
- `cloudpac/controls.py` — the catalog: N buttons, `select_one` or `hold_many`.
- `cloudpac/ui.py` — button layout and press/release rules, with no pygame import.
- `cloudpac/server.py` / `cloudpac/client.py` — as described above; one independent game session per client connection. The client draws the catalog; it does not hardcode four directions.
- `cloudpac/play.py` — start a local server process and a client process against it.

## Headless GBA emulation

The `mgba` source uses the `emulayer` Python package and a small native mGBA
worker subprocess. It supports immutable branching states, RGB frames, canonical
promotion, and checkpoints. Networking and playback pacing remain in cloudpac.

On Debian/Ubuntu, install `build-essential libmgba-dev`, then run `make`.
Alternatively install CMake, curl, make and a C compiler and run
`sh tools/build_mgba.sh` to build pinned mGBA 0.10.5 headlessly under `build/`.
On macOS the same script works; with a working Homebrew mGBA library you can
instead use `make MGBA_PREFIX=/opt/homebrew`.

```bash
python -m cloudpac.play --source mgba --rom roms/pacman.gba --display-fps 30
# No window: run the complete server/client path for five seconds
python -m cloudpac.play --source mgba --rom roms/pacman.gba --display-fps 30 --headless --duration 5 --random-inputs
pytest
```

mGBA runs at its native 59.73 Hz. Pass `--display-fps 30` to the client or
`cloudpac.play` for half rate, or `20` for one third. Omit it for full rate.
The server accepts nominal 60/k or exact native rates divided by integer k.
For each group of k ticks, the previous held input continues for k−1 ticks.
The final tick consumes the newest sample and sends the resulting video frame.
The client samples once per display interval. Previews use the same timing.

`MgbaFrameSource.snapshot()` returns an immutable `State`; `restore(state)`
switches the adapter's current state back to it. The next step branches from that
snapshot, so speculative exploration can roll back without files or copying.
See [the emulayer API](docs/emulayer.md) for direct branching and checkpoint use.
Emulator integration tests skip when the worker has not been built; the existing
stub tests do not require mGBA. Generated libraries, workers, and images stay in
ignored `build/`; only the original homebrew ROM fixture is committed.
