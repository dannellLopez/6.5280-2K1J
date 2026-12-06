# 6.5280-2K1J — Cloud-gaming networks project

A server hosts a game (simplified to pacman), captures a frame every tick, encodes it and
streams it over the network. A thin client on the player's machine displays the
frames and sends button presses back. A **minimal** deadline/network-aware frame
scheduler can lower JPEG quality and skip sends under congestion (`--scheduler minimal`).
Speculative rendering and richer adaptive pacing are still future work.

![stub frame](docs/stub-frame.png)

## Quick start

Requires Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # numpy, Pillow, pygame, pytest
```

**Server** (machine that hosts the game; works with no ROM and no emulator):

```bash
python -m cloudpac.server --host 0.0.0.0 --port 5280
```

**Client** (your local machine; opens a window):

```bash
python -m cloudpac.client --host <SERVER_IP_OR_HOSTNAME> --port 5280
```

The window shows the streamed frames and one button for each control the server
advertises. Pac-Man advertises four: Up, Down, Left, Right. Click a button, or
use its keys (arrows or WASD). Esc quits. A different game can advertise a
different number of buttons; the client builds the bar from that catalog.

Press **\`** (backtick) to toggle the Overwatch-style netgraph (live values +
sparklines). Keys **1–6** toggle FPS / NET / LAT / JIT / CPU / MEM while it is
visible. (F3 also works; on macOS Mission Control often eats F3, so prefer
backtick.) LAT is input→frame latency and stays `--` until you press a control.
Units auto-scale (kb/s vs Mb/s). Overlay is client-side only — not baked into
the JPEG stream.

The server address is the only thing you change to play against a remote
machine. Open TCP port `5280` in the server's firewall / cloud security group.

**Both on this machine** (a server process and a client process):

```bash
python -m cloudpac.play
```

Opens a fullscreen window on the device that the streamed frame as large as
the screen allows, and the buttons in a strip across the bottom. Esc closes
it and stops the local server. The same two processes with no window:

```bash
python -m cloudpac.play --headless --duration 5 --random-inputs
```

The client needs `numpy`, `Pillow` and `pygame`; the server only `numpy` and `Pillow`.

### Headless client, traces and tests

```bash
# no window; random inputs for 10 s; prints fps / bandwidth / input->frame latency
python -m cloudpac.client --host <SERVER_IP> --headless --duration 10 --random-inputs --screenshot last.png
# record a session's inputs, replay them later
python -m cloudpac.client --host <SERVER_IP> --record traces/my-run.jsonl
python -m cloudpac.client --host <SERVER_IP> --headless --replay traces/example.jsonl
pytest
```

Server flags: `--fps` (default 30), `--quality` (JPEG, default 80), `--source stub|mame|mgba`,
`--rom` / `--rom-dir`, `--deadline-ms`, `--scheduler off|minimal` (default `minimal`:
netmon-aware quality / deadline / skip). Client flags: `--scale`, `--headless`,
`--duration`, `--replay`, `--random-inputs`, `--record`, `--screenshot`.

Swap games by changing the ROM only — controls come from HELLO:

```bash
python -m cloudpac.play --source mgba --rom roms/game-a.gba --scheduler minimal
python -m cloudpac.play --source mgba --rom roms/game-b.gba --scheduler off
```


## Shared cloud server

A GCP VM runs the server so we can measure real network RTTs.

- **Host:** `136.70.204.5` (static IP, port `5280`), VM `cloudpac-east` in `us-east4-a`, GCP project `cloudpac-65280-kp`.
- **Source:** `mgba` with `tests/fixtures/test.gba` at 60 fps, run as the `cloudpac` systemd service.
- **Connect:**

```bash
python -m cloudpac.client --host 136.70.204.5 --windowed   # --windowed avoids the MacBook notch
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

## Current Architecture

```
 client machine                                     server machine
┌────────────────────────┐  INPUT (seq, button ids) ┌──────────────────────────────┐
│ buttons / keys / replay│ ───────────────────────▶│ session: latest button set  │
│ HUD (local metrics)    │   FEEDBACK (+ echo ts)  │ netmon: RTT / bw / loss /   │
│ decode JPEG, display   │ ───────────────────────▶│   queue occupancy           │
│ measure input→frame ms │◀─────────────────────── │ FrameSource.step → render    │
└────────────────────────┘   FRAME (tags + JPEG)   │   → JPEG encode → send/drop  │
                                                   └──────────────────────────────┘
```

Server netmon (`cloudpac/netmon.py`) updates on each FEEDBACK: RTT from echoed
`server_ts`, downlink/uplink kb/s, loss vs frames sent in the interval, and
TCP write-buffer occupancy vs `MAX_BACKLOG_BYTES`. Logged as `netmon ...`.


### Codebase layout for Cloudpac

- `cloudpac/sources/base.py` — `FrameSource`: `controls / reset / step(held button ids) / render / snapshot / restore`. The only thing the server knows about the game. Speculation will use `snapshot()` → `step(guessed inputs)` → `render()` → `restore()`.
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
python -m cloudpac.play --source mgba --rom tests/fixtures/test.gba --fps 60
# No window: run the complete server/client path for five seconds
python -m cloudpac.play --source mgba --rom tests/fixtures/test.gba --fps 60 --headless --duration 5 --random-inputs
pytest
```

The default source is still the ROM-free stub. mGBA advertises ten held buttons
with simultaneous input support. Each server tick advances one native GBA frame;
`--fps` controls server pacing, not the emulator's internal hardware clock.
The original test ROM displays button bits and a movable square; A/B change its
color. Initial boot takes several frames before gameplay pixels appear.

`MgbaFrameSource.snapshot()` returns an immutable `State`; `restore(state)`
switches the adapter's current state back to it. The next step branches from that
snapshot, so speculative exploration can roll back without files or copying.
See [the emulayer API](docs/emulayer.md) for direct branching and checkpoint use.
Emulator integration tests skip when the worker has not been built; the existing
stub tests do not require mGBA. Generated libraries, workers, and images stay in
ignored `build/`; only the original homebrew ROM fixture is committed.
