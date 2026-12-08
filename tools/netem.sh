#!/usr/bin/env bash
# Apply / clear CloudPAC Linux egress impairments with tc/netem.
set -euo pipefail

PORT=5280
IFACE=""
LIMIT=100
HANDLE_ROOT="1:"
HANDLE_NETEM="30:"

usage() {
  cat <<'EOF'
Apply / clear CloudPAC Linux egress impairments with tc/netem.

Shapes IPv4 TCP from the game server port (default 5280) on one NIC.
Uplink from the client is unchanged. Requires root (sudo) on Linux.

Usage:
  tools/netem.sh list
  tools/netem.sh status [--iface IFACE]
  sudo tools/netem.sh apply PROFILE [--iface IFACE] [--port PORT]
  sudo tools/netem.sh clear [--iface IFACE]

Discover the interface that reaches the client:
  ip route get CLIENT_IP    # use the name after "dev"
EOF
  echo
  echo "Profiles:"
  list_profiles | sed 's/^/  /'
}

die() { echo "netem: $*" >&2; exit 1; }

need_linux() {
  [[ "$(uname -s)" == "Linux" ]] || die "Linux only (tc/netem). On macOS use the GCP VM."
}

need_root() {
  [[ "$(id -u)" -eq 0 ]] || die "run with sudo for apply/clear"
}

need_tc() {
  command -v tc >/dev/null 2>&1 || die "tc not found (install iproute2)"
}

resolve_iface() {
  if [[ -n "$IFACE" ]]; then
    return
  fi
  if [[ -n "${GAME_IFACE:-}" ]]; then
    IFACE="$GAME_IFACE"
    return
  fi
  # Prefer the default-route NIC when none is given.
  IFACE="$(ip -o route show default 2>/dev/null | awk '{for (i=1;i<=NF;i++) if ($i=="dev") {print $(i+1); exit}}')"
  [[ -n "$IFACE" ]] || die "set --iface or GAME_IFACE (could not infer default route NIC)"
}

# Print: name|description|netem-args (space-separated tokens after "netem")
profiles_table() {
  cat <<'EOF'
unshaped|no impairment (clears qdisc)|
delay40|40ms added downlink delay|delay 40ms
delay80|80ms added downlink delay|delay 80ms
delay120|120ms added downlink delay|delay 120ms
rate1m|1 Mbit/s downlink cap|rate 1mbit
rate2m|2 Mbit/s downlink cap|rate 2mbit
rate5m|5 Mbit/s downlink cap|rate 5mbit
delay80_rate5m|80ms delay + 5 Mbit/s (doc example)|delay 80ms rate 5mbit
delay80_rate2m|80ms delay + 2 Mbit/s|delay 80ms rate 2mbit
jitter20|80ms delay ±20ms uniform jitter|delay 80ms 20ms distribution uniform
loss1|1% downlink loss|loss 1%
loss3|3% downlink loss|loss 3%
delay80_loss1|80ms delay + 1% loss|delay 80ms loss 1%
EOF
}

list_profiles() {
  profiles_table | while IFS='|' read -r name desc _args; do
    printf '%-18s %s\n' "$name" "$desc"
  done
}

profile_args() {
  local name="$1" row
  row="$(profiles_table | awk -F'|' -v n="$name" '$1==n {print; exit}')"
  [[ -n "$row" ]] || return 1
  printf '%s\n' "$row"
}

qdisc_clear() {
  resolve_iface
  if tc qdisc show dev "$IFACE" | grep -q "qdisc prio ${HANDLE_ROOT%:} "; then
    tc qdisc del dev "$IFACE" root handle "$HANDLE_ROOT" || true
    echo "cleared root prio on $IFACE"
  else
    # Still try a generic root delete if our handle is present another way.
    if tc qdisc show dev "$IFACE" | grep -q "netem"; then
      tc qdisc del dev "$IFACE" root 2>/dev/null || true
      echo "cleared root qdisc on $IFACE"
    else
      echo "no CloudPAC netem root on $IFACE"
    fi
  fi
}

qdisc_status() {
  resolve_iface
  echo "iface=$IFACE port=$PORT"
  echo "--- qdisc ---"
  tc -s qdisc show dev "$IFACE"
  echo "--- filter (parent $HANDLE_ROOT) ---"
  tc -s filter show dev "$IFACE" parent "$HANDLE_ROOT" 2>/dev/null || echo "(none)"
}

qdisc_apply() {
  local name="$1"
  local row args
  row="$(profile_args "$name")" || die "unknown profile '$name' (see: $0 list)"
  IFS='|' read -r _name _desc args <<<"$row"

  if [[ "$name" == "unshaped" || -z "${args// }" ]]; then
    qdisc_clear
    return
  fi

  resolve_iface
  # Replace any previous CloudPAC root so profiles are mutually exclusive.
  if tc qdisc show dev "$IFACE" | grep -Eq "qdisc (prio|netem) "; then
    tc qdisc del dev "$IFACE" root 2>/dev/null || true
  fi

  # Non-matching traffic stays on band 1:1 / 1:2 (unshaped). Game port → 1:3.
  # shellcheck disable=SC2086
  tc qdisc add dev "$IFACE" root handle "$HANDLE_ROOT" prio bands 3 \
    priomap 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  # shellcheck disable=SC2086
  tc qdisc add dev "$IFACE" parent 1:3 handle "$HANDLE_NETEM" netem $args limit "$LIMIT"
  tc filter add dev "$IFACE" protocol ip parent "$HANDLE_ROOT" prio 1 u32 \
    match ip protocol 6 0xff \
    match ip sport "$PORT" 0xffff \
    flowid 1:3

  echo "applied profile=$name iface=$IFACE port=$PORT limit=$LIMIT"
  echo "  netem $args"
}

# ---- argv ----
CMD="${1:-}"
shift || true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iface) IFACE="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --limit) LIMIT="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done

# Allow flags after the profile name too: apply delay80 --iface ens4
PROFILE=""
case "${CMD}" in
  apply)
    PROFILE="${1:-}"
    [[ -n "$PROFILE" ]] || die "usage: $0 apply PROFILE [--iface IFACE] [--port PORT]"
    shift || true
    ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iface) IFACE="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --limit) LIMIT="${2:-}"; shift 2 ;;
    *) die "unexpected argument: $1" ;;
  esac
done

case "$CMD" in
  list) list_profiles ;;
  ""|-h|--help) usage ;;
  status)
    need_linux; need_tc
    qdisc_status
    ;;
  clear)
    need_linux; need_tc; need_root
    qdisc_clear
    ;;
  apply)
    need_linux; need_tc; need_root
    qdisc_apply "$PROFILE"
    ;;
  *) die "unknown command '$CMD' (list|status|apply|clear)" ;;
esac
