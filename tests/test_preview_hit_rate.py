from cloudpac.evaluation import summarize


def event(kind, t, **fields):
    return {"event": kind, "t": t, **fields}


def test_evaluation_reports_preview_hit_rate_overall_and_on_changes():
    events = [event("session", 0, metadata={"mode": "headless", "server": {"predictor": "pacman"}})]
    # Four inputs: the first and third change the held buttons.
    inputs = [(1, [16], True), (2, [16], False), (3, [32], True), (4, [32], False)]
    for seq, buttons, _ in inputs:
        events.append(event("input", seq * 0.1, seq=seq, buttons=buttons))
    events.append(event("preview_ready", 0.15, input_seq=1, tick=2, base_tick=1, preview_age_ms=1))
    events.append(event("preview_ready", 0.25, input_seq=2, tick=3, base_tick=1, preview_age_ms=1))
    events.append(event("preview_window_closed", 0.5, input_seq=3, reason="candidate_not_received",
                        candidate_seen=False))
    events.append(event("end", 1.0))
    summary = summarize(events)
    assert summary["predictor"] == "pacman"
    assert summary["preview_hits"] == 2
    assert summary["preview_hit_rate"] == 0.5
    assert summary["preview_inputs_changed"] == 2
    assert summary["preview_hit_rate_on_changes"] == 0.5  # seq 1 hit, seq 3 missed
