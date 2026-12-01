"""2-human + 3-bot online multiplayer tests (token auth, turn handoff, polling sync, host-only reset)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import server as mk_server
from server import MatchServerState, create_server


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = f"{base_url}{path}"
    data = (
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if payload is not None
        else None
    )
    req_headers: dict[str, str] = {}
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url=url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture
def mp_server(tmp_path: Path) -> Iterator[tuple[str, MatchServerState, Path]]:
    log_path = tmp_path / "mp_match_log.jsonl"
    httpd, state = create_server(
        host="127.0.0.1",
        port=0,
        log_path=log_path,
        seed=2028,
        humans=2,
        pve_mode=True,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state, log_path
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_two_human_startup_generates_distinct_tokens_and_seat_views(
    mp_server: tuple[str, MatchServerState, Path],
) -> None:
    base_url, state, _ = mp_server

    assert state.is_multiplayer is True
    assert state.require_tokens is True
    assert state.human_seats == {0, 1}
    assert set(state.seat_tokens.keys()) == {0, 1}

    tok0 = state.seat_tokens[0]
    tok1 = state.seat_tokens[1]
    assert isinstance(tok0, str) and len(tok0) >= 12
    assert isinstance(tok1, str) and len(tok1) >= 12
    assert tok0 != tok1

    # Seat 0 view on turn 0 (Seat 0 is active)
    s0, b0 = _http_json(base_url, "GET", f"/state?token={tok0}")
    assert s0 == 200
    assert b0["is_multiplayer"] is True
    assert b0["human_seats"] == [0, 1]
    assert b0["my_seat"] == 0
    assert b0["match_id"] == 1
    assert b0["latest_frame_seq"] == 0
    assert b0["missed_frames"] == []
    assert b0["active_player"] == 0
    assert len(b0["legal_actions"]) >= 1

    # Seat 1 view while Seat 0 is active -> legal_actions must be empty
    s1, b1 = _http_json(base_url, "GET", f"/state?token={tok1}")
    assert s1 == 200
    assert b1["my_seat"] == 1
    assert b1["legal_actions"] == []

    # Missing or invalid token -> spectator view (my_seat=None, no legal_actions)
    s_none, b_none = _http_json(base_url, "GET", "/state")
    assert s_none == 200
    assert b_none["my_seat"] is None
    assert b_none["legal_actions"] == []

    s_bad, b_bad = _http_json(base_url, "GET", "/state?token=wrong-token")
    assert s_bad == 200
    assert b_bad["my_seat"] is None
    assert b_bad["legal_actions"] == []

    # Player meta reflects 2 humans + 3 persona bots
    meta = b0["player_meta"]
    assert len(meta) == 5
    assert meta[0]["is_human"] is True
    assert meta[1]["is_human"] is True
    assert meta[2]["is_human"] is False and meta[2]["name"] == "Combo Multiplier"
    assert meta[3]["is_human"] is False and meta[3]["name"] == "Landmark Rusher"
    assert meta[4]["is_human"] is False and meta[4]["name"] == "Adaptive EV"


def test_act_auth_rejects_wrong_missing_and_invalid_tokens(
    mp_server: tuple[str, MatchServerState, Path],
) -> None:
    base_url, state, _ = mp_server
    tok1 = state.seat_tokens[1]

    # Missing token -> 403
    s_no, b_no = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": {"action_type": "PASS"}},
    )
    assert s_no == 403
    assert b_no["error"] == "Invalid or wrong seat token"

    # Invalid token via header -> 403
    s_bad, b_bad = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": {"action_type": "PASS"}},
        headers={"X-Seat-Token": "invalid-token"},
    )
    assert s_bad == 403
    assert b_bad["error"] == "Invalid or wrong seat token"

    # Seat 1 token on Seat 0's turn (body token) -> 403
    s_wrong_body, b_wrong_body = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 1, "action": {"action_type": "PASS"}, "token": tok1},
    )
    assert s_wrong_body == 403
    assert b_wrong_body["error"] == "Invalid or wrong seat token"

    # Seat 1 token via header claiming player_id=0 -> 403
    s_wrong_hdr, b_wrong_hdr = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": {"action_type": "PASS"}},
        headers={"X-Seat-Token": tok1},
    )
    assert s_wrong_hdr == 403
    assert b_wrong_hdr["error"] == "Invalid or wrong seat token"


def test_turn_handoff_seat0_to_seat1_then_bots_back_to_seat0(
    mp_server: tuple[str, MatchServerState, Path],
) -> None:
    base_url, state, log_path = mp_server
    tok0 = state.seat_tokens[0]
    tok1 = state.seat_tokens[1]

    # Seat 0 acts during setup -> stops at Seat 1 (no bot auto-step yet)
    _, st0 = _http_json(base_url, "GET", f"/state?token={tok0}")
    chosen0 = next(
        (a for a in st0["legal_actions"] if a["action_type"] == "BUILD_ESTABLISHMENT"),
        st0["legal_actions"][0],
    )
    sa0, ba0 = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": chosen0, "reasoning": "seat0 setup", "token": tok0},
    )
    assert sa0 == 200
    assert ba0["accepted"] is True
    assert ba0["bot_steps_executed"] == 0
    assert ba0["turn_frames"] == []
    assert ba0["active_player"] == 1
    assert ba0["latest_frame_seq"] == 1

    # Seat 0 cannot act on Seat 1's turn
    s_dup, _ = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": {"action_type": "PASS"}, "token": tok0},
    )
    assert s_dup == 403

    # Seat 1 sees its own legal actions
    _, st1 = _http_json(base_url, "GET", f"/state?token={tok1}")
    assert st1["my_seat"] == 1
    assert st1["active_player"] == 1
    assert len(st1["legal_actions"]) >= 1

    # Seat 1 acts -> bots 2, 3, 4 auto-step and stop back at Seat 0
    chosen1 = next(
        (a for a in st1["legal_actions"] if a["action_type"] == "BUILD_ESTABLISHMENT"),
        st1["legal_actions"][0],
    )
    sa1, ba1 = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 1, "action": chosen1, "reasoning": "seat1 setup"},
        headers={"X-Seat-Token": tok1},
    )
    assert sa1 == 200
    assert ba1["accepted"] is True
    assert ba1["bot_steps_executed"] == 3
    assert len(ba1["turn_frames"]) == 3
    assert [f["active_player"] for f in ba1["turn_frames"]] == [2, 3, 4]
    assert ba1["active_player"] == 0
    assert ba1["final_state"]["my_seat"] == 1
    assert ba1["latest_frame_seq"] == 5

    # Continue playing several rounds with both human seats + bot auto-steps
    for _ in range(16):
        _, s_cur = _http_json(base_url, "GET", f"/state?token={tok0}")
        if s_cur["game_over"]:
            break
        active = s_cur["active_player"]
        assert active in (0, 1)
        tok = tok0 if active == 0 else tok1
        _, actor_state = _http_json(base_url, "GET", f"/state?token={tok}")
        legal = actor_state["legal_actions"]
        assert len(legal) >= 1
        pick = next(
            (
                a
                for a in legal
                if a["action_type"] in ("BUILD_LANDMARK", "BUILD_ESTABLISHMENT", "ROLL_1_DIE")
            ),
            legal[0],
        )
        sc, bc = _http_json(
            base_url,
            "POST",
            "/act",
            {"player_id": active, "action": pick, "reasoning": f"seat{active}_turn"},
            headers={"X-Seat-Token": tok},
        )
        assert sc == 200
        assert bc["audit_verified"] is True
        assert bc["game_over"] or bc["active_player"] in (0, 1)

    s_aud, audit = _http_json(base_url, "GET", "/audit")
    assert s_aud == 200
    assert audit["hash_chain_valid"] is True
    assert audit["replay_exact_match"] is True
    assert audit["banker_audit_pass_rate"] == 1.0
    assert audit["log_entries"] == audit["total_steps"]
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == audit["total_steps"]


def test_state_polling_missed_frames_monotonic_seq(
    mp_server: tuple[str, MatchServerState, Path],
) -> None:
    base_url, state, _ = mp_server
    tok0 = state.seat_tokens[0]
    tok1 = state.seat_tokens[1]

    # Seat 0 acts (frame_seq=1)
    _, st0 = _http_json(base_url, "GET", f"/state?token={tok0}")
    _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": st0["legal_actions"][0], "token": tok0},
    )

    # Seat 1 acts (frame_seq=2) + bots 2, 3, 4 (frame_seq=3, 4, 5)
    _, st1 = _http_json(base_url, "GET", f"/state?token={tok1}")
    _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 1, "action": st1["legal_actions"][0], "token": tok1},
    )

    # Poll since_seq=0 -> all 5 frames in monotonic order
    s_all, b_all = _http_json(base_url, "GET", f"/state?since_seq=0&token={tok0}")
    assert s_all == 200
    assert b_all["latest_frame_seq"] == 5
    assert [f["frame_seq"] for f in b_all["missed_frames"]] == [1, 2, 3, 4, 5]
    assert [f["active_player"] for f in b_all["missed_frames"]] == [0, 1, 2, 3, 4]

    # Poll since_seq=1 -> frames 2..5 (Seat 1 + 3 bots)
    s_part, b_part = _http_json(base_url, "GET", f"/state?since_seq=1&token={tok0}")
    assert s_part == 200
    assert [f["frame_seq"] for f in b_part["missed_frames"]] == [2, 3, 4, 5]

    # Poll since_seq=5 -> caught up (empty)
    s_cur, b_cur = _http_json(base_url, "GET", f"/state?since_seq=5&token={tok0}")
    assert s_cur == 200
    assert b_cur["missed_frames"] == []

    # Omit since_seq -> empty missed_frames
    s_omit, b_omit = _http_json(base_url, "GET", f"/state?token={tok0}")
    assert s_omit == 200
    assert b_omit["missed_frames"] == []


def test_host_only_reset_increments_match_id_and_preserves_tokens(
    mp_server: tuple[str, MatchServerState, Path],
) -> None:
    base_url, state, _ = mp_server
    tok0 = state.seat_tokens[0]
    tok1 = state.seat_tokens[1]
    original_tokens = dict(state.seat_tokens)

    # Play 1 move so frame_seq > 0
    _, st0 = _http_json(base_url, "GET", f"/state?token={tok0}")
    _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": st0["legal_actions"][0], "token": tok0},
    )

    # Unauthenticated reset -> 403
    s_no, b_no = _http_json(base_url, "POST", "/reset", {"seed": 777})
    assert s_no == 403
    assert "Only the host (Seat 0) can reset the match" in b_no["error"]

    # Guest (Seat 1) reset -> 403
    s_guest, b_guest = _http_json(
        base_url,
        "POST",
        "/reset",
        {"seed": 777, "token": tok1},
    )
    assert s_guest == 403
    assert "Only the host (Seat 0) can reset the match" in b_guest["error"]

    # Host (Seat 0) reset -> 200, match_id=2, tokens preserved
    s_host, b_host = _http_json(
        base_url,
        "POST",
        "/reset",
        {"seed": 777},
        headers={"X-Seat-Token": tok0},
    )
    assert s_host == 200
    assert b_host["reset"] is True
    assert b_host["seed"] == 777
    assert b_host["match_id"] == 2
    assert state.seat_tokens == original_tokens

    # Guest's existing token still works on the new match
    s1_after, b1_after = _http_json(base_url, "GET", f"/state?since_seq=0&token={tok1}")
    assert s1_after == 200
    assert b1_after["my_seat"] == 1
    assert b1_after["match_id"] == 2
    assert b1_after["latest_frame_seq"] == 0
    assert b1_after["missed_frames"] == []


def test_cli_humans_2_prints_invite_links(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(mk_server, "DEFAULT_LOG_PATH", tmp_path / "cli_mp.jsonl")
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", lambda self: None)

    mk_server.main(["--humans", "2", "--port", "0"])
    out = capsys.readouterr().out

    assert "Host (Seat 0): http://127.0.0.1:" in out
    assert "/?seat=0&token=" in out
    assert "Guest (Seat 1): http://127.0.0.1:" in out
    assert "/?seat=1&token=" in out
    assert "trycloudflare.com" in out
