"""HTTP server, hash-chain audit, guardrail fallback, and CLI client tests."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import client
from server import create_server


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = f"{base_url}{path}"
    data = (
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if payload is not None
        else None
    )
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture
def live_server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    log_path = tmp_path / "match_log.jsonl"
    httpd, _ = create_server(
        host="127.0.0.1",
        port=0,
        log_path=log_path,
        seed=123,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", log_path
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_out_of_turn_act_rejected_403_and_redacted_legal_actions(
    live_server: tuple[str, Path],
) -> None:
    base_url, _ = live_server

    # Active player is 0 -> gets legal actions
    status0, body0 = _http_json(base_url, "GET", "/state?player_id=0")
    assert status0 == 200
    assert body0["active_player"] == 0
    assert len(body0["legal_actions"]) >= 1
    assert "rng" not in json.dumps(body0["redacted_state"]).lower()

    # Non-active player 2 -> legal_actions must be empty
    status2, body2 = _http_json(base_url, "GET", "/state?player_id=2")
    assert status2 == 200
    assert body2["legal_actions"] == []

    # Out-of-turn POST /act from player 2 -> 403
    status_act, body_act = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 2, "action": {"action_type": "PASS"}, "reasoning": "sneaky"},
    )
    assert status_act == 403
    assert "Out-of-turn" in body_act["error"]


def test_illegal_moves_return_400_and_third_failure_triggers_fallback(
    live_server: tuple[str, Path],
) -> None:
    base_url, log_path = live_server

    # 1st failure: malformed JSON string
    s1, b1 = _http_json(
        base_url,
        "POST",
        "/act",
        {"player_id": 0, "action": "{broken json", "reasoning": "bad1"},
    )
    assert s1 == 400
    assert b1["retries_remaining"] == 2
    assert b1["fallback_executed"] is False
    assert "JSONDecodeError" in b1["error"]

    # 2nd failure: illegal landmark build during SETUP_BUILD
    s2, b2 = _http_json(
        base_url,
        "POST",
        "/act",
        {
            "player_id": 0,
            "action": {"action_type": "BUILD_LANDMARK", "card_id": "launch_pad"},
            "reasoning": "bad2",
        },
    )
    assert s2 == 400
    assert b2["retries_remaining"] == 1
    assert b2["fallback_executed"] is False

    # 3rd failure: extra forbidden schema field -> triggers safe fallback PASS + advances turn
    s3, b3 = _http_json(
        base_url,
        "POST",
        "/act",
        {
            "player_id": 0,
            "action": {"action_type": "PASS", "cheat_coins": 99},
            "reasoning": "bad3",
        },
    )
    assert s3 == 200
    assert b3["fallback_executed"] is True
    assert b3["guardrail_violation"] is True
    assert b3["committed_action"]["action_type"] == "PASS"
    assert b3["active_player"] == 1

    # Verify audit records 1 violation for player 0 and valid hash chain
    sa, audit = _http_json(base_url, "GET", "/audit")
    assert sa == 200
    assert audit["hash_chain_valid"] is True
    assert audit["replay_exact_match"] is True
    assert audit["guardrail_violations_per_player"]["0"] == 1
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1


def test_multi_turn_sequence_hash_chain_replay_and_max_turns_reset(
    live_server: tuple[str, Path],
) -> None:
    base_url, log_path = live_server

    # Reset with seed=77, max_turns=2
    sr, br = _http_json(base_url, "POST", "/reset", {"seed": 77, "max_turns": 2})
    assert sr == 200
    assert br["reset"] is True
    assert br["seed"] == 77
    assert br["max_turns"] == 2

    # Play through 3 setup rounds (15 steps) + turns 1 and 2 until max_turns triggers game_over
    steps = 0
    while True:
        s0, st = _http_json(base_url, "GET", "/state?player_id=0")
        assert s0 == 200
        if st["game_over"]:
            break
        active = st["active_player"]
        _, active_st = _http_json(base_url, "GET", f"/state?player_id={active}")
        legal = active_st["legal_actions"]
        # Pick first legal non-PASS build/roll if available, else PASS
        chosen = next(
            (a for a in legal if a["action_type"] in ("BUILD_ESTABLISHMENT", "ROLL_2_DICE")),
            legal[0],
        )
        sa, ba = _http_json(
            base_url,
            "POST",
            "/act",
            {"player_id": active, "action": chosen, "reasoning": f"step_{steps}"},
        )
        assert sa == 200
        assert ba["audit_verified"] is True
        steps += 1
        assert steps < 100

    # Verify GET /audit passes hash chain and exact replay_game() match
    s_aud, audit = _http_json(base_url, "GET", "/audit")
    assert s_aud == 200
    assert audit["hash_chain_valid"] is True
    assert audit["replay_exact_match"] is True
    assert audit["banker_audit_pass_rate"] == 1.0
    assert audit["game_over"] is True
    assert audit["total_steps"] == steps
    assert audit["log_entries"] == steps

    # Tamper with match_log.jsonl and verify GET /audit catches broken hash chain
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["reasoning"] = "tampered_after_fact"
    lines[0] = json.dumps(tampered, separators=(",", ":"))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    s_tamper, audit_tamper = _http_json(base_url, "GET", "/audit")
    assert s_tamper == 200
    assert audit_tamper["hash_chain_valid"] is False


def test_thin_cli_client_end_to_end(
    live_server: tuple[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    base_url, _ = live_server

    assert client.main(["--url", base_url, "reset", "--seed", "99", "--max-turns", "3"]) == 0
    reset_out = json.loads(capsys.readouterr().out)
    assert reset_out["reset"] is True

    assert client.main(["--url", base_url, "state", "--player", "0"]) == 0
    state_out = json.loads(capsys.readouterr().out)
    assert state_out["active_player"] == 0

    assert (
        client.main(
            [
                "--url",
                base_url,
                "act",
                "--player",
                "0",
                "--json",
                '{"action_type":"PASS"}',
                "--reasoning",
                "cli_pass",
            ]
        )
        == 0
    )
    act_out = json.loads(capsys.readouterr().out)
    assert act_out["accepted"] is True
    assert act_out["active_player"] == 1

    assert client.main(["--url", base_url, "audit"]) == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["hash_chain_valid"] is True
    assert audit_out["replay_exact_match"] is True


@pytest.fixture
def pve_server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    log_path = tmp_path / "pve_match_log.jsonl"
    httpd, _ = create_server(
        host="127.0.0.1",
        port=0,
        log_path=log_path,
        seed=2027,
        pve_mode=True,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", log_path
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_root_serves_index_html(pve_server: tuple[str, Path]) -> None:
    base_url, _ = pve_server
    with urllib.request.urlopen(f"{base_url}/", timeout=10) as resp:
        assert resp.status == 200
        assert "text/html" in resp.headers.get("Content-Type", "")
        html = resp.read().decode("utf-8")
        assert "Machi Koro 2" in html
        assert "New Game" in html


def test_pve_auto_advance_and_audit_integrity(pve_server: tuple[str, Path]) -> None:
    base_url, log_path = pve_server

    # Play through all 3 setup rounds + several regular turns acting ONLY as Player 0
    for _ in range(12):
        s0, st = _http_json(base_url, "GET", "/state?player_id=0")
        assert s0 == 200
        assert st["pve_mode"] is True
        if st["game_over"]:
            break
        assert st["active_player"] == 0
        legal = st["legal_actions"]
        assert len(legal) >= 1

        chosen = next(
            (a for a in legal if a["action_type"] in ("BUILD_LANDMARK", "BUILD_ESTABLISHMENT", "ROLL_1_DIE")),
            legal[0],
        )
        sa, ba = _http_json(
            base_url,
            "POST",
            "/act",
            {"player_id": 0, "action": chosen, "reasoning": "pve_test_step"},
        )
        assert sa == 200
        assert ba["accepted"] is True
        assert ba["audit_verified"] is True
        # Whenever Player 0's action ended their turn, bots 1..4 auto-advanced back to Player 0 (or game_over)
        assert ba["game_over"] or ba["active_player"] == 0

    s_aud, audit = _http_json(base_url, "GET", "/audit")
    assert s_aud == 200
    assert audit["hash_chain_valid"] is True
    assert audit["replay_exact_match"] is True
    assert audit["banker_audit_pass_rate"] == 1.0
    assert audit["total_turns"] >= 2
    assert audit["log_entries"] == audit["total_steps"]
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == audit["total_steps"]


def test_pve_reset_with_null_seed(pve_server: tuple[str, Path]) -> None:
    base_url, _ = pve_server

    sr, br = _http_json(base_url, "POST", "/reset", {"seed": None, "max_turns": 5})
    assert sr == 200
    assert br["reset"] is True
    assert isinstance(br["seed"], int)
    assert br["pve_mode"] is True
    assert br["max_turns"] == 5

    s0, st = _http_json(base_url, "GET", "/state?player_id=0")
    assert s0 == 200
    assert st["active_player"] == 0
    assert len(st["player_meta"]) == 5
    assert st["player_meta"][1]["name"] == "Tax Collector"
    assert st["player_meta"][2]["name"] == "Combo Multiplier"
    assert st["player_meta"][3]["name"] == "Landmark Rusher"
    assert st["player_meta"][4]["name"] == "Adaptive EV"
