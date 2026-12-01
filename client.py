"""Thin stdlib-only CLI client for Machi Koro 2 HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def _request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = base_url.rstrip("/") + path
    data: bytes | None = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw}
        return exc.code, body


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Machi Koro 2 thin CLI client.")
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="Server base URL.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_state = sub.add_parser("state", help="Fetch redacted game state for a player.")
    p_state.add_argument("--player", type=int, required=True, help="Player ID (0-4).")

    p_act = sub.add_parser("act", help="Submit an action as JSON.")
    p_act.add_argument("--player", type=int, required=True, help="Player ID (0-4).")
    p_act.add_argument("--json", dest="action_json", required=True, help="Action JSON string.")
    p_act.add_argument("--reasoning", default="", help="Optional agent reasoning string.")

    sub.add_parser("audit", help="Verify hash chain and replay match state.")

    p_reset = sub.add_parser("reset", help="Reset match in server RAM.")
    p_reset.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p_reset.add_argument("--max-turns", type=int, default=None, help="Optional turn limit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "state":
        status, body = _request_json(args.url, "GET", f"/state?player_id={args.player}")
    elif args.command == "act":
        try:
            action_obj: Any = json.loads(args.action_json)
        except json.JSONDecodeError:
            # Forward raw string so server guardrail handles malformed JSON and retries/fallbacks
            action_obj = args.action_json
        status, body = _request_json(
            args.url,
            "POST",
            "/act",
            {"player_id": args.player, "action": action_obj, "reasoning": args.reasoning},
        )
    elif args.command == "audit":
        status, body = _request_json(args.url, "GET", "/audit")
    else:
        payload: dict[str, Any] = {"seed": args.seed, "max_turns": args.max_turns}
        status, body = _request_json(args.url, "POST", "/reset", payload)

    print(json.dumps(body, separators=(",", ":"), ensure_ascii=False))
    return 0 if 200 <= status < 300 else 1


if __name__ == "__main__":
    sys.exit(main())
