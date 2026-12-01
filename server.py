"""Local HTTP server wrapping the Machi Koro 2 engine and Banker auditor strictly in RAM."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from agents import GuardrailCoordinator, PlayerAgentProtocol, create_pve_bots
from banker import BankerAgent
from engine import MachiKoroEngine, replay_game
from schema import CardRegistry, PlayerAction, validate_deck_counts

ROOT = Path(__file__).resolve().parent
DEFAULT_CARDS_PATH = ROOT / "cards.json"
DEFAULT_LOG_PATH = ROOT / "match_log.jsonl"
DEFAULT_INDEX_PATH = ROOT / "index.html"
GENESIS_HASH = "0" * 64


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_entry_hash(record_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(record_without_hash).encode("utf-8")).hexdigest()


def verify_hash_chain(log_path: Path) -> tuple[bool, int, str]:
    """Verify SHA-256 hash chain integrity of match_log.jsonl."""
    if not log_path.exists():
        return True, 0, "No log file present."

    expected_prev = GENESIS_HASH
    count = 0
    for idx, raw_line in enumerate(log_path.read_text(encoding="utf-8").splitlines()):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return False, idx, f"Invalid JSON at line {idx + 1}: {exc}"

        if not isinstance(record, dict):
            return False, idx, f"Non-object JSON at line {idx + 1}."

        if record.get("prev_hash") != expected_prev:
            return (
                False,
                idx,
                f"Broken prev_hash at line {idx + 1}: expected {expected_prev}, got {record.get('prev_hash')}.",
            )

        recorded_hash = record.get("entry_hash")
        body = {k: v for k, v in record.items() if k != "entry_hash"}
        recomputed = _compute_entry_hash(body)
        if recorded_hash != recomputed:
            return (
                False,
                idx,
                f"Hash mismatch at line {idx + 1}: expected {recomputed}, got {recorded_hash}.",
            )

        expected_prev = recorded_hash
        count += 1

    return True, count, f"Verified {count} hash-chained record(s)."


def _format_card_effect_text(card: Any, name_map: dict[str, str] | None = None) -> str:
    """Format a CardDefinition's rules effect into concise human-readable text."""
    raw_eff = card.effect
    eff = raw_eff.model_dump(mode="json") if hasattr(raw_eff, "model_dump") else (raw_eff or {})
    etype = eff.get("type", "")
    category = card.category.value

    def _coin_word(n: int) -> str:
        return "coin" if n == 1 else "coins"

    def _join_icons(icons: list[str]) -> str:
        return "/".join(icons)

    text = ""
    if etype == "bank_income":
        coins = int(eff.get("coins", 0))
        if category == "blue":
            text = f"On anyone's turn, get {coins} {_coin_word(coins)} from the bank."
        else:
            text = f"On your turn, get {coins} {_coin_word(coins)} from the bank."
    elif etype == "steal_from_active":
        coins = int(eff.get("coins", 0))
        text = f"On another player's turn, take {coins} {_coin_word(coins)} from the player who rolled."
    elif etype == "bank_income_per_icon":
        coins_per = int(eff.get("coins_per_icon", 0))
        icons = _join_icons(list(eff.get("target_icons", [])))
        text = f"On your turn, get {coins_per} {_coin_word(coins_per)} from the bank for each {icons} icon you own."
    elif etype == "swap_establishment":
        text = "On your turn, you may swap 1 establishment with another player (can swap Business Center itself)."
    elif etype == "steal_from_all_opponents":
        coins = int(eff.get("coins", 0))
        if category == "purple":
            text = f"On your turn, take {coins} {_coin_word(coins)} from every other player."
        else:
            text = f"Take {coins} {_coin_word(coins)} from every other player."
    elif etype == "steal_half_from_rich_opponents":
        threshold = int(eff.get("min_coins_exclusive", 10))
        text = f"Take half the coins (rounded down) from every opponent with more than {threshold} coins."
    elif etype == "immediate_extra_turn":
        text = "Take another turn immediately after this turn."
    elif etype == "redistribute_coins_evenly":
        text = "Collect all players' coins and redistribute them evenly (bank tops up any remainder)."
    elif etype == "steal_from_opponents_per_icon":
        coins_per = int(eff.get("coins_per_icon", 0))
        icons = _join_icons(list(eff.get("target_icons", [])))
        text = f"Take {coins_per} {_coin_word(coins_per)} from each opponent for every {icons} icon they own."
    elif etype == "steal_from_opponents_per_landmark":
        coins_per = int(eff.get("coins_per_landmark", 0))
        text = f"Take {coins_per} {_coin_word(coins_per)} from each opponent for every landmark they own."
    elif etype == "icon_income_bonus":
        bonus = int(eff.get("bonus_coins", 0))
        icons = _join_icons(list(eff.get("target_icons", [])))
        text = f"Each {icons} establishment earns +{bonus} extra {_coin_word(bonus)} per copy when activated."
    elif etype == "no_build_bonus":
        coins = int(eff.get("coins", 0))
        text = f"If you pass without building on your turn, get {coins} {_coin_word(coins)} from the bank."
    elif etype == "steal_on_doubles":
        coins = int(eff.get("coins", 0))
        text = f"When you roll doubles, take {coins} {_coin_word(coins)} from every other player."
    elif etype == "zero_income_relief":
        coins = int(eff.get("coins", 0))
        dice_cnt = int(eff.get("requires_dice_count", 2))
        text = f"When you roll {dice_cnt} dice and earn 0 coins from any source, get {coins} {_coin_word(coins)} from the bank."
    elif etype == "instant_win":
        text = "You immediately win the game!"
    elif etype == "landmark_cost_discount":
        discount = int(eff.get("discount_coins", 0))
        targets = eff.get("target_card_ids")
        if targets:
            resolved = [name_map.get(cid, cid) if name_map else cid for cid in targets]
            text = f"Reduces the cost of {', '.join(resolved)} by {discount} {_coin_word(discount)}."
        else:
            text = f"Reduces the cost of your future landmarks by {discount} {_coin_word(discount)}."
    elif etype == "extra_turn_on_doubles":
        text = "When you roll doubles, take an extra turn (max 1 extra turn in a row)."
    elif etype == "moving_company":
        text = "When you roll doubles, you must give 1 of your establishments to another player after activations."
    elif etype == "bank_coins_on_roll_total":
        target_total = int(eff.get("target_total", 12))
        coins = int(eff.get("coins", 0))
        text = f"When you roll a total of {target_total}, get {coins} {_coin_word(coins)} from the bank."
    else:
        text = f"{etype}: {json.dumps(eff, sort_keys=True)}"

    if category == "landmark":
        timing_label = "Immediate" if (card.timing and card.timing.value == "immediate") else "Ongoing"
        scope_label = "Builder only" if (card.scope and card.scope.value == "builder_only") else "All players"
        text = f"{timing_label} ({scope_label}): {text}"
        bc = getattr(card, "build_condition", None)
        bc_val = bc.value if hasattr(bc, "value") else bc
        if bc_val == "only_player_without_landmarks":
            text = f"Build requirement: You must have 0 landmarks. {text}"

    return text


class MatchServerState:
    """Thread-safe RAM state holder for active Machi Koro 2 match & Banker auditor."""

    def __init__(
        self,
        cards_path: Path = DEFAULT_CARDS_PATH,
        log_path: Path = DEFAULT_LOG_PATH,
        seed: int = 42,
        max_turns: int | None = None,
        pve_mode: bool = False,
        index_path: Path = DEFAULT_INDEX_PATH,
        human_seats: set[int] | list[int] | tuple[int, ...] | None = None,
        require_tokens: bool | None = None,
        seat_tokens: dict[int, str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.cards_path = Path(cards_path)
        self.log_path = Path(log_path)
        self.index_path = Path(index_path)
        self.registry = CardRegistry.from_json(self.cards_path)
        validate_deck_counts(self.registry, strict_full=True)

        if human_seats is None:
            resolved_seats = {0}
        else:
            resolved_seats = set()
            for seat in human_seats:
                if not isinstance(seat, int) or isinstance(seat, bool) or not (0 <= seat < 5):
                    raise ValueError(f"Invalid human seat id: {seat!r}. Must be int in 0..4.")
                resolved_seats.add(seat)
            if not resolved_seats:
                raise ValueError("human_seats must not be empty.")

        self.human_seats: set[int] = resolved_seats
        self.is_multiplayer: bool = len(self.human_seats) > 1
        self.require_tokens: bool = (
            self.is_multiplayer if require_tokens is None else bool(require_tokens)
        )
        if self.require_tokens:
            tokens: dict[int, str] = dict(seat_tokens) if seat_tokens else {}
            for seat in sorted(self.human_seats):
                if seat not in tokens or not tokens[seat]:
                    tokens[seat] = secrets.token_urlsafe(12)
            self.seat_tokens: dict[int, str] = tokens
        else:
            self.seat_tokens = dict(seat_tokens) if seat_tokens else {}

        self.match_id: int = 1
        self._frame_seq: int = 0
        self._frame_history: list[dict[str, Any]] = []

        self.seed = seed
        self.max_turns = max_turns
        self.pve_mode = pve_mode
        self._pve_bots: dict[int, PlayerAgentProtocol] = {}
        self.engine: MachiKoroEngine
        self.banker: BankerAgent
        self.forced_game_over = False
        self.step_failures = 0
        self.step_errors: list[str] = []
        self.guardrail_violations_per_player: dict[int, int] = {i: 0 for i in range(5)}
        self._last_hash = GENESIS_HASH

        self._card_catalog: dict[str, dict[str, Any]] = {
            c.card_id: {
                "card_id": c.card_id,
                "name": c.name,
                "deck": c.deck.value,
                "category": c.category.value,
                "icon": c.icon.value,
                "cost": c.cost,
                "landmark_costs": list(c.landmark_costs) if c.landmark_costs else None,
                "activation_numbers": list(c.activation_numbers),
                "timing": c.timing.value if c.timing else None,
                "scope": c.scope.value if c.scope else None,
            }
            for c in self.registry.cards
        }
        name_map = {c.card_id: c.name for c in self.registry.cards}
        self._cards_dictionary: dict[str, dict[str, Any]] = {
            c.card_id: {
                "card_id": c.card_id,
                "name": c.name,
                "type": "landmark" if c.category.value == "landmark" else "establishment",
                "color": c.category.value,
                "icon": c.icon.value,
                "cost": c.cost if c.cost is not None else (list(c.landmark_costs) if c.landmark_costs else None),
                "landmark_costs": list(c.landmark_costs) if c.landmark_costs else None,
                "activation_numbers": list(c.activation_numbers),
                "quantity": c.quantity,
                "deck": c.deck.value,
                "timing": c.timing.value if c.timing else None,
                "scope": c.scope.value if c.scope else None,
                "effect_text": _format_card_effect_text(c, name_map),
            }
            for c in self.registry.cards
        }

        self._init_match(seed=seed, max_turns=max_turns, pve_mode=pve_mode)

    def _init_match(
        self,
        seed: int,
        max_turns: int | None,
        pve_mode: bool | None = None,
    ) -> None:
        if max_turns is not None and max_turns < 1:
            raise ValueError("max_turns must be >= 1 or None.")
        if pve_mode is not None:
            self.pve_mode = pve_mode
        self.seed = seed
        self.max_turns = max_turns
        self._pve_bots = (
            {pid: bot for pid, bot in create_pve_bots().items() if pid not in self.human_seats}
            if self.pve_mode
            else {}
        )
        self._frame_seq = 0
        self._frame_history = []
        self.engine = MachiKoroEngine(registry=self.registry, seed=seed, num_players=5)
        self.banker = BankerAgent(num_players=5)
        self.banker.audit_latest_transactions(
            self.engine.ledger, step_index=0, turn=self.engine.turn_number
        )
        self.forced_game_over = False
        self.step_failures = 0
        self.step_errors = []
        self.guardrail_violations_per_player = {i: 0 for i in range(5)}
        self._last_hash = GENESIS_HASH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    @property
    def game_over(self) -> bool:
        return self.engine.is_game_over or self.forced_game_over

    def _update_max_turns_flag(self) -> None:
        if self.max_turns is not None and self.engine.turn_number > self.max_turns:
            self.forced_game_over = True

    def _append_log_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = {
            "prev_hash": self._last_hash,
            **payload,
        }
        entry_hash = _compute_entry_hash(body)
        record = {**body, "entry_hash": entry_hash}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(_canonical_json(record) + "\n")
        self._last_hash = entry_hash
        return record

    def _player_meta(self) -> list[dict[str, Any]]:
        if not self.is_multiplayer:
            seats: list[dict[str, Any]] = [
                {"player_id": 0, "name": "You", "role": "Human Player", "is_human": True}
            ]
            for pid in range(1, 5):
                bot = self._pve_bots.get(pid)
                seats.append(
                    {
                        "player_id": pid,
                        "name": getattr(bot, "name", f"Player {pid}") if bot else f"Player {pid}",
                        "role": getattr(bot, "role_label", "Remote Agent") if bot else "Remote Agent",
                        "is_human": False,
                    }
                )
            return seats

        seats = []
        for pid in range(5):
            if pid in self.human_seats:
                name = "Host" if pid == 0 else ("Guest" if pid == 1 else f"Player {pid}")
                role = "Human Host" if pid == 0 else ("Human Guest" if pid == 1 else "Human Player")
                seats.append(
                    {
                        "player_id": pid,
                        "name": name,
                        "role": role,
                        "is_human": True,
                    }
                )
            else:
                bot = self._pve_bots.get(pid)
                seats.append(
                    {
                        "player_id": pid,
                        "name": getattr(bot, "name", f"Player {pid}") if bot else f"Player {pid}",
                        "role": getattr(bot, "role_label", "Remote Agent") if bot else "Remote Agent",
                        "is_human": False,
                    }
                )
        return seats

    def _recent_events(self, limit: int | None = None) -> list[dict[str, Any]]:
        events = [
            ev
            for ev in self.engine.event_log.events
            if ev.event_type not in ("action_committed", "banker_audit")
        ]
        selected = events[-limit:] if limit is not None else events
        return [ev.model_dump(mode="json") for ev in selected]

    def get_cards(self) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, self._cards_dictionary

    def get_export(self) -> tuple[int, str, bytes]:
        with self._lock:
            filename = f"mk2_seed_{self.seed}.jsonl"
            data = self.log_path.read_bytes() if self.log_path.exists() else b""
            return HTTPStatus.OK, filename, data

    def _resolve_seat(self, token: str | None) -> int | None:
        if not token or not isinstance(token, str):
            return None
        for seat, expected in self.seat_tokens.items():
            if secrets.compare_digest(token, expected):
                return seat
        return None

    def _record_frame_locked(
        self,
        acting_player: int,
        balances_before: dict[int, int],
        events_before_count: int,
    ) -> dict[str, Any]:
        balances_after = self.engine.ledger.snapshot_balances()
        coin_deltas = {
            str(pid): balances_after[pid] - balances_before[pid]
            for pid in range(5)
            if balances_after[pid] != balances_before[pid]
        }
        step_events = [
            ev.model_dump(mode="json")
            for ev in self.engine.event_log.events[events_before_count:]
            if ev.event_type not in ("action_committed", "banker_audit")
        ]
        board_snapshot = self.engine.get_redacted_state(0).model_dump(mode="json")
        rolled_this_step = any(ev["event_type"] == "dice_rolled" for ev in step_events)
        self._frame_seq += 1
        frame = {
            "frame_seq": self._frame_seq,
            "active_player": acting_player,
            "dice_roll": board_snapshot["last_roll"] if rolled_this_step else None,
            "events": step_events,
            "coin_deltas": coin_deltas,
            "board_snapshot": board_snapshot,
        }
        self._frame_history.append(frame)
        return frame

    def _build_state_payload_locked(
        self,
        player_id: int,
        *,
        my_seat: int | None = 0,
        since_seq: int | None = None,
        allow_legal_actions: bool = True,
    ) -> dict[str, Any]:
        redacted = self.engine.get_redacted_state(player_id).model_dump(mode="json")
        is_over = self.game_over
        legal: list[dict[str, Any]] = []
        if allow_legal_actions and not is_over and player_id == self.engine.acting_player:
            legal = [
                a.model_dump(mode="json")
                for a in self.engine.get_legal_actions(player_id)
            ]

        missed_frames = (
            [f for f in self._frame_history if f["frame_seq"] > since_seq]
            if since_seq is not None
            else []
        )

        return {
            "turn_number": self.engine.turn_number,
            "phase": self.engine.phase.value,
            "active_player": self.engine.active_player,
            "game_over": is_over,
            "winner": self.engine.winner,
            "pve_mode": self.pve_mode,
            "seed": self.seed,
            "player_meta": self._player_meta(),
            "card_catalog": self._card_catalog,
            "recent_events": self._recent_events(),
            "redacted_state": redacted,
            "legal_actions": legal,
            "is_multiplayer": self.is_multiplayer,
            "human_seats": sorted(self.human_seats),
            "my_seat": my_seat,
            "match_id": self.match_id,
            "latest_frame_seq": self._frame_seq,
            "missed_frames": missed_frames,
        }

    def get_state(
        self,
        player_id: int | None = None,
        token: str | None = None,
        since_seq: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if player_id is not None and (
                not isinstance(player_id, int) or isinstance(player_id, bool) or not (0 <= player_id < 5)
            ):
                return HTTPStatus.BAD_REQUEST, {"error": "player_id must be an integer in 0..4."}
            if since_seq is not None and (
                not isinstance(since_seq, int) or isinstance(since_seq, bool) or since_seq < 0
            ):
                return HTTPStatus.BAD_REQUEST, {"error": "since_seq must be a non-negative integer."}

            if self.require_tokens:
                my_seat = self._resolve_seat(token)
                if my_seat is not None:
                    viewer_id = my_seat
                    allow_legal = True
                else:
                    viewer_id = player_id if player_id is not None else 0
                    allow_legal = False
            else:
                my_seat = 0
                viewer_id = player_id if player_id is not None else 0
                allow_legal = True

            return HTTPStatus.OK, self._build_state_payload_locked(
                viewer_id,
                my_seat=my_seat,
                since_seq=since_seq,
                allow_legal_actions=allow_legal,
            )

    def _commit_step_locked(
        self,
        player_id: int,
        parsed_action: PlayerAction,
        reasoning: str,
        used_fallback: bool,
        errors: list[str],
    ) -> tuple[dict[str, Any], bool]:
        turn_before = self.engine.turn_number
        phase_before = self.engine.phase.value
        self.engine.step(parsed_action, player_id=player_id)
        audit_rec = self.banker.audit_latest_transactions(
            self.engine.ledger,
            step_index=self.engine.step_count,
            turn=self.engine.turn_number,
        )
        self._update_max_turns_flag()

        log_record = self._append_log_record(
            {
                "seq": self.engine.step_count,
                "turn_before": turn_before,
                "turn_after": self.engine.turn_number,
                "phase_before": phase_before,
                "phase_after": self.engine.phase.value,
                "player_id": player_id,
                "action": parsed_action.model_dump(mode="json"),
                "reasoning": str(reasoning),
                "guardrail_violation": used_fallback,
                "errors": list(errors) if used_fallback else [],
                "audit": audit_rec.model_dump(mode="json"),
                "balances_after": self.engine.ledger.snapshot_balances(),
            }
        )
        return log_record, audit_rec.verified

    def _run_pve_bots_locked(self) -> tuple[int, dict[str, Any] | None, bool, list[dict[str, Any]]]:
        bot_steps = 0
        last_record: dict[str, Any] | None = None
        last_audit_ok = True
        turn_frames: list[dict[str, Any]] = []
        while (
            self.pve_mode
            and not self.game_over
            and self.engine.acting_player is not None
            and self.engine.acting_player not in self.human_seats
            and self.engine.acting_player in self._pve_bots
        ):
            bot_id = self.engine.acting_player
            assert bot_id is not None
            bot = self._pve_bots[bot_id]
            redacted_dict = self.engine.get_redacted_state(bot_id).model_dump(mode="json")
            legal_actions = self.engine.get_legal_actions(bot_id)
            legal_dicts = [a.model_dump(mode="json") for a in legal_actions]

            raw_output = bot.act(redacted_dict, legal_dicts, error_feedback=None)
            parsed, err = self._validate_action(raw_output, legal_actions)
            used_fallback = False
            errors: list[str] = []
            if parsed is None:
                assert err is not None
                used_fallback = True
                errors = [err]
                parsed = GuardrailCoordinator.select_safe_fallback(legal_actions)
                self.guardrail_violations_per_player[bot_id] += 1
                self.engine.event_log.append(
                    turn=self.engine.turn_number,
                    event_type="guardrail_violation",
                    payload={
                        "player_id": bot_id,
                        "phase": self.engine.phase.value,
                        "attempts": 1,
                        "errors": errors,
                        "fallback_action": parsed.model_dump(mode="json"),
                    },
                )

            balances_before = self.engine.ledger.snapshot_balances()
            events_before_count = len(self.engine.event_log.events)
            last_record, last_audit_ok = self._commit_step_locked(
                player_id=bot_id,
                parsed_action=parsed,
                reasoning=f"{getattr(bot, 'name', f'Bot {bot_id}')} auto-move",
                used_fallback=used_fallback,
                errors=errors,
            )
            turn_frames.append(
                self._record_frame_locked(bot_id, balances_before, events_before_count)
            )
            bot_steps += 1
        return bot_steps, last_record, last_audit_ok, turn_frames

    def handle_act(
        self,
        player_id: Any,
        raw_action: Any,
        reasoning: str = "",
        token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if self.require_tokens:
                authed_seat = self._resolve_seat(token)
                if authed_seat is None:
                    return HTTPStatus.FORBIDDEN, {"error": "Invalid or wrong seat token"}
                if self.game_over:
                    return HTTPStatus.FORBIDDEN, {
                        "error": "Game is already over.",
                        "game_over": True,
                        "winner": self.engine.winner,
                    }
                if authed_seat != self.engine.acting_player:
                    return HTTPStatus.FORBIDDEN, {
                        "error": "Invalid or wrong seat token",
                        "active_player": self.engine.acting_player,
                    }
                if player_id is None:
                    player_id = authed_seat
                elif (
                    not isinstance(player_id, int)
                    or isinstance(player_id, bool)
                    or player_id != authed_seat
                ):
                    return HTTPStatus.FORBIDDEN, {"error": "Invalid or wrong seat token"}
            else:
                if not isinstance(player_id, int) or isinstance(player_id, bool) or not (0 <= player_id < 5):
                    return HTTPStatus.BAD_REQUEST, {"error": "player_id must be an integer in 0..4."}

                if self.game_over:
                    return HTTPStatus.FORBIDDEN, {
                        "error": "Game is already over.",
                        "game_over": True,
                        "winner": self.engine.winner,
                    }

                if player_id != self.engine.acting_player:
                    return HTTPStatus.FORBIDDEN, {
                        "error": f"Out-of-turn action: player {player_id} is not active_player ({self.engine.acting_player}).",
                        "active_player": self.engine.acting_player,
                    }

            legal_actions = self.engine.get_legal_actions(player_id)
            parsed_action, err = self._validate_action(raw_action, legal_actions)

            used_fallback = False
            if parsed_action is None:
                assert err is not None
                self.step_failures += 1
                self.step_errors.append(err)

                if self.step_failures < 3:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": err,
                        "retries_remaining": 3 - self.step_failures,
                        "fallback_executed": False,
                    }

                # 3rd consecutive failure on this step -> execute deterministic safe fallback
                used_fallback = True
                parsed_action = GuardrailCoordinator.select_safe_fallback(legal_actions)
                self.guardrail_violations_per_player[player_id] += 1
                self.engine.event_log.append(
                    turn=self.engine.turn_number,
                    event_type="guardrail_violation",
                    payload={
                        "player_id": player_id,
                        "phase": self.engine.phase.value,
                        "attempts": self.step_failures,
                        "errors": list(self.step_errors),
                        "fallback_action": parsed_action.model_dump(mode="json"),
                    },
                )

            balances_before = self.engine.ledger.snapshot_balances()
            events_before_count = len(self.engine.event_log.events)
            log_record, audit_ok = self._commit_step_locked(
                player_id=player_id,
                parsed_action=parsed_action,
                reasoning=reasoning,
                used_fallback=used_fallback,
                errors=self.step_errors,
            )
            self._record_frame_locked(player_id, balances_before, events_before_count)

            self.step_failures = 0
            self.step_errors = []

            bot_steps = 0
            turn_frames: list[dict[str, Any]] = []
            if self.pve_mode and player_id in self.human_seats and not self.game_over:
                bot_steps, bot_record, bot_audit_ok, turn_frames = self._run_pve_bots_locked()
                if bot_record is not None:
                    log_record = bot_record
                    audit_ok = audit_ok and bot_audit_ok

            final_viewer_id = player_id
            my_seat = player_id if self.require_tokens else 0
            return HTTPStatus.OK, {
                "accepted": True,
                "fallback_executed": used_fallback,
                "guardrail_violation": used_fallback,
                "committed_action": parsed_action.model_dump(mode="json"),
                "bot_steps_executed": bot_steps,
                "turn_frames": turn_frames,
                "final_state": self._build_state_payload_locked(
                    final_viewer_id,
                    my_seat=my_seat,
                    since_seq=None,
                    allow_legal_actions=True,
                ),
                "step_index": self.engine.step_count,
                "turn_number": self.engine.turn_number,
                "phase": self.engine.phase.value,
                "active_player": self.engine.active_player,
                "game_over": self.game_over,
                "winner": self.engine.winner,
                "audit_verified": audit_ok,
                "entry_hash": log_record["entry_hash"],
                "latest_frame_seq": self._frame_seq,
                "match_id": self.match_id,
            }

    @staticmethod
    def _validate_action(
        raw_action: Any, legal_actions: list[PlayerAction]
    ) -> tuple[PlayerAction | None, str | None]:
        if isinstance(raw_action, str):
            try:
                raw_action = json.loads(raw_action)
            except json.JSONDecodeError as exc:
                return None, f"JSONDecodeError: {exc.msg} at pos {exc.pos}."

        if not isinstance(raw_action, dict):
            return None, f"SchemaError: action must be a JSON object, got {type(raw_action).__name__}."

        try:
            action = PlayerAction.model_validate_json(json.dumps(raw_action))
        except ValidationError as exc:
            return None, f"PydanticValidationError: {exc.errors()}"

        if action not in legal_actions:
            preview = [a.model_dump(mode="json") for a in legal_actions[:8]]
            return (
                None,
                f"IllegalActionError: {action.model_dump(mode='json')} is not in legal_actions. Sample legal: {preview}",
            )
        return action, None

    def get_audit(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            chain_ok, log_entries, chain_msg = verify_hash_chain(self.log_path)
            committed = self.engine.event_log.extract_committed_actions()
            replayed_engine, replayed_banker = replay_game(
                registry=self.registry,
                seed=self.seed,
                committed_actions=committed,
                num_players=5,
            )

            replay_ok = (
                replayed_engine.winner == self.engine.winner
                and replayed_engine.turn_number == self.engine.turn_number
                and replayed_engine.ledger.snapshot_balances()
                == self.engine.ledger.snapshot_balances()
                and replayed_engine.ledger.entries == self.engine.ledger.entries
                and len(replayed_banker.audits) == len(self.banker.audits)
            )

            total_audits = len(self.banker.audits)
            passed_audits = sum(1 for a in self.banker.audits if a.verified)
            pass_rate = (passed_audits / total_audits) if total_audits > 0 else 1.0

            return HTTPStatus.OK, {
                "hash_chain_valid": chain_ok,
                "hash_chain_detail": chain_msg,
                "log_entries": log_entries,
                "replay_exact_match": replay_ok,
                "total_turns": self.engine.turn_number,
                "total_steps": self.engine.step_count,
                "game_over": self.game_over,
                "winner": self.engine.winner,
                "banker_audits_passed": passed_audits,
                "banker_audits_total": total_audits,
                "banker_audit_pass_rate": pass_rate,
                "guardrail_violations_per_player": {
                    str(k): v for k, v in self.guardrail_violations_per_player.items()
                },
            }

    def reset(
        self,
        seed: int | None = None,
        max_turns: int | None = None,
        pve_mode: bool | None = None,
        token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if self.require_tokens and self._resolve_seat(token) != 0:
                return HTTPStatus.FORBIDDEN, {
                    "error": "Only the host (Seat 0) can reset the match"
                }

            if seed is None:
                seed = random.SystemRandom().randint(1, 999999)
            elif not isinstance(seed, int) or isinstance(seed, bool):
                return HTTPStatus.BAD_REQUEST, {"error": "seed must be an integer or null."}
            if max_turns is not None and (
                not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns < 1
            ):
                return HTTPStatus.BAD_REQUEST, {"error": "max_turns must be a positive integer or null."}
            if pve_mode is not None and not isinstance(pve_mode, bool):
                return HTTPStatus.BAD_REQUEST, {"error": "pve_mode must be a boolean or null."}

            self.match_id += 1
            self._init_match(seed=seed, max_turns=max_turns, pve_mode=pve_mode)
            return HTTPStatus.OK, {
                "reset": True,
                "seed": self.seed,
                "max_turns": self.max_turns,
                "pve_mode": self.pve_mode,
                "match_id": self.match_id,
                "turn_number": self.engine.turn_number,
                "phase": self.engine.phase.value,
                "active_player": self.engine.active_player,
            }


def _make_handler_class(state: MatchServerState) -> type[BaseHTTPRequestHandler]:
    class MachiKoroRequestHandler(BaseHTTPRequestHandler):
        server_version = "MachiKoro2Server/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, status: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError:
                return None, "Invalid Content-Length header."
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, f"Invalid JSON request body: {exc}"
            if not isinstance(parsed, dict):
                return None, "Request body must be a JSON object."
            return parsed, None

        def _extract_token(
            self,
            qs: dict[str, list[str]] | None = None,
            payload: dict[str, Any] | None = None,
        ) -> str | None:
            header_tok = self.headers.get("X-Seat-Token")
            if isinstance(header_tok, str) and header_tok.strip():
                return header_tok.strip()
            if payload is not None:
                body_tok = payload.get("token")
                if isinstance(body_tok, str) and body_tok.strip():
                    return body_tok.strip()
            if qs is not None and "token" in qs and qs["token"]:
                qs_tok = qs["token"][0]
                if isinstance(qs_tok, str) and qs_tok.strip():
                    return qs_tok.strip()
            return None

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                if not state.index_path.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found."})
                    return
                self._send_html(HTTPStatus.OK, state.index_path.read_text(encoding="utf-8"))
                return

            if parsed.path == "/state":
                qs = parse_qs(parsed.query)
                pid: int | None = None
                if "player_id" in qs and qs["player_id"]:
                    try:
                        pid = int(qs["player_id"][0])
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "player_id must be an integer."})
                        return
                since_seq: int | None = None
                if "since_seq" in qs and qs["since_seq"]:
                    try:
                        since_seq = int(qs["since_seq"][0])
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "since_seq must be an integer."})
                        return
                token = self._extract_token(qs=qs)
                status, body = state.get_state(player_id=pid, token=token, since_seq=since_seq)
                self._send_json(status, body)
                return

            if parsed.path == "/audit":
                status, body = state.get_audit()
                self._send_json(status, body)
                return

            if parsed.path == "/cards":
                status, body = state.get_cards()
                self._send_json(status, body)
                return

            if parsed.path == "/export":
                status, filename, data = state.get_export()
                self.send_response(status)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET route: {parsed.path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            payload, err = self._read_json_body()
            if err is not None or payload is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err or "Invalid body."})
                return

            qs = parse_qs(parsed.query)
            token = self._extract_token(qs=qs, payload=payload)

            if parsed.path == "/act":
                status, body = state.handle_act(
                    player_id=payload.get("player_id"),
                    raw_action=payload.get("action"),
                    reasoning=payload.get("reasoning", ""),
                    token=token,
                )
                self._send_json(status, body)
                return

            if parsed.path == "/reset":
                status, body = state.reset(
                    seed=payload.get("seed"),
                    max_turns=payload.get("max_turns"),
                    pve_mode=payload.get("pve_mode"),
                    token=token,
                )
                self._send_json(status, body)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {parsed.path}"})

    return MachiKoroRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    cards_path: Path = DEFAULT_CARDS_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    seed: int = 42,
    max_turns: int | None = None,
    pve_mode: bool | None = None,
    index_path: Path = DEFAULT_INDEX_PATH,
    humans: int | None = None,
    human_seats: set[int] | list[int] | tuple[int, ...] | None = None,
    require_tokens: bool | None = None,
    seat_tokens: dict[int, str] | None = None,
) -> tuple[ThreadingHTTPServer, MatchServerState]:
    if human_seats is not None:
        resolved_human_seats: set[int] = set(human_seats)
    elif humans is not None:
        if not isinstance(humans, int) or isinstance(humans, bool) or not (1 <= humans <= 5):
            raise ValueError(f"humans must be an integer in 1..5, got {humans!r}.")
        resolved_human_seats = set(range(humans))
    else:
        resolved_human_seats = {0}

    if pve_mode is None:
        resolved_pve_mode = len(resolved_human_seats) > 1
    else:
        resolved_pve_mode = pve_mode

    state = MatchServerState(
        cards_path=cards_path,
        log_path=log_path,
        seed=seed,
        max_turns=max_turns,
        pve_mode=resolved_pve_mode,
        index_path=index_path,
        human_seats=resolved_human_seats,
        require_tokens=require_tokens,
        seat_tokens=seat_tokens,
    )
    httpd = ThreadingHTTPServer((host, port), _make_handler_class(state))
    return httpd, state


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Machi Koro 2 local HTTP server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pve", action="store_true", help="Disable PvE auto-advance for manual/swarm seats.")
    parser.add_argument(
        "--humans",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help="Number of human seats (1 for solo PvE, 2 for online 2-human + 3-bot).",
    )
    args = parser.parse_args(argv)

    httpd, state = create_server(
        host=args.host,
        port=args.port,
        seed=args.seed,
        pve_mode=not args.no_pve,
        humans=args.humans,
    )
    actual_port = httpd.server_address[1]
    print(
        json.dumps(
            {
                "status": "listening",
                "host": args.host,
                "port": actual_port,
                "seed": state.seed,
                "pve_mode": state.pve_mode,
                "is_multiplayer": state.is_multiplayer,
                "human_seats": sorted(state.human_seats),
                "cards": len(state.registry.cards),
            },
            separators=(",", ":"),
        ),
        flush=True,
    )
    if state.is_multiplayer:
        base = f"http://{args.host}:{actual_port}"
        print("\n=== Multiplayer Invite Links ===", flush=True)
        for seat in sorted(state.human_seats):
            tok = state.seat_tokens.get(seat, "")
            label = "Host (Seat 0)" if seat == 0 else ("Guest (Seat 1)" if seat == 1 else f"Seat {seat}")
            print(f"{label}: {base}/?seat={seat}&token={tok}", flush=True)
        print(
            f"Note: When using cloudflared, replace {base} with your https://<random>.trycloudflare.com tunnel URL.\n",
            flush=True,
        )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
