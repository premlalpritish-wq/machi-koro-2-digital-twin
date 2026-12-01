"""Deterministic log & policy auditor for Machi Koro 2 bot decisions."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine import MachiKoroEngine
from schema import (
    BankCoinsOnRollTotalEffect,
    BankIncomeEffect,
    BankIncomePerIconEffect,
    BankIncomePerLandmarkEffect,
    CardCategory,
    CardDef,
    CardRegistry,
    ExtraTurnOnDoublesEffect,
    IconIncomeBonusEffect,
    IconType,
    LandmarkScope,
    LandmarkTiming,
    MovingCompanyEffect,
    PlayerAction,
    StealFromActiveEffect,
    StealFromActiveIfLandmarksEffect,
    StealFromAllOpponentsEffect,
    StealHalfFromRichOpponentsEffect,
    StealOnDoublesEffect,
    SwapEstablishmentEffect,
    ZeroIncomeReliefEffect,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CARDS_PATH = ROOT / "cards.json"
DEFAULT_LOGS_DIR = ROOT / "Match Logs"

SEAT_NAMES: dict[int, str] = {
    0: "Seat 0 (Human / Control)",
    1: "Seat 1 (Tax Collector)",
    2: "Seat 2 (Combo Multiplier)",
    3: "Seat 3 (Landmark Rusher)",
    4: "Seat 4 (Adaptive EV)",
}


@dataclass
class SeatAuditStats:
    player_id: int
    name: str
    games: int = 0
    wins: int = 0
    total_landmarks_at_end: int = 0
    roll_decisions: int = 0
    suboptimal_rolls: int = 0
    roll_ev_lost: float = 0.0
    build_decisions: int = 0
    missed_winning_landmark: int = 0
    missed_legal_landmark: int = 0
    hoard_ge_14_no_landmark: int = 0
    hoard_ge_14_with_legal_lm: int = 0
    swap_decisions: int = 0
    suboptimal_swaps: int = 0
    examples: list[str] = field(default_factory=list)


def _active_ongoing_landmarks(
    players: list[dict[str, Any]], beneficiary_id: int, registry: CardRegistry
) -> list[CardDef]:
    seen_all_players: set[str] = set()
    result: list[CardDef] = []
    for cid in players[beneficiary_id]["landmarks"]:
        card = registry.get(cid)
        if card.timing == LandmarkTiming.ONGOING and card.scope == LandmarkScope.BUILDER_ONLY:
            result.append(card)
    for p in players:
        for cid in p["landmarks"]:
            if cid in seen_all_players:
                continue
            card = registry.get(cid)
            if card.timing == LandmarkTiming.ONGOING and card.scope == LandmarkScope.ALL_PLAYERS:
                seen_all_players.add(cid)
                result.append(card)
    return result


def _icon_bonus(
    players: list[dict[str, Any]], owner_id: int, icon: IconType, registry: CardRegistry
) -> int:
    bonus = 0
    for lm in _active_ongoing_landmarks(players, owner_id, registry):
        if isinstance(lm.effect, IconIncomeBonusEffect) and icon in lm.effect.target_icons:
            bonus += lm.effect.bonus_coins
    return bonus


def _count_icons(
    players: list[dict[str, Any]],
    owner_id: int,
    target_icons: tuple[IconType, ...],
    count_scope: str,
    registry: CardRegistry,
) -> int:
    scope_players = players if count_scope == "all_players" else [players[owner_id]]
    total = 0
    for p in scope_players:
        for cid, qty in p["establishments"].items():
            if qty > 0 and registry.get(cid).icon in target_icons:
                total += qty
    return total


def _count_landmarks(
    players: list[dict[str, Any]], owner_id: int, count_scope: str
) -> int:
    if count_scope == "all_players":
        return sum(len(p["landmarks"]) for p in players)
    return len(players[owner_id]["landmarks"])


def _simulate_roll_outcome(
    state: dict[str, Any],
    active_id: int,
    total: int,
    is_doubles: bool,
    dice_count: int,
    registry: CardRegistry,
) -> float:
    """Compute exact net coin + utility value for one roll outcome matching engine.py."""
    players = state["players"]
    num_players = len(players)
    coins = [int(p["coins"]) for p in players]
    initial_active_coins = coins[active_id]
    received_this_roll = 0
    utility = 0.0

    ccw_opponents = [(active_id - offset) % num_players for offset in range(1, num_players)]

    # 1. Red establishments (opponents' turns, counter-clockwise)
    for opp_id in ccw_opponents:
        opp_est = players[opp_id]["establishments"]
        for cid, count in opp_est.items():
            if count <= 0:
                continue
            card = registry.get(cid)
            if card.category != CardCategory.RED or total not in card.activation_numbers:
                continue
            eff = card.effect
            base = 0
            if isinstance(eff, StealFromActiveEffect):
                base = eff.coins
            elif isinstance(eff, StealFromActiveIfLandmarksEffect):
                if len(players[active_id]["landmarks"]) >= eff.min_landmarks:
                    base = eff.coins
            if base <= 0:
                continue
            per_copy = base + _icon_bonus(players, opp_id, card.icon, registry)
            for _ in range(count):
                paid = min(coins[active_id], per_copy)
                coins[active_id] -= paid
                coins[opp_id] += paid

    # 2. Blue (all players) and Green (active player)
    for offset in range(num_players):
        pid = (active_id + offset) % num_players
        for cid, count in players[pid]["establishments"].items():
            if count <= 0:
                continue
            card = registry.get(cid)
            if card.category != CardCategory.BLUE or total not in card.activation_numbers:
                continue
            eff = card.effect
            base = 0
            if isinstance(eff, BankIncomeEffect):
                base = eff.coins
            elif isinstance(eff, BankIncomePerIconEffect):
                base = eff.coins_per_icon * _count_icons(
                    players, pid, eff.target_icons, eff.count_scope, registry
                )
            elif isinstance(eff, BankIncomePerLandmarkEffect):
                base = eff.coins_per_landmark * _count_landmarks(
                    players, pid, eff.count_scope
                )
            if base <= 0:
                continue
            per_copy = base + _icon_bonus(players, pid, card.icon, registry)
            total_amount = per_copy * count
            coins[pid] += total_amount
            if pid == active_id:
                received_this_roll += total_amount

    for cid, count in players[active_id]["establishments"].items():
        if count <= 0:
            continue
        card = registry.get(cid)
        if card.category != CardCategory.GREEN or total not in card.activation_numbers:
            continue
        eff = card.effect
        base = 0
        if isinstance(eff, BankIncomeEffect):
            base = eff.coins
        elif isinstance(eff, BankIncomePerIconEffect):
            base = eff.coins_per_icon * _count_icons(
                players, active_id, eff.target_icons, eff.count_scope, registry
            )
        elif isinstance(eff, BankIncomePerLandmarkEffect):
            base = eff.coins_per_landmark * _count_landmarks(
                players, active_id, eff.count_scope
            )
        if base <= 0:
            continue
        per_copy = base + _icon_bonus(players, active_id, card.icon, registry)
        total_amount = per_copy * count
        coins[active_id] += total_amount
        received_this_roll += total_amount

    # 3. Purple (active player)
    has_any_valid_swap = any(qty > 0 for qty in players[active_id]["establishments"].values()) and any(
        p["player_id"] != active_id and any(qty > 0 for qty in p["establishments"].values())
        for p in players
    )
    for cid, count in players[active_id]["establishments"].items():
        if count <= 0:
            continue
        card = registry.get(cid)
        if card.category != CardCategory.PURPLE or total not in card.activation_numbers:
            continue
        eff = card.effect
        if isinstance(eff, StealFromAllOpponentsEffect):
            for _ in range(count):
                for opp_id in ccw_opponents:
                    paid = min(coins[opp_id], eff.coins)
                    coins[opp_id] -= paid
                    coins[active_id] += paid
                    received_this_roll += paid
        elif isinstance(eff, StealHalfFromRichOpponentsEffect):
            for _ in range(count):
                for opp_id in ccw_opponents:
                    if coins[opp_id] <= eff.min_coins_exclusive:
                        continue
                    take = coins[opp_id] // 2
                    if take <= 0:
                        continue
                    paid = min(coins[opp_id], take)
                    coins[opp_id] -= paid
                    coins[active_id] += paid
                    received_this_roll += paid
        elif isinstance(eff, SwapEstablishmentEffect) and has_any_valid_swap:
            utility += 1.0

    # 4. Ongoing roll landmarks for active_id
    active_lms = _active_ongoing_landmarks(players, active_id, registry)
    for lm in active_lms:
        if isinstance(lm.effect, ExtraTurnOnDoublesEffect) and is_doubles:
            utility += 2.5

    for lm in active_lms:
        if isinstance(lm.effect, StealOnDoublesEffect) and is_doubles:
            for opp_id in ccw_opponents:
                paid = min(coins[opp_id], lm.effect.coins)
                coins[opp_id] -= paid
                coins[active_id] += paid
                received_this_roll += paid
        elif isinstance(lm.effect, BankCoinsOnRollTotalEffect) and total == lm.effect.target_total:
            coins[active_id] += lm.effect.coins
            received_this_roll += lm.effect.coins
        elif isinstance(lm.effect, MovingCompanyEffect) and is_doubles and lm.effect.bonus_coins > 0:
            coins[active_id] += lm.effect.bonus_coins
            received_this_roll += lm.effect.bonus_coins

    for lm in active_lms:
        if isinstance(lm.effect, ZeroIncomeReliefEffect):
            dice_ok = (
                lm.effect.requires_dice_count is None
                or dice_count == lm.effect.requires_dice_count
            )
            if dice_ok and received_this_roll == 0:
                coins[active_id] += lm.effect.coins
                received_this_roll += lm.effect.coins

    if is_doubles:
        moving_triggers = sum(
            1 for lm in active_lms if isinstance(lm.effect, MovingCompanyEffect)
        )
        total_owned_est = sum(players[active_id]["establishments"].values())
        if moving_triggers > 0 and total_owned_est > 0:
            utility -= 1.5 * min(moving_triggers, total_owned_est)

    # 5. Zero-coin build relief
    if coins[active_id] == 0:
        coins[active_id] += 1

    return float(coins[active_id] - initial_active_coins) + utility


def compute_exact_roll_ev(
    state: dict[str, Any], player_id: int, registry: CardRegistry
) -> tuple[float, float]:
    """Return exact expected (1-die EV, 2-dice EV) from the current table state."""
    ev_1 = sum(
        _simulate_roll_outcome(state, player_id, d, False, 1, registry)
        for d in range(1, 7)
    ) / 6.0

    ev_2 = sum(
        _simulate_roll_outcome(state, player_id, d1 + d2, d1 == d2, 2, registry)
        for d1 in range(1, 7)
        for d2 in range(1, 7)
    ) / 36.0
    return ev_1, ev_2


def audit_decision(
    state: dict[str, Any],
    legal_actions: list[dict[str, Any]],
    chosen_action: dict[str, Any],
    player_id: int,
    registry: CardRegistry,
    stats: SeatAuditStats,
    max_examples: int = 8,
) -> None:
    """Audit one decision step for missed landmarks, suboptimal rolls, and swap targets."""
    phase = state["phase"]
    me = state["players"][player_id]
    turn = state["turn_number"]
    atype = chosen_action["action_type"]

    def _add_example(msg: str) -> None:
        if len(stats.examples) < max_examples:
            stats.examples.append(msg)

    if phase == "ROLL_DICE":
        legal_types = {a["action_type"] for a in legal_actions}
        if "ROLL_1_DIE" in legal_types and "ROLL_2_DICE" in legal_types:
            stats.roll_decisions += 1
            ev1, ev2 = compute_exact_roll_ev(state, player_id, registry)
            chosen_ev = ev1 if atype == "ROLL_1_DIE" else ev2
            other_ev = ev2 if atype == "ROLL_1_DIE" else ev1
            if chosen_ev < other_ev - 0.25:
                loss = other_ev - chosen_ev
                stats.suboptimal_rolls += 1
                stats.roll_ev_lost += loss
                better = "ROLL_2_DICE" if atype == "ROLL_1_DIE" else "ROLL_1_DIE"
                _add_example(
                    f"T{turn}: Chose {atype} (EV={chosen_ev:.2f}) over {better} (EV={other_ev:.2f}, -{loss:.2f}c)"
                )
        return

    if phase == "RESOLVE_BUSINESS_CENTER":
        swaps = [a for a in legal_actions if a["action_type"] == "SWAP_ESTABLISHMENT"]
        if swaps:
            stats.swap_decisions += 1
            targetable_ids = {a["target_player_id"] for a in swaps}
            target_opps = [
                p for p in state["players"] if p["player_id"] in targetable_ids
            ]
            best_rank = max((len(p["landmarks"]), p["coins"]) for p in target_opps)
            leader_ids = {
                p["player_id"]
                for p in target_opps
                if (len(p["landmarks"]), p["coins"]) == best_rank
            }
            if atype == "SWAP_ESTABLISHMENT":
                chosen_tid = chosen_action["target_player_id"]
                if chosen_tid not in leader_ids:
                    stats.suboptimal_swaps += 1
                    chosen_p = state["players"][chosen_tid]
                    _add_example(
                        f"T{turn}: Swapped {chosen_action['give_card_id']}->{chosen_action['take_card_id']} "
                        f"with P{chosen_tid} ({len(chosen_p['landmarks'])}L,{chosen_p['coins']}c) "
                        f"instead of leader(s) {sorted(leader_ids)} ({best_rank[0]}L,{best_rank[1]}c)"
                    )
        return

    if phase == "BUILD":
        stats.build_decisions += 1
        legal_lms = [a for a in legal_actions if a["action_type"] == "BUILD_LANDMARK"]
        winning_lms = [
            a["card_id"]
            for a in legal_lms
            if len(me["landmarks"]) >= 2 or a["card_id"] == "launch_pad"
        ]
        if winning_lms:
            is_winning_buy = (
                atype == "BUILD_LANDMARK" and chosen_action.get("card_id") in winning_lms
            )
            if not is_winning_buy:
                stats.missed_winning_landmark += 1
                _add_example(
                    f"T{turn}: Missed WINNING landmark {winning_lms} (coins={me['coins']}), chose {atype}({chosen_action.get('card_id')})"
                )

        if legal_lms and atype != "BUILD_LANDMARK":
            stats.missed_legal_landmark += 1
            lm_ids = [a["card_id"] for a in legal_lms]
            _add_example(
                f"T{turn}: Missed legal landmark {lm_ids} at {me['coins']}c, chose {atype}({chosen_action.get('card_id')})"
            )

        if me["coins"] >= 14 and atype != "BUILD_LANDMARK":
            stats.hoard_ge_14_no_landmark += 1
            if legal_lms:
                stats.hoard_ge_14_with_legal_lm += 1
            _add_example(
                f"T{turn}: Hoarded {me['coins']}c without buying landmark (legal_lms={[a['card_id'] for a in legal_lms]}), chose {atype}({chosen_action.get('card_id')})"
            )


def _extract_seed(path: Path) -> int:
    match = re.search(r"seed_(\d+)", path.name)
    if not match:
        raise ValueError(f"Could not extract seed from filename: {path.name}")
    return int(match.group(1))


def audit_log_folder(
    logs_dir: Path = DEFAULT_LOGS_DIR,
    cards_path: Path = DEFAULT_CARDS_PATH,
) -> tuple[list[dict[str, Any]], dict[int, SeatAuditStats]]:
    registry = CardRegistry.from_json(cards_path)
    stats_by_seat = {
        pid: SeatAuditStats(player_id=pid, name=SEAT_NAMES[pid]) for pid in range(5)
    }
    match_summaries: list[dict[str, Any]] = []

    log_files = sorted(logs_dir.glob("*.jsonl"))
    if not log_files:
        raise FileNotFoundError(f"No .jsonl files found in {logs_dir}")

    for path in log_files:
        seed = _extract_seed(path)
        engine = MachiKoroEngine(registry=registry, seed=seed, num_players=5)
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        for pid in range(5):
            stats_by_seat[pid].games += 1

        replay_ok = True
        for idx, rec in enumerate(records):
            pid = int(rec["player_id"])
            redacted = engine.get_redacted_state(pid).model_dump(mode="json")
            legal_dicts = [
                a.model_dump(mode="json") for a in engine.get_legal_actions(pid)
            ]
            audit_decision(
                state=redacted,
                legal_actions=legal_dicts,
                chosen_action=rec["action"],
                player_id=pid,
                registry=registry,
                stats=stats_by_seat[pid],
            )
            action_obj = PlayerAction.model_validate_json(json.dumps(rec["action"]))
            engine.step(action_obj, player_id=pid)

            actual_bal = {str(p): engine.ledger.get_balance(p) for p in range(5)}
            if actual_bal != rec["balances_after"]:
                replay_ok = False
                raise RuntimeError(
                    f"Replay balance mismatch in {path.name} step {idx + 1}: "
                    f"{actual_bal} != {rec['balances_after']}"
                )

        winner = engine.winner
        if winner is not None:
            stats_by_seat[winner].wins += 1
        final_lms = [len(p.landmarks) for p in engine._players]
        for pid, lm_cnt in enumerate(final_lms):
            stats_by_seat[pid].total_landmarks_at_end += lm_cnt

        match_summaries.append(
            {
                "file": path.name,
                "seed": seed,
                "steps": len(records),
                "turns": engine.turn_number,
                "winner": winner,
                "final_landmarks": final_lms,
                "replay_ok": replay_ok,
            }
        )

    return match_summaries, stats_by_seat


def print_audit_report(
    match_summaries: list[dict[str, Any]], stats_by_seat: dict[int, SeatAuditStats]
) -> None:
    print("=== EXPORTED MATCH LOG SUMMARY ===")
    for m in match_summaries:
        print(
            f"  {m['file']}: seed={m['seed']}, steps={m['steps']}, turns={m['turns']}, "
            f"winner=P{m['winner']}, landmarks={m['final_landmarks']}, replay_ok={m['replay_ok']}"
        )

    print("\n=== PER-SEAT / PER-PERSONA AUDIT REPORT ===")
    header = (
        f"{'Seat / Persona':<28} {'Wins':>5} {'Win%':>6} {'AvgLM':>6} "
        f"{'MissWin':>7} {'MissLM':>7} {'Hoard14':>9} {'SubRoll':>8} {'EVLost':>8} {'SubSwap':>8}"
    )
    print(header)
    print("-" * len(header))
    for pid in range(5):
        s = stats_by_seat[pid]
        win_pct = (100.0 * s.wins / s.games) if s.games else 0.0
        avg_lm = (s.total_landmarks_at_end / s.games) if s.games else 0.0
        hoard_str = f"{s.hoard_ge_14_no_landmark}({s.hoard_ge_14_with_legal_lm})"
        print(
            f"{s.name:<28} {s.wins:>2}/{s.games:<2} {win_pct:>5.1f}% {avg_lm:>6.2f} "
            f"{s.missed_winning_landmark:>7} {s.missed_legal_landmark:>7} {hoard_str:>9} "
            f"{s.suboptimal_rolls:>8} {s.roll_ev_lost:>8.2f} {s.suboptimal_swaps:>8}"
        )

    print("\n=== CONCRETE RECURRING MISTAKES (SEATS 1-4) ===")
    for pid in range(1, 5):
        s = stats_by_seat[pid]
        print(f"\n[{s.name}]")
        if not s.examples:
            print("  No audited leaks recorded.")
        else:
            for ex in s.examples:
                print(f"  - {ex}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Machi Koro 2 JSONL match logs.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_LOGS_DIR, help="Directory of .jsonl match logs")
    parser.add_argument("--cards", type=Path, default=DEFAULT_CARDS_PATH, help="Path to cards.json")
    args = parser.parse_args(argv)

    match_summaries, stats_by_seat = audit_log_folder(args.dir, args.cards)
    print_audit_report(match_summaries, stats_by_seat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
