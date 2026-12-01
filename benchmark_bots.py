"""Deterministic 100-game headless 5-player benchmark for Machi Koro 2 personas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agents import BalancedEVAgent, create_pve_bots
from audit_logs import SeatAuditStats, audit_decision
from engine import MachiKoroEngine
from schema import CardRegistry, PlayerAction

ROOT = Path(__file__).resolve().parent
DEFAULT_CARDS_PATH = ROOT / "cards.json"


def run_benchmark(num_seeds: int = 100, start_seed: int = 1000, max_steps: int = 5000) -> None:
    registry = CardRegistry.from_json(DEFAULT_CARDS_PATH)

    sample_bots = create_pve_bots()
    seat_labels = {
        0: "Seat 0 (BalancedEV Ctrl)",
        1: f"Seat 1 ({sample_bots[1].name})",
        2: f"Seat 2 ({sample_bots[2].name})",
        3: f"Seat 3 ({sample_bots[3].name})",
        4: f"Seat 4 ({sample_bots[4].name})",
    }
    stats_by_seat: dict[int, SeatAuditStats] = {
        pid: SeatAuditStats(player_id=pid, name=seat_labels[pid]) for pid in range(5)
    }
    turns_when_won: dict[int, list[int]] = {pid: [] for pid in range(5)}
    all_game_turns: list[int] = []
    illegal_count = 0

    for seed in range(start_seed, start_seed + num_seeds):
        engine = MachiKoroEngine(registry=registry, seed=seed, num_players=5)
        pve = create_pve_bots()
        agents: list[Any] = [BalancedEVAgent(0), pve[1], pve[2], pve[3], pve[4]]

        for pid in range(5):
            stats_by_seat[pid].games += 1

        steps = 0
        while not engine.is_game_over:
            if steps >= max_steps:
                raise RuntimeError(
                    f"Seed {seed} exceeded max_steps={max_steps} at turn {engine.turn_number}."
                )
            actor = engine.acting_player
            assert actor is not None
            redacted = engine.get_redacted_state(actor).model_dump(mode="json")
            legal_objs = engine.get_legal_actions(actor)
            legal_dicts = [a.model_dump(mode="json") for a in legal_objs]

            raw = agents[actor].act(redacted, legal_dicts)
            chosen_dict = json.loads(raw)
            chosen_obj = PlayerAction.model_validate_json(raw)
            if chosen_obj not in legal_objs:
                illegal_count += 1
                raise RuntimeError(
                    f"Illegal action by P{actor} on seed {seed} turn {engine.turn_number}: {chosen_dict}"
                )

            audit_decision(
                state=redacted,
                legal_actions=legal_dicts,
                chosen_action=chosen_dict,
                player_id=actor,
                registry=registry,
                stats=stats_by_seat[actor],
            )
            engine.step(chosen_obj, player_id=actor)
            steps += 1

        winner = engine.winner
        assert winner is not None
        stats_by_seat[winner].wins += 1
        turns_when_won[winner].append(engine.turn_number)
        all_game_turns.append(engine.turn_number)
        for pid in range(5):
            stats_by_seat[pid].total_landmarks_at_end += len(engine._players[pid].landmarks)

    overall_avg_turns = sum(all_game_turns) / len(all_game_turns)
    print(
        f"=== BENCHMARK ({num_seeds} deterministic games, seeds {start_seed}..{start_seed + num_seeds - 1}) ==="
    )
    print(
        f"Overall Avg Turns: {overall_avg_turns:.2f} | Min/Max Turns: {min(all_game_turns)}/{max(all_game_turns)} | Illegal Actions: {illegal_count}\n"
    )

    header = (
        f"{'Seat / Persona':<28} {'Wins':>6} {'Win%':>6} {'AvgWinT':>8} {'AvgLM':>6} "
        f"{'MissWin':>7} {'MissLM':>7} {'Hoard14':>10} {'SubRoll':>8} {'EVLost':>8} {'AvgLoss':>8} {'SubSwap':>8}"
    )
    print(header)
    print("-" * len(header))
    for pid in range(5):
        s = stats_by_seat[pid]
        win_pct = 100.0 * s.wins / s.games
        avg_win_t = (
            f"{sum(turns_when_won[pid]) / len(turns_when_won[pid]):>8.2f}"
            if turns_when_won[pid]
            else f"{'N/A':>8}"
        )
        avg_lm = s.total_landmarks_at_end / s.games
        hoard_str = f"{s.hoard_ge_14_no_landmark}({s.hoard_ge_14_with_legal_lm})"
        avg_loss = (s.roll_ev_lost / s.suboptimal_rolls) if s.suboptimal_rolls else 0.0
        print(
            f"{s.name:<28} {s.wins:>3}/{s.games:<2} {win_pct:>5.1f}% {avg_win_t} {avg_lm:>6.2f} "
            f"{s.missed_winning_landmark:>7} {s.missed_legal_landmark:>7} {hoard_str:>10} "
            f"{s.suboptimal_rolls:>8} {s.roll_ev_lost:>8.1f} {avg_loss:>8.2f} {s.suboptimal_swaps:>8}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic 5-player Machi Koro 2 bot benchmark.")
    parser.add_argument("--seeds", type=int, default=100, help="Number of deterministic seeds to run")
    parser.add_argument("--start-seed", type=int, default=1000, help="Starting seed")
    args = parser.parse_args(argv)

    run_benchmark(num_seeds=args.seeds, start_seed=args.start_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
