"""CLI entry point to run 1 full verified 5-Player + 1-Banker Machi Koro 2 match."""

from __future__ import annotations

from pathlib import Path

from agents import run_verified_match
from engine import replay_game
from schema import CardRegistry


def main() -> None:
    root = Path(__file__).resolve().parent
    registry = CardRegistry.from_json(root / "cards_starter.json")

    seed = 2026
    engine, banker, results = run_verified_match(registry=registry, seed=seed)

    # Full append-only event log replay verification
    committed_actions = engine.event_log.extract_committed_actions()
    replayed_engine, replayed_banker = replay_game(
        registry=registry,
        seed=seed,
        committed_actions=committed_actions,
        num_players=5,
    )

    assert replayed_engine.winner == engine.winner
    assert replayed_engine.ledger.snapshot_balances() == engine.ledger.snapshot_balances()
    assert replayed_engine.ledger.entries == engine.ledger.entries
    assert len(replayed_banker.audits) == len(banker.audits)

    guardrail_violations = [
        ev for ev in engine.event_log.events if ev.event_type == "guardrail_violation"
    ]

    print("=== Machi Koro 2 Verified 5-Player + 1-Banker Match ===")
    print(f"Seed: {seed}")
    print(f"Total Turns: {engine.turn_number} | Total Steps: {len(results)}")
    print(f"Winner: Player {engine.winner}")
    print(f"Banker Audits Passed: {len(banker.audits)}/{len(results) + 1}")
    print(f"Guardrail Violations: {len(guardrail_violations)}")
    print(f"Replay Verification: EXACT MATCH ({len(committed_actions)} committed actions)")
    print("Final Player States:")
    final_state = engine.get_redacted_state(0)
    for p in final_state.players:
        print(
            f"  Player {p.player_id}: coins={p.coins}, "
            f"landmarks={list(p.landmarks)}, establishments={p.establishments}"
        )


if __name__ == "__main__":
    main()
