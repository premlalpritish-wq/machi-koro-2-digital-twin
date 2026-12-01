"""Comprehensive invariant, edge-case, guardrail, and simulation tests for Machi Koro 2."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from agents import GuardrailCoordinator, RandomBotAgent, run_verified_match
from banker import BankerAgent, LedgerAuditError
from engine import IllegalActionError, MachiKoroEngine, replay_game
from schema import (
    ActionType,
    CardCategory,
    CardDef,
    CardRegistry,
    DeckCountValidationError,
    DeckType,
    IconType,
    PlayerAction,
    TurnPhase,
    validate_deck_counts,
)

ROOT = Path(__file__).resolve().parent.parent
STARTER_PATH = ROOT / "cards_starter.json"
MODULAR_PATH = ROOT / "cards.json"


@pytest.fixture
def starter_registry() -> CardRegistry:
    return CardRegistry.from_json(STARTER_PATH)


def _pass_all_setup(engine: MachiKoroEngine) -> None:
    """Fast-forward through the 3 initial setup building rounds with PASS."""
    while engine.phase == TurnPhase.SETUP_BUILD:
        engine.step(PlayerAction(action_type=ActionType.PASS))


def _set_dice_sequence(engine: MachiKoroEngine, values: list[int]) -> None:
    """Replace engine's private RNG randint(1, 6) output deterministically for unit tests."""
    it = iter(values)

    def _fake_randint(a: int, b: int) -> int:
        assert a == 1 and b == 6
        return next(it)

    engine._rng.randint = _fake_randint  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 1. Setup & Market Refill Invariants
# ---------------------------------------------------------------------------


def test_setup_initial_state_and_market_rows(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=1, num_players=5)
    state = engine.get_redacted_state(0)

    # 5 players start with 5 coins each
    assert [p.coins for p in state.players] == [5, 5, 5, 5, 5]
    assert state.phase == TurnPhase.SETUP_BUILD
    assert state.setup_round == 1
    assert state.active_player == 0

    # Market rows fill up to 5 unique cards (or all available unique cards if fewer than 5 exist)
    assert len(state.market_1_6) <= 5
    assert len(state.market_7_12) <= 5
    assert len(state.market_landmarks) == 5

    # Starter has 4 unique est_1_6 and 3 unique est_7_12 -> all unique cards are surfaced, stacking duplicates
    assert len(state.market_1_6) == 4
    assert sum(state.market_1_6.values()) == 20
    assert state.deck_counts["est_1_6"] == 0

    assert len(state.market_7_12) == 3
    assert sum(state.market_7_12.values()) == 15
    assert state.deck_counts["est_7_12"] == 0

    # Landmarks: 5 unique types, quantity 3 each = 15 copies; market stops once 5 unique keys exist
    assert sum(state.market_landmarks.values()) >= 5
    assert sum(state.market_landmarks.values()) + state.deck_counts["landmarks"] == 15


def test_setup_three_clockwise_rounds_and_immediate_refill(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=7, num_players=5)
    seen_turns: list[tuple[int | None, int]] = []

    # 3 rounds * 5 players = 15 setup actions
    for step_idx in range(15):
        state = engine.get_redacted_state(engine.active_player)
        seen_turns.append((state.setup_round, state.active_player))
        legal = engine.get_legal_actions(engine.active_player)

        # Landmarks are never legal during setup rounds
        assert all(a.action_type != ActionType.BUILD_LANDMARK for a in legal)
        assert PlayerAction(action_type=ActionType.PASS) in legal

        if step_idx == 0:
            # Player 0 builds Wheat Field (cost 1)
            engine.step(PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id="wheat_field"))
            assert engine.ledger.get_balance(0) == 4
            assert engine.get_redacted_state(0).players[0].establishments == {"wheat_field": 1}
        else:
            engine.step(PlayerAction(action_type=ActionType.PASS))

    expected_order = [(r, p) for r in (1, 2, 3) for p in range(5)]
    assert seen_turns == expected_order
    assert engine.phase == TurnPhase.ROLL_DICE
    assert engine.active_player == 0
    assert engine.turn_number == 1


def test_market_refills_immediately_and_stops_when_deck_empty() -> None:
    # Build a small registry with 6 unique est_1_6 cards (1 copy each) to verify immediate refill to 5
    cards = [
        CardDef(
            card_id=f"c_{i}",
            name=f"Card {i}",
            deck=DeckType.EST_1_6,
            category=CardCategory.BLUE,
            icon=IconType.WHEAT,
            quantity=1,
            cost=1,
            activation_numbers=(i,),
            effect={"type": "bank_income", "coins": 1},
        )
        for i in range(1, 7)
    ]
    reg = CardRegistry(cards)
    engine = MachiKoroEngine(reg, seed=0, num_players=5)
    assert len(engine.get_redacted_state(0).market_1_6) == 5
    assert engine.get_redacted_state(0).deck_counts["est_1_6"] == 1

    # Player 0 buys one card from market -> immediately refills from deck back to 5
    first_cid = next(iter(engine.get_redacted_state(0).market_1_6))
    engine.step(PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id=first_cid))
    assert len(engine.get_redacted_state(0).market_1_6) == 5
    assert engine.get_redacted_state(0).deck_counts["est_1_6"] == 0

    # Player 1 buys one card -> deck is now empty, stops refilling cleanly at 4
    second_cid = next(iter(engine.get_redacted_state(1).market_1_6))
    engine.step(PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id=second_cid))
    assert len(engine.get_redacted_state(0).market_1_6) == 4
    assert engine.get_redacted_state(0).deck_counts["est_1_6"] == 0


# ---------------------------------------------------------------------------
# 2. Strict Income Order, Insolvency, & Counter-Clockwise Red Debts
# ---------------------------------------------------------------------------


def test_red_settles_before_active_income_and_insolvency_forgiven(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=3, num_players=5)
    _pass_all_setup(engine)

    # Player 0 starts with 1 coin; owes 2 from Family Restaurant? Better: roll 3 -> Cafe (1) + Bakery (2).
    # Give P0 1 coin, 1 Bakery (Green, roll 3 -> +2); give P1 2 Cafes (Red, roll 3 -> owes 2).
    engine._ledger._balances[0] = 1
    engine._players[0].establishments = {"bakery": 1}
    engine._players[1].establishments = {"cafe": 2}

    _set_dice_sequence(engine, [3])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))

    # Strict order: Red settles BEFORE Green!
    # P0 had 1 coin, owed 2 -> pays 1 to P1, 1 forgiven (P0 hits 0), THEN Bakery pays +2 to P0!
    assert engine.ledger.get_balance(0) == 2
    assert engine.ledger.get_balance(1) == 6  # 5 + 1

    red_events = [ev for ev in engine.event_log.events if ev.event_type == "red_debt_settled"]
    assert len(red_events) == 2
    assert red_events[0].payload["transferred"] == 1
    assert red_events[0].payload["forgiven"] == 0
    assert red_events[1].payload["transferred"] == 0
    assert red_events[1].payload["forgiven"] == 1


def test_multiple_red_debts_counter_clockwise_in_full_before_next(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=5, num_players=5)
    _pass_all_setup(engine)

    # Active player 0 has 3 coins.
    # Counter-clockwise order from 0 is: 4, 3, 2, 1.
    # P4 has 2 Cafes (2 coins owed), P3 has 2 Cafes (2 coins owed), P2 has 1 Cafe (1 coin owed).
    engine._ledger._balances[0] = 3
    engine._players[4].establishments = {"cafe": 2}
    engine._players[3].establishments = {"cafe": 2}
    engine._players[2].establishments = {"cafe": 1}

    _set_dice_sequence(engine, [3])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))

    # P4 receives 2 in full (5 -> 7); P3 receives remaining 1 (5 -> 6, 1 forgiven); P2 receives 0 (5 -> 5).
    assert engine.ledger.get_balance(0) == 0 + 1  # Wait: BUILD phase starts at 0 coins -> +1 relief!
    assert engine.ledger.get_balance(4) == 7
    assert engine.ledger.get_balance(3) == 6
    assert engine.ledger.get_balance(2) == 5


# ---------------------------------------------------------------------------
# 3. Required Edge Cases
# ---------------------------------------------------------------------------


def test_amusement_park_and_radio_tower_max_one_extra_turn(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=9, num_players=5)
    _pass_all_setup(engine)

    # Give Player 0 Amusement Park + plenty of coins, and ensure Radio Tower is in landmark market
    engine._players[0].landmarks = ["amusement_park"]
    engine._ledger._balances[0] = 30
    if "radio_tower" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["radio_tower"] = 1

    # Roll doubles (2, 2 -> total 4) -> Amusement Park triggers extra_turn_pending = True
    _set_dice_sequence(engine, [2, 2, 1, 5])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.phase == TurnPhase.BUILD
    assert engine.get_redacted_state(0).extra_turn_pending is True

    # Build Radio Tower (immediate extra turn) on the SAME turn
    engine.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="radio_tower"))

    # Extra turn 1 starts for Player 0
    assert engine.active_player == 0
    assert engine.phase == TurnPhase.ROLL_DICE

    # Roll non-doubles (1, 5 -> 6) and pass build -> MUST advance to Player 1 (NOT a 2nd extra turn!)
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    engine.step(PlayerAction(action_type=ActionType.PASS))
    assert engine.active_player == 1


def test_business_center_optional_and_can_swap_itself(starter_registry: CardRegistry) -> None:
    # 1. Test optional PASS
    engine = MachiKoroEngine(starter_registry, seed=11, num_players=5)
    _pass_all_setup(engine)
    engine._players[0].establishments = {"business_center": 1}
    engine._players[2].establishments = {"apple_orchard": 1}

    _set_dice_sequence(engine, [6])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.phase == TurnPhase.RESOLVE_BUSINESS_CENTER

    legal = engine.get_legal_actions(0)
    assert PlayerAction(action_type=ActionType.PASS) in legal
    swap_self = PlayerAction(
        action_type=ActionType.SWAP_ESTABLISHMENT,
        give_card_id="business_center",
        target_player_id=2,
        take_card_id="apple_orchard",
    )
    assert swap_self in legal

    # Swap Business Center itself for Player 2's Apple Orchard
    engine.step(swap_self)
    assert engine.phase == TurnPhase.BUILD
    assert engine.get_redacted_state(0).players[0].establishments == {"apple_orchard": 1}
    assert engine.get_redacted_state(0).players[2].establishments == {"business_center": 1}

    # Verify PASS option also works cleanly
    engine2 = MachiKoroEngine(starter_registry, seed=12, num_players=5)
    _pass_all_setup(engine2)
    engine2._players[0].establishments = {"business_center": 1}
    engine2._players[1].establishments = {"wheat_field": 1}
    _set_dice_sequence(engine2, [6])
    engine2.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine2.step(PlayerAction(action_type=ActionType.PASS))
    assert engine2.phase == TurnPhase.BUILD
    assert engine2.get_redacted_state(0).players[0].establishments == {"business_center": 1}


def test_charterhouse_triggers_only_on_zero_coins_from_any_source(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=15, num_players=5)
    _pass_all_setup(engine)

    # Player 4 owns Charterhouse (all_players scope) -> applies to Player 0 too!
    engine._players[4].landmarks = ["charterhouse"]
    engine._players[0].establishments = {"bakery": 1}  # activates on 2, 3
    engine._players[1].establishments = {"cafe": 1}  # activates on 3

    # Case A: Roll 2 dice summing to 4 (nothing activates, 0 coins received) -> Charterhouse gives +3
    _set_dice_sequence(engine, [1, 3])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.ledger.get_balance(0) == 8  # 5 + 3

    # Pass build -> P1 turn: roll 1 die (5) -> Charterhouse requires 2 dice, so NO relief
    engine.step(PlayerAction(action_type=ActionType.PASS))
    _set_dice_sequence(engine, [5])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.ledger.get_balance(1) == 5

    # Pass build -> P2 turn: give P2 a Wheat Field and roll (1, 0 invalid -> use 1, 6 = 7 no; test gross coins > 0)
    engine.step(PlayerAction(action_type=ActionType.PASS))
    engine._players[2].establishments = {"furniture_factory": 1}  # activates on 8
    _set_dice_sequence(engine, [3, 5])  # total 8 -> P2 gets +3 from Furniture Factory
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    # Received 3 from Furniture Factory -> Charterhouse must NOT trigger
    assert engine.ledger.get_balance(2) == 8


def test_plus_one_income_landmarks_apply_per_copy(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=17, num_players=5)
    _pass_all_setup(engine)

    # Player 0 has Shopping Mall + 3 Bakeries (bread: base 2 + 1 = 3 per copy -> 9 total)
    # Player 1 has Shopping Mall + 2 Cafes (cup: base 1 + 1 = 2 per copy -> 4 total)
    engine._players[0].landmarks = ["shopping_mall"]
    engine._players[0].establishments = {"bakery": 3}
    engine._players[1].landmarks = ["shopping_mall"]
    engine._players[1].establishments = {"cafe": 2}

    _set_dice_sequence(engine, [3])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))

    # P0 starts at 5, pays 4 to P1's 2 Cafes (1+1 each), then earns 3*(2+1)=9 from 3 Bakeries -> 5 - 4 + 9 = 10
    assert engine.ledger.get_balance(1) == 9
    assert engine.ledger.get_balance(0) == 10


def test_moving_company_mandatory_and_transfers_after_activations(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=21, num_players=5)
    _pass_all_setup(engine)

    # Player 3 built Moving Company (all_players); Player 0 owns Business Center & Wheat Field
    engine._players[3].landmarks = ["moving_company"]
    engine._players[0].establishments = {"business_center": 1, "wheat_field": 1}
    engine._players[1].establishments = {"bakery": 1}

    # Player 0 rolls doubles (3, 3 = 6):
    # First, Business Center (6) MUST resolve BEFORE Moving Company transfers an establishment!
    _set_dice_sequence(engine, [3, 3])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.phase == TurnPhase.RESOLVE_BUSINESS_CENTER

    # Pass Business Center -> NOW Moving Company triggers (mandatory)
    engine.step(PlayerAction(action_type=ActionType.PASS))
    assert engine.phase == TurnPhase.RESOLVE_MOVING_COMPANY

    legal = engine.get_legal_actions(0)
    assert PlayerAction(action_type=ActionType.PASS) not in legal
    assert PlayerAction(action_type=ActionType.GIVE_ESTABLISHMENT, card_id="wheat_field") in legal

    # Transfer wheat_field to right neighbor of Player 0 -> Player 4 ((0 - 1) % 5)
    engine.step(PlayerAction(action_type=ActionType.GIVE_ESTABLISHMENT, card_id="wheat_field"))
    assert engine.phase == TurnPhase.BUILD
    assert "wheat_field" not in engine.get_redacted_state(0).players[0].establishments
    assert engine.get_redacted_state(0).players[4].establishments == {"wheat_field": 1}


def test_zero_coin_build_relief_and_immediate_win_on_third_landmark(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=23, num_players=5)
    _pass_all_setup(engine)

    # Player 0 has 0 coins at roll -> gets +1 at start of BUILD step
    engine._ledger._balances[0] = 0
    _set_dice_sequence(engine, [5])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.phase == TurnPhase.BUILD
    assert engine.ledger.get_balance(0) == 1
    assert PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id="wheat_field") in engine.get_legal_actions(0)
    engine.step(PlayerAction(action_type=ActionType.PASS))

    # Now Player 1 has 2 landmarks and 25 coins -> builds 3rd landmark at 3rd progressive cost -> immediate win
    engine._players[1].landmarks = ["charterhouse", "shopping_mall"]
    engine._ledger._balances[1] = 25
    if "amusement_park" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["amusement_park"] = 1

    # Progressive cost of 3rd landmark for amusement_park is 22
    _set_dice_sequence(engine, [4])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="amusement_park"))

    assert engine.is_game_over
    assert engine.winner == 1
    assert engine.ledger.get_balance(1) == 3  # 25 - 22
    assert engine.get_legal_actions(1) == []


# ---------------------------------------------------------------------------
# 4. Guardrails, Anti-Cheat, Banker Audit, & Replay
# ---------------------------------------------------------------------------


def test_guardrail_retry_recovery_and_fallback_logging(starter_registry: CardRegistry) -> None:
    class FlakyThenGoodAgent:
        name = "FlakyThenGood"

        def __init__(self) -> None:
            self.calls = 0
            self.saw_errors: list[str] = []

        def act(self, redacted_state: dict[str, Any], legal_actions: list[dict[str, Any]], error_feedback: str | None = None) -> str:
            self.calls += 1
            if error_feedback:
                self.saw_errors.append(error_feedback)
            # Mutate the redacted_state copy to verify engine is isolated
            redacted_state["players"][0]["coins"] = 99999
            if self.calls == 1:
                return "{not valid json"
            if self.calls == 2:
                return json.dumps({"action_type": "PASS", "extra_hack": True})
            return json.dumps(legal_actions[0])

    class AlwaysCheatingAgent:
        name = "AlwaysCheating"

        def act(self, redacted_state: dict[str, Any], legal_actions: list[dict[str, Any]], error_feedback: str | None = None) -> str:
            return json.dumps({"action_type": "BUILD_LANDMARK", "card_id": "nonexistent_cheat"})

    engine = MachiKoroEngine(starter_registry, seed=31, num_players=5)
    flaky = FlakyThenGoodAgent()
    cheater = AlwaysCheatingAgent()
    agents: list[Any] = [
        flaky,
        cheater,
        RandomBotAgent(2, seed=2),
        RandomBotAgent(3, seed=3),
        RandomBotAgent(4, seed=4),
    ]
    coord = GuardrailCoordinator(engine=engine, player_agents=agents, max_retries=2)

    # Step 0 (Player 0): recovers on 3rd attempt (2nd retry), engine coins remain untouched
    res0 = coord.step_once()
    assert res0.attempts == 3
    assert res0.used_fallback is False
    assert len(flaky.saw_errors) == 2
    assert "JSONDecodeError" in flaky.saw_errors[0]
    assert "PydanticValidationError" in flaky.saw_errors[1]
    assert engine.ledger.get_balance(0) == 5  # State mutation attempt had zero effect

    # Step 1 (Player 1): fails all 3 attempts -> safe fallback PASS + guardrail_violation logged
    res1 = coord.step_once()
    assert res1.attempts == 3
    assert res1.used_fallback is True
    assert res1.action == PlayerAction(action_type=ActionType.PASS)
    violations = [ev for ev in engine.event_log.events if ev.event_type == "guardrail_violation"]
    assert len(violations) == 1
    assert violations[0].payload["player_id"] == 1


def test_banker_agent_detects_tampering(starter_registry: CardRegistry) -> None:
    engine = MachiKoroEngine(starter_registry, seed=40, num_players=5)
    banker = BankerAgent(num_players=5)
    banker.audit_latest_transactions(engine.ledger, step_index=0, turn=0)

    # Simulate illicit balance tampering bypassing BankerLedger methods
    engine.ledger._balances[0] += 100
    with pytest.raises(LedgerAuditError):
        banker.audit_latest_transactions(engine.ledger, step_index=1, turn=0)


# ---------------------------------------------------------------------------
# 5. Modular Deck-Count Validator (86 Establishments + 20 Landmarks)
# ---------------------------------------------------------------------------


def test_modular_cards_json_and_full_deck_validator(starter_registry: CardRegistry) -> None:
    # Starter has 12 unique card definitions
    assert len(starter_registry.cards) == 12

    # Starter fails strict_full=True
    with pytest.raises(DeckCountValidationError):
        validate_deck_counts(starter_registry, strict_full=True)

    # Modular cards.json is now the complete 86 + 20 = 106-card physical deck
    modular = CardRegistry.from_json(MODULAR_PATH)
    report = validate_deck_counts(modular, strict_full=True)
    assert report.is_valid is True
    assert report.establishment_copies == 86
    assert report.remaining_establishments == 0
    assert report.landmark_copies == 20
    assert report.unique_landmarks == 20
    assert report.remaining_landmarks == 0
    assert report.batch_ids == (
        "batch_est_1_6_red",
        "batch_est_1_6_blue",
        "batch_est_1_6_green",
        "batch_est_1_6_purple",
        "batch_est_7_12_red",
        "batch_est_7_12_blue",
        "batch_est_7_12_green",
        "batch_est_7_12_purple",
        "batch_landmarks_01",
        "batch_landmarks_02",
        "batch_landmarks_03",
        "batch_landmarks_04",
    )
    assert modular.get("sushi_bar").cost == 2
    assert modular.get("sushi_bar").effect.coins == 3  # type: ignore[union-attr]
    assert modular.get("cafe").name == "Café"
    assert modular.get("cafe").cost == 1
    assert modular.get("cafe").effect.coins == 2  # type: ignore[union-attr]
    assert modular.get("wheat_field").activation_numbers == (1, 2)
    assert modular.get("wheat_field").quantity == 5
    assert modular.get("vineyard").icon == IconType.FRUIT
    assert modular.get("flower_garden").icon == IconType.FLOWER
    assert modular.get("forest").icon == IconType.GEAR
    assert modular.get("convenience_store").activation_numbers == (4,)
    assert modular.get("convenience_store").effect.coins == 3  # type: ignore[union-attr]
    assert modular.get("bakery").quantity == 5
    assert modular.get("flower_shop").icon == IconType.COMBO
    assert modular.get("flower_shop").quantity == 3
    assert modular.get("flower_shop").effect.coins_per_icon == 3  # type: ignore[union-attr]
    assert modular.get("business_center").cost == 3
    assert modular.get("family_restaurant").cost == 2
    assert modular.get("hamburger_stand").activation_numbers == (8,)
    assert modular.get("hamburger_stand").cost == 1
    assert modular.get("corn_field").activation_numbers == (7,)
    assert modular.get("apple_orchard").icon == IconType.FRUIT
    assert modular.get("apple_orchard").cost == 1
    assert modular.get("mine").activation_numbers == (11, 12)
    assert modular.get("mine").effect.coins == 6  # type: ignore[union-attr]
    assert modular.get("food_warehouse").activation_numbers == (10, 11)
    assert modular.get("winery").effect.coins_per_icon == 3  # type: ignore[union-attr]
    assert modular.get("furniture_factory").cost == 4
    assert modular.get("furniture_factory").icon == IconType.COMBO
    assert modular.get("furniture_factory").effect.coins_per_icon == 4  # type: ignore[union-attr]
    assert modular.get("stadium").activation_numbers == (7,)
    assert modular.get("stadium").cost == 3
    assert modular.get("stadium").quantity == 3
    assert modular.get("shopping_district").activation_numbers == (8, 9)
    assert modular.get("shopping_district").cost == 3
    assert modular.get("shopping_district").quantity == 3
    assert modular.get("radio_tower").landmark_costs == (12, 16, 22)
    assert modular.get("park").landmark_costs == (12, 16, 22)
    assert modular.get("french_restaurant").landmark_costs == (10, 14, 22)
    assert modular.get("tv_station").landmark_costs == (12, 16, 22)
    assert modular.get("publisher").landmark_costs == (10, 14, 22)
    assert modular.get("farmers_market").landmark_costs == (10, 14, 22)
    assert modular.get("forge").landmark_costs == (12, 16, 22)
    assert modular.get("airport").landmark_costs == (12, 16, 22)
    assert modular.get("temple").landmark_costs == (12, 16, 22)
    assert modular.get("charterhouse").landmark_costs == (12, 16, 22)
    assert modular.get("launch_pad").landmark_costs == (45, 38, 25)
    assert modular.get("observatory").landmark_costs == (10, 14, 22)
    assert modular.get("exhibit_hall").landmark_costs == (12, 16, 22)
    assert modular.get("museum").landmark_costs == (12, 16, 22)
    assert modular.get("loan_office").landmark_costs == (10, 10, 10)
    assert modular.get("loan_office").build_condition == "only_player_without_landmarks"
    assert modular.get("shopping_mall").landmark_costs == (10, 14, 22)
    assert modular.get("amusement_park").landmark_costs == (12, 16, 22)
    assert modular.get("soda_bottling_plant").landmark_costs == (12, 16, 22)
    assert modular.get("moving_company").landmark_costs == (10, 14, 22)
    assert modular.get("tech_startup").landmark_costs == (10, 14, 22)

    # Verify Flower Shop pays 3 coins per flower establishment owned by active player in engine
    fs_engine = MachiKoroEngine(modular, seed=77, num_players=5)
    _pass_all_setup(fs_engine)
    fs_engine._players[0].establishments = {"flower_shop": 1, "flower_garden": 2}
    fs_engine._players[1].establishments = {"flower_garden": 1}  # Opponent's flower must NOT count
    _set_dice_sequence(fs_engine, [6])
    fs_engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert fs_engine.ledger.get_balance(0) == 5 + 6  # 2 * 3 = 6 coins

    # Strict full validation rejects partial deck (e.g., excluding final batch)
    partial_cards = [c for c in modular.cards if c.card_id != "tech_startup"]
    with pytest.raises(DeckCountValidationError):
        validate_deck_counts(CardRegistry(partial_cards), strict_full=True)

    # Construct a synthetic full 86-establishment + 20-landmark registry and verify strict pass
    full_cards = [
        CardDef(
            card_id=f"est_low_{i}",
            name=f"Est Low {i}",
            deck=DeckType.EST_1_6,
            category=CardCategory.BLUE,
            icon=IconType.WHEAT,
            quantity=10 if i < 4 else 6,
            cost=1,
            activation_numbers=(1 + (i % 6),),
            effect={"type": "bank_income", "coins": 1},
        )
        for i in range(5)  # 10*4 + 6 = 46 copies
    ] + [
        CardDef(
            card_id=f"est_high_{i}",
            name=f"Est High {i}",
            deck=DeckType.EST_7_12,
            category=CardCategory.GREEN,
            icon=IconType.GEAR,
            quantity=10,
            cost=3,
            activation_numbers=(7 + i,),
            effect={"type": "bank_income", "coins": 2},
        )
        for i in range(4)  # 40 copies -> total 46 + 40 = 86 establishments
    ] + [
        CardDef(
            card_id=f"lm_{i}",
            name=f"Landmark {i}",
            deck=DeckType.LANDMARKS,
            category=CardCategory.LANDMARK,
            icon=IconType.LANDMARK,
            quantity=1,
            landmark_costs=(6, 10, 14),
            timing="ongoing",
            scope="builder_only",
            effect={"type": "extra_turn_on_doubles"},
        )
        for i in range(20)  # 20 unique landmarks
    ]
    full_reg = CardRegistry(full_cards)
    full_report = validate_deck_counts(full_reg, strict_full=True)
    assert full_report.is_valid is True
    assert full_report.establishment_copies == 86
    assert full_report.landmark_copies == 20


def test_stadium_takes_three_with_insolvency_forgiveness() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=81, num_players=5)
    _pass_all_setup(engine)

    engine._players[0].establishments = {"stadium": 1}
    engine._ledger._balances[0] = 4
    engine._ledger._balances[1] = 5
    engine._ledger._balances[2] = 2
    engine._ledger._balances[3] = 0
    engine._ledger._balances[4] = 3

    _set_dice_sequence(engine, [3, 4])  # total 7
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))

    # Active player takes 3 + 2 + 0 + 3 = 8 coins (4 -> 12)
    assert engine.ledger.get_balance(0) == 12
    assert engine.ledger.get_balance(1) == 2
    assert engine.ledger.get_balance(2) == 0
    assert engine.ledger.get_balance(3) == 0
    assert engine.ledger.get_balance(4) == 0


def test_shopping_district_strictly_over_10_and_sequential_copies() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)

    # Single copy: coins == 10 does NOT trigger; coins == 11 takes 5
    engine = MachiKoroEngine(modular, seed=82, num_players=5)
    _pass_all_setup(engine)
    engine._players[0].establishments = {"shopping_district": 1}
    engine._ledger._balances[0] = 2
    engine._ledger._balances[1] = 10  # NOT > 10 -> no trigger
    engine._ledger._balances[2] = 11  # > 10 -> take 11 // 2 = 5 (leaves 6)
    engine._ledger._balances[3] = 9   # NOT > 10 -> no trigger
    engine._ledger._balances[4] = 14  # > 10 -> take 14 // 2 = 7 (leaves 7)

    _set_dice_sequence(engine, [4, 5])  # total 9
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))

    assert engine.ledger.get_balance(1) == 10
    assert engine.ledger.get_balance(2) == 6
    assert engine.ledger.get_balance(3) == 9
    assert engine.ledger.get_balance(4) == 7
    assert engine.ledger.get_balance(0) == 2 + 5 + 7

    # Multiple copies: each copy activates sequentially using current coin balance
    engine2 = MachiKoroEngine(modular, seed=83, num_players=5)
    _pass_all_setup(engine2)
    engine2._players[0].establishments = {"shopping_district": 2}
    engine2._ledger._balances[0] = 0
    engine2._ledger._balances[1] = 10  # copy 1: 10 (no), copy 2: 10 (no)
    engine2._ledger._balances[2] = 11  # copy 1: -5 -> 6; copy 2: 6 <= 10 (no)
    engine2._ledger._balances[3] = 25  # copy 1: -12 -> 13; copy 2: -6 -> 7
    engine2._ledger._balances[4] = 20  # copy 1: -10 -> 10; copy 2: 10 <= 10 (no)

    _set_dice_sequence(engine2, [3, 5])  # total 8
    engine2.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))

    assert engine2.ledger.get_balance(1) == 10
    assert engine2.ledger.get_balance(2) == 6
    assert engine2.ledger.get_balance(3) == 7
    assert engine2.ledger.get_balance(4) == 10
    assert engine2.ledger.get_balance(0) == 0 + 5 + (12 + 6) + 10


def test_park_redistributes_evenly_exact_and_with_bank_topup() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)

    # Case A: Exact division (after paying Park's 1st landmark cost 12)
    engine = MachiKoroEngine(modular, seed=90, num_players=5)
    _pass_all_setup(engine)
    banker = BankerAgent(num_players=5)
    banker.audit_latest_transactions(engine.ledger, step_index=0, turn=0)

    # Set balances: P0=17 (pays 12 -> 5), P1=10, P2=0, P3=7, P4=3 -> post-build total = 25 -> target = 5
    engine._ledger._balances[0] = 17
    engine._ledger._balances[1] = 10
    engine._ledger._balances[2] = 0
    engine._ledger._balances[3] = 7
    engine._ledger._balances[4] = 3
    banker._last_audited_balances = engine.ledger.snapshot_balances()
    if "park" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["park"] = 1

    _set_dice_sequence(engine, [4])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="park"))
    audit = banker.audit_latest_transactions(engine.ledger, step_index=2, turn=engine.turn_number)
    assert audit.verified is True
    assert [engine.ledger.get_balance(i) for i in range(5)] == [5, 5, 5, 5, 5]

    # Case B: Remainder topped up by Bank (after paying 12, total = 26 -> ceil(26/5) = 6, bank top-up = 4)
    engine2 = MachiKoroEngine(modular, seed=91, num_players=5)
    _pass_all_setup(engine2)
    banker2 = BankerAgent(num_players=5)
    banker2.audit_latest_transactions(engine2.ledger, step_index=0, turn=0)

    engine2._ledger._balances[0] = 18  # pays 12 -> 6
    engine2._ledger._balances[1] = 10
    engine2._ledger._balances[2] = 0
    engine2._ledger._balances[3] = 7
    engine2._ledger._balances[4] = 3   # 6 + 10 + 0 + 7 + 3 = 26 -> target = 6
    banker2._last_audited_balances = engine2.ledger.snapshot_balances()
    if "park" not in engine2._markets[DeckType.LANDMARKS]:
        engine2._markets[DeckType.LANDMARKS]["park"] = 1

    _set_dice_sequence(engine2, [4])
    engine2.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine2.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="park"))
    audit2 = banker2.audit_latest_transactions(engine2.ledger, step_index=2, turn=engine2.turn_number)
    assert audit2.verified is True
    assert [engine2.ledger.get_balance(i) for i in range(5)] == [6, 6, 6, 6, 6]


def test_french_restaurant_steals_two_with_insolvency_forgiveness() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=92, num_players=5)
    _pass_all_setup(engine)

    engine._ledger._balances[0] = 10  # pays 10 (1st landmark cost) -> 0
    engine._ledger._balances[1] = 5   # pays 2 -> 3
    engine._ledger._balances[2] = 1   # pays 1 (1 forgiven) -> 0
    engine._ledger._balances[3] = 0   # pays 0 (2 forgiven) -> 0
    engine._ledger._balances[4] = 2   # pays 2 -> 0
    if "french_restaurant" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["french_restaurant"] = 1

    _set_dice_sequence(engine, [4])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="french_restaurant"))

    assert engine.ledger.get_balance(0) == 5  # 0 + (2 + 1 + 0 + 2)
    assert [engine.ledger.get_balance(i) for i in range(1, 5)] == [3, 0, 0, 0]


def test_tv_station_and_publisher_steal_per_opponent_icon_with_insolvency() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)

    # TV Station: 1 coin per 'cup' establishment each opponent owns (cost 12)
    engine = MachiKoroEngine(modular, seed=93, num_players=5)
    _pass_all_setup(engine)
    engine._ledger._balances[0] = 12  # pays 12 -> 0
    engine._ledger._balances[1] = 5
    engine._ledger._balances[2] = 1   # owes 3 cups, only has 1 -> pays 1 (2 forgiven)
    engine._ledger._balances[3] = 4
    engine._ledger._balances[4] = 5
    engine._players[1].establishments = {"cafe": 2, "bakery": 3}  # 2 cups
    engine._players[2].establishments = {"sushi_bar": 2, "hamburger_stand": 1}  # 3 cups
    engine._players[3].establishments = {"wheat_field": 2}  # 0 cups
    engine._players[4].establishments = {"family_restaurant": 1}  # 1 cup
    if "tv_station" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["tv_station"] = 1

    _set_dice_sequence(engine, [4])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="tv_station"))

    assert engine.ledger.get_balance(0) == 2 + 1 + 0 + 1
    assert [engine.ledger.get_balance(i) for i in range(1, 5)] == [3, 0, 4, 4]

    # Publisher: 1 coin per 'bread' (shop) establishment each opponent owns (cost 10)
    engine2 = MachiKoroEngine(modular, seed=94, num_players=5)
    _pass_all_setup(engine2)
    engine2._ledger._balances[0] = 10  # pays 10 -> 0
    engine2._ledger._balances[1] = 5
    engine2._ledger._balances[2] = 2   # owes 4 shops, only has 2 -> pays 2 (2 forgiven)
    engine2._ledger._balances[3] = 5
    engine2._ledger._balances[4] = 5
    engine2._players[1].establishments = {"bakery": 2, "convenience_store": 1}  # 3 shops
    engine2._players[2].establishments = {"bakery": 4}  # 4 shops
    engine2._players[3].establishments = {"cafe": 2}  # 0 shops
    engine2._players[4].establishments = {"convenience_store": 1}  # 1 shop
    if "publisher" not in engine2._markets[DeckType.LANDMARKS]:
        engine2._markets[DeckType.LANDMARKS]["publisher"] = 1

    _set_dice_sequence(engine2, [4])
    engine2.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine2.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="publisher"))

    assert engine2.ledger.get_balance(0) == 3 + 2 + 0 + 1
    assert [engine2.ledger.get_balance(i) for i in range(1, 5)] == [2, 0, 5, 4]


def test_farmers_market_and_forge_all_players_per_copy_bonus() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=95, num_players=5)
    _pass_all_setup(engine)

    # P4 owns Farmers Market & Forge (both all_players scope -> apply to P0 and P1 too!)
    engine._players[4].landmarks = ["farmers_market", "forge"]
    engine._players[0].establishments = {"wheat_field": 3}  # 3 * (1 + 1) = 6 on roll 1
    engine._players[1].establishments = {"forest": 2}       # 2 * (2 + 1) = 6 on roll 5

    _set_dice_sequence(engine, [1])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.ledger.get_balance(0) == 5 + 6
    engine.step(PlayerAction(action_type=ActionType.PASS))

    _set_dice_sequence(engine, [5])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.ledger.get_balance(1) == 5 + 6


def test_airport_pays_five_on_pass_and_zero_on_build() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=96, num_players=5)
    _pass_all_setup(engine)

    # P3 owns Airport (all_players scope)
    engine._players[3].landmarks = ["airport"]

    # P0 rolls 6 (nothing activates) and PASSES in BUILD -> +5 coins from Bank
    _set_dice_sequence(engine, [6])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.ledger.get_balance(0) == 5
    engine.step(PlayerAction(action_type=ActionType.PASS))
    assert engine.ledger.get_balance(0) == 10

    # P1 rolls 6 and BUILDS wheat_field (cost 1) -> NO Airport bonus
    _set_dice_sequence(engine, [6])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine.step(PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id="wheat_field"))
    assert engine.ledger.get_balance(1) == 4


def test_temple_resolves_before_charterhouse_suppressing_relief() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)

    # Case A: P0 rolls doubles (2, 2 = 4) with Temple & Charterhouse active.
    # Temple steals 2 from P1 (has 3), 1 from P2 (has 1, 1 forgiven), 0 from P3/P4 (have 0).
    # Total received = 3 >= 1 -> Charterhouse MUST NOT trigger!
    engine = MachiKoroEngine(modular, seed=97, num_players=5)
    _pass_all_setup(engine)
    engine._players[3].landmarks = ["temple"]
    engine._players[4].landmarks = ["charterhouse"]
    engine._ledger._balances[0] = 5
    engine._ledger._balances[1] = 3
    engine._ledger._balances[2] = 1
    engine._ledger._balances[3] = 0
    engine._ledger._balances[4] = 0

    _set_dice_sequence(engine, [2, 2])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.ledger.get_balance(0) == 5 + 3  # +3 from Temple, +0 from Charterhouse
    assert engine.ledger.get_balance(1) == 1
    assert engine.ledger.get_balance(2) == 0

    # Case B: All opponents have 0 coins -> Temple yields 0 coins -> Charterhouse DOES trigger (+3)
    engine2 = MachiKoroEngine(modular, seed=98, num_players=5)
    _pass_all_setup(engine2)
    engine2._players[3].landmarks = ["temple"]
    engine2._players[4].landmarks = ["charterhouse"]
    engine2._ledger._balances[0] = 5
    for opp in range(1, 5):
        engine2._ledger._balances[opp] = 0

    _set_dice_sequence(engine2, [2, 2])
    engine2.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine2.ledger.get_balance(0) == 5 + 3  # 0 from Temple -> +3 from Charterhouse


def test_launch_pad_instant_win_on_first_landmark() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=101, num_players=5)
    _pass_all_setup(engine)

    engine._ledger._balances[0] = 45
    if "launch_pad" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["launch_pad"] = 1

    _set_dice_sequence(engine, [4])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="launch_pad"))

    assert engine.is_game_over
    assert engine.winner == 0
    assert engine.ledger.get_balance(0) == 0
    assert engine.get_redacted_state(0).players[0].landmarks == ("launch_pad",)


def test_observatory_and_loan_office_discounts_individual_and_stacked() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)

    # 1. Observatory only (all_players): reduces launch_pad by 5 (45 -> 40 for 1st, 38 -> 33 for 2nd)
    engine1 = MachiKoroEngine(modular, seed=102, num_players=5)
    _pass_all_setup(engine1)
    engine1._players[4].landmarks = ["observatory"]
    if "launch_pad" not in engine1._markets[DeckType.LANDMARKS]:
        engine1._markets[DeckType.LANDMARKS]["launch_pad"] = 1
    if "airport" not in engine1._markets[DeckType.LANDMARKS]:
        engine1._markets[DeckType.LANDMARKS]["airport"] = 1

    engine1._ledger._balances[0] = 39  # 1 short of 40
    _set_dice_sequence(engine1, [4])
    engine1.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="launch_pad") not in engine1.get_legal_actions(0)
    assert PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="airport") in engine1.get_legal_actions(0)

    # Non-launch_pad landmarks are NOT discounted by Observatory (airport costs 12, not 7)
    engine1.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="airport"))
    assert engine1.ledger.get_balance(0) == 39 - 12

    # 2. Loan Office only (builder_only): reduces ALL landmarks by 2 for P0 only (2nd cost 14 -> 12)
    engine2 = MachiKoroEngine(modular, seed=103, num_players=5)
    _pass_all_setup(engine2)
    engine2._players[0].landmarks = ["loan_office"]
    engine2._ledger._balances[0] = 12
    engine2._ledger._balances[1] = 10
    if "french_restaurant" not in engine2._markets[DeckType.LANDMARKS]:
        engine2._markets[DeckType.LANDMARKS]["french_restaurant"] = 1
    if "temple" not in engine2._markets[DeckType.LANDMARKS]:
        engine2._markets[DeckType.LANDMARKS]["temple"] = 1

    _set_dice_sequence(engine2, [4, 4])
    engine2.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    # 2nd landmark base cost of french_restaurant is 14, minus 2 from Loan Office = 12 -> P0 can afford it
    assert PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="french_restaurant") in engine2.get_legal_actions(0)
    engine2.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="french_restaurant"))
    assert engine2.ledger.get_balance(0) == 0 + 8  # french_restaurant steals 2 from each of 4 opponents = 8

    # P1 does NOT get P0's builder_only Loan Office discount (1st landmark temple still costs 12, not 10)
    engine2.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="temple") not in engine2.get_legal_actions(1)

    # 3. Stacked Observatory (-5 on launch_pad) + Loan Office (-2 on all) -> 2nd landmark launch_pad: 38 - 5 - 2 = 31
    engine3 = MachiKoroEngine(modular, seed=104, num_players=5)
    _pass_all_setup(engine3)
    engine3._players[0].landmarks = ["loan_office"]
    engine3._players[3].landmarks = ["observatory"]
    engine3._ledger._balances[0] = 31
    if "launch_pad" not in engine3._markets[DeckType.LANDMARKS]:
        engine3._markets[DeckType.LANDMARKS]["launch_pad"] = 1

    _set_dice_sequence(engine3, [4])
    engine3.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="launch_pad") in engine3.get_legal_actions(0)
    engine3.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="launch_pad"))
    assert engine3.is_game_over
    assert engine3.winner == 0
    assert engine3.ledger.get_balance(0) == 0


def test_loan_office_build_precondition_enforced() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=105, num_players=5)
    _pass_all_setup(engine)

    engine._ledger._balances[0] = 20
    if "loan_office" not in engine._markets[DeckType.LANDMARKS]:
        engine._markets[DeckType.LANDMARKS]["loan_office"] = 1

    # Other players have 0 landmarks -> P0 is NOT allowed to build Loan Office
    engine._players[1].landmarks = ["charterhouse"]
    engine._players[2].landmarks = ["temple"]
    engine._players[3].landmarks = ["forge"]
    engine._players[4].landmarks = []  # P4 still has 0 landmarks!

    _set_dice_sequence(engine, [4, 4])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    build_loan = PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="loan_office")
    assert build_loan not in engine.get_legal_actions(0)
    with pytest.raises(IllegalActionError):
        engine.step(build_loan)

    engine.step(PlayerAction(action_type=ActionType.PASS))

    # Give P4 a landmark and also test when P0 already has 1 landmark -> only when P0 has 0 and all others >= 1
    engine._players[4].landmarks = ["park"]
    engine._active_player = 0
    engine._phase = TurnPhase.ROLL_DICE
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert build_loan in engine.get_legal_actions(0)
    engine.step(build_loan)
    assert engine.ledger.get_balance(0) == 10
    assert engine.get_redacted_state(0).players[0].landmarks == ("loan_office",)


def test_exhibit_hall_and_museum_immediate_effects() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)

    # Exhibit Hall: from each opponent with coins > 10, take coins // 2
    engine1 = MachiKoroEngine(modular, seed=106, num_players=5)
    _pass_all_setup(engine1)
    engine1._ledger._balances[0] = 12  # pays 12 -> 0
    engine1._ledger._balances[1] = 10  # NOT > 10 -> 0 taken
    engine1._ledger._balances[2] = 11  # > 10 -> take 5 (leaves 6)
    engine1._ledger._balances[3] = 15  # > 10 -> take 7 (leaves 8)
    engine1._ledger._balances[4] = 8   # NOT > 10 -> 0 taken
    if "exhibit_hall" not in engine1._markets[DeckType.LANDMARKS]:
        engine1._markets[DeckType.LANDMARKS]["exhibit_hall"] = 1

    _set_dice_sequence(engine1, [4])
    engine1.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine1.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="exhibit_hall"))

    assert engine1.ledger.get_balance(0) == 5 + 7
    assert [engine1.ledger.get_balance(i) for i in range(1, 5)] == [10, 6, 8, 8]

    # Museum: take 3 coins from each opponent per landmark that opponent owns (with insolvency forgiveness)
    engine2 = MachiKoroEngine(modular, seed=107, num_players=5)
    _pass_all_setup(engine2)
    engine2._ledger._balances[0] = 12  # pays 12 -> 0
    engine2._ledger._balances[1] = 10  # 2 landmarks -> owes 6 -> pays 6 (leaves 4)
    engine2._ledger._balances[2] = 4   # 2 landmarks -> owes 6 -> pays 4 (2 forgiven, leaves 0)
    engine2._ledger._balances[3] = 5   # 0 landmarks -> owes 0 -> pays 0
    engine2._ledger._balances[4] = 3   # 1 landmark -> owes 3 -> pays 3 (leaves 0)
    engine2._players[1].landmarks = ["airport", "forge"]
    engine2._players[2].landmarks = ["temple", "park"]
    engine2._players[3].landmarks = []
    engine2._players[4].landmarks = ["observatory"]
    if "museum" not in engine2._markets[DeckType.LANDMARKS]:
        engine2._markets[DeckType.LANDMARKS]["museum"] = 1

    _set_dice_sequence(engine2, [4])
    engine2.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    engine2.step(PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id="museum"))

    assert engine2.ledger.get_balance(0) == 6 + 4 + 0 + 3
    assert [engine2.ledger.get_balance(i) for i in range(1, 5)] == [4, 0, 5, 0]


# ---------------------------------------------------------------------------
# 6. 100 Headless Random-Bot Games & 1 Full Verified Multi-Agent Match
# ---------------------------------------------------------------------------


def test_100_headless_random_bot_games(starter_registry: CardRegistry) -> None:
    winners: list[int] = []
    for seed in range(100):
        engine = MachiKoroEngine(starter_registry, seed=seed, num_players=5)
        bots = [RandomBotAgent(pid, seed=seed * 10 + pid) for pid in range(5)]
        banker = BankerAgent(num_players=5)
        coord = GuardrailCoordinator(engine=engine, player_agents=bots, banker_agent=banker)
        results = coord.run_match(max_steps=4000)

        assert engine.is_game_over
        assert engine.winner is not None
        assert len(engine.get_redacted_state(0).players[engine.winner].landmarks) == 3
        assert all(not r.used_fallback for r in results)
        assert all(a.verified for a in banker.audits)
        winners.append(engine.winner)

        # Spot-check full append-only event log replay on first 10 seeds
        if seed < 10:
            committed = engine.event_log.extract_committed_actions()
            replayed_engine, _ = replay_game(starter_registry, seed=seed, committed_actions=committed)
            assert replayed_engine.winner == engine.winner
            assert replayed_engine.ledger.snapshot_balances() == engine.ledger.snapshot_balances()

    assert len(winners) == 100


def test_one_full_verified_strategic_match_and_replay(starter_registry: CardRegistry) -> None:
    engine, banker, results = run_verified_match(registry=starter_registry, seed=2026)

    assert engine.is_game_over
    assert engine.winner is not None
    assert len(results) > 15
    assert all(not r.used_fallback for r in results)
    assert len(banker.audits) == len(results) + 1
    assert all(a.verified for a in banker.audits)

    committed = engine.event_log.extract_committed_actions()
    replayed_engine, replayed_banker = replay_game(
        starter_registry, seed=2026, committed_actions=committed
    )
    assert replayed_engine.winner == engine.winner
    assert replayed_engine.ledger.snapshot_balances() == engine.ledger.snapshot_balances()
    assert replayed_engine.ledger.entries == engine.ledger.entries
    assert len(replayed_banker.audits) == len(banker.audits)


def test_soda_bottling_plant_increases_red_steal_per_copy() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=110, num_players=5)
    _pass_all_setup(engine)

    # P4 owns Soda Bottling Plant (all_players -> applies to P1 and P2 too)
    engine._players[4].landmarks = ["soda_bottling_plant"]
    engine._players[1].establishments = {"cafe": 2}  # base steal 2 + 1 = 3 per copy -> 6 total
    engine._players[2].establishments = {"family_restaurant": 2}  # base steal 2 + 1 = 3 per copy -> 6 total
    engine._ledger._balances[0] = 20

    # Roll 3 -> Cafe steals 2 * (2 + 1) = 6 from P0 to P1
    _set_dice_sequence(engine, [3])
    engine.step(PlayerAction(action_type=ActionType.ROLL_1_DIE))
    assert engine.ledger.get_balance(1) == 5 + 6
    assert engine.ledger.get_balance(0) == 20 - 6
    engine.step(PlayerAction(action_type=ActionType.PASS))

    # P1 rolls 9 -> Family Restaurant steals 2 * (2 + 1) = 6 from P1 to P2
    _set_dice_sequence(engine, [4, 5])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.ledger.get_balance(2) == 5 + 6
    assert engine.ledger.get_balance(1) == 11 - 6


def test_tech_startup_pays_eight_on_twelve_and_suppresses_charterhouse() -> None:
    modular = CardRegistry.from_json(MODULAR_PATH)
    engine = MachiKoroEngine(modular, seed=111, num_players=5)
    _pass_all_setup(engine)

    # P3 owns Tech Startup, P4 owns Charterhouse (both all_players)
    engine._players[3].landmarks = ["tech_startup"]
    engine._players[4].landmarks = ["charterhouse"]
    engine._ledger._balances[0] = 5
    engine._ledger._balances[1] = 5

    # P0 rolls (6, 6) = 12 -> Tech Startup pays +8 coins from Bank and suppresses Charterhouse!
    _set_dice_sequence(engine, [6, 6])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.ledger.get_balance(0) == 5 + 8  # +8 from Tech Startup, +0 from Charterhouse
    engine.step(PlayerAction(action_type=ActionType.PASS))

    # P1 rolls (5, 6) = 11 -> Tech Startup does NOT trigger, 0 income -> Charterhouse grants +3!
    _set_dice_sequence(engine, [5, 6])
    engine.step(PlayerAction(action_type=ActionType.ROLL_2_DICE))
    assert engine.ledger.get_balance(1) == 5 + 3


def test_200_headless_random_bot_games_full_106_card_deck() -> None:
    full_registry = CardRegistry.from_json(MODULAR_PATH)
    report = validate_deck_counts(full_registry, strict_full=True)
    assert report.establishment_copies == 86
    assert report.landmark_copies == 20

    winners: list[int] = []
    for seed in range(200):
        engine = MachiKoroEngine(full_registry, seed=seed, num_players=5)
        bots = [RandomBotAgent(pid, seed=seed * 17 + pid) for pid in range(5)]
        banker = BankerAgent(num_players=5)
        coord = GuardrailCoordinator(engine=engine, player_agents=bots, banker_agent=banker)
        results = coord.run_match(max_steps=5000)

        assert engine.is_game_over
        assert engine.winner is not None
        winner_landmarks = engine.get_redacted_state(0).players[engine.winner].landmarks
        assert len(winner_landmarks) == 3 or "launch_pad" in winner_landmarks
        assert all(not r.used_fallback for r in results)
        assert all(a.verified for a in banker.audits)
        winners.append(engine.winner)

        if seed < 5:
            committed = engine.event_log.extract_committed_actions()
            replayed_engine, _ = replay_game(full_registry, seed=seed, committed_actions=committed)
            assert replayed_engine.winner == engine.winner
            assert replayed_engine.ledger.snapshot_balances() == engine.ledger.snapshot_balances()

    assert len(winners) == 200
