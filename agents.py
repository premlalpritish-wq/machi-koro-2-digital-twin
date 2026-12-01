"""5-Player + 1-Banker multi-agent loop with strict anti-cheat guardrails."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from banker import BankerAgent
from engine import MachiKoroEngine
from schema import (
    ActionType,
    AuditRecord,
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
    ImmediateBankCoinsEffect,
    ImmediateExtraTurnEffect,
    LandmarkCostDiscountEffect,
    LandmarkScope,
    LandmarkTiming,
    MovingCompanyEffect,
    NoBuildBonusEffect,
    PlayerAction,
    RedistributeCoinsEvenlyEffect,
    StealFromActiveEffect,
    StealFromActiveIfLandmarksEffect,
    StealFromAllOpponentsEffect,
    StealFromOpponentsPerIconEffect,
    StealFromOpponentsPerLandmarkEffect,
    StealHalfFromRichOpponentsEffect,
    StealOnDoublesEffect,
    SwapEstablishmentEffect,
    ZeroIncomeReliefEffect,
)


class PlayerAgentProtocol(Protocol):
    name: str

    def act(
        self,
        redacted_state: dict[str, Any],
        legal_actions: list[dict[str, Any]],
        error_feedback: str | None = None,
    ) -> str:
        """Return a strict JSON string matching one PlayerAction in legal_actions."""
        ...


@dataclass(frozen=True)
class StepExecutionResult:
    player_id: int
    action: PlayerAction
    attempts: int
    used_fallback: bool
    errors: tuple[str, ...]
    audit_record: AuditRecord


class _BaseStrategicAgent:
    """Base deterministic heuristic agent that operates ONLY on redacted state dicts."""

    def __init__(self, player_id: int, name: str, card_weights: dict[str, float]) -> None:
        self.player_id = player_id
        self.name = name
        self._card_weights = card_weights

    def act(
        self,
        redacted_state: dict[str, Any],
        legal_actions: list[dict[str, Any]],
        error_feedback: str | None = None,
    ) -> str:
        chosen = self._choose_action(redacted_state, legal_actions)
        return json.dumps(chosen)

    def _choose_action(
        self, state: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        phase = state["phase"]
        me = state["players"][self.player_id]

        if phase == "ROLL_DICE":
            return self._choose_roll(me, legal_actions)

        if phase == "RESOLVE_BUSINESS_CENTER":
            return self._choose_swap(state, me, legal_actions)

        if phase == "RESOLVE_MOVING_COMPANY":
            # Mandatory: give away our lowest-value establishment
            return min(
                legal_actions,
                key=lambda a: (self._card_weights.get(a["card_id"], 1.0), a["card_id"]),
            )

        # SETUP_BUILD or BUILD
        landmark_buys = [a for a in legal_actions if a["action_type"] == "BUILD_LANDMARK"]
        if landmark_buys:
            return max(
                landmark_buys,
                key=lambda a: (self._card_weights.get(a["card_id"], 10.0), a["card_id"]),
            )

        est_buys = [a for a in legal_actions if a["action_type"] == "BUILD_ESTABLISHMENT"]
        if est_buys:
            # Prefer high-weight cards, slightly avoiding over-stacking if already holding many
            def score_est(act: dict[str, Any]) -> tuple[float, str]:
                cid = act["card_id"]
                owned = me["establishments"].get(cid, 0)
                return (self._card_weights.get(cid, 1.0) - 0.35 * owned, cid)

            best = max(est_buys, key=score_est)
            if self._card_weights.get(best["card_id"], 1.0) > 0:
                return best

        return next(
            (a for a in legal_actions if a["action_type"] == "PASS"),
            legal_actions[0],
        )

    def _choose_roll(
        self, me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        est = me["establishments"]
        high_cards = (
            est.get("furniture_factory", 0)
            + est.get("apple_orchard", 0)
            + est.get("family_restaurant", 0)
        )
        low_cards = (
            est.get("wheat_field", 0)
            + est.get("bakery", 0)
            + est.get("business_center", 0)
        )
        want_two = high_cards > low_cards or (
            "charterhouse" in me["landmarks"] and low_cards == 0
        )
        target = "ROLL_2_DICE" if want_two else "ROLL_1_DIE"
        return next(
            (a for a in legal_actions if a["action_type"] == target),
            legal_actions[0],
        )

    def _choose_swap(
        self, state: dict[str, Any], me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        swaps = [a for a in legal_actions if a["action_type"] == "SWAP_ESTABLISHMENT"]
        if not swaps:
            return legal_actions[0]

        best_swap = max(
            swaps,
            key=lambda a: (
                self._card_weights.get(a["take_card_id"], 1.0)
                - self._card_weights.get(a["give_card_id"], 1.0)
            ),
        )
        gain = self._card_weights.get(best_swap["take_card_id"], 1.0) - self._card_weights.get(
            best_swap["give_card_id"], 1.0
        )
        if gain > 0.2:
            return best_swap
        return next((a for a in legal_actions if a["action_type"] == "PASS"), swaps[0])


class LandmarkRusherAgent(_BaseStrategicAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(
            player_id=player_id,
            name=f"P{player_id}-LandmarkRusher",
            card_weights={
                "moving_company": 25.0,
                "charterhouse": 24.0,
                "radio_tower": 22.0,
                "amusement_park": 21.0,
                "shopping_mall": 20.0,
                "bakery": 4.0,
                "wheat_field": 3.5,
                "furniture_factory": 3.0,
                "apple_orchard": 2.8,
                "cafe": 2.0,
                "family_restaurant": 1.8,
                "business_center": 1.2,
            },
        )


class BlueEngineAgent(_BaseStrategicAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(
            player_id=player_id,
            name=f"P{player_id}-BlueEngine",
            card_weights={
                "charterhouse": 24.0,
                "radio_tower": 22.0,
                "amusement_park": 21.0,
                "moving_company": 19.0,
                "shopping_mall": 18.0,
                "apple_orchard": 5.5,
                "wheat_field": 5.0,
                "bakery": 3.0,
                "furniture_factory": 2.8,
                "cafe": 1.5,
                "family_restaurant": 1.5,
                "business_center": 2.0,
            },
        )


class RedTaxAgent(_BaseStrategicAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(
            player_id=player_id,
            name=f"P{player_id}-RedTax",
            card_weights={
                "shopping_mall": 26.0,
                "charterhouse": 23.0,
                "radio_tower": 21.0,
                "amusement_park": 20.0,
                "moving_company": 18.0,
                "cafe": 5.2,
                "family_restaurant": 5.0,
                "bakery": 3.5,
                "wheat_field": 2.8,
                "apple_orchard": 2.5,
                "furniture_factory": 2.4,
                "business_center": 2.2,
            },
        )


class GreenComboAgent(_BaseStrategicAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(
            player_id=player_id,
            name=f"P{player_id}-GreenCombo",
            card_weights={
                "shopping_mall": 26.0,
                "amusement_park": 24.0,
                "radio_tower": 22.0,
                "charterhouse": 20.0,
                "moving_company": 17.0,
                "bakery": 5.5,
                "furniture_factory": 5.2,
                "wheat_field": 3.0,
                "apple_orchard": 2.6,
                "cafe": 2.2,
                "family_restaurant": 2.0,
                "business_center": 1.8,
            },
        )


class BalancedEVAgent(_BaseStrategicAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(
            player_id=player_id,
            name=f"P{player_id}-BalancedEV",
            card_weights={
                "radio_tower": 24.0,
                "charterhouse": 23.0,
                "shopping_mall": 22.0,
                "amusement_park": 21.0,
                "moving_company": 19.0,
                "bakery": 4.4,
                "wheat_field": 4.0,
                "furniture_factory": 4.0,
                "apple_orchard": 3.8,
                "cafe": 3.2,
                "family_restaurant": 3.0,
                "business_center": 2.6,
            },
        )


class RandomBotAgent:
    """Seeded random bot that returns strict JSON matching one legal action."""

    def __init__(self, player_id: int, seed: int = 0) -> None:
        self.player_id = player_id
        self.name = f"P{player_id}-RandomBot"
        self._rng = random.Random(seed)

    def act(
        self,
        redacted_state: dict[str, Any],
        legal_actions: list[dict[str, Any]],
        error_feedback: str | None = None,
    ) -> str:
        # Bias slightly away from PASS during BUILD/SETUP if purchases exist so games finish briskly,
        # while still sampling uniformly across all legal choices in the distribution.
        choice = self._rng.choice(legal_actions)
        return json.dumps(choice)


def create_default_five_agents() -> list[PlayerAgentProtocol]:
    """Instantiate the 5 heterogeneous strategic Player Agents."""
    return [
        LandmarkRusherAgent(0),
        BlueEngineAgent(1),
        RedTaxAgent(2),
        GreenComboAgent(3),
        BalancedEVAgent(4),
    ]


# ---------------------------------------------------------------------------
# Full 106-Card PvE Persona Bots (Seats 1-4)
# ---------------------------------------------------------------------------

_CARDS_JSON_PATH = Path(__file__).resolve().parent / "cards.json"
_CACHED_FULL_REGISTRY: CardRegistry | None = None


def _get_full_registry() -> CardRegistry:
    """Load and cache the full 106-card registry once for deterministic bot evaluation."""
    global _CACHED_FULL_REGISTRY
    if _CACHED_FULL_REGISTRY is None:
        _CACHED_FULL_REGISTRY = CardRegistry.from_json(_CARDS_JSON_PATH)
    return _CACHED_FULL_REGISTRY


def _pve_active_ongoing_landmarks(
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


def _pve_icon_bonus(
    players: list[dict[str, Any]], owner_id: int, icon: IconType, registry: CardRegistry
) -> int:
    bonus = 0
    for lm in _pve_active_ongoing_landmarks(players, owner_id, registry):
        if isinstance(lm.effect, IconIncomeBonusEffect) and icon in lm.effect.target_icons:
            bonus += lm.effect.bonus_coins
    return bonus


def _pve_count_icons(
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


def _pve_count_landmarks(
    players: list[dict[str, Any]], owner_id: int, count_scope: str
) -> int:
    if count_scope == "all_players":
        return sum(len(p["landmarks"]) for p in players)
    return len(players[owner_id]["landmarks"])


def _pve_simulate_roll_outcome(
    state: dict[str, Any],
    active_id: int,
    total: int,
    is_doubles: bool,
    dice_count: int,
    registry: CardRegistry,
) -> float:
    """Exact net coin + utility value for one roll outcome matching engine.py."""
    players = state["players"]
    num_players = len(players)
    coins = [int(p["coins"]) for p in players]
    initial_active_coins = coins[active_id]
    received_this_roll = 0
    utility = 0.0

    ccw_opponents = [(active_id - offset) % num_players for offset in range(1, num_players)]

    # 1. Red establishments (opponents' turns, counter-clockwise)
    for opp_id in ccw_opponents:
        for cid, count in players[opp_id]["establishments"].items():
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
            per_copy = base + _pve_icon_bonus(players, opp_id, card.icon, registry)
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
                base = eff.coins_per_icon * _pve_count_icons(
                    players, pid, eff.target_icons, eff.count_scope, registry
                )
            elif isinstance(eff, BankIncomePerLandmarkEffect):
                base = eff.coins_per_landmark * _pve_count_landmarks(
                    players, pid, eff.count_scope
                )
            if base <= 0:
                continue
            per_copy = base + _pve_icon_bonus(players, pid, card.icon, registry)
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
            base = eff.coins_per_icon * _pve_count_icons(
                players, active_id, eff.target_icons, eff.count_scope, registry
            )
        elif isinstance(eff, BankIncomePerLandmarkEffect):
            base = eff.coins_per_landmark * _pve_count_landmarks(
                players, active_id, eff.count_scope
            )
        if base <= 0:
            continue
        per_copy = base + _pve_icon_bonus(players, active_id, card.icon, registry)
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
    active_lms = _pve_active_ongoing_landmarks(players, active_id, registry)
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


def _pve_compute_exact_roll_ev(
    state: dict[str, Any], player_id: int, registry: CardRegistry
) -> tuple[float, float]:
    """Compute exact expected (1-die EV, 2-dice EV) from the current table state."""
    ev_1 = sum(
        _pve_simulate_roll_outcome(state, player_id, d, False, 1, registry)
        for d in range(1, 7)
    ) / 6.0
    ev_2 = sum(
        _pve_simulate_roll_outcome(state, player_id, d1 + d2, d1 == d2, 2, registry)
        for d1 in range(1, 7)
        for d2 in range(1, 7)
    ) / 36.0
    return ev_1, ev_2


_TWO_DIE_PROB: dict[int, float] = {
    2: 1 / 36,
    3: 2 / 36,
    4: 3 / 36,
    5: 4 / 36,
    6: 5 / 36,
    7: 6 / 36,
    8: 5 / 36,
    9: 4 / 36,
    10: 3 / 36,
    11: 2 / 36,
    12: 1 / 36,
}


def _pve_est_expected_turn_value(
    card_id: str,
    owner_state: dict[str, Any],
    state: dict[str, Any],
    registry: CardRegistry,
) -> float:
    """Estimate per-round expected coin value of owning one copy of card_id."""
    card = registry.get(card_id)
    players = state["players"]
    owner_id = owner_state["player_id"]
    num_players = len(players)
    opponents = [p for p in players if p["player_id"] != owner_id]
    icon_bonus = _pve_icon_bonus(players, owner_id, card.icon, registry)

    # Approximate probability that an opponent rolls 1 die vs 2 dice
    def _roll_hit_prob(nums: tuple[int, ...], for_owner_only: bool) -> float:
        p_sum = 0.0
        if for_owner_only:
            ev1, ev2 = _pve_compute_exact_roll_ev(state, owner_id, registry)
            use_two = ev2 > ev1
            for n in nums:
                p_sum += _TWO_DIE_PROB.get(n, 0.0) if use_two else (1 / 6 if 1 <= n <= 6 else 0.0)
            return p_sum
        # Opponent turns: Blue activates on all turns, Red activates on opponent turns
        for p in players:
            if p["player_id"] == owner_id and card.category == CardCategory.RED:
                continue
            high_cnt = sum(
                qty for cid, qty in p["establishments"].items()
                if qty > 0 and max(registry.get(cid).activation_numbers) >= 7
            )
            low_cnt = sum(
                qty for cid, qty in p["establishments"].items()
                if qty > 0 and max(registry.get(cid).activation_numbers) <= 6
            )
            use_two = high_cnt > low_cnt
            for n in nums:
                p_sum += _TWO_DIE_PROB.get(n, 0.0) if use_two else (1 / 6 if 1 <= n <= 6 else 0.0)
        return p_sum

    eff = card.effect
    if card.category == CardCategory.BLUE:
        if isinstance(eff, BankIncomeEffect):
            payout = eff.coins + icon_bonus
        elif isinstance(eff, BankIncomePerIconEffect):
            icons = _pve_count_icons(players, owner_id, eff.target_icons, eff.count_scope, registry)
            payout = eff.coins_per_icon * icons + (icon_bonus if icons > 0 else 0)
        else:
            payout = 1
        return payout * _roll_hit_prob(card.activation_numbers, for_owner_only=False)

    if card.category == CardCategory.GREEN:
        if isinstance(eff, BankIncomeEffect):
            payout = eff.coins + icon_bonus
        elif isinstance(eff, BankIncomePerIconEffect):
            icons = _pve_count_icons(players, owner_id, eff.target_icons, eff.count_scope, registry)
            payout = eff.coins_per_icon * icons + (icon_bonus if icons > 0 else 0)
        else:
            payout = 1
        return payout * _roll_hit_prob(card.activation_numbers, for_owner_only=True)

    if card.category == CardCategory.RED:
        base = eff.coins if isinstance(eff, StealFromActiveEffect) else 2
        payout = base + icon_bonus
        # Red is capped by opponents' typical liquidity (~0.85 realization)
        return payout * 0.85 * _roll_hit_prob(card.activation_numbers, for_owner_only=False)

    if card.category == CardCategory.PURPLE:
        prob = _roll_hit_prob(card.activation_numbers, for_owner_only=True)
        if isinstance(eff, StealFromAllOpponentsEffect):
            steal_sum = sum(min(p["coins"], eff.coins) for p in opponents)
            return max(steal_sum, 4.0) * prob
        if isinstance(eff, StealHalfFromRichOpponentsEffect):
            steal_sum = sum(
                p["coins"] // 2 for p in opponents if p["coins"] > eff.min_coins_exclusive
            )
            return max(float(steal_sum), 3.0) * prob
        if isinstance(eff, SwapEstablishmentEffect):
            return 2.5 * prob
    return 0.5


class _BasePvEPersona:
    """Base heuristic persona bot for the full 106-card Machi Koro 2 deck."""

    def __init__(
        self,
        player_id: int,
        name: str,
        role_label: str,
        base_weights: dict[str, float],
    ) -> None:
        self.player_id = player_id
        self.name = name
        self.role_label = role_label
        self._base_weights = base_weights

    def act(
        self,
        redacted_state: dict[str, Any],
        legal_actions: list[dict[str, Any]],
        error_feedback: str | None = None,
    ) -> str:
        chosen = self._choose_action(redacted_state, legal_actions)
        return json.dumps(chosen)

    def _card_value(self, card_id: str, state: dict[str, Any]) -> float:
        return self._base_weights.get(card_id, 2.0)

    def _opponent_card_value(
        self, card_id: str, opp: dict[str, Any], state: dict[str, Any]
    ) -> float:
        reg = _get_full_registry()
        return _pve_est_expected_turn_value(card_id, opp, state, reg)

    def _prefer_two_dice_tiebreak(self, state: dict[str, Any], me: dict[str, Any]) -> bool:
        return True

    def _choose_action(
        self, state: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        phase = state["phase"]
        me = state["players"][self.player_id]

        if phase == "ROLL_DICE":
            return self._choose_roll(state, me, legal_actions)
        if phase == "RESOLVE_BUSINESS_CENTER":
            return self._choose_swap(state, me, legal_actions)
        if phase == "RESOLVE_MOVING_COMPANY":
            return self._choose_give(state, me, legal_actions)
        return self._choose_build(state, me, legal_actions)

    def _choose_roll(
        self, state: dict[str, Any], me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        reg = _get_full_registry()
        ev1, ev2 = _pve_compute_exact_roll_ev(state, self.player_id, reg)
        if abs(ev2 - ev1) > 0.10:
            want_two = ev2 > ev1
        else:
            want_two = self._prefer_two_dice_tiebreak(state, me)
        target = "ROLL_2_DICE" if want_two else "ROLL_1_DIE"
        return next(
            (a for a in legal_actions if a["action_type"] == target),
            legal_actions[0],
        )

    def _choose_swap(
        self, state: dict[str, Any], me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        swaps = [a for a in legal_actions if a["action_type"] == "SWAP_ESTABLISHMENT"]
        if not swaps:
            return legal_actions[0]

        targetable_ids = {a["target_player_id"] for a in swaps}
        target_opps = [p for p in state["players"] if p["player_id"] in targetable_ids]
        best_rank = max((len(p["landmarks"]), p["coins"]) for p in target_opps)
        leader_ids = {
            p["player_id"]
            for p in target_opps
            if (len(p["landmarks"]), p["coins"]) == best_rank
        }

        def swap_score(a: dict[str, Any]) -> tuple[float, str, str]:
            tid = a["target_player_id"]
            target_p = state["players"][tid]
            my_gain = self._card_value(a["take_card_id"], state) - self._card_value(
                a["give_card_id"], state
            )
            opp_disruption = self._opponent_card_value(
                a["take_card_id"], target_p, state
            ) - self._opponent_card_value(a["give_card_id"], target_p, state)
            return (my_gain + 0.85 * opp_disruption, a["take_card_id"], a["give_card_id"])

        leader_swaps = [a for a in swaps if a["target_player_id"] in leader_ids]
        if leader_swaps:
            best_leader = max(leader_swaps, key=swap_score)
            if swap_score(best_leader)[0] > 0.1:
                return best_leader

        pass_act = next((a for a in legal_actions if a["action_type"] == "PASS"), None)
        if pass_act is not None:
            return pass_act
        return max(leader_swaps or swaps, key=swap_score)

    def _choose_give(
        self, state: dict[str, Any], me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        num_players = len(state["players"])
        right_neighbor = state["players"][(self.player_id - 1) % num_players]
        reg = _get_full_registry()

        def give_penalty(a: dict[str, Any]) -> tuple[float, str]:
            cid = a["card_id"]
            my_val = self._card_value(cid, state)
            neighbor_val = _pve_est_expected_turn_value(cid, right_neighbor, state, reg)
            return (my_val + 0.5 * neighbor_val, cid)

        return min(legal_actions, key=give_penalty)

    def _landmark_build_cost(
        self, card_id: str, state: dict[str, Any], me: dict[str, Any], reg: CardRegistry
    ) -> int:
        card = reg.get(card_id)
        assert card.landmark_costs is not None
        built_idx = len(me["landmarks"])
        base_cost = card.landmark_costs[built_idx]
        discount = 0
        for lm_card in _pve_active_ongoing_landmarks(state["players"], self.player_id, reg):
            if isinstance(lm_card.effect, LandmarkCostDiscountEffect):
                targets = lm_card.effect.target_card_ids
                if targets is None or card_id in targets:
                    discount += lm_card.effect.discount_coins
        return max(0, base_cost - discount)

    def _landmark_value(
        self, card_id: str, state: dict[str, Any], me: dict[str, Any], reg: CardRegistry
    ) -> float:
        base = self._base_weights.get(card_id, 20.0)
        card = reg.get(card_id)
        eff = card.effect
        players = state["players"]
        opponents = [p for p in players if p["player_id"] != self.player_id]
        cost = self._landmark_build_cost(card_id, state, me, reg)
        est = me["establishments"]

        if isinstance(eff, ImmediateExtraTurnEffect):
            return base + 4.0

        if card_id == "loan_office":
            return base + 8.0

        if isinstance(eff, RedistributeCoinsEvenlyEffect):
            rem_self = max(0, me["coins"] - cost)
            total_after = sum(p["coins"] for p in opponents) + rem_self
            target = (total_after + len(players) - 1) // len(players)
            self_delta = target - rem_self
            leader_drain = sum(
                max(0, p["coins"] - target) for p in opponents if len(p["landmarks"]) >= 1
            )
            leader_gift = sum(
                max(0, target - p["coins"]) for p in opponents if len(p["landmarks"]) >= 2
            )
            score = base + 2.5 * self_delta + 1.5 * leader_drain - 2.0 * leader_gift
            if self_delta < -2 and leader_drain < 4:
                score -= 25.0
            return score

        if isinstance(
            eff,
            (
                StealFromAllOpponentsEffect,
                StealFromOpponentsPerIconEffect,
                StealFromOpponentsPerLandmarkEffect,
                StealHalfFromRichOpponentsEffect,
            ),
        ):
            stolen_total = 0.0
            leader_stolen = 0.0
            for opp in opponents:
                if isinstance(eff, StealFromAllOpponentsEffect):
                    owed = eff.coins
                elif isinstance(eff, StealFromOpponentsPerIconEffect):
                    owed = eff.coins_per_icon * sum(
                        qty for cid, qty in opp["establishments"].items()
                        if qty > 0 and reg.get(cid).icon in eff.target_icons
                    )
                elif isinstance(eff, StealFromOpponentsPerLandmarkEffect):
                    owed = eff.coins_per_landmark * len(opp["landmarks"])
                else:
                    owed = opp["coins"] // 2 if opp["coins"] > eff.min_coins_exclusive else 0
                actual = float(min(opp["coins"], owed))
                stolen_total += actual
                if len(opp["landmarks"]) >= 1:
                    leader_stolen += actual * (1.0 + 0.5 * len(opp["landmarks"]))
            return base + 1.4 * stolen_total + 0.8 * leader_stolen

        if isinstance(eff, IconIncomeBonusEffect):
            matching_est = sum(
                qty for cid, qty in est.items()
                if qty > 0 and reg.get(cid).icon in eff.target_icons
            )
            return base + 2.5 * matching_est

        if isinstance(eff, NoBuildBonusEffect):
            return base + (3.5 if sum(est.values()) >= 4 else 0.0)

        if card_id == "observatory":
            lp_available = "launch_pad" in state["market_landmarks"] or state["deck_counts"].get("landmarks", 0) > 0
            return base + (4.0 if lp_available else -2.0)

        if isinstance(eff, LandmarkCostDiscountEffect):
            return base + 3.0

        return base

    def _should_save_for_landmark(
        self,
        state: dict[str, Any],
        me: dict[str, Any],
        est_buys: list[dict[str, Any]],
        reg: CardRegistry,
    ) -> bool:
        if state["phase"] != "BUILD":
            return False
        total_est = sum(me["establishments"].values())
        coins = me["coins"]
        active_lms = _pve_active_ongoing_landmarks(state["players"], self.player_id, reg)
        airport_active = any(isinstance(lm.effect, NoBuildBonusEffect) for lm in active_lms)

        if airport_active and total_est >= 4:
            cheapest_est = min((reg.get(a["card_id"]).cost or 99) for a in est_buys) if est_buys else 99
            if total_est >= 5 or cheapest_est > 2:
                return True

        if len(me["landmarks"]) >= 2 and coins >= 12:
            return True

        market_lms = list(state["market_landmarks"].keys())
        non_lp_costs = [
            self._landmark_build_cost(cid, state, me, reg)
            for cid in market_lms
            if cid != "launch_pad"
        ]
        if non_lp_costs and coins >= 9:
            cheapest_lm = min(non_lp_costs)
            if cheapest_lm - coins <= 5:
                return True

        return False

    def _establishment_score(
        self, card_id: str, state: dict[str, Any], me: dict[str, Any]
    ) -> float:
        owned = me["establishments"].get(card_id, 0)
        return self._card_value(card_id, state) - 0.35 * owned

    def _choose_build(
        self, state: dict[str, Any], me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        reg = _get_full_registry()
        landmark_buys = [a for a in legal_actions if a["action_type"] == "BUILD_LANDMARK"]

        # 1. Instant Win: always build a winning 3rd landmark or Launch Pad immediately
        winning_buys = [
            a for a in landmark_buys
            if len(me["landmarks"]) >= 2 or a["card_id"] == "launch_pad"
        ]
        if winning_buys:
            return max(
                winning_buys,
                key=lambda a: (self._landmark_value(a["card_id"], state, me, reg), a["card_id"]),
            )

        # 2. Legal landmarks: convert whenever worthwhile or anti-hoard threshold reached
        if landmark_buys:
            opponents_near_win = any(
                len(p["landmarks"]) >= 2
                for p in state["players"]
                if p["player_id"] != self.player_id
            )
            scored_lms = [
                (self._landmark_value(a["card_id"], state, me, reg), a["card_id"], a)
                for a in landmark_buys
            ]
            best_val, _, best_lm_act = max(scored_lms, key=lambda x: (x[0], x[1]))
            if me["coins"] >= 14 or opponents_near_win or best_val > 0:
                return best_lm_act

        est_buys = [a for a in legal_actions if a["action_type"] == "BUILD_ESTABLISHMENT"]

        # 3. Smart saving for upcoming landmark / Airport bonus
        if self._should_save_for_landmark(state, me, est_buys, reg):
            pass_act = next((a for a in legal_actions if a["action_type"] == "PASS"), None)
            if pass_act is not None:
                return pass_act

        # 4. Buy best establishment
        if est_buys:
            return max(
                est_buys,
                key=lambda a: (self._establishment_score(a["card_id"], state, me), a["card_id"]),
            )

        return next(
            (a for a in legal_actions if a["action_type"] == "PASS"),
            legal_actions[0],
        )


class TaxCollectorPersona(_BasePvEPersona):
    """Seat 1: Prioritizes Red restaurants, Soda Bottling Plant, and Purple steals."""

    def __init__(self, player_id: int = 1) -> None:
        super().__init__(
            player_id=player_id,
            name="Tax Collector",
            role_label="Red Restaurants & Purple Steals",
            base_weights={
                "launch_pad": 60.0,
                "soda_bottling_plant": 38.0,
                "exhibit_hall": 33.0,
                "museum": 32.0,
                "french_restaurant": 31.0,
                "tv_station": 30.0,
                "amusement_park": 25.0,
                "radio_tower": 24.0,
                "temple": 23.0,
                "charterhouse": 21.0,
                "shopping_mall": 20.0,
                "publisher": 20.0,
                "airport": 19.0,
                "cafe": 8.2,
                "sushi_bar": 7.9,
                "hamburger_stand": 7.7,
                "family_restaurant": 7.5,
                "stadium": 7.4,
                "shopping_district": 7.2,
                "food_warehouse": 5.6,
                "business_center": 5.0,
                "bakery": 4.0,
                "convenience_store": 3.8,
                "wheat_field": 3.6,
                "corn_field": 3.4,
                "apple_orchard": 3.2,
            },
        )

    def _card_value(self, card_id: str, state: dict[str, Any]) -> float:
        base = super()._card_value(card_id, state)
        me = state["players"][self.player_id]
        est = me["establishments"]
        reg = _get_full_registry()
        if card_id == "food_warehouse":
            cups = sum(
                qty for cid, qty in est.items()
                if qty > 0 and reg.get(cid).icon == IconType.CUP
            )
            base += 1.8 * cups
        elif reg.get(card_id).icon == IconType.CUP and est.get("food_warehouse", 0) > 0:
            base += 1.6 * est["food_warehouse"]
        return base

    def _prefer_two_dice_tiebreak(self, state: dict[str, Any], me: dict[str, Any]) -> bool:
        est = me["establishments"]
        return (est.get("stadium", 0) + est.get("shopping_district", 0) + est.get("food_warehouse", 0)) > 0


class ComboMultiplierPersona(_BasePvEPersona):
    """Seat 2: Stacks matching category icons and Green Combo cards."""

    _COMBO_FEEDERS: dict[str, tuple[str, ...]] = {
        "flower_shop": ("flower_garden",),
        "winery": ("vineyard", "apple_orchard"),
        "furniture_factory": ("forest", "mine"),
        "food_warehouse": ("sushi_bar", "cafe", "hamburger_stand", "family_restaurant"),
    }

    def __init__(self, player_id: int = 2) -> None:
        super().__init__(
            player_id=player_id,
            name="Combo Multiplier",
            role_label="Icon Stacking & Green Combos",
            base_weights={
                "launch_pad": 60.0,
                "farmers_market": 32.0,
                "forge": 31.0,
                "shopping_mall": 29.0,
                "radio_tower": 25.0,
                "amusement_park": 24.0,
                "charterhouse": 22.0,
                "airport": 20.0,
                "flower_garden": 6.4,
                "flower_shop": 6.2,
                "vineyard": 6.1,
                "apple_orchard": 6.2,
                "winery": 5.9,
                "forest": 5.8,
                "mine": 6.0,
                "furniture_factory": 5.9,
                "food_warehouse": 5.3,
                "wheat_field": 4.8,
                "corn_field": 4.9,
                "convenience_store": 4.4,
                "bakery": 4.2,
            },
        )

    def _card_value(self, card_id: str, state: dict[str, Any]) -> float:
        base = super()._card_value(card_id, state)
        est = state["players"][self.player_id]["establishments"]
        if card_id in self._COMBO_FEEDERS:
            feeder_count = sum(est.get(fid, 0) for fid in self._COMBO_FEEDERS[card_id])
            base += 2.4 * feeder_count
        for combo_id, feeders in self._COMBO_FEEDERS.items():
            if card_id in feeders and est.get(combo_id, 0) > 0:
                base += 2.6 * est[combo_id]
        return base


class LandmarkRusherPersona(_BasePvEPersona):
    """Seat 3: Builds a lean 4-card income base, then races landmarks aggressively."""

    def __init__(self, player_id: int = 3) -> None:
        super().__init__(
            player_id=player_id,
            name="Landmark Rusher",
            role_label="Aggressive Landmark Race",
            base_weights={
                "launch_pad": 65.0,
                "loan_office": 44.0,
                "observatory": 35.0,
                "radio_tower": 34.0,
                "airport": 33.0,
                "amusement_park": 31.0,
                "charterhouse": 29.0,
                "french_restaurant": 28.0,
                "publisher": 27.0,
                "tech_startup": 26.0,
                "farmers_market": 25.0,
                "shopping_mall": 25.0,
                "apple_orchard": 5.8,
                "wheat_field": 5.5,
                "vineyard": 5.4,
                "convenience_store": 5.3,
                "bakery": 5.2,
                "corn_field": 5.0,
                "flower_garden": 4.8,
                "cafe": 4.6,
                "forest": 4.4,
                "mine": 4.5,
            },
        )

    def _establishment_score(
        self, card_id: str, state: dict[str, Any], me: dict[str, Any]
    ) -> float:
        reg = _get_full_registry()
        ev = _pve_est_expected_turn_value(card_id, me, state, reg)
        cost = reg.get(card_id).cost or 1
        owned = me["establishments"].get(card_id, 0)
        return self._card_value(card_id, state) * 0.5 + 3.0 * (ev / (1.0 + 0.35 * cost)) - 0.5 * owned

    def _should_save_for_landmark(
        self,
        state: dict[str, Any],
        me: dict[str, Any],
        est_buys: list[dict[str, Any]],
        reg: CardRegistry,
    ) -> bool:
        if state["phase"] != "BUILD":
            return False
        total_est = sum(me["establishments"].values())
        if total_est >= 4 and me["coins"] >= 6:
            return True
        return super()._should_save_for_landmark(state, me, est_buys, reg)


class AdaptiveEVPersona(_BasePvEPersona):
    """Seat 4: Evaluates EV, counter-picks the market, and targets the leader on swaps."""

    def __init__(self, player_id: int = 4) -> None:
        super().__init__(
            player_id=player_id,
            name="Adaptive EV",
            role_label="Leader-Blocking & EV Counter-Picks",
            base_weights={
                "launch_pad": 60.0,
                "radio_tower": 31.0,
                "exhibit_hall": 30.0,
                "museum": 29.0,
                "park": 26.0,
                "amusement_park": 27.0,
                "charterhouse": 25.0,
                "shopping_mall": 24.0,
                "farmers_market": 24.0,
                "forge": 23.0,
                "airport": 22.0,
                "apple_orchard": 5.8,
                "corn_field": 5.6,
                "mine": 5.5,
                "business_center": 5.4,
                "convenience_store": 5.2,
                "bakery": 5.0,
                "wheat_field": 4.9,
                "vineyard": 4.9,
                "flower_garden": 4.7,
                "forest": 4.6,
                "stadium": 5.4,
                "shopping_district": 5.5,
                "cafe": 4.6,
                "sushi_bar": 4.6,
                "family_restaurant": 4.5,
                "hamburger_stand": 4.4,
            },
        )

    def _card_value(self, card_id: str, state: dict[str, Any]) -> float:
        base = super()._card_value(card_id, state)
        reg = _get_full_registry()
        card = reg.get(card_id)
        if card.category == CardCategory.LANDMARK:
            return base
        me = state["players"][self.player_id]
        ev = _pve_est_expected_turn_value(card_id, me, state, reg)
        cost = card.cost or 1
        opponents = [p for p in state["players"] if p["player_id"] != self.player_id]
        leader = max(opponents, key=lambda p: (len(p["landmarks"]), p["coins"]))
        leader_threat = 0.0
        if card.category == CardCategory.RED and (len(leader["landmarks"]) >= 1 or leader["coins"] >= 8):
            leader_threat = 0.6
        return 0.45 * base + 2.4 * (ev / (1.0 + 0.15 * cost)) + leader_threat

    def _choose_build(
        self, state: dict[str, Any], me: dict[str, Any], legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        reg = _get_full_registry()
        landmark_buys = [a for a in legal_actions if a["action_type"] == "BUILD_LANDMARK"]
        opponents_have_lm = any(
            len(p["landmarks"]) >= 1
            for p in state["players"]
            if p["player_id"] != self.player_id
        )
        if landmark_buys and (opponents_have_lm or me["coins"] >= 10):
            winning_buys = [
                a for a in landmark_buys
                if len(me["landmarks"]) >= 2 or a["card_id"] == "launch_pad"
            ]
            if winning_buys:
                return max(
                    winning_buys,
                    key=lambda a: (self._landmark_value(a["card_id"], state, me, reg), a["card_id"]),
                )
            scored = [
                (self._landmark_value(a["card_id"], state, me, reg), a["card_id"], a)
                for a in landmark_buys
            ]
            best_val, _, best_act = max(scored, key=lambda x: (x[0], x[1]))
            if best_val > 0 or me["coins"] >= 14:
                return best_act
        return super()._choose_build(state, me, legal_actions)


def create_pve_bots() -> dict[int, PlayerAgentProtocol]:
    """Instantiate the 4 PvE persona bots for seats 1-4 (human is seat 0)."""
    return {
        1: TaxCollectorPersona(1),
        2: ComboMultiplierPersona(2),
        3: LandmarkRusherPersona(3),
        4: AdaptiveEVPersona(4),
    }


class GuardrailCoordinator:
    """Orchestrates the 5 Player Agents + 1 Banker Agent with anti-cheat guardrails."""

    def __init__(
        self,
        engine: MachiKoroEngine,
        player_agents: list[PlayerAgentProtocol],
        banker_agent: BankerAgent | None = None,
        max_retries: int = 2,
    ) -> None:
        if len(player_agents) != 5:
            raise ValueError(f"Expected 5 player agents, got {len(player_agents)}.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        self.engine = engine
        self.player_agents = player_agents
        self.banker_agent = banker_agent or BankerAgent(num_players=5)
        self.max_retries = max_retries

        # Initial Banker audit covering starting setup coins
        self.banker_agent.audit_latest_transactions(
            self.engine.ledger, step_index=0, turn=self.engine.turn_number
        )

    @staticmethod
    def select_safe_fallback(legal_actions: list[PlayerAction]) -> PlayerAction:
        """Select safe fallback: ROLL_1_DIE -> PASS -> first legal action (mandatory transfer)."""
        for preferred in (ActionType.ROLL_1_DIE, ActionType.PASS):
            for action in legal_actions:
                if action.action_type == preferred:
                    return action
        return legal_actions[0]

    def step_once(self) -> StepExecutionResult:
        """Execute 1 guarded decision step + Banker audit."""
        acting_id = self.engine.acting_player
        if acting_id is None:
            raise RuntimeError("Cannot step: game is already over.")

        agent = self.player_agents[acting_id]
        redacted_dict = self.engine.get_redacted_state(acting_id).model_dump(mode="json")
        legal_actions = self.engine.get_legal_actions(acting_id)
        legal_dicts = [a.model_dump(mode="json") for a in legal_actions]

        errors: list[str] = []
        error_feedback: str | None = None
        chosen_action: PlayerAction | None = None
        attempts = 0

        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            raw_output = agent.act(
                copy.deepcopy(redacted_dict),
                copy.deepcopy(legal_dicts),
                error_feedback=error_feedback,
            )
            parsed, err = self._validate_raw_response(raw_output, legal_actions)
            if parsed is not None:
                chosen_action = parsed
                break
            assert err is not None
            errors.append(err)
            error_feedback = err

        used_fallback = False
        if chosen_action is None:
            used_fallback = True
            chosen_action = self.select_safe_fallback(legal_actions)
            self.engine.event_log.append(
                turn=self.engine.turn_number,
                event_type="guardrail_violation",
                payload={
                    "player_id": acting_id,
                    "agent_name": getattr(agent, "name", f"player_{acting_id}"),
                    "phase": self.engine.phase.value,
                    "attempts": attempts,
                    "errors": list(errors),
                    "fallback_action": chosen_action.model_dump(mode="json"),
                },
            )

        self.engine.step(chosen_action, player_id=acting_id)
        audit = self.banker_agent.audit_latest_transactions(
            self.engine.ledger,
            step_index=self.engine.step_count,
            turn=self.engine.turn_number,
        )
        self.engine.event_log.append(
            turn=self.engine.turn_number,
            event_type="banker_audit",
            payload=audit.model_dump(mode="json"),
        )

        return StepExecutionResult(
            player_id=acting_id,
            action=chosen_action,
            attempts=attempts,
            used_fallback=used_fallback,
            errors=tuple(errors),
            audit_record=audit,
        )

    def run_match(self, max_steps: int = 10000) -> list[StepExecutionResult]:
        """Run the match to GAME_OVER and return all guarded step records."""
        history: list[StepExecutionResult] = []
        while not self.engine.is_game_over:
            if len(history) >= max_steps:
                raise RuntimeError(
                    f"Match exceeded max_steps={max_steps} at turn {self.engine.turn_number}."
                )
            history.append(self.step_once())
        return history

    @staticmethod
    def _validate_raw_response(
        raw_output: str, legal_actions: list[PlayerAction]
    ) -> tuple[PlayerAction | None, str | None]:
        if not isinstance(raw_output, str):
            return None, f"TypeError: agent output must be a JSON string, got {type(raw_output).__name__}."
        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            return None, f"JSONDecodeError: {exc.msg} at pos {exc.pos}."

        if not isinstance(payload, dict):
            return None, f"SchemaError: JSON root must be an object, got {type(payload).__name__}."

        try:
            action = PlayerAction.model_validate_json(raw_output)
        except ValidationError as exc:
            return None, f"PydanticValidationError: {exc.errors()}"

        if action not in legal_actions:
            legal_preview = [a.model_dump(mode="json") for a in legal_actions[:8]]
            return (
                None,
                f"LegalActionMembershipError: action {action.model_dump(mode='json')} is not legal. "
                f"Sample legal actions: {legal_preview}",
            )

        return action, None


def run_verified_match(
    registry: CardRegistry,
    seed: int = 42,
    player_agents: list[PlayerAgentProtocol] | None = None,
    max_steps: int = 5000,
) -> tuple[MachiKoroEngine, BankerAgent, list[StepExecutionResult]]:
    """Convenience helper to run a full 5-Player + 1-Banker verified match."""
    engine = MachiKoroEngine(registry=registry, seed=seed, num_players=5)
    agents = player_agents or create_default_five_agents()
    banker = BankerAgent(num_players=5)
    coordinator = GuardrailCoordinator(engine=engine, player_agents=agents, banker_agent=banker)
    results = coordinator.run_match(max_steps=max_steps)
    return engine, banker, results
