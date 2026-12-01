"""Pydantic schemas, card registry, and deck-count validator for Machi Koro 2."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, model_validator


class DeckType(str, Enum):
    EST_1_6 = "est_1_6"
    EST_7_12 = "est_7_12"
    LANDMARKS = "landmarks"


class CardCategory(str, Enum):
    BLUE = "blue"
    GREEN = "green"
    RED = "red"
    PURPLE = "purple"
    LANDMARK = "landmark"


class IconType(str, Enum):
    WHEAT = "wheat"
    GEAR = "gear"
    BREAD = "bread"
    CUP = "cup"
    FLOWER = "flower"
    FRUIT = "fruit"
    COMBO = "combo"
    MAJOR = "major"
    LANDMARK = "landmark"


class LandmarkTiming(str, Enum):
    IMMEDIATE = "immediate"
    ONGOING = "ongoing"


class LandmarkScope(str, Enum):
    BUILDER_ONLY = "builder_only"
    ALL_PLAYERS = "all_players"


class TurnPhase(str, Enum):
    SETUP_BUILD = "SETUP_BUILD"
    ROLL_DICE = "ROLL_DICE"
    RESOLVE_BUSINESS_CENTER = "RESOLVE_BUSINESS_CENTER"
    RESOLVE_MOVING_COMPANY = "RESOLVE_MOVING_COMPANY"
    BUILD = "BUILD"
    GAME_OVER = "GAME_OVER"


class ActionType(str, Enum):
    ROLL_1_DIE = "ROLL_1_DIE"
    ROLL_2_DICE = "ROLL_2_DICE"
    PASS = "PASS"
    BUILD_ESTABLISHMENT = "BUILD_ESTABLISHMENT"
    BUILD_LANDMARK = "BUILD_LANDMARK"
    SWAP_ESTABLISHMENT = "SWAP_ESTABLISHMENT"
    GIVE_ESTABLISHMENT = "GIVE_ESTABLISHMENT"


# ---------------------------------------------------------------------------
# Card Effect Discriminated Union
# ---------------------------------------------------------------------------


class _StrictEffectBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BankIncomeEffect(_StrictEffectBase):
    type: Literal["bank_income"] = "bank_income"
    coins: int = Field(ge=0)


class BankIncomePerIconEffect(_StrictEffectBase):
    type: Literal["bank_income_per_icon"] = "bank_income_per_icon"
    coins_per_icon: int = Field(ge=0)
    target_icons: tuple[IconType, ...] = Field(min_length=1)
    count_scope: Literal["self", "all_players"] = "self"


class BankIncomePerLandmarkEffect(_StrictEffectBase):
    type: Literal["bank_income_per_landmark"] = "bank_income_per_landmark"
    coins_per_landmark: int = Field(ge=0)
    count_scope: Literal["self", "all_players"] = "self"


class StealFromActiveEffect(_StrictEffectBase):
    type: Literal["steal_from_active"] = "steal_from_active"
    coins: int = Field(ge=0)


class StealFromActiveIfLandmarksEffect(_StrictEffectBase):
    type: Literal["steal_from_active_if_landmarks"] = "steal_from_active_if_landmarks"
    coins: int = Field(ge=0)
    min_landmarks: int = Field(default=1, ge=1)


class StealFromAllOpponentsEffect(_StrictEffectBase):
    type: Literal["steal_from_all_opponents"] = "steal_from_all_opponents"
    coins: int = Field(ge=0)


class StealHalfFromRichOpponentsEffect(_StrictEffectBase):
    type: Literal["steal_half_from_rich_opponents"] = "steal_half_from_rich_opponents"
    min_coins_exclusive: int = Field(default=10, ge=0)


class SwapEstablishmentEffect(_StrictEffectBase):
    type: Literal["swap_establishment"] = "swap_establishment"
    optional: bool = True
    allow_self: bool = True


class ExtraTurnOnDoublesEffect(_StrictEffectBase):
    type: Literal["extra_turn_on_doubles"] = "extra_turn_on_doubles"


class ImmediateExtraTurnEffect(_StrictEffectBase):
    type: Literal["immediate_extra_turn"] = "immediate_extra_turn"


class ZeroIncomeReliefEffect(_StrictEffectBase):
    type: Literal["zero_income_relief"] = "zero_income_relief"
    coins: int = Field(default=3, ge=1)
    requires_dice_count: int | None = Field(default=2, ge=1, le=2)


class IconIncomeBonusEffect(_StrictEffectBase):
    type: Literal["icon_income_bonus"] = "icon_income_bonus"
    bonus_coins: int = Field(default=1, ge=1)
    target_icons: tuple[IconType, ...] = Field(min_length=1)


class MovingCompanyEffect(_StrictEffectBase):
    type: Literal["moving_company"] = "moving_company"
    trigger: Literal["doubles"] = "doubles"
    bonus_coins: int = Field(default=0, ge=0)


class ImmediateBankCoinsEffect(_StrictEffectBase):
    type: Literal["immediate_bank_coins"] = "immediate_bank_coins"
    coins: int = Field(ge=0)


class RedistributeCoinsEvenlyEffect(_StrictEffectBase):
    type: Literal["redistribute_coins_evenly"] = "redistribute_coins_evenly"


class StealFromOpponentsPerIconEffect(_StrictEffectBase):
    type: Literal["steal_from_opponents_per_icon"] = "steal_from_opponents_per_icon"
    coins_per_icon: int = Field(ge=1)
    target_icons: tuple[IconType, ...] = Field(min_length=1)


class NoBuildBonusEffect(_StrictEffectBase):
    type: Literal["no_build_bonus"] = "no_build_bonus"
    coins: int = Field(default=5, ge=1)


class StealOnDoublesEffect(_StrictEffectBase):
    type: Literal["steal_on_doubles"] = "steal_on_doubles"
    coins: int = Field(default=2, ge=1)


class LandmarkCostDiscountEffect(_StrictEffectBase):
    type: Literal["landmark_cost_discount"] = "landmark_cost_discount"
    discount_coins: int = Field(ge=1)
    target_card_ids: tuple[str, ...] | None = None


class StealFromOpponentsPerLandmarkEffect(_StrictEffectBase):
    type: Literal["steal_from_opponents_per_landmark"] = "steal_from_opponents_per_landmark"
    coins_per_landmark: int = Field(ge=1)


class BankCoinsOnRollTotalEffect(_StrictEffectBase):
    type: Literal["bank_coins_on_roll_total"] = "bank_coins_on_roll_total"
    target_total: int = Field(ge=1, le=12)
    coins: int = Field(ge=1)


class InstantWinEffect(_StrictEffectBase):
    type: Literal["instant_win"] = "instant_win"


CardEffect = Annotated[
    BankIncomeEffect
    | BankIncomePerIconEffect
    | BankIncomePerLandmarkEffect
    | StealFromActiveEffect
    | StealFromActiveIfLandmarksEffect
    | StealFromAllOpponentsEffect
    | StealHalfFromRichOpponentsEffect
    | SwapEstablishmentEffect
    | ExtraTurnOnDoublesEffect
    | ImmediateExtraTurnEffect
    | ZeroIncomeReliefEffect
    | IconIncomeBonusEffect
    | MovingCompanyEffect
    | ImmediateBankCoinsEffect
    | RedistributeCoinsEvenlyEffect
    | StealFromOpponentsPerIconEffect
    | NoBuildBonusEffect
    | StealOnDoublesEffect
    | LandmarkCostDiscountEffect
    | StealFromOpponentsPerLandmarkEffect
    | BankCoinsOnRollTotalEffect
    | InstantWinEffect,
    Discriminator("type"),
]


# ---------------------------------------------------------------------------
# Card Definition & Action Schemas
# ---------------------------------------------------------------------------


class CardDef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    card_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    deck: DeckType
    category: CardCategory
    icon: IconType
    quantity: int = Field(ge=1)
    cost: int | None = None
    activation_numbers: tuple[int, ...] = ()
    landmark_costs: tuple[int, int, int] | None = None
    timing: LandmarkTiming | None = None
    scope: LandmarkScope | None = None
    build_condition: Literal["only_player_without_landmarks"] | None = None
    effect: CardEffect

    @model_validator(mode="after")
    def _validate_card_invariants(self) -> CardDef:
        if self.category == CardCategory.LANDMARK:
            if self.deck != DeckType.LANDMARKS:
                raise ValueError("Landmark cards must belong to deck='landmarks'.")
            if self.cost is not None:
                raise ValueError("Landmark cards must have cost=None (use landmark_costs).")
            if self.activation_numbers != ():
                raise ValueError("Landmark cards must have empty activation_numbers.")
            if self.landmark_costs is None:
                raise ValueError("Landmark cards must define landmark_costs=(c1, c2, c3).")
            if any(c < 0 for c in self.landmark_costs):
                raise ValueError("All landmark_costs must be >= 0.")
            if self.timing is None:
                raise ValueError("Landmark cards must define timing ('immediate' or 'ongoing').")
            if self.scope is None:
                raise ValueError("Landmark cards must define scope ('builder_only' or 'all_players').")
        else:
            if self.deck not in (DeckType.EST_1_6, DeckType.EST_7_12):
                raise ValueError("Establishments must belong to 'est_1_6' or 'est_7_12'.")
            if self.cost is None or self.cost < 0:
                raise ValueError("Establishments must have cost >= 0.")
            if len(self.activation_numbers) < 1:
                raise ValueError("Establishments must have at least one activation number.")
            if self.landmark_costs is not None:
                raise ValueError("Establishments cannot define landmark_costs.")
            if self.timing is not None or self.scope is not None or self.build_condition is not None:
                raise ValueError("Establishments cannot define landmark timing, scope, or build_condition.")
            if self.deck == DeckType.EST_1_6 and any(n not in range(1, 7) for n in self.activation_numbers):
                raise ValueError("est_1_6 cards must only have activation_numbers in 1..6.")
            if self.deck == DeckType.EST_7_12 and any(n not in range(7, 13) for n in self.activation_numbers):
                raise ValueError("est_7_12 cards must only have activation_numbers in 7..12.")
        return self


class PlayerAction(BaseModel):
    """Strict canonical player action validated against legal_actions."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    action_type: ActionType
    card_id: str | None = None
    give_card_id: str | None = None
    target_player_id: int | None = None
    take_card_id: str | None = None

    @model_validator(mode="after")
    def _validate_canonical_fields(self) -> PlayerAction:
        no_arg_types = {ActionType.ROLL_1_DIE, ActionType.ROLL_2_DICE, ActionType.PASS}
        single_card_types = {
            ActionType.BUILD_ESTABLISHMENT,
            ActionType.BUILD_LANDMARK,
            ActionType.GIVE_ESTABLISHMENT,
        }
        if self.action_type in no_arg_types:
            if any(
                v is not None
                for v in (self.card_id, self.give_card_id, self.target_player_id, self.take_card_id)
            ):
                raise ValueError(f"{self.action_type.value} requires all target/card fields to be None.")
        elif self.action_type in single_card_types:
            if not self.card_id:
                raise ValueError(f"{self.action_type.value} requires a non-empty card_id.")
            if any(
                v is not None
                for v in (self.give_card_id, self.target_player_id, self.take_card_id)
            ):
                raise ValueError(
                    f"{self.action_type.value} forbids give_card_id, target_player_id, and take_card_id."
                )
        elif self.action_type == ActionType.SWAP_ESTABLISHMENT:
            if self.card_id is not None:
                raise ValueError("SWAP_ESTABLISHMENT forbids card_id; use give_card_id/target_player_id/take_card_id.")
            if not self.give_card_id or self.target_player_id is None or not self.take_card_id:
                raise ValueError(
                    "SWAP_ESTABLISHMENT requires give_card_id, target_player_id, and take_card_id."
                )
        return self


# ---------------------------------------------------------------------------
# Redacted State, Ledger, Audit, and Event Models
# ---------------------------------------------------------------------------


class RollResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dice: tuple[int, ...]
    total: int
    is_doubles: bool


class PlayerPublicState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    player_id: int
    coins: int
    establishments: dict[str, int]
    landmarks: tuple[str, ...]


class RedactedGameState(BaseModel):
    """Redacted view exposed to a player agent. Contains NO hidden deck order or RNG state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    viewer_id: int
    turn_number: int
    setup_round: int | None
    active_player: int
    acting_player: int | None
    phase: TurnPhase
    players: tuple[PlayerPublicState, ...]
    market_1_6: dict[str, int]
    market_7_12: dict[str, int]
    market_landmarks: dict[str, int]
    deck_counts: dict[str, int]
    last_roll: RollResult | None
    extra_turn_pending: bool
    winner: int | None


class LedgerEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tx_id: int
    turn: int
    tx_type: Literal["bank_to_player", "player_to_bank", "player_to_player"]
    from_entity: str
    to_entity: str
    amount_requested: int
    amount_transferred: int
    amount_forgiven: int
    reason: str
    card_id: str | None
    balances_after: dict[int, int]


class AuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    audit_id: int
    step_index: int
    turn: int
    tx_count: int
    verified: bool
    balances_snapshot: dict[int, int]
    notes: str


class GameEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seq_id: int
    turn: int
    event_type: str
    payload: dict[str, Any]


# ---------------------------------------------------------------------------
# Card Registry & Modular Deck-Count Validator
# ---------------------------------------------------------------------------


class DeckCountValidationError(ValueError):
    """Raised when a card registry violates Machi Koro 2 deck count invariants."""


class DeckValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    strict_full: bool
    is_valid: bool
    est_1_6_copies: int
    est_7_12_copies: int
    establishment_copies: int
    expected_establishments: int
    remaining_establishments: int
    landmark_copies: int
    unique_landmarks: int
    expected_landmarks: int
    remaining_landmarks: int
    batch_ids: tuple[str, ...]


class CardRegistry:
    """Immutable data-driven registry loaded from flat or batched JSON."""

    def __init__(
        self,
        cards: list[CardDef],
        batch_ids: tuple[str, ...] = (),
        target_counts: dict[str, int] | None = None,
    ) -> None:
        seen: set[str] = set()
        ordered: list[CardDef] = []
        for card in cards:
            if card.card_id in seen:
                raise ValueError(f"Duplicate card_id in registry: '{card.card_id}'.")
            seen.add(card.card_id)
            ordered.append(card)
        self._cards: tuple[CardDef, ...] = tuple(ordered)
        self._by_id: dict[str, CardDef] = {c.card_id: c for c in ordered}
        self.batch_ids: tuple[str, ...] = batch_ids
        self.target_counts: dict[str, int] = dict(
            target_counts or {"establishments": 86, "landmarks": 20}
        )

    @property
    def cards(self) -> tuple[CardDef, ...]:
        return self._cards

    def get(self, card_id: str) -> CardDef:
        if card_id not in self._by_id:
            raise KeyError(f"Unknown card_id: '{card_id}'.")
        return self._by_id[card_id]

    def by_deck(self, deck: DeckType) -> tuple[CardDef, ...]:
        return tuple(c for c in self._cards if c.deck == deck)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CardRegistry:
        raw_cards: list[dict[str, Any]] = []
        batch_ids: list[str] = []

        if "cards" in data and data["cards"]:
            raw_cards.extend(data["cards"])
        if "batches" in data and data["batches"]:
            for batch in data["batches"]:
                batch_id = str(batch.get("batch_id", f"batch_{len(batch_ids) + 1}"))
                batch_ids.append(batch_id)
                raw_cards.extend(batch.get("cards", []))

        if not raw_cards:
            raise ValueError("Registry JSON must contain non-empty 'cards' or 'batches'.")

        parsed = [CardDef.model_validate(item) for item in raw_cards]
        target_counts = data.get("target_counts")
        return cls(parsed, batch_ids=tuple(batch_ids), target_counts=target_counts)

    @classmethod
    def from_json(cls, path: str | Path) -> CardRegistry:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def validate_deck_counts(
    registry: CardRegistry,
    strict_full: bool = True,
    expected_establishments: int = 86,
    expected_landmarks: int = 20,
) -> DeckValidationReport:
    """Validate card counts against Machi Koro 2's 86 establishments + 20 landmarks target."""
    est_1_6_copies = sum(c.quantity for c in registry.by_deck(DeckType.EST_1_6))
    est_7_12_copies = sum(c.quantity for c in registry.by_deck(DeckType.EST_7_12))
    establishment_copies = est_1_6_copies + est_7_12_copies

    landmarks = registry.by_deck(DeckType.LANDMARKS)
    landmark_copies = sum(c.quantity for c in landmarks)
    unique_landmarks = len(landmarks)

    if strict_full:
        errors: list[str] = []
        if establishment_copies != expected_establishments:
            errors.append(
                f"Expected {expected_establishments} establishment copies, found {establishment_copies} "
                f"(est_1_6={est_1_6_copies}, est_7_12={est_7_12_copies})."
            )
        if landmark_copies != expected_landmarks:
            errors.append(
                f"Expected {expected_landmarks} landmark copies, found {landmark_copies}."
            )
        non_unique_landmarks = [c.card_id for c in landmarks if c.quantity != 1]
        if non_unique_landmarks:
            errors.append(
                f"Full landmark deck requires quantity=1 per landmark; got non-1 for: {non_unique_landmarks}."
            )
        if errors:
            raise DeckCountValidationError(" ".join(errors))
        is_valid = True
    else:
        if establishment_copies > expected_establishments:
            raise DeckCountValidationError(
                f"Establishment copies ({establishment_copies}) exceed target ({expected_establishments})."
            )
        if landmark_copies > expected_landmarks:
            raise DeckCountValidationError(
                f"Landmark copies ({landmark_copies}) exceed target ({expected_landmarks})."
            )
        is_valid = True

    return DeckValidationReport(
        strict_full=strict_full,
        is_valid=is_valid,
        est_1_6_copies=est_1_6_copies,
        est_7_12_copies=est_7_12_copies,
        establishment_copies=establishment_copies,
        expected_establishments=expected_establishments,
        remaining_establishments=expected_establishments - establishment_copies,
        landmark_copies=landmark_copies,
        unique_landmarks=unique_landmarks,
        expected_landmarks=expected_landmarks,
        remaining_landmarks=expected_landmarks - landmark_copies,
        batch_ids=registry.batch_ids,
    )
