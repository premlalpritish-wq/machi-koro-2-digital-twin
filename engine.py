"""Single-source-of-truth deterministic state machine for Machi Koro 2."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

from banker import BankerAgent, BankerLedger
from schema import (
    ActionType,
    BankCoinsOnRollTotalEffect,
    BankIncomeEffect,
    BankIncomePerIconEffect,
    BankIncomePerLandmarkEffect,
    CardCategory,
    CardDef,
    CardRegistry,
    DeckType,
    ExtraTurnOnDoublesEffect,
    GameEvent,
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
    PlayerPublicState,
    RedactedGameState,
    RedistributeCoinsEvenlyEffect,
    RollResult,
    StealFromActiveEffect,
    StealFromActiveIfLandmarksEffect,
    StealFromAllOpponentsEffect,
    StealFromOpponentsPerIconEffect,
    StealFromOpponentsPerLandmarkEffect,
    StealHalfFromRichOpponentsEffect,
    StealOnDoublesEffect,
    SwapEstablishmentEffect,
    TurnPhase,
    ZeroIncomeReliefEffect,
)


class IllegalActionError(ValueError):
    """Raised when an action violates Machi Koro 2 legality rules."""


@dataclass
class _PlayerInternalState:
    player_id: int
    establishments: dict[str, int] = field(default_factory=dict)
    landmarks: list[str] = field(default_factory=list)


class AppendOnlyEventLog:
    """Append-only event log returning immutable copies so history cannot be tampered with."""

    def __init__(self) -> None:
        self._events: list[GameEvent] = []

    def append(self, turn: int, event_type: str, payload: dict[str, Any]) -> GameEvent:
        event = GameEvent(
            seq_id=len(self._events),
            turn=turn,
            event_type=event_type,
            payload=copy.deepcopy(payload),
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> tuple[GameEvent, ...]:
        return tuple(self._events)

    def extract_committed_actions(self) -> list[PlayerAction]:
        """Extract ordered PlayerActions for deterministic full-match replay."""
        import json

        return [
            PlayerAction.model_validate_json(json.dumps(ev.payload["action"]))
            for ev in self._events
            if ev.event_type == "action_committed"
        ]


class MachiKoroEngine:
    """Deterministic Python state machine for Machi Koro 2."""

    MAX_MARKET_UNIQUE = 5
    INITIAL_BUILD_ROUNDS = 3
    STARTING_COINS = 5
    LANDMARKS_TO_WIN = 3

    def __init__(
        self,
        registry: CardRegistry,
        seed: int = 42,
        num_players: int = 5,
    ) -> None:
        if num_players < 2:
            raise ValueError("num_players must be >= 2.")
        self._registry = registry
        self._seed = seed
        self._num_players = num_players
        self._rng = random.Random(seed)

        self._ledger = BankerLedger(num_players=num_players)
        self._event_log = AppendOnlyEventLog()

        self._players: list[_PlayerInternalState] = [
            _PlayerInternalState(player_id=pid) for pid in range(num_players)
        ]

        # Build and shuffle the 3 draw decks deterministically
        self._decks: dict[DeckType, list[str]] = {
            DeckType.EST_1_6: self._build_deck(DeckType.EST_1_6),
            DeckType.EST_7_12: self._build_deck(DeckType.EST_7_12),
            DeckType.LANDMARKS: self._build_deck(DeckType.LANDMARKS),
        }
        for deck_list in self._decks.values():
            self._rng.shuffle(deck_list)

        self._markets: dict[DeckType, dict[str, int]] = {
            DeckType.EST_1_6: {},
            DeckType.EST_7_12: {},
            DeckType.LANDMARKS: {},
        }

        # Game progression state
        self._turn_number: int = 0
        self._setup_round: int | None = 1
        self._active_player: int = 0
        self._phase: TurnPhase = TurnPhase.SETUP_BUILD
        self._last_roll: RollResult | None = None
        self._extra_turn_pending: bool = False
        self._winner: int | None = None
        self._step_count: int = 0

        # Pending mid-turn resolution state
        self._coins_received_this_roll: dict[int, int] = {pid: 0 for pid in range(num_players)}
        self._pending_business_centers: int = 0
        self._pending_moving_companies: int = 0

        # Initialize starting coins and fill the 3 face-up market rows
        self._ledger.initialize_players(starting_coins=self.STARTING_COINS)
        self._event_log.append(
            turn=0,
            event_type="game_initialized",
            payload={
                "seed": seed,
                "num_players": num_players,
                "starting_coins": self.STARTING_COINS,
            },
        )
        for deck_type in (DeckType.EST_1_6, DeckType.EST_7_12, DeckType.LANDMARKS):
            self._refill_market_row(deck_type)

    # ------------------------------------------------------------------
    # Properties & Read-Only Accessors
    # ------------------------------------------------------------------

    @property
    def registry(self) -> CardRegistry:
        return self._registry

    @property
    def ledger(self) -> BankerLedger:
        return self._ledger

    @property
    def event_log(self) -> AppendOnlyEventLog:
        return self._event_log

    @property
    def phase(self) -> TurnPhase:
        return self._phase

    @property
    def active_player(self) -> int:
        return self._active_player

    @property
    def acting_player(self) -> int | None:
        if self._phase == TurnPhase.GAME_OVER:
            return None
        return self._active_player

    @property
    def turn_number(self) -> int:
        return self._turn_number

    @property
    def winner(self) -> int | None:
        return self._winner

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def is_game_over(self) -> bool:
        return self._phase == TurnPhase.GAME_OVER

    def get_redacted_state(self, viewer_id: int) -> RedactedGameState:
        """Return a deep-copied redacted view (NO hidden deck order or RNG state)."""
        if viewer_id < 0 or viewer_id >= self._num_players:
            raise ValueError(f"Invalid viewer_id: {viewer_id}.")
        public_players = tuple(
            PlayerPublicState(
                player_id=p.player_id,
                coins=self._ledger.get_balance(p.player_id),
                establishments=dict(p.establishments),
                landmarks=tuple(p.landmarks),
            )
            for p in self._players
        )
        return RedactedGameState(
            viewer_id=viewer_id,
            turn_number=self._turn_number,
            setup_round=self._setup_round,
            active_player=self._active_player,
            acting_player=self.acting_player,
            phase=self._phase,
            players=public_players,
            market_1_6=dict(self._markets[DeckType.EST_1_6]),
            market_7_12=dict(self._markets[DeckType.EST_7_12]),
            market_landmarks=dict(self._markets[DeckType.LANDMARKS]),
            deck_counts={
                DeckType.EST_1_6.value: len(self._decks[DeckType.EST_1_6]),
                DeckType.EST_7_12.value: len(self._decks[DeckType.EST_7_12]),
                DeckType.LANDMARKS.value: len(self._decks[DeckType.LANDMARKS]),
            },
            last_roll=self._last_roll,
            extra_turn_pending=self._extra_turn_pending,
            winner=self._winner,
        )

    # ------------------------------------------------------------------
    # Legal Actions Enumeration
    # ------------------------------------------------------------------

    def get_legal_actions(self, player_id: int) -> list[PlayerAction]:
        """Return the exact deterministic list of legal actions for player_id."""
        if self._phase == TurnPhase.GAME_OVER or player_id != self._active_player:
            return []

        coins = self._ledger.get_balance(player_id)
        player = self._players[player_id]

        if self._phase == TurnPhase.SETUP_BUILD:
            actions = [PlayerAction(action_type=ActionType.PASS)]
            for deck_type in (DeckType.EST_1_6, DeckType.EST_7_12):
                for cid in self._markets[deck_type]:
                    card = self._registry.get(cid)
                    assert card.cost is not None
                    if coins >= card.cost:
                        actions.append(
                            PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id=cid)
                        )
            return actions

        if self._phase == TurnPhase.ROLL_DICE:
            return [
                PlayerAction(action_type=ActionType.ROLL_1_DIE),
                PlayerAction(action_type=ActionType.ROLL_2_DICE),
            ]

        if self._phase == TurnPhase.RESOLVE_BUSINESS_CENTER:
            actions = [PlayerAction(action_type=ActionType.PASS)]
            for give_cid, give_qty in player.establishments.items():
                if give_qty <= 0:
                    continue
                for opp in self._players:
                    if opp.player_id == player_id:
                        continue
                    for take_cid, take_qty in opp.establishments.items():
                        if take_qty <= 0:
                            continue
                        actions.append(
                            PlayerAction(
                                action_type=ActionType.SWAP_ESTABLISHMENT,
                                give_card_id=give_cid,
                                target_player_id=opp.player_id,
                                take_card_id=take_cid,
                            )
                        )
            return actions

        if self._phase == TurnPhase.RESOLVE_MOVING_COMPANY:
            # Mandatory: PASS is NOT allowed while owning >= 1 establishment
            return [
                PlayerAction(action_type=ActionType.GIVE_ESTABLISHMENT, card_id=cid)
                for cid, qty in player.establishments.items()
                if qty > 0
            ]

        if self._phase == TurnPhase.BUILD:
            actions = [PlayerAction(action_type=ActionType.PASS)]
            for deck_type in (DeckType.EST_1_6, DeckType.EST_7_12):
                for cid in self._markets[deck_type]:
                    card = self._registry.get(cid)
                    assert card.cost is not None
                    if coins >= card.cost:
                        actions.append(
                            PlayerAction(action_type=ActionType.BUILD_ESTABLISHMENT, card_id=cid)
                        )
            built_count = len(player.landmarks)
            if built_count < self.LANDMARKS_TO_WIN:
                for cid in self._markets[DeckType.LANDMARKS]:
                    if cid in player.landmarks:
                        continue
                    card = self._registry.get(cid)
                    if not self._meets_landmark_build_condition(player, card):
                        continue
                    lm_cost = self._compute_landmark_build_cost(player_id, card)
                    if coins >= lm_cost:
                        actions.append(
                            PlayerAction(action_type=ActionType.BUILD_LANDMARK, card_id=cid)
                        )
            return actions

        return []

    # ------------------------------------------------------------------
    # State Transitions
    # ------------------------------------------------------------------

    def step(self, action: PlayerAction, player_id: int | None = None) -> None:
        """Validate and execute one legal action for the current acting player."""
        if self._phase == TurnPhase.GAME_OVER:
            raise IllegalActionError("Cannot step: game is already over.")

        actor = self._active_player if player_id is None else player_id
        if actor != self._active_player:
            raise IllegalActionError(
                f"Player {actor} cannot act; active/acting player is {self._active_player}."
            )

        legal = self.get_legal_actions(actor)
        if action not in legal:
            raise IllegalActionError(
                f"Illegal action {action.model_dump()} for player {actor} in phase {self._phase.value}."
            )

        self._step_count += 1
        self._event_log.append(
            turn=self._turn_number,
            event_type="action_committed",
            payload={
                "step_index": self._step_count,
                "player_id": actor,
                "phase": self._phase.value,
                "action": action.model_dump(mode="json"),
            },
        )

        if self._phase == TurnPhase.SETUP_BUILD:
            self._handle_setup_build(actor, action)
        elif self._phase == TurnPhase.ROLL_DICE:
            self._handle_roll_dice(actor, action)
        elif self._phase == TurnPhase.RESOLVE_BUSINESS_CENTER:
            self._handle_business_center(actor, action)
        elif self._phase == TurnPhase.RESOLVE_MOVING_COMPANY:
            self._handle_moving_company_give(actor, action)
        elif self._phase == TurnPhase.BUILD:
            self._handle_build(actor, action)

    def _handle_setup_build(self, actor: int, action: PlayerAction) -> None:
        if action.action_type == ActionType.BUILD_ESTABLISHMENT:
            assert action.card_id is not None
            self._purchase_establishment(actor, action.card_id, reason="setup_build")
        else:
            self._event_log.append(
                turn=self._turn_number,
                event_type="setup_passed",
                payload={"player_id": actor, "setup_round": self._setup_round},
            )

        assert self._setup_round is not None
        next_player = (self._active_player + 1) % self._num_players
        if next_player == 0:
            if self._setup_round >= self.INITIAL_BUILD_ROUNDS:
                self._setup_round = None
                self._active_player = 0
                self._turn_number = 1
                self._phase = TurnPhase.ROLL_DICE
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="setup_completed",
                    payload={"first_active_player": 0},
                )
            else:
                self._setup_round += 1
                self._active_player = 0
        else:
            self._active_player = next_player

    def _handle_roll_dice(self, actor: int, action: PlayerAction) -> None:
        num_dice = 1 if action.action_type == ActionType.ROLL_1_DIE else 2
        dice = tuple(self._rng.randint(1, 6) for _ in range(num_dice))
        total = sum(dice)
        is_doubles = num_dice == 2 and dice[0] == dice[1]
        self._last_roll = RollResult(dice=dice, total=total, is_doubles=is_doubles)
        self._coins_received_this_roll = {pid: 0 for pid in range(self._num_players)}
        self._pending_business_centers = 0
        self._pending_moving_companies = 0

        self._event_log.append(
            turn=self._turn_number,
            event_type="dice_rolled",
            payload={
                "player_id": actor,
                "dice": list(dice),
                "total": total,
                "is_doubles": is_doubles,
            },
        )

        # Strict Resolution Order:
        # 1. Red (opponents' turns, counter-clockwise)
        self._resolve_red_establishments(actor, total)
        # 2. Blue (anyone) & Green (active)
        self._resolve_blue_and_green_establishments(actor, total)
        # 3. Purple (active)
        self._resolve_purple_establishments(actor, total)

        if self._pending_business_centers > 0 and self._has_any_valid_swap(actor):
            self._phase = TurnPhase.RESOLVE_BUSINESS_CENTER
            return

        self._pending_business_centers = 0
        self._resolve_landmarks_and_transition_to_build()

    def _handle_business_center(self, actor: int, action: PlayerAction) -> None:
        if action.action_type == ActionType.SWAP_ESTABLISHMENT:
            assert action.give_card_id is not None
            assert action.target_player_id is not None
            assert action.take_card_id is not None

            actor_state = self._players[actor]
            target_state = self._players[action.target_player_id]

            self._remove_establishment(actor_state, action.give_card_id)
            self._remove_establishment(target_state, action.take_card_id)
            self._add_establishment(actor_state, action.take_card_id)
            self._add_establishment(target_state, action.give_card_id)

            self._event_log.append(
                turn=self._turn_number,
                event_type="business_center_swapped",
                payload={
                    "player_id": actor,
                    "give_card_id": action.give_card_id,
                    "target_player_id": action.target_player_id,
                    "take_card_id": action.take_card_id,
                },
            )
        else:
            self._event_log.append(
                turn=self._turn_number,
                event_type="business_center_passed",
                payload={"player_id": actor},
            )

        self._pending_business_centers -= 1
        if self._pending_business_centers > 0 and self._has_any_valid_swap(actor):
            return

        self._pending_business_centers = 0
        self._resolve_landmarks_and_transition_to_build()

    def _handle_moving_company_give(self, actor: int, action: PlayerAction) -> None:
        assert action.card_id is not None
        actor_state = self._players[actor]
        # Right neighbor in clockwise seating is (actor - 1) % num_players
        right_neighbor_id = (actor - 1) % self._num_players
        right_neighbor = self._players[right_neighbor_id]

        self._remove_establishment(actor_state, action.card_id)
        self._add_establishment(right_neighbor, action.card_id)

        self._event_log.append(
            turn=self._turn_number,
            event_type="moving_company_transfer",
            payload={
                "from_player": actor,
                "to_player": right_neighbor_id,
                "card_id": action.card_id,
            },
        )

        self._pending_moving_companies -= 1
        if self._pending_moving_companies > 0 and sum(actor_state.establishments.values()) > 0:
            return

        self._pending_moving_companies = 0
        self._enter_build_phase()

    def _handle_build(self, actor: int, action: PlayerAction) -> None:
        if action.action_type == ActionType.BUILD_ESTABLISHMENT:
            assert action.card_id is not None
            self._purchase_establishment(actor, action.card_id, reason="build_establishment")
            self._end_turn()
            return

        if action.action_type == ActionType.BUILD_LANDMARK:
            assert action.card_id is not None
            self._purchase_landmark(actor, action.card_id)
            return

        # PASS
        self._event_log.append(
            turn=self._turn_number,
            event_type="build_passed",
            payload={"player_id": actor},
        )
        for card in self._get_active_ongoing_landmarks(actor):
            if isinstance(card.effect, NoBuildBonusEffect):
                self._ledger.grant_from_bank(
                    player_id=actor,
                    amount=card.effect.coins,
                    reason=f"landmark_ongoing:{card.card_id}",
                    card_id=card.card_id,
                    turn=self._turn_number,
                )
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": actor,
                        "effect": "no_build_bonus",
                        "coins": card.effect.coins,
                    },
                )
        self._end_turn()

    # ------------------------------------------------------------------
    # Resolution Helpers
    # ------------------------------------------------------------------

    def _resolve_red_establishments(self, active_id: int, total: int) -> None:
        """Resolve Red cards strictly in counter-clockwise (reverse turn) order."""
        ccw_opponents = [(active_id - offset) % self._num_players for offset in range(1, self._num_players)]
        for opp_id in ccw_opponents:
            opp = self._players[opp_id]
            for cid, count in opp.establishments.items():
                if count <= 0:
                    continue
                card = self._registry.get(cid)
                if card.category != CardCategory.RED or total not in card.activation_numbers:
                    continue

                per_copy = self._compute_red_steal_per_copy(active_id, opp_id, card)
                if per_copy <= 0:
                    continue

                for _ in range(count):
                    entry = self._ledger.settle_player_debt(
                        debtor_id=active_id,
                        creditor_id=opp_id,
                        amount_owed=per_copy,
                        reason=f"red_activation:{cid}",
                        card_id=cid,
                        turn=self._turn_number,
                    )
                    self._coins_received_this_roll[opp_id] += entry.amount_transferred
                    self._event_log.append(
                        turn=self._turn_number,
                        event_type="red_debt_settled",
                        payload={
                            "debtor": active_id,
                            "creditor": opp_id,
                            "card_id": cid,
                            "requested": entry.amount_requested,
                            "transferred": entry.amount_transferred,
                            "forgiven": entry.amount_forgiven,
                        },
                    )

    def _resolve_blue_and_green_establishments(self, active_id: int, total: int) -> None:
        """Resolve Blue (all players) then Green (active player)."""
        # Blue: all players
        for offset in range(self._num_players):
            pid = (active_id + offset) % self._num_players
            player = self._players[pid]
            for cid, count in player.establishments.items():
                if count <= 0:
                    continue
                card = self._registry.get(cid)
                if card.category != CardCategory.BLUE or total not in card.activation_numbers:
                    continue
                per_copy = self._compute_bank_payout_per_copy(pid, card)
                if per_copy <= 0:
                    continue
                total_amount = per_copy * count
                self._ledger.grant_from_bank(
                    player_id=pid,
                    amount=total_amount,
                    reason=f"blue_activation:{cid}",
                    card_id=cid,
                    turn=self._turn_number,
                )
                self._coins_received_this_roll[pid] += total_amount
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="blue_income_paid",
                    payload={
                        "player_id": pid,
                        "card_id": cid,
                        "copies": count,
                        "per_copy": per_copy,
                        "total_coins": total_amount,
                    },
                )

        # Green: active player only
        active_player = self._players[active_id]
        for cid, count in active_player.establishments.items():
            if count <= 0:
                continue
            card = self._registry.get(cid)
            if card.category != CardCategory.GREEN or total not in card.activation_numbers:
                continue
            per_copy = self._compute_bank_payout_per_copy(active_id, card)
            if per_copy <= 0:
                continue
            total_amount = per_copy * count
            self._ledger.grant_from_bank(
                player_id=active_id,
                amount=total_amount,
                reason=f"green_activation:{cid}",
                card_id=cid,
                turn=self._turn_number,
            )
            self._coins_received_this_roll[active_id] += total_amount
            self._event_log.append(
                turn=self._turn_number,
                event_type="green_income_paid",
                payload={
                    "player_id": active_id,
                    "card_id": cid,
                    "copies": count,
                    "per_copy": per_copy,
                    "total_coins": total_amount,
                },
            )

    def _resolve_purple_establishments(self, active_id: int, total: int) -> None:
        """Resolve Purple major establishments owned by the active player."""
        active_player = self._players[active_id]
        ccw_opponents = [(active_id - offset) % self._num_players for offset in range(1, self._num_players)]

        for cid, count in active_player.establishments.items():
            if count <= 0:
                continue
            card = self._registry.get(cid)
            if card.category != CardCategory.PURPLE or total not in card.activation_numbers:
                continue

            effect = card.effect
            if isinstance(effect, StealFromAllOpponentsEffect):
                for _ in range(count):
                    for opp_id in ccw_opponents:
                        entry = self._ledger.settle_player_debt(
                            debtor_id=opp_id,
                            creditor_id=active_id,
                            amount_owed=effect.coins,
                            reason=f"purple_activation:{cid}",
                            card_id=cid,
                            turn=self._turn_number,
                        )
                        self._coins_received_this_roll[active_id] += entry.amount_transferred
                        self._event_log.append(
                            turn=self._turn_number,
                            event_type="purple_steal_settled",
                            payload={
                                "debtor": opp_id,
                                "creditor": active_id,
                                "card_id": cid,
                                "requested": entry.amount_requested,
                                "transferred": entry.amount_transferred,
                                "forgiven": entry.amount_forgiven,
                            },
                        )
            elif isinstance(effect, StealHalfFromRichOpponentsEffect):
                for _ in range(count):
                    for opp_id in ccw_opponents:
                        opp_coins = self._ledger.get_balance(opp_id)
                        if opp_coins <= effect.min_coins_exclusive:
                            continue
                        take_amount = opp_coins // 2
                        if take_amount <= 0:
                            continue
                        entry = self._ledger.settle_player_debt(
                            debtor_id=opp_id,
                            creditor_id=active_id,
                            amount_owed=take_amount,
                            reason=f"purple_activation:{cid}",
                            card_id=cid,
                            turn=self._turn_number,
                        )
                        self._coins_received_this_roll[active_id] += entry.amount_transferred
                        self._event_log.append(
                            turn=self._turn_number,
                            event_type="purple_steal_settled",
                            payload={
                                "debtor": opp_id,
                                "creditor": active_id,
                                "card_id": cid,
                                "requested": entry.amount_requested,
                                "transferred": entry.amount_transferred,
                                "forgiven": entry.amount_forgiven,
                            },
                        )
            elif isinstance(effect, SwapEstablishmentEffect):
                self._pending_business_centers += count

    def _resolve_landmarks_and_transition_to_build(self) -> None:
        """Resolve ongoing landmarks in order, then Moving Company after all activations."""
        assert self._last_roll is not None
        active_id = self._active_player
        active_player = self._players[active_id]
        roll = self._last_roll

        active_landmarks = self._get_active_ongoing_landmarks(active_id)

        # 1. Extra turn on doubles (Amusement Park)
        for card in active_landmarks:
            if isinstance(card.effect, ExtraTurnOnDoublesEffect) and roll.is_doubles:
                self._extra_turn_pending = True
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": active_id,
                        "effect": "extra_turn_on_doubles",
                    },
                )

        # 2. Ongoing coin/steal landmarks resolving BEFORE Charterhouse (e.g., Temple, MovingCompany bonus)
        ccw_opponents = [
            (active_id - offset) % self._num_players for offset in range(1, self._num_players)
        ]
        for card in active_landmarks:
            if isinstance(card.effect, StealOnDoublesEffect) and roll.is_doubles:
                for opp_id in ccw_opponents:
                    entry = self._ledger.settle_player_debt(
                        debtor_id=opp_id,
                        creditor_id=active_id,
                        amount_owed=card.effect.coins,
                        reason=f"landmark_ongoing:{card.card_id}",
                        card_id=card.card_id,
                        turn=self._turn_number,
                    )
                    self._coins_received_this_roll[active_id] += entry.amount_transferred
                    self._event_log.append(
                        turn=self._turn_number,
                        event_type="landmark_triggered",
                        payload={
                            "card_id": card.card_id,
                            "player_id": active_id,
                            "effect": "steal_on_doubles",
                            "debtor": opp_id,
                            "requested": entry.amount_requested,
                            "transferred": entry.amount_transferred,
                            "forgiven": entry.amount_forgiven,
                        },
                    )
            elif isinstance(card.effect, BankCoinsOnRollTotalEffect) and roll.total == card.effect.target_total:
                self._ledger.grant_from_bank(
                    player_id=active_id,
                    amount=card.effect.coins,
                    reason=f"landmark_ongoing:{card.card_id}",
                    card_id=card.card_id,
                    turn=self._turn_number,
                )
                self._coins_received_this_roll[active_id] += card.effect.coins
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": active_id,
                        "effect": "bank_coins_on_roll_total",
                        "coins": card.effect.coins,
                    },
                )
            elif isinstance(card.effect, MovingCompanyEffect) and roll.is_doubles and card.effect.bonus_coins > 0:
                self._ledger.grant_from_bank(
                    player_id=active_id,
                    amount=card.effect.bonus_coins,
                    reason=f"landmark_ongoing:{card.card_id}",
                    card_id=card.card_id,
                    turn=self._turn_number,
                )
                self._coins_received_this_roll[active_id] += card.effect.bonus_coins
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": active_id,
                        "coins": card.effect.bonus_coins,
                    },
                )

        # 3. Charterhouse (ZeroIncomeReliefEffect): ONLY if 0 total coins received from ANY source
        for card in active_landmarks:
            if isinstance(card.effect, ZeroIncomeReliefEffect):
                dice_ok = (
                    card.effect.requires_dice_count is None
                    or len(roll.dice) == card.effect.requires_dice_count
                )
                if dice_ok and self._coins_received_this_roll[active_id] == 0:
                    self._ledger.grant_from_bank(
                        player_id=active_id,
                        amount=card.effect.coins,
                        reason=f"landmark_ongoing:{card.card_id}",
                        card_id=card.card_id,
                        turn=self._turn_number,
                    )
                    self._coins_received_this_roll[active_id] += card.effect.coins
                    self._event_log.append(
                        turn=self._turn_number,
                        event_type="landmark_triggered",
                        payload={
                            "card_id": card.card_id,
                            "player_id": active_id,
                            "effect": "zero_income_relief",
                            "coins": card.effect.coins,
                        },
                    )

        # 4. Moving Company: mandatory establishment transfer AFTER all turn activations resolve
        moving_triggers = sum(
            1
            for card in active_landmarks
            if isinstance(card.effect, MovingCompanyEffect) and roll.is_doubles
        )
        if moving_triggers > 0:
            if sum(active_player.establishments.values()) > 0:
                self._pending_moving_companies = moving_triggers
                self._phase = TurnPhase.RESOLVE_MOVING_COMPANY
                return
            self._event_log.append(
                turn=self._turn_number,
                event_type="moving_company_no_establishments",
                payload={"player_id": active_id},
            )

        self._enter_build_phase()

    def _enter_build_phase(self) -> None:
        """Start Step (3) Build: grant +1 coin from Bank if active player starts with 0 coins."""
        active_id = self._active_player
        if self._ledger.get_balance(active_id) == 0:
            self._ledger.grant_from_bank(
                player_id=active_id,
                amount=1,
                reason="zero_coin_build_relief",
                card_id=None,
                turn=self._turn_number,
            )
            self._event_log.append(
                turn=self._turn_number,
                event_type="zero_coin_build_relief",
                payload={"player_id": active_id, "coins": 1},
            )
        self._phase = TurnPhase.BUILD

    def _purchase_establishment(self, actor: int, card_id: str, reason: str) -> None:
        card = self._registry.get(card_id)
        assert card.cost is not None
        self._ledger.pay_to_bank(
            player_id=actor,
            amount=card.cost,
            reason=f"{reason}:{card_id}",
            card_id=card_id,
            turn=self._turn_number,
        )
        self._add_establishment(self._players[actor], card_id)
        self._remove_from_market(card.deck, card_id)
        self._refill_market_row(card.deck)

        self._event_log.append(
            turn=self._turn_number,
            event_type="establishment_built",
            payload={"player_id": actor, "card_id": card_id, "cost": card.cost, "reason": reason},
        )

    def _purchase_landmark(self, actor: int, card_id: str) -> None:
        player = self._players[actor]
        card = self._registry.get(card_id)
        cost = self._compute_landmark_build_cost(actor, card)

        self._ledger.pay_to_bank(
            player_id=actor,
            amount=cost,
            reason=f"build_landmark:{card_id}",
            card_id=card_id,
            turn=self._turn_number,
        )
        player.landmarks.append(card_id)
        self._remove_from_market(DeckType.LANDMARKS, card_id)
        self._refill_market_row(DeckType.LANDMARKS)

        self._event_log.append(
            turn=self._turn_number,
            event_type="landmark_built",
            payload={
                "player_id": actor,
                "card_id": card_id,
                "cost": cost,
                "landmark_number": len(player.landmarks),
            },
        )

        # Immediate win on building a 3rd landmark (or instant_win landmark)
        if len(player.landmarks) >= self.LANDMARKS_TO_WIN or card.effect.type == "instant_win":
            self._winner = actor
            self._phase = TurnPhase.GAME_OVER
            self._extra_turn_pending = False
            self._event_log.append(
                turn=self._turn_number,
                event_type="game_won",
                payload={"winner": actor, "landmarks": list(player.landmarks)},
            )
            return

        # Immediate landmark effect (e.g., Radio Tower)
        if card.timing == LandmarkTiming.IMMEDIATE:
            if isinstance(card.effect, ImmediateExtraTurnEffect):
                # Capped at max 1 extra turn even if Amusement Park also triggered
                self._extra_turn_pending = True
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": actor,
                        "effect": "immediate_extra_turn",
                    },
                )
            elif isinstance(card.effect, ImmediateBankCoinsEffect) and card.effect.coins > 0:
                self._ledger.grant_from_bank(
                    player_id=actor,
                    amount=card.effect.coins,
                    reason=f"landmark_immediate:{card.card_id}",
                    card_id=card.card_id,
                    turn=self._turn_number,
                )
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": actor,
                        "effect": "immediate_bank_coins",
                        "coins": card.effect.coins,
                    },
                )
            elif isinstance(card.effect, RedistributeCoinsEvenlyEffect):
                target, bank_topup, _ = self._ledger.redistribute_evenly_with_bank_topup(
                    reason=f"landmark_immediate:{card.card_id}",
                    card_id=card.card_id,
                    turn=self._turn_number,
                )
                self._event_log.append(
                    turn=self._turn_number,
                    event_type="landmark_triggered",
                    payload={
                        "card_id": card.card_id,
                        "player_id": actor,
                        "effect": "redistribute_coins_evenly",
                        "target_coins": target,
                        "bank_topup": bank_topup,
                    },
                )
            elif isinstance(
                card.effect,
                (
                    StealFromAllOpponentsEffect,
                    StealFromOpponentsPerIconEffect,
                    StealFromOpponentsPerLandmarkEffect,
                    StealHalfFromRichOpponentsEffect,
                ),
            ):
                ccw_opponents = [
                    (actor - offset) % self._num_players
                    for offset in range(1, self._num_players)
                ]
                for opp_id in ccw_opponents:
                    if isinstance(card.effect, StealFromAllOpponentsEffect):
                        owed = card.effect.coins
                    elif isinstance(card.effect, StealFromOpponentsPerIconEffect):
                        owed = (
                            self._count_icons(opp_id, card.effect.target_icons, "self")
                            * card.effect.coins_per_icon
                        )
                    elif isinstance(card.effect, StealFromOpponentsPerLandmarkEffect):
                        owed = len(self._players[opp_id].landmarks) * card.effect.coins_per_landmark
                    else:
                        opp_coins = self._ledger.get_balance(opp_id)
                        owed = (
                            opp_coins // 2
                            if opp_coins > card.effect.min_coins_exclusive
                            else 0
                        )
                    if owed <= 0:
                        continue
                    entry = self._ledger.settle_player_debt(
                        debtor_id=opp_id,
                        creditor_id=actor,
                        amount_owed=owed,
                        reason=f"landmark_immediate:{card.card_id}",
                        card_id=card.card_id,
                        turn=self._turn_number,
                    )
                    self._event_log.append(
                        turn=self._turn_number,
                        event_type="landmark_triggered",
                        payload={
                            "card_id": card.card_id,
                            "player_id": actor,
                            "debtor": opp_id,
                            "requested": entry.amount_requested,
                            "transferred": entry.amount_transferred,
                            "forgiven": entry.amount_forgiven,
                        },
                    )

        self._end_turn()

    def _end_turn(self) -> None:
        self._last_roll = None
        if self._extra_turn_pending:
            self._extra_turn_pending = False
            self._turn_number += 1
            self._phase = TurnPhase.ROLL_DICE
            self._event_log.append(
                turn=self._turn_number,
                event_type="extra_turn_started",
                payload={"active_player": self._active_player},
            )
        else:
            self._active_player = (self._active_player + 1) % self._num_players
            self._turn_number += 1
            self._phase = TurnPhase.ROLL_DICE
            self._event_log.append(
                turn=self._turn_number,
                event_type="turn_started",
                payload={"active_player": self._active_player},
            )

    # ------------------------------------------------------------------
    # Calculation & Deck/Market Helpers
    # ------------------------------------------------------------------

    def _build_deck(self, deck_type: DeckType) -> list[str]:
        cards: list[str] = []
        for card in self._registry.by_deck(deck_type):
            cards.extend([card.card_id] * card.quantity)
        return cards

    def _refill_market_row(self, deck_type: DeckType) -> None:
        market = self._markets[deck_type]
        deck = self._decks[deck_type]
        while len(market) < self.MAX_MARKET_UNIQUE and len(deck) > 0:
            cid = deck.pop()
            market[cid] = market.get(cid, 0) + 1

    def _remove_from_market(self, deck_type: DeckType, card_id: str) -> None:
        market = self._markets[deck_type]
        if market.get(card_id, 0) <= 0:
            raise IllegalActionError(f"Card '{card_id}' is not in market '{deck_type.value}'.")
        market[card_id] -= 1
        if market[card_id] == 0:
            del market[card_id]

    @staticmethod
    def _add_establishment(player: _PlayerInternalState, card_id: str) -> None:
        player.establishments[card_id] = player.establishments.get(card_id, 0) + 1

    @staticmethod
    def _remove_establishment(player: _PlayerInternalState, card_id: str) -> None:
        if player.establishments.get(card_id, 0) <= 0:
            raise IllegalActionError(f"Player {player.player_id} does not own '{card_id}'.")
        player.establishments[card_id] -= 1
        if player.establishments[card_id] == 0:
            del player.establishments[card_id]

    def _has_any_valid_swap(self, actor: int) -> bool:
        actor_has = any(qty > 0 for qty in self._players[actor].establishments.values())
        if not actor_has:
            return False
        return any(
            opp.player_id != actor and any(qty > 0 for qty in opp.establishments.values())
            for opp in self._players
        )

    def _meets_landmark_build_condition(
        self, player: _PlayerInternalState, card: CardDef
    ) -> bool:
        if card.build_condition == "only_player_without_landmarks":
            if len(player.landmarks) > 0:
                return False
            return all(
                other.player_id == player.player_id or len(other.landmarks) > 0
                for other in self._players
            )
        return True

    def _get_active_ongoing_landmarks(self, beneficiary_id: int) -> list[CardDef]:
        """Return ongoing landmark CardDefs currently active for beneficiary_id."""
        seen_all_players: set[str] = set()
        result: list[CardDef] = []

        # Builder-only landmarks owned by beneficiary_id
        for cid in self._players[beneficiary_id].landmarks:
            card = self._registry.get(cid)
            if card.timing == LandmarkTiming.ONGOING and card.scope == LandmarkScope.BUILDER_ONLY:
                result.append(card)

        # All-players landmarks owned by any player (once per unique landmark type)
        for p in self._players:
            for cid in p.landmarks:
                if cid in seen_all_players:
                    continue
                card = self._registry.get(cid)
                if card.timing == LandmarkTiming.ONGOING and card.scope == LandmarkScope.ALL_PLAYERS:
                    seen_all_players.add(cid)
                    result.append(card)
        return result

    def _get_icon_income_bonus(self, owner_id: int, icon: IconType) -> int:
        bonus = 0
        for card in self._get_active_ongoing_landmarks(owner_id):
            if isinstance(card.effect, IconIncomeBonusEffect) and icon in card.effect.target_icons:
                bonus += card.effect.bonus_coins
        return bonus

    def _compute_landmark_build_cost(self, player_id: int, card: CardDef) -> int:
        """Compute progressive landmark build cost after applying active ongoing discounts."""
        assert card.landmark_costs is not None
        built_idx = len(self._players[player_id].landmarks)
        base_cost = card.landmark_costs[built_idx]
        discount = 0
        for lm_card in self._get_active_ongoing_landmarks(player_id):
            if isinstance(lm_card.effect, LandmarkCostDiscountEffect):
                targets = lm_card.effect.target_card_ids
                if targets is None or card.card_id in targets:
                    discount += lm_card.effect.discount_coins
        return max(0, base_cost - discount)

    def _count_icons(self, owner_id: int, target_icons: tuple[IconType, ...], count_scope: str) -> int:
        players = self._players if count_scope == "all_players" else [self._players[owner_id]]
        total = 0
        for p in players:
            for cid, qty in p.establishments.items():
                if qty > 0 and self._registry.get(cid).icon in target_icons:
                    total += qty
        return total

    def _count_landmarks(self, owner_id: int, count_scope: str) -> int:
        if count_scope == "all_players":
            return sum(len(p.landmarks) for p in self._players)
        return len(self._players[owner_id].landmarks)

    def _compute_bank_payout_per_copy(self, owner_id: int, card: CardDef) -> int:
        effect = card.effect
        base = 0
        if isinstance(effect, BankIncomeEffect):
            base = effect.coins
        elif isinstance(effect, BankIncomePerIconEffect):
            base = effect.coins_per_icon * self._count_icons(
                owner_id, effect.target_icons, effect.count_scope
            )
        elif isinstance(effect, BankIncomePerLandmarkEffect):
            base = effect.coins_per_landmark * self._count_landmarks(
                owner_id, effect.count_scope
            )
        if base <= 0:
            return 0
        return base + self._get_icon_income_bonus(owner_id, card.icon)

    def _compute_red_steal_per_copy(
        self, active_id: int, owner_id: int, card: CardDef
    ) -> int:
        effect = card.effect
        base = 0
        if isinstance(effect, StealFromActiveEffect):
            base = effect.coins
        elif isinstance(effect, StealFromActiveIfLandmarksEffect):
            if len(self._players[active_id].landmarks) >= effect.min_landmarks:
                base = effect.coins
        if base <= 0:
            return 0
        return base + self._get_icon_income_bonus(owner_id, card.icon)


def replay_game(
    registry: CardRegistry,
    seed: int,
    committed_actions: list[PlayerAction],
    num_players: int = 5,
) -> tuple[MachiKoroEngine, BankerAgent]:
    """Deterministically reconstruct an entire match from seed + committed PlayerActions."""
    engine = MachiKoroEngine(registry=registry, seed=seed, num_players=num_players)
    banker = BankerAgent(num_players=num_players)
    banker.audit_latest_transactions(engine.ledger, step_index=0, turn=engine.turn_number)

    for action in committed_actions:
        engine.step(action)
        banker.audit_latest_transactions(
            engine.ledger, step_index=engine.step_count, turn=engine.turn_number
        )
    return engine, banker
