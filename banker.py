"""Deterministic coin ledger and Banker Agent auditor for Machi Koro 2."""

from __future__ import annotations

import math

from schema import AuditRecord, LedgerEntry


class InsufficientFundsError(ValueError):
    """Raised when a player tries to pay the Bank more coins than they hold."""


class LedgerAuditError(AssertionError):
    """Raised when the Banker Agent detects an invariant violation in the ledger."""


class BankerLedger:
    """Single source of truth for all coin balances and immutable coin transfers."""

    def __init__(self, num_players: int = 5) -> None:
        if num_players < 2:
            raise ValueError("num_players must be >= 2.")
        self._num_players = num_players
        self._balances: dict[int, int] = {pid: 0 for pid in range(num_players)}
        self._entries: list[LedgerEntry] = []

    def initialize_players(self, starting_coins: int = 5) -> list[LedgerEntry]:
        """Grant starting coins from Bank to each player during setup."""
        if starting_coins < 0:
            raise ValueError("starting_coins must be >= 0.")
        created: list[LedgerEntry] = []
        for pid in range(self._num_players):
            created.append(
                self.grant_from_bank(
                    player_id=pid,
                    amount=starting_coins,
                    reason="initial_setup",
                    card_id=None,
                    turn=0,
                )
            )
        return created

    def get_balance(self, player_id: int) -> int:
        return self._balances[player_id]

    def snapshot_balances(self) -> dict[int, int]:
        return dict(self._balances)

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def grant_from_bank(
        self,
        player_id: int,
        amount: int,
        reason: str,
        card_id: str | None = None,
        turn: int = 0,
    ) -> LedgerEntry:
        """Mint/pay coins from Bank to a player."""
        if amount < 0:
            raise ValueError(f"Bank grant amount must be >= 0, got {amount}.")
        self._balances[player_id] += amount
        entry = LedgerEntry(
            tx_id=len(self._entries),
            turn=turn,
            tx_type="bank_to_player",
            from_entity="BANK",
            to_entity=f"player_{player_id}",
            amount_requested=amount,
            amount_transferred=amount,
            amount_forgiven=0,
            reason=reason,
            card_id=card_id,
            balances_after=self.snapshot_balances(),
        )
        self._entries.append(entry)
        return entry

    def pay_to_bank(
        self,
        player_id: int,
        amount: int,
        reason: str,
        card_id: str | None = None,
        turn: int = 0,
    ) -> LedgerEntry:
        """Transfer coins from a player to the Bank (e.g., building a card)."""
        if amount < 0:
            raise ValueError(f"Payment amount must be >= 0, got {amount}.")
        if self._balances[player_id] < amount:
            raise InsufficientFundsError(
                f"Player {player_id} has {self._balances[player_id]} coins, needs {amount}."
            )
        self._balances[player_id] -= amount
        entry = LedgerEntry(
            tx_id=len(self._entries),
            turn=turn,
            tx_type="player_to_bank",
            from_entity=f"player_{player_id}",
            to_entity="BANK",
            amount_requested=amount,
            amount_transferred=amount,
            amount_forgiven=0,
            reason=reason,
            card_id=card_id,
            balances_after=self.snapshot_balances(),
        )
        self._entries.append(entry)
        return entry

    def settle_player_debt(
        self,
        debtor_id: int,
        creditor_id: int,
        amount_owed: int,
        reason: str,
        card_id: str | None = None,
        turn: int = 0,
    ) -> LedgerEntry:
        """Settle player-to-player debt with insolvency forgiveness (Bank never covers deficit)."""
        if debtor_id == creditor_id:
            raise ValueError("debtor_id and creditor_id must be distinct.")
        if amount_owed < 0:
            raise ValueError(f"amount_owed must be >= 0, got {amount_owed}.")

        available = self._balances[debtor_id]
        paid = min(available, amount_owed)
        forgiven = amount_owed - paid
        self._balances[debtor_id] -= paid
        self._balances[creditor_id] += paid

        entry = LedgerEntry(
            tx_id=len(self._entries),
            turn=turn,
            tx_type="player_to_player",
            from_entity=f"player_{debtor_id}",
            to_entity=f"player_{creditor_id}",
            amount_requested=amount_owed,
            amount_transferred=paid,
            amount_forgiven=forgiven,
            reason=reason,
            card_id=card_id,
            balances_after=self.snapshot_balances(),
        )
        self._entries.append(entry)
        return entry

    def redistribute_evenly_with_bank_topup(
        self,
        reason: str,
        card_id: str | None = None,
        turn: int = 0,
    ) -> tuple[int, int, list[LedgerEntry]]:
        """Redistribute all players' coins to ceil(total / num_players) via the Bank."""
        total = sum(self._balances.values())
        target = math.ceil(total / self._num_players)
        bank_topup = target * self._num_players - total
        created: list[LedgerEntry] = []

        for pid in range(self._num_players):
            bal = self._balances[pid]
            if bal > target:
                created.append(
                    self.pay_to_bank(
                        player_id=pid,
                        amount=bal - target,
                        reason=reason,
                        card_id=card_id,
                        turn=turn,
                    )
                )
            elif bal < target:
                created.append(
                    self.grant_from_bank(
                        player_id=pid,
                        amount=target - bal,
                        reason=reason,
                        card_id=card_id,
                        turn=turn,
                    )
                )
        return target, bank_topup, created


def _parse_player_entity(entity: str) -> int:
    if not entity.startswith("player_"):
        raise LedgerAuditError(f"Expected player_<id> entity, got '{entity}'.")
    return int(entity.removeprefix("player_"))


class BankerAgent:
    """Deterministic Banker Agent that audits and logs every ledger transition."""

    def __init__(self, num_players: int = 5) -> None:
        self._num_players = num_players
        self._last_audited_tx_index: int = 0
        self._last_audited_balances: dict[int, int] = {pid: 0 for pid in range(num_players)}
        self._audits: list[AuditRecord] = []

    @property
    def audits(self) -> tuple[AuditRecord, ...]:
        return tuple(self._audits)

    def audit_latest_transactions(
        self,
        ledger: BankerLedger,
        step_index: int,
        turn: int,
    ) -> AuditRecord:
        """Independently replay new ledger entries and verify conservation and solvency invariants."""
        entries = ledger.entries
        new_entries = entries[self._last_audited_tx_index :]
        reconstructed = dict(self._last_audited_balances)

        for entry in new_entries:
            if entry.amount_transferred < 0 or entry.amount_forgiven < 0 or entry.amount_requested < 0:
                raise LedgerAuditError(f"Negative transfer amounts in tx {entry.tx_id}.")
            if entry.amount_transferred + entry.amount_forgiven != entry.amount_requested:
                raise LedgerAuditError(
                    f"tx {entry.tx_id}: transferred({entry.amount_transferred}) + "
                    f"forgiven({entry.amount_forgiven}) != requested({entry.amount_requested})."
                )

            if entry.tx_type == "bank_to_player":
                pid = _parse_player_entity(entry.to_entity)
                if entry.from_entity != "BANK" or entry.amount_forgiven != 0:
                    raise LedgerAuditError(f"Invalid bank_to_player entry {entry.tx_id}.")
                reconstructed[pid] += entry.amount_transferred

            elif entry.tx_type == "player_to_bank":
                pid = _parse_player_entity(entry.from_entity)
                if entry.to_entity != "BANK" or entry.amount_forgiven != 0:
                    raise LedgerAuditError(f"Invalid player_to_bank entry {entry.tx_id}.")
                reconstructed[pid] -= entry.amount_transferred

            elif entry.tx_type == "player_to_player":
                debtor = _parse_player_entity(entry.from_entity)
                creditor = _parse_player_entity(entry.to_entity)
                before_sum = reconstructed[debtor] + reconstructed[creditor]
                reconstructed[debtor] -= entry.amount_transferred
                reconstructed[creditor] += entry.amount_transferred
                after_sum = reconstructed[debtor] + reconstructed[creditor]
                if before_sum != after_sum:
                    raise LedgerAuditError(
                        f"tx {entry.tx_id}: player_to_player conservation violated."
                    )
                if entry.amount_forgiven > 0 and reconstructed[debtor] != 0:
                    raise LedgerAuditError(
                        f"tx {entry.tx_id}: debtor {debtor} has {reconstructed[debtor]} coins left "
                        f"despite forgiving {entry.amount_forgiven}."
                    )

            if any(bal < 0 for bal in reconstructed.values()):
                raise LedgerAuditError(f"tx {entry.tx_id}: negative balance detected: {reconstructed}")

            if reconstructed != entry.balances_after:
                raise LedgerAuditError(
                    f"tx {entry.tx_id}: reconstructed balances {reconstructed} != "
                    f"recorded {entry.balances_after}."
                )

        actual_snapshot = ledger.snapshot_balances()
        if reconstructed != actual_snapshot:
            raise LedgerAuditError(
                f"Step {step_index}: audited balances {reconstructed} != ledger {actual_snapshot}."
            )

        self._last_audited_tx_index = len(entries)
        self._last_audited_balances = dict(reconstructed)
        record = AuditRecord(
            audit_id=len(self._audits),
            step_index=step_index,
            turn=turn,
            tx_count=len(new_entries),
            verified=True,
            balances_snapshot=reconstructed,
            notes=f"Verified {len(new_entries)} ledger tx(s) through tx_id={len(entries) - 1 if entries else -1}.",
        )
        self._audits.append(record)
        return record
