# Machi Koro 2 — Deterministic Digital Twin

A deterministic, cheat-proof digital twin of **Machi Koro 2** (2021 ruleset, full 106-card deck: 86 establishments and 20 landmarks) with **$0 runtime cost**, a SHA-256 hash-chained `BankerAgent` ledger with exact `replay_game()` verification, exact-EV persona bots, and a tabletop-faithful web UI supporting **1–5 player** local and online multiplayer.

---

## Core Architecture

* **Deterministic Engine (`engine.py`, `schema.py`, `cards.json`):** Full 106-card *Machi Koro 2* implementation with Pydantic-validated `PlayerAction` schemas, redacted per-seat state views (no RNG or hidden deck leakage), and deterministic `replay_game()` verification.
* **Cryptographic Audit (`banker.py`, `audit_logs.py`):** Every committed action is audited by `BankerAgent` and appended to a SHA-256 hash-chained `.jsonl` log (`prev_hash` -> `entry_hash`), guaranteeing zero-sum conservation and exact replay reproducibility.
* **Tabletop-Faithful Web UI (`index.html`, `server.py`):** Clean browser interface with live turn/event feed, card hover/pin popovers, Business Center click-to-swap, playback pacing (`Step`, `1x`, `2x`, `Instant`), and **no in-game EV calculators, roll advisors, or buy hints** for human seats.
* **Exact-EV Persona Bots (`agents.py`):** Four distinct strategic personas (`TaxCollectorPersona`, `ComboMultiplierPersona`, `LandmarkRusherPersona`, `AdaptiveEVPersona`) using exact 6/36-outcome dice enumeration and counterfactual swap evaluation.

---

## 1–5 Player Multiplayer Support

Launch `server.py` with `--humans N` (`1..5`):

* **`--humans 1` (default):** Solo PvE against 4 persona bots (no invite tokens required).
* **`--humans 2` to `4`:** Mixed human + bot lobbies (e.g., `--humans 2` assigns Seat 0 = Host, Seat 1 = Guest, Seats 2–4 = Persona Bots).
* **`--humans 5`:** Full 5-player human FFA with 0 bots.

### Security & Transport

* **Per-Seat Invite Tokens:** In multiplayer (`--humans 2..5`), the server generates cryptographically random per-seat tokens (`secrets.token_urlsafe(12)`) and validates them with `secrets.compare_digest` on `POST /act` (`403` on missing, invalid, or wrong-seat tokens).
* **Host-Only Reset:** Only Seat 0 can call `POST /reset`, which increments `match_id` while preserving existing `seat_tokens` for seamless rematches.
* **HTTP Polling Sync:** Designed for **$0 Cloudflare Quick Tunnels** (`cloudflared tunnel --url http://localhost:8000`, which do not support SSE). Clients poll `GET /state?since_seq=<int>&token=<str>` every `1200ms`, receiving monotonic `frame_seq` updates (`missed_frames`) and `match_id` reset signals.

---

## 100-Game Deterministic Benchmark

Evaluated across **100 deterministic seeds (`1000..1099`)** with Seat 0 as the `BalancedEVAgent` control (`benchmark_bots.py`):

| Metric (Seats 1–4 Aggregate) | Before | After |
| :--- | :---: | :---: |
| Suboptimal rolls | 870 | **0** |
| Roll EV lost | 1,543.7c | **0.0c** |
| Suboptimal swaps | 9 | **0** |
| Illegal actions | 0 | **0** |
| Average turns per game | 49.02 | **45.72** |
| Control (`BalancedEVAgent`) win rate | 17.0% | **4.0%** |
| `LandmarkRusherPersona` win rate | 3.0% | **20.0%** |
| Final persona win-rate band | — | **20%–33%** |

---

## Key Engineering Lessons Learned

1. **Hash-chained `.jsonl` replay logs make playtesting quantitatively auditable:** Every turn in `Match Logs/*.jsonl` can be independently replayed and audited for coin conservation, roll EV loss, and swap optimality.
2. **Exact 6/36-outcome dice enumeration beats heuristics:** Replacing heuristic dice selection with exact 1-die vs. 2-dice outcome enumeration eliminated all `870` suboptimal rolls and dropped roll EV lost from `1,543.7c` to `0.0c`.
3. **Self-play benchmarks hide human exploits:** In live playtesting, a human in Seat 0 closed 3/3 games in 31–32 turns by exploiting 5-player `Stadium` scaling, 0-coin shielding against coin-hoarding bots, and `Park` kingmaking.
4. **Transport constraints drove a cleaner sync architecture:** Because Cloudflare Quick Tunnels do not support SSE, we built a `frame_seq` + `1200ms` HTTP polling sync with frontend playback cancellation tokens (`playbackCancelToken`).
5. **Hard-boundary file isolation kept all 44/44 pytest tests passing:** Isolating multiplayer changes to `server.py`, `index.html`, and `tests/test_multiplayer.py` preserved all **38** core/server tests alongside **6** new multiplayer integration tests.

---

## Quick Start

### Run the Test Suite
```powershell
pytest -v
```

### Solo PvE (1 Human + 4 Bots)
```powershell
python server.py
# Open http://127.0.0.1:8000
```

### Online Multiplayer (2–5 Humans) over Cloudflare Quick Tunnel
```powershell
python server.py --humans 2
cloudflared tunnel --url http://localhost:8000
```
Copy the `Host (Seat 0)` and `Guest (Seat 1)` invite URLs printed by `server.py`, replacing `http://127.0.0.1:8000` with your `https://<random>.trycloudflare.com` tunnel URL.

### Audit Replay Logs & Run Benchmarks
```powershell
python audit_logs.py
python benchmark_bots.py
```

---

## Roadmap

* **`Park` kingmaking fix:** Prevent `Park` redistribution from handing free landmark-tempo wins to trailing opponents.
* **5-player `Stadium` hate-drafting:** Teach persona bots to value/contest `Stadium` in 5-player lobbies.
* **Seat-rotated benchmarks:** Run 5-seat rotated benchmarks to eliminate Seat 0/turn-order bias.
