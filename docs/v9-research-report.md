# Abel Fullhouse Pokerbot v9 — Research and Tournament Benchmark

**Status: experimental development branch, not yet stronger than the friend's bot.**

## Dataset and method

User-supplied third-party files reviewed privately: `bot.py` (poker-dl v2), `equity_net.npz`, `oppnet.npz`. The friend's code and trained parameters are **not included** in the v9 deliverable or public repository.

All tournament results below are actual **FullHouse engine** games, not toy coin flips. We ran 12 deck seeds and both seat orders in the development sample (24 matches per candidate, max 200 hands per match). Players start with 10,000 chips per match and games can end early after elimination. Match winners and chip deltas are seed-paired, but stochastic policies mean action sequences differ.

The independent holdout used six previously unused seeds, both orders (12 matches per bot, max 400 hands each), and was not used to select the initial heuristics.

## Source-code findings

- Friend's Shadow replay reconstructs **the price, betting street and actions the opponent actually faced**, unlike v8's mostly aggregate fold/aggression counts.
- It applies a situation-conditioned opponent response model with a shrinkage prior and updates **1,326 possible hole-card combinations** after observed actions.
- It compares EVs of check/call, fold, multiple raises and all-in, including likely re-raises, future implied/reverse-implied odds and match survival.
- Its files provide a learned equity model and learned opponent model. Their weights were used for private calibration only.
- In baseline matches, v8 folded preflop 1,708 action events versus 204 from the friend's bot. These are **action counts**, not hand percentages; v8's heads-up defense was conspicuously restrictive.
- A forensic hand showed v9's early prototype calling a flop overbet and large turn bet with two pair against trips. This motivated bet-size-sensitive range tightening and a future-street risk reserve.

## Actual FullHouse results

Each row aggregates independent matches that reset to 10,000 chips per bot; total delta is **not** a single bankroll. A positive delta is better.

| Bot / experiment | Matches | Hands actually played | Match wins | Aggregate chip delta |
|---|---:|---:|---:|---:|
| v8 original — development | 24 | 2,988 | 6 | -135,624 |
| v9 experiment: postflop only | 24 | 3,558 | 6 | -141,252 |
| v9 experiment: heads-up changes only | 24 | 3,214 | 5 | -131,797 |
| v9 experiment: joint range + EV model | 24 | 2,825 | 7 | -99,725 |
| v9 chosen: large-bet correction | 24 | 3,704 | 6 | -101,000 |
| v9 experiment: lighter risk penalty | 24 | 3,534 | 5 | -139,065 |
| v8 original — independent holdout | 12 | 1,715 | 1 | -100,000 |
| v9 chosen — independent holdout | 12 | 1,939 | 2 | -80,000 |

**Findings:** The postflop-only and preflop-only variants failed to give a decisive improvement. The combined range/EV models did better in aggregate, but the friend's bot still won most matches. The selected v9 reduced aggregate chip losses versus v8 in development by 34,624 chips and in independent holdout by 20,000 chips, while still losing a majority of matches. This is noisy evidence, not proof of general superiority.

## Equity-network experiments

### Calibration of the supplied friend's pretrained network

420 random test positions, with 150 Monte Carlo showdown samples per position:

| Street | MAE vs Monte Carlo labels |
|---|---:|
| Preflop | 3.16 percentage points |
| Flop | 2.71 percentage points |
| Turn | 2.75 percentage points |

### New, independently trained network

A small 113-input neural model was trained from random simulations (9,000 training positions, 3,000 held out, 110 showdown simulations per position, 1.32 million showdown samples). On the shared 3,000-position held-out set:

- Independently trained equity net: **9.24 percentage points MAE**.
- Supplied friend's network (comparison only): **3.44 percentage points MAE**.

The independent network was worse and **was not incorporated into v9**. This follows the evidence rather than adding an underperforming model merely to claim deep learning.

## v9 changes

1. Separately estimate opponent fold/call/raise probabilities when **actually facing a bet**, stratified by street and pot odds; shrink low-sample situations toward priors.
2. Reconstruct the public action sequence to attribute moves to the correct betting street and track showdown pressure.
3. Reweight broad opponent ranges as new cards and opponent actions arrive, accounting for bet size and allowing some bluffs.
4. Compare estimated one-street EVs of check, call, fold and pot-relative raises, with opponent reraises and future-street losses approximated.
5. Defend heads-up blinds and open/limp a wider set of hands at mixed frequencies. Keep v8 preflop play for three-plus players.
6. Reset player observations when a new match or a different table roster appears.

No third-party neural model or files are required at runtime; it is one `bot.py` file.

## Verified functionality

- Python syntax compiled.
- Actual 2-player FullHouse matches finished with no logged bot errors or timeouts in the evaluated tournament simulations.
- Four-player FullHouse smoke match (18 hands), no bot errors.
- GitHub Actions also passed source compilation, betting-street replay and shrinkage tests, and heads-up / multiway matches with native eval7.

## Limitations

This version uses heuristic (non-GTO) action-frequency and EV estimates. It has not been trained by reinforcement learning against a broad population of bots. Opponent-history reconstruction is approximate in unusual short-all-in cases. Postflop Monte Carlo can produce uncertain probabilities with limited samples. The tournament benchmark is high-variance, with only 36 matches per compared bot and significant selection risk. The friend has a much stronger pretrained neural equity model; v9 does not reproduce it.

**Do not overwrite your original v8 or merge v9 into `main` solely on these tests.**

## Reproduction on your Mac

```bash
conda activate pokerbot
cd ~/fullhouse-engine
mkdir -p bots/abel-v9
cp ~/Downloads/Abel_v9/bot.py bots/abel-v9/bot.py
python3 sandbox/match.py bots/abel-v9 bots/friend-v2 --hands 400 --seed 42
```

In Shark Arena v2.1, select the entire folder `bots/friend-v2` (to retain `data/`) versus `bots/abel-v9/bot.py`.