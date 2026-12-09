"""Abel Fullhouse Pokerbot v9 — opponent-aware tournament strategy.

Includes v8's mixed positional preflop ranges for multiway tables, with a
special heads-up blind-defense policy; per-street Bayesian opponent ranges;
situation-specific fold/call/raise estimates; Monte Carlo equity; and a
response-aware EV selection that accounts for unusually large bets.

The supplied third-party neural networks are NOT embedded or required.
FullHouse submission: single file named bot.py.
"""
"""The Shark 2.0 — position-aware 6-max poker bot.

Four tiers: crazy, strong, mid, weak. The action mixes below are
GTO-inspired heuristics, NOT exact equilibrium solver frequencies.
No external calls or file access during play.
"""
import random
import time
import math
import eval7
from bisect import bisect_left
from itertools import accumulate
from collections import Counter
from itertools import combinations

BOT_NAME = "Abel Fullhouse Pokerbot v9"
RANKS = "23456789TJQKA"
VALUES = {r: i + 2 for i, r in enumerate(RANKS)}

# Each entry is one of the 169 canonical starting-hand classes.
# The classifications depend on position. Unlisted hands are weak.
RANGES = {
    "UTG": {
        "crazy": "AA KK QQ AKs",
        "strong": "JJ TT 99 88 AQs AJs ATs KQs AKo AQo",
        "mid": "77 66 55 44 33 22 A9s A8s A5s A4s KJs KTs QJs QTs JTs T9s 98s AJo KQo",
    },
    "HJ": {
        "crazy": "AA KK QQ AKs",
        "strong": "JJ TT 99 88 77 AQs AJs ATs A9s KQs KJs AKo AQo AJo KQo",
        "mid": "66 55 44 33 22 A8s A7s A6s A5s A4s A3s A2s KTs K9s QJs QTs Q9s JTs J9s T9s T8s 98s 87s 76s ATo KJo QJo",
    },
    "CO": {
        "crazy": "AA KK QQ AKs",
        "strong": "JJ TT 99 88 77 66 AQs AJs ATs A9s A8s KQs KJs KTs QJs QTs JTs AKo AQo AJo ATo KQo KJo",
        "mid": "55 44 33 22 A7s A6s A5s A4s A3s A2s K9s K8s K7s Q9s Q8s J9s J8s T9s T8s 98s 97s 87s 86s 76s 75s 65s 54s A9o A8o KTo QJo QTo JTo",
    },
    "BTN": {
        "crazy": "AA KK QQ AKs",
        "strong": "JJ TT 99 88 77 66 55 44 AQs AJs ATs A9s A8s A7s A6s A5s A4s A3s A2s KQs KJs KTs K9s QJs QTs Q9s JTs J9s T9s AKo AQo AJo ATo A9o KQo KJo KTo QJo",
        "mid": "33 22 K8s K7s K6s K5s K4s K3s K2s Q8s Q7s Q6s Q5s J8s J7s J6s T8s T7s T6s 98s 97s 96s 87s 86s 85s 76s 75s 74s 65s 64s 54s 53s 43s 32s A8o A7o A6o A5o A4o A3o A2o K9o K8o QTo Q9o JTo J9o T9o 98o",
    },
    "SB": {
        "crazy": "AA KK QQ AKs",
        "strong": "JJ TT 99 88 77 66 55 AQs AJs ATs A9s A8s A7s A6s A5s A4s KQs KJs KTs K9s QJs QTs Q9s JTs J9s T9s AKo AQo AJo ATo A9o KQo KJo KTo",
        "mid": "44 33 22 A3s A2s K8s K7s K6s K5s K4s K3s K2s Q8s Q7s Q6s Q5s J8s J7s J6s T8s T7s 98s 97s 87s 86s 76s 75s 65s 64s 54s 53s 43s A8o A7o A6o A5o A4o A3o A2o K9o K8o QJo QTo Q9o JTo J9o T9o",
    },
    "BB": {
        "crazy": "AA KK QQ AKs",
        "strong": "JJ TT 99 88 77 AQs AJs ATs KQs KJs AKo AQo AJo KQo",
        "mid": "66 55 44 33 22 A9s A8s A7s A6s A5s A4s A3s A2s KTs K9s K8s K7s QJs QTs Q9s Q8s JTs J9s J8s T9s T8s 98s 97s 87s 86s 76s 75s 65s 54s ATo A9o A8o KJo KTo QJo QTo JTo T9o",
    },
}
for position in RANGES:
    for tier in RANGES[position]:
        RANGES[position][tier] = set(RANGES[position][tier].split())

# Build the full set of 169 preflop hand classes.
# Every class missing from crazy / strong / mid is explicitly weak.
ALL_HANDS = set()
for i in range(len(RANKS)):
    for j in range(len(RANKS)):
        if i == j:
            ALL_HANDS.add(RANKS[i] + RANKS[i])
        elif i > j:
            ALL_HANDS.add(RANKS[i] + RANKS[j] + "s")
            ALL_HANDS.add(RANKS[i] + RANKS[j] + "o")

for position in RANGES:
    used = set()
    for tier in ("crazy", "strong", "mid"):
        overlap = used & RANGES[position][tier]
        if overlap:
            raise ValueError("Duplicate hands in " + position + ": " + str(overlap))
        used.update(RANGES[position][tier])
    if not used.issubset(ALL_HANDS):
        raise ValueError("Unknown hand labels in " + position)
    RANGES[position]["weak"] = ALL_HANDS - used
    assert sum(len(RANGES[position][tier]) for tier in ("crazy", "strong", "mid", "weak")) == 169

# Best-effort in-memory history; the engine may restart our process.
# Action logs from the current state remain the reliable source.
OPPONENTS = {}
SEEN_HAND = {}


def hand_code(cards):
    """Return a hand label, e.g. AKs, KJo, 77."""
    a = cards[0][0]
    b = cards[1][0]
    if a == b:
        return a + b
    if VALUES[a] < VALUES[b]:
        a, b = b, a
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return a + b + suited


def get_position(state):
    """Find our position relative to the big blind."""
    players = state.get("players") or []
    seats = sorted(p["seat"] for p in players if isinstance(p.get("seat"), int))
    seat = state.get("seat_to_act")
    if seat not in seats or len(seats) < 2:
        return "UTG"
    bb_seat = None
    for entry in state.get("action_log") or []:
        if entry.get("action") == "big_blind":
            bb_seat = entry.get("seat")
    if bb_seat not in seats:
        return "UTG"
    n = len(seats)
    distance = (seats.index(seat) - seats.index(bb_seat)) % n
    if distance == 0:
        return "BB"
    if distance == n - 1:
        return "SB"
    if distance == n - 2:
        return "BTN"
    if distance == n - 3:
        return "CO"
    if distance == n - 4:
        return "HJ"
    return "UTG"


def hand_strength(cards, position):
    """Return crazy, strong, mid, or weak for this position."""
    h = hand_code(cards)
    ranges = RANGES.get(position, RANGES["UTG"])
    for tier in ("crazy", "strong", "mid", "weak"):
        if h in ranges[tier]:
            return tier
    return "weak"


def big_blind(state):
    """Read the blind from the public hand log."""
    for entry in state.get("action_log") or []:
        if entry.get("action") == "big_blind":
            return max(1, int(entry.get("amount", 0) or 0))
    return max(1, int(state.get("min_raise_to", 200)) // 2)


def hand_history(state):
    """Count prior raises, limps, and our own actions."""
    raises = 0
    limpers = 0
    last_raiser = None
    my_actions = 0
    for entry in state.get("action_log") or []:
        action = entry.get("action")
        if action in ("flop", "turn", "river"):
            break
        if action in ("raise", "all_in"):
            raises += 1
            last_raiser = entry.get("seat")
        if action == "call" and raises == 0:
            limpers += 1
        if entry.get("seat") == state.get("seat_to_act") and action not in ("small_blind", "big_blind"):
            my_actions += 1
    return raises, limpers, last_raiser, my_actions


def observe_opponents(state):
    """Count publicly observed raises, calls, checks and folds."""
    hand = str(state.get("hand_id", "unknown"))
    log = state.get("action_log") or []
    start = SEEN_HAND.get(hand, 0)
    if start > len(log):
        start = 0
    seat_to_id = {}
    for player in state.get("players") or []:
        seat_to_id[player.get("seat")] = player.get("bot_id")
    for entry in log[start:]:
        action = entry.get("action")
        if action == "all_in":
            action = "raise"
        if action not in ("raise", "call", "fold", "check"):
            continue
        if entry.get("seat") == state.get("seat_to_act"):
            continue
        bot_id = seat_to_id.get(entry.get("seat"))
        if bot_id is None:
            continue
        stats = OPPONENTS.setdefault(bot_id, {"raise": 0, "call": 0, "fold": 0, "check": 0})
        stats[action] += 1
    SEEN_HAND[hand] = len(log)
    if len(SEEN_HAND) > 400:
        SEEN_HAND.clear()
    if len(OPPONENTS) > 100:
        OPPONENTS.clear()


def opponent_aggression(state, seat):
    """Estimate aggression, shrinking small samples toward 40%."""
    for p in state.get("players") or []:
        if p.get("seat") == seat:
            stats = OPPONENTS.get(p.get("bot_id"), {})
            total = sum(stats.values())
            return (stats.get("raise", 0) + 4) / (total + 10)
    return 0.4


def choose(options):
    """Weighted random choice from [(action, probability), ...]."""
    x = random.random() * sum(weight for action, weight in options)
    for action, weight in options:
        x -= weight
        if x < 0:
            return action
    return options[-1][0]


def act(state, action, bb, size=2.5):
    """Convert a chosen strategy action to a valid FullHouse action."""
    owed = int(state.get("amount_owed", 0))
    stack = int(state.get("your_stack", 0))
    if action == "fold":
        return {"action": "check"} if owed == 0 else {"action": "fold"}
    if action == "call":
        return {"action": "check"} if owed == 0 else {"action": "call"}
    if action == "check":
        return {"action": "check"} if owed == 0 else {"action": "fold"}
    if action == "all_in":
        return {"action": "all_in"}
    if action == "raise":
        if stack <= owed or stack <= 0:
            return {"action": "call"} if owed else {"action": "check"}
        current = int(state.get("current_bet", 0))
        if state.get("street") != "preflop":
            target = current + int(size * bb)
        elif current <= bb:
            target = int(size * bb)
        else:
            target = int(size * current)
        minimum = int(state.get("min_raise_to", 0))
        maximum = stack + int(state.get("your_bet_this_street", 0))
        if maximum <= minimum or target >= maximum:
            return {"action": "all_in"}
        return {"action": "raise", "amount": max(minimum, target)}
    return {"action": "check"} if owed == 0 else {"action": "fold"}


# Weak hands are included in every position's 169-hand partition above.
# They are playable only with SMALL, situation-dependent mixing frequencies.
# Rates are starting heuristics for benchmarking, not solved GTO frequencies.
WEAK_OPEN_BASE = {"UTG": 0.003, "HJ": 0.010, "CO": 0.026,
                  "BTN": 0.050, "SB": 0.036, "BB": 0.000}


def weak_hand_quality(hand):
    """0..1: prefer suited, connected, high-card and near-boundary hands."""
    if len(hand) == 2:
        return 0.80
    high, low = VALUES[hand[0]], VALUES[hand[1]]
    gap = max(0, high - low - 1)
    quality = 0.10 + 0.26 * (hand.endswith("s")) + 0.22 * (gap == 0)
    quality += 0.11 * (gap == 1) + 0.16 * (high == 14)
    quality += 0.09 * (high >= 12) + 0.09 * (low >= 8)
    return min(1.0, quality)


def weak_preflop_action(state, position, bb, effective, raises,
                        limpers, last_raiser, my_actions, size):
    """Mix weak starts conservatively; preserve free BB checks.

    Low frequency opens protect against being too predictable. A small
    amount of BB/BTN/SB defense against modest single raises protects
    against loose blind steals. Do not defend costly multi-raises.
    """
    owed = int(state.get("amount_owed", 0))
    stack = int(state.get("your_stack", 0))
    hand = hand_code(state["your_cards"])
    quality = weak_hand_quality(hand)
    depth = effective / max(1, bb)

    # In the big blind, a free flop is always preferable to folding.
    if owed == 0 and position == "BB":
        return {"action": "check"}

    # With short stacks, don't invest chips with speculative weak hands.
    if depth <= 12 or stack <= 0:
        return act(state, "fold", bb)

    style = None
    for player in state.get("players", []):
        if player.get("seat") == last_raiser:
            style = player_style(player.get("bot_id"))
            break
    # Evidence that the raiser's range is wide; shrink to the population
    # prior until there have been enough observed hands.
    loose = (style is not None and style["observations"] >= 12
             and style["looseness"] > 0.49)
    tight = (style is not None and style["observations"] >= 12
             and style["looseness"] < 0.30)

    if raises >= 2:
        return act(state, "fold", bb)

    if raises == 1:
        # Calling when price is cheap and position is favorable. The full
        # postflop equity model handles decisions after the flop.
        if position not in ("BB", "BTN", "SB"):
            return act(state, "fold", bb)
        if owed > 3 * bb or owed > 0.07 * effective or my_actions > 0:
            return act(state, "fold", bb)
        pot = max(1, int(state.get("pot", 0)))
        required = owed / (pot + owed)
        base = {"BB": 0.12, "BTN": 0.040, "SB": 0.020}[position]
        frequency = base * (0.50 + quality)
        frequency *= 1.65 if loose else (0.50 if tight else 1.0)
        if required > 0.32:
            frequency *= 0.35
        # Ultra-rare light 3-bet as a positional bluff with good blockers;
        # never take this line against large raises or all-ins.
        bluff_raise = (position in ("BB", "BTN") and quality >= 0.62
                       and owed <= 2.5 * bb and not tight and depth >= 35)
        if bluff_raise and random.random() < 0.009:
            return act(state, "raise", bb, 3.0)
        return act(state, "call" if random.random() < min(0.25, frequency)
                   else "fold", bb)

    # No raise: opening weak hands occurs mainly on CO/BTN/SB.
    # Don't invest more if we already voluntarily acted this hand.
    if my_actions:
        return act(state, "fold", bb)
    rate = WEAK_OPEN_BASE[position] * (0.45 + quality)
    if limpers:
        rate *= 0.52
    if depth < 22:
        rate *= 0.40
    if position == "BTN":
        # Favor attacking blinds which demonstrably fold often.
        blinds = [p for p in state.get("players", [])
                  if p.get("seat") != state.get("seat_to_act")
                  and not p.get("is_folded")]
        known = [player_style(p.get("bot_id")) for p in blinds]
        if known and all(k["observations"] >= 12 for k in known):
            rate *= 1.30 if sum(k["fold"] for k in known) / len(known) > 0.48 else 1.0
    return act(state, "raise" if random.random() < min(0.075, rate)
               else "fold", bb, size)


def preflop(state):
    """Use position, tier, stack depth and prior raises for mixed actions."""
    position = get_position(state)
    tier = hand_strength(state["your_cards"], position)
    bb = big_blind(state)
    stack = int(state.get("your_stack", 0))
    owed = int(state.get("amount_owed", 0))
    effective = stack
    for p in state.get("players") or []:
        if p.get("seat") != state.get("seat_to_act") and not p.get("is_folded"):
            if p.get("stack") is not None:
                effective = min(effective, int(p["stack"]) + int(p.get("bet_this_street", 0)))
    depth = effective / bb
    raises, limpers, last_raiser, my_actions = hand_history(state)
    size = 2.3 if position in ("CO", "BTN") else 2.5
    if position == "SB":
        size = 3.0
    size += min(3, limpers)

    if tier == "weak":
        return weak_preflop_action(state, position, bb, effective, raises,
                                   limpers, last_raiser, my_actions, size)

    # Short stacks: avoid speculative calls; raise/shove stronger ranges.
    if depth <= 12:
        if tier == "crazy":
            return {"action": "all_in"}
        if tier == "strong":
            options = [("all_in", 0.80), ("call", 0.20)] if raises else [("all_in", 0.90), ("raise", 0.10)]
            return act(state, choose(options), bb, size)
        if tier == "mid" and not raises and position in ("CO", "BTN", "SB"):
            return act(state, choose([("all_in", 0.25), ("raise", 0.30), ("fold", 0.45)]), bb, size)
        return act(state, "fold", bb)

    if raises:
        # Facing 3-bets and 4-bets needs tighter continuing ranges.
        if raises >= 2:
            if tier == "crazy":
                options = [("raise", 0.75), ("call", 0.25)]
            elif tier == "strong" and hand_code(state["your_cards"]) in ("JJ", "TT", "AKo", "AQs") and owed < stack * 0.25:
                options = [("call", 0.55), ("raise", 0.15), ("fold", 0.30)]
            else:
                options = [("fold", 1.0)]
        else:
            aggression = opponent_aggression(state, last_raiser)
            if tier == "crazy":
                options = [("raise", 0.85), ("call", 0.15)]
            elif tier == "strong":
                options = [("raise", 0.30), ("call", 0.55), ("fold", 0.15)]
            elif tier == "mid" and (position in ("BTN", "BB", "CO") or aggression > 0.55):
                options = [("raise", 0.10), ("call", 0.35), ("fold", 0.55)]
            else:
                options = [("fold", 1.0)]
            if owed > max(5 * bb, stack * 0.20) and tier != "crazy":
                options = [("call", 0.15), ("fold", 0.85)] if tier == "strong" else [("fold", 1.0)]
        return act(state, choose(options), bb, 3.0)

    # No raise: raise-first-in rather than limping weak holdings.
    if tier == "crazy":
        options = [("raise", 0.95), ("call", 0.05)]
    elif tier == "strong":
        options = [("raise", 0.93), ("call", 0.07)]
    elif tier == "mid":
        play = {"UTG": 0.55, "HJ": 0.65, "CO": 0.78, "BTN": 0.88, "SB": 0.72, "BB": 0.35}[position]
        if limpers:
            play = min(0.95, play + 0.06)
        if my_actions:
            play *= 0.70
        options = [("raise", play), ("fold", 1 - play)]
    else:
        options = [("fold", 1.0)]
    return act(state, choose(options), bb, size)


def rank_five(cards):
    """Return a tuple ordering 5-card hands by strength and kickers."""
    ranks = sorted((VALUES[c[0]] for c in cards), reverse=True)
    counts = Counter(ranks)
    flush = len({c[1] for c in cards}) == 1
    unique = sorted(set(ranks), reverse=True)
    if 14 in unique:
        unique.append(1)
    straight = 0
    for i in range(len(unique) - 4):
        if unique[i] - unique[i + 4] == 4:
            straight = unique[i]
            break
    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    if straight and flush:
        return (8, straight)
    if groups[0][0] == 4:
        return (7, groups[0][1], groups[1][1])
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *ranks)
    if straight:
        return (4, straight)
    if groups[0][0] == 3:
        return (3, groups[0][1], *sorted((x for x in ranks if x != groups[0][1]), reverse=True))
    if groups[0][0] == 2 and groups[1][0] == 2:
        high = max(groups[0][1], groups[1][1])
        low = min(groups[0][1], groups[1][1])
        return (2, high, low, max(x for x in ranks if x not in (high, low)))
    if groups[0][0] == 2:
        return (1, groups[0][1], *sorted((x for x in ranks if x != groups[0][1]), reverse=True))
    return (0, *ranks)


def made_hand(cards):
    """Find the best category from all combinations of five cards."""
    if len(cards) < 5:
        return 0
    return max(rank_five(c) for c in combinations(cards, 5))[0]



# ---------------------------------------------------------------------------
# Postflop v4: broad opponent ranges, measured equity and mixed betting.
# The ORIGINAL preflop() above is deliberately left unchanged.
# No disk access, web requests or imported heavyweight ML libraries.
# ---------------------------------------------------------------------------
SUITS = "shdc"
DECK = tuple(r + suit for r in RANKS for suit in SUITS)
CARD = {code: eval7.Card(code) for code in DECK}
HOLES = tuple((DECK[i], DECK[j], hand_code((DECK[i], DECK[j])))
              for i in range(52) for j in range(i + 1, 52))
PLAYER_STATS = {}
ACTIVE_IDS = set()
HISTORY_TAIL = []
HISTORY_HANDS = set()
MATCH_KEY = None
EQUITY_BUDGET_SECONDS = 0.80    # Leave room for evaluation, IPC and the engine's 2s limit.
MAX_MONTE_CARLO = 550


def new_player_stats():
    return {"hands": 0, "vpip": 0, "pfr": 0, "raises": 0,
            "calls": 0, "folds": 0, "checks": 0, "actions": 0}


def learn_table(state):
    """Match-level learning from public match_action_log, never hidden cards.

    The engine provides a rolling window of 200 actions; overlap it with the
    previous snapshot to avoid recounting actions. Newly seated bot_ids get
    an empty profile; departed players are dropped.
    """
    global PLAYER_STATS, ACTIVE_IDS, HISTORY_TAIL, HISTORY_HANDS, MATCH_KEY
    hand_id = str(state.get("hand_id", ""))
    key = hand_id.rsplit("_h", 1)[0] if "_h" in hand_id else hand_id
    if key != MATCH_KEY:
        PLAYER_STATS, ACTIVE_IDS, HISTORY_TAIL, HISTORY_HANDS = {}, set(), [], set()
        MATCH_KEY = key
    table = {p["bot_id"] for p in state.get("players", []) if p.get("bot_id") is not None}
    if table != ACTIVE_IDS:
        PLAYER_STATS = {k: PLAYER_STATS.get(k, new_player_stats()) for k in table}
        HISTORY_HANDS = {k for k in HISTORY_HANDS if k[1] in table and k[1] in ACTIVE_IDS}
        ACTIVE_IDS = table

    entries = state.get("match_action_log") or []
    overlap = 0
    for n in range(min(len(entries), len(HISTORY_TAIL)), 0, -1):
        if HISTORY_TAIL[-n:] == entries[:n]:
            overlap = n
            break
    new_entries = entries[overlap:]
    HISTORY_TAIL = list(entries)
    for entry in new_entries:
        bot_id, move = entry.get("bot_id"), entry.get("action")
        if bot_id not in table or move not in ("raise", "all_in", "call", "fold", "check"):
            continue
        st = PLAYER_STATS[bot_id]
        st["actions"] += 1
        st[{"raise": "raises", "all_in": "raises", "call": "calls",
            "fold": "folds", "check": "checks"}[move]] += 1
        # The first decision per hand is a preflop decision in the normal
        # match runner. This can be partial if the rolling log was truncated.
        hand_key = (entry.get("hand_num"), bot_id)
        if hand_key not in HISTORY_HANDS:
            HISTORY_HANDS.add(hand_key)
            st["hands"] += 1
            if move in ("raise", "all_in", "call"):
                st["vpip"] += 1
            if move in ("raise", "all_in"):
                st["pfr"] += 1


def player_style(bot_id):
    """Prior-shrunk estimates prevent extreme reads from small samples."""
    st = PLAYER_STATS.get(bot_id, new_player_stats())
    n, actions = st["hands"], st["actions"]
    return {
        "looseness": (st["vpip"] + 9) / (n + 20),      # prior ~45%
        "pfr": (st["pfr"] + 4) / (n + 20),
        "aggression": (st["raises"] + 3) / (actions + 10),
        "fold": (st["folds"] + 3) / (actions + 10),
        "observations": n,
    }


def current_actions(state, seat):
    return [e for e in state.get("action_log", [])
            if e.get("seat") == seat
            and e.get("action") in ("raise", "all_in", "call", "check", "fold")]


def hand_prior(code):
    """Wide preflop prior for opponent holdings (not our own tight ranges)."""
    if len(code) == 2:  # pocket pair
        return 2.2 + 0.12 * (VALUES[code[0]] - 2)
    high, low = VALUES[code[0]], VALUES[code[1]]
    value = 0.80 + 0.07 * (high - 8) + 0.035 * (low - 6)
    if code.endswith("s"):
        value += 0.30
    if high - low == 1:
        value += 0.27
    if high == 14:
        value += 0.25
    return max(0.30, value)


def made_category(cards):
    name = eval7.handtype(eval7.evaluate([CARD[c] for c in cards])).lower()
    if "straight flush" in name:
        return 8
    if "quads" in name or "four" in name:
        return 7
    if "full house" in name:
        return 6
    if name == "flush":
        return 5
    if name == "straight":
        return 4
    if "three" in name or "trip" in name:
        return 3
    if "two pair" in name:
        return 2
    if "pair" in name:
        return 1
    return 0


def draw_potential(cards, board_len):
    if board_len >= 5:
        return 0
    suits = Counter(c[1] for c in cards)
    ranks = {VALUES[c[0]] for c in cards}
    if 14 in ranks:
        ranks.add(1)
    flush = max(suits.values()) >= 4
    straight = any(sum(v in ranks for v in range(start, start + 5)) >= 4
                   for start in range(1, 11))
    return int(flush) + int(straight)


def weighted_range(state, player, blocked):
    """Weighted candidate hole cards. No legal combination is excluded."""
    style = player_style(player["bot_id"])
    acts = current_actions(state, player["seat"])
    last = acts[-1].get("action") if acts else None
    raise_count = sum(a.get("action") in ("raise", "all_in") for a in acts)
    call_count = sum(a.get("action") == "call" for a in acts)
    # Blind completions may account for one call; later calls add evidence
    # of a made hand or a draw without ruling out any bluff or weak hand.
    repeat_calls = max(0, call_count - 1)
    bb = big_blind(state)
    max_bet = max((int(a.get("amount") or 0) for a in acts
                   if a.get("action") in ("raise", "all_in")), default=0)
    board = list(state.get("community_cards", []))
    pos = get_position(state) if player["seat"] == state.get("seat_to_act") else None
    # Position is only a light adjustment; ranges remain intentionally broad.
    bb_seat = next((e.get("seat") for e in state.get("action_log", [])
                    if e.get("action") == "big_blind"), None)
    if bb_seat is not None:
        seats = sorted(p["seat"] for p in state.get("players", []))
        relative = (seats.index(player["seat"]) - seats.index(bb_seat)) % len(seats)
        early = len(seats) >= 4 and relative <= len(seats) - 4 and relative != 0
    else:
        early = False
    looseness = max(-0.3, min(0.55, style["looseness"] - 0.45))
    aggressive = style["aggression"]
    candidates, weights = [], []
    for a, b, label in HOLES:
        if a in blocked or b in blocked:
            continue
        strength = hand_prior(label)
        # Preserve weak and unusual hands: no tiny 0.025 prior.
        weight = max(0.15, strength * (1 + looseness * (1.3 if strength < 1.1 else 0.4)))
        if early:
            weight *= 0.82 if strength < 1.05 else 1.08
        if raise_count:
            weight *= max(0.26, 0.85 + 0.26 * (strength - 1.0))
            weight *= max(0.35, 1 + 0.22 * (raise_count - 1) * (strength - 1.0))
            weight *= 0.85 + 0.50 * aggressive
        # Size of the largest raise contributes continuously to strength
        # rather than jumping abruptly when it crosses seven blinds.
        if max_bet:
            pressure = math.tanh(max_bet / max(1.0, 5.0 * bb))
            weight *= max(0.48, 1.0 + 0.18 * pressure * (strength - 1.15))
        if last == "call":
            weight *= 0.90 if strength > 2.0 else 1.07
        if board and last in ("raise", "all_in", "call"):
            category = made_category((a, b) + tuple(board))
            draws = draw_potential((a, b) + tuple(board), len(board))
            if last in ("raise", "all_in"):
                weight *= (0.65 + 0.32 * min(4, category) + 0.23 * draws)
            else:
                weight *= (0.68 + 0.26 * min(3, category) + 0.23 * draws)
            if repeat_calls:
                # A player who calls on multiple streets is unlikely to
                # hold complete air, especially when the board is dry.
                strength_factor = (0.78 if category == 0 and not draws
                                   else 1.04 + 0.17 * min(3, category)
                                   + 0.12 * draws)
                weight *= strength_factor ** min(3, repeat_calls)
        candidates.append((a, b))
        weights.append(max(0.0001, weight))
    return candidates, list(accumulate(weights))


def sample_hole(rng, dead):
    """Weighted sampling without sharing cards among opponents."""
    candidates, cumulative = rng
    if not candidates:
        return None
    for _ in range(24):
        index = bisect_left(cumulative, random.random() * cumulative[-1])
        a, b = candidates[min(index, len(candidates) - 1)]
        if a not in dead and b not in dead:
            return (a, b)
    # Rare multiway collision fallback keeps ranges valid.
    valid = [combo for combo in candidates if combo[0] not in dead and combo[1] not in dead]
    return random.choice(valid) if valid else None


def showdown_equity(state):
    """Estimate probability of winning (split pots counted proportionally).

    Loop in batches until the CPU budget expires, to use remaining time.
    The limit is below the engine's 2-second decision deadline.
    """
    board = tuple(state.get("community_cards", []))
    hero = tuple(state["your_cards"])
    villains = [p for p in state.get("players", [])
                if p.get("seat") != state.get("seat_to_act") and not p.get("is_folded")]
    if not villains:
        return 1.0, 0, 0.0
    deadline = time.perf_counter() + EQUITY_BUDGET_SECONDS
    blocked = set(hero + board)
    ranges = [weighted_range(state, p, blocked) for p in villains]
    hero_obj = [CARD[c] for c in hero]
    board_obj = [CARD[c] for c in board]
    # Spend more simulations on heads-up; multiway outcomes cost more to assess.
    cap = min(MAX_MONTE_CARLO, 550 if len(villains) == 1
              else 380 if len(villains) == 2 else 260)
    win_equity, trials = 0.0, 0
    while trials < cap and time.perf_counter() < deadline:
        for _ in range(min(32, cap - trials)):
            dead = set(blocked)
            opponents = []
            for rng in ranges:
                hole = sample_hole(rng, dead)
                if hole is None:
                    break
                opponents.append(hole)
                dead.update(hole)
            if len(opponents) != len(villains):
                continue
            future = random.sample([x for x in DECK if x not in dead], 5 - len(board))
            full_board = board_obj + [CARD[x] for x in future]
            hero_score = eval7.evaluate(hero_obj + full_board)
            villain_scores = [eval7.evaluate([CARD[x], CARD[y]] + full_board)
                              for x, y in opponents]
            best = max([hero_score] + villain_scores)
            if hero_score == best:
                win_equity += 1 / (1 + sum(score == hero_score for score in villain_scores))
            trials += 1
        if time.perf_counter() >= deadline:
            break
    if not trials:
        return 0.0, 0, 1.0
    equity = win_equity / trials
    uncertainty = math.sqrt(max(0.0001, equity * (1 - equity)) / trials)
    return equity, trials, uncertainty


def raise_to(state, fraction):
    """Offer a legal TOTAL street bet, never a raise-by amount."""
    stack = int(state.get("your_stack", 0))
    owed = int(state.get("amount_owed", 0))
    own_bet = int(state.get("your_bet_this_street", 0))
    max_to = own_bet + stack
    min_to = int(state.get("min_raise_to", 0))
    if stack <= owed or max_to < min_to:
        return None
    base = int(state.get("current_bet", 0))
    target = max(min_to, base + int(max(1, int(state.get("pot", 0))) * fraction))
    if target > max_to:
        target = max_to
    if target <= base:
        return None
    if target == max_to:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def mixed_choice(candidates, temperature):
    """Entropy-regularized action selection from [({action}, EV)].

    Exp((EV - max_EV)/temperature) assigns most weight to profitable actions
    but retains several plausible choices to reduce predictability.
    """
    ceiling = max(v for _, v in candidates)
    weights = [math.exp(max(-25, (v - ceiling) / max(1.0, temperature)))
               for _, v in candidates]
    total = sum(weights)
    x = random.random() * total
    for (action, _), w in zip(candidates, weights):
        x -= w
        if x <= 0:
            return action
    return candidates[-1][0]


# V6 uses a new, board-relative hand grade at every street: it does not
# carry the preflop crazy/strong/mid/weak tier into postflop decisions.
CHECKED_STREETS = set()
CHECKED_HAND = None


def current_hand_resistance(state):
    """Public calls and raises observed in this hand (approximate)."""
    me = state["seat_to_act"]
    other = [p for p in state.get("players", [])
             if p["seat"] != me and not p.get("is_folded")]
    my_actions = current_actions(state, me)
    opp_actions = [a for p in other for a in current_actions(state, p["seat"])]
    calls = sum(a["action"] == "call" for a in opp_actions)
    raises = sum(a["action"] in ("raise", "all_in") for a in opp_actions)
    my_bets = sum(a["action"] in ("raise", "all_in") for a in my_actions)
    return calls, raises, my_bets


def stage_postflop(state):
    return {"flop": 0, "turn": 1, "river": 2}.get(state.get("street"), 0)


def board_relative_report(hero, board):
    """Exact CURRENT-BOARD rank against all legal opponent hole-card combos.

    percentile = fraction of opponent holes we currently beat plus half
    ties. nut = no opponent can beat us on the current board. This is NOT
    the probability of winning after future cards: Monte Carlo handles that.
    """
    blocked = set(hero + board)
    b = [CARD[x] for x in board]
    h = [CARD[x] for x in hero]
    our_score = eval7.evaluate(h + b)
    wins = ties = total = 0
    best = our_score
    for a, c, _ in HOLES:
        if a in blocked or c in blocked:
            continue
        score = eval7.evaluate([CARD[a], CARD[c]] + b)
        total += 1
        wins += score < our_score
        ties += score == our_score
        if score > best:
            best = score
    return {
        "percentile": (wins + 0.5 * ties) / max(1, total),
        "ahead_fraction": (total - wins - ties) / max(1, total),
        "nuts": our_score >= best,
        "category": made_category(tuple(hero) + tuple(board)),
    }


def real_draw_outs(hero, board):
    """One-card straight/flush completion outs involving a hero hole card.

    Excludes board-only four-flush/four-straight situations. It intentionally
    omits speculative backdoor draws and does not overcount overlapping outs.
    """
    if len(board) >= 5 or made_category(tuple(hero) + tuple(board)) >= 4:
        # A made straight/flush/full house is not an unmade semi-bluff draw.
        return 0, 0.0
    all_cards = hero + board
    blocked = set(all_cards)
    ranks = {VALUES[x[0]] for x in all_cards}
    if 14 in ranks:
        ranks.add(1)
    hero_ranks = {VALUES[x[0]] for x in hero}
    if 14 in hero_ranks:
        hero_ranks.add(1)
    suits = Counter(x[1] for x in all_cards)
    flush_suits = {s for s, n in suits.items()
                   if n == 4 and any(c[1] == s for c in hero)}
    missing_straight_ranks = set()
    for lo in range(1, 11):
        run = set(range(lo, lo + 5))
        present = run & ranks
        if len(present) == 4 and present & hero_ranks:
            missing_straight_ranks |= run - present
    outs = set()
    for candidate in DECK:
        if candidate in blocked:
            continue
        val = VALUES[candidate[0]]
        if val == 14:
            val = 1 if 1 in missing_straight_ranks else 14
        if candidate[1] in flush_suits or val in missing_straight_ranks:
            # One card must actually complete the corresponding straight
            # or flush on the full five/six-card snapshot.
            cat = made_category(tuple(hero) + tuple(board) + (candidate,))
            if cat >= 4:
                outs.add(candidate)
    n = 52 - len(blocked)
    k = len(outs)
    if not k or not n:
        return 0, 0.0
    if len(board) == 4:
        prob = k / n
    else:
        prob = 1 - ((n - k) * (n - k - 1)) / (n * (n - 1))
    return k, max(0.0, min(1.0, prob))


def hand_evaluation(state):
    """Revalue hero after each new card: relative rank, nut distance, trend."""
    hero = list(state["your_cards"])
    board = list(state.get("community_cards", []))
    now = board_relative_report(hero, board)
    if len(board) > 3:
        previous = board_relative_report(hero, board[:-1])
        now["improvement"] = now["percentile"] - previous["percentile"]
    else:
        now["improvement"] = 0.0
    now["draw_outs"], now["draw_probability"] = real_draw_outs(hero, board)
    # This is a POSTFLOP grade, not a reuse of preflop hand classes.
    p = now["percentile"]
    now["grade"] = ("nuts" if now["nuts"] else
                    "near_nuts" if p >= 0.975 else
                    "strong" if p >= 0.90 else
                    "medium" if p >= 0.75 else
                    "marginal" if p >= 0.55 else "air")
    return now


def pot_bet(state, fraction):
    """Bet 1/2 or 2/3 pot ±5%, returning TOTAL street bet for FullHouse."""
    if int(state.get("amount_owed", 0)) > 0:
        return None
    own = int(state.get("your_bet_this_street", 0))
    max_to = own + int(state.get("your_stack", 0))
    min_to = int(state.get("min_raise_to", 0))
    base = int(state.get("current_bet", 0))
    invest = max(1, round(int(state.get("pot", 0)) * fraction
                          * random.uniform(0.95, 1.05)))
    target = max(min_to, base + invest)
    # No unsolicited all-in overbet; checking is better than forced oversize.
    if target >= max_to or target <= base:
        return None
    return {"action": "raise", "amount": target}


def pot_reraise(state, multiple=2.5):
    """Reraise to about 2.5x opponent's TOTAL street bet, ±4%."""
    owed = int(state.get("amount_owed", 0))
    current = int(state.get("current_bet", 0))
    if owed <= 0 or current <= 0:
        return None
    max_to = int(state.get("your_bet_this_street", 0)) + int(state.get("your_stack", 0))
    target = max(int(state.get("min_raise_to", 0)),
                 round(multiple * current * random.uniform(0.96, 1.04)))
    if target >= max_to or target <= current:
        return None
    return {"action": "raise", "amount": target}


def calibrated_fold_chance(state, opponents, resistance):
    """A modest fold estimate, discounted for repeated opponent calls.

    Generic fold frequency is not fold-to-bet frequency; neutral prior
    and caps avoid optimistic automatic bluffs.
    """
    probabilities = []
    for p in opponents:
        if p.get("is_all_in"):
            # A committed player cannot fold to additional betting.
            probabilities.append(0.0)
            continue
        st = player_style(p["bot_id"])
        sample = min(1.0, st["observations"] / 35)
        f = 0.23 * (1 - sample) + min(0.55, st["fold"]) * sample
        f *= 0.76 ** min(4, resistance)
        probabilities.append(max(0.06, min(0.55, f)))
    return math.prod(probabilities) if probabilities else 0.0


def board_danger(board, hero):
    """Visible flush/straight texture and whether hero blocks the flush."""
    suits = Counter(c[1] for c in board)
    max_suit = max(suits.values()) if suits else 0
    dominant = next((s for s, n in suits.items() if n == max_suit), None)
    hero_flush_blocker = dominant is not None and any(c[1] == dominant for c in hero)
    ranks = {VALUES[c[0]] for c in board}
    if 14 in ranks:
        ranks.add(1)
    straight_texture = max((sum(x in ranks for x in range(lo, lo + 5))
                            for lo in range(1, 11)), default=0)
    return {
        "four_flush": max_suit >= 4 and not hero_flush_blocker,
        "three_flush": max_suit >= 3 and not hero_flush_blocker,
        "four_straight": straight_texture >= 4,
    }


def bounded(x, low=0.0, high=1.0):
    """Clamp probability/score with explicit bounds."""
    return max(low, min(high, float(x)))


def smooth_probability(value, midpoint, width):
    """A continuous response curve instead of a step threshold.

    width controls how gradually frequency changes around midpoint. These
    scales are tunable strategy parameters, not GTO equilibrium frequencies.
    """
    z = bounded((value - midpoint) / max(0.0001, width), -25, 25)
    return 1.0 / (1.0 + math.exp(-z))


def board_risk(report, board, hero):
    """Penalty for a wet board, softened when holding the current nuts."""
    texture = board_danger(board, hero)
    risk = (0.25 * texture["three_flush"] +
            0.43 * texture["four_flush"] +
            0.24 * texture["four_straight"])
    if report["nuts"]:
        risk *= 0.30
    return bounded(risk)


def thin_value_profile(state, report, equity, resistance):
    """Smooth heads-up thin value score, informed by range equity and texture.
    As before, betting an apparent two pair without any heart on a
    four-heart board is NOT an automatic thin-value opportunity.
    """
    hero, board = state["your_cards"], state["community_cards"]
    texture = board_danger(board, hero)
    active = [p for p in state.get("players", [])
              if p["seat"] != state["seat_to_act"] and not p.get("is_folded")]
    if len(active) != 1 or report["category"] < 1:
        return 0.0
    if texture["four_flush"] or texture["four_straight"]:
        return 0.0
    pct = report["percentile"]
    combined = 0.53 * pct + 0.47 * equity
    chance = (0.72 * smooth_probability(combined, 0.70, 0.074)
              * smooth_probability(equity, 0.57, 0.07))
    if report["category"] == 1:
        chance *= 0.48
    if texture["three_flush"]:
        chance *= 0.50
    chance *= math.exp(-0.33 * resistance)
    return bounded(chance, 0.0, 0.76)


def postflop_context(state):
    """One shared state for all postflop choices.

    Board percentile, Monte Carlo equity, draw outs, opponent adaptation,
    sampling uncertainty, stack pressure and board texture are computed
    once and passed to the betting, bluffing and check-raise policies.
    """
    equity, trials, error = showdown_equity(state)
    report = hand_evaluation(state)
    hero = state["your_cards"]
    board = state["community_cards"]
    opponents = [p for p in state.get("players", [])
                 if p.get("seat") != state.get("seat_to_act") and
                 not p.get("is_folded")]
    pot = max(1, int(state.get("pot", 0)))
    stack = int(state.get("your_stack", 0))
    cost = min(stack, max(0, int(state.get("amount_owed", 0))))
    calls, raises, my_bets = current_hand_resistance(state)
    resistance = max(0, calls - 1) + max(0, raises - 1)
    stage = stage_postflop(state)
    risk = board_risk(report, board, hero)
    conservative = bounded(equity - (0.55 + 0.2 * stage / 2) * error
                           - 0.009 * max(0, len(opponents) - 1))
    top = max(VALUES[x[0]] for x in board)
    underpair = (hero[0][0] == hero[1][0]
                 and VALUES[hero[0][0]] < top
                 and report["category"] <= 1)
    board_pair = any(board[i][0] == board[j][0]
                     for i in range(len(board))
                     for j in range(i + 1, len(board)))
    touching_board = any(a[0] == b[0] for a in hero for b in board)
    board_only_pair = board_pair and not touching_board and hero[0][0] != hero[1][0]
    return {
        "equity": equity, "conservative": conservative, "error": error,
        "trials": trials, "report": report, "pot": pot, "stack": stack,
        "cost": cost, "stage": stage, "risk": risk, "opponents": opponents,
        "resistance": resistance, "raises": raises, "my_bets": my_bets,
        "fold_probability": calibrated_fold_chance(state, opponents, resistance),
        "underpair": underpair, "board_only_pair": board_only_pair,
        "touching_board": touching_board, "spr": stack / pot,
    }


def value_bet_probability(state, ctx):
    """Smooth value frequency from current equity and relative board rank."""
    r, eq = ctx["report"], ctx["conservative"]
    if r["category"] == 0 or ctx["underpair"] or ctx["board_only_pair"]:
        return 0.0
    pct = r["percentile"]
    confidence = 0.58 * eq + 0.42 * pct
    confidence -= (0.05 * ctx["risk"] +
                   0.028 * min(3, ctx["resistance"]))
    p = (0.81 * smooth_probability(confidence, 0.69, 0.065)
         * smooth_probability(eq, 0.55, 0.075))
    p = max(p, thin_value_profile(state, r, eq, ctx["resistance"]))
    if r["category"] == 1:
        p *= 0.57
    p *= (1 - 0.28 * ctx["risk"])
    p *= math.exp(-0.27 * min(4, ctx["my_bets"]))
    p *= math.exp(-0.21 * min(4, ctx["resistance"]))
    p *= bounded(1 + 1.2 * r["improvement"], 0.75, 1.20)
    # Smaller stack-to-pot ratios reduce room for thin bets.
    p *= 0.65 + 0.35 * smooth_probability(ctx["spr"], 2.5, 1.0)
    return bounded(p, 0.0, 0.80)


def semi_bluff_probability(ctx):
    """Only real draws: blend draw completion, fold equity and equity."""
    r = ctx["report"]
    if (ctx["stage"] == 2 or len(ctx["opponents"]) != 1
            or ctx["underpair"] or ctx["my_bets"] >= 2
            or r["draw_outs"] < 4):
        return 0.0
    eq = ctx["conservative"]
    p = (0.10 + 0.20 * r["draw_probability"])
    p *= smooth_probability(ctx["fold_probability"], 0.21, 0.075)
    p *= smooth_probability(eq, 0.22, 0.08)
    p *= 1 - smooth_probability(eq, 0.76, 0.07)
    p *= math.exp(-0.45 * ctx["resistance"] - 0.35 * ctx["my_bets"])
    p *= 1 - 0.25 * ctx["risk"]
    return bounded(p, 0.0, 0.24)


def check_raise_probability(state, ctx):
    """Blend current-board value and high-equity semi-bluff components.

    Requires a real check by us earlier on THIS street; a check on a prior
    street must never trigger the raise.
    """
    key = (state.get("hand_id"), state.get("street"))
    if (key not in CHECKED_STREETS or len(ctx["opponents"]) != 1
            or ctx["cost"] <= 0 or ctx["my_bets"] >= 2):
        return 0.0
    eq, r = ctx["conservative"], ctx["report"]
    required = ctx["cost"] / (ctx["pot"] + ctx["cost"])
    ratio = ctx["cost"] / ctx["pot"]
    small_bet_factor = smooth_probability(0.50 - ratio, 0.0, 0.07)
    if small_bet_factor < 0.05:
        return 0.0
    value_p = (0.45 * smooth_probability(eq, 0.79, 0.055) *
               smooth_probability(r["percentile"], 0.89, 0.065))
    if r["category"] == 0 or ctx["underpair"]:
        value_p = 0.0
    draw_p = 0.0
    if r["draw_outs"] >= 7 and ctx["stage"] < 2:
        draw_p = (0.12 * smooth_probability(r["draw_probability"], 0.28, 0.07)
                  * smooth_probability(eq - required, 0.12, 0.07)
                  * smooth_probability(ctx["fold_probability"], 0.22, 0.07))
    p = max(value_p, draw_p) * small_bet_factor
    p *= math.exp(-0.33 * ctx["resistance"])
    p *= (1 - 0.4 * ctx["risk"])
    return bounded(p, 0.0, 0.44)


def called_equity(ctx):
    """Apply a modest range-strength correction conditional on a call."""
    eq = ctx["conservative"]
    pct = ctx["report"]["percentile"]
    estimate = min(eq, 0.70 * eq + 0.30 * pct)
    estimate -= (0.07 + 0.08 * ctx["risk"]) * (1 - eq)
    estimate -= 0.02 * min(3, ctx["resistance"])
    return bounded(estimate)


def compare_bet_sizes(state, ctx, semi_bluff):
    """Evaluate half- and two-thirds-pot bets relative to checking.

    This is still a heuristic one-street chip-EV model, not an equilibrium
    solver or a true estimate of value on all future betting streets.
    """
    eq, pot = ctx["conservative"], ctx["pot"]
    # Flop/turn checks carry future action risk; a river check has no more
    # betting streets, so its showdown value has no future discount.
    check_value = eq * pot * (0.82 + 0.09 * ctx["stage"])
    called = called_equity(ctx)
    candidates = []
    for fraction in (0.50, 2 / 3):
        action = pot_bet(state, fraction)
        if action is None:
            continue
        stake = action["amount"] - int(state.get("your_bet_this_street", 0))
        # Larger bets encourage slightly more folds; don't assume all
        # multiway opponents respond identically.
        fold = bounded(ctx["fold_probability"] *
                       (1 + 0.15 * (fraction - 0.50) / (1 / 6)), 0.02, 0.60)
        number_calls = max(1.0, min(len(ctx["opponents"]),
                                    len(ctx["opponents"]) * (1 - fold)))
        ev_called = called * (pot + (1 + number_calls) * stake) - stake
        ev_bet = fold * pot + (1 - fold) * ev_called
        ev_bet -= (0.035 if semi_bluff else 0.010 +
                   0.018 * min(3, ctx["my_bets"])) * pot
        candidates.append((action, ev_bet))
    return check_value, candidates


def postflop_v8(state):
    ctx = postflop_context(state)
    cost = ctx["cost"]
    if cost:
        required = cost / (ctx["pot"] + cost)
        # Risk reserve changes smoothly with Monte Carlo uncertainty,
        # opponent pressure and remaining betting streets.
        margin = (0.010 + 0.65 * ctx["error"] +
                  0.012 * ctx["stage"] / 2 +
                  0.006 * min(3, ctx["resistance"]))
        if ctx["conservative"] <= required + margin:
            return {"action": "fold"}
        p_raise = check_raise_probability(state, ctx)
        if random.random() < p_raise:
            action = pot_reraise(state, 2.5)
            if action is not None:
                return action
        return {"action": "call"}

    if not ctx["opponents"] or ctx["stack"] <= 0:
        return {"action": "check"}

    p_value = value_bet_probability(state, ctx)
    p_bluff = semi_bluff_probability(ctx)
    rate = max(p_value, p_bluff)
    if rate <= 0:
        return {"action": "check"}
    check_value, options = compare_bet_sizes(state, ctx, p_bluff > p_value)
    if not options:
        return {"action": "check"}
    best = max(v for _, v in options)
    # Smooth EV gate: choosing a bet becomes less likely as its estimated
    # value falls below checking. Avoid numerical discontinuities.
    difference = (best - check_value) / ctx["pot"]
    if difference < -0.18:
        return {"action": "check"}
    ev_gate = smooth_probability(difference, -0.015, 0.085)
    action_frequency = rate * ev_gate
    if random.random() > action_frequency:
        return {"action": "check"}
    return mixed_choice(options, max(2.0, 0.038 * ctx["pot"]))


def postflop_v6(state):
    """Backwards-compatible entry point for older test harnesses."""
    return postflop_v8(state)


def postflop(state):
    """Shared equity/context and smoothly mixed value, bluff, and raise actions."""
    return postflop_v8(state)


def decide(state):
    """Required entry point: one action per call, under two seconds."""
    observe_opponents(state)
    learn_table(state)
    if state.get("street") == "preflop":
        return preflop(state)
    # Track actual checks in the current betting round, not a preflop tier.
    global CHECKED_HAND, CHECKED_STREETS
    hand_id = state.get("hand_id")
    if hand_id != CHECKED_HAND:
        CHECKED_STREETS = set()
        CHECKED_HAND = hand_id
    decision = postflop(state)
    if decision.get("action") == "check":
        CHECKED_STREETS.add((hand_id, state.get("street")))
    return decision

# ════════════════════════════════════════════════════════════════════════════
# ABEL V9: opportunity-conditioned opponent learning + response-aware chip EV
# This block uses only public information. Preflop() is preserved unchanged.
# ════════════════════════════════════════════════════════════════════════════
from collections import defaultdict

V9_FACE = {}                 # bot ID -> (street, pot-odds bucket) -> fold/call/raise counts
V9_LEARNED_HANDS = set()     # incremental per-match processing
V9_MATCH_KEY = None
V9_ACTIVE_TABLE = None
V9_COMBO_PERCENTILES = {}    # per board: exact percentile of possible opponent combos


def v9_replay_actions(entries, seats, dealer, bb=100):
    """Infer betting-street and price faced by replaying the PUBLIC action log.

    This is distinct from the opponent's private range. Exact for standard
    betting rounds, approximate around short all-ins with action reopening.
    """
    seats = list(sorted(seats))
    n = len(seats)
    if n < 2:
        return []
    sb_seat = dealer if n == 2 else seats[(seats.index(dealer) + 1) % n]
    bb_seat = seats[(seats.index(dealer) + (1 if n == 2 else 2)) % n]
    bets = {seat: 0 for seat in seats}
    bets[sb_seat] = bb // 2
    bets[bb_seat] = bb
    pot = bets[sb_seat] + bets[bb_seat]
    current = bb
    street = 0
    folded = set()
    all_in = set()
    pending = set(seats)
    out = []
    for item in entries:
        seat = item.get('seat')
        action = item.get('action')
        if seat not in bets or action in ('small_blind', 'big_blind', 'ante'):
            continue
        if action not in ('fold', 'call', 'check', 'raise', 'all_in'):
            continue
        owed = max(0, current - bets[seat])
        ratio = owed / max(1, pot + owed)
        raise_invest = (max(0, int(item.get('amount') or 0) - bets[seat])
                        if action in ('raise','all_in') else 0)
        raise_fraction = raise_invest / max(1, pot)
        out.append((seat, street, action, owed, pot, ratio, raise_fraction))
        pending.discard(seat)
        if action == 'fold':
            folded.add(seat)
        elif action == 'call':
            chips = min(owed, max(0, int(item.get('amount') or owed)))
            bets[seat] += chips
            pot += chips
        elif action in ('raise', 'all_in'):
            target = int(item.get('amount') or 0)
            if target < current:
                target = current
            chips = max(0, target - bets[seat])
            bets[seat] += chips
            pot += chips
            if target > current:
                current = target
                pending = set(seats) - folded - all_in - {seat}
            if action == 'all_in':
                all_in.add(seat)
        if len(set(seats) - folded) <= 1:
            break
        pending -= folded | all_in
        if not pending and street < 3:
            street += 1
            current = 0
            bets = {s: 0 for s in seats}
            pending = set(seats) - folded - all_in
    return out


def v9_record_history(state):
    """Learn conditional fold/call/raise from complete prior hands.

    A fold on the button facing a raise and a check facing no bet are not
    comparable; only count cases with actual chips owed, street-by-street.
    """
    global V9_MATCH_KEY, V9_FACE, V9_LEARNED_HANDS, V9_ACTIVE_TABLE
    hand = str(state.get('hand_id',''))
    match = hand.rsplit('_h',1)[0]
    if match != V9_MATCH_KEY:
        V9_MATCH_KEY = match
        V9_FACE = {}
        V9_LEARNED_HANDS = set()
        V9_COMBO_PERCENTILES.clear()
    players = state.get('players') or []
    table_id = tuple(sorted(p.get('bot_id') for p in players))
    if V9_ACTIVE_TABLE != table_id:
        V9_ACTIVE_TABLE = table_id
        V9_FACE, V9_LEARNED_HANDS = {}, set()
    seats = [p['seat'] for p in players]
    if len(seats) < 2:
        return
    seat_id = {p['seat']:p['bot_id'] for p in players}
    current_h = int(hand.rsplit('_h',1)[-1]) if '_h' in hand else 0
    blind = next((e.get('seat') for e in state.get('action_log', []) if e.get('action')=='small_blind'), None)
    if blind is None:
        return
    n = len(seats)
    current_dealer = blind if n == 2 else seats[(seats.index(blind)-1) % n]
    all_entries = state.get('match_action_log') or []
    grouped = {}
    for e in all_entries:
        hn = e.get('hand_num')
        if isinstance(hn, int) and hn < current_h and hn not in V9_LEARNED_HANDS:
            grouped.setdefault(hn, []).append(e)
    for hn, events in sorted(grouped.items()):
        if not events or (all_entries and all_entries[0].get('hand_num')==hn and hn < current_h-1):
            # The rolling log might start midhand. Skip anything other than
            # the immediately preceding complete hand in that situation.
            continue
        V9_LEARNED_HANDS.add(hn)
        idx = (seats.index(current_dealer) - (current_h-hn)) % n
        dealer = seats[idx]
        for seat, street, action, owed, pot, ratio, size in v9_replay_actions(events,seats,dealer,big_blind(state)):
            if owed <= 0 or action not in ('fold','call','raise','all_in'):
                continue
            ident = seat_id[seat]
            bucket = 0 if ratio < 0.20 else 1 if ratio < 0.35 else 2
            contexts = V9_FACE.setdefault(ident, {})
            arr = contexts.setdefault((street,bucket), [0,0,0])
            arr[0 if action=='fold' else 1 if action=='call' else 2] += 1


def v9_response(bot_id, street, pot_fraction):
    """Shrink conditional response rates to neutral priors; share neighbors."""
    bucket = 0 if pot_fraction < 0.20 else 1 if pot_fraction < 0.35 else 2
    # P(fold/call/raise) before observations; folds increase with bet size.
    prior = ((0.29,0.61,0.10),(0.37,0.55,0.08),(0.46,0.49,0.05))[bucket]
    observations = V9_FACE.get(bot_id,{})
    c = [0.0,0.0,0.0]
    for (st,b), arr in observations.items():
        street_weight = 1.0 if st==street else (0.32 if (st>0 and street>0) else 0.12)
        size_weight = 0.58**abs(bucket-b)
        weight=street_weight*size_weight
        for i in range(3):c[i]+=weight*arr[i]
    total=sum(c);k=9.0
    return tuple((c[i]+k*prior[i])/(total+k) for i in range(3))


def v9_action_history(state):
    """Opponent actions labeled by inferred street; never treats preflop
    raises as evidence of making a pair on a later community card."""
    players=state['players'];seats=[p['seat'] for p in players]
    sb=next((x.get('seat') for x in state['action_log'] if x.get('action')=='small_blind'),None)
    if sb is None:return []
    n=len(seats)
    dealer=sb if n==2 else seats[(seats.index(sb)-1)%n]
    return v9_replay_actions(state['action_log'],seats,dealer,big_blind(state))


def v9_percentiles(board, blocked):
    """Current board-relative card rank for legal opponent combos.

    Each board evaluated once per decision, so this is far cheaper than
    repeatedly reevaluating combinations for every Monte Carlo sample.
    """
    key=tuple(board)
    entry=V9_COMBO_PERCENTILES.get(key)
    if entry is not None:
        return entry
    if not board:
        values={ (a,b):hand_prior(label) for a,b,label in HOLES }
    else:
        objs=[CARD[c] for c in board]
        values={(a,b):eval7.evaluate([CARD[a],CARD[b]]+objs) for a,b,_ in HOLES if a not in board and b not in board}
    order=sorted(values,key=values.get)
    n=max(1,len(order)-1)
    perc={combo:i/n for i,combo in enumerate(order)}
    if len(V9_COMBO_PERCENTILES)>=6:V9_COMBO_PERCENTILES.clear()
    V9_COMBO_PERCENTILES[key]=perc
    return perc


def weighted_range(state, player, blocked):
    """Bayesian update from ALL the opponent's actions, stage-specific.

    Looser players retain more bluffs. All legal hole cards stay possible.
    Rather than copying a pre-trained neural model, learn opponent response
    frequencies online and update the range with smoothed likelihoods.
    """
    actions=[x for x in v9_action_history(state) if x[0]==player['seat']]
    style=player_style(player['bot_id'])
    board=list(state.get('community_cards',[]))
    board_by_street={0:(),1:tuple(board[:3]),2:tuple(board[:4]),3:tuple(board[:5])}
    percentiles={st:v9_percentiles(b,blocked) for st,b in board_by_street.items()
                 if st==0 or len(b)>=3}
    early=len(state['players'])>=4 and player['seat'] not in (0,1)
    candidates=[];weights=[]
    for a,b,label in HOLES:
        if a in blocked or b in blocked:continue
        weight=max(0.20,hand_prior(label))
        if early and weight < 1.0:weight*=0.90
        for seat,st,action,owed,pot,ratio,size in actions:
            if action=='fold':continue
            v=percentiles.get(st)
            if not v:continue
            u=v.get((a,b),0.50)
            aggr=style['aggression']
            bluff=max(0.12,min(0.39,0.16 + 0.55*(aggr-0.30)))
            if action in ('raise','all_in'):
                # Size is informative. A 2.5x-pot reraise concentrates value
                # more than a half-pot c-bet, but a bluffing floor remains.
                pressure=max(0.0,size-0.50)
                bluff*=0.56**min(3.0,pressure)
                center=0.73-0.30*(aggr-0.30)
                if st>0:
                    center+=0.17*math.tanh(pressure/0.70)
                likelihood=bluff+(1-bluff)*smooth_probability(u,center,0.11 if st>0 else 0.17)
                if st>0 and len(board)>=3 and draw_potential((a,b)+board_by_street[st],len(board_by_street[st])):
                    likelihood+=0.06
                # A large bet provides more evidence than a tiny probe.
                if st>0:
                    likelihood*=0.45+0.73*smooth_probability(u,0.60+0.16*math.tanh(pressure),0.13)
            elif action=='call':
                likelihood=0.25+0.62*smooth_probability(u,0.35,0.17)
                if st>0:likelihood *= 0.93+0.15*(u<0.92)
            else:  # checked: retain occasional traps
                likelihood=0.45+0.50*(1-u)
            weight*=max(0.09,min(1.40,likelihood))
        candidates.append((a,b));weights.append(max(0.00001,weight))
    return candidates, list(accumulate(weights))


def v9_opp_fold(state, ctx, bet_fraction):
    """Chance EVERY opponent folds based on empirical situation response."""
    if not ctx['opponents']:
        return 0.0,0.0
    folds=[];reraises=[]
    for p in ctx['opponents']:
        if p.get('is_all_in'):
            folds.append(0.0);reraises.append(0.0);continue
        f,c,r=v9_response(p['bot_id'],ctx['stage']+1,bet_fraction/(1+bet_fraction))
        # Don't mistake any historic fold for folding to our current size.
        f=max(0.04,min(0.76,f*(0.78**min(3,ctx['resistance']))))
        folds.append(f);reraises.append(r)
    all_fold=math.prod(folds)
    any_reraise=1-math.prod([1-r for r in reraises])
    return all_fold,any_reraise


def v9_bet_actions(state,ctx):
    """Compare check EV with the EV of three possible bet sizes.
    Opponent responses to BET SIZE replace the old unconditional fold rate.
    Penalize reraises and survival risks; vary sizing within pots.
    """
    pot=ctx['pot']; eq=ctx['conservative']; stack=ctx['stack']
    called=called_equity(ctx)
    # Each street provides a different degree of realizable equity.
    passive=eq*pot*(0.83+0.085*ctx['stage'])
    candidates=[]
    for frac in (0.40,0.53,0.68):
        if not (0.38<=frac<=0.72):continue
        move=pot_bet(state,frac)
        if not move:continue
        invest=move['amount']-int(state.get('your_bet_this_street',0))
        fold,rr=v9_opp_fold(state,ctx,frac)
        calls=max(1,min(len(ctx['opponents']),len(ctx['opponents'])*(1-fold)))
        # Equity conditional on continuing is typically lower than if we check.
        eq_called=max(0.0,called-0.01*ctx['stage'])
        called_ev=eq_called*(pot+(1+calls)*invest)-invest
        raise_ev=-invest # If reraised, first approximation: surrender our bet.
        ev=fold*pot+(1-fold)*((1-rr)*called_ev+rr*raise_ev)
        # Smaller bets get called by a wider range; don't automatically
        # overbet hands that need protection on dynamic boards.
        ev-=pot*(0.015+0.023*ctx['risk'])*(frac/0.53)
        if invest>stack*0.35 and ctx['spr']>3:
            ev-=0.02*pot
        candidates.append((move,ev))
    return passive,candidates


def v9_reraise(state,ctx):
    owed=ctx['cost'];pot=ctx['pot'];eq=ctx['conservative']
    if not owed or len(ctx['opponents'])!=1 or ctx['stack']<=owed:return None,-1e10
    move=pot_reraise(state,2.5)
    if move is None:return None,-1e10
    target=int(move['amount']);stake=target-int(state.get('your_bet_this_street',0))
    if stake>=ctx['stack']*0.70 and ctx['spr']>3:return None,-1e10
    p_f,p_r=v9_opp_fold(state,ctx,stake/max(1,pot))
    p_f*=0.82**ctx['resistance']
    eq_called=max(0.0,called_equity(ctx)-0.07-0.03*ctx['risk'])
    called_ev=eq_called*(pot+2*stake-owed)-stake
    ev=p_f*pot+(1-p_f)*((1-p_r)*called_ev+p_r*(-stake))
    return move,ev


def postflop_v9(state):
    ctx=postflop_context(state)
    pot=ctx['pot'];cost=ctx['cost'];eq=ctx['conservative']
    if not ctx['opponents']:
        return {'action':'check'} if cost==0 else {'action':'call'}
    if cost:
        call_ev=eq*(pot+cost)-cost
        # A flop/turn call does not buy a free showdown. Explicitly reserve
        # chips for further pressure, especially after an oversized bet.
        opp_seats={p['seat'] for p in ctx['opponents']}
        villain_raises=[s for seat,st,act,owed,p,ratio,s in v9_action_history(state)
                        if seat in opp_seats and act in ('raise','all_in') and st==ctx['stage']+1]
        pressure=max(villain_raises,default=0.0)
        future_streets=2-ctx['stage']
        call_ev-=future_streets*(0.050+0.072*min(2.5,pressure))*pot*(1-eq)
        # Losing a large part of our stack has a real tournament cost.
        commit=cost/max(1,ctx['stack'])
        if commit>0.35:
            call_ev-=(1-eq)*min(900, 0.16*cost*(commit-0.35)/0.65)
        # Strong hands that can beat all of a wide range still call.
        if cost>=ctx['stack']*0.82:
            call_ev-=min(800, max(0, (1-eq)*0.055*ctx['stack']))
        candidates=[({'action':'fold'},0.0),({'action':'call'},call_ev)]
        move,rev=v9_reraise(state,ctx)
        if move is not None:
            candidates.append((move,rev))
        # Model uncertainty grows with bet amount and hand pressure.
        width=max(4.0, 0.045*pot+0.6*ctx['error']*pot)
        best=max(ev for _,ev in candidates)
        if best<=0:return {'action':'fold'}
        possible=[(m,e) for m,e in candidates if e>=best-width]
        return mixed_choice(possible,max(3.0,0.022*pot))
    if ctx['stack']==0:
        return {'action':'check'}
    p_value=value_bet_probability(state,ctx)
    p_bluff=semi_bluff_probability(ctx)
    # Playing for value, especially against passive calling stations, is
    # more important than hoping random bad hands fold.
    if ctx['report']['category']==0 and p_bluff<0.02:
        return {'action':'check'}
    if ctx['underpair'] and p_value==0 and p_bluff<0.08:
        return {'action':'check'}
    check_ev,options=v9_bet_actions(state,ctx)
    if not options:
        return {'action':'check'}
    best=max(v for _,v in options)
    edge=(best-check_ev)/pot
    if edge < -0.15:
        return {'action':'check'}
    gate=smooth_probability(edge,0.010,0.075)
    rate=max(p_value,p_bluff)
    rate*=gate
    # Calibrated selectivity: no mandatory continuation bets, but more value
    # against opponents with documented fold/call response frequencies.
    if random.random() >= rate:
        return {'action':'check'}
    near=[(m,e) for m,e in options if e>=best-0.075*pot]
    return mixed_choice(near,max(2.0,0.035*pot))


# Preserve v8 preflop exactly, including its position-dependent weak defense.
def decide(state):
    observe_opponents(state)
    learn_table(state)
    v9_record_history(state)
    if state.get('street')=='preflop':
        return preflop(state)
    global CHECKED_HAND,CHECKED_STREETS
    hand_id=state.get('hand_id')
    if hand_id!=CHECKED_HAND:
        CHECKED_STREETS=set()
        CHECKED_HAND=hand_id
    move=postflop_v9(state)
    if move.get('action')=='check':
        CHECKED_STREETS.add((hand_id,state.get('street')))
    return move

# ════════════════════════════════════════════════════════════════════════════
# V9 heads-up game theory: wider SB/button starts and BB defense at fair prices.
# Retains v8's original preflop() for every table with three or more players.
# ════════════════════════════════════════════════════════════════════════════


def v9_heads_up_preflop(state):
    """Mixed heads-up range with explicit pot-odds and raise-size sensitivity.

    We do not play every weak hand, but do not surrender blinds automatically
    against a wide-stealing opponent. All probabilities depend on hand and
    price rather than cutting off whole preflop tiers at once.
    """
    pos=get_position(state)
    code=hand_code(state['your_cards'])
    tier=hand_strength(state['your_cards'],pos)
    bb=big_blind(state)
    owed=max(0,int(state.get('amount_owed',0)))
    pot=max(1,int(state.get('pot',0)))
    stack=int(state.get('your_stack',0))
    others=[p for p in state['players'] if p['seat']!=state['seat_to_act'] and not p['is_folded']]
    eff=min([stack]+[int(p['stack'])+int(p.get('bet_this_street',0)) for p in others])
    depth=eff/max(1,bb)
    raises, limpers, last_raiser, own_actions=hand_history(state)
    quality=weak_hand_quality(code)
    price=owed/(pot+owed) if owed else 0
    style=player_style(others[0]['bot_id']) if others else player_style('none')
    # Smoothed estimate of an opponent who is stealing frequently.
    wide=max(0.0,min(1.0,(style['pfr']-0.18)/0.28))
    if raises>=2:
        if tier=='crazy':return act(state,choose([('raise',0.55),('call',0.45)]),bb,3)
        if tier=='strong' and price < 0.31 and depth>=14:
            return act(state,choose([('call',0.75),('fold',0.25)]),bb)
        if tier=='mid' and price<0.24 and depth>=27 and random.random()<0.17+0.10*quality:
            return act(state,'call',bb)
        return act(state,'fold',bb)
    if raises==1:
        if tier=='crazy':
            return act(state,choose([('raise',0.42),('call',0.58)]),bb,2.7)
        if tier=='strong':
            if owed > max(10*bb,0.28*stack) and code not in ('AA','KK','QQ','AKs','AKo'):
                return act(state,choose([('call',0.45),('fold',0.55)]),bb)
            return act(state,choose([('raise',0.17),('call',0.79),('fold',0.04)]),bb,2.7)
        if tier=='mid':
            rate=(0.76 + 0.10*wide)*smooth_probability(0.43-price,0,0.11)
            if depth<=12:rate*=0.68
            if owed > max(6*bb,0.17*eff):rate*=0.30
            r=random.random()
            if r < rate*0.075 and quality>0.42 and depth>=20:
                return act(state,'raise',bb,2.6)
            return act(state,'call' if r<rate else 'fold',bb)
        # Weak hands: positive, low-to-moderate defense frequency based on
        # pot odds, blockers, suitedness, gap, and demonstrated wide steals.
        rate=(0.21+0.53*quality+0.10*wide)
        rate*=smooth_probability(0.36-price,0,0.09)
        rate*=smooth_probability(7.5-owed/bb,0,1.4)
        if depth<17:rate*=0.62
        if owed>0.22*eff:rate*=0.12
        rate=min(0.69,rate)
        if quality>0.67 and price<0.30 and depth>25 and random.random()<0.025:
            return act(state,'raise',bb,2.6)
        return act(state,'call' if random.random()<rate else 'fold',bb)

    # No raise: SB button can open-raise, limp or fold. BB gets free option.
    if pos=='BB':
        if tier=='crazy':
            return act(state,choose([('raise',0.81),('check',0.19)]),bb,3)
        if tier=='strong':
            return act(state,choose([('raise',0.62),('check',0.38)]),bb,2.7)
        if tier=='mid':
            return act(state,choose([('raise',0.24),('check',0.76)]),bb,2.6)
        return act(state,'check',bb)
    # In heads-up the button is the small blind and plays many hands.
    if tier=='crazy':return act(state,choose([('raise',0.88),('call',0.12)]),bb,2.6)
    if tier=='strong':return act(state,choose([('raise',0.80),('call',0.20)]),bb,2.6)
    if tier=='mid':
        opts=[('raise',0.61),('call',0.30),('fold',0.09)]
        if depth<14:opts=[('raise',0.59),('call',0.24),('fold',0.17)]
        return act(state,choose(opts),bb,2.5)
    # Mostly limps for weak but playable hands; avoid spewing with 32o.
    rate_open=0.09+0.21*quality
    rate_limp=0.23+0.33*quality
    if depth<15:
        rate_limp*=0.52
        rate_open*=0.76
    r=random.random()
    return act(state,'raise' if r<rate_open else 'call' if r<rate_open+rate_limp else 'fold',bb,2.5)


_v9_base_decide=decide

def decide(state):
    if state.get('street')=='preflop' and len(state.get('players') or [])==2:
        observe_opponents(state)
        learn_table(state)
        v9_record_history(state)
        return v9_heads_up_preflop(state)
    return _v9_base_decide(state)