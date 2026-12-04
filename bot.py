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

BOT_NAME = "Abel Fullhouse Pokerbot"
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
        if max_bet >= 7 * bb:
            weight *= max(0.45, 0.90 + 0.14 * (strength - 1.0))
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


def current_hand_resistance(state):
    """Count observable resistance and aggression without assuming streets
    that FullHouse does not encode in action_log.

    Re-evaluated at EVERY decision, even on a different board/street.
    """
    me = state["seat_to_act"]
    others = [p for p in state.get("players", [])
              if p["seat"] != me and not p.get("is_folded")]
    my_actions = current_actions(state, me)
    opp_actions = [a for p in others for a in current_actions(state, p["seat"])]
    calls = sum(a["action"] == "call" for a in opp_actions)
    raises = sum(a["action"] in ("raise", "all_in") for a in opp_actions)
    my_bets = sum(a["action"] in ("raise", "all_in") for a in my_actions)
    return calls, raises, my_bets


def stage_postflop(state):
    """Separate action frequencies by board stage; never carry a fixed
    aggression decision from flop to turn or river."""
    street = state.get("street", "")
    return {"flop": 0, "turn": 1, "river": 2}.get(street, 0)


def postflop_v5(state):
    equity, trials, error = showdown_equity(state)
    pot = max(1, int(state.get("pot", 0)))
    owed = min(int(state.get("your_stack", 0)),
               max(0, int(state.get("amount_owed", 0))))
    stack = int(state.get("your_stack", 0))
    board = state.get("community_cards", [])
    hero = state["your_cards"]
    street_index = stage_postflop(state)
    opponents = [p for p in state.get("players", [])
                 if p.get("seat") != state.get("seat_to_act")
                 and not p.get("is_folded")]
    n = len(opponents)
    calls, raises, my_bets = current_hand_resistance(state)
    # Public histories do not reliably tag streets; these are deliberately
    # modest penalties based on the entire current hand's resistance.
    resistance = max(0, calls - 1) + max(0, raises - 1)
    uncertainty = min(0.06, 0.80 * error)
    conservative = max(0.0, equity - uncertainty
                       - 0.012 * max(0, n - 1)
                       - 0.010 * street_index)
    pot_odds = owed / (pot + owed) if owed else 0.0
    category = made_category(tuple(hero) + tuple(board))

    # Weak relative showdown value: e.g. 88 on Q-J-5-4-2.
    # This is NOT an auto-fold: pot odds and equity still govern calls.
    board_top = max(VALUES[c[0]] for c in board) if board else 0
    underpair = (hero[0][0] == hero[1][0]
                 and VALUES[hero[0][0]] < board_top
                 and category <= 1)
    board_pair = any(board[i][0] == board[j][0]
                     for i in range(len(board)) for j in range(i + 1, len(board)))
    hole_pair = hero[0][0] == hero[1][0]
    hit_board = any(c[0] == b[0] for c in hero for b in board)
    weak_pair = (category == 1 and
                 (underpair or (board_pair and not hit_board and not hole_pair)))
    # Draws are evaluated separately from made hands; a high-card flush
    # draw is still a speculative hand, not a value bet.
    drawing = bool(draw_potential(tuple(hero) + tuple(board), len(board)))

    # Against an actual raise, require more evidence of equity. A player's
    # raise is not merely another call; the future price can be larger.
    if owed:
        margin = 0.015 + 0.018 * street_index
        if raises:
            margin += 0.02
        if n > 1:
            margin += 0.02
        call_ev = conservative * (pot + owed) - owed
        if conservative <= pot_odds + margin or call_ev <= 0:
            return {"action": "fold"}

        # A re-raise is rarer than a value bet when checked to.
        # It requires genuinely high showdown equity against ranges
        # and a stack that can survive the bet.
        if (category >= 2 and conservative > 0.91 + 0.01 * street_index
                and owed < stack * 0.35 and my_bets < 2):
            action = raise_to(state, 0.42)
            if action and random.random() < 0.15:
                return action
        return {"action": "call"}

    # No bet to face: make CHECK the overwhelmingly likely default
    # with air or a weak pair. Our broad equity model can overestimate
    # showdown value against opponents who continue versus a bet.
    if category == 0:
        # Rare exploratory semi-bluff with an actual draw, only against a
        # known folder who has not repeatedly called. Never river bluff
        # by default; don't keep barreling a missed draw.
        if (drawing and street_index < 2 and n == 1
                and resistance == 0 and my_bets == 0 and stack > 12 * big_blind(state)):
            profile = player_style(opponents[0]["bot_id"])
            if (profile["observations"] >= 20
                    and profile["fold"] > 0.43
                    and random.random() < 0.035):
                action = raise_to(state, 0.34)
                if action:
                    return action
        return {"action": "check"}

    if weak_pair:
        # E.g. pocket 88 on Q-J-5-4-2 or just a pair on the board:
        # almost always bluff-catch/check rather than lead for value.
        if (street_index == 0 and n == 1 and my_bets == 0
                and resistance == 0 and conservative > 0.80
                and random.random() < 0.025):
            action = raise_to(state, 0.34)
            if action:
                return action
        return {"action": "check"}

    # With no money to call, checking always keeps our option to win the
    # current pot. Do not treat check as an EV=0 action.
    check_value = conservative * pot

    # A calling opponent has a much stronger *continuing* range than their
    # initial random/wide range. Reduce equity conditional on being called.
    # Without this adjustment the naive raise EV greatly overvalues thin
    # betting and creates the repeated-raise pattern seen in the screenshot.
    continued = max(0.0, conservative
                    - 0.10 * (1 - conservative)
                    - 0.025 * min(resistance, 3)
                    - 0.025 * street_index)

    # New street = new decision. River underpairs are mostly check/fold
    # bluff-catchers, not hands to bet three streets for value.
    if underpair:
        continued = max(0.0, continued - 0.08)
    if n > 1:
        continued = max(0.0, continued - 0.04 * (n - 1))

    # Fold-on-bet estimates are uncertain: raw fold frequency is NOT the
    # frequency of folding specifically when facing a bet. Cap it, and
    # aggressively discount repeated calls as evidence of a sticky player.
    folds = []
    for p in opponents:
        style = player_style(p["bot_id"])
        f = style["fold"]
        reliable = min(1.0, style["observations"] / 35)
        f = 0.24 * (1 - reliable) + min(0.55, f) * reliable
        f *= 0.80 ** min(4, resistance)
        folds.append(max(0.07, min(0.55, f)))
    all_fold = math.prod(folds) if folds else 0.0

    # Do not keep firing after the table repeatedly calls our value bets.
    # Small, infrequent semi-bluffs remain possible against actual folders.
    value_threshold = (0.71 + 0.06 * street_index
                       + 0.040 * min(3, resistance)
                       + 0.05 * max(0, n - 1))
    # One-pair hands typically gain more by checking than by reopening
    # the pot unless they are especially strong versus the current range.
    if category == 1:
        value_threshold = max(value_threshold, 0.86 + 0.02 * street_index)
    if underpair:
        value_threshold = max(value_threshold, 0.90)
    value_threshold = min(0.95, value_threshold)

    candidates = [({"action": "check"}, check_value)]
    for fraction in (0.34, 0.61):
        action = raise_to(state, fraction)
        if action is None or any(action == a for a, _ in candidates):
            continue
        investment = (stack if action["action"] == "all_in" else
                      action["amount"] - int(state.get("your_bet_this_street", 0)))
        if investment <= 0:
            continue

        # Approximate bet EV relative to checking:
        # all-fold wins current pot; when called, risk our bet against
        # opponent continuation range, including likely call contribution.
        expected_callers = max(1.0, min(n, n * (1 - all_fold)))
        win_called = continued * (pot + investment * (1 + expected_callers)) - investment
        bet_ev = all_fold * pot + (1 - all_fold) * win_called

        if conservative >= value_threshold:
            # When value betting, avoid mechanical 100% frequency.
            bet_ev -= (0.015 + 0.018 * min(my_bets, 3)) * pot
        else:
            # Only consider deliberate bluffs in favorable fold situations.
            # Do not invent fold equity against a player who keeps calling.
            if (n != 1 or my_bets >= 1 or resistance >= 1
                    or all_fold < 0.39 or conservative > 0.60
                    or street_index == 2):
                continue
            bet_ev -= 0.13 * pot
        if bet_ev >= check_value - 0.015 * pot:
            candidates.append((action, bet_ev))

    if len(candidates) == 1:
        return {"action": "check"}

    # Softer weighted mix of only near-best actions; rate is capped for
    # balance so strong hands can check and opponents cannot infer holdings.
    best_ev = max(v for _, v in candidates)
    tolerance = 0.04 * pot
    pool = [(a, v) for a, v in candidates if v >= best_ev - tolerance]
    pick = mixed_choice(pool, max(2.0, 0.023 * pot))
    if pick["action"] != "check":
        max_bet_frequency = (0.65 if conservative > 0.90 else
                             0.40 if conservative >= value_threshold else 0.04)
        if category == 1:
            max_bet_frequency *= 0.40
        max_bet_frequency *= 0.65 ** min(3, my_bets)
        max_bet_frequency *= 0.78 ** min(3, resistance)
        if random.random() > max_bet_frequency:
            return {"action": "check"}
    return pick


def postflop(state):
    """Street-aware range equity, opponent resistance and mixed EV betting."""
    return postflop_v5(state)


def decide(state):
    """Required entry point: one action per call, under two seconds."""
    observe_opponents(state)
    learn_table(state)
    if state.get("street") == "preflop":
        return preflop(state)
    return postflop(state)
