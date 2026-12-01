"""The Shark 2.0 — position-aware 6-max poker bot.

Four tiers: crazy, strong, mid, weak. The action mixes below are
GTO-inspired heuristics, NOT exact equilibrium solver frequencies.
No external calls or file access during play.
"""
import random
from collections import Counter
from itertools import combinations

BOT_NAME = "The Shark 2.0"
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


def postflop(state):
    """Conservative placeholder; needs equity estimation before competition."""
    cards = state.get("your_cards", []) + state.get("community_cards", [])
    if len(cards) < 5:
        return {"action": "check"} if state.get("can_check") else {"action": "fold"}
    made = made_hand(cards)
    owed = int(state.get("amount_owed", 0))
    pot = max(1, int(state.get("pot", 0)))
    bb = big_blind(state)
    suits = Counter(c[1] for c in cards)
    flush_draw = max(suits.values()) == 4 and len(cards) < 7
    if owed == 0:
        if made >= 4:
            return act(state, choose([("raise", 0.75), ("check", 0.25)]), bb, max(2, 0.70 * pot / bb))
        if made >= 2:
            return act(state, choose([("raise", 0.40), ("check", 0.60)]), bb, max(2, 0.45 * pot / bb))
        return {"action": "check"}
    price = owed / (pot + owed)
    if made >= 4:
        return act(state, choose([("raise", 0.60), ("call", 0.40)]), bb, max(2, 0.70 * pot / bb))
    if made >= 2 and price <= 0.40:
        return {"action": "call"}
    if made == 1 and price <= 0.17:
        return {"action": "call"}
    if flush_draw and price <= 0.18:
        return {"action": "call"}
    return {"action": "fold"}


def decide(state):
    """Required entry point: one action per call, under two seconds."""
    observe_opponents(state)
    if state.get("street") == "preflop":
        return preflop(state)
    return postflop(state)
