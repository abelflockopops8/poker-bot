"""Pure-Python 5-7 card evaluator (subset of eval7 API used by Abel v8).

No native extension; larger integer score means stronger hand.
"""
RANKS = "23456789TJQKA"
SUITS = "shdc"
HAND_TYPES = ("High Card", "Pair", "Two Pair", "Trips", "Straight",
              "Flush", "Full House", "Quads", "Straight Flush")


class Card:
    __slots__ = ("rank", "suit")

    def __init__(self, value):
        if isinstance(value, Card):
            self.rank, self.suit = value.rank, value.suit
            return
        value = str(value)
        if len(value) != 2 or value[0] not in RANKS or value[1] not in SUITS:
            raise ValueError("Invalid card: " + value)
        self.rank = RANKS.index(value[0]) + 2
        self.suit = value[1]

    def __str__(self):
        return RANKS[self.rank - 2] + self.suit

    def __repr__(self):
        return "Card(" + str(self) + ")"


def _straight_high(mask):
    if mask & (1 << 14):
        mask |= 1 << 1
    for top in range(14, 4, -1):
        segment = 31 << (top - 4)
        if mask & segment == segment:
            return top
    return 0


def _encode(group, ranks):
    result = group << 20
    for i, rank in enumerate(ranks[:5]):
        result |= int(rank) << (16 - 4 * i)
    return result


def evaluate(cards):
    """Best five-card hand from five, six, or seven cards."""
    if len(cards) < 5 or len(cards) > 7:
        raise ValueError("Expected five to seven cards")
    counts = [0] * 15
    suit_ranks = {"s": [], "h": [], "d": [], "c": []}
    mask = 0
    for c in cards:
        counts[c.rank] += 1
        suit_ranks[c.suit].append(c.rank)
        mask |= 1 << c.rank

    for ranks in suit_ranks.values():
        if len(ranks) >= 5:
            suited_mask = 0
            for rank in ranks:
                suited_mask |= 1 << rank
            straight_flush = _straight_high(suited_mask)
            if straight_flush:
                return _encode(8, [straight_flush])
    four = next((r for r in range(14, 1, -1) if counts[r] == 4), 0)
    if four:
        kicker = next(r for r in range(14, 1, -1) if r != four and counts[r])
        return _encode(7, [four, kicker])
    triples = [r for r in range(14, 1, -1) if counts[r] >= 3]
    if triples:
        pair = next((r for r in range(14, 1, -1)
                     if r != triples[0] and counts[r] >= 2), 0)
        if pair:
            return _encode(6, [triples[0], pair])
    for ranks in suit_ranks.values():
        if len(ranks) >= 5:
            return _encode(5, sorted(ranks, reverse=True)[:5])
    straight = _straight_high(mask)
    if straight:
        return _encode(4, [straight])
    if triples:
        kickers = [r for r in range(14, 1, -1)
                   if r != triples[0] and counts[r]]
        return _encode(3, [triples[0]] + kickers[:2])
    pairs = [r for r in range(14, 1, -1) if counts[r] >= 2]
    if len(pairs) >= 2:
        high, low = pairs[:2]
        kicker = next(r for r in range(14, 1, -1)
                      if r not in (high, low) and counts[r])
        return _encode(2, [high, low, kicker])
    if pairs:
        kickers = [r for r in range(14, 1, -1) if r != pairs[0] and counts[r]]
        return _encode(1, [pairs[0]] + kickers[:3])
    return _encode(0, [r for r in range(14, 1, -1) if counts[r]][:5])


def handtype(score):
    return HAND_TYPES[int(score) >> 20]
