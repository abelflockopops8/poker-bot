"""Chipzen adapter for Abel Fullhouse Pokerbot v8 (unchanged strategy)."""
from __future__ import annotations
import asyncio
import os
import sys
from chipzen import Action, Bot, GameState
from chipzen.client import run_bot
import v8_strategy as abel

abel.EQUITY_BUDGET_SECONDS = 0.22
abel.MAX_MONTE_CARLO = 320


def translate_state(state, match_id, history):
    me = int(state.your_seat)
    seats = list(range(len(state.opponent_stacks) + 1))
    opponents = dict(zip((seat for seat in seats if seat != me), state.opponent_stacks))
    folded, acted = set(), set()
    bets = {seat: 0 for seat in seats}
    log = []
    prev_phase = "preflop"
    for event in state.action_history:
        phase = str(event.get("phase") or "preflop")
        if phase != prev_phase:
            if phase in ("flop", "turn", "river"):
                log.append({"seat": None, "action": phase, "amount": 0})
            prev_phase = phase
        action = str(event.get("action", ""))
        seat = event.get("seat")
        amount = max(0, int(event.get("amount", 0) or 0))
        if seat not in bets:
            continue
        if phase == state.phase:
            if action in ("post_small_blind", "post_big_blind", "post_ante"):
                bets[seat] += amount
            elif action in ("raise", "all_in"):
                bets[seat] = amount
            elif action == "call":
                bets[seat] += amount
        mapped = {"post_big_blind": "big_blind", "post_small_blind": "small_blind",
                  "post_ante": "ante"}.get(action, action)
        log.append({"seat": seat, "action": mapped, "amount": amount})
        if action not in ("post_big_blind", "post_small_blind", "post_ante"):
            acted.add(seat)
        if action == "fold":
            folded.add(seat)
    own_bet = max(0, int(state.max_raise) - int(state.your_stack))
    bets[me] = own_bet
    current_bet = own_bet + max(0, int(state.to_call))
    players = []
    for seat in seats:
        stack = int(state.your_stack) if seat == me else int(opponents[seat])
        all_in = stack == 0 and seat in acted and seat not in folded
        players.append({
            "seat": seat, "bot_id": "chipzen-seat-" + str(seat),
            "stack": stack, "bet_this_street": bets[seat],
            "is_folded": seat in folded or (stack == 0 and not all_in),
            "is_all_in": all_in,
        })
    return {
        "type": "action_request",
        "hand_id": str(match_id) + "_h" + str(state.hand_number).zfill(5),
        "street": str(state.phase), "seat_to_act": me,
        "pot": int(state.pot),
        "community_cards": [str(c) for c in state.board],
        "your_cards": [str(c) for c in state.hole_cards],
        "your_stack": int(state.your_stack),
        "your_bet_this_street": own_bet,
        "current_bet": current_bet,
        "min_raise_to": int(state.min_raise),
        "amount_owed": int(state.to_call),
        "can_check": int(state.to_call) == 0,
        "players": players, "action_log": log,
        "match_action_log": history[-200:],
    }


def legal_action(move, state):
    offered = set(state.valid_actions)
    choice = str(move.get("action", "check"))
    if choice == "all_in":
        if "raise" in offered:
            return Action.raise_to(int(state.max_raise))
        if "call" in offered:
            return Action.call()
    elif choice == "raise" and "raise" in offered:
        amount = int(move.get("amount") or 0)
        low = min(int(state.min_raise), int(state.max_raise))
        return Action.raise_to(max(low, min(amount, int(state.max_raise))))
    elif choice == "check" and "check" in offered:
        return Action.check()
    elif choice == "call" and "call" in offered:
        return Action.call()
    elif choice == "fold" and "fold" in offered:
        return Action.fold()
    if "check" in offered:
        return Action.check()
    if "call" in offered and choice in ("call", "raise", "all_in"):
        return Action.call()
    if "fold" in offered:
        return Action.fold()
    if "call" in offered:
        return Action.call()
    if "raise" in offered:
        return Action.raise_to(int(state.max_raise))
    return Action.fold()


class MyBot(Bot):
    def __init__(self):
        self._match_id = "chipzen-match"
        self._public_history = []

    def on_match_start(self, match_info):
        self._match_id = str(match_info.get("match_id") or "chipzen-match")
        self._public_history = []
        abel.OPPONENTS.clear()
        abel.SEEN_HAND.clear()
        abel.PLAYER_STATS.clear()
        abel.ACTIVE_IDS.clear()
        abel.HISTORY_TAIL.clear()
        abel.HISTORY_HANDS.clear()
        abel.MATCH_KEY = None
        abel.CHECKED_HAND = None
        abel.CHECKED_STREETS.clear()

    def on_hand_result(self, result):
        hand = int(result.get("hand_number", 0) or 0)
        for entry in result.get("action_history", ()):
            action = entry.get("action")
            seat = entry.get("seat")
            if action not in ("fold", "call", "check", "raise", "all_in") or not isinstance(seat, int):
                continue
            self._public_history.append({
                "hand_num": hand, "seat": seat,
                "bot_id": "chipzen-seat-" + str(seat),
                "action": action, "amount": entry.get("amount"),
            })
        if len(self._public_history) > 200:
            self._public_history = self._public_history[-200:]

    def decide(self, state: GameState) -> Action:
        converted = translate_state(state, self._match_id, self._public_history)
        return legal_action(abel.decide(converted), state)


def main():
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("CHIPZEN_WS_URL is required", file=sys.stderr)
        raise SystemExit(1)
    asyncio.run(run_bot(url, MyBot(),
                        token=os.environ.get("CHIPZEN_TOKEN"),
                        ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
