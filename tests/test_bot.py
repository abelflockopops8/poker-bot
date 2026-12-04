"""Smoke/regression tests for Abel Fullhouse Pokerbot v8.

Run locally in the FullHouse environment:
    python3 tests/test_bot.py
"""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bot


def state(hero, board, *, pot=600, owed=0, current_bet=0, minimum=100):
    return {
        "type": "action_request", "hand_id": "test_match_h0001",
        "street": {3: "flop", 4: "turn", 5: "river"}[len(board)],
        "seat_to_act": 0, "pot": pot, "community_cards": board,
        "your_cards": hero, "your_stack": 9800, "your_bet_this_street": 0,
        "current_bet": current_bet, "min_raise_to": minimum,
        "amount_owed": owed, "can_check": owed == 0,
        "action_log": [
            {"seat": 0, "action": "small_blind", "amount": 50},
            {"seat": 1, "action": "big_blind", "amount": 100},
        ],
        "match_action_log": [],
        "players": [
            {"seat": 0, "bot_id": "Abel", "stack": 9800,
             "bet_this_street": 0, "is_folded": False, "is_all_in": False},
            {"seat": 1, "bot_id": "Opponent", "stack": 9800,
             "bet_this_street": current_bet, "is_folded": False, "is_all_in": False},
        ],
    }


class V8Tests(unittest.TestCase):
    def test_preflop_169_class_partition(self):
        for p in bot.RANGES:
            tiers = bot.RANGES[p]
            self.assertEqual(set.union(*[tiers[k] for k in tiers]), bot.ALL_HANDS)
            self.assertEqual(sum(map(len, tiers.values())), 169)

    def test_nuts_and_board_revaluation(self):
        nuts = bot.board_relative_report(["Ah", "Kh"], ["Qh", "Jh", "Th"])
        self.assertTrue(nuts["nuts"])
        self.assertEqual(nuts["category"], 8)
        report = bot.hand_evaluation(
            state(["Qh", "Qs"], ["2d", "7c", "Jh", "Qd"]))
        self.assertGreater(report["improvement"], 0)

    def test_real_flush_and_straight_draw_outs(self):
        outs, probability = bot.real_draw_outs(["As", "Qs"], ["2s", "7s", "Kd"])
        self.assertGreaterEqual(outs, 9)
        self.assertGreater(probability, 0.30)
        outs, _ = bot.real_draw_outs(["7h", "8h"], ["5h", "6d", "2s"])
        self.assertGreaterEqual(outs, 8)
        self.assertEqual(bot.real_draw_outs(
            ["8s", "9h"], ["2h", "4c", "Ks", "Ah", "Ad"])[0], 0)

    def test_bet_sizing(self):
        s = state(["As", "Qs"], ["2s", "7s", "Kd"], pot=600)
        for _ in range(10):
            half = bot.pot_bet(s, 0.50)
            two_thirds = bot.pot_bet(s, 2/3)
            self.assertTrue(285 <= half["amount"] <= 315)
            self.assertTrue(380 <= two_thirds["amount"] <= 420)
        s["amount_owed"], s["current_bet"], s["min_raise_to"] = 200, 200, 400
        for _ in range(10):
            three_bet = bot.pot_reraise(s)
            self.assertTrue(480 <= three_bet["amount"] <= 520)

    def test_check_raise_requires_same_street_check(self):
        from unittest.mock import patch
        s = state(["Ah", "Kh"], ["Qh", "Jh", "Th"],
                  pot=400, owed=100, current_bet=100, minimum=200)
        s["action_log"] += [
            {"seat": 0, "action": "check", "amount": 0},
            {"seat": 1, "action": "raise", "amount": 100},
        ]
        bot.CHECKED_HAND = s["hand_id"]
        bot.CHECKED_STREETS = {(s["hand_id"], s["street"])}
        with patch.object(bot, "showdown_equity", return_value=(1.0, 550, 0.0)):
            with patch.object(bot.random, "random", return_value=0.0):
                move = bot.postflop_v6(s)
                self.assertEqual(move["action"], "raise")
                self.assertTrue(240 <= move["amount"] <= 260)
                bot.CHECKED_STREETS = set()
                without_check = bot.postflop_v6(s)
                self.assertEqual(without_check["action"], "call")

    def test_thin_value_board_texture(self):
        clean = state(["Kc", "Qd"], ["Qh", "Th", "As", "9c", "9d"])
        dangerous = state(["Kc", "Qd"], ["Qh", "Th", "Ah", "9c", "9h"])
        # A made hand can value bet selectively on safe textures,
        # but not into an obvious four-flush without a blocker.
        report = {"category": 2, "percentile": 0.91}
        self.assertGreater(bot.thin_value_profile(clean, report, 0.79, 0), 0)
        self.assertEqual(bot.thin_value_profile(dangerous, report, 0.79, 0), 0)

    def test_smooth_probability_continuity(self):
        # Crossing the center never causes a sudden 20-point jump.
        left = bot.smooth_probability(0.699, 0.70, 0.08)
        middle = bot.smooth_probability(0.700, 0.70, 0.08)
        right = bot.smooth_probability(0.701, 0.70, 0.08)
        self.assertTrue(left < middle < right)
        self.assertLess(right - left, 0.01)

    def test_thin_value_is_smooth(self):
        s = state(["Kc", "Qd"], ["Qh", "Th", "As", "9c", "9d"])
        a = bot.thin_value_profile(s, {"category": 2, "percentile": 0.799}, 0.70, 0)
        b = bot.thin_value_profile(s, {"category": 2, "percentile": 0.801}, 0.70, 0)
        self.assertTrue(0 < a < b)
        self.assertLess(b - a, 0.02)

    def test_all_in_player_cannot_fold(self):
        s = state(["As", "Ks"], ["2h", "7c", "Qd"])
        villain = dict(s["players"][1])
        villain["is_all_in"] = True
        self.assertEqual(bot.calibrated_fold_chance(s, [villain], 0), 0.0)

    def test_bluff_rate_responds_to_fold_estimates(self):
        def context(fold):
            return {
                "report": {"draw_outs": 9, "draw_probability": 0.36},
                "stage": 0, "opponents": [{"bot_id": "Opponent"}],
                "underpair": False, "my_bets": 0,
                "conservative": 0.43, "fold_probability": fold,
                "resistance": 0, "risk": 0.18,
            }
        self.assertGreater(bot.semi_bluff_probability(context(0.38)),
                           bot.semi_bluff_probability(context(0.16)))
        self.assertEqual(bot.semi_bluff_probability({
            **context(0.38), "stage": 2}), 0.0)

    def test_made_straight_is_not_a_semi_bluff_draw(self):
        outs, probability = bot.real_draw_outs(
            ["9s", "8h"], ["7d", "6c", "5s"])
        self.assertEqual((outs, probability), (0, 0.0))

    def test_free_weak_hand_checks(self):
        s = state(["8s", "9h"], ["2h", "4c", "Ks", "Ah", "Ad"])
        started = time.perf_counter()
        move = bot.decide(s)
        elapsed = time.perf_counter() - started
        self.assertEqual(move["action"], "check")
        # Accounting for slow CI runners, this is a warning, not a hard fail.
        print("weak-hand decision time: %.3f seconds" % elapsed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
