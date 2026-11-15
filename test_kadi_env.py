import unittest

from kadi_env import DEMAND, DRAW, FINISH, KadiEnv, SUITS


class KadiEnvRulesTests(unittest.TestCase):
    def setUp(self):
        self.env = KadiEnv()
        self.env.reset(seed=0)

    def arrange(self, hand0, hand1, top, *, current=0, penalty=0, active_suit=None):
        cards = self.env.card_to_idx
        self.env.hands = {
            0: [cards[card] for card in hand0],
            1: [cards[card] for card in hand1],
        }
        self.env.discard = [cards[top]]
        in_play = set(self.env.hands[0] + self.env.hands[1] + self.env.discard)
        self.env.deck = [i for i in range(self.env.num_cards) if i not in in_play]
        self.env.current = current
        self.env.penalty = penalty
        self.env.active_suit = active_suit
        self.env.phase = {0: "play", 1: "play"}
        self.env.answer_suit = None
        self.env.chain_active = False
        self.env.chain_last = None
        self.env.skip_pending = False
        self.env.joker_suits = None
        self.env.joker_owner = None

    def card(self, name):
        return self.env.card_to_idx[name]

    def test_black_joker_restricts_penalty_response_to_diamonds_or_spades(self):
        self.arrange(
            ["Joker_Black", "4C"],
            ["2D", "2H", "4S", "4H"],
            "5H",
        )
        self.env._apply(0, self.card("Joker_Black"))
        self.env._apply(0, FINISH)

        mask = self.env._mask(1)
        self.assertEqual(mask[self.card("2D")], 1)
        self.assertEqual(mask[self.card("2H")], 0)
        self.assertEqual(mask[self.card("4S")], 0)
        self.assertEqual(mask[DRAW], 0)

    def test_red_joker_requires_hearts_or_diamonds(self):
        self.arrange(
            ["Joker_Red", "4C"],
            ["2H", "2S", "4D", "4C"],
            "5H",
        )
        self.env._apply(0, self.card("Joker_Red"))
        self.env._apply(0, FINISH)

        mask = self.env._mask(1)
        self.assertEqual(mask[self.card("2H")], 1)
        self.assertEqual(mask[self.card("2S")], 0)
        self.assertEqual(mask[self.card("4D")], 0)

    def test_ace_blocks_penalty_without_demand_and_preserves_suit(self):
        self.arrange(["AH", "4D"], ["5H"], "2H", penalty=2, active_suit="H")

        self.env._apply(0, self.card("AH"))

        self.assertEqual(self.env._top(), "AH")
        self.assertEqual(self.env.penalty, 0)
        self.assertEqual(self.env.active_suit, "H")
        self.assertEqual(self.env.phase[0], "play")
        self.assertEqual(self.env._mask(0)[DEMAND:DEMAND + 4].sum(), 0)
        self.assertEqual(self.env._mask(0)[FINISH], 1)

    def test_ace_can_replace_a_requested_suit(self):
        self.arrange(["AD", "4C"], ["5H"], "4H", active_suit="H")

        self.assertEqual(self.env._mask(0)[self.card("AD")], 1)
        self.env._apply(0, self.card("AD"))
        self.assertEqual(self.env.phase[0], "demand")
        self.env._apply(0, DEMAND + SUITS.index("C"))

        self.assertEqual(self.env.active_suit, "C")
        self.assertEqual(self.env.current, 1)

    def test_same_rank_cards_chain_and_finish_is_explicit(self):
        self.arrange(["4H", "4D", "7H"], ["5C"], "3H")

        self.env._apply(0, self.card("4H"))
        mask = self.env._mask(0)
        self.assertEqual(mask[self.card("4D")], 1)
        self.assertEqual(mask[self.card("7H")], 0)
        self.assertEqual(mask[FINISH], 1)
        self.assertEqual(mask[DRAW], 0)

        self.env._apply(0, self.card("4D"))
        self.env._apply(0, FINISH)
        self.assertEqual(self.env.current, 1)

    def test_question_answers_can_chain_and_finish(self):
        sequence = ["8D", "8H", "QH", "5H", "5D"]
        self.arrange(sequence + ["6C"], ["7S"], "4D")

        for card in sequence:
            self.assertEqual(self.env._mask(0)[self.card(card)], 1, card)
            self.env._apply(0, self.card(card))

        self.assertEqual(self.env._mask(0)[FINISH], 1)
        self.env._apply(0, FINISH)
        self.assertEqual(self.env.current, 1)

    def test_draw_is_available_only_when_no_card_can_be_played(self):
        self.arrange(["5D", "7D"], ["6C"], "4H")
        mask = self.env._mask(0)
        self.assertEqual(mask[DRAW], 1)
        self.assertEqual(mask[FINISH], 0)

        self.arrange(["5H", "7D"], ["6C"], "4H")
        mask = self.env._mask(0)
        self.assertEqual(mask[self.card("5H")], 1)
        self.assertEqual(mask[DRAW], 0)

    def test_bot_draws_instead_of_taking_an_empty_action(self):
        self.arrange(["4H"], ["5D", "7C"], "4H", active_suit="H")
        self.env.chain_active = True
        self.env.chain_last = self.card("4H")

        _, _, terminated, _, _ = self.env.step(FINISH)

        self.assertFalse(terminated)
        self.assertEqual(self.env.bot_log, ["draw"])
        self.assertEqual(self.env.current, 0)


if __name__ == "__main__":
    unittest.main()
