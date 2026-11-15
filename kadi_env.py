import numpy as np
import gymnasium as gym
from gymnasium import spaces

SUITS = ["H", "D", "C", "S"]
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
PENALTY = {"2": 2, "3": 3, "Joker": 5}
QUESTION = ("8", "Q")
SKIP = ("J", "K")  # 2 players: J jumps, K reverses -> both give the same player another turn
POWER = set(PENALTY) | set(QUESTION) | set(SKIP) | {"A"}

DRAW = 54
DEMAND = 55  # 55..58 -> H, D, C, S
FINISH = 59
ACTION_SIZE = 60
MAX_PENALTY = 40


def rank_of(card):
    return "Joker" if card.startswith("Joker") else card[:-1]


def suit_of(card):
    return None if card.startswith("Joker") else card[-1]

class KadiEnv(gym.Env):
    """
    2-player Kenyan Kadi. The agent is player 0; a random-legal-move bot is player 1
    and is played automatically inside step().

    Rules implemented:
      * Match the top card by rank or suit (or the demanded suit).
      * 2 / 3 / Joker: +2 / +3 / +5 penalty. Stack with any penalty card, or block with an Ace,
        otherwise draw the whole penalty. A Joker also restricts the next player's response
        suit: red allows hearts/diamonds and black allows diamonds/spades.
      * Ace: playable on anything; outside penalty blocks the player demands a suit (actions
        55-58). An Ace that blocks a penalty preserves the previous effective suit instead.
      * J / K: opponent is skipped (player plays again).
      * 8 / Q (question): the same player must immediately answer with a card of the same
        suit (or another 8/Q), otherwise draw one card and end the turn.
      * Players may chain same-rank cards, plus question-answer sequences, and use action 59
        to end a chain. Drawing is only legal when no card can be played.
      * The last card cannot be a power card (2, 3, 8, Q, J, K, A, Joker).

    Observation:
      hand (54 binary), top_card (0-53), penalty (0-MAX_PENALTY), opponent_hand_len,
      plus active_suit (0 none, 1-4 H/D/C/S) and action_mask (60 binary) for convenience.

    Actions: 0-53 play card, 54 draw, 55-58 demand suit H/D/C/S (after an Ace), 59 finish chain.
    Reward: +1 win, -1 loss, -1 for an invalid action (state unchanged).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None, hand_size=4, max_steps=500):
        super().__init__()
        self.render_mode = render_mode
        self.hand_size = hand_size
        self.max_steps = max_steps

        self.deck_cards = [f"{r}{s}" for s in SUITS for r in RANKS] + ["Joker_Red", "Joker_Black"]
        self.num_cards = len(self.deck_cards)
        self.card_to_idx = {c: i for i, c in enumerate(self.deck_cards)}

        self.action_space = spaces.Discrete(ACTION_SIZE)
        self.observation_space = spaces.Dict({
            "hand": spaces.MultiBinary(self.num_cards),
            "top_card": spaces.Discrete(self.num_cards),
            "penalty": spaces.Discrete(MAX_PENALTY + 1),
            "opponent_hand_len": spaces.Discrete(self.num_cards + 1),
            "active_suit": spaces.Discrete(5),
            "action_mask": spaces.MultiBinary(ACTION_SIZE),
        })

    # ---------------------------------------------------------------- setup
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random

        self.deck = [int(c) for c in rng.permutation(self.num_cards)]
        self.hands = {p: [self.deck.pop() for _ in range(self.hand_size)] for p in (0, 1)}

        # Starting card must be a plain card (4-7, 9, 10)
        while True:
            top = self.deck.pop()
            if rank_of(self.deck_cards[top]) not in POWER:
                break
            self.deck.insert(0, top)
        self.discard = [top]

        self.penalty = 0
        self.active_suit = None
        self.phase = {0: "play", 1: "play"}  # play | demand | answer
        self.answer_suit = None
        self.chain_active = False
        self.chain_last = None
        self.skip_pending = False
        self.joker_suits = None
        self.joker_owner = None
        self.steps = 0
        self.bot_log = []
        self.current = 0
        return self._obs(0), self._info()

    # ---------------------------------------------------------------- rules
    def _top(self):
        return self.deck_cards[self.discard[-1]]

    def _effective_suit(self):
        if self.active_suit:
            return self.active_suit
        return suit_of(self._top())

    def _legal_play(self, hand, card_idx, player=None):
        if player is None:
            player = self.current
        c = self.deck_cards[card_idx]
        r = rank_of(c)
        if len(hand) == 1 and r in POWER:
            return False
        if self.joker_suits and player != self.joker_owner and suit_of(c) not in self.joker_suits:
            return False
        phase = self.phase[player]

        if phase == "answer":
            return r in QUESTION or suit_of(c) == self.answer_suit
        if self.penalty > 0:
            return r in PENALTY or r == "A"
        if self.chain_active:
            return r == rank_of(self.deck_cards[self.chain_last])
        if r == "A" or r == "Joker":
            return True
        top = self._top()
        return r == rank_of(top) or suit_of(c) == self._effective_suit()

    def _mask(self, player):
        mask = np.zeros(ACTION_SIZE, dtype=np.int8)
        if player != self.current:
            return mask
        if self.phase[player] == "demand":
            mask[DEMAND:DEMAND + 4] = 1
            return mask
        hand = self.hands[player]
        for idx in hand:
            if self._legal_play(hand, idx, player):
                mask[idx] = 1
        has_play = bool(mask[:DRAW].any())
        if self.phase[player] == "answer":
            if not has_play:
                mask[DRAW] = 1
        elif self.chain_active:
            mask[FINISH] = 1
        elif not has_play:
            mask[DRAW] = 1
        return mask

    def _draw(self, player, n):
        for _ in range(n):
            if not self.deck:
                if len(self.discard) <= 1:
                    return
                top = self.discard.pop()
                self.deck = self.discard
                self.np_random.shuffle(self.deck)
                self.discard = [top]
            self.hands[player].append(self.deck.pop())

    def _apply(self, player, action):
        """Apply a legal action for `player`. Returns True if the player has won."""
        hand = self.hands[player]
        phase = self.phase[player]

        if phase == "demand":
            self.active_suit = SUITS[action - DEMAND]
            self.phase[player] = "play"
            self.chain_active = False
            self.chain_last = None
            self.current = 1 - player
            return False

        if action == DRAW:
            if phase == "answer":
                self._draw(player, 1)
                self.phase[player] = "play"
            else:
                self._draw(player, max(1, self.penalty))
                self.penalty = 0
            if self.joker_suits and player != self.joker_owner:
                self.joker_suits = None
                self.joker_owner = None
            self.chain_active = False
            self.chain_last = None
            self.answer_suit = None
            self.current = 1 - player
            return False

        if action == FINISH:
            self.phase[player] = "play"
            self.chain_active = False
            self.chain_last = None
            if self.skip_pending:
                self.skip_pending = False
                self.current = player
            else:
                self.current = 1 - player
            return False

        # Play a card
        previous_suit = self._effective_suit()
        previous_penalty = self.penalty
        if self.joker_suits and player != self.joker_owner:
            self.joker_suits = None
            self.joker_owner = None
        hand.remove(action)
        self.discard.append(action)
        self.phase[player] = "play"
        r = rank_of(self.deck_cards[action])
        if phase == "answer" and r not in QUESTION:
            self.answer_suit = None

        if not hand:
            return True

        if r in PENALTY:
            self.penalty += PENALTY[r]
            self.penalty = min(self.penalty, MAX_PENALTY)
            self.active_suit = previous_suit if r == "Joker" else None
            if r == "Joker":
                self.joker_suits = {"D", "H"} if self.deck_cards[action] == "Joker_Red" else {"D", "S"}
                self.joker_owner = player
            self.chain_active = True
            self.chain_last = action
        elif r == "A":
            if previous_penalty:
                self.penalty = 0
                self.active_suit = previous_suit
                self.chain_active = True
                self.chain_last = action
            else:
                self.active_suit = None
                self.phase[player] = "demand"
                self.chain_active = False
                self.chain_last = None
        elif r in QUESTION:
            self.active_suit = None
            self.phase[player] = "answer"
            self.answer_suit = suit_of(self.deck_cards[action])
            self.chain_active = True
            self.chain_last = action
        elif r in SKIP:
            self.active_suit = None
            self.skip_pending = True
            self.chain_active = True
            self.chain_last = action
        else:
            self.active_suit = None
            self.chain_active = True
            self.chain_last = action
        return False

    # ---------------------------------------------------------------- bot
    def describe_action(self, a):
        if a == DRAW:
            return "draw"
        if a == FINISH:
            return "finish turn"
        if a >= DEMAND:
            return f"demand {SUITS[a - DEMAND]}"
        return self.deck_cards[a]

    def _bot_turn(self):
        while self.current == 1:
            mask = self._mask(1)
            if self.phase[1] == "demand":
                counts = [sum(1 for c in self.hands[1] if suit_of(self.deck_cards[c]) == s) for s in SUITS]
                action = DEMAND + int(np.argmax(counts))
            else:
                options = np.flatnonzero(mask)
                if not len(options):
                    raise RuntimeError("Bot has no legal action")
                action = int(self.np_random.choice(options))
            self.bot_log.append(self.describe_action(action))
            if self._apply(1, action):
                return True
        return False

    # ---------------------------------------------------------------- gym API
    def _obs(self, player):
        hand = np.zeros(self.num_cards, dtype=np.int8)
        hand[self.hands[player]] = 1
        return {
            "hand": hand,
            "top_card": self.discard[-1],
            "penalty": self.penalty,
            "opponent_hand_len": len(self.hands[1 - player]),
            "active_suit": 0 if not self.active_suit else SUITS.index(self.active_suit) + 1,
            "action_mask": self._mask(player),
        }

    def _info(self):
        return {"player_cards": len(self.hands[0]), "opponent_cards": len(self.hands[1])}

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action) or self._mask(0)[action] == 0:
            return self._obs(0), -1.0, False, False, {**self._info(), "error": "Invalid Move"}

        self.steps += 1
        self.bot_log = []
        if self._apply(0, action):
            return self._obs(0), 1.0, True, False, self._info()
        if self._bot_turn():
            return self._obs(0), -1.0, True, False, self._info()

        truncated = self.steps >= self.max_steps
        return self._obs(0), 0.0, False, truncated, self._info()

    def render(self):
        names = lambda h: " ".join(self.deck_cards[c] for c in sorted(h))
        print(f"Top: {self._top()}  Suit: {self.active_suit}  Penalty: {self.penalty}  "
              f"Opp cards: {len(self.hands[1])}\nHand: {names(self.hands[0])}")


if __name__ == "__main__":
    wins = 0
    for ep in range(200):
        env = KadiEnv()
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            a = int(env.np_random.choice(np.flatnonzero(obs["action_mask"])))
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
        wins += r > 0
    print(f"random agent wins {wins}/200")
