import numpy as np
import random
import gymnasium as gym
from gymnasium import spaces

SUITS = ['H', 'D', 'C', 'S']
RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']

class KadiEnv(gym.Env):
    """
    Simpler 2-Player Classic Kadi Environment.
    Agent plays against a heuristic rule-based bot or self-play opponent.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        
        # Build standard 54-card deck lookup
        self.deck_cards = [f"{r}{s}" for s in SUITS for r in RANKS] + ["Joker_Red", "Joker_Black"]
        self.num_cards = len(self.deck_cards)
        self.card_to_idx = {card: i for i, card in enumerate(self.deck_cards)}
        
        # Actions: 0-53 (Play Card), 54 (Draw), 55-58 (Demand Suit: H, D, C, S)
        self.action_space = spaces.Discrete(59)
        
        # Observation Space
        self.observation_space = spaces.Dict({
            "hand": spaces.MultiBinary(self.num_cards),
            "top_card": spaces.Discrete(self.num_cards),
            "pending_penalty": spaces.Discrete(20),
            "action_mask": spaces.MultiBinary(59)
        })

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize deck
        self.deck = list(range(self.num_cards))
        random.shuffle(self.deck)
        
        # Deal 4 cards each
        self.player_hands = {
            0: [self.deck.pop() for _ in range(4)],
            1: [self.deck.pop() for _ in range(4)]
        }
        
        # Discard pile
        self.discard_pile = [self.deck.pop()]
        self.current_player = 0
        self.pending_penalty = 0
        self.active_suit = None
        
        obs = self._get_obs(player=0)
        info = self._get_info()
        return obs, info

    def _get_action_mask(self, player):
        mask = np.zeros(59, dtype=np.int8)
        hand = self.player_hands[player]
        top_card_idx = self.discard_pile[-1]
        top_card_str = self.deck_cards[top_card_idx]

        # 1. Handling pending penalties (2, 3, Joker)
        if self.pending_penalty > 0:
            # Mask allows drawing penalty cards
            mask[54] = 1 
            # Or stacking matching penalty cards / Ace blocking
            for card_idx in hand:
                c_str = self.deck_cards[card_idx]
                if top_card_str.startswith('2') and c_str.startswith('2'):
                    mask[card_idx] = 1
                elif top_card_str.startswith('3') and c_str.startswith('3'):
                    mask[card_idx] = 1
                elif "Joker" in top_card_str and "Joker" in c_str:
                    mask[card_idx] = 1
                elif c_str.startswith('A'):  # Ace blocks penalty
                    mask[card_idx] = 1
            return mask

        # 2. Standard play matching suit, rank, or playing Ace/Joker
        has_valid_play = False
        for card_idx in hand:
            c_str = self.deck_cards[card_idx]
            
            # Plain Card Finisher Rule: If down to last card, must be 4-10
            if len(hand) == 1:
                rank = c_str[:-1] if not "Joker" in c_str else "Joker"
                if rank in ['2', '3', 'J', 'Q', 'K', 'A', 'Joker']:
                    continue  # Invalid finisher

            # Matching rank/suit logic
            if c_str.startswith('A') or "Joker" in c_str:
                mask[card_idx] = 1
                has_valid_play = True
            elif self.active_suit and c_str.endswith(self.active_suit):
                mask[card_idx] = 1
                has_valid_play = True
            elif top_card_str[:-1] == c_str[:-1] or top_card_str[-1] == c_str[-1]:
                mask[card_idx] = 1
                has_valid_play = True

        # Draw card action is allowed if no cards match or voluntarily
        mask[54] = 1
        return mask

    def _get_obs(self, player):
        hand_binary = np.zeros(self.num_cards, dtype=np.int8)
        for c in self.player_hands[player]:
            hand_binary[c] = 1

        return {
            "hand": hand_binary,
            "top_card": self.discard_pile[-1],
            "pending_penalty": min(self.pending_penalty, 19),
            "action_mask": self. _get_action_mask(player)
        }

    def step(self, action):
        mask = self._get_action_mask(self.current_player)
        
        # Invalid Action Guardrail
        if mask[action] == 0:
            return self._get_obs(self.current_player), -10.0, False, False, {"error": "Invalid Move"}

        reward = 0
        terminated = False
        
        # Action logic
        if action == 54:  # Draw Card
            draw_count = max(1, self.pending_penalty)
            for _ in range(draw_count):
                if len(self.deck) > 0:
                    self.player_hands[self.current_player].append(self.deck.pop())
            self.pending_penalty = 0
        elif action < 54:  # Play Card
            card_played = action
            self.player_hands[self.current_player].remove(card_played)
            self.discard_pile.append(card_played)
            
            # Process Special Cards
            c_str = self.deck_cards[card_played]
            if c_str.startswith('2'):
                self.pending_penalty += 2
            elif c_str.startswith('3'):
                self.pending_penalty += 3
            elif "Joker" in c_str:
                self.pending_penalty += 5

        # Check win condition
        if len(self.player_hands[self.current_player]) == 0:
            reward = 100.0
            terminated = True
            return self._get_obs(self.current_player), reward, terminated, False, self._get_info()

        # Switch Player turn
        self.current_player = 1 - self.current_player
        return self._get_obs(self.current_player), reward, terminated, False, self._get_info()

    def _get_info(self):
        return {"player_0_cards": len(self.player_hands[0]), "player_1_cards": len(self.player_hands[1])}