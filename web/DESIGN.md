# DESIGN.md: Web Poker Game

The source of truth for how this game looks and behaves. If something is not covered here, choose the simpler option and note it. Do not invent new screens, features, colors or decoration.

## 1. Product

- No-Limit Texas Hold'em in the browser, up to 6 seats, **play chips only**. No real-money deposits, cash-out or purchases.
- Mood: a bright, chunky mobile casino game. Deep violet room, green felt, glossy buttons, gold coins. Not a SaaS dashboard, not a flat minimal app.
- The reference mockups set the mood and layout. Use an original name, logo, avatars, icons and art. Never crop or trace assets from the mockups.

## 2. Stack

- TypeScript, React, Vite, plain CSS with custom properties. No Tailwind or UI kit.
- DOM and SVG for the table, cards and chips. No canvas or WebGL.
- Game rules live in a pure TypeScript module with unit tests, with no UI imports.
- Build against local bots first. For multiplayer, the server deals and validates every action, and a client never receives another player's hidden cards.

## 3. Tokens

Put these in `tokens.css`. Components use tokens only, never raw hex.

```css
:root {
  /* room */
  --room-0: #0A0722;  --room-1: #230A44;  --room-2: #2D0F4F;  --room-3: #561D6C;
  /* table */
  --felt: #0D8C47;    --felt-edge: #1C6D42;  --rail: #181818;  --rim: #755A3C;
  /* panels (blue) */
  --panel: #24498D;   --panel-inset: #114D83;  --panel-edge: #66C4EA;  --hud: #438EC0;
  /* accents */
  --gold: #E8BC26;    --green: #72BC3C;   --violet: #6A25BE;  --ink: #322956;
  /* actions: top to bottom gradients */
  --act-go: linear-gradient(#ADDC34, #18A825);
  --act-fold: linear-gradient(#DD4182, #A90F4F);
  --act-raise: linear-gradient(#F4D23A, #D98A12);
  /* cards */
  --card: #EDEAF5;    --suit-red: #CF3E39;  --suit-black: #23173B;  --card-back: #FF4D50;
  --text: #FFFFFF;    --text-dim: #C9BFE6;

  --r-card: 8px;  --r-button: 6px;  --r-panel: 20px;  --r-pill: 999px;
  --shadow-lift: 0 4px 0 rgb(0 0 0 / .35), 0 8px 16px rgb(0 0 0 / .3);
}
```

Color meaning is fixed: gold is chips and rewards, green is safe to continue, pink is fold, amber is raise, blue is information.

### Type

- **Bebas Neue**: player names, chip counts, screen titles, "FOLD" and "LEVEL UP".
- **Rubik** 500/700: buttons, body text, panel details.
- Sizes on the 1920×1080 stage: 22, 28, 36, 48, 80. Nothing else.
- Numbers use `font-variant-numeric: tabular-nums`. Show `823,700` in balances and `1M` only on lobby cards.

## 4. Layout

- Design on a fixed **1920×1080 landscape stage**, then scale it uniformly to fit the viewport. Letterbox with `--room-0`.
- Portrait phones get a "Rotate your device" screen.
- Touch targets must be at least 44px **after scaling**. On small screens, enlarge the action buttons.

Table positions, as center points in stage pixels:

| Element | x, y |
|---|---|
| Table (stadium shape, 1420×640) | 960, 660 |
| Board, 5 slots of 112×164, gap 18 | 960, 540 |
| Pot label | 960, 390 |
| Hero seat (avatar left of hole cards) | 760, 910 |
| Seat 2, lower left | 200, 850 |
| Seat 3, upper left | 200, 420 |
| Seat 4, top left | 640, 160 |
| Seat 5, top right | 1310, 160 |
| Seat 6, right | 1720, 420 |
| Hero hole cards, 140×224, overlapping 35% | 960, 930 |
| Action buttons | anchored bottom right, 36px inset |
| Back button and player HUD | top left |
| Chip balance | top right |

## 5. Components

**Room background.** Radial gradient from `--room-3` to `--room-1` to `--room-0`, with a diagonal diamond lattice at 4% white. No particles or blurred blobs.

**Table.** Layers from outside in: dark padded rail, 8px wooden rim, felt with a radial gradient (`--felt` center, `--felt-edge` outside), then a 2px inner line at 20% white. It should look raised, with a soft shadow underneath.

**Seat.** 100px rounded-square avatar with a 5px dark frame, name below, stack in a dark pill with a chip icon. States:
- empty: blue silhouette with "+"
- active: gold ring that drains as the turn timer
- folded: avatar at 35% with "FOLD" over it
- all-in: "ALL IN" badge
- winner: crown and gold glow
- disconnected: grey, "Away"

**Card.** `--card` face, rank and small suit top left, one large suit lower right. SVG suits. Face cards use the large letter and suit, no illustrated royals. Backs are `--card-back` with a diamond pattern. Empty board slots are darker felt rectangles.

**Action buttons.** 200×68, gradient fill, 1px light top edge, `--shadow-lift`, white Rubik 700 with a dark text shadow. Press moves the button down 3px.
- Order: Fold, Check or Call, Raise.
- Labels carry the amount: "Call 2,000", "Raise to 6,000".
- Show only legal actions, and only on the hero's turn.

**Raise panel** (missing from the mockups, required). Slider, typed amount, and presets: Min, ½ Pot, Pot, All in. Confirm button repeats the exact amount.

**HUD.** Avatar, level star, XP bar, name, on a blue shape with a curved right end. Balance is a blue pill with an overlapping coin and a round gold "+" that opens a free daily chip claim.

**Lobby card.** Blue or green panel, `--r-panel`, 4px bright border, title badge overlapping the top edge, prize in an inset bar, then players online and entry fee. Locked: violet, dimmed, padlock, "Reach level 8".

## 6. Screens

Build only these.

1. **Home:** logo, HUD, three large mode tiles: 1 on 1 (violet), Tournament (pink), Friends (gold).
2. **Stake select:** horizontal row of lobby cards with the selected one centered and neighbors partly visible.
3. **Table:** as in section 4. Chat is a collapsed tab, bottom left.
4. **Hand result:** an overlay on the table that highlights the five winning cards and names the hand, e.g. "Sara wins 12,000 with a flush".
5. **Level up:** star, level number, red ribbon, coin stacks, "Prize 5,000", Continue button.

Ship 1 on 1 first. Show unfinished modes as "Coming soon".

## 7. Motion and sound

| Event | Motion |
|---|---|
| Deal | card slides from table center, 220ms, 80ms stagger |
| Board reveal | 3D flip, 300ms |
| Bet | chips slide from seat to pot, 350ms |
| Win | chips slide to winner, 600ms |
| Level up | star scales 0.6 to 1.05 to 1, 500ms |

Nothing loops except the turn timer. Honor `prefers-reduced-motion` by replacing movement with instant changes. Sound is optional and needs a mute button.

## 8. Rules the UI depends on

Cover these with tests: blinds (including heads-up order), minimum raise, short all-in not reopening betting, side pots, split pots and odd chips, best 5 of 7, wheel straight (A-2-3-4-5), turn timeout (check if legal, otherwise fold).

## 9. Do not

- Use emoji as icons, or Unicode suit characters for card art
- Use Inter, Arial or system fonts for visible UI
- Make flat white cards, grey 1px borders or generic glassmorphism
- Add a marketing landing page, stats dashboard, settings maze or gem shop
- Use placeholder text such as "Player 1" or lorem ipsum; give bots real names
- Mix icon styles: all icons are glossy SVG with a top-left light
- Copy the mockup typos; write "Prize", not "Price"
- Put text or controls over cards or the pot

## 10. Build order

Finish and check each step before starting the next.

1. Rules engine. **Check:** section 8 tests pass.
2. Tokens, stage scaling, card, chip, button and seat components on a `/kit` page. **Check:** every state is visible.
3. Static table. **Check:** screenshot at 1920×1080 and 844×390, compare with the reference, fix overlaps.
4. Playable hand against bots. **Check:** 100 automated hands finish and total chips are unchanged.
5. Home, stake select, result and level up. **Check:** full loop works by mouse, touch and keyboard with visible focus.
6. Motion, then sound.

In each report, state what was built, what was not, and attach screenshots. Do not claim a check passed without running it.
