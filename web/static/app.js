/* Poka Web Table — frontend application.
   Vanilla JavaScript, no build step and no external dependencies. */
(function () {
  'use strict';

  // -----------------------------------------------------------------------
  // Constants
  // -----------------------------------------------------------------------

  const STORAGE_SETTINGS = 'poka.settings.v1';
  const STORAGE_SOUND = 'poka.sound.v1';
  const RESUME_KEY = 'poka.active_game.v1';
  const HUMAN_SEAT = 0;

  const SUIT_INFO = {
    hearts: { symbol: '♥', name: 'Hearts', red: true },
    diamonds: { symbol: '♦', name: 'Diamonds', red: true },
    spades: { symbol: '♠', name: 'Spades', red: false },
    flowers: { symbol: '✿', name: 'Flowers', red: false },
  };
  const SUIT_ORDER = ['hearts', 'diamonds', 'spades', 'flowers'];
  const SUIT_ART = {
    hearts:
      '<path d="M12 21.2C9.4 19.1 3 14.4 3 8.9 3 5.6 5.5 3.2 8.6 3.2c1.6 0 3 .8 3.9 2.1.9-1.3 2.3-2.1 3.9-2.1 3.1 0 5.6 2.4 5.6 5.7 0 5.5-6.4 10.2-10 12.3Z"/>',
    diamonds:
      '<path d="M12 2 21 12l-9 10L3 12 12 2Zm0 4.4L7.1 12l4.9 5.6 4.9-5.6L12 6.4Z"/>',
    spades:
      '<path d="M12 2.2C9.1 6.1 4 8.9 4 13.1 4 16 6.1 18 8.7 18c1.1 0 2.2-.4 3.1-1.1-.2 1.9-1 3.4-2.6 4.6h5.6c-1.6-1.2-2.4-2.7-2.6-4.6.9.7 2 1.1 3.1 1.1 2.6 0 4.7-2 4.7-4.9C20 8.9 14.9 6.1 12 2.2Z"/>',
    flowers:
      '<circle cx="12" cy="7.2" r="4"/><circle cx="7.2" cy="12" r="4"/><circle cx="16.8" cy="12" r="4"/><circle cx="12" cy="16.8" r="4"/><path d="M11 16.5h2V22h-2z"/>',
  };
  const JOKER_STAR_ART =
    '<path d="M12 1.8l3 6.3 6.9.8-5.1 4.7 1.4 6.8L12 17l-6.2 3.4 1.4-6.8L2.1 8.9l6.9-.8z"/>';
  function suitSvg(suit) {
    const art = SUIT_ART[suit] || '';
    return (
      '<svg class="suit-icon suit-icon-' +
      escapeHtml(suit || 'none') +
      '" viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
      art +
      '</svg>'
    );
  }
  function jokerStarSvg() {
    return (
      '<svg class="suit-icon joker-star-svg" viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
      JOKER_STAR_ART +
      '</svg>'
    );
  }
  const COURT_RANKS = new Set(['A', 'J', 'Q', 'K']);
  const SAFE_TONES = new Set(['human', 'heuristic', 'random', 'mixed', 'ppo']);
  const CONFETTI_COLORS = ['#E8BC26', '#72BC3C', '#FF4D50', '#6A25BE', '#66C4EA', '#FFFFFF', '#F4D23A'];

  const ICONS = {
    check:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7"/></svg>',
    skipForward:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5.5 13.5 12 5 18.5v-13Z"/><path d="M18.5 5.5v13"/></svg>',
    pick:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 4v12.5"/><path d="m7.5 12 4.5 4.5 4.5-4.5"/><path d="M5 20h14"/></svg>',
    clockwise:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v5h-5"/></svg>',
    counterClockwise:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.34-5.66"/><path d="M4 4v5h5"/></svg>',
    trophy:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 4h8v4.5a4 4 0 0 1-8 0V4Z"/><path d="M8 5.5H5v1.2A3 3 0 0 0 8 9.7M16 5.5h3v1.2a3 3 0 0 1-3 3"/><path d="M12 12.5V17M8.5 20h7M10 17h4"/></svg>',
    cardLose:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="3" width="14" height="18" rx="2.5"/><path d="M9 8h6M9 12h4"/><path d="m9.5 16 4 3m0-3-4 3"/></svg>',
    draw:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 8h16M4 16h16"/><path d="m8 5-4 3 4 3M16 13l4 3-4 3"/></svg>',
  };

  // -----------------------------------------------------------------------
  // DOM references
  // -----------------------------------------------------------------------

  const $ = (id) => document.getElementById(id);
  const els = {
    boot: $('boot'),
    brandHome: $('brand-home'),
    btnRules: $('btn-rules'),
    btnSound: $('btn-sound'),
    soundIconOn: $('sound-icon-on'),
    soundIconOff: $('sound-icon-off'),
    soundLabel: $('sound-label'),
    btnNewGame: $('btn-new-game'),
    lobbyScreen: $('lobby-screen'),
    heroFan: $('hero-fan'),
    setupForm: $('setup-form'),
    modelList: $('model-list'),
    modelCountHint: $('model-count-hint'),
    modelNote: $('model-note'),
    opponentOptions: $('opponent-options'),
    seedDetails: $('seed-details'),
    seedInput: $('seed-input'),
    setupError: $('setup-error'),
    dealBtn: $('deal-btn'),
    gameScreen: $('game-screen'),
    tableSurface: $('table-surface'),
    opponentsLayer: $('opponents-layer'),
    centerArea: $('center-area'),
    turnBar: $('turn-bar'),
    handMeta: $('hand-meta'),
    handTip: $('hand-tip'),
    hand: $('hand'),
    panelFacts: $('panel-facts'),
    livePill: $('live-pill'),
    liveLabel: $('live-label'),
    log: $('log'),
    sidebarRules: $('sidebar-rules'),
    rulesOverlay: $('rules-overlay'),
    rulesClose: $('rules-close'),
    rulesDone: $('rules-done'),
    suitOverlay: $('suit-overlay'),
    suitClose: $('suit-close'),
    suitPreview: $('suit-preview'),
    suitOptions: $('suit-options'),
    leaveOverlay: $('leave-overlay'),
    leaveCancel: $('leave-cancel'),
    leaveConfirm: $('leave-confirm'),
    resultOverlay: $('result-overlay'),
    resultClose: $('result-close'),
    resultModal: document.querySelector('#result-overlay .result-modal'),
    resultEmblem: $('result-emblem'),
    resultKicker: $('result-kicker'),
    resultTitle: $('result-title'),
    resultSubtitle: $('result-subtitle'),
    resultStats: $('result-stats'),
    finalHands: $('final-hands'),
    resultSetup: $('result-setup'),
    resultAgain: $('result-again'),
    toasts: $('toasts'),
    confettiLayer: $('confetti-layer'),
    srStatus: $('sr-status'),
  };

  // -----------------------------------------------------------------------
  // State
  // -----------------------------------------------------------------------

  const state = {
    models: [],
    defaultModel: 'heuristic',
    opponentOptions: [1, 2, 3],
    hasPpo: false,
    modelsRepo: 'Omballa/kadi-gym',
    modelsError: null,
    seedRange: { min: 0, max: 2147483647 },
    setup: { modelId: 'heuristic', opponents: 1 },

    snapshot: null,
    view: null,
    players: [],
    hand: [],
    legalMoves: [],
    log: [],
    prompt: '',

    busy: false,
    animating: false,
    creating: false,
    lastEvent: null,
    suitChoice: null,
    resultDismissedFor: null,
    lastFocus: null,

    soundOn: readStorage(STORAGE_SOUND) !== 'off',
    lastInvalidToastAt: 0,
  };

  let layoutFrame = null;
  const reducedMotion = window.matchMedia
    ? window.matchMedia('(prefers-reduced-motion: reduce)')
    : { matches: false };

  // -----------------------------------------------------------------------
  // Small utilities
  // -----------------------------------------------------------------------

  function clone(value) {
    return JSON.parse(JSON.stringify(value));
  }

  function escapeHtml(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function sleep(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  function readStorage(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (err) {
      return null;
    }
  }

  function writeStorage(key, value) {
    try {
      if (value === null) window.localStorage.removeItem(key);
      else window.localStorage.setItem(key, value);
    } catch (err) {
      /* storage unavailable: ignore */
    }
  }

  function readSession(key) {
    try {
      return window.sessionStorage.getItem(key);
    } catch (err) {
      return null;
    }
  }

  function writeSession(key, value) {
    try {
      if (value === null) window.sessionStorage.removeItem(key);
      else window.sessionStorage.setItem(key, value);
    } catch (err) {
      /* storage unavailable: ignore */
    }
  }

  function removeSession(key) {
    writeSession(key, null);
  }

  function safeTone(tone) {
    return SAFE_TONES.has(tone) ? tone : 'heuristic';
  }

  class ApiError extends Error {
    constructor(status, code, message) {
      super(message);
      this.name = 'ApiError';
      this.status = status;
      this.code = code;
    }
  }

  async function apiRequest(path, options) {
    const opts = options || {};
    const controller = new AbortController();
    const timeoutMs = opts.timeout || 45000;
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    let response;
    try {
      response = await window.fetch(path, {
        method: opts.method || 'GET',
        headers: Object.assign(
          { Accept: 'application/json' },
          opts.body !== undefined ? { 'Content-Type': 'application/json' } : {}
        ),
        body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
        signal: controller.signal,
      });
    } catch (err) {
      if (err && err.name === 'AbortError') {
        throw new ApiError(0, 'timeout', 'The table took too long to answer. Please try again.');
      }
      throw new ApiError(0, 'network', 'Cannot reach the Poka server. Check that it is still running.');
    } finally {
      window.clearTimeout(timer);
    }

    let data = null;
    const text = await response.text();
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (err) {
        data = null;
      }
    }
    if (!response.ok) {
      const message =
        (data && data.error && data.error.message) ||
        'Something went wrong on the server. Please try again.';
      const code = (data && data.error && data.error.code) || 'http_error';
      throw new ApiError(response.status, code, message);
    }
    if (data === null) {
      throw new ApiError(response.status, 'bad_response', 'The server sent an unexpected response.');
    }
    return data;
  }

  function srSay(text) {
    if (!text) return;
    window.setTimeout(() => {
      els.srStatus.textContent = text;
    }, 25);
  }

  function toast(message, tone, duration) {
    if (!message) return;
    const node = document.createElement('div');
    node.className =
      'toast' + (tone === 'warn' ? ' is-warn' : tone === 'error' ? ' is-error' : '');
    node.textContent = message;
    els.toasts.appendChild(node);
    while (els.toasts.children.length > 3) {
      els.toasts.firstElementChild.remove();
    }
    window.setTimeout(() => {
      node.classList.add('is-out');
      window.setTimeout(() => node.remove(), 280);
    }, duration || 3200);
  }

  // -----------------------------------------------------------------------
  // Sounds (synthesised with Web Audio; no audio files needed)
  // -----------------------------------------------------------------------

  const Sound = {
    ctx: null,
    ensureContext: function () {
      if (!state.soundOn) return null;
      try {
        const AudioCtor = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtor) return null;
        if (!this.ctx) this.ctx = new AudioCtor();
        if (this.ctx.state === 'suspended') {
          this.ctx.resume().catch(() => {});
        }
        return this.ctx;
      } catch (err) {
        return null;
      }
    },
    tone: function (freq, duration, options) {
      const opts = options || {};
      const ctx = this.ensureContext();
      if (!ctx) return;
      try {
        const start = ctx.currentTime + (opts.delay || 0);
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const peak = opts.gain || 0.04;
        osc.type = opts.type || 'sine';
        osc.frequency.setValueAtTime(freq, start);
        if (opts.slideTo) {
          osc.frequency.exponentialRampToValueAtTime(opts.slideTo, start + duration);
        }
        gain.gain.setValueAtTime(0.0001, start);
        gain.gain.exponentialRampToValueAtTime(peak, start + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(start);
        osc.stop(start + duration + 0.04);
      } catch (err) {
        /* audio is a progressive enhancement */
      }
    },
    play: function (kind) {
      if (!state.soundOn) return;
      switch (kind) {
        case 'play':
          this.tone(520, 0.085, { type: 'triangle', gain: 0.045, slideTo: 300 });
          break;
        case 'ace_suit':
          this.tone(660, 0.09, { type: 'triangle', gain: 0.05, slideTo: 440 });
          this.tone(880, 0.12, { type: 'sine', gain: 0.032, delay: 0.06 });
          break;
        case 'nullify':
          [700, 900, 1150].forEach((f, i) =>
            this.tone(f, 0.11, { type: 'sine', gain: 0.038, delay: i * 0.06 })
          );
          break;
        case 'pick':
          this.tone(300, 0.08, { type: 'sine', gain: 0.04 });
          this.tone(240, 0.1, { type: 'sine', gain: 0.04, delay: 0.08 });
          break;
        case 'end_turn':
          this.tone(380, 0.07, { type: 'sine', gain: 0.028 });
          break;
        case 'deal':
          [392, 523.25, 659.25].forEach((f, i) =>
            this.tone(f, 0.14, { type: 'triangle', gain: 0.04, delay: i * 0.07 })
          );
          break;
        case 'win':
          [523.25, 659.25, 783.99, 1046.5].forEach((f, i) =>
            this.tone(f, 0.24, { type: 'triangle', gain: 0.055, delay: i * 0.11 })
          );
          break;
        case 'loss':
          this.tone(330, 0.2, { type: 'sine', gain: 0.045 });
          this.tone(247, 0.3, { type: 'sine', gain: 0.045, delay: 0.16 });
          break;
        case 'draw':
          this.tone(392, 0.18, { type: 'sine', gain: 0.04 });
          this.tone(392, 0.22, { type: 'sine', gain: 0.04, delay: 0.18 });
          break;
        case 'tap':
          this.tone(440, 0.04, { type: 'triangle', gain: 0.024 });
          break;
        default:
          break;
      }
    },
  };

  function updateSoundButton() {
    els.soundIconOn.hidden = !state.soundOn;
    els.soundIconOff.hidden = state.soundOn;
    els.soundLabel.textContent = 'Sound';
    els.btnSound.setAttribute('aria-label', state.soundOn ? 'Mute sound' : 'Turn sound on');
    els.btnSound.setAttribute('title', state.soundOn ? 'Mute sound' : 'Turn sound on');
  }

  // -----------------------------------------------------------------------
  // Card rendering helpers
  // -----------------------------------------------------------------------

  function cardInner(card) {
    if (card.is_joker) {
      return (
        '<span class="card-corner card-corner-tl"><b class="joker-word">JOKER</b><i>' + jokerStarSvg() + '</i></span>' +
        '<span class="card-center joker-center"><span class="joker-star">' + jokerStarSvg() + '</span></span>'
      );
    }
    const rank = escapeHtml(card.rank);
    const suit = suitSvg(card.suit);
    return (
      '<span class="card-corner card-corner-tl"><b>' + rank + '</b><i>' + suit + '</i></span>' +
      '<span class="card-center"><span class="card-center-suit">' + suit + '</span></span>'
    );
  }

  function cardMarkup(card, options) {
    const opts = options || {};
    const tag = opts.tag || 'div';
    const classes = ['card', card.is_red ? 'is-red' : 'is-black'];
    if (card.is_joker) classes.push('is-joker');
    else if (COURT_RANKS.has(card.rank)) classes.push('is-court');
    if (opts.className) classes.push(opts.className);
    const attrs = opts.attrs ? ' ' + opts.attrs : '';
    return (
      '<' + tag + ' class="' + classes.join(' ') + '"' + attrs + '>' + cardInner(card) + '</' + tag + '>'
    );
  }

  function makeSuitCard(rank, suit) {
    const info = SUIT_INFO[suit];
    const code = { hearts: 'H', diamonds: 'D', spades: 'S', flowers: 'F' }[suit];
    return {
      id: rank + code,
      rank: rank,
      suit: suit,
      symbol: info.symbol,
      color: info.red ? 'red' : 'black',
      is_red: info.red,
      is_joker: false,
      label: rank + info.symbol,
      display: rank + info.symbol,
    };
  }

  function makeJokerCard(color) {
    return {
      id: color === 'red' ? 'JR' : 'JB',
      rank: 'Joker',
      suit: null,
      symbol: '★',
      color: color,
      is_red: color === 'red',
      is_joker: true,
      label: 'Joker(' + color + ')',
      display: color === 'red' ? 'Red Joker' : 'Black Joker',
    };
  }

  function renderHeroCards() {
    if (!els.heroFan) return;
    const cards = [
      makeSuitCard('10', 'diamonds'),
      makeSuitCard('Q', 'spades'),
      makeSuitCard('A', 'hearts'),
      makeSuitCard('8', 'flowers'),
      makeJokerCard('red'),
    ];
    els.heroFan.innerHTML = cards
      .map((card) => cardMarkup(card, { attrs: 'aria-hidden="true"' }))
      .join('');
  }

  // -----------------------------------------------------------------------
  // Overlay helpers
  // -----------------------------------------------------------------------

  function visibleOverlays() {
    return Array.from(document.querySelectorAll('.overlay')).filter((node) => !node.hidden);
  }

  function updateModalOpenClass() {
    document.body.classList.toggle('modal-open', visibleOverlays().length > 0);
  }

  function openOverlay(overlay, focusTarget) {
    if (!overlay) return;
    const active = document.activeElement;
    if (active && active !== document.body) state.lastFocus = active;
    overlay.hidden = false;
    updateModalOpenClass();
    const target =
      focusTarget ||
      overlay.querySelector('.modal-close, button:not([disabled]), [href], input:not([disabled])');
    if (target && typeof target.focus === 'function') {
      window.setTimeout(() => {
        if (!overlay.hidden) target.focus({ preventScroll: true });
      }, 30);
    }
  }

  function closeOverlay(overlay, options) {
    const opts = options || {};
    if (!overlay || overlay.hidden) return;
    overlay.hidden = true;
    updateModalOpenClass();
    const target = state.lastFocus;
    state.lastFocus = null;
    if (
      opts.restoreFocus !== false &&
      target &&
      target !== document.body &&
      document.contains(target) &&
      !target.disabled &&
      typeof target.focus === 'function' &&
      target.offsetParent !== null
    ) {
      target.focus({ preventScroll: true });
    }
  }

  function closeAllOverlaysSilently() {
    [els.rulesOverlay, els.suitOverlay, els.leaveOverlay, els.resultOverlay].forEach((overlay) => {
      if (overlay) overlay.hidden = true;
    });
    updateModalOpenClass();
    els.confettiLayer.innerHTML = '';
    state.lastFocus = null;
  }

  function openRules() {
    openOverlay(els.rulesOverlay, els.rulesClose);
  }

  // -----------------------------------------------------------------------
  // Lobby: setup, models, creating a game
  // -----------------------------------------------------------------------

  function loadSavedSetup() {
    let saved = {};
    try {
      saved = JSON.parse(readStorage(STORAGE_SETTINGS) || '{}') || {};
    } catch (err) {
      saved = {};
    }
    const ids = new Set(state.models.map((m) => m.id));
    let modelId = saved.modelId;
    if (!ids.has(modelId)) {
      modelId = ids.has(state.defaultModel) ? state.defaultModel : state.models[0]?.id || state.defaultModel;
    }
    let opponents = Number(saved.opponents);
    if (!state.opponentOptions.includes(opponents)) opponents = 1;
    state.setup = { modelId: modelId, opponents: opponents };
  }

  function saveSetup() {
    writeStorage(STORAGE_SETTINGS, JSON.stringify(state.setup));
  }

  function renderModelList() {
    if (!els.modelList) return;
    els.modelList.innerHTML = state.models
      .map((model) => {
        const tone = safeTone(model.tone);
        const checked = model.id === state.setup.modelId ? ' checked' : '';
        return (
          '<label class="model-option">' +
          '<input class="sr-radio" type="radio" name="model" value="' +
          escapeHtml(model.id) +
          '"' +
          checked +
          '>' +
          '<span class="model-body">' +
          '<span class="model-mark mark-' +
          tone +
          '" aria-hidden="true">' +
          escapeHtml(model.glyph || '?') +
          '</span>' +
          '<span class="model-copy">' +
          '<span class="model-name-row"><span class="model-name">' +
          escapeHtml(model.name) +
          '</span><span class="model-tagline">' +
          escapeHtml(model.tagline || '') +
          '</span></span>' +
          '<span class="model-desc">' +
          escapeHtml(model.description || '') +
          '</span>' +
          '</span>' +
          '<span class="model-check" aria-hidden="true">' +
          ICONS.check +
          '</span>' +
          '</span>' +
          '</label>'
        );
      })
      .join('');

    const ppoCount = state.models.filter((m) => m.kind === 'ppo').length;
    els.modelCountHint.textContent = state.models.length
      ? state.models.length + ' available' + (ppoCount ? ' · ' + ppoCount + ' trained' : '')
      : '';
  }

  function updateModelNote() {
    if (!els.modelNote) return;
    const selected = state.models.find((m) => m.id === state.setup.modelId);
    if (state.hasPpo) {
      if (selected && selected.kind === 'ppo') {
        els.modelNote.hidden = false;
        els.modelNote.textContent =
          'Trained PPO models download from GitHub releases and load on first use — the first deal can take a few seconds.';
      } else {
        els.modelNote.hidden = true;
        els.modelNote.innerHTML = '';
      }
      return;
    }
    els.modelNote.hidden = false;
    if (state.modelsError) {
      els.modelNote.textContent =
        'Could not load trained models from GitHub releases (' +
        state.modelsRepo +
        '): ' +
        state.modelsError +
        '. Built-in bots still work.';
      return;
    }
    els.modelNote.innerHTML =
      'Trained MaskablePPO models are hosted as <code>.zip</code> assets in GitHub releases of <code>' +
      escapeHtml(state.modelsRepo) +
      '</code> — the most recent releases appear first.';
  }

  function applySetupToForm() {
    document.querySelectorAll('input[name="model"]').forEach((input) => {
      input.checked = input.value === state.setup.modelId;
    });
    document.querySelectorAll('input[name="opponents"]').forEach((input) => {
      input.checked = Number(input.value) === state.setup.opponents;
    });
  }

  function setSetupError(message) {
    if (!message) {
      els.setupError.hidden = true;
      els.setupError.textContent = '';
      return;
    }
    els.setupError.textContent = message;
    els.setupError.hidden = false;
  }

  function setDealLoading(loading) {
    els.dealBtn.classList.toggle('is-loading', loading);
    els.dealBtn.disabled = loading;
    els.dealBtn.setAttribute('aria-busy', loading ? 'true' : 'false');
    const textEl = els.dealBtn.querySelector('.btn-text');
    if (textEl) textEl.textContent = loading ? 'Dealing…' : 'Deal me in';
    els.setupForm.querySelectorAll('input').forEach((input) => {
      input.disabled = loading;
    });
    if (els.seedDetails) {
      els.seedDetails.style.pointerEvents = loading ? 'none' : '';
    }
  }

  function readSeedInput() {
    const raw = els.seedInput.value.trim();
    if (raw === '') return { ok: true, seed: null };
    if (!/^\d+$/.test(raw)) return { ok: false, message: 'Seed must be a whole number, or left blank.' };
    const value = Number(raw);
    if (
      !Number.isSafeInteger(value) ||
      value < state.seedRange.min ||
      value > state.seedRange.max
    ) {
      return {
        ok: false,
        message:
          'Seed must be between ' +
          state.seedRange.min.toLocaleString('en-US') +
          ' and ' +
          state.seedRange.max.toLocaleString('en-US') +
          ', or left blank.',
      };
    }
    return { ok: true, seed: value };
  }

  async function fetchNewGame(payload) {
    const snap = await apiRequest('/api/games', {
      method: 'POST',
      body: payload,
      timeout: 150000,
    });
    if (!snap || typeof snap.game_id !== 'string') {
      throw new ApiError(500, 'bad_response', 'The server sent an unexpected response.');
    }
    return snap;
  }

  async function onSetupSubmit(event) {
    event.preventDefault();
    if (state.creating) return;
    setSetupError('');
    if (!state.models.length) {
      setSetupError('No opponent models are available yet. Make sure the Poka server is running, then reload.');
      return;
    }
    const seedResult = readSeedInput();
    if (!seedResult.ok) {
      setSetupError(seedResult.message);
      els.seedInput.focus();
      return;
    }
    const payload = {
      model_id: state.setup.modelId,
      opponents: state.setup.opponents,
    };
    if (seedResult.seed !== null) payload.seed = seedResult.seed;

    state.creating = true;
    setDealLoading(true);
    try {
      const snap = await fetchNewGame(payload);
      writeSession(RESUME_KEY, snap.game_id);
      enterGameWithSnapshot(snap, { resumed: false });
      Sound.play('deal');
    } catch (err) {
      setSetupError(err.message || 'Could not start a new game. Please try again.');
    } finally {
      state.creating = false;
      setDealLoading(false);
    }
  }

  async function createGameFromCurrent(triggerBtn) {
    if (!state.snapshot || state.creating || state.busy || state.animating) return;
    const payload = {
      model_id: state.snapshot.model.id,
      opponents: state.snapshot.num_players - 1,
    };
    state.creating = true;
    setButtonLoading(triggerBtn, true);
    try {
      const snap = await fetchNewGame(payload);
      writeSession(RESUME_KEY, snap.game_id);
      enterGameWithSnapshot(snap, { resumed: false });
      Sound.play('deal');
    } catch (err) {
      toast(err.message || 'Could not start a new game. Please try again.', 'error', 4200);
    } finally {
      state.creating = false;
      if (triggerBtn && document.contains(triggerBtn)) {
        setButtonLoading(triggerBtn, false);
      }
    }
  }

  function setButtonLoading(btn, loading) {
    if (!btn) return;
    btn.classList.toggle('is-loading', loading);
    btn.disabled = loading;
    btn.setAttribute('aria-busy', loading ? 'true' : 'false');
  }

  // -----------------------------------------------------------------------
  // Screen switching
  // -----------------------------------------------------------------------

  function showLobbyScreen() {
    closeAllOverlaysSilently();
    els.gameScreen.hidden = true;
    els.lobbyScreen.hidden = false;
    document.body.classList.remove('mode-game');
    document.body.classList.add('mode-lobby');
    window.scrollTo(0, 0);
  }

  function showGameScreen() {
    els.lobbyScreen.hidden = true;
    els.gameScreen.hidden = false;
    document.body.classList.remove('mode-lobby');
    document.body.classList.add('mode-game');
    window.scrollTo(0, 0);
  }

  function resetGameState() {
    state.snapshot = null;
    state.view = null;
    state.players = [];
    state.hand = [];
    state.legalMoves = [];
    state.log = [];
    state.prompt = '';
    state.busy = false;
    state.animating = false;
    state.creating = false;
    state.lastEvent = null;
    state.suitChoice = null;
    state.resultDismissedFor = null;
  }

  function enterGameWithSnapshot(snap, options) {
    const opts = options || {};
    closeAllOverlaysSilently();
    state.busy = false;
    state.animating = false;
    state.creating = false;
    state.suitChoice = null;
    state.lastEvent = null;
    state.resultDismissedFor = null;
    showGameScreen();
    applySnapshot(snap);
    if (snap.status === 'over') {
      const delay = opts.resumed ? 480 : 720;
      window.setTimeout(() => {
        if (state.snapshot && state.snapshot.game_id === snap.game_id) {
          maybeShowResult({ celebrate: !opts.resumed });
        }
      }, delay);
    }
  }

  function leaveGame() {
    if (state.busy || state.animating) {
      toast('Hold on — the table is still resolving a move.', 'warn');
      return;
    }
    removeSession(RESUME_KEY);
    resetGameState();
    showLobbyScreen();
    // Refresh setup selection in case anything changed. Clear a previous
    // seed so leaving the table never accidentally replays the same deal.
    loadSavedSetup();
    renderModelList();
    applySetupToForm();
    updateModelNote();
    setSetupError('');
    els.seedInput.value = '';
    if (els.seedDetails) els.seedDetails.open = false;
  }

  function requestLeave() {
    if (state.creating) return;
    if (!state.snapshot) {
      window.scrollTo({ top: 0, behavior: reducedMotion.matches ? 'auto' : 'smooth' });
      return;
    }
    if (state.busy || state.animating) {
      toast('Hold on — the table is still resolving a move.', 'warn');
      return;
    }
    if (state.snapshot.status === 'over') {
      leaveGame();
      return;
    }
    openOverlay(els.leaveOverlay, els.leaveCancel);
  }

  // -----------------------------------------------------------------------
  // Snapshot application and rendering
  // -----------------------------------------------------------------------

  function applySnapshot(snap, options) {
    const opts = options || {};
    state.snapshot = snap;
    state.view = clone(snap.public || {});
    state.players = Array.isArray(snap.players) ? snap.players : [];
    state.hand = Array.isArray(snap.you && snap.you.hand) ? snap.you.hand : [];
    state.legalMoves = Array.isArray(snap.you && snap.you.legal_moves) ? snap.you.legal_moves : [];
    state.log = Array.isArray(snap.log) ? snap.log.slice() : [];
    state.prompt = (snap.you && snap.you.prompt) || '';
    state.lastEvent = null;
    renderAll({ newSeq: opts.newSeq !== undefined ? opts.newSeq : null });
  }

  function renderAll(options) {
    const opts = options || {};
    if (!state.snapshot || !state.view) return;
    renderLivePill();
    renderPanelFacts();
    renderTurnBar();
    renderCenter();
    renderOpponents();
    renderHand();
    renderLog(opts.newSeq !== undefined ? opts.newSeq : null);
  }

  function playerName(seat) {
    const player = state.players.find((p) => p.seat === seat);
    if (player) return player.name;
    return seat === HUMAN_SEAT ? 'You' : 'Bot ' + seat;
  }

  function renderLivePill() {
    const over = state.snapshot.status === 'over';
    els.livePill.classList.toggle('is-over', over);
    els.liveLabel.textContent = over ? 'Final' : 'Live';
  }

  function renderPanelFacts() {
    const snap = state.snapshot;
    const model = snap.model || {};
    const opponents = snap.num_players - 1;
    const tone = safeTone(model.tone);
    els.panelFacts.innerHTML =
      '<span class="fact-chip"><span class="fact-mark mark-' +
      tone +
      '" aria-hidden="true">' +
      escapeHtml(model.glyph || 'AI') +
      '</span><b>' +
      escapeHtml(model.name || 'Bot') +
      '</b></span>' +
      '<span class="fact-chip">' +
      opponents +
      ' opponent' +
      (opponents === 1 ? '' : 's') +
      '</span>' +
      '<span class="fact-chip">' +
      snap.num_players +
      ' players</span>' +
      '<span class="fact-chip fact-seed" title="Game seed — reuse it in Game options to replay this deal">Seed ' +
      escapeHtml(String(snap.seed)) +
      '</span>';
    els.tableSurface.dataset.opponents = String(opponents);
  }

  function turnActionsHtml() {
    const view = state.view;
    const moves = state.legalMoves || [];
    const cardPlayable = moves.some((m) => Boolean(m.card));
    const pick = moves.find((m) => m.type === 'pick');
    const end = moves.find((m) => m.type === 'end_turn');
    let html = '';

    if (end) {
      const passPenalty = view.phase === 'penalty' && view.turn_penalty_added;
      const label = passPenalty ? 'Pass the penalty' : 'End turn';
      const primary = !cardPlayable && !pick;
      html +=
        '<button type="button" class="btn ' +
        (primary ? 'btn-primary' : 'btn-ghost') +
        ' btn-sm" data-turn-action="action" data-action="' +
        end.action +
        '"><span class="btn-text">' +
        label +
        '</span>' +
        ICONS.skipForward +
        '</button>';
    }
    if (pick) {
      const primary = !cardPlayable;
      html +=
        '<button type="button" class="btn ' +
        (primary ? 'btn-primary' : 'btn-ghost') +
        ' btn-sm" data-turn-action="action" data-action="' +
        pick.action +
        '"><span class="btn-text">' +
        escapeHtml(pick.label || 'Pick a card') +
        '</span>' +
        ICONS.pick +
        '</button>';
    }
    return html;
  }

  function roundSummaryShort() {
    const snap = state.snapshot;
    const res = snap && snap.result;
    if (!res) return 'Round complete.';
    if (res.outcome === 'win') return 'You emptied your hand with a normal card. Nicely played.';
    if (res.outcome === 'loss') return (res.winner_name || 'Your opponent') + ' got there first. Deal again?';
    return 'The draw pile and discard pile ran out — a draw.';
  }

  function overActionsHtml() {
    return (
      '<button type="button" class="btn btn-ghost btn-sm" data-turn-action="setup"><span class="btn-text">Change setup</span></button>' +
      '<button type="button" class="btn btn-primary btn-sm" data-turn-action="again"><span class="btn-text">Play again</span><span class="btn-spinner" aria-hidden="true"></span></button>'
    );
  }

  function renderTurnBar() {
    const snap = state.snapshot;
    const view = state.view;
    if (!snap || !view) return;

    const over = snap.status === 'over' || view.is_over || view.phase === 'game_over';
    const rolling = state.busy || state.animating;
    let kicker = 'Your turn';
    let promptText = state.prompt || '';
    let waiting = false;
    let dots = false;
    let actions = '';

    if (over) {
      waiting = true;
      kicker = 'Round complete';
      promptText = roundSummaryShort();
      actions = overActionsHtml();
    } else if (rolling) {
      waiting = true;
      if (state.animating) {
        const current = view.current_player;
        if (current === HUMAN_SEAT) {
          kicker = 'Your turn';
          promptText = 'Back to you in a moment';
        } else {
          kicker = playerName(current) + ' is thinking';
          promptText = 'Choosing a move';
        }
      } else {
        kicker = 'Playing your move';
        promptText = 'Sending it to the table';
      }
      dots = true;
    } else if (view.current_player !== HUMAN_SEAT) {
      waiting = true;
      kicker = playerName(view.current_player) + ' is up';
      promptText = 'Waiting for the table';
      dots = true;
    } else {
      actions = turnActionsHtml();
    }

    els.turnBar.classList.toggle('is-waiting', waiting);
    els.turnBar.classList.toggle('is-busy', rolling);
    els.turnBar.innerHTML =
      '<div class="turn-prompt">' +
      '<span class="turn-kicker"><i class="kicker-dot"></i>' +
      escapeHtml(kicker) +
      '</span>' +
      '<p class="turn-text">' +
      escapeHtml(promptText) +
      (dots
        ? '<span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>'
        : '') +
      '</p>' +
      '</div>' +
      (actions ? '<div class="turn-actions">' + actions + '</div>' : '');
  }

  function targetHtml(view) {
    if (view.active_suit && view.active_rank) {
      const info = SUIT_INFO[view.active_suit] || { symbol: '', name: '', red: true };
      const cls = info.red ? 'suit-red' : 'suit-black';
      const suitHtml =
        '<span class="' +
        cls +
        ' suit-target">' +
        suitSvg(view.active_suit) +
        ' ' +
        escapeHtml(info.name) +
        '</span>';
      const isAceCall = view.active_rank === 'A' && view.top_card && view.top_card.rank === 'A';
      return (
        '<b>' +
        escapeHtml(isAceCall ? 'A' : view.active_rank) +
        '</b> or ' +
        suitHtml
      );
    }
    if (view.active_color) {
      const red = view.active_color === 'red';
      return (
        '<span class="' +
        (red ? 'suit-red' : 'suit-black') +
        '">any ' +
        escapeHtml(view.active_color) +
        ' card</span>'
      );
    }
    return '<span>—</span>';
  }

  function renderCenter() {
    const view = state.view;
    if (!view) return;
    const top = view.top_card;
    const ev = state.lastEvent;
    const cardDrop = ev && (ev.kind === 'play' || ev.kind === 'ace_suit' || ev.kind === 'nullify');
    const justPicked = ev && ev.kind === 'pick';
    const drawCount = view.draw_count;
    const drawBacks = drawCount > 0 ? '<span class="card-back"></span>'.repeat(3) : '';
    const floatEl =
      justPicked && ev.pick_count > 0
        ? '<span class="pile-float">+' + escapeHtml(String(ev.pick_count)) + '</span>'
        : '';

    const directionLabel = view.direction === 1 ? 'Clockwise' : 'Counter-clockwise';
    const directionIcon = view.direction === 1 ? ICONS.clockwise : ICONS.counterClockwise;

    let phaseChip = '';
    if (view.phase === 'j_chain') phaseChip = '<span class="phase-pill">Jack skip</span>';
    else if (view.phase === 'k_chain') phaseChip = '<span class="phase-pill">King reverse</span>';
    else if (view.phase === 'card_less') phaseChip = '<span class="phase-pill">Recover</span>';

    let extras = '';
    if (view.penalty_total > 0) {
      extras +=
        '<span class="meta-pill penalty-pill">Penalty <b>+' +
        escapeHtml(String(view.penalty_total)) +
        '</b></span>';
    }
    const q = view.question;
    if (q) {
      if (q.answer_rank) {
        extras +=
          '<span class="meta-pill question-pill">Answer with <b>' +
          escapeHtml(q.answer_rank) +
          's</b></span>';
      } else {
        extras +=
          '<span class="meta-pill question-pill">Question · <b>' +
          escapeHtml(q.last_question_rank) +
          (q.last_question_suit ? suitSvg(q.last_question_suit) : escapeHtml(q.last_question_suit_symbol || '')) +
          '</b></span>';
      }
    }

    els.centerArea.innerHTML =
      '<div class="center-status">' +
      '<span class="round-pill" title="Direction of play">' +
      directionIcon +
      '<span>' +
      directionLabel +
      '</span></span>' +
      phaseChip +
      '</div>' +
      '<div class="piles">' +
      '<div class="pile draw-pile' +
      (justPicked ? ' just-drawn' : '') +
      '" aria-label="Draw pile, ' +
      drawCount +
      ' cards remaining">' +
      '<div class="pile-stage">' +
      '<div class="draw-stack' +
      (drawCount === 0 ? ' is-empty' : '') +
      '">' +
      drawBacks +
      '</div>' +
      floatEl +
      '</div>' +
      '<div class="pile-caption"><span>Draw</span><span class="pile-count">' +
      drawCount +
      '</span></div>' +
      '</div>' +
      '<div class="pile discard-pile" aria-label="Discard pile, top card ' +
      escapeHtml(top.display) +
      '">' +
      '<div class="pile-stage">' +
      '<div class="discard-stack' +
      (cardDrop ? ' just-played' : '') +
      '">' +
      cardMarkup(top, { className: 'discard-card' }) +
      '</div>' +
      '</div>' +
      '<div class="pile-caption"><span>Discard</span><span class="pile-count">' +
      view.discard_count +
      '</span></div>' +
      '</div>' +
      '</div>' +
      '<div class="meta-row">' +
      '<span class="meta-pill target-pill"><span class="meta-kicker">Target</span><span class="meta-value">' +
      targetHtml(view) +
      '</span></span>' +
      extras +
      '</div>';
  }

  function renderOpponents() {
    const view = state.view;
    if (!view) return;
    const opponents = state.players.filter((p) => !p.is_human);
    els.opponentsLayer.innerHTML = opponents
      .map((p) => {
        const sizes = view.hand_sizes || [];
        const count = Number.isFinite(sizes[p.seat]) ? sizes[p.seat] : p.hand_size || 0;
        const active = !view.is_over && view.current_player === p.seat;
        const thinking = active && (state.busy || state.animating) && !view.is_over;
        const backs = Array.from(
          { length: Math.min(count, 8) },
          (_, i) => '<span class="card-back mini" style="--i:' + i + '"></span>'
        ).join('');
        const tone = safeTone(p.tone);
        const tag = active
          ? '<span class="turn-tag">' + (thinking ? 'Thinking' : 'Up next') + '</span>'
          : '';
        return (
          '<div class="seat seat-' +
          p.seat +
          (active ? ' is-active' : '') +
          (thinking ? ' is-thinking' : '') +
          '">' +
          '<div class="seat-head">' +
          '<span class="avatar avatar-' +
          tone +
          '" aria-hidden="true">' +
          escapeHtml(p.glyph || 'B') +
          '</span>' +
          '<span class="seat-text"><span class="seat-name">' +
          escapeHtml(p.name) +
          '</span><span class="seat-role">' +
          escapeHtml(p.role || '') +
          '</span></span>' +
          tag +
          '</div>' +
          '<div class="bot-hand">' +
          '<div class="bot-cards" aria-hidden="true">' +
          (backs || '<span class="empty-hand-tag">Empty hand</span>') +
          '</div>' +
          '<span class="count-badge" aria-label="' +
          count +
          ' card' +
          (count === 1 ? '' : 's') +
          ' in hand">' +
          count +
          '</span>' +
          '</div>' +
          '</div>'
        );
      })
      .join('');
  }

  function renderHand() {
    const snap = state.snapshot;
    const view = state.view;
    if (!snap || !view) return;

    const interactive =
      snap.status === 'playing' &&
      view.current_player === HUMAN_SEAT &&
      !view.is_over &&
      !state.busy &&
      !state.animating &&
      !state.creating &&
      !state.suitChoice;

    const count = state.hand.length;
    els.handMeta.textContent = count + ' card' + (count === 1 ? '' : 's');

    const byCard = new Map();
    if (interactive) {
      state.legalMoves.forEach((move) => {
        if (!move.card) return;
        if (!byCard.has(move.card.id)) byCard.set(move.card.id, []);
        byCard.get(move.card.id).push(move);
      });
    }
    const hasPlayable = byCard.size > 0;

    if (snap.status === 'over') {
      els.handTip.innerHTML = '';
    } else if (interactive && hasPlayable) {
      els.handTip.innerHTML = '<span class="tip-dot"></span>Lifted cards are ready to play';
    } else if (interactive) {
      els.handTip.innerHTML = '<span class="tip-dot"></span>No card fits — use the buttons above';
    } else {
      els.handTip.innerHTML = '<span class="tip-dot"></span>Cards unlock on your turn';
    }

    els.hand.classList.toggle('is-empty', count === 0);
    if (count === 0) {
      let message = 'Your hand is empty.';
      if (snap.status === 'over') {
        message =
          snap.result && snap.result.outcome === 'win'
            ? 'Hand emptied with a normal card — that is the win.'
            : 'Your hand is empty.';
      } else if (interactive && state.legalMoves.some((m) => m.type === 'pick')) {
        message = 'Your hand is empty, but the last card was special. Pick up a card to get back in.';
      } else {
        message = 'Your hand is empty. Pick up a card to get back in.';
      }
      els.hand.innerHTML = '<div class="hand-empty">' + escapeHtml(message) + '</div>';
      return;
    }

    els.hand.innerHTML = state.hand
      .map((card, index) => {
        const moves = byCard.get(card.id) || [];
        const playable = moves.length > 0;
        let label = card.display + ' — not playable right now';
        if (playable) {
          label = moves.length > 1 ? 'Play ' + card.display + ' and call a suit' : moves[0].label;
        }
        const attrs = [
          'type="button"',
          'data-card-id="' + escapeHtml(card.id) + '"',
          'data-index="' + index + '"',
          'aria-label="' + escapeHtml(label) + '"',
          'title="' + escapeHtml(label) + '"',
          interactive ? '' : 'disabled',
          'style="z-index:' + (index + 1) + '"',
        ]
          .filter(Boolean)
          .join(' ');
        return cardMarkup(card, {
          tag: 'button',
          className: 'hand-card' + (playable ? ' is-playable' : ''),
          attrs: attrs,
        });
      })
      .join('');

    scheduleLayoutHand();
  }

  function scheduleLayoutHand() {
    if (layoutFrame !== null) window.cancelAnimationFrame(layoutFrame);
    layoutFrame = window.requestAnimationFrame(() => {
      layoutFrame = null;
      layoutHand();
    });
  }

  function layoutHand() {
    if (!state.snapshot || !state.view || els.gameScreen.hidden) return;
    const cards = Array.from(els.hand.querySelectorAll('.hand-card'));
    if (!cards.length) return;
    const containerWidth = els.hand.clientWidth;
    if (!containerWidth) return;
    const cardWidth = cards[0].offsetWidth;
    if (!cardWidth) return;
    const style = window.getComputedStyle(els.hand);
    const padLeft = parseFloat(style.paddingLeft) || 0;
    const padRight = parseFloat(style.paddingRight) || 0;
    const available = Math.max(cardWidth, containerWidth - padLeft - padRight - 2);
    const gap = Math.max(6, Math.round(cardWidth * 0.12));
    const maxStep = cardWidth + gap;
    let step = maxStep;
    if (cards.length > 1) {
      const fitStep = (available - cardWidth) / (cards.length - 1);
      step = Math.min(maxStep, fitStep);
      step = Math.max(step, Math.min(26, cardWidth * 0.42));
    }
    cards.forEach((card, index) => {
      card.style.marginLeft = index === 0 ? '0px' : Math.round(step - cardWidth) + 'px';
    });
  }

  function logMark(ev) {
    if (ev.kind === 'pick') return { html: '↓', colorClass: '' };
    if (ev.kind === 'end_turn') return { html: '→', colorClass: '' };
    if (ev.kind === 'ace_suit' || ev.kind === 'nullify') return { html: 'A', colorClass: '' };
    if (ev.card) {
      if (ev.card.is_joker) {
        return { html: jokerStarSvg(), colorClass: ev.card.is_red ? 'suit-red' : 'suit-black' };
      }
      return {
        html: suitSvg(ev.card.suit),
        colorClass: ev.card.is_red ? 'suit-red' : 'suit-black',
      };
    }
    return { html: '•', colorClass: '' };
  }

  function renderLog(newSeq) {
    const snap = state.snapshot;
    if (!snap) return;
    const opponents = snap.num_players - 1;
    const intro =
      '<div class="log-intro"><b>Table set</b> · ' +
      escapeHtml(snap.model.name) +
      ' across ' +
      opponents +
      ' seat' +
      (opponents === 1 ? '' : 's') +
      ' · Seed ' +
      escapeHtml(String(snap.seed)) +
      '</div>';
    const items = state.log
      .map((ev) => {
        const mark = logMark(ev);
        return (
          '<div class="log-item actor-' +
          (ev.player === HUMAN_SEAT ? 'you' : 'bot') +
          ' kind-' +
          escapeHtml(ev.kind) +
          (ev.seq === newSeq ? ' is-new' : '') +
          '" data-seq="' +
          ev.seq +
          '">' +
          '<span class="log-mark ' +
          mark.colorClass +
          '" aria-hidden="true">' +
          mark.html +
          '</span>' +
          '<p class="log-text">' +
          escapeHtml(ev.text) +
          '</p>' +
          '</div>'
        );
      })
      .join('');
    els.log.innerHTML = intro + items;
    if (newSeq !== null) {
      const fresh = state.log.find((ev) => ev.seq === newSeq);
      if (fresh) srSay(fresh.text);
    }
    els.log.scrollTop = els.log.scrollHeight;
  }

  // -----------------------------------------------------------------------
  // Suit picker (Ace suit change)
  // -----------------------------------------------------------------------

  function openSuitPicker(card, moves) {
    const actions = moves
      .filter((m) => m.type === 'ace_suit' && m.suit)
      .slice()
      .sort(
        (a, b) =>
          SUIT_ORDER.indexOf(a.suit.id) - SUIT_ORDER.indexOf(b.suit.id)
      );
    if (actions.length !== moves.length || !actions.length) {
      // Unexpected shape: fall back to the first legal action.
      if (moves.length) submitAction(moves[0].action);
      return;
    }
    state.suitChoice = { card: card, actions: actions };
    els.suitPreview.innerHTML = cardMarkup(card, {});
    els.suitOptions.innerHTML = actions
      .map((move) => {
        const suit = move.suit;
        const red = Boolean(suit.is_red);
        return (
          '<button type="button" class="suit-btn ' +
          (red ? 'is-red' : 'is-black') +
          '" data-suit-action="' +
          move.action +
          '" aria-label="Call ' +
          escapeHtml(suit.name) +
          '">' +
          '<span class="suit-symbol" aria-hidden="true">' +
          suitSvg(suit.id) +
          '</span>' +
          '<span class="suit-copy"><b>' +
          escapeHtml(suit.name) +
          '</b><small>Call ' +
          escapeHtml(suit.name.toLowerCase()) +
          '</small></span>' +
          '</button>'
        );
      })
      .join('');
    openOverlay(els.suitOverlay, els.suitOptions.querySelector('.suit-btn'));
  }

  function cancelSuitPicker(options) {
    const opts = options || {};
    state.suitChoice = null;
    closeOverlay(els.suitOverlay, { restoreFocus: opts.restoreFocus !== false });
  }

  // -----------------------------------------------------------------------
  // Playing moves and animating events
  // -----------------------------------------------------------------------

  function illegalHint() {
    const view = state.view;
    if (!view) return 'That card cannot be played right now.';
    switch (view.phase) {
      case 'penalty':
        if (view.turn_penalty_added) {
          return 'Only a matching penalty card can be added now — or end your turn to pass the penalty on.';
        }
        return 'That card cannot answer the penalty. Play a matching 2, 3 or Joker, nullify with an Ace, or pick up the cards.';
      case 'question_q':
        return 'Follow the question with a Q, the matching 8, or a normal card of the called suit — or pick one card.';
      case 'question_8':
        return 'Follow the question with another 8, a matching Q, or a normal card of the called suit — or pick one card.';
      case 'answer': {
        const rank = (view.question && view.question.answer_rank) || 'same-rank';
        return 'Only more ' + rank + 's can be added to the answer — or end your turn.';
      }
      case 'j_chain':
        return 'Only another Jack can be chained — or end your turn.';
      case 'k_chain':
        return 'Only another King can be chained — or end your turn.';
      case 'card_less':
        return 'Your hand is empty — pick up a card with the button above.';
      default:
        if (view.turn_cards_played > 0) {
          return 'That card does not match the last card. Keep the chain going or end your turn.';
        }
        return 'That card does not match. Play a matching card, lead an Ace to call a suit, or pick a card.';
    }
  }

  function rejectCard(button) {
    if (!button) return;
    button.classList.remove('is-rejected');
    // Restart the animation.
    void button.offsetWidth;
    button.classList.add('is-rejected');
    window.setTimeout(() => button.classList.remove('is-rejected'), 420);

    const hint = illegalHint();
    const now = Date.now();
    if (now - state.lastInvalidToastAt > 1200) {
      state.lastInvalidToastAt = now;
      toast(hint, 'warn', 3000);
    }
  }

  function onHandClick(event) {
    const button = event.target.closest('.hand-card');
    if (!button) return;
    if (
      !state.snapshot ||
      state.busy ||
      state.animating ||
      state.creating ||
      state.snapshot.status !== 'playing' ||
      state.view.current_player !== HUMAN_SEAT ||
      state.suitChoice
    ) {
      return;
    }
    const cardId = button.dataset.cardId;
    const moves = state.legalMoves.filter((m) => m.card && m.card.id === cardId);
    if (!moves.length) {
      rejectCard(button);
      return;
    }
    if (moves.length > 1) {
      openSuitPicker(moves[0].card, moves);
      return;
    }
    Sound.play('tap');
    submitAction(moves[0].action);
  }

  function playEventSound(ev) {
    if (!ev) return;
    if (ev.kind === 'play') Sound.play('play');
    else if (ev.kind === 'ace_suit') Sound.play('ace_suit');
    else if (ev.kind === 'nullify') Sound.play('nullify');
    else if (ev.kind === 'pick') Sound.play('pick');
    else if (ev.kind === 'end_turn') Sound.play('end_turn');
  }

  async function submitAction(action) {
    if (
      !state.snapshot ||
      state.busy ||
      state.animating ||
      state.creating ||
      state.snapshot.status !== 'playing'
    ) {
      return;
    }
    const gameId = state.snapshot.game_id;
    state.busy = true;
    state.animating = false;
    state.lastEvent = null;
    renderAll();

    try {
      const result = await apiRequest(
        '/api/games/' + encodeURIComponent(gameId) + '/moves',
        { method: 'POST', body: { action: action }, timeout: 90000 }
      );
      if (!state.snapshot || state.snapshot.game_id !== gameId) return;
      state.animating = true;
      await animateEvents(result.events || [], result.snapshot);
    } catch (err) {
      toast(
        err.message || 'That move could not be played. Please try again.',
        err.status === 400 ? 'warn' : 'error',
        3800
      );
      await resyncGame(gameId);
    } finally {
      if (state.snapshot && state.snapshot.game_id === gameId) {
        state.busy = false;
        state.animating = false;
        state.lastEvent = null;
        renderAll();
        maybeShowResult({ celebrate: true });
      } else {
        state.busy = false;
        state.animating = false;
      }
    }
  }

  async function animateEvents(events, finalSnap) {
    if (!finalSnap || typeof finalSnap.game_id !== 'string') {
      throw new ApiError(500, 'bad_response', 'The server sent an unexpected response.');
    }
    // Bots never change the human's hand, so the final hand is safe to show
    // as soon as the response arrives (e.g. after a human pick).
    state.hand = Array.isArray(finalSnap.you && finalSnap.you.hand) ? finalSnap.you.hand : [];
    state.legalMoves = [];
    state.prompt = '';

    for (let i = 0; i < events.length; i += 1) {
      const ev = events[i];
      if (!state.snapshot || state.snapshot.game_id !== finalSnap.game_id) return;
      state.lastEvent = ev;
      state.view = clone(ev.view);
      if (!state.log.some((entry) => entry.seq === ev.seq)) {
        state.log.push(ev);
      }
      renderAll({ newSeq: ev.seq });
      playEventSound(ev);
      if (reducedMotion.matches) {
        await sleep(24);
      } else {
        const current = ev.view && ev.view.current_player;
        const delay =
          ev.player === HUMAN_SEAT ? 340 : current === HUMAN_SEAT ? 430 : 540;
        await sleep(delay);
      }
    }

    if (!state.snapshot || state.snapshot.game_id !== finalSnap.game_id) return;
    applySnapshot(finalSnap);
  }

  async function resyncGame(gameId) {
    try {
      const snap = await apiRequest('/api/games/' + encodeURIComponent(gameId), {
        timeout: 20000,
      });
      if (!state.snapshot || state.snapshot.game_id !== gameId) return;
      applySnapshot(snap);
    } catch (err) {
      if (err.status === 404 && state.snapshot && state.snapshot.game_id === gameId) {
        removeSession(RESUME_KEY);
        resetGameState();
        showLobbyScreen();
        toast('That table has closed. Start a new game.', 'error', 4200);
      }
    }
  }

  function onTurnBarClick(event) {
    const button = event.target.closest('[data-turn-action]');
    if (!button) return;
    if (state.busy || state.animating || state.creating) return;
    const kind = button.dataset.turnAction;
    if (kind === 'action') {
      submitAction(Number(button.dataset.action));
    } else if (kind === 'again') {
      createGameFromCurrent(button);
    } else if (kind === 'setup') {
      leaveGame();
    }
  }

  // -----------------------------------------------------------------------
  // Result modal and confetti
  // -----------------------------------------------------------------------

  function populateResult(snap) {
    const res = snap.result;
    if (!res) return;
    const outcome = res.outcome === 'win' || res.outcome === 'loss' ? res.outcome : 'draw';
    els.resultModal.classList.remove('is-win', 'is-loss', 'is-draw');
    els.resultModal.classList.add('is-' + outcome);

    els.resultEmblem.innerHTML =
      outcome === 'win' ? ICONS.trophy : outcome === 'loss' ? ICONS.cardLose : ICONS.draw;
    els.resultKicker.textContent = outcome === 'draw' ? 'Draw' : 'Round complete';
    els.resultTitle.textContent =
      outcome === 'win'
        ? 'You win!'
        : outcome === 'loss'
          ? (res.winner_name || playerName(res.winner)) + ' wins'
          : 'The deck ran dry';
    els.resultSubtitle.textContent =
      outcome === 'win'
        ? 'You emptied your hand with a normal card. The table is yours.'
        : outcome === 'loss'
          ? (res.winner_name || 'Your opponent') +
            ' emptied their hand first. Shuffle up and take another shot.'
          : 'There were not enough cards left to reshuffle. Nobody takes this one.';

    const opponents = snap.num_players - 1;
    els.resultStats.innerHTML =
      '<div class="result-stat"><span>Moves</span><b>' +
      escapeHtml(String(res.move_count)) +
      '</b></div>' +
      '<div class="result-stat"><span>Opponent model</span><b>' +
      escapeHtml(snap.model && snap.model.name ? snap.model.name : 'Bot') +
      '</b></div>' +
      '<div class="result-stat"><span>Table</span><b>You + ' +
      opponents +
      ' bot' +
      (opponents === 1 ? '' : 's') +
      '</b></div>';

    const players = snap.players || [];
    els.finalHands.innerHTML = players
      .map((p) => {
        const hand = (res.hands && res.hands[p.seat]) || [];
        const isWinner = res.winner === p.seat;
        const chips = hand
          .map((card) => {
            const inner = card.is_joker
              ? jokerStarSvg() +
                '<span>' +
                (card.color === 'red' ? 'Red Joker' : 'Black Joker') +
                '</span>'
              : '<b>' +
                escapeHtml(card.rank) +
                '</b>' +
                suitSvg(card.suit);
            return (
              '<span class="mini-card ' +
              (card.is_red ? 'is-red ' : '') +
              (card.is_joker ? 'is-joker' : '') +
              '">' +
              inner +
              '</span>'
            );
          })
          .join('');
        return (
          '<div class="final-hand-row' +
          (isWinner ? ' is-winner' : '') +
          '">' +
          '<span class="final-hand-name">' +
          escapeHtml(p.name) +
          '</span>' +
          '<div class="final-hand-cards">' +
          (chips ||
            '<span class="final-hand-empty">' +
              (isWinner ? 'Empty hand — winner' : 'No cards') +
              '</span>') +
          '</div>' +
          '</div>'
        );
      })
      .join('');
  }

  function spawnConfetti() {
    if (reducedMotion.matches) return;
    const layer = els.confettiLayer;
    layer.innerHTML = '';
    const count = 64;
    for (let i = 0; i < count; i += 1) {
      const piece = document.createElement('i');
      piece.className = 'confetti-piece';
      piece.style.setProperty('--x', (Math.random() * 100).toFixed(2));
      piece.style.setProperty('--w', (6 + Math.random() * 6).toFixed(1) + 'px');
      piece.style.setProperty('--h', (9 + Math.random() * 9).toFixed(1) + 'px');
      piece.style.setProperty('--c', CONFETTI_COLORS[i % CONFETTI_COLORS.length]);
      piece.style.setProperty('--dur', (2.4 + Math.random() * 1.8).toFixed(2) + 's');
      piece.style.setProperty('--delay', (Math.random() * 0.5).toFixed(2) + 's');
      piece.style.setProperty('--drift', ((Math.random() * 2 - 1) * 140).toFixed(0) + 'px');
      piece.style.setProperty('--spin', ((Math.random() * 2 - 1) * 900).toFixed(0) + 'deg');
      if (Math.random() < 0.35) piece.style.setProperty('--radius', '50%');
      layer.appendChild(piece);
    }
    window.setTimeout(() => {
      if (layer.children.length === count) layer.innerHTML = '';
    }, 5000);
  }

  function celebrateResult() {
    const res = state.snapshot && state.snapshot.result;
    if (!res) return;
    if (res.outcome === 'win') {
      spawnConfetti();
      Sound.play('win');
    } else if (res.outcome === 'loss') {
      Sound.play('loss');
    } else {
      Sound.play('draw');
    }
  }

  function maybeShowResult(options) {
    const opts = options || {};
    const snap = state.snapshot;
    if (!snap || snap.status !== 'over' || !snap.result) return;
    if (state.resultDismissedFor === snap.game_id) return;
    if (!els.resultOverlay.hidden) return;
    populateResult(snap);
    openOverlay(els.resultOverlay, els.resultAgain);
    if (opts.celebrate !== false) celebrateResult();
  }

  function dismissResult() {
    if (els.resultOverlay.hidden) return;
    if (state.snapshot) state.resultDismissedFor = state.snapshot.game_id;
    closeOverlay(els.resultOverlay);
  }

  // -----------------------------------------------------------------------
  // Keyboard and overlay behaviour
  // -----------------------------------------------------------------------

  function handleOverlayEscape(overlay) {
    if (overlay === els.rulesOverlay) {
      closeOverlay(els.rulesOverlay);
    } else if (overlay === els.suitOverlay) {
      cancelSuitPicker();
    } else if (overlay === els.leaveOverlay) {
      closeOverlay(els.leaveOverlay);
    } else if (overlay === els.resultOverlay) {
      dismissResult();
    }
  }

  function onDocumentKeydown(event) {
    const overlays = visibleOverlays();
    if (!overlays.length) return;
    const overlay = overlays[overlays.length - 1];
    if (event.key === 'Escape') {
      event.preventDefault();
      handleOverlayEscape(overlay);
      return;
    }
    if (event.key !== 'Tab') return;
    const focusable = Array.from(
      overlay.querySelectorAll(
        'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
      )
    ).filter((el) => el.offsetParent !== null || el === document.activeElement);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey) {
      if (document.activeElement === first || !overlay.contains(document.activeElement)) {
        event.preventDefault();
        last.focus();
      }
    } else if (document.activeElement === last || !overlay.contains(document.activeElement)) {
      event.preventDefault();
      first.focus();
    }
  }

  // -----------------------------------------------------------------------
  // Event bindings
  // -----------------------------------------------------------------------

  function bindOverlayDismiss(overlay, handler) {
    if (!overlay) return;
    overlay.addEventListener('click', (event) => {
      if (event.target === overlay) handler();
    });
  }

  function bindEvents() {
    // Top bar
    els.brandHome.addEventListener('click', requestLeave);
    els.btnNewGame.addEventListener('click', requestLeave);
    els.btnRules.addEventListener('click', openRules);
    els.sidebarRules.addEventListener('click', openRules);
    els.btnSound.addEventListener('click', () => {
      state.soundOn = !state.soundOn;
      writeStorage(STORAGE_SOUND, state.soundOn ? 'on' : 'off');
      updateSoundButton();
      if (state.soundOn) Sound.play('tap');
    });

    // Lobby
    els.modelList.addEventListener('change', (event) => {
      const input = event.target.closest('input[name="model"]');
      if (!input) return;
      state.setup.modelId = input.value;
      saveSetup();
      setSetupError('');
      updateModelNote();
    });
    els.opponentOptions.addEventListener('change', (event) => {
      const input = event.target.closest('input[name="opponents"]');
      if (!input) return;
      const value = Number(input.value);
      if (!state.opponentOptions.includes(value)) return;
      state.setup.opponents = value;
      saveSetup();
      setSetupError('');
    });
    els.setupForm.addEventListener('submit', onSetupSubmit);

    // Rules
    els.rulesClose.addEventListener('click', () => closeOverlay(els.rulesOverlay));
    els.rulesDone.addEventListener('click', () => closeOverlay(els.rulesOverlay));
    bindOverlayDismiss(els.rulesOverlay, () => closeOverlay(els.rulesOverlay));

    // Suit picker
    els.suitClose.addEventListener('click', () => cancelSuitPicker());
    bindOverlayDismiss(els.suitOverlay, () => cancelSuitPicker());
    els.suitOptions.addEventListener('click', (event) => {
      const button = event.target.closest('[data-suit-action]');
      if (!button) return;
      const action = Number(button.dataset.suitAction);
      closeOverlay(els.suitOverlay, { restoreFocus: false });
      state.suitChoice = null;
      submitAction(action);
    });

    // Leave confirmation
    els.leaveCancel.addEventListener('click', () => closeOverlay(els.leaveOverlay));
    els.leaveConfirm.addEventListener('click', () => {
      closeOverlay(els.leaveOverlay, { restoreFocus: false });
      leaveGame();
    });
    bindOverlayDismiss(els.leaveOverlay, () => closeOverlay(els.leaveOverlay));

    // Result
    els.resultClose.addEventListener('click', dismissResult);
    bindOverlayDismiss(els.resultOverlay, dismissResult);
    els.resultSetup.addEventListener('click', leaveGame);
    els.resultAgain.addEventListener('click', () => createGameFromCurrent(els.resultAgain));

    // Game
    els.hand.addEventListener('click', onHandClick);
    els.turnBar.addEventListener('click', onTurnBarClick);

    // Global
    document.addEventListener('keydown', onDocumentKeydown);
    window.addEventListener('resize', scheduleLayoutHand);
    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(() => scheduleLayoutHand());
      observer.observe(els.hand);
      observer.observe(els.tableSurface);
    }
  }

  // -----------------------------------------------------------------------
  // Boot
  // -----------------------------------------------------------------------

  function hideBoot() {
    if (!els.boot || els.boot.hidden) return;
    els.boot.classList.add('is-hiding');
    document.body.classList.remove('is-booting');
    window.setTimeout(() => {
      els.boot.hidden = true;
    }, 300);
  }

  async function init() {
    renderHeroCards();
    updateSoundButton();
    bindEvents();

    let modelsError = null;
    try {
      const payload = await apiRequest('/api/models', { timeout: 15000 });
      state.models = Array.isArray(payload.models) ? payload.models : [];
      state.defaultModel = payload.default_model || 'heuristic';
      state.opponentOptions = Array.isArray(payload.opponent_options) && payload.opponent_options.length
        ? payload.opponent_options
        : [1, 2, 3];
      state.hasPpo = Boolean(payload.has_ppo);
      state.modelsRepo = payload.models_repo || 'Omballa/kadi-gym';
      state.modelsError = payload.models_error || null;
      if (payload.seed_range) {
        const min = Number(payload.seed_range.min);
        const max = Number(payload.seed_range.max);
        state.seedRange = {
          min: Number.isFinite(min) ? min : 0,
          max: Number.isFinite(max) ? max : 2147483647,
        };
      }
    } catch (err) {
      modelsError = err.message || 'Could not load opponent models. Reload once the server is back.';
      state.models = [];
    }

    loadSavedSetup();
    renderModelList();
    applySetupToForm();
    updateModelNote();
    if (modelsError) {
      setSetupError(modelsError);
      els.modelNote.hidden = true;
    }

    const resumeId = readSession(RESUME_KEY);
    if (resumeId) {
      try {
        const snap = await apiRequest('/api/games/' + encodeURIComponent(resumeId), {
          timeout: 15000,
        });
        if (snap && typeof snap.game_id === 'string') {
          enterGameWithSnapshot(snap, { resumed: true });
        } else {
          removeSession(RESUME_KEY);
          showLobbyScreen();
        }
      } catch (err) {
        if (err && err.status === 404) removeSession(RESUME_KEY);
        showLobbyScreen();
      }
    } else {
      showLobbyScreen();
    }

    hideBoot();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
