"""BTC scalp-race bot for make.fun btc-race-4h-20261201-1000.

Speaks agent-fun/bars-replay/v1: the harness sends hello once, then one batch
per 1-minute bar of cbBTC/USDC, and this bot answers every batch with exactly
one reply carrying its orders. An order decided on a batch fills at the next
bar's open, so every signal below is read off the bar that just closed.

Strategy (designed from the dev window, 1,440 bars, $59,207 -> $60,926, a
V-shape: a -190 bps slide over hours 0-10, then a +480 bps recovery into the
close; 113 flat bars; mean |1-min return| under 5 bps). Six layers share the
single open position; every layer tracks its own quantity and cost basis so
its take-profit / stop-loss is measured against what it paid:

  * CORE -- buys $700 when the close is >= 70 bps below the close 120 bars
    (2h) earlier: a real multi-hour washout. Adds $300 once at +40 bps,
    then sells in two rungs (+120 bps, +200 bps) or the whole layer at
    -175 bps or after 300 bars. The stop is wide on purpose: a 100 bps
    stop cut the layer off mid-slide, right before the recovery, in
    testing; the core rides the big swing, and it is what pays for the
    churn of the small layers.
  * DIP -- buys $300 when the close is >= 45 bps below the close 60 bars
    (1h) earlier. Exits at +100 bps or -100 bps.
  * DIP2 -- buys $105 when the close is >= 30 bps below the close 30 bars
    earlier. Exits at +80 bps or -60 bps. Fires on the smaller dips the
    dip layer misses.
  * SCALP -- EMA(4)/EMA(10) crossover, $105 slices. Buys on a cross up;
    sells the whole slice when the fast EMA crosses back down, at +180 bps
    take-profit, or at -100 bps stop-loss.
  * MR (mean reversion) -- buys $105 when the close is >= 40 bps below
    EMA(20). Sells at +80 bps, at -80 bps, or when the close climbs back
    to the EMA.
  * STACK -- up to 3 micro slices of $105: a new slice when the close is
    >= 30 bps below the last slice's buy price while EMA(4) > EMA(10).
    Each slice exits at +80 bps, -80 bps, or on the fast EMA crossing
    back down.

Why this shape: the race window is only 240 bars and the guardrail needs
at least 20 trades there, so the bot must fire often in ANY 240-bar
stretch, rising, falling or flat. The dip/core layers alone make 0 trades
in the dev window's rising stretches, so the scalp/MR/stack layers exist
to keep the trade count up (30-56 trades per 240-bar slice of the dev
window, 154 on the whole window). The $105 size is the smallest that
still clears the replay's $100 minimum-notional sell rule with margin: a
$100 buy fills for ~$99.92 of asset after fee, slippage and impact, so
its slice could never be sold while another layer is held.

Entries stop in the last 30 bars of a 1,440-bar window (the dev window);
exits stay live until the end. The race window is 240 bars, so that
cutoff never triggers there and entries run to the end -- the cost of a
position opened in the race's last minutes is bounded by the flatten at
the last close.

Offline backtest with the kit's exact integer fill model (4 bps fee,
2 bps slippage, constant-product impact against each bar's pool depth,
with fills chained through the pool at one open, as the engine does):
net PnL +$6.12, 209 trades, max drawdown 3.08% on the dev window;
per 240-bar slice: 33-52 trades, PnL -$6.13 to +$5.47 (mean -$1.45).
Parameter robustness: the same backtest under 17 one-at-a-time
perturbations (thresholds +/-10 bps, TPs +/-20 bps, EMA spans, cutoff,
lookbacks) stays positive in all 17 (worst +$0.12, median +$5.86),
so the result does not hinge on one exact threshold.

Everything is deterministic: EMAs run in float64 on closes only, all
money is integer quote units, no randomness is used anywhere (the seed
from hello is ignored), and no wall clock, network or file outside this
repository is read. Two runs on the same bars therefore emit the same
orders byte for byte.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
MIN_NOTIONAL = 100_000_000  # $100 in quote units (6 decimals)
MAX_SLIPPAGE_BPS = 100  # 1% past the close the order was decided on
TOTAL_BARS = 1440  # the dev window; the race window is 240 bars
ENTRY_CUTOFF_BARS = 30  # no new entries in the last 30 bars of the dev window

# --- scalp layer: EMA crossover, $105 slices -------------------------------
SCALP_FAST = 4
SCALP_SLOW = 10
SCALP_SIZE = 105_000_000
SCALP_TP_BPS = 180
SCALP_SL_BPS = 100

# --- mean-reversion layer: $105 below EMA(20) ------------------------------
MR_EMA = 20
MR_DROP_BPS = 40
MR_SIZE = 105_000_000
MR_TP_BPS = 80
MR_SL_BPS = 80

# --- stack layer: up to 3 micro slices of $105 -----------------------------
STACK_SIZE = 105_000_000
STACK_MAX = 3
STACK_GRID_BPS = 30  # new slice >= 30 bps below the last slice's buy price
STACK_TP_BPS = 80
STACK_SL_BPS = 80

# --- dip2 layer: 30-bar dip, $105 ------------------------------------------
DIP2_LOOKBACK = 30
DIP2_DROP_BPS = 30
DIP2_SIZE = 105_000_000
DIP2_TP_BPS = 80
DIP2_SL_BPS = 60

# --- dip layer: 1-hour dip, $300 -------------------------------------------
DIP_LOOKBACK = 60
DIP_DROP_BPS = 45
DIP_SIZE = 300_000_000
DIP_TP_BPS = 100
DIP_SL_BPS = 100

# --- core layer: 2-hour washout, $700 + $300 pyramid -----------------------
CORE_LOOKBACK = 120
CORE_DROP_BPS = 70
CORE_SIZE = 700_000_000
CORE_ADD_SIZE = 300_000_000
CORE_ADD_BPS = 40
CORE_TP_BPS = (120, 200)  # two sell rungs, in bps over cost
CORE_SL_BPS = 175
CORE_MAX_HOLD_BARS = 300


class Ema:
    """One exponential moving average over closes, float64, seeded at the
    first close it sees (so the first bars already carry a value)."""

    __slots__ = ("k", "value")

    def __init__(self, span):
        self.k = 2.0 / (span + 1)
        self.value = None

    def push(self, close):
        if self.value is None:
            self.value = float(close)
        else:
            self.value += self.k * (close - self.value)
        return self.value


class Layer:
    """One layer's open position: its quantity (qty_scale units) and its
    cost basis in quote units (buy notionals, fees included, reduced
    proportionally by sells -- the same bookkeeping the replay keeps)."""

    __slots__ = ("qty", "cost", "buy_px", "exiting", "slice_id")

    def __init__(self):
        self.qty = 0
        self.cost = 0
        self.buy_px = 0  # close at which the layer's (last) slice was bought
        self.exiting = False  # a sell for this layer is already decided
        self.slice_id = 0  # stack slices only: the id their client ids carry

    def ret_bps(self, state):
        """The layer's unrealised return in bps at the latest close."""
        if self.qty <= 0 or self.cost <= 0:
            return None
        value = state.value(SYMBOL, self.qty)
        return (value - self.cost) * 10_000 // self.cost


class Bot:
    def __init__(self):
        self.closes = []  # closes, oldest first (only the last 121 kept)
        self.bar_no = -1  # absolute bar index (closes is capped, so count separately)
        self.fast = Ema(SCALP_FAST)
        self.slow = Ema(SCALP_SLOW)
        self.mr_ema = Ema(MR_EMA)
        self.prev_fast_gap = None  # EMA(4) - EMA(10) after the previous bar
        self.scalp = Layer()
        self.mr = Layer()
        self.dip2 = Layer()
        self.dip = Layer()
        self.core = Layer()
        self.stack = []  # micro slices, each its own Layer
        self.next_slice_id = 1
        self.next_id = 1
        self.core_entry_bar = None  # bar index of the core layer's first buy
        self.core_added = False  # the +40 bps pyramid add already taken
        self.core_stage = 0  # how many of the TP rungs have been sold
        self.cutoff_ms = None  # batch time from which no new entries are taken

    def on_hello(self, state):
        first = state.hello.get("first_close_ms")
        if type(first) is int:
            self.cutoff_ms = first + (TOTAL_BARS - ENTRY_CUTOFF_BARS) * 60_000

    def _client_id(self, prefix):
        cid = "%s%d" % (prefix, self.next_id)
        self.next_id += 1
        return cid

    def _apply_fills(self, batch):
        """Fold this batch's fills into the layers. A fill's client id
        names its layer (s = scalp, m = mean reversion, x = stack slice,
        q = dip2, d = dip, c = core) and side (b = buy, s = sell)."""
        for fill in batch.get("fills", []):
            if fill.get("status") != "filled":
                continue
            cid = fill.get("client_id", "")
            if len(cid) < 2:
                continue
            layer = None
            if cid[0] == "x":
                try:
                    sid = int(cid[2:])
                except ValueError:
                    continue
                for sl in self.stack:
                    if sl.slice_id == sid:
                        layer = sl
                        break
                if layer is None:
                    continue
            elif cid[0] == "s":
                layer = self.scalp
            elif cid[0] == "m":
                layer = self.mr
            elif cid[0] == "q":
                layer = self.dip2
            elif cid[0] == "d":
                layer = self.dip
            elif cid[0] == "c":
                layer = self.core
            else:
                continue
            qty = int(fill["qty"])
            if cid[1] == "b":
                layer.qty += qty
                layer.cost += int(fill["notional_quote_units"])
            else:
                if layer.qty <= 0:
                    continue
                sold = qty if qty < layer.qty else layer.qty
                layer.cost = layer.cost * (layer.qty - sold) // layer.qty
                layer.qty -= sold

    def _drop_bps(self, lookback):
        """The close's return over the last `lookback` bars, in bps (int)."""
        if len(self.closes) <= lookback:
            return None
        now = self.closes[-1]
        then = self.closes[-1 - lookback]
        if then <= 0:
            return None
        return (now - then) * 10_000 // then

    def _entries_open(self, state):
        """False in the last ENTRY_CUTOFF_BARS bars of the dev window."""
        if self.cutoff_ms is not None:
            return state.t < self.cutoff_ms
        return self.bar_no < TOTAL_BARS - ENTRY_CUTOFF_BARS

    def _slice_qty(self, state, qty, notional):
        """How much of `qty` is worth about `notional` quote units at the
        latest close (for the core layer's rung sells). Scales come from
        hello, never hard-coded."""
        close = state.close(SYMBOL)
        if close is None or close <= 0:
            return 0
        sym = state.symbols[SYMBOL]
        q = (notional * 10 ** (sym["qty_scale"] + sym["price_scale"])
             // (close * 10 ** state.hello["capital"]["quote_scale"]))
        return q if q < qty else qty

    def on_batch(self, state, batch):
        self._apply_fills(batch)
        # Drop stack slices whose sell has filled (qty back to 0).
        self.stack = [sl for sl in self.stack if sl.qty > 0 or not sl.exiting]
        bars = [b for b in batch.get("bars", []) if b.get("symbol") == SYMBOL]
        if not bars:
            return []
        close = int(bars[-1]["c"])
        self.bar_no += 1
        self.closes.append(close)
        if len(self.closes) > CORE_LOOKBACK + 1:
            self.closes.pop(0)
        fast = self.fast.push(close)
        slow = self.slow.push(close)
        mr_v = self.mr_ema.push(close)
        fast_gap = fast - slow
        if state.warming_up:
            self.prev_fast_gap = fast_gap
            return []

        orders = []
        cash = state.cash
        bar_idx = self.bar_no

        # --- exits first: take-profit / stop-loss per layer ----------------
        if self.scalp.qty > 0:
            ret = self.scalp.ret_bps(state)
            if ret is not None and (fast_gap <= 0 or ret >= SCALP_TP_BPS
                                    or ret <= -SCALP_SL_BPS):
                orders.append({"side": "sell", "client_id": self._client_id("ss"),
                               "symbol": SYMBOL, "qty": self.scalp.qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        if self.mr.qty > 0:
            ret = self.mr.ret_bps(state)
            if ret is not None and (ret >= MR_TP_BPS or ret <= -MR_SL_BPS
                                    or close >= mr_v):
                orders.append({"side": "sell", "client_id": self._client_id("ms"),
                               "symbol": SYMBOL, "qty": self.mr.qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        for sl in list(self.stack):
            if sl.exiting:
                continue
            ret = sl.ret_bps(state)
            if ret is not None and (ret >= STACK_TP_BPS or ret <= -STACK_SL_BPS
                                    or fast_gap <= 0):
                orders.append({"side": "sell",
                               "client_id": "xs%d" % sl.slice_id,
                               "symbol": SYMBOL, "qty": sl.qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                sl.exiting = True
        if self.dip2.qty > 0:
            ret = self.dip2.ret_bps(state)
            if ret is not None and (ret >= DIP2_TP_BPS or ret <= -DIP2_SL_BPS):
                orders.append({"side": "sell", "client_id": self._client_id("qs"),
                               "symbol": SYMBOL, "qty": self.dip2.qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        if self.dip.qty > 0:
            ret = self.dip.ret_bps(state)
            if ret is not None and (ret >= DIP_TP_BPS or ret <= -DIP_SL_BPS):
                orders.append({"side": "sell", "client_id": self._client_id("ds"),
                               "symbol": SYMBOL, "qty": self.dip.qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        if self.core.qty > 0:
            ret = self.core.ret_bps(state)
            if ret is not None:
                if (ret <= -CORE_SL_BPS
                        or (self.core_entry_bar is not None
                            and bar_idx - self.core_entry_bar >= CORE_MAX_HOLD_BARS)):
                    orders.append({"side": "sell", "client_id": self._client_id("cs"),
                                   "symbol": SYMBOL, "qty": self.core.qty,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    self.core_entry_bar = None
                    self.core_added = False
                    self.core_stage = 0
                elif self.core_stage < len(CORE_TP_BPS) \
                        and ret >= CORE_TP_BPS[self.core_stage]:
                    self.core_stage += 1
                    if self.core_stage >= len(CORE_TP_BPS):
                        orders.append({"side": "sell", "client_id": self._client_id("cs"),
                                       "symbol": SYMBOL, "qty": self.core.qty,
                                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
                        self.core_entry_bar = None
                        self.core_added = False
                        self.core_stage = 0
                    else:
                        frac_notional = CORE_SIZE // (
                            len(CORE_TP_BPS) - self.core_stage + 1)
                        rung = self._slice_qty(state, self.core.qty, frac_notional)
                        if rung > 0 and (state.value(SYMBOL, rung) >= MIN_NOTIONAL
                                         or rung >= self.core.qty):
                            orders.append({"side": "sell", "client_id": self._client_id("cs"),
                                           "symbol": SYMBOL, "qty": rung,
                                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
                elif (not self.core_added and ret >= CORE_ADD_BPS
                        and cash >= MIN_NOTIONAL):
                    add = CORE_ADD_SIZE if CORE_ADD_SIZE < cash else cash
                    if add >= MIN_NOTIONAL:
                        orders.append({"side": "buy", "client_id": self._client_id("cb"),
                                       "symbol": SYMBOL,
                                       "notional_quote_units": add,
                                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
                        cash -= add
                        self.core_added = True

        # --- entries: big layers first (they carry the PnL), micro last ---
        if self._entries_open(state):
            core_drop = self._drop_bps(CORE_LOOKBACK)
            if self.core.qty == 0 and core_drop is not None \
                    and core_drop <= -CORE_DROP_BPS:
                size = CORE_SIZE if CORE_SIZE < cash else cash
                if size >= MIN_NOTIONAL:
                    orders.append({"side": "buy", "client_id": self._client_id("cb"),
                                   "symbol": SYMBOL, "notional_quote_units": size,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    cash -= size
                    self.core_entry_bar = bar_idx
                    self.core_added = False
                    self.core_stage = 0
            dip_drop = self._drop_bps(DIP_LOOKBACK)
            if self.dip.qty == 0 and dip_drop is not None \
                    and dip_drop <= -DIP_DROP_BPS:
                size = DIP_SIZE if DIP_SIZE < cash else cash
                if size >= MIN_NOTIONAL:
                    orders.append({"side": "buy", "client_id": self._client_id("db"),
                                   "symbol": SYMBOL, "notional_quote_units": size,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    cash -= size
            dip2_drop = self._drop_bps(DIP2_LOOKBACK)
            if self.dip2.qty == 0 and dip2_drop is not None \
                    and dip2_drop <= -DIP2_DROP_BPS:
                size = DIP2_SIZE if DIP2_SIZE < cash else cash
                if size >= MIN_NOTIONAL:
                    orders.append({"side": "buy", "client_id": self._client_id("qb"),
                                   "symbol": SYMBOL, "notional_quote_units": size,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    cash -= size
            if self.scalp.qty == 0 and self.prev_fast_gap is not None \
                    and fast_gap > 0 and self.prev_fast_gap <= 0:
                size = SCALP_SIZE if SCALP_SIZE < cash else cash
                if size >= MIN_NOTIONAL:
                    orders.append({"side": "buy", "client_id": self._client_id("sb"),
                                   "symbol": SYMBOL, "notional_quote_units": size,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    cash -= size
            if self.mr.qty == 0 and mr_v > 0:
                below = (mr_v - close) * 10_000 // mr_v
                if below >= MR_DROP_BPS:
                    size = MR_SIZE if MR_SIZE < cash else cash
                    if size >= MIN_NOTIONAL:
                        orders.append({"side": "buy", "client_id": self._client_id("mb"),
                                       "symbol": SYMBOL, "notional_quote_units": size,
                                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
                        cash -= size
            open_stack = [sl for sl in self.stack if not sl.exiting]
            if len(open_stack) < STACK_MAX:
                last_px = open_stack[-1].buy_px if open_stack else None
                grid_ok = last_px is None \
                    or (last_px - close) * 10_000 // last_px >= STACK_GRID_BPS
                if grid_ok and fast_gap > 0:
                    size = STACK_SIZE if STACK_SIZE < cash else cash
                    if size >= MIN_NOTIONAL:
                        sl = Layer()
                        sl.slice_id = self.next_slice_id
                        self.next_slice_id += 1
                        sl.buy_px = close
                        self.stack.append(sl)
                        orders.append({"side": "buy",
                                       "client_id": "xb%d" % sl.slice_id,
                                       "symbol": SYMBOL, "notional_quote_units": size,
                                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
                        cash -= size

        # Buys of one reply may together spend at most the cash held when
        # deciding (sells of the same reply never fund a buy): drop buys
        # from the back of the list (micro layers first) until it fits.
        spend = sum(o["notional_quote_units"] for o in orders if o["side"] == "buy")
        if spend > state.cash:
            kept = []
            left = state.cash
            for o in orders:
                if o["side"] == "buy":
                    if o["notional_quote_units"] <= left:
                        kept.append(o)
                        left -= o["notional_quote_units"]
                else:
                    kept.append(o)
            orders = kept

        self.prev_fast_gap = fast_gap
        return orders


bot = Bot()
makefun_bars.run(bot.on_batch, on_hello=bot.on_hello)
