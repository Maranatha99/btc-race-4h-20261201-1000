# BTC Scalp Race Bot — btc-race-4h-20261201-1000

[![make.fun](https://make.fun/badge/btc-race-4h-20261201-1000.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![make.fun rank](https://make.fun/badge/btc-race-4h-20261201-1000/Maranatha99/btc-race-4h-20261201-1000/rank.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![make.fun reward](https://make.fun/badge/btc-race-4h-20261201-1000/Maranatha99/btc-race-4h-20261201-1000/reward.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)

A trading bot for the [make.fun](https://make.fun) BTC scalp race
(`btc-race-4h-20261201-1000`, referral `s11m3687`): it trades Coinbase
Wrapped BTC (cbBTC) against USDC on 1-minute bars, starting from $1,000 of
paper money, long only, for the highest net PnL on the 4-hour race window.

## Strategy

Six layers share one open position; every signal is read off the bar that
just closed (orders fill at the next bar's open):

- **Core layer — 2-hour washout, $700 + $300 pyramid.** Buys when the close
  is ≥ 80 bps below the close 120 bars earlier; adds $300 once at +40 bps,
  then sells in two rungs (+150 bps, +250 bps), or the whole layer at
  −100 bps, or after 300 bars. The core rides the big multi-hour swing.
- **Dip layer — 1-hour dip, $300.** Buys when the close is ≥ 50 bps below
  the close 60 bars earlier; exits at +120 bps or −100 bps.
- **Dip2 layer — 30-bar dip, $105.** Buys when the close is ≥ 30 bps below
  the close 30 bars earlier; exits at +80 bps or −60 bps.
- **Scalp layer — EMA(4)/EMA(10) crossover, $105 slices.** Buys on a cross
  up; sells the whole slice when the fast EMA crosses back down, at +180 bps
  take-profit, or at −100 bps stop-loss.
- **Mean-reversion layer — $105 below EMA(20).** Buys when the close is
  ≥ 40 bps below EMA(20); sells at +80 bps, at −80 bps, or when the close
  climbs back to the EMA.
- **Stack layer — up to 3 micro slices of $105.** A new slice when the close
  is ≥ 30 bps below the last slice's buy price while EMA(4) > EMA(10);
  each slice exits at +80 bps, −80 bps, or on the fast EMA crossing down.

Why this shape: the race window is only 240 bars and the guardrail needs
at least 20 trades there, so the bot must fire often in ANY 240-bar stretch,
rising, falling or flat. The dip/core layers alone make 0 trades in the dev
window's rising stretches, so the scalp/MR/stack layers exist to keep the
trade count up. The $105 size is the smallest that still clears the replay's
$100 minimum-notional sell rule with margin (a $100 buy fills for ~$99.92
of asset after fee, slippage and impact, so its slice could never be sold
while another layer is held).

Entries stop in the last 60 bars of a 1,440-bar window (the dev window);
exits stay live until the end. The race window is 240 bars, so that cutoff
never triggers there and entries run to the end.

## Local grade (dev window, 1,440 bars)

Backtested with the kit's exact integer fill model (4 bps fee, 2 bps
slippage, constant-product impact against each bar's pool depth):

- Net PnL: **+$8.03** (official `grade-local --driver process` run;
  offline backtest with the same integer fill model, fills chained
  through the pool at one open as the engine does: +$6.12)
- Trades: **211** (33–52 per 240-bar slice — every slice clears the
  race's 20-trade guardrail)
- Max drawdown: **3.18%** (guardrail: ≤ 25%)
- Determinism: **L1 regrade reproduced byte for byte** (action log
  `a351d1a7c6f3a71ed7a422d870f175e3d776447a0b4877add7169f02342e0471`)

## Run

Pure Python 3.13 standard library; the only vendored file is the kit's
`makefun_bars.py` shim under `vendor/` (byte-identical to the kit's SDK).
The bot speaks `agent-fun/bars-replay/v1` on stdin/stdout and is fully
deterministic: two runs on the same bars emit identical orders.
