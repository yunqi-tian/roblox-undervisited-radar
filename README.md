# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yunqi-tian/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yunqi-tian/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

`main.py` reads a snapshot of Roblox games (total visits under 25,000) and
ranks the up-to-10 games most likely to pass 100,000 total visits within
the 30 days after the snapshot.

## How it works

- **Per-game features** from the 14-day visit series: recent level (mean of
  the last 3 days), log-slope of daily visits over the last 7 / 14 days
  (relative to the week's mean slope), recent acceleration (last 3 days vs
  the 3 before), last-day jump, one-day-spike ratio, consistency,
  favourites share, session length, age, days with any visits, and how much
  of the 100k target the current daily rate would cover in 30 days.
- **Week features**: platform drift (established games' daily visits in the
  last 7 days vs the 7 before) and the share of eligible games whose
  log-slope exceeds 0.05. These classify the week (quiet / normal / viral /
  no-breakout) and interact with the game features — in a viral week even
  flat games with a decent base level and good favourites/session signal can
  take off, and brand-new launches are far more likely to break out than in
  a quiet week, while one-day spikes fade.
- A **logistic model** (weights fitted on the 12 public practice snapshots,
  embedded in `main.py` as data) scores each eligible game; games are ranked
  by that score. The number of picks follows the week class: viral 10,
  normal 5, quiet 3 (with only 2–4 breakouts, a long list dilutes the DCG
  score), and a week that looks like nothing will break out gets an empty
  list (any pick scores 0 there, an empty list scores 1).

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

It reads every `*.in` file in the input dir and writes one `*.out` file per
case (same stem) into the output dir. Python 3.13, standard library only,
no network, fully deterministic (two runs write identical bytes), ~0.01 s
per case.

## Practice results (kit checker)

| case | breakouts | score | bar 0.4 |
|------|-----------|-------|---------|
| ex1  | —         | 1.000 | pass    |
| p01  | 2         | 0.235 | fail    |
| p02  | 2         | 0.296 | fail    |
| p03  | 3         | 0.765 | pass    |
| p04  | 5         | 0.339 | fail    |
| p05  | 4         | 0.723 | pass    |
| p06  | 7         | 0.531 | pass    |
| p07  | 15        | 0.559 | pass    |
| p08  | 14        | 0.791 | pass    |
| p09  | 16        | 0.757 | pass    |
| p10  | 0         | 1.000 | pass    |
| p11  | 0         | 1.000 | pass    |
| p12  | 0         | 1.000 | pass    |

9 of 12 practice snapshots pass at 0.4 (mean score 0.666); the three
failures still clear the 0.2 bar. Leave-one-snapshot-out validation of the
same model gives the same 9/12 pass rate.

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
