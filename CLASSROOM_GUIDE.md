# Running the IPE Simulation in Class

A facilitation guide for operating the simulation live, with the Jupyter
notebook (`simulation.ipynb`) projected for the whole room.

## It's a simultaneous-move game, not turn-based

Every country commits its decisions for a round **at the same time, in
ignorance of what the others chose**. The instructor enters all the forms and
the engine resolves the whole round at once in a single `run_round` call.
Nobody reacts to anyone else *within* a round.

That simultaneity is the point: it makes the trust problems real. A country
can promise a low tariff during negotiation, then defect on the form you
collect — and nobody finds out until the reveal. (If it were turn-based, players
could react inside a round and that tension would disappear.)

## Setting up for your class size

The engine ships with six countries, and hosts two MNCs in each. Neither is
fixed — size both to your enrollment before the first session.

### How many students per country

Aim for **three per country; never fewer than two.** Phase 2 turns on an argument
*inside* each country ("do your workers or your capital owners win from this
trade?"), and a group of two makes that a 1-on-1 with no coalition to form. Three
also survives an absence — two becomes a solo player.

| Students | Countries | Split |
|---|---|---|
| 8–9 | 3 | 3 / 3 / 3 |
| 10–12 | 4 | 3 / 3 / 3 / 2 up to 3 / 3 / 3 / 3 |
| 13–15 | 5 | 3 each |
| 16–18 | 6 (all) | 3 each |

Fewer countries also means shorter negotiations and less to transcribe each
round. The cost is a thinner trade network: four countries gives six trading
pairs, six countries gives fifteen.

### Which countries to drop

Keep the *spread* — two things make the models legible:

- **Phase 1** needs a wide range of opportunity costs. Bosque (4.00) and Llano
  (0.33) are the extremes; keep both or the gains from trade get subtle.
- **Phase 2** needs a clearly labor-abundant *and* a clearly capital-abundant
  country, or Stolper–Samuelson has nothing to contrast.

| Country | K/L | Phase 1 opp. cost | Best TFP | Firms hosted |
|---|---|---|---|---|
| Sabine | 0.35 | 0.67 | cloth 1.1 | 3 |
| Bosque | 0.42 | **4.00** | cloth 1.2 | 2 |
| Llano | 0.80 | **0.33** | wine 1.3 | 2 |
| Brazos | 1.00 | 1.00 | — | 2 |
| Trinity | 1.67 | 2.00 | machinery 1.2 | 3 |
| Pecos | 2.40 | 1.00 | machinery 1.1 | 1 |

**Brazos and Pecos are the natural first cuts** — both sit at opportunity cost
1.00 (no comparative advantage), so they are redundant with each other. Dropping
both leaves Sabine / Bosque / Llano / Trinity: every survivor has a clear role,
both Phase 1 extremes are intact, and two labor-abundant countries face one
capital-abundant one.

If you drop them, note that the Block 2 slide's `\note{}` uses Pecos and Brazos
in its worked opportunity-cost example — worth a touch-up.

### The firm roster must match the country set

**The engine refuses a roster hosted in countries that aren't in play.** This is
deliberate: an off-map host used to pass the upgrade silently and then die with a
bare `KeyError` mid-round, in front of the class.

```python
sim.upgrade_to_phase3(PHASE3_FIRMS)   # 4-country game -> ValueError naming F6, F8, F9
```

Build a roster that matches instead — **two firms per country**:

```python
from engine import build_firm_roster
firms = build_firm_roster(["Sabine", "Bosque", "Llano", "Trinity"])
sim.upgrade_to_phase3(firms)
```

Two per host is the cap. Three MNCs in a four-country world crowd the room:
every host ends up looking the same, the firm reveal runs long, and a country's
own production stops being the thing that decides its welfare. With more
students than firms, **pair them as co-owners** — they settle scale,
relocation and exporting between them, which is one more small negotiation
rather than one more form. Ask for more firms than the cap allows and the
builder trims to the cap and says so.

`build_firm_roster` keeps firms already hosted in surviving countries, rehomes
orphans to the least-loaded host, holds every host to two, and trims by dropping
MED-tier firms first — so the HIGH/LOW productivity spread that drives Melitz
selection in Phase 4 stays intact. It prints what it produced:

```
  FIRM ROSTER BUILT  --  8 firms, 4 countries
  Rehomed off-map firms: F6, F8, F9
  Host          Firms   Mean prod.
  Sabine            2         0.85
  Bosque            2         1.00
  Llano             2         1.15
  Trinity           2         1.00

  By industry: cloth 3, machinery 2, wine 3
  By tier:     HIGH 3, MED 2, LOW 3
```

**Read that table before committing.** The shipped roster is tuned so no country
is over-rewarded or over-punished, and rehoming can drift that. It is not
rebalanced silently precisely so you can catch it — swap a firm by hand if one
host looks favoured.

### Regenerate the handouts to match

The paper handouts are built from the engine's constants, so they must be
regenerated whenever the country set changes:

```
cd handouts
python make_handouts.py --countries Sabine Bosque Llano Trinity
```

Omit the flag for the full six-country set. The generator uses
the same `build_firm_roster`, so the printed MNC forms always match what the
engine will accept.

### Two rules to choose for your game

Who leads the money system is decided by two rules, and both are yours to set
for each game. Each is saved with the game, so set it before it first matters.

- **How the reserve currency is awarded** at the end of Phase 4. New games use
  `"best_mix"`. See [Who gets the reserve currency](#who-gets-the-reserve-currency-end-of-phase-4).
- **How a challenge for it is decided**, from Phase 5, and for the hegemony in
  Phase 7. New games use `"majority"`; `"welfare"` lets size decide. See
  [Challenging for the reserve currency](#challenging-for-the-reserve-currency-phase-5-on).

## What projects well

Three kinds of output:

- **`sim.show()`** — the big-screen scoreboard. Use this one live.
- **matplotlib charts** (`plot_*`) — your "aha" visuals for debrief.
- **Text tables** (`print_*`) — the detailed record; better for your own
  reference than for the back row.

Drive everything from the notebook, running **one cell at a time** so the class
watches each result appear.

### Sizing the scoreboard to the room

`print_results()` renders at the notebook's own font size, with fixed 12-character
columns — small and padding-heavy on a projector. `sim.show()` exists to fix that:
large type, tight cells, colored gains, and event badges (CRISIS, DEFAULT,
GOVT FELL, populist, defected, WTO, hegemon).

```python
sim.show()                              # good in a normal classroom
sim.show(scale=1.5)                     # deeper room
sim.show(scale=1.8, columns="core")     # very deep room: welfare + gains only
```

`scale` multiplies every dimension, so **check it once in each new room**. Columns
grow with the phase (factor prices from Phase 2, FX/stress from Phase 5, debt from
Phase 6); if a high `scale` pushes them off the edge, trim with `columns="core"`
or an explicit list such as `columns=["welfare", "gains", "debt"]`.

Other options: `sort="gains"` turns it into a leaderboard (the default keeps a
fixed country order, which is easier to compare round to round), and
`trades=False` drops the trade log.

## Entering a round from a spreadsheet

Typing nested dicts in front of the class is slow and a mistyped key throws a
traceback mid-session. Instead, keep the paper forms and transcribe into Excel.

**Each round cell in the notebook is a single line.** Run it twice:

```python
sim.play_round("rounds/round07.xlsx", scale=1.4)
```

- **1st run** (before class) — the workbook doesn't exist yet, so this writes a
  blank one, pre-filled with your countries, goods, firm roster and current
  policy settings, and stops.
- **2nd run** (after you've typed in the paper forms) — loads it, runs the
  round, and projects the scoreboard.

It never overwrites a workbook you have filled in, never fails just because a
future round's file isn't there yet, and never plays a round twice: a workbook
named `roundNN.xlsx` only ever plays as round NN. Re-running an earlier round's
cell re-projects that round's board instead, so running the notebook from the
top after a Resume is safe. To redo a round, resume the snapshot from before it
(`IPESimulation.resume("rounds/state/round04.json")`) and play it again.

Give every round its own file. Two cells pointing at the same workbook will
collide, because a template written at one phase is missing the sheets a later
phase needs.

The two halves are still available separately when you want them —
`sim.write_round_template(path)` and `sim.run_round(**sim.load_round(path))`.

Sheets map onto the engine's decisions:

| Sheet | Holds | Notes |
|---|---|---|
| `production` | labor (and capital, Phase 2+) per good, plus `compensation_pct` | endowments shown for checking; `10` and `0.10` both mean 10% |
| `trades` | `exporter, importer, good_out, qty_out, good_in, qty_in` | one row per agreed swap — mirrors the paper form |
| `tariffs` | `importer, partner, good, tariff` | only non-zero rows; `0.25` and `25` both mean 25% |
| `side_payments` | `donor, recipient, good, qty` | goods one country hands another; blank in most rounds |
| `firms` | scale, relocate_to, export | Phase 3+; blank `relocate_to` = stay |
| `finance` | FX regime, capital controls, money growth, borrow/invest/repay/default, WTO | Phase 5+; pre-filled with current settings |

`load_round` validates before anything runs and reports **every** problem at once
("unknown country 'Atlantis'", "no row for Pecos"), so you fix a sheet in one pass
rather than one error at a time.

The filled workbooks are the semester's data. Keep the `rounds/` folder and a
future class is a load, not a retype.

## Student calculator and round form

From Phase 2, output is TFP · L^α · K^β, which nobody works out in their head.
The calculator is one web page: students tap the phase and their country, type
where their workers and capital go, and see exactly what the engine will
produce, plus whether their totals match their endowment. That is the same check the engine
runs, so a form that passes the calculator won't bounce in the notebook. Under
the table it shows what the plan is worth with no trade, so a team can search
for its best mix with no trade: the bar its trades have to beat, and what the
reserve race measures against in new games. The page never gives that mix away
(it isn't in the page's data either), and there are no prices and no advice on
what to trade: what to make, what to trade, and on what terms stay the
students' problem.

**Set up once.** `sim.export_calculator()` writes `docs/index.html` from the
live simulation, with one button per country in play, so it follows your class
size. Commit and push `docs/`, then turn on GitHub Pages: repository Settings →
Pages → Deploy from a branch → `master`, `/docs`. The page appears at
`https://<user>.github.io/<repository>/` (for this repository,
https://joshuaalley.github.io/ipe-simulation/). Put the link on Canvas or a
slide. The address names the repository, so if the repository is public,
curious students can find the engine and this guide from it.

**Re-export only after a shock.** Production changes only when technology or
endowments do (`inject_productivity_surge`, `inject_shock`). Run
`sim.export_calculator()` right after such a shock, then commit and push;
Pages republishes within a minute. The page carries every phase, so ordinary
rounds and phase upgrades leave it alone, and an export that changes nothing
leaves the file untouched, with nothing to commit.

**It checks itself.** The page carries a few outputs the engine computed at
export time and recomputes them when it loads. If they ever disagree, students
see "These numbers don't match the simulation" instead of a calculator.

## Collecting decisions from laptops (the class inbox)

The same page is also the round form. Below the calculator, a team fills in
what it decided and presses **Submit**. The page saves one small file
(`Bosque.json`) and opens your Dropbox upload page, and the team drops the file
in. `play_round` turns the files into the round's workbook and plays that, so
the workbook is still the record, and paper and files go through the same
door.

**Set up once.**

1. In Dropbox, create a **file request** (every plan has them, including free)
   that saves to `ipe-simulation/rounds/inbox`. Uploaders need no Dropbox
   account, though Dropbox may ask for a name and email, and they can't see
   each other's files.
2. Run `sim.export_calculator(inbox_url="https://www.dropbox.com/request/...")`
   once, then commit and push `docs/`. Later exports keep the link.

**What students do.**

- A **country**: tap the phase and the country, enter production (the
  calculator), then tariffs, trades, compensation and the MNC tax, and money
  (with any reserve-currency challenge), debt and WTO choices (membership and
  tariff bindings) once those phases arrive. Then Submit and drop the file into
  Dropbox. The form remembers a team's entries between classes, except a default
  or a reserve-currency challenge: those are one round's acts, and clear on the
  next class day. The page refuses to save until the allocations add up and every
  number is in range.
- A **firm owner**: tap "A firm I own", pick the firm, then set scale, move
  and export. Owners submit only when something changes; a firm with no file
  keeps doing what it did.
- **Changing a decision**: submit again. The newest file counts.

**What you do each round.**

- While teams decide, `sim.inbox_report()` shows who's in, who isn't, and any
  trade the two sides wrote differently. It writes nothing.
- Run the round cell as usual. **The first run** builds `roundNN.xlsx` from the
  inbox and prints the report. **The second run** plays it. If more files arrive
  in between, it rebuilds and reports again instead of playing.
- The report plays the round on a throwaway copy first and lists anything that
  **won't go through as things stand**: a trade short of goods, a side payment
  the donor can't cover, or a reason the round can't play at all. It shows
  failures only, never results. It also says when a country sent no new money
  growth, so last round's rate repeats.
- Afterwards the files move to `rounds/roundNN/`, one file per team per round.
  That's your raw data. A file that lands while the round is playing stays in
  the inbox, and the output says so.

**The rules the merge follows.**

- A **trade** happens only when both sides list the same swap on the same
  terms. The report lists swaps only one side entered, and pairs that
  disagree, so you can read them out before playing.
- A **country with no file** repeats last round's production, tariffs and
  compensation, with no trades. Its policies stand anyway.
- A **file that can't be used** (wrong era picked, a number out of range,
  workers or capital that don't add up, a firm moving to its owner's home) is
  reported and treated as missing, never half-applied, and it can't stop the
  class. A file from the wrong phase of the same era is used, with a note.
- Files that reached the inbox **before the last round was played** are set
  aside as stale.

**Paper still works.** With an empty inbox, the round cell writes a blank
workbook as before. For a team without a laptop, either type its row into a
blank workbook or submit its file yourself on the page. A workbook you typed
by hand wins over waiting files, with a note.

## The rhythm of one round (~75-minute session)

### 1. Recap & set the scene (~5 min, projected)
Run the dashboard for the current phase so everyone sees the standing state:

| Phase | Dashboard |
|---|---|
| 1–4 | `sim.print_results()` from the last round |
| 5+ | `sim.print_monetary_dashboard()` |
| 6+ | `sim.print_debt_dashboard()` |
| 7 | `sim.print_institutions_dashboard()` |

This is the "where we stand" board — who's winning, who's in crisis, who's in debt.

### 2. Hand out decision forms (~2 min)
At a phase start you've already run `sim.print_country_briefs()` and
`sim.print_decision_forms()` (plus `sim.print_firm_decision_forms()` in
Phase 3+). Students have paper. **Project the briefs** so the room shares one
picture of each country's situation.

### 3. Negotiation (~20–25 min, off-screen)
This is the heart, and it happens **away from the projector** — teams huddle,
send envoys, cut deals: trades, FX-regime coordination, monetary-union talks,
WTO bargaining, side-payment offers, coalition-building for a hegemonic
challenge. They write commitments on their forms. **Nobody reveals to you
yet** — this is the simultaneous-move part. They can lie to each other.

### 4. Collect decisions (~10 min)
Teams submit from the round page, and the first run of the round cell builds
`roundNN.xlsx` from their files and prints a report (see *Collecting decisions
from laptops*). **Read the report out and give teams a minute to fix what it
names.** It lists trades the two sides wrote differently and anything that
won't go through, such as a side payment the donor can't cover. When a trade
mismatches, ask one side to change, not both: two fixes at once can cross. With
paper forms, type them into the blank workbook instead.

### 5. Run the round & project results (~5 min)
Run the round cell again (`sim.play_round("rounds/roundNN.xlsx", scale=1.4)`).
This is the reveal moment: defections, surprise tariffs, and broken promises
all surface here. The board shows welfare and the phase's columns, then the
**trades and side payments**, where students see whose deals went through and
whose say `FAILED`. Above it, one line says what fired before the round, so a
shock that didn't make it in shows at once. `sim.print_results()` is the full
record.

### 6. Project the plots & debrief (~15–20 min)
Run the plot cell. The most discussion-generating ones:

- `sim.plot_trade_network()` — who traded with whom; tariffs/friction visibly shrink the arrows
- `sim.plot_welfare()` — the running scoreboard, split per phase
- `sim.plot_welfare(indexed=True)` — the same, with every country set to 100 at
  the phase's first round. Absolute levels bury the small economies: a 23% fall
  from 11 to 9 is a sliver next to a big country's gain on a 10–60 axis. The
  index puts every country's percentage swing on one footing — use it whenever
  the question is *who gained and who lost*, rather than *who is biggest*.
- `sim.plot_gains_from_trade()` — who won/lost this round (trade-only; excludes borrowing)
- `sim.plot_firm_locations()` (Phase 3+) — where MNCs clustered
- `sim.plot_currency_health()` (Phase 5+) — the FX-index and stress curves; crises show as cliffs
- `sim.plot_trajectory()` — the whole game on one chart, for the final debrief.
  On top is welfare from Round 1 = 100, joined flat at each phase change (a new
  phase changes how welfare is measured, not how well anyone lives). Below is
  approval, with every government that fell marked. Phases are shaded and named,
  and recorded shocks are marked. `measure="gains"` puts the board's "vs.
  autarky" column on top instead.

Debrief off the visuals: *Why did that currency collapse? Who defaulted, and
why was it tempting? Did the hegemon provide the public good — and who paid?*

**Showing Stolper–Samuelson (Phase 2).** The Wage and Return-to-K columns are
real returns: each factor's marginal product, valued at home prices read off
what the country consumes. Opening trade changes consumption, so it moves them
— the abundant factor's return rises and the scarce factor's falls. But a round
where a group *reallocates* its labor and capital *and* trades mixes two
effects together. The cleanest demonstration is a country that kept the same
allocation from the autarky round to the trade round: any change in its factor
returns is then purely the trade effect.

One more pattern to expect: a country whose wage *and* return to capital both
rise while its welfare falls. That country gave away more than it got. Wage
and Return-to-K value what the country *produces* at home prices, including
goods shipped out for little in return; Welfare measures what it *consumes*.
When a group asks "how did we get poorer if everyone earns more?", the answer
is the terms of their deals. Welfare, not the factor returns, says whether a
deal paid.

### 7. Inject the next shock & preview (~3 min)
Run the relevant `inject_*` cell so the next round opens with a new wrinkle:

- `sim.inject_productivity_surge(country, industry, multiplier)` — automation / new tech / foreign-cost collapse
- `sim.inject_populist_backlash(country)` — tariff floor + MNC tax minimum for two rounds, then both lift (`rounds=3` for longer; `rounds=None` keeps them until you lift them)
- `sim.inject_monetary_shock(country, growth)` — forced money printing
- `sim.inject_speculative_attack(country)` — currency crisis on a named country
- `sim.inject_capital_flight(country, severity)` — balance-of-payments shock
- `sim.inject_global_crisis(severity)` — system-wide shock (Phase 7)

Each prints a banner — project it as the cliffhanger. A productivity surge (or
an `inject_shock` that changes technology or endowments) also changes what
allocations produce: re-run `sim.export_calculator()` and push `docs/` so the
students' calculator shows the new numbers.

**Put a shock in its round's own cell.** A shock lives only in the kernel's
memory until the round is played, so a restart loses it. Fired from a cell of
its own, it is easy to skip after a restart, and the round then plays without
it. Above the play line it can't be skipped, and `sim.once` stops a re-run from
firing it twice:

```python
if sim.round_num == 17 and sim.once("attack"):
    sim.trigger_speculative_attack(show=False)
sim.play_round("rounds/round18.xlsx", scale=1.4)
```

Run that cell at the start of class for the banner. Before any files are in, it
writes a blank workbook, which the files replace when they arrive.

### Let the crisis pick its own victim

For the two crises that fall on a *specific* country, don't choose the target
yourself — a hand-picked victim invites "you singled us out." These pick the
most exposed country from the countries' **own policy choices**:

```python
sim.trigger_speculative_attack()          # Phase 5+ currency crisis
sim.trigger_capital_flight(severity=0.6)  # Phase 5: most exposed currency;
                                          # Phase 6+: most exposed debtor
```

Both print a scored exposure table before firing, so you can project exactly
why a country was hit:

| Score component | Currency attack | Debt shock |
|---|---|---|
| trilemma overreach (peg + open capital + printing) | 3.0 | — |
| accumulated stress | 2.0 each | — |
| post-warning jitters | 1.0 | — |
| open peg (a peg with open capital) | 1.0 | — |
| loose money | 10 × growth rate | — |
| leverage (debt ÷ consumption) | — | 4.0 × ratio |
| original sin (weak currency) | — | 2.0 × depreciation |
| open capital account | 1.0 | 1.0 |
| already-weak currency | 2.0 × depreciation | — |
| post-default ban | — | 1.0 |

Ranking is fully deterministic — the same decisions always produce the same
target (ties break on weakest currency, then the larger secondary exposure),
so nothing depends on your judgement or on dict ordering. If two countries are
*still* tied at the top, or nobody has any exposure, **nothing fires**: the
table says there is no single weakest link, and the call returns `None`.
Breaking that tie by name would look like your pick. That is most likely when
every group plays it safe the same way, which is a result worth pointing out.

**The selection is the lesson.** Project `sim.print_vulnerability("fx")` (or
`"debt"`) *before* firing and ask the room to predict who gets hit. The country
that pegged with an open capital account while printing money is the one the
market comes for — which is precisely the trilemma, made personal.

You can also project the table on its own, without firing anything, as a
mid-phase warning shot.

### When nobody borrowed (Phase 6)

A debt crisis needs debt, and a prudent class may take none. Then the debt shock
above has nothing to work on. Instead, run a banking bust at the start of the crisis round, before
anyone decides:

```python
# in the round's own cell, above its play line (NN = the crisis round)
if sim.round_num == NN - 1 and sim.once("bailout"):
    sim.inject_bank_bailout(0.15)
    sim.print_debt_dashboard()
```

Each country with an open capital account takes on its banks' foreign debts,
15% of its consumption, owed in the reserve currency. A country with capital
controls owes nothing new, because its banks couldn't borrow abroad. Nobody is
singled out: every open economy carries the same share, and the currency each
owes in does the rest. A reserve-currency country pays at par, while a weak
currency makes every payment dearer. Then the teams choose: repay, carry it,
default, or (if you allow it, as the engine does from Phase 6) take the IMF.
The real-world hook is Ireland and Spain, which went into 2008 with less public
debt than Germany and still had debt crises once their banks' debts became the
state's.

Keep the round guard on that cell: without it, every Restart & Run All in a
later class fires the bust again on that day's game (this happened before Round
22 in November 2026). The engine now refuses a second bust once one is on
record and says where the first one was; pass `again=True` if you really want
another.

### Compensating the losers (every phase)

Trade costs a country approval through the openness term, and Block 7 offers
three answers: protect, grow, or compensate. All three are now playable.

- **Compensation** is a line on the trade form and a `compensation_pct` column
  in the workbook: the share of your consumption (up to 25%) paid to the groups
  trade displaced. It buys approval (25 points per unit share, so 10% is about
  +2.5 a round) and costs 20% of what you pay in welfare. At a typical import
  exposure that is roughly what a 20% tariff buys, for about two-thirds of the
  welfare — and your trade stays open, so the gains from trade survive.
- **Side payments** are goods one country hands another (`side_payments` sheet,
  or a line on the trade form): a partner who profits from your openness can
  keep your government alive. They work from Phase 1 on, not just Phase 7, and
  only the *net* counts, so two countries can't pass the same crate back and
  forth and both bank the approval. Goods paid this way can be passed on in a
  trade the same round (the trade waits for the payment), and a payment the
  donor can't cover fails and counts for nothing. Two countries that pay each
  other in the same round are trading, so the engine settles it as a trade:
  tariffs, FX friction and currency costs apply, and it counts as imports, not
  compensation (a good sent both ways nets out first). Three or more paying
  each other around a ring pay the border too, each payment as a one-way trade.
  Token gifts back turn real compensation into a trade, so side payments should
  be one-way.

Debrief question when someone uses it: *who paid, and who did the paying buy
off?* When nobody uses it — the usual case — that reluctance is the lesson.
Compensating losers is politically thankless, which is why protection wins so
often in the real world.

### The MNC tax and firm owners (Phase 3 on)

From Phase 3 each country sets one **MNC tax**: a percent of the revenue that
foreign-owned firms earn on its soil, 0 to 50%. It's a line on the trade form
and an `mnc_tax_pct` column on the production sheet, pre-filled with the rate
in force, so a blank or untouched cell keeps last round's rate.

- **What it buys:** the host keeps what it collects. Welfare rises by the tax
  as a share of the host's consumption at world prices. 10% on a HIGH
  machinery firm and a LOW cloth firm is worth about 5% of Trinity's
  welfare.
- **What it costs:** the owners pay it, and owners can move. A firm that
  leaves takes its local sales with it: hosting two firms is worth roughly
  20-55% of a country's welfare, and Trinity losing its HIGH machinery firm
  costs it about 9%, twice what that 10% tax brings in. A LOW firm's margin is only about 14%
  of revenue, so even a modest tax wipes out its profit and it moves first.
  HIGH firms are stickier, because moving costs a whole round of output.
- **The populist minimum:** a government that falls gets a tariff floor and a
  minimum MNC tax. Its own choices can go higher, never lower. The populist
  government governs two rounds (`POPULIST_ROUNDS` in `engine.py`), then steps
  down and both lift; the board shows `populist`, then `populist ends`.

That is the obsolescing bargain in one number. Once a firm is sunk, the host
can raise the rate, right up to the point where the owner decides moving
pays.

**Owners.** Keep who owns each firm in `rounds/firms-roster.xlsx`: one row per
firm, with the owner's home country in `country-origin` ("Bosque and Sabine"
for a pair from two countries). The owners cell after the roster reads it and
calls `sim.set_firm_owners(...)`. The engine then refuses to move a firm to
its owner's own country (no re-shoring), and the firms sheet in each round's
workbook shows owners for reference.
Writing the firm's current host under "relocate to" counts as staying, not as
a lost round.

**Upgrade cells wait for their round and run once.** Each one checks the round
number and the phase, so Run All never upgrades early or twice. As a backstop,
the engine refuses to redo an upgrade once that phase has been played.

### What the export choice buys (Phase 4)

A firm that ticks EXPORT sells every unit for more (the *export premium*, up
to 25%) and pays its fixed export cost. It pays only when units x price x
premium beats that cost: at the full 25% that means shipping more than 32
units, so at full scale HIGH firms (52 units) and MED firms (40) gain and LOW
firms (28) do better staying home. That is the Melitz cutoff, and it is
arithmetic a student can do at the desk.

The premium shrinks with the tariffs other countries put on the firm's good
from its host, last round. At 20% MED firms break exactly even; at 50% nobody's
exports pay. Tariffs are bilateral, so premiums differ by host, which gives
owners a reason to relocate. Project `sim.print_export_premiums()` before the
owners fill in their forms (the Phase 3/4 template cell does it for you from
Phase 4 on). Each firm's page in `handouts/forms-firms.pdf` works the numbers
at scale 23, in that firm's own figures. Nobody picks 23, so the page shows
the method without making the decision for them.

The premium is profit only: the host's welfare counts the firm's local sales
whether or not it exports.

From Phase 5 a firm's profit is worth what its host's currency is worth, unless
it exports: an exporter is paid in world prices, so the host's FX index doesn't
touch its profit, up or down. A weak currency therefore pulls firms into
exporting, and `sim.print_export_premiums()` allows for it in the units it
shows. LOW firms still can't ship enough at full scale.

### How big firms are

A firm's revenue counts every unit it makes, but only its **local sales**, a
fifth of its output (`FIRM_LOCAL_SHARE`), reach the host's economy. The rest
sells on world markets at world prices. At full scale the roster makes about
as much as the four countries combined, so when hosts got all of it, small
economies doubled or tripled overnight. At a fifth, hosting two firms is worth
roughly what a country gains from trade. Local sales count as a gain from
openness: the no-trade baseline ("vs. autarky") is the country's own output
without its firms, so attracting a firm raises its gains and losing one lowers
them. Love of variety is set at
`VARIETY_RHO = 0.75` (an elasticity of 4, mid-range of the estimates). At 0.6,
even a sliver of a new variety was worth a lot.

The first round of each new phase also skips approval's prosperity term. Each
phase measures welfare its own way, so a jump across the boundary is the model
changing, not a government delivering.

### What the money and debt choices buy

Every Phase 5 and 6 choice has an upside and a downside, and the finance form
(`handouts/forms-finance.pdf`) prints them with their numbers, so students
never need a calculator for these: a peg trades friction-free with other pegs
but is what speculators attack, and it moves with the reserve currency (when
the reserve holder prints or crashes, every peg falls with it: imported
inflation, the end-of-Bretton-Woods story); capital controls keep speculators out but cost
foreign firms 15% of their output and close off borrowing; printing money buys
a stimulus now and a weaker currency for good (smaller imports, 1% of welfare
a round per 10 points below par, heavier debt, but cheaper exports: 2% of welfare
a round per 10 points below par, times the share of its own output a country
exports outside its monetary union); tightening (−2, −5 or −10%) is the mirror:
the currency strengthens by that much for good, even past par, for the same share
of welfare that round, and builds no trilemma stress. The bigger steps are the way
back up after a crisis: from 0.70, three rounds at −10% reach 0.93, where −2%
would only reach 0.74. Below par, every step shrinks the import loss and the
drag. Above par there is no import loss left to shrink, so a stronger currency
buys nothing until Phase 6, when it makes debt owed in the reserve currency
lighter (the debt dashboard's VsReserve column). When the reserve holder tightens, everyone else's
reserve-currency debt gets heavier (the Volcker shock). Debt is owed in the reserve
currency, so its weight follows a currency's value against the reserve's: the
reserve holder owes in its own money, a peg that falls with the reserve owes no
more, and a currency that holds while the reserve prints owes less. Borrowing, to
spend and to invest together, is capped at a quarter of consumption. Borrowing to
spend lifts that round and costs more later, so on its own it never pays (the
November 2026 class, with only that lever, rightly borrowed nothing). Borrowing to
invest builds a project instead: it pays 40% of its cost every round from the next
one to the end of the game, in the country's own money (`PROJECT_RETURN`), and keeps
paying whatever happens to the debt. In the test worlds an early project beats
never borrowing by about 2% carried to the end and 3% repaid the next round, while
investing late, investing every round, or investing just before a 40% fall against
the reserve loses. The project earns in the country's own money and the debt is in
the reserve's, so a reserve-currency country can invest with no currency risk and
everyone else bets on their currency: original sin, made playable. Default costs
1.25 times the debt, so defaulting in a calm round is a visible mistake and it pays
only after a big devaluation; and in `sim.final_round` (set in the Phase 6 upgrade
cell) everything still owed falls due. The trilemma's own rule (what brings a warning, then a crisis) is
left off the form and off everything projected on purpose: students find it by
playing.

Expect trading countries to settle on a peg or a float at 0%: printing every
round pays only for an economy that barely trades, or by a hair for a small
economy that exports much of its output (in the test, Bosque printing 5% a round
beats pegging by under 1%), and otherwise works as a one-off boost. That is the
small-open-economy lesson, not a flaw. A crisis-hit exporter has a real choice:
the weak currency keeps paying on its exports while it costs on imports and
savings, and tightening buys the currency back at a welfare cost.

`stress_test_money_balance.py` plays six quite different trading worlds
(class-like, heavy, light and no trade, specialized, six countries) against
every fixed strategy, and fails if any one of them wins everywhere or serial
default starts paying again. The constants sit in the middle of the range that
passes all six, so your class's real trade pattern shouldn't need a re-tune.
It runs with the regression suite; re-run it after changing any money or debt
constant.

### Who gets the reserve currency (end of Phase 4)

The award ranks countries by their average gains from trade across every
round, with cumulative welfare breaking ties. New games measure each round
against the country's **best mix with no trade**: the split of its own workers
and capital that would serve it best on its own (`best_autarky` in `engine.py`).
Measured against what a country chose to produce instead, a country that
specializes hard starts from a low bar and posts huge percentages whether or
not trade really paid. Each round's gain is also weighted by the square root of
the country's size (that best welfare relative to the average country's), so a
small economy doesn't win just by being small and a big one isn't held back
because its partners can't supply it much. The board's "vs. autarky" column
shows the same measure, so students see the number the race counts, and it can
go negative: a country that trades badly ends up below what it could have made
alone.

A game that began before this rule existed keeps the plain average against what
each country produced (`"gains"`), so a term already under way isn't changed.
Any rule can be named: `sim.award_reserve_currency("gains")`, `"half_size"` or
`"best_mix"`. Each call awards the currency, so if you show the class another
rule's ranking, run the one that counts last.

### Challenging for the reserve currency (Phase 5 on)

From Phase 5, a country can challenge for the reserve currency. On the round
form, the Money part has a **Reserve currency** choice: no challenge, challenge
for it, or back another country's challenge. In the workbook it is the
`reserve_challenge` column of the finance sheet: the country this one backs,
its own name to challenge, or blank for none.

- The round report lists each challenge and its backers before you play, so
  you can read them out.
- The challenge is settled **after** the round. A winner holds the reserve
  currency from the next round, so nobody's decisions change under them
  mid-round. The board says what happened, under the table.
- The holder can't challenge for what it already holds, but it can back a
  challenger, and then it counts for them.
- A challenge counts only in the round it's sent. A country with no file makes
  no challenge and backs nobody.
- From Phase 7 the hegemony goes with the reserve currency. The same rule
  decides `sim.challenge_hegemon(challenger, backers=[...])` when you run a
  challenge from the notebook.

**Your choice: how a challenge is decided** (`sim.challenge_rule`).

- `"majority"`, the default: the challenger and its backers must be more than
  half of the countries, so 3 of 4 or 4 of 6. One country, one voice. The
  biggest economy can't take the currency on size alone; it has to win over
  the others.
- `"welfare"`: the challenger and its backers must have more cumulative welfare
  than everyone else. Power follows size, so the biggest economies need few
  friends. In a four-country game, one large economy and a single friend can
  outweigh everyone else, which is why majority is the default.

Consider `"welfare"` for a game with more countries, where no single economy
comes close to half the total, and whose reserve currency was awarded on
`"best_mix"`, which already measures each country against its best mix with no
trade. Set the rule right after creating the game (`sim.challenge_rule =
"welfare"`), then re-export the calculator so the form's explanation matches.
It is saved with the game; a game saved before this setting existed resumes on
`"majority"`.

### Monetary unions (Phase 5 on)

Two or more countries can share a currency. Once they have agreed, run
`sim.form_monetary_union("Bosque", "Sabine", name="...")` between rounds, in
the round's own cell above its play line.

- **The FX index** of the union starts at its members' indices averaged by size,
  each weighted by its best welfare on its own (the measure the reserve race
  uses). A member three times its partner's size counts three times as much. On
  the day it forms, the stronger currency falls and the weaker one rises, and the
  smaller member's moves further. The output prints the starting index and the
  weights. Its policy starts at float, open capital and 0% money growth, with
  stress cleared. Unions formed before November 2026 started at the plain
  average; `by_size=False` reproduces that if you ever replay one.
- **Deciding together.** Members make the same money choices every round: on the
  round form each team picks the same three, or "Keep" on all three. If they
  choose differently, the union breaks up automatically when the round plays:
  each member plays its own choice and pays the break-up cost that round. The
  round's record says why, and the build report warns you first ("UNION BREAKS
  UP"), while a team can still resubmit. No notebook cell is needed. A member
  that sends no file goes along with its partners' money, so an absent team
  doesn't break its union by standing still.
- **Trading.** No currency friction between members, and no weak-currency cut on
  what they buy from each other. A crisis hits the whole union.
- **Joining the reserve currency.** A union with the reserve holder shares the
  reserve currency: every member trades friction-free with everyone and, from
  Phase 6, owes its debt in its own money. The union's FX index is the anchor
  that pegs follow and that everyone else's debt is weighed against.
- **Breaking up.** `sim.dissolve_monetary_union(name)`. Each member keeps the
  union's FX index and its last policy, and its government takes a political
  cost: 5 points of approval in the next round, shown as `union_exit` in that
  round's approval record (`UNION_EXIT_APPROVAL_COST`; pass `cost=` to change it
  for one break-up).

### What leading costs the hegemon (Phase 7)

Each round the hegemon provides the global public good or withholds it.
Withholding adds 7% currency friction to every trade in the world. Providing
keeps friction normal and costs the hegemon 4% of the **average** country's
welfare that round (`HEGEMON_PROVISION_COST`). The results say what it paid.

The bill is the same whoever leads, so it weighs lightly on a large economy and
heavily on a small one. With four countries of very different sizes it can be
2% of the largest economy's welfare and nearly a fifth of the smallest's. That
is hegemonic stability's claim: a big economy gains enough from an open system
to pay for it, while a small one gains less than it pays and is tempted to
withhold. The world as a whole comes out ahead when the hegemon provides,
whoever it is, which is what makes a challenge worth organizing.

Until November 2026 the bill was 4% of the hegemon's own welfare, which made
leading cheapest for the smallest economy.

### Calibrating the global crisis (Phase 7)

`sim.inject_global_crisis(severity)` cuts every country's welfare in the next
round. Provision halves the cut, and the share of countries in the WTO cuts it
by up to half again, so with full cooperation a crisis lands at a quarter of its
severity. Pick the severity by what the choices should risk, not by the
cooperative outcome alone. Before announcing it, play the coming round in memory
on last round's decisions at a few severities, with the hegemon providing or
withholding and with the WTO full or empty, and read off two things: how far the
most fragile government falls toward 30, and whether providing pays the hegemon
on its own. In the November 2026 four-country game, 40% was the sweet spot:
- with full cooperation, a 10% recession for everyone;
- if the hegemon withheld, 21% for everyone else;
- if the WTO also unravelled, three governments fell;
- providing was roughly break-even for the hegemon alone, but worth 14% to the world.

That is a real dilemma with a reason for side payments.

Fire it in the crisis round's own cell with a round guard, like the banking
bust. The engine also refuses a second crisis once one is on record; pass
`again=True` for a deliberate second shock, such as a final-round one.

For Phase 7 rounds, hand out `handouts/forms-capstone.pdf` instead of the trade
form and the finance add-on: one sheet per country, printed double-sided. Every
decision of the round is on the front; the back gives each rule with its
numbers, including the WTO dividend, what breaking a binding costs, the
hegemon's bill and the friction from withholding, and how a challenge is
decided. It deliberately says nothing about what softens a global crisis, and
neither does the shock's own announcement: working out a response, and there
is more than one, is the students' problem.

## Phase transitions

At the start of a new phase, run `sim.upgrade_to_phaseN(...)`, then
`print_country_briefs()`, the new dashboard, and new decision forms. The
upgrade prints a banner explaining the new mechanics — project it as your
mini-lecture hook.

Order of the upgrades across the semester:

```
upgrade_to_phase2(PHASE2_COUNTRIES, PHASE2_GOODS)
upgrade_to_phase3(firms_for_class)
sim.set_firm_owners(OWNERS)        # once: enforces no re-shoring
sim.phase = 4                      # the Round 9+ template does this from Round 11
sim.print_export_premiums()        # project before the first Phase 4 forms
award_reserve_currency()           # end of the trade era — names the hegemon
upgrade_to_phase5()                # money & FX
upgrade_to_phase6()                # sovereign debt
upgrade_to_phase7()                # institutions & capstone
```

## Between sessions

**Saving is automatic.** Every round `play_round` plays is written to
`rounds/state/roundNN.json` right after it resolves, before the scoreboard
appears, and the round prints `saved: rounds/state/round07.json`. There is
nothing to run at the end of class.

**Every class: Kernel → Restart & Run All.** The first cell loads the engine.
The second is your class configuration, and it picks up where you left off:

```python
sim = IPESimulation.resume(
    default=IPESimulation({c: PHASE1_COUNTRIES[c] for c in COUNTRIES},
                          PHASE1_GOODS, phase=1))
#   Resumed round 7, Phase 2 -- Bosque, Llano, Sabine, Trinity
#   (from rounds/state/round07.json)
```

The fresh simulation is used only on the first class of a term, when nothing
is saved yet. Below the two setup cells:

- rounds already played re-project their boards instead of replaying;
- the next round's cell writes its blank workbook, says it is still blank, or
  plays it once you've filled it in;
- later rounds wait their turn and write nothing;
- each phase change, the Phase 4 switch and the trade-era ceremony (after
  Round 13) wait for their round and happen once.

If you'd rather not re-render every old board, run the two setup cells and
then your round's cell. Don't build a fresh simulation by hand mid-term: that
is what reset approval and the round count before `resume` existed.

A snapshot holds the whole state: round number, phase, every country's
approval, debt, currency and WTO status, firm profits and hosts, monetary
unions, the hegemon. Crucially it also holds **things a replay cannot
reconstruct** — the shocks, monetary unions, bailouts and challenges you
triggered by hand are already applied in it. Resuming means never re-running
them in the right order.

Odds and ends:

- The snapshots are small (about 5 KB per round of history, so ~130 KB by
  Round 25) and live inside `rounds/`, which is git-ignored. Dropbox versions
  them.
- Each round only ever overwrites its own snapshot. If you deliberately
  *replay* an earlier round, later snapshots are stale; `resume()` takes the
  highest round number and prints which file it loaded, so a mismatch is
  visible. Delete the stale ones, or name one explicitly:
  `IPESimulation.resume("rounds/state/round05.json")`.
- `play_round(..., autosave=False)` skips it. A failed write (a lock, a
  permission) prints a warning and the round still plays.
- **The workbooks remain the source of truth.** They hold every decision, so a
  state can always be rebuilt by replaying them; the snapshots just save you
  the replay. Keep `rounds/` backed up — it is the only copy.
- For an end-of-term archive, `sim.save_state_file("simulation_state.json")`
  writes one file for the whole run.

## Practical projection tips

- Run cells **one at a time** so results appear live — the suspense of
  `run_round` resolving is part of the theater.
- Bump the Jupyter font size before class (Ctrl/Cmd-`+`); the monospaced
  tables need to read from the back row.
- Full-screen the browser. The `print_*_dashboard` views are narrower and more
  projection-friendly than the full `print_results` for at-a-glance moments.
- Keep **one cell per round** (copy the template each time) so you have a
  scrollable record of the whole game to revisit in the capstone debrief.

## Phase / round map (25 rounds)

| Phase | Rounds | Theme |
|---|---|---|
| 1 | 1–3 | Ricardo — comparative advantage, gains from trade, tariffs |
| 2 | 4–7 | Heckscher-Ohlin — factor endowments, Stolper-Samuelson |
| 3 | 8–10 | MNCs & varieties — new trade theory, divided loyalty |
| 4 | 11–13 | Heterogeneous firms — Melitz selection, populist backlash; reserve currency awarded after Round 13 |
| 5 | 14–19 | Money & FX — the trilemma, speculative attacks, unions |
| 6 | 20–21 | Sovereign debt — original sin, default, IMF |
| 7 | 22–25 | Institutions & capstone — WTO, hegemonic stability |
