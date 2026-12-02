"""
IPE Simulation Engine
=====================
A round-based, simultaneous-move classroom simulation of the international
political economy, built up over seven phases:

  Phase 1: Ricardian comparative advantage (1 factor, 2 goods)
  Phase 2: Heckscher-Ohlin (2 factors, 3 goods, distributional politics)
  Phase 3: MNCs and varieties (new trade theory)
  Phase 4: Heterogeneous firms (new-new trade theory)
  Phase 5: Money & FX (the trilemma)
  Phase 6: Sovereign debt (borrowing, original sin, default, IMF)
  Phase 7: Institutions & power (WTO, hegemonic stability)

Each round, all countries commit decisions simultaneously (in ignorance of
one another's choices); the instructor enters them and the engine resolves
the whole round at once. It is NOT turn-based — nobody reacts to anyone
else within a round, which is what makes the negotiate-then-reveal trust
dynamics real. Designed to run in a Jupyter notebook.
"""

import datetime
import math
import numbers

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from copy import deepcopy
from textwrap import dedent


# ═══════════════════════════════════════════════════════════════════
#  DEFAULT COUNTRY CONFIGURATIONS
# ═══════════════════════════════════════════════════════════════════

# Phase 1: Ricardian — each country has labor + productivity per good
# Designed for asymmetry: different sizes, different comparative advantages

PHASE1_COUNTRIES = {
    "Brazos": {
        "labor": 150,
        "productivity": {"cloth": 2.0, "wine": 2.0},
        "description": "Large, balanced economy.",
    },
    "Bosque": {
        "labor": 60,
        "productivity": {"cloth": 4.0, "wine": 1.0},
        "description": "Small textiles powerhouse.",
    },
    "Llano": {
        "labor": 100,
        "productivity": {"cloth": 1.0, "wine": 3.0},
        "description": "Medium economy with strong wine sector.",
    },
    "Trinity": {
        "labor": 120,
        "productivity": {"cloth": 3.0, "wine": 1.5},
        "description": "Large economy, somewhat diversified.",
    },
    "Pecos": {
        "labor": 50,
        "productivity": {"cloth": 3.5, "wine": 3.5},
        "description": "Tiny but efficient.",
    },
    "Sabine": {
        "labor": 100,
        "productivity": {"cloth": 1.0, "wine": 1.5},
        "description": "Medium economy, low productivity.",
    },
}

PHASE1_GOODS = ["cloth", "wine"]

# Phase 2: Heckscher-Ohlin — add capital, factor intensities, third good
# Cloth: labor-intensive | Wine: moderate | Machinery: capital-intensive

PHASE2_COUNTRIES = {
    "Brazos": {
        "labor": 150, "capital": 150,
        "tech": {
            "cloth":     {"tfp": 1.0, "labor_share": 0.70, "capital_share": 0.30},
            "wine":      {"tfp": 1.0, "labor_share": 0.55, "capital_share": 0.45},
            "machinery": {"tfp": 1.0, "labor_share": 0.25, "capital_share": 0.75},
        },
        "description": "Balanced factor endowments.",
    },
    "Bosque": {
        "labor": 60, "capital": 25,
        "tech": {
            "cloth":     {"tfp": 1.2, "labor_share": 0.70, "capital_share": 0.30},
            "wine":      {"tfp": 0.8, "labor_share": 0.55, "capital_share": 0.45},
            "machinery": {"tfp": 0.7, "labor_share": 0.25, "capital_share": 0.75},
        },
        "description": "Labor-abundant, capital-scarce.",
    },
    "Llano": {
        "labor": 100, "capital": 80,
        "tech": {
            "cloth":     {"tfp": 0.8, "labor_share": 0.70, "capital_share": 0.30},
            "wine":      {"tfp": 1.3, "labor_share": 0.55, "capital_share": 0.45},
            "machinery": {"tfp": 0.9, "labor_share": 0.25, "capital_share": 0.75},
        },
        "description": "Moderate endowments.",
    },
    "Trinity": {
        "labor": 120, "capital": 200,
        "tech": {
            "cloth":     {"tfp": 1.0, "labor_share": 0.70, "capital_share": 0.30},
            "wine":      {"tfp": 0.9, "labor_share": 0.55, "capital_share": 0.45},
            "machinery": {"tfp": 1.2, "labor_share": 0.25, "capital_share": 0.75},
        },
        "description": "Capital-abundant economy.",
    },
    "Pecos": {
        "labor": 50, "capital": 120,
        "tech": {
            "cloth":     {"tfp": 1.0, "labor_share": 0.70, "capital_share": 0.30},
            "wine":      {"tfp": 1.0, "labor_share": 0.55, "capital_share": 0.45},
            "machinery": {"tfp": 1.1, "labor_share": 0.25, "capital_share": 0.75},
        },
        "description": "Small, very capital-rich; limited labor.",
    },
    "Sabine": {
        "labor": 100, "capital": 35,
        "tech": {
            "cloth":     {"tfp": 1.1, "labor_share": 0.70, "capital_share": 0.30},
            "wine":      {"tfp": 1.0, "labor_share": 0.55, "capital_share": 0.45},
            "machinery": {"tfp": 0.6, "labor_share": 0.25, "capital_share": 0.75},
        },
        "description": "Labor-abundant, capital-poor.",
    },
}

PHASE2_GOODS = ["cloth", "wine", "machinery"]


# ═══════════════════════════════════════════════════════════════════
#  PHASE 3+ FIRMS / MNCs
# ═══════════════════════════════════════════════════════════════════
# Each firm has: industry, variety, default host, productivity multiplier,
# unit cost (per unit of output produced, paid to host as factor income),
# max_scale (production cap per round),
# fixed_export_cost (Phase 4: cost in numeraire to access foreign markets).
#
# Productivity tiers map roughly to HIGH=1.3, MED=1.0, LOW=0.7.
# Pre-set so no single country is over-rewarded or over-punished.

PHASE3_FIRMS = {
    # Cloth
    "F1":  {"industry": "cloth",     "variety": "Cloth-A", "default_host": "Bosque",
            "productivity": 1.3, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    "F2":  {"industry": "cloth",     "variety": "Cloth-B", "default_host": "Llano",
            "productivity": 1.0, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    "F3":  {"industry": "cloth",     "variety": "Cloth-C", "default_host": "Sabine",
            "productivity": 0.7, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    # Wine
    "F4":  {"industry": "wine",      "variety": "Wine-A",  "default_host": "Llano",
            "productivity": 1.3, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    "F5":  {"industry": "wine",      "variety": "Wine-B",  "default_host": "Sabine",
            "productivity": 1.0, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    "F6":  {"industry": "wine",      "variety": "Wine-C",  "default_host": "Brazos",
            "productivity": 1.0, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    # Machinery
    "F7":  {"industry": "machinery", "variety": "Mach-A",  "default_host": "Trinity",
            "productivity": 1.3, "unit_cost": 1.0, "max_scale": 40,
            "fixed_export_cost": 12.0},
    "F8":  {"industry": "machinery", "variety": "Mach-B",  "default_host": "Pecos",
            "productivity": 1.0, "unit_cost": 1.0, "max_scale": 40,
            "fixed_export_cost": 12.0},
    "F9":  {"industry": "machinery", "variety": "Mach-C",  "default_host": "Brazos",
            "productivity": 0.7, "unit_cost": 1.0, "max_scale": 40,
            "fixed_export_cost": 12.0},
    "F10": {"industry": "machinery", "variety": "Mach-D",  "default_host": "Trinity",
            "productivity": 1.0, "unit_cost": 1.0, "max_scale": 40,
            "fixed_export_cost": 12.0},
    # Slack firms (use only for class > 10 students)
    "F11": {"industry": "cloth",     "variety": "Cloth-D", "default_host": "Trinity",
            "productivity": 0.7, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    "F12": {"industry": "wine",      "variety": "Wine-D",  "default_host": "Bosque",
            "productivity": 0.7, "unit_cost": 0.6, "max_scale": 40,
            "fixed_export_cost": 8.0},
    "F13": {"industry": "machinery", "variety": "Mach-E",  "default_host": "Sabine",
            "productivity": 0.7, "unit_cost": 1.0, "max_scale": 40,
            "fixed_export_cost": 12.0},
}

# Reference per-unit prices firms receive (numeraire welfare units).
# Used only for firm profit accounting; inter-country goods trade is still barter.
WORLD_PRICES = {"cloth": 1.0, "wine": 1.0, "machinery": 1.5}

# Phase 4+: a firm that pays its fixed_export_cost reaches foreign buyers, so
# the same units sell for price x (1 + premium). The shipped roster sets
# fixed_export_cost / price = 8 in every industry, so exporting pays exactly
# when a firm ships more than 8 / premium units -- 32 at the full 0.25. At
# full scale HIGH (52 units) and MED (40) firms clear it; LOW (28) never can.
# The premium is a profit-ledger effect only: welfare doesn't see it.
EXPORT_MARKET_GAIN = 0.25
# The premium shrinks with the tariff wall the firm's exports face:
#   premium = EXPORT_MARKET_GAIN x (1 - mean tariff the OTHER countries
#             applied last round to that good from the firm's host)
# Last round's, so it is a number already on the board, not a guess. A world
# at 20% leaves MED firms dead even; at 50% no firm's exports pay.
# False = the flat EXPORT_MARKET_GAIN whatever the world does.
EXPORT_TARIFF_GATE = True

# Phase 3+: each country sets one MNC tax -- a share of the revenue that
# foreign-owned firms earn on its soil (export premium included). The host
# keeps what it collects: welfare x (1 + T / C), with T the tax collected and
# C the host's consumption at world prices. The catch is that owners can move,
# and a firm that leaves takes its output with it -- the biggest welfare lever
# a host has. The rate stands until the country changes it. A populist
# government (inject_populist_backlash) sets a minimum the choice can't undercut,
# for as long as it governs (POPULIST_ROUNDS).
MNC_TAX_MAX = 0.50
MNC_TAX_MIN = 0.0    # below zero is a subsidy: set e.g. -0.20 for bidding wars

# Implicit home prices used to value factor marginal products (Phase 2+).
# Trade is barter, so there are no market prices -- but Cobb-Douglas utility
# gives every good a marginal utility U/(J c_j): goods a country consumes little
# of are dear at home. Normalised so the Cobb-Douglas price index is 1, that is
# p_j = U / c_j, which makes factor returns REAL returns -- the quantity
# Stolper-Samuelson is about -- and lets trade move them. Capped so a good that
# was exported almost entirely cannot report an absurd price.
SHADOW_PRICE_CAP = 10.0   # max home price, as a multiple of the price index (1)

# Who earns the reserve currency at the end of Phase 4 (award_reserve_currency):
#   "best_mix"   each round's gain over the country's BEST mix with no trade
#                (best_autarky: the welfare-maximising split of its own
#                factors), weighted by the square root of its size -- that best
#                welfare relative to the average country's. Measured against
#                what the country chose to produce, a country that specialises
#                hard starts from a low bar and posts huge percentages whether
#                or not trade really paid; against its best mix it doesn't.
#                The size weight keeps a small economy from winning just by
#                being small, and a big one from losing because its partners
#                can't supply much relative to its size.
#   "half_size"  the gain over what the country produced, size-weighted by
#                that same no-trade welfare.
#   "gains"      the plain average gain over what the country produced. It
#                favours small, specialised economies.
# A new game takes RESERVE_CURRENCY_RULE. A game saved before the rule was
# recorded keeps "gains", so a term already under way isn't changed mid-stream.
RESERVE_CURRENCY_RULE = "best_mix"
RESERVE_CURRENCY_RULES = ("best_mix", "half_size", "gains")

# How a challenge is decided: for the reserve currency (Phase 5 on, sent from
# the calculator) and for the hegemony (Phase 7, challenge_hegemon).
#   "majority"   the challenger and its backers are more than half of the
#                countries. One country, one voice: size alone can't take it.
#   "welfare"    their cumulative welfare outweighs everyone else's. Power as
#                size: the biggest economies need few friends. Worth a look
#                in a larger game whose reserve currency went by "best_mix".
# A game takes CHALLENGE_RULE; set sim.challenge_rule to choose the other.
CHALLENGE_RULE = "majority"
CHALLENGE_RULES = ("majority", "welfare")


def best_autarky(cfg, goods, phase):
    """
    The best a country can do with no trade: the split of its own workers (and,
    from Phase 2, its capital) that maximises its welfare when it consumes only
    what it makes. Equal-weight Cobb-Douglas utility and constant-returns
    production put it in closed form: maximising the sum of ln(output) splits
    each factor in proportion to its share in each good's production -- an
    equal share of the workers per good in Phase 1; from Phase 2, workers by
    labor share and capital by capital share. Hosted firms and trade are left
    out: this is the country on its own.

    Returns {"labor": {good: L}, "capital": {good: K} (None in Phase 1),
             "output": {good: Y}, "welfare": U}.
    """
    J = len(goods)
    if phase == 1:
        labor = {g: cfg["labor"] / J for g in goods}
        capital = None
        output = {g: cfg["productivity"][g] * labor[g] for g in goods}
    else:
        tech = cfg["tech"]
        a = {g: tech[g]["labor_share"] for g in goods}
        b = {g: tech[g]["capital_share"] for g in goods}
        sa, sb = sum(a.values()), sum(b.values())
        labor = {g: cfg["labor"] * a[g] / sa for g in goods}
        capital = {g: (cfg["capital"] * b[g] / sb) if sb > 0 else 0.0 for g in goods}
        output = {}
        for g in goods:                       # as _compute_production
            L, K, t = labor[g], capital[g], tech[g]
            if L > 0 and K > 0:
                output[g] = t["tfp"] * L ** t["labor_share"] * K ** t["capital_share"]
            elif L > 0 and t["capital_share"] == 0:
                output[g] = t["tfp"] * L ** t["labor_share"]
            else:
                output[g] = 0.0
    welfare = 1.0
    for g in goods:                           # as _utility
        if output[g] <= 0:
            welfare = 0.0
            break
        welfare *= output[g] ** (1.0 / J)
    return {"labor": labor, "capital": capital, "output": output, "welfare": welfare}

# CES elasticity within each industry (love-of-variety).
# rho closer to 0 = stronger variety preference; rho=1 = perfect substitutes.
# 0.75 is sigma = 1/(1-rho) = 4, the middle of what trade economists estimate.
# At 0.6 (sigma 2.5) even a sliver of a new variety was worth a lot, so the
# Phase 3 switch alone lifted welfare 20-45%.
VARIETY_RHO = 0.75

# How much of an MNC's output is sold in its host country. The rest sells on
# world markets at world prices: the owner's revenue counts every unit, the
# host's economy only its local share. At full scale the roster makes about as
# much as the four countries combined, so handing hosts all of it doubled small
# economies overnight. At a fifth, hosting two firms is worth roughly what a
# country gains from trade.
FIRM_LOCAL_SHARE = 0.20


def build_firm_roster(countries, n_firms=None, base=None, verbose=True,
                      max_per_host=2):
    """
    Build an MNC roster for an arbitrary country set and class size.

    PHASE3_FIRMS is tuned so no country is over-rewarded or over-punished.
    Drop countries to match a smaller class and that tuning breaks: some
    firms are left hosted off-map, and Phase 3 will fail. This rebuilds a
    roster that:

      * keeps every firm already hosted in a surviving country,
      * rehomes orphaned firms to the least-loaded surviving host
        (fewest firms first, then lowest total productivity),
      * holds every host to `max_per_host` firms (2), moving the extras
        to a country with room,
      * trims to `n_firms`, dropping MED-tier firms first so the HIGH/LOW
        productivity spread that drives Melitz selection in Phase 4
        survives,
      * prints the resulting balance so you can eyeball fairness before
        committing to it.

    It is deliberately NOT automatic: upgrade_to_phase3() refuses an
    off-map roster rather than silently rehoming, because a silent
    reallocation could hand one country every high-productivity firm.

    Usage
    -----
        firms = build_firm_roster(["Sabine", "Bosque", "Llano", "Trinity"])
        sim.upgrade_to_phase3(firms)

    Four countries at two firms each is eight firms. With more students than
    that, pair them up as co-owners of a firm -- they decide its scale,
    relocation and exporting together.

    Returns a firms_config dict for upgrade_to_phase3().
    """
    base = PHASE3_FIRMS if base is None else base
    countries = list(countries)
    if not countries:
        raise ValueError("countries must be a non-empty list of country names")

    roster = deepcopy(base)
    if max_per_host < 1:
        raise ValueError("max_per_host must be at least 1")
    cap_total = len(countries) * max_per_host
    asked = n_firms
    if n_firms is None:
        n_firms = min(len(roster), cap_total)
    n_firms = min(n_firms, cap_total)
    if asked is not None and asked > cap_total and verbose:
        print(f"\n  {asked} firms asked for, but {len(countries)} countries at "
              f"{max_per_host} each is {cap_total}. Building {cap_total} -- "
              f"pair the remaining students up as co-owners.")
    if asked is not None and asked > len(roster):
        raise ValueError(
            f"asked for {n_firms} firms but the base roster only defines "
            f"{len(roster)}; add entries to PHASE3_FIRMS first"
        )
    if n_firms < 1:
        raise ValueError("n_firms must be at least 1")

    def load(host):
        """(firm count, total productivity) currently on a host."""
        firms = [c for c in roster.values() if c["default_host"] == host]
        return (len(firms), sum(c["productivity"] for c in firms))

    # 1. rehome anything hosted off-map, least-loaded host first
    orphans = sorted(fid for fid, c in roster.items()
                     if c["default_host"] not in countries)
    for fid in orphans:
        roster[fid]["default_host"] = min(countries, key=load)

    def droppable(host):
        """Firms on `host`, least missed first (over-represented industry,
        then MED tier before HIGH/LOW)."""
        industries = Counter(c["industry"] for c in roster.values())
        firms = [f for f, c in roster.items() if c["default_host"] == host]
        firms.sort(key=lambda f: (
            -industries[roster[f]["industry"]],
            abs(roster[f]["productivity"] - 1.0),
            f,
        ))
        return firms

    # 1b. hold every host to max_per_host: move the extras somewhere with
    #     room, and only drop one when nowhere has room.
    while True:
        counts = Counter(c["default_host"] for c in roster.values())
        heavy = [h for h in sorted(countries) if counts[h] > max_per_host]
        if not heavy:
            break
        host = max(heavy, key=lambda h: counts[h])
        fid = droppable(host)[0]
        room = [h for h in countries if counts[h] < max_per_host]
        if room:
            roster[fid]["default_host"] = min(room, key=load)
        else:
            del roster[fid]

    # 2. trim to size: heaviest host, most over-represented industry,
    #    MED tier before HIGH/LOW
    while len(roster) > n_firms:
        counts = Counter(c["default_host"] for c in roster.values())
        heaviest = max(sorted(counts), key=lambda h: counts[h])
        del roster[droppable(heaviest)[0]]

    if verbose:
        by_host = Counter(c["default_host"] for c in roster.values())
        by_ind = Counter(c["industry"] for c in roster.values())
        print(f"\n{'':=<58}")
        print(f"  FIRM ROSTER BUILT  --  {len(roster)} firms, "
              f"{len(countries)} countries")
        print(f"{'':=<58}")
        if orphans:
            print(f"  Rehomed off-map firms: {', '.join(orphans)}")
        print(f"  {'Host':12s}{'Firms':>7s}{'Mean prod.':>13s}")
        print(f"  {'-'*32}")
        for host in countries:
            prods = [c["productivity"] for c in roster.values()
                     if c["default_host"] == host]
            mean = sum(prods) / len(prods) if prods else 0.0
            flag = "   <-- hosts none" if not prods else ""
            print(f"  {host:12s}{by_host.get(host, 0):7d}{mean:13.2f}{flag}")
        print(f"\n  By industry: "
              + ", ".join(f"{g} {by_ind.get(g, 0)}" for g in sorted(by_ind)))
        tiers = Counter("HIGH" if c["productivity"] >= 1.2 else
                        "LOW" if c["productivity"] <= 0.8 else "MED"
                        for c in roster.values())
        print(f"  By tier:     "
              + ", ".join(f"{t} {tiers.get(t, 0)}"
                          for t in ("HIGH", "MED", "LOW")))
        print()
    return roster


# ═══════════════════════════════════════════════════════════════════
#  POLITICAL APPROVAL  (all phases)
# ═══════════════════════════════════════════════════════════════════
# Why protection exists at all. In welfare terms a tariff is pure
# deadweight loss, so a welfare-maximising player would never protect --
# which makes the politics of Blocks 4/6/7 unplayable. Approval is the
# missing half: a SEPARATE ledger (it never enters the utility function)
# capturing the domestic political return to protection.
#
# It is REDUCED FORM -- a stipulated response function, like trilemma
# stress or the debt risk premium, not something derived from the model.
#
# The bargain it creates: tariffs buy approval and cost welfare; open
# trade builds welfare and burns approval unless you compensate the
# losers. Let approval end a round below the crisis floor and the government
# falls -- the populist regime takes over and imposes protection ON you, for
# POPULIST_ROUNDS rounds.

APPROVAL_START = 50.0            # every country begins here (0-100)
APPROVAL_FLOOR = 0.0
APPROVAL_CEILING = 100.0

APPROVAL_PROTECTION = 35.0       # x mean tariff x import exposure
APPROVAL_EXPOSURE = 14.0         # x import exposure (openness irritates)
APPROVAL_PROSPERITY = 35.0       # x proportional welfare change
APPROVAL_PROSPERITY_CAP = 15.0   # ...gains clamped, so one boom can't buy immunity.
                                 # Losses are not: a collapse costs what it is worth,
                                 # up to 35 points if welfare goes to zero. (Until
                                 # December 2026 losses were clamped too, and two
                                 # countries that wrecked their economies in Round
                                 # 23 kept governments their neighbors lost.)
APPROVAL_COMPENSATION = 25.0     # x (compensation paid at home + net side
                                 #    payments received) / capacity
COMPENSATION_MAX_SHARE = 0.25    # compensate at most this share of a round's
                                 # consumption capacity
COMPENSATION_DEADWEIGHT = 0.20   # ...and this much of it is burned on the way:
                                 # taxing and transferring is not free, so
                                 # compensation costs welfare while keeping the
                                 # border open (a tariff costs more and closes it)
APPROVAL_DRIFT = 0.10            # mean reversion toward APPROVAL_START

APPROVAL_CRISIS_FLOOR = 30.0     # below this...
APPROVAL_CRISIS_ROUNDS = 1       # ...for this many rounds in a row -> the
                                 # government falls. One: a single bad round
                                 # is enough, so the Approval column is the
                                 # only warning.
POPULIST_ROUNDS = 2              # the populist government then governs this
                                 # many rounds; after its last one its tariff
                                 # floor and MNC tax minimum lift by themselves.
                                 # One round leaves no time to answer it;
                                 # three is most of a phase.




def _rounds(n):
    """'1 round', '2 rounds'."""
    return f"{n} round{'' if n == 1 else 's'}"


# ═══════════════════════════════════════════════════════════════════
#  PHASE 5 MONETARY & FX PARAMETERS
# ═══════════════════════════════════════════════════════════════════
# The trilemma: a country cannot simultaneously run a fixed exchange rate,
# open capital markets, and its own monetary policy without accumulating
# stress that eventually triggers a currency crisis.
#
# Every round a country makes three choices, and each one buys something:
#   exchange rate  peg | float     peg: no currency friction with other peggers
#   capital        open | controls controls: foreign firms here produce less,
#                                  and (Phase 6) no borrowing abroad
#   money growth   -10 | -5 | -2 | 0 | 2 | 5 | 10%
#                                  printing: a stimulus now, a weaker currency
#                                  for good (smaller imports, a welfare drag,
#                                  heavier debt, but cheaper exports);
#                                  tightening: the mirror
# Printing money IS running your own monetary policy; 0% follows the anchor.
# A peg is fixed to the reserve currency, so it imports the anchor's policy:
# whatever the reserve currency loses (its printing, a warning, a crisis, an
# attack), every currency pegged to it loses too.
# Peg + open capital + printing is the overreach that builds stress.

# Discrete money-supply growth choices. Anything above 0 is "printing".
# Below 0 tightens: the currency strengthens by that much for good (it can rise
# above par), and welfare falls by that much that round -- the mirror of
# printing. -5% and -10% are the way back up after a crisis. Like printing it
# is independent monetary policy, but it builds no trilemma stress: tight
# money doesn't invite a run on the currency.
PHASE5_MONEY_GROWTH_CHOICES = [-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10]
PHASE5_REGIMES = ("peg", "float")
# Older saves and workbooks may say "managed"; it behaves exactly like "float".
REGIME_ALIASES = {"managed": "float"}

# What each choice buys or costs. Chosen from the middle of the range that
# passes stress_test_money_balance.py in six quite different trading worlds
# (class-like, heavy, light and no trade, specialized, six countries), so a
# real class's trade pattern shouldn't need a re-tune. That test runs with the
# regression suite and fails if any fixed strategy starts winning everywhere:
# re-run it after changing any of these.
STIMULUS_PER_POINT = 1.0       # printing g: welfare x (1 + 1.0 x g x FX) this
                               # round -- a debased currency stimulates less
WEAK_FX_IMPORT_COST = 0.5      # imports you receive shrink by 0.5 x (1 - FX)
WEAK_FX_WELFARE_DRAG = 0.10    # ...and welfare falls by 0.10 x (1 - FX) every
                               # round (savers' money buys less): -1% for each
                               # 10 points below par. Keeps printing costly
                               # even for a country that barely trades.
WEAK_FX_EXPORT_GAIN = 0.2      # ...but exports get cheaper abroad: welfare
                               # rises by 0.2 x (1 - FX) x the share of its own
                               # output the country exports (outside its union).
                               # Above 0.3, printing 10% every round starts to
                               # pay for big exporters.
CONTROLS_FIRM_CUT = 0.15       # foreign firms under capital controls: -15% output
PEG_PEG_FRICTION = 0.0         # friction multiplier when both sides peg (was 0.5)

# Graduated stress consequences:
WARNING_DEVALUATION = 0.90     # stress=1: currency drops 10%
WARNING_FRICTION_BUMP = 0.03   # warned country: +3% FX friction in the warning's round
CRISIS_DEVALUATION = 0.70      # stress=2: currency drops 30%
CRISIS_WELFARE_HIT = 0.10      # stress=2: 10% welfare hit that round

# Cross-currency trade friction (stacks on top of tariffs):
BASE_FX_FRICTION = 0.02        # 2% baseline on cross-currency, non-union, non-reserve trade

# Breaking up a monetary union is a political failure: each member's approval
# takes this hit in the next round (dissolve_monetary_union).
UNION_EXIT_APPROVAL_COST = 5.0


# ═══════════════════════════════════════════════════════════════════
#  PHASE 6 SOVEREIGN DEBT PARAMETERS
# ═══════════════════════════════════════════════════════════════════
# Rolling debt stock denominated in the reserve currency (numeraire).
# Borrowing to spend lifts consumption now; borrowing to invest builds a
# project that pays from the next round on; servicing/repaying lowers it later.
# Foreign-currency debt + a weak currency = "original sin": the real burden
# of servicing rises as your currency falls AGAINST THE RESERVE CURRENCY the
# debt is owed in (_fx_vs_reserve). A peg that falls with the reserve owes no
# more; the reserve holder owes in its own money; a currency that holds while
# the reserve falls finds its debt lighter.

DEBT_BASE_RATE = 0.05          # base interest rate on the debt stock
DEBT_RISK_PREMIUM = 0.15       # premium scaling with debt/capacity ratio
BORROW_CAP_SHARE = 0.25        # borrow at most 25% of consumption per round
DEBT_DEFAULT_COST = 1.25       # default: welfare falls by 1.25 x debt/consumption
                               # -- a quarter more than repaying at par would
                               # cost, so defaulting in a calm round is a visible
                               # mistake. Walking away pays only once a weak
                               # currency has inflated the real cost of repaying
                               # by more than that (a fall of roughly 20%+).
DEBT_DEFAULT_BAN_ROUNDS = 2    # rounds a defaulter cannot borrow (tunable)
DEBT_DEFAULT_FRICTION = 0.05   # extra FX friction on a defaulter's trades during the ban
DEBT_DIVIDEND_PENALTY = 0.5    # WTO dividend halved (not zeroed) during the ban
IMF_DEBT_RELIEF = 0.5          # IMF bailout refinances away half the debt stock
IMF_AUSTERITY = 0.08           # ...in exchange for an 8% welfare cut
IMF_AUSTERITY_ROUNDS = 2       # ...for this many rounds
PROJECT_RETURN = 0.40          # borrowing to invest: a project pays 40% of its
                               # cost every round, from the next round to the
                               # end of the game, in the country's own money.
# Borrowing to spend only pulls consumption forward, at interest, so on its own
# it never pays -- the November 2026 class rightly borrowed nothing. A project
# is the other reason countries borrow. At 40% it pays for itself in two and a
# half rounds: an early project carried to the end beats never borrowing by
# about 2%, repaid the next round by about 3%. Investing late, investing every
# round (the premium spiral and the final settlement) or investing just before
# the currency falls 40% all lose, and defaulting on a project's debt still
# loses to repaying it (stress_test_money_balance.py).


# ═══════════════════════════════════════════════════════════════════
#  PHASE 7 INSTITUTIONS & POWER PARAMETERS
# ═══════════════════════════════════════════════════════════════════
# WTO membership, bound tariffs, hegemonic provision of public goods.

WTO_DIVIDEND = 0.02            # friction cut between non-defecting WTO members
HEGEMON_PROVISION_COST = 0.04  # leading costs 4% of the AVERAGE country's welfare
HEGEMON_WITHHOLD_PENALTY = 0.07   # withholding adds 7% global friction
# Providing leaves friction where it is. It must not cut below normal: at the
# 2% baseline that takes every trade to zero, and the WTO dividend then has
# nothing left to cut. Tuned so provision is clearly collectively beneficial
# (system better off when the hegemon provides, in both WTO-none and WTO-all
# settings). The bill is a share of the average country's welfare, the same
# whoever leads -- the world's public good costs what it costs. A large
# hegemon captures enough of the gain to pay it; a small one gains less than
# it pays and is tempted to withhold. That is hegemonic stability's claim:
# leadership needs size. (Until November 2026 the bill was 4% of the
# hegemon's own welfare, which made leading cheapest for the smallest.)


# ═══════════════════════════════════════════════════════════════════
#  SIMULATION ENGINE
# ═══════════════════════════════════════════════════════════════════

class IPESimulation:
    """
    Round-based international political economy simulation.

    Usage:
        sim = IPESimulation(PHASE1_COUNTRIES, PHASE1_GOODS, phase=1)
        result = sim.run_round(decisions, trades)
        sim.print_results()
        sim.plot_welfare()
    """

    def __init__(self, countries: dict, goods: list, phase: int = 1):
        self.countries = deepcopy(countries)
        self._seed_approval()
        self.goods = list(goods)
        self.phase = phase
        self.history = []
        self.round_num = 0

        # Phase 3+ state (empty until upgrade_to_phase3 is called)
        self.firm_config = {}   # static firm parameters (immutable post-upgrade)
        self.firms = {}         # mutable per-firm state: host, cumulative_profit
        self.world_prices = dict(WORLD_PRICES)
        self.variety_rho = VARIETY_RHO

        # Phase 4+ political-economy state
        # Country attributes `tariff_floor` and `mnc_tax_rate` are looked up
        # via .get(..., 0.0) so countries don't need to pre-declare them;
        # set them via inject_populist_backlash() or inject_shock().
        self.mnc_tax_revenue = {}     # country -> cumulative MNC tax revenue
        self.reserve_currency_holder = None  # set by award_reserve_currency()
        self.reserve_rule = RESERVE_CURRENCY_RULE   # how it is awarded
        self.challenge_rule = CHALLENGE_RULE        # how a challenge is decided

        # Phase 5+ monetary state.
        # Per-country monetary fields (currency, fx_regime, capital_controls,
        # independent_monetary, money_supply_growth, stress, depreciation_factor,
        # union_id, warning_active) are added by upgrade_to_phase5().
        # monetary_unions: name -> {"members": [...], "state": {shared monetary fields}}
        self.monetary_unions = {}

        # Phase 7+ institutional state. Per-country fields (wto_member,
        # bound_tariffs, defections) are added by upgrade_to_phase7().
        self.hegemon = None            # set from reserve_currency_holder at upgrade
        self.hegemon_provides = True   # does the hegemon supply the public good?
        self._pending_global_crisis = None  # severity, consumed next run_round

        # The last round of the term (e.g. 26). When set, all outstanding
        # debt falls due in that round, so borrowing at the end isn't free.
        self.final_round = None
        self._no_clear_target = False     # set by each exposure ranking
        # Shocks fired since the last round; the next round records them.
        self._shocks_before = []
        self._settling = False            # True while a round settles itself

    def once(self, key: str) -> bool:
        """
        True the first time this is asked, per kernel and per round, so a
        shock can sit in the round's own cell, above its play line:

            if sim.round_num == 17 and sim.once("attack"):
                sim.trigger_speculative_attack(show=False)
            sim.play_round("rounds/round18.xlsx", scale=1.4)

        Re-running the cell doesn't fire it twice. A kernel restart loses a
        shock that hasn't been played yet, and this asks again, so the shock
        fires again on the fresh game: exactly once either way.
        """
        fired = self.__dict__.setdefault("_once_fired", set())
        tag = (self.round_num, key)
        if tag in fired:
            return False
        fired.add(tag)
        return True

    def _log_shock(self, description):
        """Note a shock fired between rounds, for the next round's record."""
        if not self._settling:
            self._shocks_before.append(description)

    # ── Core round logic ──────────────────────────────────────────

    def run_round(self, decisions: dict, trades: list,
                  firm_decisions: dict = None,
                  monetary_decisions: dict = None,
                  debt_decisions: dict = None,
                  institutional_decisions: dict = None,
                  side_payments: list = None,
                  reserve_challenge: dict = None) -> dict:
        """
        Execute one round of the simulation.

        Parameters
        ----------
        decisions : dict
            Phase 1 format:
                {country: {"production": {"cloth": 60, "wine": 40},
                           "tariffs": {partner: {good: rate, ...}, ...}}}
            Phase 2+ format:
                {country: {"production": {"labor": {"cloth": 40, ...},
                                          "capital": {"cloth": 20, ...}},
                           "tariffs": {partner: {good: rate, ...}, ...}}}

            Tariffs are optional (default 0). Rates are fractions (0.1 = 10%).
            "compensation" is optional: the share of your consumption paid
            to the groups trade displaced (0 to COMPENSATION_MAX_SHARE).
            It buys approval and costs some welfare, with the border open.
            "mnc_tax" is optional from Phase 3: the share of foreign-owned
            firms' revenue this country taxes (MNC_TAX_MIN to MNC_TAX_MAX).
            It stands until changed; leave it out to keep the current rate.

        trades : list of tuples
            Each tuple: (exporter, importer, good_out, qty_out, good_in, qty_in)
            Trades are at the GOOD level. In Phase 3+, varieties move with
            their good proportionally (importer receives the exporter's
            variety mix).

        firm_decisions : dict, Phase 3+ only
            {firm_id: {"scale": int, "relocate_to": None or country,
                       "export": bool}}
            scale clamped to [0, max_scale]. export only matters in Phase 4+.
            relocate_to the firm's current host counts as staying. Once
            set_firm_owners() has recorded owners, relocate_to an owner's
            home country is refused (no re-shoring).

        monetary_decisions : dict, Phase 5+ only
            {country: {"fx_regime": "peg"|"float",
                       "capital_controls": bool,
                       "money_supply_growth": one of PHASE5_MONEY_GROWTH_CHOICES}}
            Growth above 0 is printing money -- running your own monetary
            policy. "managed" is accepted and treated as "float"; an old
            "independent_monetary" key is accepted, but False with growth
            above 0 is a contradiction and is rejected.
            Omitted countries keep their current monetary policy. Monetary
            decisions are applied BEFORE production/trade so this round's
            trades feel any crisis devaluation immediately.

        reserve_challenge : dict, Phase 5+ only
            {country: the country whose challenge for the reserve currency
            it backs}. Naming itself is a challenge. Settled after the round
            under the game's challenge_rule (_settle_reserve_challenge); a
            winner holds the reserve currency from the next round.

        Returns
        -------
        dict with round results.
        """
        self.round_num += 1
        errors = self._validate_decisions(decisions)
        if errors:
            self.round_num -= 1
            raise ValueError("Decision validation failed:\n" + "\n".join(errors))

        if self.phase >= 3:
            if firm_decisions is None:
                firm_decisions = {
                    fid: {"scale": 0, "relocate_to": None, "export": False}
                    for fid in self.firms
                }
            # "Relocate to" the country you're already in means stay -- not
            # a lost round of output for a move that goes nowhere.
            firm_decisions = {
                fid: (dict(dec, relocate_to=None)
                      if fid in self.firms and dec.get("relocate_to") is not None
                      and dec.get("relocate_to") == self.firms[fid]["host"]
                      else dec)
                for fid, dec in firm_decisions.items()
            }
            fd_errors = self._validate_firm_decisions(firm_decisions)
            if fd_errors:
                self.round_num -= 1
                raise ValueError(
                    "Firm decision validation failed:\n" + "\n".join(fd_errors)
                )

        # Validate monetary (Phase 5+) and debt (Phase 6+) decisions BEFORE
        # mutating any state, so a debt error can't leave monetary state
        # half-applied on a rolled-back round.
        if self.phase >= 5 and monetary_decisions is None:
            monetary_decisions = {}
        if self.phase >= 6 and debt_decisions is None:
            debt_decisions = {}
        if self.phase >= 5:
            md_errors = self._validate_monetary_decisions(monetary_decisions)
            if md_errors:
                self.round_num -= 1
                raise ValueError(
                    "Monetary decision validation failed:\n" + "\n".join(md_errors)
                )
        if self.phase >= 6:
            dbt_errors = self._validate_debt_decisions(debt_decisions)
            if dbt_errors:
                self.round_num -= 1
                raise ValueError(
                    "Debt decision validation failed:\n" + "\n".join(dbt_errors)
                )
        flow_errors = self._validate_flows(trades, side_payments)
        if flow_errors:
            self.round_num -= 1
            raise ValueError(
                "Trade validation failed:\n" + "\n".join(flow_errors)
            )
        reserve_challenge = {c: b for c, b in (reserve_challenge or {}).items() if b}
        if reserve_challenge:
            if self.phase < 5:
                rc_errors = ["The reserve currency can be challenged from Phase 5."]
            elif self.challenge_rule not in CHALLENGE_RULES:
                rc_errors = [f"challenge_rule must be one of {CHALLENGE_RULES}, "
                             f"not {self.challenge_rule!r}"]
            else:
                rc_errors = [f"Unknown country in reserve_challenge: {x}"
                             for x in sorted({*reserve_challenge,
                                              *reserve_challenge.values()})
                             if x not in self.countries]
            if rc_errors:
                self.round_num -= 1
                raise ValueError(
                    "Reserve challenge validation failed:\n" + "\n".join(rc_errors)
                )

        # A monetary union whose members chose different money breaks up now,
        # once every check has passed and before anything else moves: each
        # member then plays its own choice, and pays the break-up cost this
        # round. No manual step, so a shared notebook needs no special cell.
        if self.phase >= 5:
            for uid in self._unions_in_disagreement(monetary_decisions):
                members = list(self.monetary_unions[uid]["members"])
                self.dissolve_monetary_union(
                    uid, reason=f"{' and '.join(members)} chose different money policies")

        # Step 0a: MNC tax choices (Phase 3+). Each stands until changed.
        if self.phase >= 3:
            for c, dec in decisions.items():
                if c in self.countries and dec.get("mnc_tax") is not None:
                    self.countries[c]["mnc_tax_choice"] = float(dec["mnc_tax"])

        # Step 0: Apply monetary decisions + trilemma (Phase 5+) first, so
        # crisis devaluations affect this round's trade friction and profits.
        # Debt is applied later in the welfare loop (it scales welfare).
        monetary_events = {}
        if self.phase >= 5:
            monetary_events = self._apply_monetary_decisions(monetary_decisions)

        # Step 0b: Institutional decisions (Phase 7+): WTO membership,
        # bindings, hegemon provision. Then flag this round's defectors.
        defected = set()
        if self.phase >= 7:
            if institutional_decisions:
                if "hegemon_provides" in institutional_decisions:
                    self.hegemon_provides = bool(
                        institutional_decisions["hegemon_provides"]
                    )
                for c, idec in institutional_decisions.items():
                    if c == "hegemon_provides" or c not in self.countries:
                        continue
                    if "join_wto" in idec:
                        self.countries[c]["wto_member"] = bool(idec["join_wto"])
                    if "bound_tariffs" in idec:
                        self.countries[c].setdefault("bound_tariffs", {}).update(
                            idec["bound_tariffs"]
                        )
            defected = self._flag_defections(decisions)

        # Step 1: Country production (scalar totals)
        production = self._compute_production(decisions)
        # Keep the country-only output (before MNC output is folded in) so
        # factor prices reflect the country's OWN marginal products, not the
        # MNCs hosted on its soil.
        country_production = deepcopy(production)

        # Step 1b: Firm production. The host's economy gets the firm's local
        # sales (FIRM_LOCAL_SHARE); the rest sells on world markets. Profits
        # (Step 3d) count every unit.
        firm_output = {}
        production_varieties = None
        if self.phase >= 3:
            firm_output = self._compute_firm_production(firm_decisions)
            local_output = {fid: out * FIRM_LOCAL_SHARE
                            for fid, out in firm_output.items()}
            for fid, out in local_output.items():
                host = self.firms[fid]["host"]
                industry = self.firm_config[fid]["industry"]
                production[host][industry] = (
                    production[host].get(industry, 0.0) + out
                )
            # Per-variety breakdown for CES utility
            production_varieties = self._build_variety_bundles(
                production, local_output
            )

        # Step 2: Initialize consumption (scalar totals) and varieties
        consumption = {c: dict(p) for c, p in production.items()}
        varieties = (
            deepcopy(production_varieties) if production_varieties else None
        )

        # Step 3: Execute trades, then side payments -- goods moving between
        # countries before welfare, which is how one country compensates
        # another for staying open. Varieties move proportionally with their
        # good. A trade short of goods waits for the side payments, so a
        # country can pass on goods it was paid. Side payments that go both
        # ways between two countries are a trade in disguise and settle as one.
        side_payments, swaps, swap_log = self._swaps_to_trades(
            side_payments or []
        )
        (trade_log, tariff_losses, trade_records,
         side_payment_log, paid) = self._execute_trades(
            consumption, decisions, list(trades) + swaps, varieties=varieties,
            defected=defected, side_payments=side_payments,
        )
        side_payment_log = swap_log + side_payment_log

        # Step 3c: Consume a pending global crisis factor (Phase 7+).
        crisis_factor = self._global_crisis_factor() if self.phase >= 7 else 1.0

        # Step 3d: Firm profits and the MNC tax (Phase 3+) -- before welfare,
        # because the tax a host collects is part of its welfare this round.
        firm_results = {}
        mnc_tax_this_round = {}
        if self.phase >= 3:
            firm_results, mnc_tax_this_round = self._compute_firm_profits(
                firm_decisions, firm_output
            )

        # Step 4: Welfare. Phase 3+ uses variety-aware CES utility.
        # The no-trade baseline is the country's OWN output. The firms it hosts
        # are part of being open -- foreign capital producing here -- so their
        # local sales count in welfare, not in the baseline: attracting a firm
        # raises a country's gains, and losing one lowers them.
        own_varieties = (self._build_variety_bundles(country_production, {})
                         if self.phase >= 3 else None)
        # Every country's welfare first, before the Phase 7 adjustments: the
        # hegemon's bill depends on the average country's.
        base_welfare, no_trade, crisis_loss = {}, {}, {}
        for name in self.countries:
            if self.phase >= 3:
                welfare = self._utility(varieties[name])
                no_trade[name] = self._utility(own_varieties[name])
            else:
                welfare = self._utility(consumption[name])
                no_trade[name] = self._utility(production[name])
            # Phase 5+: a full currency crisis this round knocks welfare down.
            crisis_loss[name] = 0.0
            if self.phase >= 5 and monetary_events.get(name, {}).get("crisis"):
                crisis_loss[name] = welfare * CRISIS_WELFARE_HIT
            base_welfare[name] = welfare - crisis_loss[name]
        # Phase 7+: leading costs the hegemon a share of the AVERAGE country's
        # welfare -- the same bill whoever leads, so a large economy can carry
        # it and a small one can't. Never more than the hegemon has.
        hegemon_bill = 0.0
        if (self.phase >= 7 and self.hegemon_provides
                and self.hegemon in base_welfare):
            hegemon_bill = (HEGEMON_PROVISION_COST * sum(base_welfare.values())
                            / len(base_welfare))
        results = {}
        for name in self.countries:
            welfare = base_welfare[name]
            no_trade_welfare = no_trade[name]
            crisis_welfare_loss = crisis_loss[name]

            # Phase 7+: hegemon pays the cost of leadership; global crisis
            # scales everyone's welfare.
            hegemon_cost = 0.0
            if self.phase >= 7:
                if name == self.hegemon and hegemon_bill:
                    hegemon_cost = min(hegemon_bill, max(welfare, 0.0))
                    welfare -= hegemon_cost
                welfare *= crisis_factor

            # Gains FROM TRADE are measured on welfare before debt: borrowing
            # is consumption pulled from the future, not a gain from trade.
            trade_welfare = welfare
            if no_trade_welfare > 0:
                gains_pct = (trade_welfare - no_trade_welfare) / no_trade_welfare * 100
            elif trade_welfare > 0:
                gains_pct = float("inf")
            else:
                gains_pct = 0.0
            # ...and over the best the country could do on its own, whatever it
            # chose to produce (best_autarky) -- what the "best_mix" reserve
            # rule counts.
            best_alone = best_autarky(self.countries[name], self.goods,
                                      self.phase)["welfare"]
            gains_vs_best = ((trade_welfare - best_alone) / best_alone * 100
                             if best_alone > 0 else 0.0)

            # Phase 5+: printing money buys a stimulus this round, scaled by
            # the currency's remaining credibility (its FX index) -- a strong
            # currency stimulates, a debased one barely does. Applied after
            # the gains metric (it is not a gain from trade); its bill is the
            # weaker currency, which shrinks imports from now on.
            stimulus = fx_drag = export_gain = 0.0
            if self.phase >= 5:
                mon = self._mon(name)
                growth = mon.get("money_supply_growth", 0.0)
                dep = mon.get("depreciation_factor", 1.0)
                if growth > 0:
                    stimulus = welfare * STIMULUS_PER_POINT * growth * dep
                    welfare += stimulus
                elif growth < 0:
                    # tightening: a contraction this round, point for point
                    stimulus = welfare * STIMULUS_PER_POINT * growth
                    welfare += stimulus
                # A currency below par erodes savings whether or not you
                # trade -- so printing is never free -- and makes your exports
                # cheap abroad, which pays only if you export.
                if dep < 1.0:
                    fx_drag = welfare * WEAK_FX_WELFARE_DRAG * (1.0 - dep)
                    welfare -= fx_drag
                    export_gain = (welfare * WEAK_FX_EXPORT_GAIN * (1.0 - dep)
                                   * self._export_share(name, trade_records,
                                                        country_production[name]))
                    welfare += export_gain

            # Phase 3+: the MNC tax collected here is the host's to spend.
            # After the gains metric: a transfer from foreign owners, not a
            # gain from trade.
            mnc_tax_gain = 0.0
            collected = mnc_tax_this_round.get(name, 0.0)
            if collected:
                capacity = sum(consumption[name].get(g, 0.0) * self.world_prices[g]
                               for g in self.goods)
                if capacity > 0:
                    mnc_tax_gain = welfare * collected / capacity
                    welfare += mnc_tax_gain

            # Compensating your own losers costs welfare (the transfer is
            # taxed and administered, not free) and buys approval below.
            # Applied after the gains metric: it is domestic politics, not
            # a gain from trade.
            comp_share = min(float(decisions[name].get("compensation", 0.0) or 0.0),
                             COMPENSATION_MAX_SHARE)
            comp_cost = 0.0
            if comp_share > 0:
                comp_cost = welfare * COMPENSATION_DEADWEIGHT * comp_share
                welfare -= comp_cost

            # Phase 6+: sovereign debt — borrowing lifts welfare now,
            # service/repay/default move it later (original sin via the
            # currency's depreciation factor). Applied AFTER the gains metric
            # so it reflects trade, not borrowing. Mutates debt state once.
            debt_info = None
            if self.phase >= 6:
                debt_info = self._apply_country_debt(
                    name, welfare, consumption[name],
                    debt_decisions.get(name, {})
                )
                welfare = debt_info["welfare_after"]

            results[name] = {
                "production": production[name],
                "consumption": consumption[name],
                "welfare": welfare,
                "no_trade_welfare": no_trade_welfare,
                "gains_from_trade_pct": gains_pct,
                "best_autarky_welfare": best_alone,
                "gains_vs_best_pct": gains_vs_best,
                "tariff_losses": tariff_losses[name],
                # Separate ledger: approval never enters the utility function.
                "approval": self._update_approval(
                    name, welfare, consumption[name], trade_records,
                    paid, comp_share
                ),
                "compensation": {
                    "share": comp_share,
                    "welfare_cost": comp_cost,
                },
            }
            if self.phase >= 6:
                results[name]["debt"] = debt_info
            if self.phase >= 3:
                results[name]["mnc_tax"] = {
                    "rate": self.mnc_tax_in_force(name),
                    "collected": collected,
                    "welfare_gain": mnc_tax_gain,
                }

            if self.phase >= 5:
                ev = monetary_events.get(name, {})
                results[name]["monetary"] = {
                    "currency": self._currency_of(name),
                    "fx_regime": self._mon(name).get("fx_regime"),
                    "capital_controls": self._mon(name).get("capital_controls"),
                    "independent_monetary": self._mon(name).get("independent_monetary"),
                    "money_supply_growth": self._mon(name).get("money_supply_growth"),
                    "stress": ev.get("stress", 0),
                    "depreciation_factor": ev.get("depreciation_factor", 1.0),
                    "warning": ev.get("warning", False),
                    "crisis": ev.get("crisis", False),
                    "crisis_welfare_loss": crisis_welfare_loss,
                    "stimulus": stimulus,
                    "fx_drag": fx_drag,
                    "export_gain": export_gain,
                    # how far this round's peg followed the reserve currency
                    "anchor_follow": ev.get("anchor_follow", 1.0),
                    "union_id": self.countries[name].get("union_id"),
                }

            if self.phase >= 7:
                results[name]["institutions"] = {
                    "wto_member": self.countries[name].get("wto_member", False),
                    "bound_tariffs": dict(self.countries[name].get("bound_tariffs", {})),
                    "defected": name in defected,
                    "defections": self.countries[name].get("defections", 0),
                    "is_hegemon": name == self.hegemon,
                    "hegemon_cost": hegemon_cost,
                    "crisis_factor": crisis_factor,
                }

            if self.phase >= 2:
                results[name]["factor_prices"] = self._compute_factor_prices(
                    name, decisions[name], country_production[name],
                    consumption[name]
                )
            if self.phase >= 3:
                results[name]["consumption_varieties"] = varieties[name]
                results[name]["production_varieties"] = (
                    production_varieties[name]
                )

        # What was actually applied this round, before any floor changes below.
        # Read by next round's export premium (export_premium).
        tariff_wall = self._applied_tariffs(decisions)

        # A populist government whose term is up steps down; then governments
        # that ended the round below the approval floor fall, so the
        # protectionist turn bites from the NEXT round.
        self._settling = True
        populist_ended = self._end_populist_terms(results)
        governments_fallen = self._resolve_governments(results)
        self._settling = False

        round_result = {
            "round": self.round_num,
            "phase": self.phase,
            "results": results,
            "trade_log": trade_log,
            "trades_executed": trade_records,
            "governments_fallen": governments_fallen,
            "populist_ended": populist_ended,
            "tariff_wall": tariff_wall,
            # When it was played: decision files that reach the class inbox
            # before this are stale for the next round.
            "played_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        if self.phase >= 3:
            round_result["firms"] = firm_results
        if self.phase >= 3:
            round_result["mnc_tax_this_round"] = mnc_tax_this_round
            round_result["mnc_tax_cumulative"] = dict(self.mnc_tax_revenue)
        if self.phase >= 5:
            round_result["monetary_events"] = monetary_events
        if self.phase >= 6:
            round_result["debt_defaults"] = sorted(
                n for n in self.countries
                if results[n].get("debt", {}) and results[n]["debt"]["defaulted"]
            )
        if side_payment_log:
            round_result["side_payment_log"] = side_payment_log
        if self.phase >= 7:
            round_result["hegemon"] = self.hegemon
            round_result["hegemon_provides"] = self.hegemon_provides
            round_result["defected"] = sorted(defected)
            round_result["global_crisis_factor"] = crisis_factor
            # Crisis is one-shot: consume it
            self._pending_global_crisis = None
        if self._shocks_before:
            round_result["shocks_before"] = self._shocks_before
            self._shocks_before = []
        self.history.append(round_result)
        # A challenge for the reserve currency is settled now; a winner
        # holds it from the next round.
        settled = self._settle_reserve_challenge(reserve_challenge)
        if settled:
            round_result["reserve_challenge"] = settled
        return round_result

    # ── Production ────────────────────────────────────────────────

    def _compute_production(self, decisions):
        production = {}
        for name, config in self.countries.items():
            production[name] = {}
            dec = decisions[name]

            if self.phase == 1:
                for good in self.goods:
                    labor = dec["production"].get(good, 0)
                    productivity = config["productivity"][good]
                    production[name][good] = labor * productivity
            else:
                for good in self.goods:
                    L = dec["production"]["labor"].get(good, 0)
                    K = dec["production"]["capital"].get(good, 0)
                    tech = config["tech"][good]
                    if L > 0 and K > 0:
                        production[name][good] = (
                            tech["tfp"]
                            * (L ** tech["labor_share"])
                            * (K ** tech["capital_share"])
                        )
                    elif L > 0 and tech["capital_share"] == 0:
                        production[name][good] = tech["tfp"] * (L ** tech["labor_share"])
                    else:
                        production[name][good] = 0.0

        return production

    # ── Firm production (Phase 3+) ────────────────────────────────

    def _compute_firm_production(self, firm_decisions):
        """
        Return {firm_id: output_qty}. Relocating firms produce 0 this round
        and update their host. Output = scale * productivity, scale clamped
        to [0, max_scale]. Phase 5+: a host with capital controls scares
        investors -- its foreign firms produce CONTROLS_FIRM_CUT less.
        """
        output = {}
        for fid, fcfg in self.firm_config.items():
            dec = firm_decisions.get(fid, {})
            relocate_to = dec.get("relocate_to")
            if relocate_to is not None:
                # Relocation: change host, produce nothing this round
                self.firms[fid]["host"] = relocate_to
                output[fid] = 0.0
                continue
            scale = max(0.0, min(dec.get("scale", 0), fcfg["max_scale"]))
            output[fid] = scale * fcfg["productivity"]
            if self.phase >= 5 and \
                    self._mon(self.firms[fid]["host"]).get("capital_controls"):
                output[fid] *= (1 - CONTROLS_FIRM_CUT)
        return output

    def _build_variety_bundles(self, production, firm_output):
        """
        Construct {country: {good: {variety_id: qty}}}.
        Each country has a 'country-generic' variety per good carrying its
        domestic (H-O) output; each hosted MNC adds its own variety.
        """
        bundles = {name: {g: {} for g in self.goods} for name in self.countries}

        # MNC varieties first
        firm_share = {}  # (host, good) -> total firm output
        for fid, fcfg in self.firm_config.items():
            host = self.firms[fid]["host"]
            good = fcfg["industry"]
            out = firm_output.get(fid, 0.0)
            if out > 0:
                bundles[host][good][fcfg["variety"]] = out
                firm_share[(host, good)] = firm_share.get((host, good), 0.0) + out

        # Country-generic = total production minus MNC contributions
        for name in self.countries:
            for good in self.goods:
                total = production[name].get(good, 0.0)
                mnc_total = firm_share.get((name, good), 0.0)
                country_only = total - mnc_total
                if country_only > 0.001:
                    bundles[name][good][f"{good}-{name}"] = country_only

        return bundles

    def _compute_firm_profits(self, firm_decisions, firm_output):
        """
        Profit per firm = revenue - operating_cost - fixed_export_cost - mnc_tax.
        revenue   = output * world_price[industry] * (1 + premium)
        premium   = export_premium(host, industry) iff dec.export and
                    Phase >= 4, else 0 -- exporting reaches foreign buyers
        op_cost   = scale * unit_cost
        fixed     = fixed_export_cost iff dec.export and Phase >= 4, and the
                    firm isn't moving: a moving firm makes nothing, so it ships
                    nothing and pays nothing to reach foreign buyers
        mnc_tax   = revenue * mnc_tax_in_force(host) (Phase 3+). Levied on
                    the premium too. The host adds what it collects to its
                    welfare (run_round, Step 4).

        Cumulative profit ledger on self.firms[fid] is updated.
        Tax collected is also added to self.mnc_tax_revenue[host] (cumulative).
        Returns (profits dict, tax_this_round dict).
        """
        profits = {}
        tax_this_round = {n: 0.0 for n in self.countries}
        for fid, fcfg in self.firm_config.items():
            dec = firm_decisions.get(fid, {})
            relocating = dec.get("relocate_to") is not None
            scale = (
                0.0 if relocating
                else max(0.0, min(dec.get("scale", 0), fcfg["max_scale"]))
            )
            output = firm_output.get(fid, 0.0)
            host = self.firms[fid]["host"]
            exporting = (self.phase >= 4 and bool(dec.get("export", False))
                         and not relocating)
            premium = (self.export_premium(host, fcfg["industry"])
                       if exporting and output > 0 else 0.0)
            revenue = output * self.world_prices[fcfg["industry"]] * (1 + premium)
            op_cost = scale * fcfg["unit_cost"]
            fixed_cost = fcfg["fixed_export_cost"] if exporting else 0.0
            tax_rate = self.mnc_tax_in_force(host)
            mnc_tax = revenue * tax_rate
            if mnc_tax:
                tax_this_round[host] += mnc_tax
            profit_nominal = revenue - op_cost - fixed_cost - mnc_tax
            # Phase 5+: profits accrue in the HOST currency. Convert to real
            # (numeraire) terms via the host's depreciation factor — a firm in
            # a depreciating/crisis-hit host keeps less real value. An exporter
            # is paid in world prices, so its profit doesn't move with the host.
            dep = 1.0
            if self.phase >= 5 and not exporting:
                dep = self._mon(host).get("depreciation_factor", 1.0)
            profit_real = profit_nominal * dep
            self.firms[fid]["cumulative_profit"] += profit_real
            profits[fid] = {
                "host": host,
                "industry": fcfg["industry"],
                "variety": fcfg["variety"],
                "scale": scale,
                "output": output,
                "revenue": revenue,
                "operating_cost": op_cost,
                "fixed_cost": fixed_cost,
                "mnc_tax": mnc_tax,
                "mnc_tax_rate": tax_rate,
                "profit_nominal": profit_nominal,
                "depreciation_factor": dep,
                "profit": profit_real,
                "cumulative_profit": self.firms[fid]["cumulative_profit"],
                "relocated": relocating,
                # The owner's choice, even in a moving round: a firm with no
                # file next round repeats it (classroom._standing_firm).
                "exported": dec.get("export", False),
                "export_premium": premium,
            }
        # Update cumulative tax ledger
        for n, t in tax_this_round.items():
            if t:
                self.mnc_tax_revenue[n] = self.mnc_tax_revenue.get(n, 0.0) + t
        return profits, tax_this_round

    # ── MNC tax and owners (Phase 3+) ─────────────────────────────

    def mnc_tax_in_force(self, host):
        """
        The MNC tax a firm in `host` pays, as a share of revenue (Phase 3+):
        the rate the country chose, raised to any minimum a populist
        government imposed (the country attribute mnc_tax_rate).
        """
        if self.phase < 3:
            return 0.0
        cfg = self.countries[host]
        return max(float(cfg.get("mnc_tax_choice", 0.0) or 0.0),
                   float(cfg.get("mnc_tax_rate", 0.0) or 0.0))

    def set_firm_owners(self, owners):
        """
        Record each firm's owners by home country:

            sim.set_firm_owners({"F1": "Llano", "F4": ["Bosque", "Sabine"]})

        (A pair from two countries: list both.) The engine then holds the
        no-re-shoring rule: a firm can't move to its owner's own country.
        Firms left out keep whatever they had. Safe to re-run.
        """
        problems = []
        for fid, who in owners.items():
            if fid not in self.firms:
                problems.append(f"{fid}: no such firm (roster: "
                                f"{', '.join(self.firms)})")
                continue
            homes = [who] if isinstance(who, str) else list(who)
            unknown = [h for h in homes if h not in self.countries]
            if unknown:
                problems.append(f"{fid}: {', '.join(unknown)} not in this game "
                                f"({', '.join(self.countries)})")
            host = self.firms[fid]["host"]
            if host in homes:
                problems.append(f"{fid} sits in {host}, so it can't be owned "
                                f"from {host} -- owners come from another country")
        if problems:
            raise ValueError("Firm owners not recorded:\n  "
                             + "\n  ".join(problems))
        for fid, who in owners.items():
            self.firms[fid]["owners"] = [who] if isinstance(who, str) else list(who)
        print(f"  Owners recorded for {len(owners)} firm(s). A firm can't move to "
              f"its owner's home country.")

    # ── Export premium (Phase 4+) ─────────────────────────────────

    def _applied_tariffs(self, decisions):
        """
        {importer: {partner: {good: rate}}}: the tariffs actually applied this
        round -- each declared bilateral rate, raised to the importer's
        populist floor. Non-zero entries only. Stored with the round so the
        next round's export premium reads a schedule everyone has seen.
        """
        wall = {}
        for imp in self.countries:
            floor = float(self.countries[imp].get("tariff_floor", 0.0) or 0.0)
            declared = (decisions.get(imp) or {}).get("tariffs") or {}
            for partner in self.countries:
                if partner == imp:
                    continue
                rates = declared.get(partner) or {}
                for good in self.goods:
                    rate = max(floor, float(rates.get(good, 0.0) or 0.0))
                    if rate > 0:
                        wall.setdefault(imp, {}).setdefault(partner, {})[good] = rate
        return wall

    def tariff_wall(self, host, good):
        """
        Mean tariff the other countries applied LAST round to `good` coming
        from `host` -- the wall a firm there exports over. Zero before any
        round has been played.
        """
        others = [c for c in self.countries if c != host]
        if not others or not self.history:
            return 0.0
        wall = self.history[-1].get("tariff_wall") or {}
        return sum(wall.get(c, {}).get(host, {}).get(good, 0.0)
                   for c in others) / len(others)

    def export_premium(self, host, good):
        """
        Revenue premium for exporting `good` from `host` in the coming round:
        EXPORT_MARKET_GAIN, shrunk by the tariff wall (EXPORT_TARIFF_GATE).
        """
        if not EXPORT_TARIFF_GATE:
            return EXPORT_MARKET_GAIN
        return EXPORT_MARKET_GAIN * (1.0 - self.tariff_wall(host, good))

    def export_breakeven(self, fid, host=None):
        """
        Units a firm must ship before exporting pays: the fixed cost over what
        exporting adds per unit, which is the premium after the host's MNC tax
        and, from Phase 5, what the firm keeps by being paid in world prices
        instead of converting at the host's FX index. None when that is nothing.
        """
        cfg = self.firm_config[fid]
        host = self.firms[fid]["host"] if host is None else host
        price = self.world_prices[cfg["industry"]]
        premium = self.export_premium(host, cfg["industry"])
        keep = price * (1.0 - self.mnc_tax_in_force(host))
        dep, per_scale = 1.0, cfg["productivity"]
        if self.phase >= 5:
            dep = self._mon(host).get("depreciation_factor", 1.0)
            if self._mon(host).get("capital_controls"):
                per_scale *= (1 - CONTROLS_FIRM_CUT)
        per_unit = keep * (1.0 + premium - dep) - (cfg["unit_cost"] / per_scale) * (1.0 - dep)
        if per_unit <= 1e-12:
            return None
        return cfg["fixed_export_cost"] / per_unit

    def print_export_premiums(self):
        """
        Project before firm owners fill in their forms (Phase 4+): each
        firm's export premium for the coming round, and the volume it must
        ship before exporting pays. Premiums differ by host because tariffs
        are bilateral.
        """
        if not self.firms:
            print("No firms loaded.")
            return
        print(f"\n  EXPORT PREMIUM FOR ROUND {self.round_num + 1}"
              f"   (tick EXPORT on the firm form to earn it)")
        print(f"  {'Firm':6s}{'Host':10s}{'Good':11s}{'Premium':>8s}"
              f"{'Pays if you ship more than':>29s}")
        print(f"  {'-' * 64}")
        for fid, cfg in self.firm_config.items():
            host = self.firms[fid]["host"]
            prem = self.export_premium(host, cfg["industry"])
            be = self.export_breakeven(fid)
            be_txt = "never pays" if be is None else f"{be:.1f} units"
            print(f"  {fid:6s}{host:10s}{cfg['industry']:11s}{prem:>8.0%}"
                  f"{be_txt:>29s}")
        print("\n  Exporting pays when units sold x price x premium > the fixed"
              " export cost.")
        if EXPORT_TARIFF_GATE:
            print(f"  Premium = {EXPORT_MARKET_GAIN:.0%} x (1 - the average "
                  f"tariff other countries put on that good from your host "
                  f"last round).")
        if self.phase >= 5:
            print("  An exporter is paid in world prices: its profit doesn't move "
                  "with the host's FX index,\n  which the units above allow for.")
        print()

    # ── Monetary & FX (Phase 5+) ──────────────────────────────────

    def _mon(self, country):
        """
        Return the monetary-state dict for a country: the shared union state
        if it belongs to a monetary union, else its own country config.
        """
        uid = self.countries[country].get("union_id")
        if uid and uid in self.monetary_unions:
            return self.monetary_unions[uid]["state"]
        return self.countries[country]

    def _monetary_entities(self):
        """
        List of (key, state, members) — one entry per independent monetary
        actor. A monetary union counts once; non-union countries count
        individually.
        """
        entities = []
        seen = set()
        for c in self.countries:
            uid = self.countries[c].get("union_id")
            if uid:
                if uid in seen:
                    continue
                seen.add(uid)
                entities.append(
                    (uid, self.monetary_unions[uid]["state"],
                     list(self.monetary_unions[uid]["members"]))
                )
            else:
                entities.append((c, self.countries[c], [c]))
        return entities

    @staticmethod
    def _regime(fx_regime):
        """Normalize a regime name ('managed' behaves as 'float')."""
        return REGIME_ALIASES.get(fx_regime, fx_regime)

    @staticmethod
    def _overreach(state):
        """
        The trilemma violation: a peg, open capital, AND printing money at
        once. Following the anchor (0% growth) under a peg with open capital
        is sustainable; so is printing behind a float or behind controls.
        """
        return (
            IPESimulation._regime(state.get("fx_regime")) == "peg"
            and not state.get("capital_controls", False)
            and state.get("money_supply_growth", 0.0) > 0
        )

    def _validate_monetary_decisions(self, monetary_decisions):
        errors = []
        valid_regimes = set(PHASE5_REGIMES) | set(REGIME_ALIASES)
        for c, md in monetary_decisions.items():
            if c not in self.countries:
                errors.append(f"Unknown country in monetary_decisions: {c}")
                continue
            if md.get("fx_regime") not in valid_regimes:
                errors.append(
                    f"{c}: fx_regime must be 'peg' or 'float'"
                )
            if not isinstance(md.get("capital_controls"), bool):
                errors.append(f"{c}: capital_controls must be True/False")
            g = md.get("money_supply_growth", 0.0)
            if g not in PHASE5_MONEY_GROWTH_CHOICES:
                errors.append(
                    f"{c}: money_supply_growth {g} not in "
                    f"{PHASE5_MONEY_GROWTH_CHOICES}"
                )
            indep = md.get("independent_monetary")
            if indep is not None and not isinstance(indep, bool):
                errors.append(f"{c}: independent_monetary must be True/False")
            elif indep is False and g != 0:
                errors.append(
                    f"{c}: money growth {g:.0%} is {'printing money' if g > 0 else 'tightening'} "
                    f"-- that IS running your own monetary policy. Set money growth "
                    f"to 0 to follow the anchor, or drop independent_monetary."
                )
        # Monetary unions decide together: every member's choice must be there.
        # Members who choose DIFFERENTLY are not an error -- the union breaks
        # up when the round plays (_unions_in_disagreement).
        for uid, union in self.monetary_unions.items():
            members = union["members"]
            present = [m for m in members if m in monetary_decisions]
            if present and len(present) != len(members):
                missing = set(members) - set(present)
                errors.append(
                    f"Union {uid}: all members must submit decisions together "
                    f"(missing: {sorted(missing)})"
                )
        return errors

    def _unions_in_disagreement(self, monetary_decisions):
        """The unions whose members chose different money policies this round:
        they break up at the start of the round, and each member then plays
        its own choice."""
        keys = ("fx_regime", "capital_controls", "money_supply_growth")

        def norm(md):
            out = {k: md.get(k) for k in keys}
            out["fx_regime"] = self._regime(out["fx_regime"])
            return out

        split = []
        for uid, union in self.monetary_unions.items():
            chosen = [norm(monetary_decisions[m]) for m in union["members"]
                      if m in monetary_decisions]
            if len(chosen) > 1 and any(c != chosen[0] for c in chosen[1:]):
                split.append(uid)
        return split

    def _apply_monetary_decisions(self, monetary_decisions):
        """
        Apply per-round monetary choices, then run the trilemma:
          - overreach (peg + open capital + printing money) raises stress
          - stress=1 -> warning crisis (10% devaluation, friction bump)
          - stress=2 -> full crisis (30% devaluation, welfare hit), reset
          - printing money decays the currency each round (and buys this
            round's stimulus -- applied in the welfare step)
          - a peg follows its anchor: whatever the reserve currency lost
            since the pegged currency last tracked it, the peg loses too

        Returns events: {country: {warning, crisis, stress,
                                    depreciation_factor, warning_active}}.
        """
        # 1. Write decisions into monetary state (each entity once)
        applied = set()
        for c in self.countries:
            md = monetary_decisions.get(c)
            if md is None:
                continue
            uid = self.countries[c].get("union_id")
            key = uid if uid else c
            if key in applied:
                continue
            state = self._mon(c)
            g = md.get("money_supply_growth", 0.0)
            state["fx_regime"] = self._regime(md["fx_regime"])
            state["capital_controls"] = md["capital_controls"]
            state["money_supply_growth"] = g
            state["independent_monetary"] = g != 0    # printing or tightening = own policy
            applied.add(key)

        # 2. Trilemma resolution per monetary entity
        events = {
            c: {"warning": False, "crisis": False} for c in self.countries
        }
        # Consume any manually-forced attacks (devaluation already applied by
        # inject_speculative_attack); deliver the welfare hit this round.
        for key, state, members in self._monetary_entities():
            if state.pop("_forced_attack", False):
                for m in members:
                    events[m]["crisis"] = True
        # A peg tracks the reserve currency from the round it pegs (no
        # retroactive drop); a float, or the anchor's own union, never does.
        anchor = self.reserve_currency_holder
        anchor_before = (self._mon(anchor)["depreciation_factor"]
                         if anchor in self.countries else None)
        for key, state, members in self._monetary_entities():
            pegged = (anchor_before is not None and anchor not in members
                      and self._regime(state.get("fx_regime")) == "peg")
            ref = state.get("anchor_ref")
            if not pegged:
                state.pop("anchor_ref", None)
            elif not ref or ref.get("anchor") != anchor:
                state["anchor_ref"] = {"anchor": anchor, "dep": anchor_before}
        for key, state, members in self._monetary_entities():
            overreach = self._overreach(state)
            if overreach:
                state["stress"] = state.get("stress", 0) + 1
            else:
                state["stress"] = 0
                state["warning_active"] = False

            if state["stress"] >= 2:
                state["depreciation_factor"] *= CRISIS_DEVALUATION
                state["stress"] = 0
                state["warning_active"] = False
                for m in members:
                    events[m]["crisis"] = True
            elif state["stress"] == 1:
                state["depreciation_factor"] *= WARNING_DEVALUATION
                state["warning_active"] = True
                for m in members:
                    events[m]["warning"] = True

            # Money supply: printing decays the currency, tightening (g < 0)
            # strengthens it -- for good, either way
            growth = state.get("money_supply_growth", 0.0)
            if growth != 0:
                state["depreciation_factor"] *= (1 - growth)

        # 2b. Pegs follow the anchor, after the anchor's own moves this round
        # (printing, a warning or crisis) and any attack on it since last round.
        if anchor_before is not None:
            anchor_now = self._mon(anchor)["depreciation_factor"]
            for key, state, members in self._monetary_entities():
                ref = state.get("anchor_ref")
                if not ref:
                    continue
                if ref["dep"] > 0 and abs(anchor_now / ref["dep"] - 1.0) > 1e-12:
                    move = anchor_now / ref["dep"]
                    state["depreciation_factor"] *= move
                    for m in members:
                        events[m]["anchor_follow"] = move
                state["anchor_ref"] = {"anchor": anchor, "dep": anchor_now}

        # 3. Snapshot resolved state per country
        for c in self.countries:
            s = self._mon(c)
            events[c]["stress"] = s["stress"]
            events[c]["depreciation_factor"] = s["depreciation_factor"]
            events[c]["warning_active"] = s.get("warning_active", False)
            events[c].setdefault("anchor_follow", 1.0)
        return events

    def _currency_of(self, country):
        """The currency a country uses: its own, or its union's."""
        return self._mon(country).get("currency", self.countries[country].get("currency"))

    def _uses_reserve(self, country):
        """True for the reserve holder and anyone sharing its currency in a union."""
        rc = self.reserve_currency_holder
        return rc in self.countries and self._mon(country) is self._mon(rc)

    def _compute_fx_friction(self, exporter, importer):
        """
        Fraction of a cross-border shipment lost to currency friction
        (stacks on top of tariffs). Zero if either side uses the reserve
        currency, or if both sides share a monetary union. Otherwise a
        baseline, plus a bump if either side is in a post-warning state.
        """
        if self.phase < 5:
            return 0.0
        if self._uses_reserve(exporter) or self._uses_reserve(importer):
            return 0.0
        ex_uid = self.countries[exporter].get("union_id")
        im_uid = self.countries[importer].get("union_id")
        if ex_uid and ex_uid == im_uid:
            return 0.0
        friction = BASE_FX_FRICTION
        # Two currencies pegged to the same anchor are fixed against each
        # other too: no exchange-rate risk left to price in.
        if self._regime(self._mon(exporter).get("fx_regime")) == "peg" and \
           self._regime(self._mon(importer).get("fx_regime")) == "peg":
            friction *= PEG_PEG_FRICTION
        # Warning jitters add friction if either party was just warned
        if self._mon(exporter).get("warning_active") or \
           self._mon(importer).get("warning_active"):
            friction += WARNING_FRICTION_BUMP
        return min(friction, 1.0)

    # ── Sovereign debt (Phase 6+) ─────────────────────────────────

    def _validate_debt_decisions(self, debt_decisions):
        errors = []
        for c, dd in debt_decisions.items():
            if c not in self.countries:
                errors.append(f"Unknown country in debt_decisions: {c}")
                continue
            if dd.get("borrow", 0) < 0:
                errors.append(f"{c}: borrow must be >= 0")
            if dd.get("invest", 0) < 0:
                errors.append(f"{c}: invest must be >= 0")
            if dd.get("repay", 0) < 0:
                errors.append(f"{c}: repay must be >= 0")
        return errors

    def _is_debt_banned(self, country):
        """True if the country is inside a post-default borrowing ban."""
        return self.round_num <= self.countries[country].get("borrow_ban_until", 0)

    def _debt_friction_delta(self, exporter, importer):
        """Extra FX friction on a defaulter's trades during its ban window."""
        delta = 0.0
        if self._is_debt_banned(exporter) or self._is_debt_banned(importer):
            delta += DEBT_DEFAULT_FRICTION
        return delta

    def _fx_vs_reserve(self, name):
        """
        A currency's value against the reserve currency: its FX index divided
        by the reserve's. Debt is owed in the reserve currency, so this -- not
        the index against par -- decides how heavy it is. 1.0 for the reserve
        holder (it owes in its own money) and for a peg that has followed the
        reserve down; above 1 when the reserve has fallen and this currency held.
        """
        dep = self._mon(name).get("depreciation_factor", 1.0)
        r = self.reserve_currency_holder
        r_dep = (self._mon(r).get("depreciation_factor", 1.0)
                 if r in self.countries else 1.0)
        return dep / r_dep if r_dep > 0 else dep

    def _apply_country_debt(self, name, welfare, consumption, dd):
        """
        Resolve one country's debt this round and return an info dict
        (also mutates the country's debt state). Welfare in -> welfare out.

        Borrowing of B to spend lifts welfare by (1 + B/C); servicing
        interest+repay lowers it by (1 - service_real/C), where C is
        consumption capacity at world prices and service_real = service /
        (the country's FX index against the reserve currency, _fx_vs_reserve):
        a currency that has fallen against the reserve makes the debt more
        painful. Borrowing I to invest adds to the debt the same way but lifts
        nothing now: it builds a project, and the country's projects pay
        PROJECT_RETURN of their cost every round from the next one on, in its
        own money (1 + return/C), whatever happens to the debt. Borrowing of
        both kinds is capped together at BORROW_CAP_SHARE of C, and closed to
        countries with capital controls. Default wipes the stock at a welfare
        cost equal to its face value (DEBT_DEFAULT_COST x stock/C), plus the
        ban + friction penalties -- so it pays only when a weak currency has
        inflated the real cost of repaying. In self.final_round everything
        falls due: no new borrowing, and the whole stock is repaid (or
        defaulted on). IMF austerity (if active) applies a flat welfare cut.
        """
        cfg = self.countries[name]
        stock = cfg.get("debt_stock", 0.0)
        projects = cfg.get("projects", 0.0)
        dep = self._mon(name).get("depreciation_factor", 1.0)
        fx = self._fx_vs_reserve(name)
        C = max(sum(consumption.get(g, 0.0) * self.world_prices[g]
                    for g in self.goods), 1e-9)
        rate = DEBT_BASE_RATE + DEBT_RISK_PREMIUM * (stock / C)
        interest = stock * rate
        banned = self._is_debt_banned(name)
        controls = bool(self._mon(name).get("capital_controls"))
        final = (self.final_round is not None
                 and self.round_num >= self.final_round)
        austerity_active = self.round_num <= cfg.get("imf_austerity_until", 0)

        borrow = invest = repay = service = default_cost = 0.0
        defaulted = False
        wiped = 0.0
        # Projects built in earlier rounds pay in the country's own money,
        # whatever it does about the debt that built them.
        project_return = PROJECT_RETURN * projects
        w = welfare * (1 + project_return / C)

        if dd.get("default") and stock > 1e-9:
            defaulted = True
            wiped = stock
            default_cost = min(1.0, DEBT_DEFAULT_COST * stock / C)
            w *= (1 - default_cost)
            cfg["debt_stock"] = 0.0
            cfg["borrow_ban_until"] = self.round_num + DEBT_DEFAULT_BAN_ROUNDS
            cfg["defaults"] = cfg.get("defaults", 0) + 1
        else:
            borrow = max(0.0, dd.get("borrow", 0.0))
            invest = max(0.0, dd.get("invest", 0.0))
            if banned or controls or final:
                borrow = invest = 0.0             # ban / closed account / term over
            room = BORROW_CAP_SHARE * C           # one cap for both kinds
            borrow = min(borrow, room)
            invest = min(invest, room - borrow)
            repay = max(0.0, dd.get("repay", 0.0))
            if final:
                repay = stock                     # the bill comes due
            repay = min(repay, stock + borrow + invest)
            service = interest + repay
            w = w * (1 + borrow / C)
            service_real = service / fx if fx > 0 else service
            w *= max(0.0, 1 - service_real / C)
            cfg["debt_stock"] = max(0.0, stock + borrow + invest - repay)
            cfg["projects"] = projects + invest

        austerity_cut = 0.0
        if austerity_active:
            austerity_cut = cfg.get("imf_austerity", 0.0)
            w *= (1 - austerity_cut)

        return {
            "welfare_after": w,
            "fx_vs_reserve": fx,
            "debt_stock": cfg["debt_stock"],
            "rate": rate,
            "interest": interest,
            "borrow": borrow,
            "invest": invest,
            "projects": cfg.get("projects", 0.0),
            "project_return": project_return,
            "repay": repay,
            "service": service,
            "defaulted": defaulted,
            "wiped": wiped,
            "default_cost": default_cost,
            "banned": banned,
            "blocked_by_controls": controls and not defaulted,
            "final_settlement": final,
            "austerity_active": austerity_active,
            "austerity_cut": austerity_cut,
            "depreciation_factor": dep,
        }

    def request_imf_bailout(self, country, description: str = None):
        """
        IMF emergency refinancing (Phase 7 institution, callable once debt
        exists). Refinances away IMF_DEBT_RELIEF of the country's debt stock
        now, in exchange for an austerity welfare cut for the next
        IMF_AUSTERITY_ROUNDS rounds. The alternative to default: keep market
        access, but accept conditionality.
        """
        if self.phase < 6:
            raise ValueError("IMF bailouts require the debt layer (Phase 6+).")
        cfg = self.countries[country]
        before = cfg.get("debt_stock", 0.0)
        if before <= 1e-9:
            print(f"  {country} owes nothing: no bailout, and no austerity.")
            return
        cfg["debt_stock"] = before * (1 - IMF_DEBT_RELIEF)
        cfg["imf_austerity_until"] = self.round_num + IMF_AUSTERITY_ROUNDS
        cfg["imf_austerity"] = IMF_AUSTERITY
        if description is None:
            description = (
                f"IMF bailout for {country}: debt {before:.1f} -> "
                f"{cfg['debt_stock']:.1f}, {IMF_AUSTERITY:.0%} austerity for "
                f"{IMF_AUSTERITY_ROUNDS} rounds"
            )
        self._log_shock(f"IMF bailout: {description}")
        print(f"\n{'':=<55}")
        print(f"  IMF BAILOUT: {description}")
        print(f"{'':=<55}\n")

    BANK_BUST = "Banking bust"        # every bust's record starts with this

    def _on_record(self, tag):
        """Where a shock whose record starts with `tag` already hit -- 'before
        Round N' or 'before this round' -- or None if the game never had one."""
        if any(str(s).startswith(tag) for s in self._shocks_before):
            return "before this round"
        for rd in self.history:
            if any(str(s).startswith(tag) for s in (rd.get("shocks_before") or [])):
                return f"before Round {rd.get('round')}"
        return None

    def _bank_bust_before(self):
        return self._on_record(self.BANK_BUST)

    def inject_bank_bailout(self, share: float = 0.15, description: str = None,
                            again: bool = False):
        """
        Phase 6+ debt shock for a world whose governments never borrowed: a
        banking bust. Each country with an open capital account takes on its
        banks' foreign borrowing -- `share` of its consumption (at world
        prices, last round) -- owed in the reserve currency like any other
        sovereign debt. Capital controls kept a country's banks from
        borrowing abroad, so it owes nothing new. (Ireland and Spain entered
        2008 with less public debt than Germany; this is how their debt
        crises came anyway.)

        Fire it at the start of class, before anyone decides, and project
        print_debt_dashboard() so each team sees what it now owes. Prints
        the new debts and each country's FX index against the reserve
        currency the debt is owed in. Returns {country: debt added}.

        A bust is a one-off: once one is on record (in any round's
        shocks_before, or already fired this round), another call does
        nothing and says so -- a notebook cell without a round guard runs at
        every Restart & Run All. Pass again=True for a deliberate second one.
        """
        if self.phase < 6:
            raise ValueError("A bank bailout needs the debt layer (Phase 6+).")
        if not (0 < share <= 1):
            raise ValueError("share must be in (0, 1]: a share of consumption.")
        if not self.history:
            raise ValueError("Play a round first: the debts are sized on its "
                             "consumption.")
        if not again:
            when = self._bank_bust_before()
            if when:
                print(f"\n  A banking bust already hit {when}, so this one doesn't "
                      f"fire. (A cell without a round guard runs again at every "
                      f"Restart & Run All. For a second bust on purpose, pass "
                      f"again=True.)\n")
                return {}
        last = self.history[-1]["results"]
        added, closed = {}, []
        for c in self.countries:
            if self._mon(c).get("capital_controls"):
                closed.append(c)
                continue
            res = last.get(c)
            cons = (sum(res["consumption"].get(g, 0.0) * self.world_prices[g]
                        for g in self.goods) if res else 0.0)
            if cons <= 0:
                continue
            added[c] = share * cons
            self.countries[c]["debt_stock"] = (
                self.countries[c].get("debt_stock", 0.0) + added[c])
        reserve = self._currency_of(self.reserve_currency_holder)
        if description is None:
            description = (f"{self.BANK_BUST}: governments take on their banks' "
                           f"foreign debts ({share:.0%} of consumption, owed in "
                           f"{reserve})")
        elif not description.startswith(self.BANK_BUST):
            description = f"{self.BANK_BUST}: {description}"   # so it's recognized later
        self._log_shock(description)
        print(f"\n{'':=<55}")
        print(f"  SHOCK: {description}")
        print(f"{'':=<55}")
        print(f"  {'Country':12s}{'New debt':>10s}{'Owed now':>10s}{'VsReserve':>11s}")
        for c in self.countries:
            if c in added:
                print(f"  {c:12s}{added[c]:10.1f}"
                      f"{self.countries[c]['debt_stock']:10.1f}"
                      f"{self._fx_vs_reserve(c):11.2f}")
        for c in closed:
            print(f"  {c:12s}{'none':>10s}  (capital controls kept its banks "
                  f"out of foreign borrowing)")
        print(f"\n  Owed in {reserve}: below 1.00 against it, every payment "
              f"costs more.\n")
        return added

    # ── Trade execution ───────────────────────────────────────────

    def _execute_trades(self, consumption, decisions, trades, varieties=None,
                        defected=None, side_payments=None):
        """
        Execute trades, then side payments. Tariffs destroy a fraction of
        imports (deadweight loss).
        Returns (trade_log, tariff_losses, trade_records, side_payment_log, paid).
          - trade_log: human-readable strings, one per executed/failed trade
          - tariff_losses: goods destroyed at the border, per (country, good)
          - trade_records: structured dicts, one per SUCCESSFUL trade
            (used by plot_trade_network and any downstream analysis)
          - side_payment_log: one line per side payment, made or failed
          - paid: the side payments actually made, (donor, recipient, good, qty)

        If `varieties` is provided (Phase 3+), per-variety inventories are
        moved proportionally to the exporter's variety mix and updated in place.

        Trades settle in the order given, except that one short of goods waits
        until the trades that deliver them have settled and is then retried --
        so passing on an import works whatever order the trades were typed or
        uploaded in. Side payments land once the trades are as far as they go,
        and a trade still waiting is retried after them, so goods a country was
        paid can be passed on too. Only what can never be covered fails.
        """
        trade_log = []
        trade_records = []
        defected = defected or set()
        tariff_losses = {c: {g: 0.0 for g in self.goods} for c in self.countries}
        side_payment_log, paid = [], []
        unpaid = list(side_payments or [])

        queue = list(trades)
        while True:
            waiting, settled = [], False
            for trade in queue:
                exporter, importer, good_out, qty_out, good_in, qty_in = trade

                # Reject self-trade: net effect is zero but tariffs would silently
                # destroy goods. Catches typos in the trade list.
                if exporter == importer:
                    trade_log.append(
                        f"  FAILED: self-trade -- {exporter} cannot trade with itself"
                    )
                    continue

                # Short of goods? Wait: another trade may deliver them (passing on
                # an import), so the order trades are listed in never decides it.
                if self._shortfall(consumption, trade):
                    waiting.append(trade)
                    continue

                # Look up tariffs (default 0). Phase 4+ populist regimes may
                # impose a country-wide tariff_floor (minimum applied to all
                # imports regardless of declared rate).
                t_importer = (
                    decisions[importer]
                    .get("tariffs", {})
                    .get(exporter, {})
                    .get(good_out, 0.0)
                )
                t_exporter = (
                    decisions[exporter]
                    .get("tariffs", {})
                    .get(importer, {})
                    .get(good_in, 0.0)
                )
                t_importer = max(
                    t_importer,
                    self.countries[importer].get("tariff_floor", 0.0),
                )
                t_exporter = max(
                    t_exporter,
                    self.countries[exporter].get("tariff_floor", 0.0),
                )

                # FX friction (Phase 5+) stacks multiplicatively on tariffs and
                # applies symmetrically to both legs of the barter. Phase 7 layers
                # institutional effects (hegemon provision, WTO dividend) on top.
                fx = self._compute_fx_friction(exporter, importer)
                if self.phase >= 6:
                    fx += self._debt_friction_delta(exporter, importer)
                if self.phase >= 7:
                    fx += self._institutional_friction_delta(
                        exporter, importer, defected
                    )
                if self.phase >= 6:
                    fx = max(0.0, min(fx, 1.0))
                # A weak currency buys less abroad: each side's imports shrink
                # with its OWN currency's weakness (Phase 5+).
                wfx_importer = self._weak_fx_cost(importer, exporter)  # on good_out
                wfx_exporter = self._weak_fx_cost(exporter, importer)  # on good_in
                loss_importer = 1 - (1 - t_importer) * (1 - fx) * (1 - wfx_importer)
                loss_exporter = 1 - (1 - t_exporter) * (1 - fx) * (1 - wfx_exporter)

                received_by_importer = qty_out * (1 - loss_importer)
                received_by_exporter = qty_in * (1 - loss_exporter)
                destroyed_at_importer = qty_out * loss_importer
                destroyed_at_exporter = qty_in * loss_exporter

                # Update consumption (scalar totals)
                consumption[exporter][good_out] -= qty_out
                consumption[exporter][good_in] += received_by_exporter
                consumption[importer][good_in] -= qty_in
                consumption[importer][good_out] += received_by_importer

                # Update per-variety inventories (Phase 3+)
                if varieties is not None:
                    self._transfer_varieties(
                        varieties, exporter, importer, good_out, qty_out, loss_importer
                    )
                    self._transfer_varieties(
                        varieties, importer, exporter, good_in, qty_in, loss_exporter
                    )

                # Track losses (tariff + FX, combined)
                tariff_losses[importer][good_out] += destroyed_at_importer
                tariff_losses[exporter][good_in] += destroyed_at_exporter

                # Log: implicit terms of trade, tariffs, FX friction
                tot_str = ""
                if qty_out > 0:
                    tot = qty_in / qty_out
                    tot_str = f"  [ToT: 1 {good_out} = {tot:.2f} {good_in}]"
                tariff_str = ""
                if t_importer > 0 or t_exporter > 0:
                    tariff_str = (
                        f" [tariffs: {t_importer:.0%} on {good_out}, "
                        f"{t_exporter:.0%} on {good_in}]"
                    )
                fx_str = f" [FX friction: {fx:.0%}]" if fx > 0 else ""
                weak = [f"{c} {w:.0%}" for c, w in
                        ((importer, wfx_importer), (exporter, wfx_exporter))
                        if w > 0.0005]
                weak_str = f" [weak currency: {', '.join(weak)}]" if weak else ""
                # A payment in a ring (_swaps_to_trades) has nothing coming back.
                deal = f"{qty_out:.0f} {good_out}"
                if qty_in > 0:
                    deal += f" for {qty_in:.0f} {good_in}{tot_str}"
                trade_log.append(
                    f"  {exporter} -> {importer}: "
                    f"{deal}{tariff_str}{fx_str}{weak_str}"
                )
                trade_records.append({
                    "exporter": exporter,
                    "importer": importer,
                    "good_out": good_out,
                    "qty_out_sent": qty_out,
                    "qty_out_received": received_by_importer,
                    "tariff_importer": t_importer,
                    "good_in": good_in,
                    "qty_in_sent": qty_in,
                    "qty_in_received": received_by_exporter,
                    "tariff_exporter": t_exporter,
                    "fx_friction": fx,
                    "weak_fx_importer": wfx_importer,
                    "weak_fx_exporter": wfx_exporter,
                    "tot": qty_in / qty_out if qty_out > 0 else 0.0,
                })
                settled = True
            queue = waiting
            if settled and queue:
                continue          # a trade delivered goods: retry the rest
            # Trades are as far as they go. Side payments land now; if one
            # does, a trade still waiting may be covered by it -- go again.
            unpaid, landed = self._apply_side_payments(
                consumption, varieties, unpaid, side_payment_log, paid
            )
            if not (landed and queue):
                break

        # Whatever is still waiting can never be covered.
        for trade in queue:
            trade_log.append(self._shortfall(consumption, trade))
        for donor, recipient, good, qty in unpaid:
            side_payment_log.append(
                f"  FAILED: {donor} cannot pay {qty:.0f} {good} "
                f"(has {consumption[donor].get(good, 0):.1f})"
            )
        return trade_log, tariff_losses, trade_records, side_payment_log, paid

    @staticmethod
    def _shortfall(consumption, trade):
        """Why a trade can't settle yet, as a FAILED log line -- or None."""
        exporter, importer, good_out, qty_out, good_in, qty_in = trade
        if consumption[exporter].get(good_out, 0) < qty_out - 0.01:
            return (f"  FAILED: {exporter} cannot export {qty_out:.1f} {good_out} "
                    f"(has {consumption[exporter].get(good_out, 0):.1f})")
        if consumption[importer].get(good_in, 0) < qty_in - 0.01:
            return (f"  FAILED: {importer} cannot export {qty_in:.1f} {good_in} "
                    f"(has {consumption[importer].get(good_in, 0):.1f})")
        return None

    def _export_share(self, name, trade_records, output):
        """
        The share of a country's own output (at world prices) that it shipped
        this round in trades with countries outside its monetary union: the
        exports a weak currency makes cheap abroad. Side payments are gifts,
        not exports.
        """
        made = sum(q * self.world_prices[g] for g, q in output.items())
        if made <= 0:
            return 0.0
        uid = self.countries[name].get("union_id")
        sent = 0.0
        for t in trade_records:
            for me, other, good, qty in (
                    (t["exporter"], t["importer"], t["good_out"], t["qty_out_sent"]),
                    (t["importer"], t["exporter"], t["good_in"], t["qty_in_sent"])):
                if me == name and not (uid and uid == self.countries[other].get("union_id")):
                    sent += qty * self.world_prices[good]
        return min(1.0, sent / made)

    def _weak_fx_cost(self, receiver, sender):
        """
        Share of an import the receiver loses because its own currency is
        weak: a currency worth 0.90 of par buys 10% less abroad, and
        WEAK_FX_IMPORT_COST of that shows up as a smaller shipment (0.5 ->
        5%). Zero before Phase 5 and between members of one monetary union.
        """
        if self.phase < 5:
            return 0.0
        r_uid = self.countries[receiver].get("union_id")
        if r_uid and r_uid == self.countries[sender].get("union_id"):
            return 0.0
        dep = self._mon(receiver).get("depreciation_factor", 1.0)
        return max(0.0, min(1.0, WEAK_FX_IMPORT_COST * (1.0 - dep)))

    def _transfer_varieties(self, varieties, src, dst, good, qty, tariff):
        """
        Move `qty` of `good` from src to dst, distributing across varieties
        in proportion to src's current variety mix. A tariff fraction is
        destroyed at the border; the remainder lands in dst's variety pool.
        """
        src_pool = varieties[src][good]
        total_src = sum(src_pool.values())
        if total_src <= 1e-9:
            return
        frac = min(qty / total_src, 1.0)
        dst_pool = varieties[dst][good]
        for variety, src_qty in list(src_pool.items()):
            transferred = src_qty * frac
            src_pool[variety] = src_qty - transferred
            received = transferred * (1.0 - tariff)
            if received > 0:
                dst_pool[variety] = dst_pool.get(variety, 0.0) + received

    # ── Welfare ───────────────────────────────────────────────────

    def _utility(self, bundle) -> float:
        """
        Cobb-Douglas across goods with equal weights.
        Phase 1-2: bundle is {good: scalar_qty}. U = prod(c_g)^(1/J).
        Phase 3+:  bundle is {good: {variety: qty}}. CES nest within each
                   good aggregates varieties, then Cobb-Douglas across goods.
        """
        if not bundle:
            return 0.0
        # Detect variety-bundle (Phase 3+) vs scalar (Phase 1-2)
        sample = next(iter(bundle.values()))
        if isinstance(sample, dict):
            return self._utility_with_varieties(bundle)
        # Scalar (legacy) path
        J = len(self.goods)
        u = 1.0
        for good in self.goods:
            c = bundle.get(good, 0.0)
            if c > 0:
                u *= c ** (1.0 / J)
            else:
                return 0.0
        return u

    def _utility_with_varieties(self, bundle: dict) -> float:
        """CES variety nest inside Cobb-Douglas across goods."""
        J = len(self.goods)
        rho = self.variety_rho
        u = 1.0
        for good in self.goods:
            varieties = bundle.get(good, {})
            if not varieties:
                return 0.0
            ces_sum = sum(
                (qty ** rho) for qty in varieties.values() if qty > 0
            )
            if ces_sum <= 0:
                return 0.0
            c_good = ces_sum ** (1.0 / rho)
            u *= c_good ** (1.0 / J)
        return u

    # ── Factor prices (Phase 2) ───────────────────────────────────

    def _shadow_prices(self, consumption):
        """
        Implicit home price of each good, in REAL terms.

        Barter has no market prices, but Cobb-Douglas utility gives each good a
        marginal utility U / (J * c_j) -- a good the country consumes little of
        is dear at home. Normalising so the Cobb-Douglas price index
        prod(p_j)^(1/J) equals 1 gives p_j = U / c_j, so a factor return valued
        at these prices is a return in consumption bundles: a real return.

        Why real rather than nominal: an earlier version scaled prices so the
        bundle was worth its world-price value. Nominal returns then swell and
        shrink with the gains from trade, which swamped the distributional
        signal -- a capital-abundant country could show its return to capital
        FALLING when trade opened. Stolper-Samuelson is a claim about real
        returns, and in real terms the abundant factor rises and the scarce
        factor falls in absolute value, as the theorem says.

        Trade changes consumption, so trade changes these prices -- which is
        the channel Stolper-Samuelson runs through.
        """
        goods = self.goods
        J = len(goods)
        cons = {g: max(consumption.get(g, 0.0), 0.0) for g in goods}
        if any(cons[g] <= 1e-9 for g in goods):
            U = 0.0
        else:
            U = float(np.prod([cons[g] for g in goods])) ** (1.0 / J)
        if U <= 1e-9:
            # A zero in the bundle zeroes Cobb-Douglas utility. Price the missing
            # good at the cap and the rest at the index, rather than divide by 0.
            return {g: (SHADOW_PRICE_CAP if cons[g] <= 1e-9 else 1.0)
                    for g in goods}
        return {g: min(U / cons[g], SHADOW_PRICE_CAP) for g in goods}

    def _compute_factor_prices(self, country_name, decision, production,
                               consumption):
        """
        Factor returns as VALUE marginal products: each sector's marginal
        product of labor (capital), valued at the good's implicit home price,
        averaged across sectors by the allocation.

        Physical marginal products alone (alpha * Y / L) depend only on how a
        country allocates its factors, so trade could never move them -- and
        averaging cloth-units with machinery-units is not meaningful. Valuing
        them at home prices fixes both: the units are common, and opening trade
        raises the price of the export good and with it the return to the
        factor that good uses intensively.
        """
        config = self.countries[country_name]
        prices = self._shadow_prices(consumption)
        wages = {}
        capital_returns = {}

        for good in self.goods:
            L = decision["production"]["labor"].get(good, 0)
            K = decision["production"]["capital"].get(good, 0)
            q = production[good]
            tech = config["tech"][good]

            if L > 0 and q > 0:
                wages[good] = prices[good] * tech["labor_share"] * q / L
            if K > 0 and q > 0:
                capital_returns[good] = (prices[good] * tech["capital_share"]
                                         * q / K)

        # Average factor prices across sectors (weighted by allocation)
        total_L = sum(
            decision["production"]["labor"].get(g, 0) for g in self.goods
        )
        total_K = sum(
            decision["production"]["capital"].get(g, 0) for g in self.goods
        )
        avg_wage = (
            sum(
                wages.get(g, 0) * decision["production"]["labor"].get(g, 0)
                for g in self.goods
            ) / total_L if total_L > 0 else 0
        )
        avg_return = (
            sum(
                capital_returns.get(g, 0)
                * decision["production"]["capital"].get(g, 0)
                for g in self.goods
            ) / total_K if total_K > 0 else 0
        )

        return {
            "wages_by_sector": wages,
            "capital_returns_by_sector": capital_returns,
            "avg_wage": avg_wage,
            "avg_capital_return": avg_return,
            "home_prices": prices,
        }

    # ── Validation ────────────────────────────────────────────────

    def _validate_decisions(self, decisions):
        errors = []
        for name, config in self.countries.items():
            if name not in decisions:
                errors.append(f"Missing decisions for {name}")
                continue

            dec = decisions[name]

            if self.phase == 1:
                total_labor = sum(dec["production"].get(g, 0) for g in self.goods)
                if abs(total_labor - config["labor"]) > 0.5:
                    errors.append(
                        f"{name}: labor allocation ({total_labor}) "
                        f"!= endowment ({config['labor']})"
                    )
                for g in self.goods:
                    if dec["production"].get(g, 0) < 0:
                        errors.append(f"{name}: negative labor in {g}")
            else:
                total_L = sum(
                    dec["production"]["labor"].get(g, 0) for g in self.goods
                )
                total_K = sum(
                    dec["production"]["capital"].get(g, 0) for g in self.goods
                )
                if abs(total_L - config["labor"]) > 0.5:
                    errors.append(
                        f"{name}: labor allocation ({total_L}) "
                        f"!= endowment ({config['labor']})"
                    )
                if abs(total_K - config["capital"]) > 0.5:
                    errors.append(
                        f"{name}: capital allocation ({total_K}) "
                        f"!= endowment ({config['capital']})"
                    )
                for g in self.goods:
                    if dec["production"]["labor"].get(g, 0) < 0:
                        errors.append(f"{name}: negative labor in {g}")
                    if dec["production"]["capital"].get(g, 0) < 0:
                        errors.append(f"{name}: negative capital in {g}")

            # Validate compensation (a share of consumption capacity)
            comp = dec.get("compensation", 0.0)
            try:
                comp = float(comp)
            except (TypeError, ValueError):
                errors.append(f"{name}: compensation {comp!r} is not a number")
                comp = 0.0
            if not (0 <= comp <= COMPENSATION_MAX_SHARE + 1e-9):
                errors.append(
                    f"{name}: compensation {comp:.2f} outside "
                    f"0-{COMPENSATION_MAX_SHARE:.2f} (a share of consumption; "
                    f"0.10 and 10 both mean 10%)"
                )

            # MNC tax (Phase 3+): a share of foreign firms' revenue
            if dec.get("mnc_tax") is not None:
                try:
                    tax = float(dec["mnc_tax"])
                except (TypeError, ValueError):
                    errors.append(f"{name}: MNC tax {dec['mnc_tax']!r} is not a number")
                else:
                    if self.phase < 3:
                        errors.append(f"{name}: an MNC tax needs firms (Phase 3+)")
                    elif not (MNC_TAX_MIN - 1e-9 <= tax <= MNC_TAX_MAX + 1e-9):
                        errors.append(
                            f"{name}: MNC tax {tax:.2f} outside "
                            f"{MNC_TAX_MIN:.2f}-{MNC_TAX_MAX:.2f} (a share of "
                            f"revenue; 0.10 and 10 both mean 10%)"
                        )

            # Validate tariff rates
            for partner, goods_tariffs in dec.get("tariffs", {}).items():
                for good, rate in goods_tariffs.items():
                    if not (0 <= rate <= 1.0):
                        errors.append(
                            f"{name}: tariff on {good} from {partner} "
                            f"= {rate} (must be 0-1)"
                        )
        return errors

    def _validate_flows(self, trades, side_payments):
        """
        Trades must name real countries and goods; trades and side payments
        must move 0 or more. A negative amount would run the deal backwards and
        make goods from nothing, and an unknown name would stop the round
        half-played, so both are refused before anything changes. (A side
        payment naming an unknown country is logged as FAILED instead, and a
        self-trade too: neither one touches the books.)
        """
        errors = []
        for t in trades or []:
            try:
                exporter, importer, good_out, qty_out, good_in, qty_in = t
            except (TypeError, ValueError):
                errors.append(f"Trade {t!r}: needs (exporter, importer, good_out, "
                              f"qty_out, good_in, qty_in)")
                continue
            errors += [f"Trade {t!r}: unknown country {c!r}"
                       for c in (exporter, importer) if c not in self.countries]
            errors += [f"Trade {t!r}: unknown good {g!r}"
                       for g in (good_out, good_in) if g not in self.goods]
            if not all(isinstance(q, numbers.Real) and q >= 0 for q in (qty_out, qty_in)):
                errors.append(f"Trade {t!r}: amounts must be 0 or more")
        for sp in side_payments or []:
            try:
                donor, recipient, good, qty = sp
            except (TypeError, ValueError):
                errors.append(f"Side payment {sp!r}: needs (donor, recipient, good, qty)")
                continue
            if not (isinstance(qty, numbers.Real) and qty >= 0):
                errors.append(f"Side payment {sp!r}: the amount must be 0 or more")
        return errors

    def _validate_firm_decisions(self, firm_decisions):
        """Phase 3+ firm decisions: scale in [0, max_scale], relocate_to valid."""
        errors = []
        for fid in self.firms:
            if fid not in firm_decisions:
                errors.append(f"Missing firm decision for {fid}")
                continue
            dec = firm_decisions[fid]
            fcfg = self.firm_config[fid]
            scale = dec.get("scale", 0)
            if not (0 <= scale <= fcfg["max_scale"] + 0.01):
                errors.append(
                    f"{fid}: scale {scale} outside [0, {fcfg['max_scale']}]"
                )
            relocate_to = dec.get("relocate_to")
            if relocate_to is not None and relocate_to not in self.countries:
                errors.append(
                    f"{fid}: relocate_to '{relocate_to}' is not a country"
                )
            elif relocate_to in self.firms[fid].get("owners", []):
                errors.append(
                    f"{fid}: can't relocate to {relocate_to} -- that is its "
                    f"owner's home country (no re-shoring)"
                )
        return errors

    # ── Phase transition ──────────────────────────────────────────

    def _upgrade_done(self, phase):
        """
        True once a round at `phase` or later is in history: the upgrade has
        happened and been played, so re-running its notebook cell (as a
        run-from-the-top after resume() does) must not reset anything.
        """
        if any(r.get("phase", 0) >= phase for r in self.history):
            print(f"  Phase {phase} is already in play (round {self.round_num}, "
                  f"Phase {self.phase}) -- skipping this upgrade so nothing "
                  f"is reset.")
            return True
        return False

    def upgrade_to_phase2(self, new_countries: dict, new_goods: list):
        """
        Transition from Phase 1 to Phase 2 mid-simulation.
        Keeps history intact; future rounds use new parameters.
        A no-op once a Phase 2 round has been played.
        """
        if self._upgrade_done(2):
            return
        # Approval is political history -- it survives the model change.
        carried = {n: (c.get("approval", APPROVAL_START),
                       c.get("low_approval_rounds", 0))
                   for n, c in self.countries.items()}
        self.countries = deepcopy(new_countries)
        for n, cfg in self.countries.items():
            cfg["approval"], cfg["low_approval_rounds"] = carried.get(
                n, (APPROVAL_START, 0))
        self.goods = list(new_goods)
        self.phase = 2
        print(f"{'':=<55}")
        print(f"  Upgraded to Phase 2: Heckscher-Ohlin")
        print(f"{'':=<55}")
        print(f"  Goods: {', '.join(self.goods)}")
        print(f"  Countries now have labor + capital endowments.")
        print(f"  Factor prices (wages, returns to capital) tracked.\n")

    def upgrade_to_phase3(self, firms_config: dict = None):
        """
        Transition to Phase 3: introduce MNCs with differentiated varieties.

        Country endowments and tech carry over from Phase 2. Adds:
          - Firms with industry, variety, host country, productivity.
          - CES variety preference inside each industry.
          - Per-firm profit accounting in numeraire welfare units.

        firms_config defaults to PHASE3_FIRMS. Pass a subset (e.g., F1-F10)
        to match class enrollment. A no-op once a Phase 3 round has been
        played; before that, re-running it rebuilds the roster.
        """
        if self._upgrade_done(3):
            return
        if firms_config is None:
            firms_config = PHASE3_FIRMS

        # Every firm must sit in a country that is actually in this game.
        # Without this check an off-map host sails through here and then
        # dies with a bare KeyError mid-round, in front of the class.
        off_map = {fid: cfg["default_host"]
                   for fid, cfg in firms_config.items()
                   if cfg["default_host"] not in self.countries}
        if off_map:
            listing = "\n".join(f"    {fid} -> {host}"
                                for fid, host in sorted(off_map.items()))
            raise ValueError(
                f"{len(off_map)} firm(s) are hosted in countries that are not "
                f"in this game:\n{listing}\n"
                f"  Countries in play: {sorted(self.countries)}\n"
                "  Build a roster that matches your country set:\n"
                "    from engine import build_firm_roster\n"
                f"    firms = build_firm_roster({sorted(self.countries)}, "
                "n_firms=<one per student>)\n"
                "    sim.upgrade_to_phase3(firms)"
            )

        self.firm_config = deepcopy(firms_config)
        # Varieties start here, so they take today's love-of-variety setting
        # (a snapshot saved before Phase 3 may carry an older one).
        self.variety_rho = VARIETY_RHO
        self.firms = {
            fid: {"host": cfg["default_host"], "cumulative_profit": 0.0}
            for fid, cfg in firms_config.items()
        }
        self.phase = 3
        print(f"{'':=<55}")
        print(f"  Upgraded to Phase 3: MNCs and Varieties")
        print(f"{'':=<55}")
        print(f"  Firms: {len(self.firms)} MNCs across {len(self.countries)} countries")
        print(f"  Variety preference: CES with rho={self.variety_rho}")
        print(f"  World reference prices: {self.world_prices}\n")

    def upgrade_to_phase5(self):
        """
        Transition to Phase 5: money, exchange rates, and the trilemma.

        Requires award_reserve_currency() to have been run (the winner's
        currency becomes the default invoicing unit). Each country gets a
        currency and default monetary policy (float, open capital, 0% money
        growth -- i.e. following the anchor). Firms and country endowments
        carry over from Phase 4. A no-op once a Phase 5 round has been played.
        """
        if self._upgrade_done(5):
            return
        if self.reserve_currency_holder is None:
            raise ValueError(
                "Run award_reserve_currency() before upgrade_to_phase5(): "
                "the reserve currency holder is needed for FX defaults."
            )
        for c in self.countries:
            cfg = self.countries[c]
            cfg.setdefault("currency", f"{c} peso")
            cfg["fx_regime"] = "float"            # peg | float
            cfg["capital_controls"] = False        # open capital by default
            cfg["independent_monetary"] = False    # = printing; derived each round
            cfg["money_supply_growth"] = 0.0
            cfg["stress"] = 0
            cfg["depreciation_factor"] = 1.0
            cfg["union_id"] = None
            cfg["warning_active"] = False
        self.monetary_unions = {}
        self.phase = 5
        print(f"{'':=<55}")
        print(f"  Upgraded to Phase 5: Money & FX (the Trilemma)")
        print(f"{'':=<55}")
        print(f"  Reserve currency: {self._currency_of(self.reserve_currency_holder)} "
              f"({self.reserve_currency_holder})")
        # Projected as the phase opens: what the choices are, not what breaks
        # them -- students find the trilemma's limits by playing.
        print(f"  Money-growth choices: "
              f"{[f'{g:.0%}' for g in PHASE5_MONEY_GROWTH_CHOICES]}\n")

    def upgrade_to_phase6(self):
        """
        Transition to Phase 6: sovereign debt. Money/FX stays live.

        Each country gets a rolling debt stock (in reserve-currency numeraire),
        a borrowing-ban clock, and a default counter. Borrowing lifts welfare
        now; interest + repayment lower it later. Because debt is denominated
        in the reserve currency, a weak local currency makes servicing more
        painful (original sin). A no-op once a Phase 6 round has been played.
        """
        if self._upgrade_done(6):
            return
        if self.reserve_currency_holder is None:
            raise ValueError(
                "Run award_reserve_currency() before upgrade_to_phase6()."
            )
        sample = next(iter(self.countries))
        if "depreciation_factor" not in self.countries[sample]:
            raise ValueError(
                "Run upgrade_to_phase5() before upgrade_to_phase6(): "
                "sovereign debt builds on the monetary layer."
            )
        for c in self.countries:
            self.countries[c]["debt_stock"] = 0.0
            self.countries[c]["projects"] = 0.0
            self.countries[c]["borrow_ban_until"] = 0
            self.countries[c]["defaults"] = 0
            self.countries[c]["imf_austerity_until"] = 0
        self.phase = 6
        print(f"{'':=<55}")
        print(f"  Upgraded to Phase 6: Sovereign Debt")
        print(f"{'':=<55}")
        print(f"  Debt is denominated in the reserve currency "
              f"({self._currency_of(self.reserve_currency_holder)}).")
        print(f"  Rate = {DEBT_BASE_RATE:.0%} + {DEBT_RISK_PREMIUM:.0%} x "
              f"(debt / consumption capacity).")
        print(f"  Borrow to spend now, or borrow to invest: a project pays "
              f"{PROJECT_RETURN:.0%} of its cost")
        print(f"  every round from the next one, in your own money. Service + "
              f"repay later.")
        print(f"  A currency that falls against the reserve makes the debt more "
              f"painful (original sin).")
        print(f"  Default wipes the stock but bans borrowing for "
              f"{DEBT_DEFAULT_BAN_ROUNDS} rounds + adds trade friction.\n")

    def upgrade_to_phase7(self):
        """
        Transition to Phase 7: institutions, power, and the capstone.

        Requires Phase 6 (sovereign debt) — money, FX, and debt all stay live.
        Adds:
          - WTO membership + bound tariffs + a rules-based friction dividend
          - A hegemon (= current reserve currency holder) that each round
            provides or withholds a global public good
          - Goods-based side payments
          - Challenges that can transfer hegemony (and the reserve currency
            with it), decided by challenge_rule
          - An always-on IMF that bails out distressed debtors with strings

        A no-op once a Phase 7 round has been played.
        """
        if self._upgrade_done(7):
            return
        if self.reserve_currency_holder is None:
            raise ValueError(
                "Run award_reserve_currency() before upgrade_to_phase7()."
            )
        if self.phase < 6:
            raise ValueError(
                "Run upgrade_to_phase6() (sovereign debt) before "
                "upgrade_to_phase7(): institutions build on the debt layer."
            )
        self.hegemon = self.reserve_currency_holder
        self.hegemon_provides = True
        for c in self.countries:
            self.countries[c]["wto_member"] = False
            self.countries[c]["bound_tariffs"] = {}
            self.countries[c]["defections"] = 0
        self.phase = 7
        print(f"{'':=<55}")
        print(f"  Upgraded to Phase 7: Institutions & Power")
        print(f"{'':=<55}")
        print(f"  Hegemon: {self.hegemon} (also the reserve currency holder)")
        print(f"  WTO dividend: {WTO_DIVIDEND:.0%} friction cut between "
              f"non-defecting members")
        print(f"  Hegemon provides -> pays {HEGEMON_PROVISION_COST:.0%} of the "
              f"average country's welfare, friction stays normal")
        print(f"  Hegemon withholds -> global friction +"
              f"{HEGEMON_WITHHOLD_PENALTY:.0%}")
        print(f"  Hegemony transfers if {self._challenge_rule_text()}.")
        print(f"  IMF stands ready to bail out distressed debtors "
              f"(with conditionality).\n")

    # ── End-of-Phase-4 ceremonies ─────────────────────────────────

    def gains_shown(self, res_c):
        """
        The gains figure to show for one country's round: the one this game's
        reserve race counts. Under "best_mix", the gain over the country's best
        mix with no trade; otherwise the gain over what it produced.
        """
        if self.reserve_rule == "best_mix" and "gains_vs_best_pct" in res_c:
            return res_c["gains_vs_best_pct"]
        return res_c.get("gains_from_trade_pct", 0.0)

    def award_reserve_currency(self, rule: str = None):
        """
        Rank countries by their average gains from trade (%) across all
        completed rounds, with cumulative welfare as the tiebreaker, and set
        self.reserve_currency_holder to the top country.

        rule : None uses the game's own (self.reserve_rule), or name one:
          "best_mix"   each round's gain over the country's best mix with no
                       trade (best_autarky), weighted by the square root of
                       its size (that best welfare relative to the average
                       country's). Neither specialising hard nor being small
                       decides it. Needs rounds that recorded the best mix.
          "half_size"  the gain over what the country produced, weighted by
                       the square root of its no-trade welfare's size.
          "gains"      the plain average gain over what the country produced,
                       which favours small, specialised economies.

        Call at the end of Phase 4. The winner becomes the Phase 5 reserve
        currency holder and the Phase 7 hegemon -- contested on how well each
        country used trade, not handed to the biggest.

        Returns the full ranking list (best first).
        """
        rule = self.reserve_rule if rule is None else rule
        if rule not in RESERVE_CURRENCY_RULES:
            raise ValueError(f"rule must be one of {RESERVE_CURRENCY_RULES}, "
                             f"not {rule!r}")
        if not self.history:
            print("No rounds played; cannot award reserve currency.")
            return []
        if rule == "best_mix":
            missing = sorted({h.get("round") for h in self.history
                              for n in self.countries if n in h["results"]
                              and "gains_vs_best_pct" not in h["results"][n]})
            if missing:
                raise ValueError(
                    f"Round(s) {missing} were played before each country's best "
                    f"mix was recorded, so this game can't use 'best_mix'. "
                    f"Award it with rule='gains' or rule='half_size'.")
        gain_key = "gains_vs_best_pct" if rule == "best_mix" else "gains_from_trade_pct"
        size_key = "best_autarky_welfare" if rule == "best_mix" else "no_trade_welfare"
        cum_welfare = {n: 0.0 for n in self.countries}
        sum_gains = {n: 0.0 for n in self.countries}
        rounds_played = {n: 0 for n in self.countries}
        for h in self.history:
            res = h["results"]
            here = [n for n in self.countries if n in res]
            sizes = {n: max(float(res[n].get(size_key, 0.0) or 0.0), 0.0)
                     for n in here}
            mean_size = (sum(sizes.values()) / len(here)) if here else 0.0
            for n in here:
                cum_welfare[n] += res[n]["welfare"]
                gain = res[n].get(gain_key, 0.0)
                # Making none of a good reads as an infinite gain over what you
                # made: that round counts as 0, and can't win the race alone.
                if gain == float("inf"):
                    gain = 0.0
                if rule in ("best_mix", "half_size"):
                    size = (sizes[n] / mean_size) if mean_size > 0 else 1.0
                    gain = gain * math.sqrt(size) if size > 0 else 0.0
                sum_gains[n] += gain
                rounds_played[n] += 1
        avg_gains = {
            n: (sum_gains[n] / rounds_played[n]) if rounds_played[n] else 0.0
            for n in self.countries
        }
        # Rank descending by (avg gains-from-trade %, cumulative-welfare tiebreak)
        ranking = sorted(
            self.countries.keys(),
            key=lambda n: (avg_gains[n], cum_welfare[n]),
            reverse=True,
        )
        self.reserve_currency_holder = ranking[0]
        if self.phase >= 7:
            self.hegemon = ranking[0]       # one prize: they never come apart
        print(f"\n{'':=<65}")
        print(f"  RESERVE CURRENCY AWARDED")
        print(f"{'':=<65}")
        if rule == "best_mix":
            print("  Average gains over each country's best mix with no trade, each")
            print("  round weighted by the square root of the country's size "
                  "(cumulative welfare breaks ties):\n")
        elif rule == "half_size":
            print("  Average gains from trade across all rounds, each round weighted")
            print("  by the square root of the country's size "
                  "(cumulative welfare breaks ties):\n")
        else:
            print(f"  Average gains from trade across all rounds "
                  f"(cumulative welfare breaks ties):\n")
        print(f"  {'Rank':5s}{'Country':14s}{'Avg gains':>12s}{'Cum. welf.':>12s}")
        print(f"  {'-'*43}")
        for i, n in enumerate(ranking, 1):
            mark = "*" if i == 1 else " "
            print(
                f"  {mark} {i:<3d}{n:14s}"
                f"{avg_gains[n]:10.1f}% {cum_welfare[n]:12.1f}"
            )
        print(
            f"\n  ** {self.reserve_currency_holder} ** is the reserve "
            f"currency holder."
        )
        print(
            f"  Their currency becomes the default invoicing unit in "
            f"Phase 5,"
        )
        print(f"  and they enter Phase 7 as the hegemon.\n")
        return ranking

    def print_firm_rankings(self):
        """Cumulative-profit leaderboard for MNC owners. Projectable."""
        if not self.firms:
            print("No firms loaded.")
            return
        ranked = sorted(
            self.firms.items(),
            key=lambda kv: kv[1]["cumulative_profit"],
            reverse=True,
        )
        print(f"\n{'':=<65}")
        print(f"  MNC PROFIT RANKINGS")
        print(f"{'':=<65}")
        print(
            f"  {'Rank':6s}{'ID':5s}{'Variety':10s}"
            f"{'Host':10s}{'Industry':11s}{'Cum.Profit':>12s}"
        )
        print(f"  {'-'*58}")
        for i, (fid, fstate) in enumerate(ranked, 1):
            cfg = self.firm_config[fid]
            print(
                f"  {i:<6d}{fid:5s}{cfg['variety']:10s}"
                f"{fstate['host']:10s}{cfg['industry']:11s}"
                f"{fstate['cumulative_profit']:12.2f}"
            )
        print()

    def print_monetary_dashboard(self):
        """
        Projectable snapshot of current monetary state (Phase 5+): each
        country's regime, the trilemma triple, stress level, and FX index
        (depreciation factor; 1.00 = par, lower = weaker currency).
        """
        if self.phase < 5:
            print("Monetary dashboard available in Phase 5+.")
            return
        print(f"\n{'':=<72}")
        print(f"  MONETARY DASHBOARD")
        print(f"{'':=<72}")
        rc = self.reserve_currency_holder
        print(f"  Reserve currency: {self._currency_of(rc)} ({rc})\n")
        print(
            f"  {'Country':12s}{'Currency':16s}{'Regime':>8s}"
            f"{'Capital':>9s}{'Money':>7s}{'Stress':>8s}{'FXindex':>9s}"
        )
        print(f"  {'-'*68}")
        for c in self.countries:
            m = self._mon(c)
            cap = "controls" if m.get("capital_controls") else "open"
            mon = f"{m.get('money_supply_growth', 0):.0%}"
            union = self.countries[c].get("union_id")
            cur = m.get("currency", self.countries[c].get("currency", "?"))
            tag = f" [{union}]" if union and union != cur else ""
            print(
                f"  {c:12s}{(cur + tag):16s}{m.get('fx_regime','?'):>8s}"
                f"{cap:>9s}{mon:>7s}{m.get('stress', 0):8d}"
                f"{m.get('depreciation_factor', 1.0):9.2f}"
            )
        if self.monetary_unions:
            print(f"\n  Monetary unions:")
            for name, u in self.monetary_unions.items():
                print(f"    {name}: {', '.join(u['members'])}")
        # Projected to the class: show the state, never the rule that breaks it.
        print()

    # ── Instructor shock injection ────────────────────────────────

    def inject_shock(self, description: str, changes: dict):
        """
        Modify country parameters between rounds.

        Examples:
            sim.inject_shock("Oil crisis hits Llano", {
                "Llano": {"productivity": {"wine": 1.5}}  # Phase 1
            })
            sim.inject_shock("Capital flight from Trinity", {
                "Trinity": {"capital": 150}  # Phase 2
            })
        """
        self._log_shock(description)
        print(f"\n{'':=<55}")
        print(f"  SHOCK: {description}")
        print(f"{'':=<55}")
        for country, params in changes.items():
            for key, value in params.items():
                if isinstance(value, dict):
                    if key not in self.countries[country]:
                        self.countries[country][key] = {}
                    for subkey, subval in value.items():
                        old = self.countries[country][key].get(subkey, "(unset)")
                        self.countries[country][key][subkey] = subval
                        print(f"  {country}: {key}.{subkey}: {old} -> {subval}")
                else:
                    old = self.countries[country].get(key, "(unset)")
                    self.countries[country][key] = value
                    print(f"  {country}: {key}: {old} -> {value}")
        print()

    def inject_productivity_surge(self, country: str, industry: str,
                                  multiplier: float, description: str = None):
        """
        Multiply a country's TFP in a given industry. Phase 2+ only.

        Pedagogically neutral — frame as a tech leap, an automation
        breakthrough, ML adoption, foreign-cost collapse, or whatever
        fits the lecture. The welfare and distributional effects are the
        same regardless of framing.
        """
        if "tech" not in self.countries[country]:
            raise ValueError(
                f"{country} has no 'tech' field; productivity surge requires "
                f"Phase 2+ country config."
            )
        current = self.countries[country]["tech"][industry]
        new_tfp = current["tfp"] * multiplier
        if description is None:
            description = (
                f"Productivity surge: {country} {industry} TFP "
                f"{current['tfp']:.2f} -> {new_tfp:.2f} ({multiplier}x)"
            )
        self.inject_shock(description, {
            country: {"tech": {industry: {
                "tfp": new_tfp,
                "labor_share": current["labor_share"],
                "capital_share": current["capital_share"],
            }}}
        })

    def inject_populist_backlash(self, country: str, description: str = None,
                                 tariff_floor: float = 0.20,
                                 mnc_tax_rate: float = 0.10,
                                 rounds: int = POPULIST_ROUNDS):
        """
        Phase 4+ political shock: a country swings populist.

        Effects, for the next `rounds` rounds (default POPULIST_ROUNDS):
          - tariff_floor: minimum tariff on ALL imports into this country
          - mnc_tax_rate: the lowest MNC tax the country may charge once
                          firms arrive (its own choice can be higher). What
                          it collects counts toward its welfare.

        After the last of those rounds the populist government steps down and
        both lift by themselves. rounds=None keeps them until you reverse them
        with an inject_shock setting both to 0.
        """
        if rounds is not None and rounds < 1:
            raise ValueError("rounds must be at least 1, or None to keep the "
                             "populist government until you lift it")
        if description is None:
            term = "" if rounds is None else f" for {_rounds(rounds)}"
            description = (
                f"Populist backlash in {country}: "
                f"{tariff_floor:.0%} tariff floor + "
                f"{mnc_tax_rate:.0%} MNC tax{term}"
            )
        self.inject_shock(description, {
            country: {
                "tariff_floor": tariff_floor,
                "mnc_tax_rate": mnc_tax_rate,
            }
        })
        if rounds is None:
            self.countries[country].pop("populist_rounds_left", None)
        else:
            self.countries[country]["populist_rounds_left"] = int(rounds)

    # ── Monetary instructor moves & unions (Phase 5+) ─────────────

    def inject_monetary_shock(self, country: str,
                              money_supply_growth: float,
                              description: str = None):
        """
        Force a country's (or its union's) money-supply growth rate. Used for
        the Round-18 'one country prints' event. Value must be one of
        PHASE5_MONEY_GROWTH_CHOICES. Takes effect the next time run_round
        applies monetary decisions, unless that country's next decision names
        a rate of its own: a decision file or workbook that picks a money
        growth overrides this.
        """
        if money_supply_growth not in PHASE5_MONEY_GROWTH_CHOICES:
            raise ValueError(
                f"money_supply_growth must be one of "
                f"{PHASE5_MONEY_GROWTH_CHOICES}"
            )
        state = self._mon(country)
        old = state.get("money_supply_growth", 0.0)
        state["money_supply_growth"] = money_supply_growth
        state["independent_monetary"] = True  # printing requires sovereignty
        if description is None:
            description = (
                f"Monetary shock: {country} money growth "
                f"{old:.0%} -> {money_supply_growth:.0%}"
            )
        self._log_shock(description)
        print(f"\n{'':=<55}")
        print(f"  SHOCK: {description}")
        print(f"{'':=<55}\n")

    def inject_speculative_attack(self, country: str, description: str = None):
        """
        Manually fire a full currency crisis on a country (or its union),
        regardless of accumulated stress. Safety valve when class pacing
        outruns the stress accumulator and you want the lesson NOW.
        """
        state = self._mon(country)
        state["depreciation_factor"] *= CRISIS_DEVALUATION
        state["stress"] = 0
        state["warning_active"] = False
        state["_forced_attack"] = True  # consumed by next run_round
        if description is None:
            description = (
                f"Speculative attack on {country}: currency devalues "
                f"{1 - CRISIS_DEVALUATION:.0%}"
            )
        self._log_shock(description)
        print(f"\n{'':=<55}")
        print(f"  SHOCK: {description}")
        print(f"{'':=<55}\n")

    def inject_capital_flight(self, country: str, severity: float = 0.5,
                              description: str = None):
        """
        Sudden capital outflow. `severity` is the multiplier applied to the
        currency: 0.5 halves it, 0.7 costs 30% of its value. Models a
        balance-of-payments shock (the Phase 6 debt crisis). Capital controls do not stop
        it here, but in the debrief discuss whether they should have.
        """
        if not (0 < severity < 1):
            raise ValueError("severity must be in (0, 1)")
        state = self._mon(country)
        state["depreciation_factor"] *= severity
        if description is None:
            description = (
                f"Capital flight from {country}: currency loses "
                f"{1 - severity:.0%} of its value"
            )
        self._log_shock(description)
        print(f"\n{'':=<55}")
        print(f"  SHOCK: {description}")
        print(f"{'':=<55}\n")

    # ── Endogenous crisis targeting ───────────────────────────────
    #
    # Which country gets hit is decided by the countries' OWN policy choices,
    # not by the instructor. Both scores break down into named components and
    # print as a table, so you can project exactly why a country was targeted.
    # That transparency is the point: the selection IS the lesson, and nobody
    # can claim you picked a favourite.

    def _rank(self, rows):
        """Sort scored rows deterministically: score, then weakest currency,
        then the larger secondary exposure, then name. Never depends on dict
        ordering, so the same decisions always produce the same target.

        Also records whether there is a clear target. If the top two tie on
        everything but their names -- or nobody has any exposure at all --
        there is no weakest link, and naming one alphabetically would look
        like the instructor's pick. The triggers then stand down."""
        rows.sort(key=lambda r: (-r[1], r[3], -r[4], r[0]))
        same = (len(rows) > 1
                and abs(rows[0][1] - rows[1][1]) < 1e-9
                and abs(rows[0][3] - rows[1][3]) < 1e-9
                and abs(rows[0][4] - rows[1][4]) < 1e-9)
        self._no_clear_target = same or rows[0][1] <= 1e-9
        return [(n, s, p) for n, s, p, _dep, _sec in rows]

    def fx_vulnerability(self):
        """
        Rank countries by exposure to a currency attack, using only their own
        monetary choices. Returns [(country, score, {component: points})],
        most exposed first.
        """
        if self.phase < 5:
            raise ValueError(
                "FX vulnerability needs the monetary layer (Phase 5+)."
            )
        rows = []
        for name in self.countries:
            m = self._mon(name)
            dep = m.get("depreciation_factor", 1.0)
            growth = m.get("money_supply_growth", 0.0)
            overreach = self._overreach(m)
            pegged_open = (self._regime(m.get("fx_regime")) == "peg"
                           and not m.get("capital_controls", False))
            parts = {
                "trilemma overreach": 3.0 if overreach else 0.0,
                "accumulated stress": 2.0 * m.get("stress", 0),
                "post-warning jitters": 1.0 if m.get("warning_active") else 0.0,
                # A float has no promise to break; an open peg is a target.
                "peg to defend": 1.0 if pegged_open else 0.0,
                "loose money": 10.0 * growth,
                "open capital account": 0.0 if m.get("capital_controls") else 1.0,
                "already-weak currency": 2.0 * max(0.0, 1.0 - dep),
            }
            rows.append((name, sum(parts.values()), parts, dep, growth))
        return self._rank(rows)

    def debt_vulnerability(self):
        """
        Rank countries by exposure to a balance-of-payments / debt shock,
        using only their own borrowing and monetary choices.
        """
        if self.phase < 6:
            raise ValueError(
                "Debt vulnerability needs the debt layer (Phase 6+)."
            )
        rows = []
        for name in self.countries:
            cfg = self.countries[name]
            m = self._mon(name)
            dep = m.get("depreciation_factor", 1.0)
            stock = cfg.get("debt_stock", 0.0)
            capacity = 1e-9
            if self.history:
                res = self.history[-1]["results"].get(name)
                if res:
                    capacity = max(
                        sum(res["consumption"].get(g, 0.0) * self.world_prices[g]
                            for g in self.goods),
                        1e-9,
                    )
            parts = {
                "leverage (debt/consumption)": 4.0 * (stock / capacity),
                # weak against the reserve currency the debt is owed in
                "original sin (weak currency)": 2.0 * max(0.0, 1.0 - self._fx_vs_reserve(name)),
                "open capital account": 0.0 if m.get("capital_controls") else 1.0,
                "post-default ban": 1.0 if self._is_debt_banned(name) else 0.0,
            }
            rows.append((name, sum(parts.values()), parts, dep, stock))
        return self._rank(rows)

    # Short headers for the projected table; the scored dicts keep full names.
    SHORT_LABELS = {
        "trilemma overreach": "trilemma",
        "accumulated stress": "stress",
        "post-warning jitters": "warned",
        "peg to defend": "open peg",
        "loose money": "loose money",
        "open capital account": "open capital",
        "already-weak currency": "weak FX",
        "leverage (debt/consumption)": "leverage",
        "original sin (weak currency)": "original sin",
        "post-default ban": "default ban",
    }

    def print_vulnerability(self, kind: str = "fx"):
        """Projectable exposure table. kind: 'fx' (Phase 5+) or 'debt' (6+)."""
        if kind not in ("fx", "debt"):
            raise ValueError("kind must be 'fx' or 'debt'")
        ranked = (self.fx_vulnerability() if kind == "fx"
                  else self.debt_vulnerability())
        title = ("CURRENCY-ATTACK EXPOSURE" if kind == "fx"
                 else "DEBT / BALANCE-OF-PAYMENTS EXPOSURE")
        components = list(ranked[0][2].keys())
        col = 14
        width = 12 + 7 + 2 + col * len(components)
        print(f"\n{'':=<{width}}")
        print(f"  {title}  --  scored from each country's own choices")
        print(f"{'':=<{width}}")
        print(f"  {'Country':10s}{'Score':>7s}  " +
              "".join(f"{self.SHORT_LABELS.get(c, c)[:col-1]:>{col}s}"
                      for c in components))
        print(f"  {'-'*(width - 2)}")
        clear = not self._no_clear_target
        for name, score, parts in ranked:
            mark = "*" if clear and name == ranked[0][0] else " "
            print(f"{mark} {name:10s}{score:7.2f}  " +
                  "".join(f"{parts[c]:{col}.2f}" for c in components))
        if clear:
            print(f"\n  Most exposed: {ranked[0][0]} "
                  f"(score {ranked[0][1]:.2f}) -- by its own policy choices.\n")
        elif ranked[0][1] <= 1e-9:
            print("\n  Nobody is exposed -- there is nothing to attack.\n")
        else:
            print(f"\n  No single weakest link: the top scores are tied "
                  f"({ranked[0][1]:.2f}). Speculators hold off.\n")
        return ranked

    def trigger_speculative_attack(self, show: bool = True,
                                   description: str = None):
        """
        Fire a currency crisis on the MOST EXPOSED country, chosen by the
        countries' own monetary choices rather than by you. Prints the
        exposure table first (unless show=False) so the class can see why.
        If there is no clear target (a dead heat, or no exposure at all), no
        attack happens and None is returned.

        Returns the targeted country, or None.
        """
        ranked = self.print_vulnerability("fx") if show \
            else self.fx_vulnerability()
        if self._no_clear_target:
            return None
        target = ranked[0][0]
        if description is None:
            description = (
                f"Speculative attack on {target}: the most exposed currency "
                f"(score {ranked[0][1]:.2f}) devalues "
                f"{1 - CRISIS_DEVALUATION:.0%}"
            )
        self.inject_speculative_attack(target, description)
        return target

    def trigger_capital_flight(self, severity: float = 0.6,
                               show: bool = True, description: str = None):
        """
        Fire a balance-of-payments shock on the MOST EXPOSED country, chosen
        by the countries' own choices rather than by you: from Phase 6 the
        debt exposure table (leverage, original sin, open capital); before
        that, in Phase 5, the currency exposure table,
        since there is no debt yet to run from. No clear target (a dead heat,
        or no exposure at all) means no capital flight, and None is returned.

        Returns the targeted country, or None.
        """
        kind = "debt" if self.phase >= 6 else "fx"
        ranked = self.print_vulnerability(kind) if show else (
            self.debt_vulnerability() if kind == "debt"
            else self.fx_vulnerability())
        if self._no_clear_target:
            return None
        target = ranked[0][0]
        who = "debtor" if kind == "debt" else "currency"
        if description is None:
            description = (
                f"Capital flight from {target}: the most exposed {who} "
                f"(score {ranked[0][1]:.2f}) loses "
                f"{1 - severity:.0%} of its currency's value"
            )
        self.inject_capital_flight(target, severity, description)
        return target

    def form_monetary_union(self, *countries, name: str, by_size: bool = True):
        """
        Merge two or more countries into a monetary union with shared currency,
        monetary policy, stress counter, and depreciation factor. The union
        starts on a float / open-capital / 0%-growth default, and its FX index
        starts at the members' indices averaged by size -- each member's best
        welfare on its own (best_autarky) -- so a small economy moves the
        shared currency less than a large one does.

        by_size=False takes the plain average instead, as unions formed before
        this rule (November 2026) did; use it only to replay one of those.
        """
        members = list(countries)
        if len(members) < 2:
            raise ValueError("A monetary union needs at least two members.")
        for c in members:
            if c not in self.countries:
                raise ValueError(f"Unknown country: {c}")
            if self.countries[c].get("union_id"):
                raise ValueError(f"{c} is already in a union.")
        if len(set(members)) < len(members):
            raise ValueError("A country can't join the same union twice.")
        deps = {c: self.countries[c].get("depreciation_factor", 1.0)
                for c in members}
        size = {c: (best_autarky(self.countries[c], self.goods, self.phase)["welfare"]
                    if by_size else 1.0) for c in members}
        total = sum(size.values())
        if total <= 0:          # no sizes to go on: count members equally
            size, total = {c: 1.0 for c in members}, float(len(members))
        avg_dep = sum(deps[c] * size[c] for c in members) / total
        self.monetary_unions[name] = {
            "members": members,
            "state": {
                "currency": name,
                "fx_regime": "float",
                "capital_controls": False,
                "independent_monetary": False,
                "money_supply_growth": 0.0,
                "stress": 0,
                "depreciation_factor": avg_dep,
                "warning_active": False,
            },
        }
        for c in members:
            self.countries[c]["union_id"] = name
            self.countries[c].pop("anchor_ref", None)
        self._log_shock(f"Monetary union formed: {name} ({', '.join(members)})")
        print(f"\n{'':=<55}")
        print(f"  MONETARY UNION FORMED: {name}")
        print(f"{'':=<55}")
        print(f"  Members: {', '.join(members)}")
        print(f"  Shared currency, monetary policy, and crisis exposure.")
        print(f"  Members trade with each other at 0% FX friction.")
        weights = ", ".join(f"{c} {size[c] / total:.0%}" for c in members)
        how = "weighted by size" if by_size else "weighted equally"
        print(f"  FX index starts at {avg_dep:.2f}: the members' indices "
              f"{how} ({weights}).\n")

    def dissolve_monetary_union(self, name: str,
                                cost: float = UNION_EXIT_APPROVAL_COST,
                                reason: str = None):
        """Dissolve a union; members revert to their own currency state,
        inheriting the union's final depreciation factor and policy -- not
        whatever they ran before they joined. Breaking up is a political
        failure: each member's approval falls by `cost` points in the next
        round played, shown as "union_exit" in that round's approval record.

        run_round calls this itself when the members of a union choose
        different money policies (with `reason` saying so); the cost then
        lands in that same round."""
        if name not in self.monetary_unions:
            raise ValueError(f"No such union: {name}")
        union = self.monetary_unions.pop(name)
        final = union["state"]
        final_dep = final["depreciation_factor"]
        for c in union["members"]:
            self.countries[c]["union_id"] = None
            self.countries[c]["depreciation_factor"] = final_dep
            for key in ("fx_regime", "capital_controls", "independent_monetary",
                        "money_supply_growth"):
                self.countries[c][key] = final[key]
            self.countries[c]["stress"] = 0
            self.countries[c]["warning_active"] = False
            self.countries[c].pop("anchor_ref", None)
            if cost:
                self.countries[c]["approval_hit"] = (
                    self.countries[c].get("approval_hit", 0.0) + cost)
        self._log_shock(f"Monetary union dissolved: {name}"
                        + (f" ({reason})" if reason else ""))
        print(f"\n{'':=<55}")
        print(f"  MONETARY UNION DISSOLVED: {name}")
        print(f"{'':=<55}")
        if reason:
            print(f"  {reason[0].upper() + reason[1:]}.")
        print(f"  {', '.join(union['members'])} revert to own currencies "
              f"(dep factor {final_dep:.2f}).")
        if cost:
            print(f"  The break-up costs each member's government {cost:g} "
                  f"points of approval {'this' if reason else 'next'} round.")
        print()

    # ── Institutions & power (Phase 7+) ───────────────────────────

    def join_wto(self, *countries):
        """Opt one or more countries into the WTO. Phase 7+."""
        if self.phase < 7:
            raise ValueError("The WTO is a Phase 7 institution.")
        for c in countries:
            if c not in self.countries:
                raise ValueError(f"Unknown country: {c}")
            self.countries[c]["wto_member"] = True
        print(f"  WTO members now: "
              f"{[c for c in self.countries if self.countries[c].get('wto_member')]}")

    def leave_wto(self, *countries):
        """Withdraw one or more countries from the WTO. Phase 7+."""
        if self.phase < 7:
            raise ValueError("The WTO is a Phase 7 institution.")
        for c in countries:
            self.countries[c]["wto_member"] = False

    def bind_tariff(self, country: str, good: str, ceiling: float):
        """
        Commit a country to a maximum tariff on a good (a WTO binding). Phase 7+.
        Applying a tariff above the ceiling in a round = defection: the
        country loses the WTO dividend that round (no extra welfare penalty).
        """
        if self.phase < 7:
            raise ValueError("WTO bindings are a Phase 7 mechanic.")
        if not (0 <= ceiling <= 1.0):
            raise ValueError("ceiling must be in [0, 1].")
        self.countries[country].setdefault("bound_tariffs", {})[good] = ceiling
        print(f"  {country} binds {good} tariff at <= {ceiling:.0%}")

    def set_hegemon_provision(self, provides: bool):
        """Set whether the hegemon supplies the global public good. Phase 7+."""
        if self.phase < 7:
            raise ValueError("Hegemonic provision is a Phase 7 mechanic.")
        self.hegemon_provides = bool(provides)
        verb = "PROVIDES" if provides else "WITHHOLDS"
        effect = ("friction stays normal" if provides else
                  f"global friction +{HEGEMON_WITHHOLD_PENALTY:.0%}")
        print(f"  Hegemon ({self.hegemon}) {verb} the public good ({effect}).")

    def _cumulative_welfare(self):
        """Total welfare per country across all completed rounds."""
        cum = {c: 0.0 for c in self.countries}
        for h in self.history:
            for c in self.countries:
                if c in h["results"]:
                    cum[c] += h["results"][c]["welfare"]
        return cum

    def _challenge_tally(self, coalition):
        """
        Whether a coalition wins a challenge under the game's challenge_rule,
        with the numbers that decided it: {"succeeded", "votes", "countries",
        "needed"} for "majority", {"succeeded", "weight", "rest"} for
        "welfare".
        """
        if self.challenge_rule not in CHALLENGE_RULES:
            raise ValueError(f"challenge_rule must be one of {CHALLENGE_RULES}, "
                             f"not {self.challenge_rule!r}")
        if self.challenge_rule == "welfare":
            cum = self._cumulative_welfare()
            weight = sum(cum[c] for c in coalition)
            rest = sum(cum[c] for c in self.countries if c not in coalition)
            return {"succeeded": weight > rest, "weight": weight, "rest": rest}
        n = len(self.countries)
        return {"succeeded": len(coalition) > n // 2, "votes": len(coalition),
                "countries": n, "needed": n // 2 + 1}

    @staticmethod
    def _tally_text(t):
        """A challenge's tally in words, for the printouts."""
        if "votes" in t:
            return f"{t['votes']} of {t['countries']} countries ({t['needed']} needed)"
        return f"cumulative welfare {t['weight']:.1f} vs {t['rest']:.1f} for everyone else"

    def _challenge_rule_text(self):
        """What it takes to win a challenge under this game's rule."""
        if self.challenge_rule == "welfare":
            return ("a challenger coalition outweighs the rest of the world "
                    "in cumulative welfare")
        return "a challenger and its backers are a majority of the countries"

    def challenge_hegemon(self, challenger: str, backers=None):
        """
        A challenger and its backers attempt to displace the hegemon, under
        the game's challenge_rule: by default they need a majority of the
        countries; under "welfare", more cumulative welfare than everyone
        outside the coalition. If they win, hegemony (and the reserve
        currency role) transfers to the challenger.

        Returns True if the challenge succeeds.
        """
        if self.phase < 7:
            raise ValueError("Hegemonic challenges are a Phase 7 mechanic.")
        backers = list(backers or [])
        coalition = {challenger, *backers}
        for c in coalition:
            if c not in self.countries:
                raise ValueError(f"Unknown country: {c}")
        tally = self._challenge_tally(coalition)
        print(f"\n{'':=<55}")
        print(f"  HEGEMONIC CHALLENGE: {challenger} vs {self.hegemon}")
        print(f"{'':=<55}")
        print(f"  Coalition: {sorted(coalition)}")
        print(f"  {self._tally_text(tally)}")
        if tally["succeeded"]:
            old = self.hegemon
            self.hegemon = challenger
            self.reserve_currency_holder = challenger
            print(f"  ** CHALLENGE SUCCEEDS ** Hegemony transfers "
                  f"{old} -> {challenger}.")
            print(f"  The reserve currency moves with it.\n")
            return True
        print(f"  Challenge fails; {self.hegemon} retains hegemony.\n")
        return False

    def _settle_reserve_challenge(self, backing):
        """
        Settle a round's challenges for the reserve currency (Phase 5+),
        under the game's challenge_rule -- by default the challenger and its
        backers must be a majority of the countries. From Phase 7 the
        hegemony goes with it.

        backing : {country: the country whose challenge it backs}. Naming
                  itself is a challenge; the holder's own is void. Backing a
                  country that did not challenge counts for nothing.

        Returns the record for the round, or None if nobody challenged.
        """
        backing = backing or {}
        holder = self.reserve_currency_holder
        challengers = [c for c in self.countries
                       if backing.get(c) == c and c != holder]
        if not challengers:
            return None
        record = {"rule": self.challenge_rule,
                  "holder_before": holder, "holder_after": holder,
                  "challenges": [],
                  "void": sorted(b for b, c in backing.items()
                                 if c not in challengers)}
        print(f"\n{'':=<55}")
        print(f"  RESERVE CURRENCY CHALLENGE: held by {holder}")
        print(f"{'':=<55}")
        for c in challengers:
            backers = [b for b in self.countries
                       if b != c and backing.get(b) == c]
            tally = self._challenge_tally([c] + backers)
            record["challenges"].append(
                {"challenger": c, "backers": backers, **tally})
            who = f"{c}, backed by {', '.join(backers)}" if backers else f"{c}, alone"
            print(f"  {who}: {self._tally_text(tally)}")
            if tally["succeeded"]:
                record["holder_after"] = c
        for b in record["void"]:
            why = "already holds it" if b == holder else \
                f"backed {backing[b]}, which did not challenge"
            print(f"  {b} {why}: no effect")
        winner = record["holder_after"]
        if winner == holder:
            print(f"  The challenge fails; {holder} keeps the reserve currency.\n")
            return record
        self.reserve_currency_holder = winner
        if self.phase >= 7:
            self.hegemon = winner
        print(f"  ** CHALLENGE SUCCEEDS ** {winner} holds the reserve currency "
              f"from Round {self.round_num + 1}"
              f"{' and is the hegemon' if self.phase >= 7 else ''}.\n")
        return record

    GLOBAL_CRISIS = "Global crisis"   # every crisis's record starts with this

    def inject_global_crisis(self, severity: float = 0.20,
                             description: str = None, again: bool = False):
        """
        Schedule a system-wide welfare shock for the NEXT round. Effective
        pain is mitigated by (a) the hegemon providing the public good and
        (b) the share of countries in the WTO — leadership and broad
        cooperation soften the blow.

        Like the banking bust it is a one-off: once a crisis is on record (in
        any round's shocks_before, or already scheduled this round), another
        call does nothing and says so, because a notebook cell without a
        round guard runs again at every Restart & Run All. Pass again=True
        for a deliberate second one (say, a final shock in the last round).
        """
        if self.phase < 7:
            raise ValueError("Global crises are resolved in Phase 7+.")
        if not (0 < severity < 1):
            raise ValueError("severity must be in (0, 1).")
        if not again:
            when = self._on_record(self.GLOBAL_CRISIS)
            if when:
                print(f"\n  A global crisis already hit {when}, so none is scheduled "
                      f"now. (A cell without a round guard runs again at every "
                      f"Restart & Run All. For another crisis on purpose, pass "
                      f"again=True.)\n")
                return None
        self._pending_global_crisis = severity
        if description is None:
            description = f"{self.GLOBAL_CRISIS} scheduled (base severity {severity:.0%})"
        elif not description.startswith(self.GLOBAL_CRISIS):
            description = f"{self.GLOBAL_CRISIS}: {description}"   # recognized later
        self._log_shock(description)
        print(f"\n{'':=<55}")
        print(f"  SHOCK: {description}")
        print(f"{'':=<55}\n")

    def _global_crisis_factor(self):
        """Effective welfare multiplier from a pending global crisis."""
        sev = self._pending_global_crisis
        if not sev:
            return 1.0
        if self.hegemon_provides:
            sev *= 0.5  # leadership halves the pain
        n = len(self.countries)
        wto_share = sum(
            1 for c in self.countries if self.countries[c].get("wto_member")
        ) / n if n else 0.0
        sev *= (1 - 0.5 * wto_share)  # broad cooperation softens further
        return 1.0 - sev

    def _institutional_friction_delta(self, exporter, importer, defected):
        """
        Phase 7 friction adjustment (added to FX friction, clamped >= 0):
          - a hegemon that withholds raises global friction
          - non-defecting WTO member-to-member trade gets the dividend
          - a debt defaulter in its ban window gets only half the dividend
        """
        delta = 0.0
        if not self.hegemon_provides:
            delta += HEGEMON_WITHHOLD_PENALTY
        ex_member = self.countries[exporter].get("wto_member")
        im_member = self.countries[importer].get("wto_member")
        if (ex_member and im_member
                and exporter not in defected and importer not in defected):
            dividend = WTO_DIVIDEND
            # Debt defaulters keep WTO access but at a reduced dividend
            if self._is_debt_banned(exporter) or self._is_debt_banned(importer):
                dividend *= DEBT_DIVIDEND_PENALTY
            delta -= dividend
        return delta

    def _flag_defections(self, decisions):
        """
        Return the set of WTO members whose applied tariff schedule this round
        exceeds one of their bindings. Increments each defector's count.
        """
        defected = set()
        for c in self.countries:
            if not self.countries[c].get("wto_member"):
                continue
            bindings = self.countries[c].get("bound_tariffs", {})
            if not bindings:
                continue
            floor = self.countries[c].get("tariff_floor", 0.0)
            dec_tariffs = decisions.get(c, {}).get("tariffs", {})
            for good, ceiling in bindings.items():
                applied = floor
                for partner, gt in dec_tariffs.items():
                    applied = max(applied, gt.get(good, 0.0))
                if applied > ceiling + 1e-9:
                    defected.add(c)
                    self.countries[c]["defections"] = (
                        self.countries[c].get("defections", 0) + 1
                    )
                    break
        return defected

    def _apply_side_payments(self, consumption, varieties, side_payments,
                             log, paid):
        """
        Hand over goods-based side payments, each (donor, recipient, good,
        qty): donor consumption drops, the recipient's rises. Each one made
        goes on `paid`, with a line on `log`. One the donor can't cover yet
        waits while the others land -- they may deliver the goods -- and is
        then retried. Returns (still_waiting, landed_any); _execute_trades
        logs whatever is still waiting at the end as FAILED.
        """
        landed, queue = False, list(side_payments)
        while queue:
            waiting, settled = [], False
            for sp in queue:
                donor, recipient, good, qty = sp
                if donor not in self.countries or recipient not in self.countries:
                    log.append(f"  FAILED side payment: unknown country in {sp}")
                    continue
                if consumption[donor].get(good, 0.0) < qty - 0.01:
                    waiting.append(sp)
                    continue
                consumption[donor][good] -= qty
                consumption[recipient][good] = (
                    consumption[recipient].get(good, 0.0) + qty
                )
                # Keep variety bundles consistent: the donor's mix moves with it.
                if varieties is not None:
                    self._transfer_varieties(
                        varieties, donor, recipient, good, qty, 0.0
                    )
                log.append(f"  {donor} -> {recipient}: {qty:.0f} {good} (side payment)")
                paid.append(sp)
                settled = landed = True
            queue = waiting
            if not settled:
                break
        return queue, landed

    def _swaps_to_trades(self, side_payments):
        """
        Side payments that go both ways between two countries in one round
        are a trade in disguise -- and a side payment skips the border. So
        rewrite each such pair: a good sent both ways nets out, and the rest
        is a trade, paying tariffs, FX friction and currency costs and
        counting as imports for approval. A pair sending several goods
        becomes one trade per pair of goods, each side's goods split by
        world-price value so the totals still add up. A ring of three or more
        pays the border the same way, each payment as a one-way trade.
        Returns (one_way_payments, trades, log).
        """
        def valid(sp):
            donor, recipient, good, qty = sp
            return (donor in self.countries and recipient in self.countries
                    and donor != recipient and good in self.goods and qty > 0)

        sent = {}                            # (donor, recipient) -> {good: qty}
        for donor, recipient, good, qty in filter(valid, side_payments):
            box = sent.setdefault((donor, recipient), {})
            box[good] = box.get(good, 0.0) + qty
        pairs = sorted({tuple(sorted(p)) for p in sent if p[::-1] in sent})
        one_way = [sp for sp in side_payments
                   if not (valid(sp) and tuple(sorted(sp[:2])) in pairs)]

        trades, log = [], []
        for a, b in pairs:
            ab, ba = sent[(a, b)], sent[(b, a)]
            net = {g: ab.get(g, 0.0) - ba.get(g, 0.0) for g in self.goods}
            out_a = {g: q for g, q in net.items() if q > 1e-9}
            out_b = {g: -q for g, q in net.items() if q < -1e-9}
            if out_a and out_b:
                worth_a = {g: q * self.world_prices.get(g, 1.0) for g, q in out_a.items()}
                worth_b = {g: q * self.world_prices.get(g, 1.0) for g, q in out_b.items()}
                legs = [(a, b, ga, qa * worth_b[gb] / sum(worth_b.values()),
                         gb, qb * worth_a[ga] / sum(worth_a.values()))
                        for ga, qa in out_a.items() for gb, qb in out_b.items()]
                trades += legs
                log.append(f"  {a} and {b} paid each other, so it is a trade: "
                           + "; ".join(f"{qa:.0f} {ga} for {qb:.0f} {gb}"
                                       for _, _, ga, qa, gb, qb in legs))
            else:
                donor, recipient, box = (a, b, out_a) if out_a else (b, a, out_b)
                one_way += [(donor, recipient, g, q) for g, q in box.items()]
                log.append(f"  {a} and {b} paid each other in the same goods: "
                           f"only the difference moves")

        # Three or more countries paying each other around a ring are the same
        # thing, so each of those payments pays the border like a trade.
        links = {}
        for donor, recipient, _, _ in filter(valid, one_way):
            links.setdefault(donor, set()).add(recipient)

        def leads_to(start, target):
            seen, stack = set(), [start]
            while stack:
                here = stack.pop()
                if here == target:
                    return True
                if here not in seen:
                    seen.add(here)
                    stack.extend(links.get(here, ()))
            return False

        ring = [sp for sp in filter(valid, one_way) if leads_to(sp[1], sp[0])]
        if ring:
            one_way = [sp for sp in one_way if sp not in ring]
            trades += [(d, r, g, q, g, 0.0) for d, r, g, q in ring]
            log.append(f"  {', '.join(sorted({sp[0] for sp in ring}))} paid each "
                       f"other in a ring, so each payment counts as a trade")
        return one_way, trades, log

    # ── Political approval (separate ledger; never enters welfare) ─

    def _seed_approval(self):
        """Give every country a starting approval score and streak counter."""
        for cfg in self.countries.values():
            cfg.setdefault("approval", APPROVAL_START)
            cfg.setdefault("low_approval_rounds", 0)

    def _prev_welfare(self, name):
        """
        That country's welfare last round -- or None on the first round, and
        on the first round of a new phase. Each phase measures welfare its
        own way (Phase 2 adds capital, Phase 3 varieties), so a jump across
        the boundary is the model changing, not the country prospering.
        """
        for rd in reversed(self.history):
            if name in rd.get("results", {}):
                if rd.get("phase") != self.phase:
                    return None
                return rd["results"][name]["welfare"]
        return None

    def _update_approval(self, name, welfare, consumption, trade_records,
                         side_payments, comp_share=0.0):
        """
        Move one country's approval and return the component breakdown.

        Components
        ----------
        protection    tariffs on what you actually import please the sectors
                      they shelter -- the concentrated benefit
        openness      import exposure irritates the groups it displaces --
                      the diffuse cost, felt by whoever loses
        prosperity    a rising standard of living is popular (gains clamped, so
                      one good round cannot buy permanent immunity; a fall
                      costs its full weight, so a collapse brings governments
                      down)
        compensation  buying off the losers keeps the peace: what you pay
                      your own displaced groups, plus the NET goods another
                      country sends you (net, so two countries cannot swap
                      the same goods back and forth for free approval)
        drift         gentle mean reversion, so scores stay live
        union_exit    a monetary union broken up since last round
        """
        cfg = self.countries[name]
        approval = cfg.get("approval", APPROVAL_START)

        capacity = max(sum(consumption.get(g, 0.0) * self.world_prices[g]
                           for g in self.goods), 1e-9)

        # imports actually received, and the tariff actually levied on them
        imported = taxed = 0.0
        for t in trade_records:
            if t["importer"] == name:
                val = t["qty_out_received"] * self.world_prices[t["good_out"]]
                imported += val
                taxed += val * t["tariff_importer"]
            elif t["exporter"] == name:
                val = t["qty_in_received"] * self.world_prices[t["good_in"]]
                imported += val
                taxed += val * t["tariff_exporter"]
        exposure = imported / capacity
        mean_tariff = (taxed / imported) if imported > 1e-9 else 0.0

        received = sent = 0.0
        for sp in (side_payments or []):
            try:
                donor, recipient, good, qty = sp
            except (TypeError, ValueError):
                continue
            if good not in self.world_prices:
                continue
            value = qty * self.world_prices[good]
            if recipient == name:
                received += value
            elif donor == name:
                sent += value
        net_received = max(0.0, received - sent)

        prev = self._prev_welfare(name)
        prosperity = 0.0
        if prev and prev > 1e-9:
            prosperity = APPROVAL_PROSPERITY * (welfare - prev) / prev
            prosperity = min(APPROVAL_PROSPERITY_CAP, prosperity)   # gains only

        protection = APPROVAL_PROTECTION * mean_tariff * exposure
        openness = APPROVAL_EXPOSURE * exposure
        compensation = APPROVAL_COMPENSATION * (
            net_received / capacity + max(0.0, comp_share))
        drift = APPROVAL_DRIFT * (APPROVAL_START - approval)
        union_exit = cfg.pop("approval_hit", 0.0)     # a union broken since last round

        delta = protection - openness + prosperity + compensation + drift - union_exit
        new = max(APPROVAL_FLOOR, min(APPROVAL_CEILING, approval + delta))
        cfg["approval"] = new

        if new < APPROVAL_CRISIS_FLOOR:
            cfg["low_approval_rounds"] = cfg.get("low_approval_rounds", 0) + 1
        else:
            cfg["low_approval_rounds"] = 0

        return {
            "approval": new,
            "change": new - approval,
            "protection": protection,
            "openness": -openness,
            "prosperity": prosperity,
            "compensation": compensation,
            "compensation_share": max(0.0, comp_share),
            "net_side_payments": net_received,
            "drift": drift,
            "union_exit": -union_exit,
            "mean_tariff": mean_tariff,
            "exposure": exposure,
            "low_rounds": cfg["low_approval_rounds"],
            "government_fell": False,
        }

    def _populist_in_office(self, name):
        """True while a populist floor or MNC tax minimum is in force."""
        cfg = self.countries[name]
        return (float(cfg.get("tariff_floor", 0.0) or 0.0) > 0
                or float(cfg.get("mnc_tax_rate", 0.0) or 0.0) > 0)

    def _end_populist_terms(self, results):
        """
        Count down every populist government that governed this round. One
        whose term is up steps down: its tariff floor and MNC tax minimum lift
        from the next round. Marks each country's approval record (populist,
        populist_rounds_left, populist_ends) and returns those that stepped
        down. Runs before _resolve_governments, so a government that falls
        this round serves its whole term from the next one.
        """
        ended = []
        for name, cfg in self.countries.items():
            appr = results.get(name, {}).get("approval")
            if not self._populist_in_office(name):
                cfg.pop("populist_rounds_left", None)     # lifted by hand
                if appr is not None:
                    appr["populist"] = False
                continue
            left = cfg.get("populist_rounds_left")
            if left is not None:
                left = cfg["populist_rounds_left"] = left - 1
            if appr is not None:
                appr["populist"] = True
                appr["tariff_floor"] = float(cfg.get("tariff_floor", 0.0) or 0.0)
                appr["populist_rounds_left"] = max(left, 0) if left is not None else None
                appr["populist_ends"] = left is not None and left <= 0
            if left is not None and left <= 0:
                ended.append(name)
        for name in ended:
            self.inject_shock(
                f"{name}'s populist government steps down: its tariff floor "
                f"and MNC tax minimum lift from the next round.",
                {name: {"tariff_floor": 0.0, "mnc_tax_rate": 0.0}})
            self.countries[name].pop("populist_rounds_left", None)
        return ended

    def _date_populist_terms(self):
        """
        A game saved before populist governments served a set term: start
        each one's clock from its recorded fall, so it serves what is left of
        POPULIST_ROUNDS -- at least one more round, so nothing lifts unseen
        on loading. A backlash with no recorded fall (one injected by hand)
        stays until lifted by hand, as it did.
        """
        for name, cfg in self.countries.items():
            if "populist_rounds_left" in cfg or not self._populist_in_office(name):
                continue
            fell = [i for i, rd in enumerate(self.history)
                    if name in (rd.get("governments_fallen") or [])]
            if fell:
                served = len(self.history) - 1 - fell[-1]
                cfg["populist_rounds_left"] = max(1, POPULIST_ROUNDS - served)

    def _resolve_governments(self, results):
        """
        Any country that has sat below the approval floor for
        APPROVAL_CRISIS_ROUNDS rounds in a row loses its government: the
        populist regime takes over and imposes protection for POPULIST_ROUNDS
        rounds. Fires AFTER the round resolves, so it bites from the next one.
        """
        fallen = []
        for name, cfg in self.countries.items():
            if cfg.get("low_approval_rounds", 0) >= APPROVAL_CRISIS_ROUNDS:
                fallen.append(name)
                cfg["low_approval_rounds"] = 0
                cfg["approval"] = APPROVAL_START      # new government, fresh slate
                if "approval" in results.get(name, {}):
                    results[name]["approval"]["government_fell"] = True
                    results[name]["approval"]["approval"] = APPROVAL_START
        why = (f"approval fell below {APPROVAL_CRISIS_FLOOR:.0f}"
               if APPROVAL_CRISIS_ROUNDS == 1 else
               f"approval stayed below {APPROVAL_CRISIS_FLOOR:.0f} for "
               f"{_rounds(APPROVAL_CRISIS_ROUNDS)}")
        for name in fallen:
            self.inject_populist_backlash(
                name,
                description=(f"Government falls in {name}: {why}. A protectionist "
                             f"coalition takes power for the next "
                             f"{_rounds(POPULIST_ROUNDS)}.")
            )
        return fallen

    # ── Classroom helpers (projection + spreadsheet round I/O) ────
    #
    # Implemented in classroom.py so the engine keeps working even if
    # pandas/openpyxl are unavailable; imported lazily for the same reason.

    @staticmethod
    def _classroom():
        try:
            import classroom
            return classroom
        except ImportError as e:                       # pragma: no cover
            raise ImportError(
                "classroom.py (and pandas/openpyxl) are needed for show() "
                "and the spreadsheet round helpers."
            ) from e

    def show(self, round_num: int = None, scale: float = 1.0,
             sort: str = None, trades: bool = True, columns=None):
        """
        Big-screen scoreboard for projection (HTML in a notebook, text
        elsewhere). Raise `scale` for a deeper room: sim.show(scale=1.5).
        If a high scale pushes later-phase columns off the edge, trim with
        sim.show(scale=1.8, columns="core").
        print_results() remains the full detailed record.
        """
        return self._classroom().show(
            self, round_num=round_num, scale=scale, sort=sort,
            trades=trades, columns=columns
        )

    def play_round(self, path: str, scale: float = 1.0, **show_kwargs):
        """
        Run a whole round from one spreadsheet, in one call. Run the cell once
        to get a blank workbook, fill it in from the paper forms, run it again
        to play the round and project the scoreboard.
        """
        return self._classroom().play_round(
            self, path, scale=scale, **show_kwargs
        )

    def write_round_template(self, path: str, round_num: int = None):
        """Write a blank Excel workbook for the next round, pre-filled."""
        return self._classroom().write_round_template(
            self, path, round_num=round_num
        )

    def load_round(self, path: str) -> dict:
        """
        Read a filled round workbook into run_round() keyword arguments:
            sim.run_round(**sim.load_round("rounds/round07.xlsx"))
        """
        return self._classroom().load_round(self, path)

    @classmethod
    def resume(cls, folder: str = None, default=None, verbose: bool = True):
        """
        Pick up where the last class left off: restore the newest snapshot
        play_round wrote (rounds/state/roundNN.json). Returns `default` when
        nothing is saved yet, so one setup cell serves every class -- the
        fresh simulation is only used on the first class of a term:

            sim = IPESimulation.resume(
                default=IPESimulation(countries, PHASE1_GOODS, phase=1))

        Pass a folder of snapshots, or one .json file, to be explicit.
        """
        return cls._classroom().resume(folder=folder, default=default,
                                       verbose=verbose)

    def inbox_report(self, folder: str = "rounds"):
        """
        Who has submitted decision files for the next round, and what would
        go in (rounds/inbox). Run it while teams are still deciding; it
        writes nothing.
        """
        return self._classroom().inbox_report(self, folder)

    def save_state_file(self, path: str = "simulation_state.json"):
        """
        Write the whole state to one file by hand. play_round already saves
        after every round; this is for an end-of-term archive.
        """
        return self._classroom().save_state(self, path)

    def export_calculator(self, path: str = None, inbox_url: str = None):
        """
        Write the students' calculator and round form (calculator.py): one
        static web page covering every phase. Defaults to docs/index.html for
        GitHub Pages. inbox_url is the Dropbox file request that Submit opens;
        give it once and later exports keep it. Re-export only after a shock
        that changes technology or endowments -- an unchanged page is left
        alone.
        """
        import calculator
        return calculator.export_calculator(self, path, inbox_url=inbox_url)

    # ── Display ───────────────────────────────────────────────────

    def print_results(self, round_num: int = None):
        """Pretty-print results for a given round (default: latest)."""
        if not self.history:
            print("No rounds played yet.")
            return

        if round_num is None:
            rd = self.history[-1]
        else:
            rd = self.history[round_num - 1]

        res = rd["results"]
        phase = rd["phase"]
        names = list(self.countries.keys())
        goods = self.goods

        print(f"\n{'':=<65}")
        print(f"  ROUND {rd['round']} RESULTS  --  Phase {phase}")
        print(f"{'':=<65}")

        # Production table
        print(f"\n  PRODUCTION")
        header = f"  {'':16s}" + "".join(f"{g:>12s}" for g in goods)
        print(header)
        print(f"  {'':16s}" + "".join("       -----" for _ in goods))
        for name in names:
            row = f"  {name:16s}"
            for g in goods:
                row += f"{res[name]['production'].get(g, 0):12.1f}"
            print(row)

        # Trade log
        print(f"\n  TRADES")
        if rd["trade_log"]:
            for line in rd["trade_log"]:
                print(line)
        else:
            print("  (no trades this round)")

        # Consumption + welfare table
        print(f"\n  CONSUMPTION & WELFARE")
        header = (
            f"  {'':16s}"
            + "".join(f"{g:>12s}" for g in goods)
            + f"{'Welfare':>12s}{'vs No Trade':>12s}"
        )
        print(header)
        print(
            f"  {'':16s}"
            + "".join("       -----" for _ in range(len(goods) + 2))
        )
        for name in names:
            row = f"  {name:16s}"
            for g in goods:
                row += f"{res[name]['consumption'].get(g, 0):12.1f}"
            row += f"{res[name]['welfare']:12.1f}"
            gains = self.gains_shown(res[name])
            if gains == float("inf"):
                row += f"{'n/a (0)':>11s}"
            else:
                sign = "+" if gains >= 0 else ""
                row += f"{sign}{gains:10.1f}%"
            print(row)

        # Tariff losses
        any_tariffs = any(
            any(v > 0 for v in res[n]["tariff_losses"].values())
            for n in names
        )
        if any_tariffs:
            print("\n  TARIFF LOSSES (goods destroyed)" if phase < 5 else
                  "\n  GOODS LOST AT THE BORDER (tariffs and currency costs)")
            header = f"  {'':16s}" + "".join(f"{g:>12s}" for g in goods)
            print(header)
            for name in names:
                tr = res[name]["tariff_losses"]
                if any(v > 0 for v in tr.values()):
                    row = f"  {name:16s}"
                    for g in goods:
                        row += f"{tr.get(g, 0):12.1f}"
                    print(row)

        # Factor prices (Phase 2+)
        if phase >= 2:
            print(f"\n  FACTOR PRICES (marginal products)")
            print(f"  {'':16s}{'Avg Wage':>12s}{'Avg Return':>12s}")
            print(f"  {'':16s}{'-----':>12s}{'-----':>12s}")
            for name in names:
                fp = res[name]["factor_prices"]
                print(
                    f"  {name:16s}"
                    f"{fp['avg_wage']:12.2f}"
                    f"{fp['avg_capital_return']:12.2f}"
                )

        # Firms (Phase 3+)
        if phase >= 3 and "firms" in rd:
            print(f"\n  FIRMS (MNCs)")
            print(
                f"  {'ID':4s}{'Variety':10s}{'Host':10s}"
                f"{'Scale':>8s}{'Output':>10s}{'Profit':>10s}{'Cum.Prof':>10s}"
            )
            print(f"  {'-'*52}")
            for fid, fr in rd["firms"].items():
                tag = ""
                if fr["relocated"]:
                    tag = " (moved)"
                elif fr["exported"] and phase >= 4:
                    tag = f" (exp +{fr.get('export_premium', 0.0):.0%})"
                print(
                    f"  {fid:4s}{fr['variety']:10s}{fr['host']:10s}"
                    f"{fr['scale']:8.1f}{fr['output']:10.1f}"
                    f"{fr['profit']:10.1f}{fr['cumulative_profit']:10.1f}{tag}"
                )

        # Tariff floor in effect (Phase 4+; populist regimes) -- from the
        # round's own record, so a floor that lifted afterwards still shows
        if phase >= 4:
            appr = {n: res[n].get("approval") or {} for n in names}
            if any("populist" in a for a in appr.values()):
                floors = {n: a for n, a in appr.items()
                          if a.get("populist") and a.get("tariff_floor", 0.0) > 0}
            else:                                  # a round saved before the record
                floors = {n: {"tariff_floor": self.countries[n].get("tariff_floor", 0.0)}
                          for n in names
                          if self.countries[n].get("tariff_floor", 0.0) > 0}
            if floors:
                print(f"\n  TARIFF FLOORS (populist regimes)")
                for n, a in floors.items():
                    left = a.get("populist_rounds_left")
                    term = ("" if left is None else
                            "  (steps down: lifted from next round)" if left <= 0 else
                            f"  ({left} more round{'' if left == 1 else 's'})")
                    print(f"  {n:16s}{a['tariff_floor']:.0%} floor on all imports{term}")

        # MNC tax revenue (Phase 4+; separate ledger, NOT in welfare)
        if phase >= 3 and "mnc_tax_this_round" in rd:
            tr = rd["mnc_tax_this_round"]
            cum = rd["mnc_tax_cumulative"]
            if any(t > 0 for t in tr.values()) or any(c > 0 for c in cum.values()):
                print(f"\n  MNC TAX COLLECTED (the host keeps it: counts toward "
                      f"its welfare)")
                print(
                    f"  {'':16s}{'This round':>14s}{'Cumulative':>14s}"
                )
                print(f"  {'-'*44}")
                for n in names:
                    this_round = tr.get(n, 0.0)
                    cumulative = cum.get(n, 0.0)
                    if this_round > 0 or cumulative > 0:
                        print(
                            f"  {n:16s}{this_round:14.2f}{cumulative:14.2f}"
                        )

        # Side payments, from Phase 2 on
        if rd.get("side_payment_log"):
            print(f"\n  SIDE PAYMENTS")
            for line in rd["side_payment_log"]:
                print(line)

        # Monetary regimes + crisis events (Phase 5+)
        if phase >= 5:
            print(f"\n  MONETARY  (regime / capital / money | stress, FX index)")
            print(
                f"  {'':12s}{'Regime':>9s}{'Cap':>6s}{'Money':>7s}"
                f"{'Stress':>8s}{'FXindex':>9s}"
            )
            print(f"  {'-'*51}")
            for n in names:
                m = res[n].get("monetary", {})
                cap = "ctrl" if m.get("capital_controls") else "open"
                mon = f"{m.get('money_supply_growth', 0):.0%}"
                print(
                    f"  {n:12s}{m.get('fx_regime', '?'):>9s}{cap:>6s}{mon:>7s}"
                    f"{m.get('stress', 0):8d}"
                    f"{m.get('depreciation_factor', 1.0):9.2f}"
                )
            # Crisis / warning banners
            for n in names:
                m = res[n].get("monetary", {})
                if m.get("crisis"):
                    print(
                        f"\n  ** CRISIS in {n}: currency devalued "
                        f"{1 - CRISIS_DEVALUATION:.0%}, welfare "
                        f"-{m.get('crisis_welfare_loss', 0):.1f} **"
                    )
                elif m.get("warning"):
                    print(
                        f"\n  ! WARNING in {n}: currency slipped "
                        f"{1 - WARNING_DEVALUATION:.0%}"
                    )
                if m.get("anchor_follow", 1.0) < 1 - 1e-9:
                    print(
                        f"\n  {n}'s peg followed the reserve currency down "
                        f"{1 - m['anchor_follow']:.0%}"
                    )

        # Sovereign debt (Phase 6+)
        if phase >= 6 and any("debt" in res[n] for n in names):
            print(f"\n  SOVEREIGN DEBT")
            # Interest is paid every round out of welfare -- it never adds to
            # the stock -- so it gets its own column rather than hiding in a
            # total with the repayment.
            print(
                f"  {'':12s}{'Stock':>7s}{'Rate':>6s}{'Interest':>9s}{'Repaid':>8s}"
                f"{'Borrow':>7s}{'Invest':>7s}{'Return':>7s}{'Status':>10s}"
            )
            print(f"  {'-'*73}")
            for name in names:
                d = res[name].get("debt")
                if not d:
                    continue
                status = ""
                if d["defaulted"]:
                    status = "DEFAULT"
                elif d["banned"]:
                    status = "banned"
                elif d.get("austerity_active"):
                    status = "austerity"
                paid = d["service"] - d["repay"]          # nothing on a default
                print(
                    f"  {name:12s}{d['debt_stock']:7.1f}{d['rate']:6.0%}"
                    f"{paid:9.1f}{d['repay']:8.1f}"
                    f"{d['borrow']:7.1f}{d.get('invest', 0.0):7.1f}"
                    f"{d.get('project_return', 0.0):7.1f}{status:>10s}"
                )
            for name in names:
                d = res[name].get("debt")
                if d and d["defaulted"]:
                    print(f"\n  ** {name} DEFAULTED: wiped {d['wiped']:.1f} debt; "
                          f"banned from borrowing {DEBT_DEFAULT_BAN_ROUNDS} rounds "
                          f"+ trade friction **")

        # Institutions (Phase 7+)
        if phase >= 7:
            heg = rd.get("hegemon")
            provides = rd.get("hegemon_provides", True)
            paid = (res.get(heg, {}).get("institutions", {})
                    .get("hegemon_cost", 0.0) if heg else 0.0)
            print(f"\n  INSTITUTIONS")
            print(f"  Hegemon: {heg} -- "
                  f"{'PROVIDES' if provides else 'WITHHOLDS'} the public good"
                  + (f" (cost it {paid:.1f} welfare)" if provides and paid else ""))
            members = [n for n in names
                       if res[n].get("institutions", {}).get("wto_member")]
            print(f"  WTO members: {members if members else '(none yet)'}")
            defectors = rd.get("defected", [])
            if defectors:
                print(f"  ** Defected on bindings this round: {defectors} "
                      f"(lost the WTO dividend) **")
            cf = rd.get("global_crisis_factor", 1.0)
            if cf < 1.0:
                print(f"\n  ** GLOBAL CRISIS: welfare scaled x{cf:.2f} "
                      f"for all countries **")

        print(f"\n{'':=<65}\n")

    def print_debt_dashboard(self):
        """Projectable Phase 6+ snapshot: each country's debt stock, its
        projects, current interest rate, default count, and ban/austerity
        status."""
        if self.phase < 6:
            print("Debt dashboard available in Phase 6+.")
            return
        print(f"\n{'':=<76}")
        print(f"  SOVEREIGN DEBT DASHBOARD")
        print(f"{'':=<76}")
        print(f"  Debt denominated in {self._currency_of(self.reserve_currency_holder)} "
              f"(reserve currency).\n")
        print(f"  {'Country':12s}{'DebtStock':>11s}{'Projects':>10s}{'Rate':>7s}"
              f"{'VsReserve':>11s}{'Defaults':>10s}{'Status':>12s}")
        print(f"  {'-'*73}")
        for c in self.countries:
            cfg = self.countries[c]
            stock = cfg.get("debt_stock", 0.0)
            # Next round's rate, on last round's consumption capacity
            rate = DEBT_BASE_RATE
            res = self.history[-1]["results"].get(c) if self.history else None
            if res and stock > 0:
                capacity = max(sum(res["consumption"].get(g, 0.0) * self.world_prices[g]
                                   for g in self.goods), 1e-9)
                rate += DEBT_RISK_PREMIUM * (stock / capacity)
            status = ""
            if self._is_debt_banned(c):
                status = "banned"
            elif self.round_num <= cfg.get("imf_austerity_until", 0):
                status = "austerity"
            print(
                f"  {c:12s}{stock:11.1f}{cfg.get('projects', 0.0):10.1f}{rate:7.0%}"
                f"{self._fx_vs_reserve(c):11.2f}"
                f"{cfg.get('defaults', 0):>10d}{status:>12s}"
            )
        print(f"\n  (Rate rises with debt/capacity each round. VsReserve is your "
              f"FX index over the\n   reserve's: payments are divided by it, so "
              f"above 1.00 your debt weighs less. Projects\n   pay "
              f"{PROJECT_RETURN:.0%} of their cost every round, in your own money. "
              f"Default wipes the stock\n   but bans borrowing "
              f"{DEBT_DEFAULT_BAN_ROUNDS} rounds; IMF refinances "
              f"{IMF_DEBT_RELIEF:.0%} for austerity.)\n")

    def print_institutions_dashboard(self):
        """Projectable Phase 7 snapshot: hegemon, WTO membership, bindings,
        defection counts, cumulative-welfare power ranking."""
        if self.phase < 7:
            print("Institutions dashboard available in Phase 7+.")
            return
        print(f"\n{'':=<70}")
        print(f"  INSTITUTIONS DASHBOARD")
        print(f"{'':=<70}")
        print(f"  Hegemon: {self.hegemon}  |  "
              f"public good: {'PROVIDED' if self.hegemon_provides else 'WITHHELD'}")
        print(f"\n  {'Country':12s}{'WTO':>5s}{'Defections':>12s}"
              f"{'Bindings':>10s}{'CumWelfare':>12s}")
        print(f"  {'-'*51}")
        cum = self._cumulative_welfare()
        ranking = sorted(self.countries, key=lambda c: cum[c], reverse=True)
        for c in ranking:
            cfg = self.countries[c]
            wto = "yes" if cfg.get("wto_member") else "no"
            nb = len(cfg.get("bound_tariffs", {}))
            star = " *" if c == self.hegemon else ""
            print(
                f"  {c:12s}{wto:>5s}{cfg.get('defections', 0):>12d}"
                f"{nb:>10d}{cum[c]:12.1f}{star}"
            )
        print(f"\n  (* = hegemon, ranked by cumulative welfare. A challenge "
              f"(challenge_hegemon)\n   takes hegemony if "
              f"{self._challenge_rule_text()}.)\n")

    # ── Visualization ─────────────────────────────────────────────

    def plot_welfare(self, figsize=(10, 5), indexed=False):
        """
        Line chart of welfare. Splits into one subplot per phase, because
        Cobb-Douglas utility with different numbers of goods is not
        comparable across phases.

        indexed : bool
            Plot each country as an index, 100 = its first round in the phase.
            Absolute levels bury the small economies -- a 23% fall from 11 to
            9 is a sliver on a 10-60 axis next to a big country's gain -- so
            the index puts every country's percentage swing on one footing.
        """
        if not self.history:
            print("No rounds to plot.")
            return

        phases = sorted({h["phase"] for h in self.history})
        fig, axes = plt.subplots(
            1, len(phases),
            figsize=(figsize[0] * len(phases), figsize[1]),
            squeeze=False,
        )

        for i, ph in enumerate(phases):
            ax = axes[0, i]
            ph_hist = [h for h in self.history if h["phase"] == ph]
            rounds = [h["round"] for h in ph_hist]
            ph_names = list(ph_hist[-1]["results"].keys())
            for name in ph_names:
                pts = [(h["round"], h["results"][name]["welfare"])
                       for h in ph_hist if name in h["results"]]
                xs = [r for r, _ in pts]
                welfares = [w for _, w in pts]
                if indexed:
                    # base on the first positive value; a zero-welfare round
                    # (e.g. an all-in-one-good autarky) cannot anchor an index
                    base = next((w for w in welfares if w > 0), None)
                    if base is None:
                        continue
                    welfares = [100.0 * w / base for w in welfares]
                ax.plot(xs, welfares, marker="o", linewidth=2, label=name)
            if indexed:
                ax.axhline(100, color="black", linewidth=0.8, alpha=0.5)
            ax.set_xlabel("Round", fontsize=12)
            ax.set_ylabel(
                "Welfare index (first round of phase = 100)" if indexed
                else "Welfare (utility index)", fontsize=12)
            ax.set_title(
                f"Phase {ph} -- Welfare "
                + ("Indexed" if indexed else "Over Time"),
                fontsize=14, fontweight="bold",
            )
            ax.legend(loc="best", fontsize=10)
            ax.set_xticks(rounds)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    PHASE_NAMES = {1: "Ricardo", 2: "Factors", 3: "Firms", 4: "Export",
                   5: "Money", 6: "Debt", 7: "Rules"}

    def _trajectory_series(self, measure="welfare"):
        """{country: [(round, value)]} for the whole game.

        "welfare": each round's welfare as an index, Round 1 = 100, chained
        round to round and joined flat at each phase change -- a new phase
        changes how welfare is measured, not how well a country lives, so the
        jump between phases is not counted. A round at zero welfare plots at
        zero, and the next round picks the chain up from the last level before it.
        "gains": the board's "vs. autarky" figure, as it was shown.
        """
        out = {}
        for name in self.countries:
            pts, idx, base_w, base_idx, phase = [], 100.0, None, 100.0, None
            for h in self.history:
                res = h["results"].get(name)
                if res is None:
                    continue
                if measure == "gains":
                    g = self.gains_shown(res)
                    if g not in (None, float("inf")):
                        pts.append((h["round"], g))
                    continue
                w = res["welfare"]
                if phase is None or h["phase"] != phase or base_w is None:
                    idx = base_idx                     # first round, or a new phase: join flat
                    phase = h["phase"]
                else:
                    idx = base_idx * w / base_w
                pts.append((h["round"], idx if w > 0 else 0.0))
                if w > 0:
                    base_w, base_idx = w, idx
            out[name] = pts
        return out

    @staticmethod
    def _event_label(shock):
        """A few words for a recorded shock, to label the chart."""
        s = str(shock)
        for start, label in (("Monetary union formed", "union formed"),
                             ("Monetary union dissolved", "union breaks up"),
                             ("Banking bust", "banking bust"),
                             ("Global crisis", "global crisis"),
                             ("Speculative attack", "currency attack"),
                             ("Capital flight", "capital flight"),
                             ("Productivity surge", "productivity surge"),
                             ("IMF bailout", "IMF"),
                             ("Populist", "populist turn"),
                             ("SHOCK", "shock")):
            if s.startswith(start):
                return label
        return " ".join(s.split()[:3])

    def plot_trajectory(self, measure: str = "welfare", figsize=(14, 8.5)):
        """
        The whole game on one projectable figure.

        Top: welfare -- an index, Round 1 = 100, joined flat at each phase
        change (see _trajectory_series) -- or, with measure="gains", the
        board's "vs. autarky" figure round by round.
        Bottom: approval, on the same 0-100 scale all game, with each
        government that fell marked.
        Phases are shaded and named; shocks the game recorded are marked.
        """
        if not self.history:
            print("No rounds to plot.")
            return
        if measure not in ("welfare", "gains"):
            raise ValueError("measure must be 'welfare' or 'gains'")
        series = self._trajectory_series(measure)
        rounds = [h["round"] for h in self.history]
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=figsize, sharex=True,
            gridspec_kw={"height_ratios": [3, 2]})
        colors = {}
        for name, pts in series.items():
            if pts:
                line, = top.plot([r for r, _ in pts], [v for _, v in pts],
                                 marker="o", linewidth=2.5, label=name)
                colors[name] = line.get_color()
        for name in self.countries:
            pts = [(h["round"], h["results"][name]["approval"]["approval"])
                   for h in self.history
                   if name in h["results"] and h["results"][name].get("approval")]
            bottom.plot([r for r, _ in pts], [v for _, v in pts], marker="o",
                        linewidth=2, color=colors.get(name), label=name)
            fell = [(h["round"], h["results"][name]["approval"]["approval"])
                    for h in self.history if name in h["results"]
                    and (h["results"][name].get("approval") or {}).get("government_fell")]
            if fell:
                bottom.scatter([r for r, _ in fell], [v for _, v in fell], marker="X",
                               s=170, color=colors.get(name), edgecolor="black",
                               zorder=5)

        # phases: alternating bands, named across the top
        spans = []
        for h in self.history:
            if spans and spans[-1][0] == h["phase"]:
                spans[-1][2] = h["round"]
            else:
                spans.append([h["phase"], h["round"], h["round"]])
        for i, (ph, a, b) in enumerate(spans):
            for ax in (top, bottom):
                if i % 2 == 0:
                    ax.axvspan(a - 0.5, b + 0.5, color="#000000", alpha=0.05, lw=0)
            top.text((a + b) / 2, 1.01, f"{ph} {self.PHASE_NAMES.get(ph, '')}",
                     transform=top.get_xaxis_transform(), ha="center",
                     va="bottom", fontsize=11, fontweight="bold", color="#444444")

        # shocks the game recorded before each round
        for h in self.history:
            shocks = h.get("shocks_before") or []
            if not shocks:
                continue
            labels = []
            for s in shocks:
                lab = self._event_label(s)
                if lab not in labels:
                    labels.append(lab)
            for ax in (top, bottom):
                ax.axvline(h["round"] - 0.5, color="#8a1c1c", linestyle=":",
                           linewidth=1.6, alpha=0.8)
            top.text(h["round"] - 0.45, 0.97, " + ".join(labels),
                     transform=top.get_xaxis_transform(), rotation=90,
                     ha="left", va="top", fontsize=9.5, color="#8a1c1c")

        if measure == "gains":
            top.axhline(0, color="black", linewidth=0.8, alpha=0.6)
            top.set_ylabel("vs. autarky (%)", fontsize=13)
        else:
            top.axhline(100, color="black", linewidth=0.8, alpha=0.6)
            top.set_ylabel("Welfare (Round 1 = 100,\njoined at phase changes)",
                           fontsize=13)
        bottom.set_ylabel("Approval", fontsize=13)
        bottom.set_ylim(0, 100)
        bottom.set_xlabel("Round", fontsize=13)
        bottom.set_xticks(rounds)
        # One legend, in the approval panel's empty top band (approval rarely
        # reaches 80), where it can't sit on a line.
        if any((h["results"][n].get("approval") or {}).get("government_fell")
               for h in self.history for n in h["results"]):
            bottom.scatter([], [], marker="X", s=120, color="#999999",
                           edgecolor="black", label="government fell")
        bottom.legend(loc="upper center", fontsize=11, framealpha=0.9,
                      ncol=len(self.countries) + 1)
        for ax in (top, bottom):
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=11)
        top.set_title(f"The game so far: Rounds {rounds[0]}-{rounds[-1]}",
                      fontsize=16, fontweight="bold", pad=26)
        plt.tight_layout()
        plt.show()

    def plot_production(self, round_num: int = None, figsize=(10, 5)):
        """Grouped bar chart of production by country."""
        if not self.history:
            print("No rounds to plot.")
            return

        rd = (
            self.history[-1] if round_num is None
            else self.history[round_num - 1]
        )
        res = rd["results"]
        names = list(self.countries.keys())

        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(len(names))
        width = 0.8 / len(self.goods)

        for i, good in enumerate(self.goods):
            values = [res[n]["production"].get(good, 0) for n in names]
            offset = (i - len(self.goods) / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=good.capitalize())

        ax.set_xlabel("Country", fontsize=12)
        ax.set_ylabel("Output", fontsize=12)
        ax.set_title(
            f"Round {rd['round']} -- Production",
            fontsize=14, fontweight="bold",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.show()

    def plot_gains_from_trade(self, figsize=(10, 5)):
        """Bar chart: who benefits from trade (latest round)."""
        if not self.history:
            print("No rounds to plot.")
            return

        rd = self.history[-1]
        res = rd["results"]
        names = list(self.countries.keys())
        gains = [self.gains_shown(res[n]) for n in names]
        colors = ["#2ecc71" if g >= 0 else "#e74c3c" for g in gains]

        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(names, gains, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_ylabel("Gains from Trade (%)", fontsize=12)
        ax.set_title(
            f"Round {rd['round']} -- Who Benefits from Trade?",
            fontsize=14, fontweight="bold",
        )
        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.show()

    # Colorblind-safe palette (Wong 2011, Nat Methods). Reused by all the
    # spatial plots so cloth/wine/machinery have consistent colors throughout.
    _GOOD_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#F0E442"]

    def _good_color_map(self):
        return {g: self._GOOD_PALETTE[i % len(self._GOOD_PALETTE)]
                for i, g in enumerate(self.goods)}

    def _country_layout(self, radius=1.0):
        """Even circular layout. Country 0 at the bottom (-y), going clockwise."""
        names = list(self.countries.keys())
        n = len(names)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False) - np.pi / 2
        return {c: (float(radius * np.cos(a)), float(radius * np.sin(a)))
                for c, a in zip(names, angles)}

    def _draw_country_labels(self, ax, pos, fontsize=12):
        """Country names as text with bbox; no scatter dot."""
        for c, (x, y) in pos.items():
            ax.text(
                x, y, c,
                ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#222222",
                bbox=dict(
                    boxstyle="round,pad=0.45",
                    facecolor="white",
                    edgecolor="#444444",
                    linewidth=1.4,
                ),
                zorder=5,
            )

    def _trade_flows(self, trades, pos):
        """{(from, to, good): quantity received} for one round's trades.
        Trades that move the same good the same way are one flow; a ring
        payment, with nothing sent back, has only its outbound leg."""
        flows = {}
        for t in trades:
            legs = [(t["exporter"], t["importer"], t["good_out"],
                     t["qty_out_received"])]
            if t["qty_in_sent"] > 0:
                legs.append((t["importer"], t["exporter"], t["good_in"],
                             t["qty_in_received"]))
            for src, dst, good, qty in legs:
                if src in pos and dst in pos and qty > 0:
                    flows[src, dst, good] = flows.get((src, dst, good), 0.0) + qty
        return flows

    def _flow_lane(self, flows, src, dst, good):
        """A flow's lane among the goods going from src to dst: 0 for the
        first in the game's order of goods, 1 for the next, and so on."""
        rank = {g: i for i, g in enumerate(self.goods)}
        key = (rank.get(good, len(rank)), good)
        return sum(1 for (s, d, g) in flows
                   if (s, d) == (src, dst) and (rank.get(g, len(rank)), g) < key)

    def plot_trade_network(self, round_num: int = None, figsize=(10, 8)):
        """
        Network diagram of trade flows for one round.
        - Countries laid out evenly on a circle (text labels, no dots).
        - One curved arrow per good per direction: trades that move the same
          good the same way add up. When one country sends another several
          goods, their arrows run side by side, so none hides another.
        - Arrow color = good (colorblind-safe Wong palette); arrow width
          is proportional to the received quantity (post-tariff).
        Projectable for classroom debrief — students see hubs vs. periphery,
        and the visual shrinks when tariffs hit.
        """
        if not self.history:
            print("No rounds to plot.")
            return
        rd = (
            self.history[-1] if round_num is None
            else self.history[round_num - 1]
        )
        trades = rd.get("trades_executed", [])

        pos = self._country_layout(radius=1.0)
        good_colors = self._good_color_map()

        fig, ax = plt.subplots(figsize=figsize)
        self._draw_country_labels(ax, pos)

        if not trades:
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(-1.4, 1.4)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(
                f"Round {rd['round']} — No trades this round",
                fontsize=13, fontweight="bold",
            )
            plt.tight_layout()
            plt.show()
            return

        flows = self._trade_flows(trades, pos)
        # Width normalization (received quantity, post-tariff)
        max_qty = max(flows.values(), default=1.0) or 1.0

        LANE = 0.09   # gap between side-by-side arrows (the circle's radius is 1)
        for (src, dst, good), qty in flows.items():
            # An arc bulges to the right of its direction of travel, so the
            # two directions between a pair curve apart. A second or third
            # good going the same way is the same arc moved further out to
            # that side: parallel to the first, never on top of it.
            (x0, y0), (x1, y1) = pos[src], pos[dst]
            dx, dy = x1 - x0, y1 - y0
            length = float(np.hypot(dx, dy)) or 1e-9
            off = LANE * self._flow_lane(flows, src, dst, good)
            ox, oy = off * dy / length, -off * dx / length
            ax.annotate(
                "", xy=(x1 + ox, y1 + oy), xytext=(x0 + ox, y0 + oy),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=good_colors.get(good, "gray"),
                    lw=max(0.8, 5.5 * qty / max_qty),
                    mutation_scale=22,            # arrowhead size
                    connectionstyle="arc3,rad=0.18",
                    shrinkA=32, shrinkB=32,       # buffer around text bbox
                    alpha=0.92,
                ),
                zorder=2,
            )

        # Legend
        from matplotlib.lines import Line2D
        legend = [
            Line2D([0], [0], color=c, lw=4, label=g.capitalize())
            for g, c in good_colors.items()
        ]
        ax.legend(handles=legend, loc="upper right", fontsize=11,
                  frameon=True, framealpha=0.95, title="Good")

        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.4, 1.4)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            f"Round {rd['round']} — Trade Flows  "
            f"(arrow width ∝ received quantity, post-tariff)",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()
        plt.show()

    def plot_firm_locations(self, figsize=(11, 9)):
        """
        MNC location map (Phase 3+). Each firm shown as a colored disk near
        its host country; color by industry, size by productivity.

        Use this after each Phase 3+ round to see where firms cluster
        and how relocations shift the map.
        """
        if not self.firms:
            print("No firms loaded. Run upgrade_to_phase3() first.")
            return

        pos = self._country_layout(radius=1.0)
        good_colors = self._good_color_map()

        # Productivity → marker size (scatter `s` units)
        def prod_size(p):
            # 0.7 -> 220, 1.0 -> 340, 1.3 -> 460
            return max(140, 80 + 280 * p)

        fig, ax = plt.subplots(figsize=figsize)
        self._draw_country_labels(ax, pos)

        # Group firms by host
        by_host = {c: [] for c in pos}
        for fid in self.firms:
            host = self.firms[fid]["host"]
            if host in by_host:
                by_host[host].append(fid)

        # For each country, place firms in an outward arc
        for c, (x, y) in pos.items():
            firms_here = by_host[c]
            if not firms_here:
                continue
            r = float(np.hypot(x, y)) or 1e-9
            # Outward unit vector + perpendicular for arc spread
            ux, uy = x / r, y / r
            px, py = -uy, ux
            offset_r = 0.30
            k = len(firms_here)
            for i, fid in enumerate(firms_here):
                cfg = self.firm_config[fid]
                spread = (i - (k - 1) / 2) * 0.18
                fx = x + ux * offset_r + px * spread
                fy = y + uy * offset_r + py * spread
                sz = prod_size(cfg["productivity"])
                ax.scatter(
                    fx, fy, s=sz,
                    c=good_colors.get(cfg["industry"], "gray"),
                    alpha=0.9, edgecolors="black", linewidths=1.2,
                    zorder=3,
                )
                ax.text(
                    fx, fy, fid, fontsize=9, ha="center", va="center",
                    color="white", fontweight="bold", zorder=4,
                )

        # Two legends: industry color and productivity size
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        ind_legend = [
            Patch(facecolor=good_colors[g], edgecolor="black", label=g.capitalize())
            for g in self.goods
        ]
        size_legend = [
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#777777", markeredgecolor="black",
                   markersize=14, label="HIGH (1.3)"),
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#777777", markeredgecolor="black",
                   markersize=11, label="MED  (1.0)"),
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#777777", markeredgecolor="black",
                   markersize=8,  label="LOW  (0.7)"),
        ]
        leg1 = ax.legend(handles=ind_legend, loc="upper right",
                         fontsize=11, title="Industry", frameon=True)
        ax.add_artist(leg1)
        ax.legend(handles=size_legend, loc="lower right",
                  fontsize=11, title="Productivity", frameon=True)

        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-1.55, 1.55)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            "MNC Locations  (color = industry, size = productivity)",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()
        plt.show()

    def plot_currency_health(self, figsize=(11, 6)):
        """
        Two-panel time series across Phase 5 rounds:
          left  = FX index (depreciation factor) per country
          right = stress level per country
        Crisis rounds show as sharp drops in the FX index.
        """
        mon_rounds = [h for h in self.history if h.get("phase", 0) >= 5]
        if not mon_rounds:
            print("No Phase 5 rounds to plot yet.")
            return
        names = list(self.countries.keys())
        rounds = [h["round"] for h in mon_rounds]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        for name in names:
            fx = [h["results"][name]["monetary"]["depreciation_factor"]
                  for h in mon_rounds]
            st = [h["results"][name]["monetary"]["stress"]
                  for h in mon_rounds]
            ax1.plot(rounds, fx, marker="o", linewidth=2, label=name)
            ax2.plot(rounds, st, marker="s", linewidth=2, label=name)

        ax1.axhline(y=1.0, color="black", linewidth=0.8, alpha=0.5)
        ax1.set_xlabel("Round", fontsize=12)
        ax1.set_ylabel("FX index (1.00 = par)", fontsize=12)
        ax1.set_title("Currency strength", fontsize=13, fontweight="bold")
        ax1.set_xticks(rounds)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", fontsize=9)

        ax2.axhline(y=2, color="#c0392b", linewidth=0.8, alpha=0.6,
                    linestyle="--", label="crisis threshold")
        ax2.set_xlabel("Round", fontsize=12)
        ax2.set_ylabel("Trilemma stress", fontsize=12)
        ax2.set_title("Stress accumulation", fontsize=13, fontweight="bold")
        ax2.set_xticks(rounds)
        ax2.set_yticks([0, 1, 2])
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best", fontsize=9)

        plt.tight_layout()
        plt.show()

    # ── Country briefs ────────────────────────────────────────────

    def print_country_briefs(self):
        """Print country endowments and comparative advantage hints."""
        print(f"\n{'':=<65}")
        print(f"  COUNTRY BRIEFS  --  Phase {self.phase}")
        print(f"{'':=<65}\n")

        for name, config in self.countries.items():
            print(f"  {name}")
            print(f"  {config.get('description', '')}")

            if self.phase == 1:
                print(f"  Labor: {config['labor']} workers")
                prods = ", ".join(
                    f"{g} = {config['productivity'][g]}"
                    for g in self.goods
                )
                print(f"  Productivity: {prods}")

                # Opportunity costs (2-good case)
                if len(self.goods) == 2:
                    g0, g1 = self.goods
                    opp = config["productivity"][g0] / config["productivity"][g1]
                    print(
                        f"  Opportunity cost: 1 {g1} = {opp:.2f} {g0} foregone"
                    )
            else:
                print(f"  Labor: {config['labor']}  |  Capital: {config['capital']}")
                ratio = config["capital"] / config["labor"]
                print(f"  K/L ratio: {ratio:.2f}")

            print()

    # ── Firm roster + firm forms (Phase 3+) ───────────────────────

    def print_firm_roster(self):
        """Display the MNC roster: firm IDs, varieties, hosts, productivity."""
        if not self.firms:
            print("No firms loaded. Run upgrade_to_phase3() first.")
            return
        print(f"\n{'':=<70}")
        print(f"  MNC ROSTER  --  {len(self.firms)} firms")
        print(f"{'':=<70}")
        print(
            f"  {'ID':4s}{'Variety':10s}{'Industry':11s}{'Host':10s}"
            f"{'Prod.':>7s}{'Max scale':>11s}{'Unit cost':>11s}   Owner(s)"
        )
        print(f"  {'-'*76}")
        for fid, cfg in self.firm_config.items():
            host = self.firms[fid]["host"]
            owners = ", ".join(self.firms[fid].get("owners", [])) or "--"
            print(
                f"  {fid:4s}{cfg['variety']:10s}{cfg['industry']:11s}"
                f"{host:10s}{cfg['productivity']:7.1f}"
                f"{cfg['max_scale']:11.0f}{cfg['unit_cost']:11.2f}   {owners}"
            )
        print(f"\n  Productivity tiers: HIGH=1.3, MED=1.0, LOW=0.7")
        print(f"  Owner is always a student from a DIFFERENT country.\n")

    def print_firm_decision_forms(self, round_num: int = None):
        """Printable decision form per firm for MNC owners."""
        if not self.firms:
            print("No firms loaded.")
            return
        rnd = (self.round_num + 1) if round_num is None else round_num
        for fid, cfg in self.firm_config.items():
            host = self.firms[fid]["host"]
            cumprof = self.firms[fid]["cumulative_profit"]
            print(f"+{'-'*55}+")
            header = f"|  ROUND {rnd} -- FIRM {fid} ({cfg['variety']})"
            print(f"{header:<56s}|")
            print(f"+{'-'*55}+")
            line = (
                f"|  Industry: {cfg['industry']}   "
                f"Productivity: {cfg['productivity']}"
            )
            print(f"{line:<56s}|")
            line = (
                f"|  Current host: {host}   "
                f"Cumulative profit: {cumprof:.1f}"
            )
            print(f"{line:<56s}|")
            line = (
                f"|  Max scale: {cfg['max_scale']}   "
                f"Unit cost: {cfg['unit_cost']:.2f}"
            )
            print(f"{line:<56s}|")
            print(f"|{' '*55}|")
            line = f"|  SCALE (0-{cfg['max_scale']}): ______"
            print(f"{line:<56s}|")
            line = f"|  RELOCATE TO: ___________  (blank = stay)"
            print(f"{line:<56s}|")
            if self.phase >= 4:
                line = (
                    f"|  EXPORT? (Y/N, fixed cost "
                    f"{cfg['fixed_export_cost']:.0f}): _____"
                )
                print(f"{line:<56s}|")
            print(f"+{'-'*55}+")
            print()

    # ── Paper form generator ──────────────────────────────────────

    def print_decision_forms(self, round_num: int = None):
        """Print paper decision forms for each country."""
        rnd = (self.round_num + 1) if round_num is None else round_num
        names = list(self.countries.keys())

        for name in names:
            config = self.countries[name]
            print(f"+{'-'*55}+")
            print(f"|  ROUND {rnd} -- {name:40s}|")
            print(f"+{'-'*55}+")

            if self.phase == 1:
                line = f"|  Labor endowment: {config['labor']} workers"
                print(f"{line:<56s}|")
                prods = ", ".join(
                    f"{g}={config['productivity'][g]}" for g in self.goods
                )
                line = f"|  Productivity: {prods}"
                print(f"{line:<56s}|")
                print(f"|{' '*55}|")
                line = f"|  PRODUCTION (must sum to {config['labor']})"
                print(f"{line:<56s}|")
                for g in self.goods:
                    line = f"|    {g.capitalize():15s} workers: ________"
                    print(f"{line:<56s}|")
            else:
                line = f"|  Labor: {config['labor']}  Capital: {config['capital']}"
                print(f"{line:<56s}|")
                print(f"|{' '*55}|")
                line = f"|  PRODUCTION -- Labor (must sum to {config['labor']})"
                print(f"{line:<56s}|")
                for g in self.goods:
                    line = f"|    {g.capitalize():15s} workers: ________"
                    print(f"{line:<56s}|")
                line = f"|  PRODUCTION -- Capital (must sum to {config['capital']})"
                print(f"{line:<56s}|")
                for g in self.goods:
                    line = f"|    {g.capitalize():15s} capital: ________"
                    print(f"{line:<56s}|")

            print(f"|{' '*55}|")
            line = f"|  TARIFFS (0-100%)"
            print(f"{line:<56s}|")
            for partner in names:
                if partner != name:
                    for g in self.goods:
                        line = f"|    {g.capitalize()} from {partner}: _______%"
                        print(f"{line:<56s}|")

            print(f"|{' '*55}|")
            line = f"|  TRADE OFFERS"
            print(f"{line:<56s}|")
            line = f"|  We offer ____ units of ________"
            print(f"{line:<56s}|")
            line = f"|  to ____________"
            print(f"{line:<56s}|")
            line = f"|  in exchange for ____ units of ________"
            print(f"{line:<56s}|")
            line = f"|  (use back of sheet for additional offers)"
            print(f"{line:<56s}|")
            print(f"+{'-'*55}+")
            print()

    # ── Narrative prompt for local LLM ────────────────────────────

    def generate_narrative_prompt(self, round_num: int = None) -> str:
        """
        Generate a prompt for a local LLM (Llama, Gemma, etc.)
        to produce country briefings.

        Usage:
            prompt = sim.generate_narrative_prompt()
            # Feed to ollama, transformers pipeline, etc.
        """
        rd = (
            self.history[-1] if round_num is None
            else self.history[round_num - 1]
        )
        res = rd["results"]
        names = list(self.countries.keys())

        data_block = []
        for name in names:
            r = res[name]
            entry = f"  {name}:\n"
            entry += f"    Production: {r['production']}\n"
            entry += f"    Consumption: {r['consumption']}\n"
            entry += f"    Welfare: {r['welfare']:.1f}\n"
            entry += f"    Gains from trade: {self.gains_shown(r):+.1f}%\n"
            if "factor_prices" in r:
                fp = r["factor_prices"]
                entry += f"    Avg wage: {fp['avg_wage']:.2f}, "
                entry += f"Avg return to capital: {fp['avg_capital_return']:.2f}\n"
            data_block.append(entry)

        trade_block = (
            "\n".join(rd["trade_log"]) if rd["trade_log"]
            else "  No trades."
        )

        prompt = dedent(f"""\
        You are a narrator for a classroom simulation of the international
        political economy. Students play as countries making trade decisions.

        Write a short (100-150 word) briefing for EACH country after Round {rd['round']}.
        The tone should be like a news dispatch -- vivid, concrete, with
        political texture (mention lobbies, public opinion, strategic concerns).
        Reference the actual numbers but embed them in narrative.

        ROUND {rd['round']} DATA:

        {chr(10).join(data_block)}
        TRADES:
        {trade_block}

        Write one briefing per country, labeled clearly. Keep each under 150 words.
        """)
        return prompt

    # ── Save / load state ─────────────────────────────────────────

    def get_state(self) -> dict:
        """Export full simulation state as a JSON-serializable dict."""
        return {
            "countries": self.countries,
            "goods": self.goods,
            "phase": self.phase,
            "round_num": self.round_num,
            "history": self.history,
            # Phase 3+ state
            "firm_config": self.firm_config,
            "firms": self.firms,
            "world_prices": self.world_prices,
            "variety_rho": self.variety_rho,
            # Phase 4+ state
            "mnc_tax_revenue": self.mnc_tax_revenue,
            "reserve_currency_holder": self.reserve_currency_holder,
            "reserve_rule": self.reserve_rule,
            "challenge_rule": self.challenge_rule,
            # Populist governments serve a counted term (populist_rounds_left,
            # inside `countries`); a save without this flag pre-dates the count.
            "populist_terms": True,
            # Phase 5+ state (monetary fields live inside `countries`)
            "monetary_unions": self.monetary_unions,
            # Phase 7+ state (WTO/binding fields live inside `countries`)
            "hegemon": self.hegemon,
            "hegemon_provides": self.hegemon_provides,
            "_pending_global_crisis": self._pending_global_crisis,
            "final_round": self.final_round,
        }

    @classmethod
    def from_state(cls, state: dict) -> "IPESimulation":
        """Restore simulation from saved state. Backward compatible with
        saves that pre-date Phase 3/4/5."""
        sim = cls(state["countries"], state["goods"], state["phase"])
        sim.round_num = state["round_num"]
        sim.history = state["history"]
        # Phase 3+ fields (optional for backward compat)
        sim.firm_config = state.get("firm_config", {})
        sim.firms = state.get("firms", {})
        sim.world_prices = state.get("world_prices", dict(WORLD_PRICES))
        sim.variety_rho = state.get("variety_rho", VARIETY_RHO)
        # Phase 4+ fields
        sim.mnc_tax_revenue = state.get("mnc_tax_revenue", {})
        sim.reserve_currency_holder = state.get("reserve_currency_holder", None)
        # Saved before the rule was recorded: the term began under "gains".
        sim.reserve_rule = state.get("reserve_rule", "gains")
        sim.challenge_rule = state.get("challenge_rule", CHALLENGE_RULE)
        # Phase 5+ fields
        sim.monetary_unions = state.get("monetary_unions", {})
        # Phase 7+ fields
        sim.hegemon = state.get("hegemon", None)
        sim.hegemon_provides = state.get("hegemon_provides", True)
        sim._pending_global_crisis = state.get("_pending_global_crisis", None)
        sim.final_round = state.get("final_round", None)
        if not state.get("populist_terms"):
            sim._date_populist_terms()
        return sim
