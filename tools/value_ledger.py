"""Catch a superseded copy of a claim the registry already checks elsewhere.

`numbers_check` asks whether the correct value of a registered claim appears in
that claim's scope. It never asked whether a *stale* copy of the same claim sits
somewhere else in the same file, so a paragraph could keep quoting last month's
headline while the table beside it carried this month's and every gate stayed
green. The fourth review found eight such copies at once.

`stale_check` covers the same ground but its list is curated by hand, which
means it only catches what somebody remembered to write down after a re-run.

This closes the loop mechanically. The ledger records what every registered tag
evaluated to the last time it was updated. When a value moves, the old one is
filed as superseded for that tag, and from then on the gate refuses to let it
reappear in that tag's file.

    python tools/value_ledger.py            # gate: no superseded value present
    python tools/value_ledger.py --update   # after a reland, record the move

A superseded value that is also a live number of some other quantity is a false
positive. Retire it with a reason in EXEMPT below, the way `stale_check` does,
rather than by deleting the ledger entry.
"""

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = Path(__file__).with_name("value_ledger.json")

sys.path.insert(0, str(Path(__file__).parent))
import numbers_check as nc                                    # noqa: E402

# (tag, superseded value, why it is not damage). Each of these is a value that
# moved for its own claim and is simultaneously a live number of something else
# in the same file, so the gate cannot tell them apart by value alone.
EXEMPT: list[tuple[str, str, str]] = [
    # Owner D22 (2026-12-12): values that moved to their 20-seed reading and that
    # are also live numbers of other quantities in the same file (each occurrence
    # checked by hand).
    ("wear.det_tenweek", "3.48",
     "3.48 in results.tex is the day-seed standard deviation of the battery's "
     "shoulder-week value in Table tab:summary (-4.36 +/- 3.48)"),
    ("price.scale_lo_committed", "39",
     "39 in sweeps.tex is ENCORE's committed depth on the 51-day PAI profile "
     "in the workload-trace table tab:seren (ENCORE (B4) & 2.30 & 39 & 122)"),
    ("travel.price_q_lo", "39",
     "39 in results.tex appears only inside other quantities (39.2 in the "
     "kappa table, 39.07 as a standard deviation in Table tab:summary)"),
    # Revision r1 (APEN-D-26-20356): two old short decimals collide with new live
    # numbers in results.tex. Each was checked against every occurrence there.
    ("lp.ms_median_results", "2.51",
     "2.51 in results.tex is the mean 2025 ECRS price ($2.51/MWh) of the "
     "full-year replay; the LP timing moved to the Supplementary Material"),
    ("travel.negdays_20MW", "2.8",
     "2.8 in results.tex is the shortfall rate at the strict delivery level "
     "(2.8 to 18.4%) of the risk-level paragraph, not a loss-making share"),
    # Precision moves recorded at the 2026-12-11 update (the prose now rounds; the
    # value is unchanged). Checked against every occurrence in the file.
    ("priced.base_committed", "122.2",
     "122.2 is the same committed depth printed at one decimal in the kappa table "
     "of sweeps.tex (its column precision); the prose rounds it to 122"),
    ("replay.safety_max_K", "0.5",
     "0.5 in results.tex is the delivery level eps_d = 0.5 of the risk-level "
     "paragraph; the deepest in-set excursion is printed as 0.54"),
    # The obligation-centred drying charge used to leave market value at $7.45,
    # which is also the ten-week market value itself and appears throughout
    # results.tex as that. The gate cannot tell one $7.45 from another.
    ("drying.mv_committed", "7.45",
     "7.45 is the live ten-week market value, a different quantity"),
    # The obligation-centred drying charge used to be exactly zero, which is
    # also what the safety clause's upper-clip removal U is, and U is printed
    # in the clip-diagnostics table on the same page.
    ("drying.cost_committed", "0.000",
     "0.000 is the safety clause's upper-clip removal, a different quantity"),
    # The safety clause's slack used to read 0.0019 under the aggregation the
    # fifth review corrected. The same four digits are the live value of
    # clip.dl_interior, the slack a single interior recursion would have
    # claimed, and the corrected paragraph prints it two lines above.
    ("clip.sa_slack", "0.0019",
     "0.0019 is the live clip.dl_interior, a different quantity in the same "
     "paragraph"),
    # Three short decimals that collide with unrelated live numbers in their
    # own file. Each was checked against every occurrence in that file before
    # being retired here.
    ("travel.negdays_1MW", "8.9",
     "8.9 in results.tex is the robust budget's value gain in percent and a "
     "seed standard deviation in the summary table, not a loss-making share"),
    ("scale.negdays_20MW", "2.8",
     "2.8 in sweeps.tex is the calibrated-bound range across the four "
     "climates, written as a multiple"),
    ("scale.violdays_1MW", "0.3",
     "0.3 in sweeps.tex is the delivery budget the whole supplement is "
     "offered under"),
    # The intra-step comparison moved when its producer was written, and both
    # of its old readings collide with live values elsewhere in their file.
    ("abl.marksonly_intrastep_K", "0.40",
     "0.40 in sweeps.tex is the excursion depth of the kappa=0.75 row of the "
     "volatility table, a different quantity"),
    ("drift.dew_ratio", "0.99",
     "0.99 in coverage_props.tex is the upper end of the working level's "
     "operating range, a different quantity"),
]


def current() -> dict[str, dict]:
    """Every registered tag, its file, and what it evaluates to now."""
    out = {}
    for entry in nc.REGISTRY:
        tag, sec, expr, fmt = entry[0], entry[1], entry[2], entry[3]
        try:
            out[tag] = {"file": sec,
                        "value": fmt.format(float(eval(expr, dict(nc.ENV))))}
        except Exception:
            # A tag whose artifact is missing is `numbers_check`'s problem, not
            # this gate's. Skipping it here keeps one failure in one place.
            continue
    return out


def load() -> dict:
    if not LEDGER.exists():
        return {}
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def update() -> int:
    old, new = load(), current()
    moved = 0
    for tag, rec in new.items():
        prev = old.get(tag, {})
        sup = list(prev.get("superseded", []))
        if prev.get("value") is not None and prev["value"] != rec["value"]:
            if prev["value"] not in sup:
                sup.append(prev["value"])
            moved += 1
            print(f"  {tag}: {prev['value']} -> {rec['value']}")
        rec["superseded"] = sup
    LEDGER.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(f"{len(new)} tag(s) recorded; {moved} moved this update")
    return 0


def check() -> int:
    led, now = load(), current()
    if not led:
        print("no ledger yet; run with --update once the numbers are landed")
        return 0
    exempt = {(t, v) for t, v, _ in EXEMPT}
    texts, hits = {}, []
    for tag, rec in led.items():
        live = now.get(tag, {}).get("value")
        sec = rec["file"]
        for old in rec.get("superseded", []):
            if old == live or (tag, old) in exempt:
                continue
            texts.setdefault(sec, nc.section_text(sec))
            pat = (nc.token_pattern(old)
                   if sec in nc.PLAIN_TEXT_FILES or len(old) >= 4
                   else nc.strict_pattern(old))
            if re.search(pat, texts[sec]):
                hits.append(f"  SUPERSEDED  {tag:30s} {old:>9s} still in "
                            f"{sec} (now {live})")
    for h in hits:
        print(h)
    print(f"{len(led)} tag(s) in the ledger; {len(hits)} superseded value(s) "
          f"still present, {len(EXEMPT)} exemption(s) live")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(update() if "--update" in sys.argv else check())
