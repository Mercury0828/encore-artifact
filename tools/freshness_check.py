"""Gate 12: no reported number may rest on an artifact older than its own code.

The other gates read the manuscript against the artifacts. All of them pass when
the text faithfully quotes a file that nobody re-ran, which is how a portfolio
result written before the metric it reports stayed in the paper through nine
rounds of checking. Text-versus-artifact was never the missing comparison.
Artifact-versus-code was.

This reads the number registry for every artifact path it consults, works out
which sources decide that artifact's contents, and asks which of them were
modified after the run that wrote it. The dependency set is the producing
experiment plus the `encore` modules it imports, transitively, plus the plant
configuration. A source in another phase's experiment does not count, which is
what makes the answer worth reading.

Sources whose change cannot move a number are declared below with the reason,
the same way the value ledger declares its exemptions. Each entry is a claim
about the current diff, not a permanent pass. An undeclared source that
post-dates an artifact it decides is a failure.

Usage:
    python tools/freshness_check.py
"""

from __future__ import annotations

import ast
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
EXPS = REPO / "experiments"

# Artifacts whose producing experiment does not share their results directory.
PRODUCER_OVERRIDE = {
    # Owner D22 (2026-12-12). The price-level collector reads certificate files by
    # their prefix and writes none of them; these two come off the main replay.
    "results/phase6/certificate_validity_jobaware_eps03_aci_sel.json":
        ("phase6_F2_table.py",),
    "results/phase6/certificate_validity_jobaware_eps03_aci_sel_ps0p56_s5.json":
        ("phase6_F2_table.py",),
    # E4 ledgers collected from the replay runs (rev_collect copies phase6 outputs).
    "results/revision_r1/E4/metrics_20seed_jobaware_eps03_aci_sel.csv":
        ("phase6_F2_table.py", "rev_collect.py"),
    "results/revision_r1/E4/metrics_20seed_jobaware_eps03_aci_sel_persistpx.csv":
        ("phase6_F2_table.py", "rev_collect.py"),
    # Break-even per price level (E5 add-on, read at 20 seeds since the E8 amendment).
    "results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv":
        ("rev_E5_pricescale.py",),
    # E1/E2 start-error ledger (registered amendment of 2026-12-11): the premise
    # classification is written by the analysis script from the hooked re-run.
    "results/revision_r1/E1/e12_modeA.csv": ("rev_E12_modeA.py",),
    "results/revision_r1/E2/e12_modeA.csv": ("rev_E12_modeA.py",),
    "results/phase6/activation_lp_timing.json": ("phase16b_activation_lp.py",),
    # Two scripts write files whose names begin `certificate_validity`, and a
    # prefix cannot tell them apart. The full-year variant comes off the main
    # replay under a year configuration, never off the price-level sweep.
    "results/phase6/certificate_validity_jobaware_eps03_aci_sel_yr_s5.json":
        ("phase6_F2_table.py",),
    "results/phase6/main_table_jobaware_eps03_aci_sel_yr_s5.csv":
        ("phase6_F2_table.py",),
    # The revision's summaries sit one directory deeper (results/revision_r1/E<n>/),
    # which the directory-and-name attribution below does not reach.
    "results/revision_r1/E1/e12_breakeven.csv": ("rev_E12_breakeven.py",),
    "results/revision_r1/E1/e1_annual.csv": ("rev_E12_summary.py",),
    "results/revision_r1/E1/e1_quarters.csv": ("rev_E12_summary.py",),
    "results/revision_r1/E2/e2_annual.csv": ("rev_E12_summary.py",),
    "results/revision_r1/E3/e3_summary.csv": ("rev_E3_summary.py",),
    "results/revision_r1/E3/e3_exposure.csv": ("rev_E3_summary.py",),
    "results/revision_r1/E3/e3_minoffer.csv": ("rev_E3_minoffer.py",),
    "results/revision_r1/E3/e3_pooled.csv": ("rev_E3_pooled.py",),
    "results/revision_r1/E9/e9_summary.csv": ("rev_E9_summary.py",),
    "results/revision_r1/figs/day_trace_summary.json": ("paper_ae_figures.py",),
    "results/revision_r1/figs/envelope_nominal.json": ("rev_envelope_nominal.py",),
}

# Changes that cannot move a reported number, with the reason each is here.
EXEMPT = {
    "src/encore/tighten/mondrian.py":
        "adds per-block projection accumulators to the level recursion and "
        "reads them back; the level itself, the offset, and the score are "
        "computed exactly as before, so an artifact written earlier holds the "
        "numbers it would hold now",
    "src/encore/tighten/provider.py":
        "resets those accumulators per facility in fresh(); the state the "
        "provider hands the calibration is unchanged",
    "experiments/phase15b_realization.py":
        "records the pump draw alongside the trajectory it already resolved "
        "and adds one check over it; the trajectory is unchanged",
    "experiments/phase31_sweep_tables.py":
        "emits table bodies from artifacts already written and computes no "
        "quantity of its own",
    "src/encore/utils/provenance.py":
        "writes the manifest beside an output and refuses a run whose "
        "construction the file name cannot express; it decides whether a file "
        "is written, never what is in it",
    "experiments/phase6_F2_table.py":
        "adds the two projection records to the certificate it already wrote; "
        "the replay, the offering, and the certificate assertions are "
        "unchanged; revision r1 adds knobs (call model, duration, deployment "
        "cap, tank, seed set, period, year, extra outputs) whose defaults leave "
        "every reported run unchanged (E0 regression; split = unsplit to 5.7e-14)",
    # Revision r1 (APEN-D-26-20356). Each change below is off by default or adds
    # inputs under new names; the E0 regression reproduces the submitted
    # headline table bit-for-bit with all of them present.
    "src/encore/control/fallback.py":
        "adds an optional cooling-power floor (p_floor_W, default None) used only "
        "under ENCORE_RESP_CAP; with the default the simulated hour is unchanged",
    "src/encore/market/dayrun.py":
        "passes the ECRS deployment floor when ENCORE_RESP_CAP > 0 (default 0); "
        "with the default the day is simulated exactly as before",
    "src/encore/data/loaders.py":
        "reads the 2025-2026 price and weather files for delivery dates from 2025 "
        "on; dates in 2023-2024 read the submission's files unchanged (E4's causal "
        "run reproduces E0 bit-for-bit)",
    "src/encore/data/residuals.py":
        "adds the acme_seren and paitrim traces under new names; the existing "
        "traces and their residuals are unchanged",
    "src/encore/data/price_forecast.py":
        "adds information modes (noise10/25/50, persist) under new names; the "
        "causal and perfect modes are unchanged",
    "experiments/phase16_risk_pareto.py":
        "a run restricted to part of the grid carries the grid in its file name; "
        "the default full grid keeps its name and its numbers",
    "experiments/rev_E5_breakeven.py": "reads results/phase6 ledgers and writes only under results/revision_r1/E5",
    "experiments/rev_E5_pricescale.py": "reads results/phase6 ledgers and writes only under results/revision_r1/E5",
    "experiments/rev_collect.py": "copies finished outputs into results/revision_r1 and summarizes them; it never writes results/phase6",
    "experiments/rev_table7.py": "reads results/phase6 ledgers and writes only under results/revision_r1",
    "experiments/rev_E6_collect.py": "reads the risk-grid points and writes only under results/revision_r1/E6",
}

CONFIG = [p for p in (REPO / "config").glob("*.yaml")]


def rel(p: Path) -> str:
    return p.relative_to(REPO).as_posix()


def module_file(mod: str) -> Path | None:
    """The source file of an `encore.…` module, package or module."""
    base = SRC / Path(*mod.split("."))
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.exists():
            return cand
    return None


def encore_imports(path: Path, seen: set[Path]) -> set[Path]:
    """Every encore source `path` reaches, transitively."""
    if path in seen or not path.exists():
        return seen
    seen.add(path)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return seen
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names if a.name.startswith("encore")}
        elif isinstance(node, ast.ImportFrom):
            if node.level and path.is_relative_to(SRC):
                # A relative import inside the package. Resolve it against the
                # module's own position so `from ..plant.params import x`
                # reaches src/encore/plant/params.py.
                pkg = path.parent
                for _ in range(node.level - 1):
                    pkg = pkg.parent
                head = pkg.relative_to(SRC).as_posix().replace("/", ".")
                base = f"{head}.{node.module}" if node.module else head
                mods.add(base)
                mods |= {f"{base}.{a.name}" for a in node.names}
            elif node.module and node.module.startswith("encore"):
                mods.add(node.module)
                mods |= {f"{node.module}.{a.name}" for a in node.names}
    for m in mods:
        f = module_file(m)
        if f is not None:
            encore_imports(f, seen)
    return seen


NAME_RE = re.compile(r"[A-Za-z0-9_.+-]*\.(?:csv|json)")


def writes(script: Path) -> tuple[set[str], set[str]]:
    """The results directories and the file-name fragments a script writes.

    Attribution by phase number alone couples every script in a directory to
    every artifact in it, which reports a script as the reason a file it never
    writes is stale. Reading the names out of the source is precise, and an
    f-string contributes its literal parts, so a name assembled from a suffix
    variable still matches by prefix.
    """
    dirs: set[str] = set()
    names: set[str] = set()
    try:
        text = script.read_text(encoding="utf-8")
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return dirs, names
    for m in re.finditer(r'"results"\s*/\s*"([A-Za-z0-9_]+)"', text):
        dirs.add(m.group(1))
    for m in re.finditer(r'results/([A-Za-z0-9_]+)/', text):
        dirs.add(m.group(1))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names |= set(NAME_RE.findall(node.value))
        elif isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    # A literal head such as "certificate_validity" in
                    # f"certificate_validity{suffix}.json" is enough to match.
                    frag = part.value.strip()
                    if len(frag) >= 6 and "/" not in frag:
                        names.add(frag)
    return dirs, names


_WRITES: dict[Path, tuple[set[str], set[str]]] = {}


def producers(art_rel: str) -> list[Path]:
    """The experiment scripts that can write this artifact."""
    if art_rel in PRODUCER_OVERRIDE:
        return [EXPS / n for n in PRODUCER_OVERRIDE[art_rel]]
    m = re.match(r"results/([A-Za-z0-9_]+)/(.+)$", art_rel)
    if not m:
        return []
    d, name = m.group(1), m.group(2)
    if not _WRITES:
        for s in sorted(EXPS.glob("*.py")):
            _WRITES[s] = writes(s)
    hits = []
    for s, (dirs, names) in _WRITES.items():
        if d not in dirs:
            continue
        # An exact name, or a literal head long enough to identify the file. A
        # loose substring test attributes every artifact in a directory to
        # every script that mentions a common word, which is the coupling this
        # attribution exists to avoid.
        if any(f == name or (len(f) >= 7 and "_" in f and "." not in f
                             and name.startswith(f)) for f in names):
            hits.append(s)
    return sorted(hits)


def registry_paths() -> set[str]:
    """Every artifact path the registry reads, literal or through a constant."""
    text = (REPO / "tools" / "numbers_check.py").read_text(encoding="utf-8")
    lit = set(re.findall(r"results/[A-Za-z0-9_./{}+-]+\.(?:csv|json)", text))
    sys.path.insert(0, str(REPO / "tools"))
    import numbers_check as nc                                # noqa: E402
    for name in dir(nc):
        v = getattr(nc, name)
        if isinstance(v, str) and v.startswith("results/") and v[-4:] in (
                ".csv", "json"):
            lit.add(v)
    return {p for p in lit if "{" not in p}


def main() -> int:
    paths = sorted(registry_paths())
    stale, missing, unmapped, ok = [], [], [], 0

    for art_rel in paths:
        art = REPO / art_rel
        if not art.exists():
            missing.append(art_rel)
            continue
        prods = producers(art_rel)
        if not prods:
            unmapped.append(art_rel)
            continue
        deps: set[Path] = set(CONFIG)
        for prod in prods:
            deps |= encore_imports(prod, set())
        at = art.stat().st_mtime
        newer = sorted(rel(d) for d in deps
                       if d.exists() and d.stat().st_mtime > at + 1.0)
        undeclared = [n for n in newer if n not in EXEMPT]
        if undeclared:
            stale.append((art_rel, at, undeclared))
        else:
            ok += 1

    for art_rel, at, newer in sorted(stale, key=lambda r: r[1]):
        when = datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"  STALE  {art_rel}")
        print(f"         written {when}Z, behind {len(newer)} source file(s):")
        for n in newer[:6]:
            print(f"           {n}")
        if len(newer) > 6:
            print(f"           and {len(newer) - 6} more")
    for art_rel in missing:
        print(f"  MISSING  {art_rel}")
    for art_rel in unmapped:
        print(f"  NO PRODUCER  {art_rel}")

    if EXEMPT:
        print(f"\n{len(EXEMPT)} source file(s) declared unable to move a "
              f"number:")
        for k, why in sorted(EXEMPT.items()):
            print(f"  {k}\n    {why}")
    print(f"\n{len(paths)} artifact(s) the registry reads; {ok} current, "
          f"{len(stale)} behind their code, {len(missing)} absent, "
          f"{len(unmapped)} with no producer found.")
    return 1 if (stale or missing or unmapped) else 0


if __name__ == "__main__":
    raise SystemExit(main())
