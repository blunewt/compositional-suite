"""
raft_agents.py
--------------
Published chain transfer constants of RAFT agents, for filling the
Simulator's per-monomer Ctr inputs (``data/raft_ctr.csv``, see
docs/RAFT_AGENTS.md).

Source: the transfer-constant tables of Moad, Rizzardo and Thang, Polymer
2008, 49, 1079-1131 (Table 9 dithioesters, Table 14 trithiocarbonates,
Table 21 dithiocarbamates and xanthates); every row keeps the primary
reference cited there. Only reversible (RAFT) transfer is listed: the
constants of conventional transfer agents (solvents, thiols, alcohols,
catalytic chain transfer, transfer to polymer) describe irreversible
transfer that makes dead chains, which this program does not simulate.

A Ctr depends on the propagating radical, so each row is one agent with one
monomer; the Simulator's Ctr_i (chain ends terminated in monomer i) is taken
from the agent's row for that monomer.

Standard library only (cheap to import).
"""

import csv
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(_HERE, "data", "raft_ctr.csv")
SOURCE = "Moad G, Rizzardo E, Thang SH. Polymer 2008, 49, 1079-1131"

_NUMBER = re.compile(r"^\s*(~|>=|<=|>|<|≥|≤)?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$")


def parse_value(text: str):
    """'~6000' -> (6000.0, '~'); '>=1000' -> (1000.0, '>='); '' -> (None, '')."""
    m = _NUMBER.match(text or "")
    if not m:
        return None, ""
    q = {"≥": ">=", "≤": "<="}.get(m.group(1) or "", m.group(1) or "")
    return float(m.group(2)), q


@dataclass(frozen=True)
class RaftEntry:
    id: str
    agent_no: str          # compound number in Moad et al. 2008
    agent_class: str       # dithioester, trithiocarbonate, xanthate, dithiocarbamate
    agent: str             # descriptive name
    Z: str
    R: str
    monomer: str           # canonical name, as in the reactivity-ratio library
    abbr: str
    temperature_C: str
    ctr_app: str           # as published, with qualifier (~, >, >=, <)
    ctr: str               # main-equilibrium Ctr where reported
    ctr_reverse: str
    kadd_1e6: str
    phi: str
    basis: str
    note: str
    reference: str         # primary reference
    source: str            # table of the review

    @property
    def value(self) -> Optional[float]:
        """The Ctr applied: the main-equilibrium Ctr where reported (the engine
        applies one exchange constant to every chain end), else the apparent one."""
        v, _q = parse_value(self.ctr)
        if v is None:
            v, _q = parse_value(self.ctr_app)
        return v

    @property
    def qualifier(self) -> str:
        """'~', '>', '>=', '<' or '' for the applied value."""
        v, q = parse_value(self.ctr)
        if v is None:
            v, q = parse_value(self.ctr_app)
        return q

    @property
    def value_kind(self) -> str:
        return "Ctr" if parse_value(self.ctr)[0] is not None else "Ctr,app"

    @property
    def agent_key(self) -> str:
        """Agents are identified by Z and R (the same compound can carry
        several compound numbers in different tables)."""
        return f"{self.Z}|{self.R}"

    @property
    def short_reference(self) -> str:
        """'Chong et al. 2003' from the primary reference."""
        surname = self.reference.split(",")[0].split(" ")[0]
        year = re.search(r"\b(19|20)\d{2}\b", self.reference)
        many = self.reference.count(",") > 2
        return f"{surname}{' et al.' if many else ''} {year.group(0) if year else ''}".strip()

    def value_text(self) -> str:
        v = self.value
        return "n/a" if v is None else f"{self.qualifier}{v:g}"

    def label(self) -> str:
        """One line for a picker: monomer, temperature, value, reference."""
        return (f"{self.abbr}, {self.temperature_C} °C: {self.value_kind} = {self.value_text()}"
                f"  ({self.short_reference})")


def _read(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fields = RaftEntry.__dataclass_fields__
    return [RaftEntry(**{k: (r.get(k) or "").strip() for k in fields}) for r in rows]


@lru_cache(maxsize=4)
def entries(path: Optional[str] = None) -> tuple:
    """Every row of the table, in published order."""
    return tuple(_read(path or DATA_FILE))


def available(path: Optional[str] = None) -> bool:
    try:
        return len(entries(path)) > 0
    except OSError:
        return False


def get(entry_id: str, path: Optional[str] = None) -> Optional[RaftEntry]:
    return next((e for e in entries(path) if e.id == entry_id), None)


def agents(path: Optional[str] = None) -> list:
    """[(agent_key, display name, agent class, [entries])], in table order."""
    out, index = [], {}
    for e in entries(path):
        if e.agent_key not in index:
            index[e.agent_key] = len(out)
            out.append((e.agent_key, e.agent, e.agent_class, []))
        out[index[e.agent_key]][3].append(e)
    return out


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def matches_monomer(entry: RaftEntry, name: str) -> bool:
    """True when ``name`` (a library name or abbreviation) is the entry's monomer."""
    if not name:
        return False
    n = _norm(name)
    if n in (_norm(entry.monomer), _norm(entry.abbr)):
        return True
    try:                                   # resolve abbreviations through the library
        from . import reactivity_library
        canonical = reactivity_library.resolve(name)
    except Exception:                      # library missing: plain name match only
        canonical = None
    return bool(canonical) and _norm(canonical) == _norm(entry.monomer)


def _temperature(e: RaftEntry) -> float:
    """Lower end of a range such as '60-90'; negative values kept (-30)."""
    t = e.temperature_C
    head = t if t[:1] == "-" else t.split("-")[0]
    v, _ = parse_value(head)
    return 60.0 if v is None else v


def _rank(e: RaftEntry) -> tuple:
    """Preference: main-equilibrium Ctr before apparent, an exact value before a
    bound, then the temperature nearest 60 °C."""
    return (e.value_kind != "Ctr", bool(e.qualifier), abs(_temperature(e) - 60.0))


def default_entry_for(agent_entries: list, monomer_name: str) -> Optional[RaftEntry]:
    """The agent's preferred row for a monomer (see ``_rank``), table order on ties."""
    rows = [e for e in agent_entries if matches_monomer(e, monomer_name)]
    return min(rows, key=_rank) if rows else None


def best_agent(monomer_names: list) -> Optional[str]:
    """Agent key with data for every named monomer and the best-ranked rows
    (summed over the monomers); None if no agent covers them all."""
    named = [n for n in monomer_names if n]
    if not named:
        return None
    best = None
    for key, _name, _klass, es in agents():
        rows = [default_entry_for(es, n) for n in named]
        if any(r is None for r in rows):
            continue
        score = tuple(sum(x) for x in zip(*(_rank(r) for r in rows)))
        if best is None or score < best[0]:
            best = (score, key)
    return best[1] if best else None
