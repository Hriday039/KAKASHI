"""A compact implementation of the Drain log parser (He et al., ICWS 2017).

Used to (i) de-duplicate by template so repeated lines do not inflate scores and
(ii) feed the Drain + Isolation Forest reference baseline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_MASKS = [
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?(?![A-Za-z])"), "<NUM>"),
]


def mask(line: str) -> str:
    for pat, rep in _MASKS:
        line = pat.sub(rep, line)
    return line


@dataclass
class _Cluster:
    template: list[str]
    cid: int
    size: int = 0


@dataclass
class Drain:
    depth: int = 4
    sim_th: float = 0.5
    max_children: int = 100
    clusters: list[_Cluster] = field(default_factory=list)
    _tree: dict = field(default_factory=dict)

    def _sim(self, tmpl: list[str], toks: list[str]) -> tuple[float, int]:
        same = sum(1 for a, b in zip(tmpl, toks) if a == b and a != "<*>")
        params = sum(1 for a in tmpl if a == "<*>")
        return same / max(len(toks), 1), params

    def add(self, line: str) -> int:
        toks = mask(line).split()
        n = len(toks)
        node = self._tree.setdefault(n, {})
        for d in range(min(self.depth - 2, n)):
            tok = toks[d]
            key = "<*>" if any(c.isdigit() for c in tok) or tok.startswith("<") else tok
            if key not in node and len(node) >= self.max_children:
                key = "<*>"
            node = node.setdefault(key, {})
        leaf: list[_Cluster] = node.setdefault("__clusters__", [])
        best, best_sim, best_p = None, -1.0, -1
        for c in leaf:
            s, p = self._sim(c.template, toks)
            if s > best_sim or (s == best_sim and p > best_p):
                best, best_sim, best_p = c, s, p
        if best is not None and best_sim >= self.sim_th:
            best.template = [a if a == b else "<*>" for a, b in zip(best.template, toks)]
            best.size += 1
            return best.cid
        c = _Cluster(template=toks, cid=len(self.clusters), size=1)
        self.clusters.append(c)
        leaf.append(c)
        return c.cid

    def fit(self, lines) -> list[int]:
        return [self.add(l) for l in lines]

    def template(self, cid: int) -> str:
        return " ".join(self.clusters[cid].template)
