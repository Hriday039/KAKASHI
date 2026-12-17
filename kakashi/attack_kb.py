"""Retrieval over MITRE ATT&CK techniques (F3 fusion and the planner's
``search_attack_kb`` tool). Downloads enterprise-attack.json from the mitre/cti
GitHub repository once and indexes technique names + descriptions with TF-IDF."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ATTACK_URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"


@dataclass
class AttackKB:
    data_dir: Path

    def __post_init__(self):
        p = Path(self.data_dir) / "mitre" / "techniques.json"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(ATTACK_URL, timeout=300) as r:
                bundle = json.loads(r.read())
            techs = []
            for o in bundle["objects"]:
                if o.get("type") == "attack-pattern" and not o.get("revoked") and not o.get("x_mitre_deprecated"):
                    ext = next((e["external_id"] for e in o.get("external_references", [])
                                if e.get("source_name") == "mitre-attack"), "")
                    tactics = [k["phase_name"] for k in o.get("kill_chain_phases", [])]
                    techs.append({"id": ext, "name": o["name"], "tactics": tactics,
                                  "description": (o.get("description") or "")[:600]})
            p.write_text(json.dumps(techs))
        self.techs = json.loads(p.read_text())
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self._X = self._vec.fit_transform([f"{t['name']} {t['name']} {t['description']}" for t in self.techs])

    def search(self, text: str, k: int = 3) -> list[dict]:
        sims = (self._X @ self._vec.transform([text]).T).toarray().ravel()
        return [self.techs[i] | {"sim": float(sims[i])} for i in sims.argsort()[::-1][:k]]
