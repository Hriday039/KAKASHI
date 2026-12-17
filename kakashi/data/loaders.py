"""Dataset loaders. Each returns a pandas DataFrame with columns

    ts (float, seconds, monotone within a dataset), text (str), label (0/1),
    source (str), src_ip (str|None), category (str)

Everything is cached under ``data_dir`` so that runs are reproducible.

* Loghub BGL / Thunderbird: line-level labels (first token "-" = normal).
  ``variant="2k"`` pulls the 2k-line samples from GitHub; ``variant="full"``
  pulls the full archives from Zenodo (record 8196385).
* AIT-LDS v2 (Zenodo 5789064): only the members we need are read out of the
  multi-GB scenario zip via HTTP range requests.
* CSE-CIC-IDS2018: CICFlowMeter CSVs on the public AWS bucket, sampled with
  range requests and serialised to text.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

LOGHUB_RAW = "https://raw.githubusercontent.com/logpai/loghub/master"
LOGHUB_ZENODO = "https://zenodo.org/api/records/8196385/files/{name}/content"
AIT_ZENODO = "https://zenodo.org/api/records/5789064/files/{scenario}.zip/content"
CIC_BUCKET = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20Algorithms/"

_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def _first_ip(s: str) -> str | None:
    m = _IP.search(s)
    return m.group(0) if m else None


# ----------------------------------------------------------------------------- Loghub
def _parse_loghub_lines(lines: list[str], name: str) -> pd.DataFrame:
    rows = []
    for i, ln in enumerate(lines):
        ln = ln.rstrip("\n")
        if not ln.strip():
            continue
        tag, _, rest = ln.partition(" ")
        label = 0 if tag == "-" else 1
        parts = rest.split(" ")
        ts = float(i)
        try:
            ts = float(parts[0])          # both BGL and Thunderbird start with a unix ts
        except (ValueError, IndexError):
            pass
        # Remove the label token (it IS the answer) and the leading metadata so the
        # detector sees what a SIEM would see: the free-text event.
        if name == "BGL":
            text = " ".join(parts[5:]) if len(parts) > 5 else rest
        else:  # Thunderbird: ts date node month day time node proc: msg
            text = " ".join(parts[6:]) if len(parts) > 6 else rest
        rows.append((ts, text, label, name, None, tag if label else "normal"))
    df = pd.DataFrame(rows, columns=["ts", "text", "label", "source", "src_ip", "category"])
    df["ts"] = df["ts"] - df["ts"].min()
    return df


def load_loghub(name: str, data_dir: Path, variant: str = "2k", max_lines: int | None = None) -> pd.DataFrame:
    assert name in ("BGL", "Thunderbird")
    data_dir = Path(data_dir) / "loghub"
    if variant == "2k":
        p = _download(f"{LOGHUB_RAW}/{name}/{name}_2k.log", data_dir / f"{name}_2k.log")
        lines = p.read_text(errors="replace").splitlines()
    else:
        cap = max_lines or 5_000_000
        cached = data_dir / f"{name}_first{cap}.log"
        if cached.exists():
            lines = cached.read_text(errors="replace").splitlines()
        else:
            lines = []
            if name == "BGL":
                p = _download(LOGHUB_ZENODO.format(name="BGL.zip"), data_dir / "BGL.zip")
                with zipfile.ZipFile(p) as z:
                    member = [n for n in z.namelist() if n.endswith(".log")][0]
                    with z.open(member) as f:
                        for raw in io.TextIOWrapper(f, errors="replace"):
                            lines.append(raw.rstrip("\n"))
                            if len(lines) >= cap:
                                break
            else:
                # Thunderbird.tar.gz is 2 GB: stream it and stop after ``cap`` lines.
                with urllib.request.urlopen(LOGHUB_ZENODO.format(name="Thunderbird.tar.gz"), timeout=600) as r:
                    with tarfile.open(fileobj=r, mode="r|gz") as t:
                        for m in t:
                            if not m.name.endswith(".log"):
                                continue
                            f = t.extractfile(m)
                            buf = b""
                            while len(lines) < cap and (chunk := f.read(1 << 20)):
                                buf += chunk
                                parts = buf.split(b"\n")
                                buf = parts.pop()
                                lines += [x.decode(errors="replace") for x in parts]
                            lines = lines[:cap]
                            break
            cached.write_text("\n".join(lines))
    return _parse_loghub_lines(lines, name)


# ----------------------------------------------------------------------------- AIT-LDS v2
AIT_DEFAULT_FILES = [
    # web server: the attack day (.2) and the benign days around it
    "intranet_server/logs/apache2/intranet.smith.russellmitchell.com-access.log.1",
    "intranet_server/logs/apache2/intranet.smith.russellmitchell.com-access.log.2",
    "intranet_server/logs/apache2/intranet.smith.russellmitchell.com-access.log.3",
    "intranet_server/logs/apache2/intranet.smith.russellmitchell.com-access.log.4",
    "intranet_server/logs/apache2/intranet.smith.russellmitchell.com-error.log.2",
    "intranet_server/logs/auth.log",
    "intranet_server/logs/auth.log.1",
    "vpn/logs/openvpn.log",
    "inet-firewall/logs/dnsmasq.log",
]

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
_TS_PATTERNS = [
    (re.compile(r"\[(\d{2})/(\w{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2})"),
     lambda m: datetime(int(m[3]), _MONTHS[m[2]], int(m[1]), int(m[4]), int(m[5]), int(m[6]))),
    (re.compile(r"\w{3} (\w{3}) +(\d{1,2}) (\d{2}):(\d{2}):(\d{2})(?:\.\d+)? (\d{4})"),
     lambda m: datetime(int(m[6]), _MONTHS[m[1]], int(m[2]), int(m[3]), int(m[4]), int(m[5]))),
    (re.compile(r"^(\w{3}) +(\d{1,2}) (\d{2}):(\d{2}):(\d{2})"),
     lambda m: datetime(2022, _MONTHS[m[1]], int(m[2]), int(m[3]), int(m[4]), int(m[5]))),
    (re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})"),
     lambda m: datetime(*map(int, m.groups()))),
]


def _parse_ts(line: str) -> float | None:
    for pat, fn in _TS_PATTERNS:
        m = pat.search(line[:80])
        if m:
            try:
                return fn(m).timestamp()
            except (KeyError, ValueError):
                continue
    return None


def _ait_category(labels: list[str]) -> str:
    order = ["dnsteal", "exfil", "escalate", "crack", "webshell", "foothold", "service_scan",
             "network_scan", "dns_scan", "wpscan", "dirb"]
    for o in order:
        if any(o in l for l in labels):
            return o
    return labels[0] if labels else "attack"


def load_ait(data_dir: Path, scenario: str = "russellmitchell", files: list[str] | None = None,
             max_lines_per_file: int = 200_000) -> pd.DataFrame:
    from .httpzip import HTTPRangeFile
    files = files or AIT_DEFAULT_FILES
    cache = Path(data_dir) / "ait" / scenario
    need = [f for f in files if not (cache / "gather" / f).exists()]
    if need:
        z = zipfile.ZipFile(HTTPRangeFile(AIT_ZENODO.format(scenario=scenario)))
        names = set(z.namelist())
        for f in need:
            for kind in ("gather", "labels"):
                member = f"{kind}/{f}"
                out = cache / kind / f
                out.parent.mkdir(parents=True, exist_ok=True)
                if member in names:
                    out.write_bytes(z.read(member))
                elif kind == "labels":
                    out.write_text("")     # no label file = no attack lines in it
    frames = []
    for f in files:
        lines = (cache / "gather" / f).read_text(errors="replace").splitlines()
        lab_path = cache / "labels" / f
        labmap: dict[int, list[str]] = {}
        if lab_path.exists():
            for ln in lab_path.read_text().splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    labmap[int(d["line"])] = d["labels"]
        # evenly spaced subsample of very large files (keeps the natural prevalence)
        idx = np.arange(len(lines))
        if len(lines) > max_lines_per_file:
            idx = np.unique(np.linspace(0, len(lines) - 1, max_lines_per_file).astype(int))
        rows, last_ts = [], 0.0
        for i in idx:
            ln = lines[i]
            ts = _parse_ts(ln)
            last_ts = ts if ts is not None else last_ts
            labs = labmap.get(int(i) + 1, [])
            rows.append((last_ts, ln, int(bool(labs)), f"ait:{f.split('/')[-1]}", _first_ip(ln),
                         _ait_category(labs) if labs else "normal"))
        frames.append(pd.DataFrame(rows, columns=["ts", "text", "label", "source", "src_ip", "category"]))
    df = pd.concat(frames, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    df["ts"] = df["ts"] - df["ts"].min()
    return df


# ----------------------------------------------------------------------------- CIC-IDS2018
CIC_DEFAULT_FILES = [
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",   # FTP/SSH brute force
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",      # DoS Hulk / SlowHTTPTest
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",      # Botnet
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",    # Web attacks
]
_PROTO = {"6": "TCP", "17": "UDP", "0": "HOPOPT"}


def _serialise_flow(r: dict) -> str:
    g = lambda k, d="?": r.get(k, d)
    return (f"{_PROTO.get(str(g('Protocol')), 'PROTO' + str(g('Protocol')))} dport={g('Dst Port')} "
            f"dur={float(g('Flow Duration', 0)) / 1e6:.3f}s fwd_pkts={g('Tot Fwd Pkts')} "
            f"bwd_pkts={g('Tot Bwd Pkts')} fwd_bytes={g('TotLen Fwd Pkts')} bwd_bytes={g('TotLen Bwd Pkts')} "
            f"syn={g('SYN Flag Cnt')} rst={g('RST Flag Cnt')} psh={g('PSH Flag Cnt')} "
            f"init_win={g('Init Fwd Win Byts')} pkt_len_mean={float(g('Pkt Len Mean', 0)):.1f}")


def load_cicids2018(data_dir: Path, files: list[str] | None = None, chunks_per_file: int = 12,
                    chunk_bytes: int = 1 << 20) -> pd.DataFrame:
    from .httpzip import HTTPRangeFile
    files = files or CIC_DEFAULT_FILES
    cache = Path(data_dir) / "cicids2018"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for fi, fname in enumerate(files):
        out = cache / (fname + f".sample{chunks_per_file}.csv")
        if not out.exists():
            f = HTTPRangeFile(CIC_BUCKET + fname)
            header = f.read(4096).decode(errors="replace").splitlines()[0]
            lines = [header]
            for off in np.linspace(4096, f.size - chunk_bytes - 1, chunks_per_file).astype(int):
                f.seek(int(off))
                body = f.read(chunk_bytes).decode(errors="replace").splitlines()[1:-1]
                lines += [b for b in body if not b.startswith("Dst Port")]
            out.write_text("\n".join(lines))
        d = pd.read_csv(out, low_memory=False)
        d = d[d["Label"] != "Label"]
        d["ts"] = pd.to_datetime(d["Timestamp"], dayfirst=True, errors="coerce").astype("int64") / 1e9
        d["text"] = [_serialise_flow(r) for r in d.to_dict("records")]
        d["label"] = (d["Label"].str.strip() != "Benign").astype(int)
        d["category"] = d["Label"].str.strip().where(d["label"] == 1, "normal")
        d["source"] = "cicids2018:" + fname.split("_")[0]
        d["src_ip"] = None
        frames.append(d[["ts", "text", "label", "source", "src_ip", "category"]])
    df = pd.concat(frames, ignore_index=True).dropna(subset=["ts"])
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df["ts"] = df["ts"] - df["ts"].min()
    return df


def load_dataset(name: str, data_dir: Path, **kw) -> pd.DataFrame:
    name_l = name.lower()
    if name_l in ("bgl", "thunderbird"):
        return load_loghub("BGL" if name_l == "bgl" else "Thunderbird", data_dir, **kw)
    if name_l in ("ait", "ait-lds", "ait-lds-v2"):
        return load_ait(data_dir, **kw)
    if name_l in ("cicids2018", "cic-ids2018", "cse-cic-ids2018"):
        return load_cicids2018(data_dir, **kw)
    raise KeyError(name)
