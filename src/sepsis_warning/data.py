"""PhysioNet/Computing in Cardiology Challenge 2019: 40,336 stays in intensive care, hour by hour,
from two hospital systems.

The data never enters the repository. `fetch` gets it from the open bucket of PhysioNet, without an
account, and checks that it is the version that was measured.
"""

import hashlib
import io
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPSConnection
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HOST = "physionet-open.s3.amazonaws.com"
FOLDER = "challenge-2019/1.0.0/training/training_set"
SHA256 = {
    "A": "cbb146f8d392156aeb912202f7bac9d639c61114554269492b61e6566685ca22",
    "B": "7568f274096800b8dbea3fd5e4edde0db5830ab9d51251216c08602b038d5c96",
}
BY_HAND = """PhysioNet's open bucket did not give the files ({reason}). No other data is used
instead.
Get the folder "training" by hand from https://physionet.org/content/challenge-2019/1.0.0/
and save training_setA and training_setB in {folder}, then start again."""

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
    "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets",
]  # fmt: skip
ABOUT = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
HOUR, LABEL, PATIENT, HOSPITAL = "ICULOS", "SepsisLabel", "patient", "hospital"


def names(hospital: str) -> list[str]:
    """The files of one hospital, as the bucket lists them, a thousand at a time."""
    space, found, after = "{http://s3.amazonaws.com/doc/2006-03-01/}", [], ""
    while True:
        url = f"https://{HOST}/?list-type=2&prefix={FOLDER}{hospital}/&start-after={after}"
        with urllib.request.urlopen(url, timeout=60) as page:
            root = ET.fromstring(page.read())
        keys = [k.text for k in root.iter(f"{space}Key")]
        found += [k for k in keys if k.endswith(".psv")]
        if root.findtext(f"{space}IsTruncated") != "true":
            return sorted(found)
        after = keys[-1]


def download(hospital: str, workers: int = 32) -> dict[str, bytes]:
    """Name of the patient: file. Twenty thousand small files, so the connections stay open."""
    own = threading.local()

    def one(key: str) -> tuple[str, bytes]:
        for _ in range(5):
            try:
                if not hasattr(own, "line"):
                    own.line = HTTPSConnection(HOST, timeout=60)
                own.line.request("GET", "/" + key)
                answer = own.line.getresponse()
                body = answer.read()
                if answer.status == 200:
                    return Path(key).stem, body
                reason = f"HTTP {answer.status}"
            except OSError as e:
                reason = str(e)
                del own.line
        raise OSError(f"{key}: {reason} after 5 tries")

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, names(hospital)))


def by_hand(hospital: str) -> dict[str, bytes]:
    folder = DATA / f"training_set{hospital}"
    return {f.stem: f.read_bytes() for f in sorted(folder.glob("*.psv"))}


def fetch(hospital: str) -> Path:
    file = DATA / f"{hospital}.parquet"
    if file.exists():
        return file
    DATA.mkdir(exist_ok=True)
    files = by_hand(hospital)
    if not files:
        try:
            files = download(hospital)
        except (OSError, urllib.error.URLError, ET.ParseError) as e:
            raise SystemExit(BY_HAND.format(reason=e, folder=DATA)) from e
    seal = hashlib.sha256()
    for name, body in sorted(files.items()):
        seal.update(name.encode() + hashlib.sha256(body).digest())
    if seal.hexdigest() != SHA256[hospital]:
        raise SystemExit(
            f"Hospital {hospital}: {len(files)} files, not the version that was measured here."
        )
    join(files, hospital).to_parquet(file, index=False)
    return file


def join(files: dict[str, bytes], hospital: str) -> pd.DataFrame:
    """One row for each hour of each stay, in order."""
    parts = []
    for name, body in sorted(files.items()):
        part = pd.read_csv(io.BytesIO(body), sep="|")
        part.insert(0, PATIENT, name)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    small = dict.fromkeys(VITALS + LABS + ABOUT, "float32") | {HOUR: "int16", LABEL: "int8"}
    table = table.astype({c: t for c, t in small.items() if c in table})  # new stays: no label
    table.insert(1, HOSPITAL, hospital)
    return table


def load(hospital: str) -> pd.DataFrame:
    return pd.read_parquet(fetch(hospital))
