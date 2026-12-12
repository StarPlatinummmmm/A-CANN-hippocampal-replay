"""Recompute paired replay comparisons from the Nature Communications Source Data workbook."""

import hashlib
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import pearsonr, wilcoxon

from phase_grid import GAMMA, MU, check_coordinates, read_grid
from spectral import sample_paths, spectrum


def sheets(path):
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    tables = {}
    with zipfile.ZipFile(path) as workbook:
        strings = [
            "".join(s.itertext())
            for s in ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        ]
        root = ET.fromstring(workbook.read("xl/workbook.xml"))
        for i, sheet in enumerate(root.find("m:sheets", ns), 1):
            xml = ET.fromstring(workbook.read(f"xl/worksheets/sheet{i}.xml"))
            rows = []
            for row in xml.findall("m:sheetData/m:row", ns):
                data = {}
                for c in row.findall("m:c", ns):
                    v = c.find("m:v", ns)
                    if v is not None:
                        col = c.get("r").strip("0123456789")
                        data[col] = (
                            strings[int(v.text)] if c.get("t") == "s" else float(v.text)
                        )
                rows.append(data)
            tables[sheet.get("name")] = rows
    return tables


def pairs(table, left, right):
    return np.asarray(
        [
            (r[left], r[right])
            for r in table
            if isinstance(r.get(left), float) and isinstance(r.get(right), float)
        ]
    )


REFERENCE = Path(__file__).resolve().parent / "reference"
WORKBOOK_HASH = "4d3c1fe41bbf22520b509a67342af22cf33d31d7de95da9f3478db17e54ddfec"


def load_tables():
    path = REFERENCE / "source.xlsx"
    if hashlib.sha256(path.read_bytes()).hexdigest() != WORKBOOK_HASH:
        raise ValueError("Unexpected Source Data workbook checksum")
    return sheets(path)


def published(out):
    tables = load_tables()
    data = {
        "speed": pairs(tables["Figure 2c"], "B", "C"),
        "offset": pairs(tables["Figure 3d"], "B", "C"),
        "model": pairs(tables["Figure 4b"], "B", "C"),
        "animal_id": np.array(
            [r["B"] for r in tables["Figure 4e"] if isinstance(r.get("C"), float)]
        ),
        "sessions": pairs(tables["Figure 4e"], "C", "D"),
        "animals": pairs(tables["Figure 4f"], "D", "E"),
        "sleep": pairs(tables["Figure 6e"], "B", "C"),
        "activity": np.array(
            [
                [r.get(k, np.nan) for k in "CDEFGH"]
                for r in tables["Figure 5b"]
                if isinstance(r.get("B"), float)
            ]
        ),
    }
    for key in ("mu", "gamma"):
        data[key] = np.array(
            [[r[k] for k in "CDE"] for r in tables["Figure 3b"] if r.get("B") == key]
        )
    results = {}
    for key in ("model", "sessions"):
        x = data[key]
        r, p = pearsonr(*x.T)
        results[key] = {"n": len(x), "r": r, "p": p}
    for key in ("animals", "sleep"):
        x = data[key]
        results[key] = {
            "n": len(x),
            "means": x.mean(axis=0).tolist(),
            "paired_p": wilcoxon(*x.T).pvalue,
        }
    results["sleep"]["vs_half_two_sided_p"] = wilcoxon(data["sleep"][:, 1] - 0.5).pvalue
    print(json.dumps(results, indent=2))
    np.savez_compressed(out / "source.npz", **data)
    (out / "source.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def phase(out, grid_file=None):
    # The author array stores both parameter axes in decreasing order.
    index = np.load(REFERENCE / "Alpha.npy", allow_pickle=False)[::-1, ::-1, :]
    with np.load(out / "source.npz") as tables:
        check_coordinates(index, tables)
    fitted = read_grid(REFERENCE / "refit.npz" if grid_file is None else grid_file)
    with (
        np.load(REFERENCE / "Fig8_U_V.npz") as example,
        np.load(REFERENCE / "Fig8_m_d.npz") as shift,
    ):
        np.savez_compressed(
            out / "phase.npz",
            index=fitted.mean(axis=2),
            archive=index.mean(axis=2),
            mu=MU,
            gamma=GAMMA,
            spread=fitted.std(axis=2),
            **example,
            **shift,
            quadratic=sample_paths("quadratic"),
            alternating=sample_paths("alternating"),
            weak=spectrum(5),
            strong=spectrum(50),
        )
