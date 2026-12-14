"""Download the public task-specific Kaggle datasets used by AURA training and Pune routing."""

from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "services" / "api" / "data"
KAGGLE = Path(sys.executable).with_name("kaggle.exe")
if not KAGGLE.exists():
    KAGGLE = Path(shutil.which("kaggle") or "kaggle")


def download(dataset: str, filename: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / filename
    if target.exists() and target.stat().st_size > 0:
        print(f"[data] already present: {target.relative_to(ROOT)}")
        return
    command = [
        str(KAGGLE), "datasets", "download", "-d", dataset,
        "-f", filename, "-p", str(destination), "--unzip",
    ]
    print(f"[data] downloading {dataset}:{filename}")
    subprocess.run(command, cwd=ROOT, check=True)
    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError(f"Kaggle download did not produce {target}")


def download_zip(dataset: str, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists() and out_zip.stat().st_size > 0:
        print(f"[data] already present: {out_zip.relative_to(ROOT)}")
        return
    url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}"
    print(f"[data] downloading {url}")
    urllib.request.urlretrieve(url, out_zip)


def main() -> None:
    download(
        "valakhorasani/electric-vehicle-charging-patterns",
        "ev_charging_patterns.csv",
        DATA / "charging-patterns",
    )
    download_zip(
        "saketpradhan/electric-vehicle-charging-stations-in-india",
        DATA / "india-charging" / "india_stations.zip",
    )
    download_zip(
        "deepeshkansotia/ev-charging-stations-in-india-openchargemap",
        DATA / "india-charging" / "openchargemap_india.zip",
    )
    can = DATA / "car-hacking"
    for filename in (
        "normal_run_data.txt", "DoS_dataset.csv", "Fuzzy_dataset.csv",
        "RPM_dataset.csv", "gear_dataset.csv",
    ):
        download("pranavjha24/car-hacking-dataset", filename, can)
    print("[data] all auxiliary Kaggle datasets are ready")


if __name__ == "__main__":
    main()
