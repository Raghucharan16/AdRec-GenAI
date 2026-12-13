"""Download and extract the KuaiRec 2.0 dataset into kuairec/data/.

Checks whether kuairec/data/big_matrix.csv is already present. If missing,
attempts to download KuaiRec.zip from the official Zenodo archive and extract
its CSV files directly into kuairec/data/. Prints a clear fallback message if
the download cannot be completed.

Usage:
    python tools/download_kuairec.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "kuairec" / "data"
KUAIREC_ZIP_URL = "https://zenodo.org/records/18164998/files/KuaiRec.zip"
CAPTION_CSV_URL = "https://zenodo.org/records/18164998/files/kuairec_caption_category.csv"


def _download_file(url: str, dest: Path, label: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "AdRec-GenAI-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MiB
        last_pct = -1

        with dest.open("wb") as out_f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = int(downloaded * 100 / total_bytes)
                    if pct != last_pct and (pct % 5 == 0 or pct == 100):
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total_bytes / (1024 * 1024)
                        print(f"\r[{label}] {pct:3d}% ({mb_done:.1f} / {mb_tot:.1f} MB)", end="", flush=True)
                        last_pct = pct
                else:
                    mb_done = downloaded / (1024 * 1024)
                    print(f"\r[{label}] {mb_done:.1f} MB downloaded", end="", flush=True)
        print()


def _extract_csvs(zip_path: Path, data_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = Path(member.filename).name
            if not name.lower().endswith(".csv"):
                continue
            target = data_dir / name
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def _print_manual_instructions(data_dir: Path, reason: str) -> None:
    print(f"\n[ERROR] Unable to download KuaiRec dataset automatically: {reason}", file=sys.stderr)
    print(
        "\nPlease download KuaiRec 2.0 manually and place the CSV files in:\n"
        f"  {data_dir}\n"
        "\nOfficial download links:\n"
        f"  - Direct archive : {KUAIREC_ZIP_URL}\n"
        "  - Zenodo record  : https://zenodo.org/records/18164998\n"
        "  - Project page   : https://kuairec.com/\n"
        "\nMinimum required file:\n"
        f"  {data_dir / 'big_matrix.csv'}\n",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download KuaiRec CSVs into kuairec/data/.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--with-captions",
        action="store_true",
        help="Also ensure kuairec_caption_category.csv is downloaded if absent from the zip.",
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    big_matrix_path = data_dir / "big_matrix.csv"

    if big_matrix_path.exists() and big_matrix_path.stat().st_size > 0:
        size_mb = big_matrix_path.stat().st_size / (1024 * 1024)
        print(f"[download_kuairec] Found existing big_matrix.csv ({size_mb:.1f} MB) at {big_matrix_path}")
        return 0

    tmp_zip = data_dir / "KuaiRec.zip.tmp"
    try:
        print(f"[download_kuairec] Downloading KuaiRec.zip from {KUAIREC_ZIP_URL} ...")
        _download_file(KUAIREC_ZIP_URL, tmp_zip, "KuaiRec.zip")
        print(f"[download_kuairec] Extracting CSV files to {data_dir} ...")
        extracted = _extract_csvs(tmp_zip, data_dir)
        if not big_matrix_path.exists() or big_matrix_path.stat().st_size == 0:
            _print_manual_instructions(data_dir, "big_matrix.csv was not found inside the downloaded archive.")
            return 1
        print(f"[download_kuairec] Extracted {len(extracted)} CSV files:")
        for p in sorted(extracted):
            print(f"  - {p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)")

        caption_path = data_dir / "kuairec_caption_category.csv"
        if args.with_captions and not caption_path.exists():
            print(f"[download_kuairec] Downloading kuairec_caption_category.csv ...")
            _download_file(CAPTION_CSV_URL, caption_path, "captions")
    except (urllib.error.URLError, urllib.error.HTTPError, zipfile.BadZipFile, OSError, TimeoutError) as exc:
        _print_manual_instructions(data_dir, str(exc))
        return 1
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
