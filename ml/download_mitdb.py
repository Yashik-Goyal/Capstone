import sys
from pathlib import Path

import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml import config as C


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else C.MITDB_DIR
    target.mkdir(parents=True, exist_ok=True)
    missing = [r for r in C.MITDB_RECORDS
               if not all((target / f"{r}.{ext}").exists() for ext in ("dat", "hea", "atr"))]
    if not missing:
        print(f"All {len(C.MITDB_RECORDS)} records already present in {target}")
        return
    print(f"Downloading {len(missing)} records to {target} ...")
    wfdb.dl_database("mitdb", dl_dir=str(target), records=missing, annotators=["atr"])
    print("done")


if __name__ == "__main__":
    main()
