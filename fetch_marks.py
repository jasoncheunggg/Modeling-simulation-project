"""Download and verify Binance USD-M BTCUSDT mark-price archives."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from time import sleep

ROOT = Path(__file__).resolve().parent
BASE = "https://data.binance.vision/data/futures/um/monthly/markPriceKlines/BTCUSDT/1m/"


def archive(month, year=2025):
    return ROOT / f"mark-BTCUSDT-1m-{year}-{month:02}.zip"


def fetch(month, year=2025):
    path = archive(month, year)
    url = BASE + path.name[5:]
    checksum = Path(str(path) + ".CHECKSUM")
    for i in range(3):
        try:
            digest = checksum.read_bytes() if checksum.exists() else urlopen(url+".CHECKSUM", timeout=45).read()
            data = path.read_bytes() if path.exists() else urlopen(url, timeout=60).read()
            if sha256(data).hexdigest() != digest.decode().split()[0]:
                raise ValueError(f"Checksum mismatch for {path.name}")
            if not path.exists():
                path.write_bytes(data)
            if not checksum.exists():
                checksum.write_bytes(digest)
            print(month, "OK", flush=True)
            return
        except OSError:
            if i == 2:
                raise
            sleep(2)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, range(1, 13)))
