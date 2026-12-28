"""Download the five trained policies (about 145 MB) into policies/ and check them."""

import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/jixinyan/humanoid-dance/releases/download/v0.1.0/"
SHA256 = {
    "unitree_g1": "b3b8b3f0666b285b851d75717932e17f8fa98a269cb9154c7ee1ecc571eed06b",
    "unitree_h2": "b7f065c1f89e74d2206d3b7eaf2c10c890d4b1c6ecb763fdcee26fda9bbc8474",
    "agibot_a3": "e6096cee24b3ba703c56e1fab74d6e6d77d4f7a6c6faa256433323dbdc3bb965",
    "agibot_x2": "f6c1d8481903642dde55ec0a2476471f6baba6aa7033af934344d56cb56cb067",
    "booster_t1": "cdd90bd0c28ea1d4a22ec31a1ec578f444025dd4d78357302c452cae149a48da",
}


def main():
    folder = Path(__file__).resolve().parent.parent / "policies"
    folder.mkdir(exist_ok=True)
    for robot in sys.argv[1:] or SHA256:
        path = folder / f"{robot}.npz"
        if not path.exists():
            print(f"downloading {path.name} ...", flush=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(RELEASE + path.name, part)
            part.rename(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[robot]:
            raise SystemExit(f"{path} does not match its checksum; delete it and try again")
        print(f"{path.name} ok")


if __name__ == "__main__":
    main()
