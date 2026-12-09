"""Fetch the pinned upstream sources and the original EUPE checkpoint."""

import hashlib
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE / "official"
EUPE_DIR = OFFICIAL / "eupe"
EUPE_REPO = "https://github.com/facebookresearch/EUPE.git"
EUPE_COMMIT = "f6cdf04d82b97009941a27e9bed3ca17ac7e0366"
ABMILX_DIR = OFFICIAL / "abmilx"
ABMILX_COMMIT = "cb0fd82b37f5b7efa65a831e61600d470a025d71"
ABMILX_RAW = f"https://raw.githubusercontent.com/DearCaat/E2E-WSI-ABMILX/{ABMILX_COMMIT}/modules"
ABMILX_FILES = ("abmilx.py", "vit_mil.py", "emb_position.py", "nystrom_attention.py", "utils.py")
WEIGHT_FILE = OFFICIAL / "EUPE-ConvNeXt-T.pt"
WEIGHT_REVISION = "d500fe603e80e843ff492f9f1dad77c3158a84b9"
WEIGHT_URL = f"https://huggingface.co/facebook/EUPE-ConvNeXt-T/resolve/{WEIGHT_REVISION}/{WEIGHT_FILE.name}"
WEIGHT_SHA256 = "72f37eacd46cb7b4378ebcdb17de8710adbe5e8ae3c04448654a0d1b1c912b45"


def download(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with urlopen(url, timeout=90) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.replace(path)


def verify_weights():
    digest = hashlib.sha256()
    with WEIGHT_FILE.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError(f"EUPE checkpoint SHA-256 mismatch: {WEIGHT_FILE}")


def main():
    if not (EUPE_DIR / "hubconf.py").is_file():
        EUPE_DIR.mkdir(parents=True, exist_ok=True)
        git = ["git", "-C", str(EUPE_DIR), "-c", "core.autocrlf=false"]
        subprocess.run([*git, "init", "--quiet"], check=True)
        subprocess.run([*git, "fetch", "--quiet", "--depth=1", EUPE_REPO, EUPE_COMMIT], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
    revision = subprocess.check_output(["git", "-C", str(EUPE_DIR), "rev-parse", "HEAD"], text=True).strip()
    if revision != EUPE_COMMIT:
        raise ValueError(f"Expected EUPE {EUPE_COMMIT}, found {revision} in {EUPE_DIR}")
    for name in ABMILX_FILES:
        download(f"{ABMILX_RAW}/{name}", ABMILX_DIR / "modules" / name)
    download(WEIGHT_URL + "?download=true", WEIGHT_FILE)
    verify_weights()
    print(f"EUPE {EUPE_COMMIT}\nABMILX {ABMILX_COMMIT}\n{WEIGHT_FILE} SHA-256 {WEIGHT_SHA256}")


if __name__ == "__main__":
    main()
