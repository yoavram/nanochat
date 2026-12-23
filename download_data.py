import hashlib
import json
import os
import urllib.request
from pathlib import Path

# POKER

def download_poker(data_dir):
    base_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/poker'
    files = {
        'poker-hand-training-true.data': f'{base_url}/poker-hand-training-true.data',
        'poker-hand-testing.data': f'{base_url}/poker-hand-testing.data',
    }
    
    for fname, url in files.items():
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            print(f'Downloading {fname}...')
            urllib.request.urlretrieve(url, path)
            print('Done.')
            
# TinyStories
# The notebooks default to the validation split; the 2.23 GB training split is an
# explicit opt-in: `python download_data.py --train`.
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"  # 22.5 MB
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"  # 2.23 GB

# The instruction-tuning corpus used by `nanochat-sft.ipynb`. It lives in a *different*
# HuggingFace repo, whose name has no hyphen (`TinyStoriesInstruct`) even though the
# files inside it do. The hyphenated repo name 404s.
INSTRUCT_VALID_FILE = "TinyStories-Instruct-valid.txt"  # 26.9 MB
INSTRUCT_TRAIN_FILE = "TinyStories-Instruct-train.txt"  # 2.66 GB

TINYSTORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
INSTRUCT_URL = "https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main"

def download_tinystories(filename: str, dest_dir: Path = Path("."),
                         base_url: str = TINYSTORIES_URL) -> None:
    url = f"{base_url}/{filename}?download=true"
    dest = dest_dir / filename
    if dest.exists():
        print(f"Skipping {filename} (already exists)")
        return

    print(f"Downloading {filename} ...")
    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            print(f"\r  {pct:.1f}%  ({downloaded/1e6:.1f} / {total_size/1e6:.1f} MB)", end="")

    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print(f"\r  Done → {dest}")

# TRAINED CHECKPOINTS
# Hosted on a GitHub release and listed in checkpoints/manifest.json, which gives each
# file's asset name, size and SHA-256. The release tag lives here and nowhere else.
RELEASE_TAG = "checkpoints-v1"
CHECKPOINTS_URL = os.environ.get(     # the override is for testing against local files
    "NANOCHAT_CHECKPOINTS_URL",
    f"https://github.com/yoavram/nanochat/releases/download/{RELEASE_TAG}")
MANIFEST = Path(__file__).resolve().parent / "checkpoints" / "manifest.json"
TOKENS_FILE = "checkpoints/train_tokens.npy"  # 2.08 GB, so only on request

def load_manifest() -> dict:
    """{path: {"asset", "bytes", "sha256"}} for every published file."""
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)

def sha256_of(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def fetch_checkpoint(path: str) -> str:
    """Make sure `path` holds the published file, and return `path`.

    A local file that already matches is left alone. One that does not, because a
    training run overwrote it or was interrupted, is replaced by the published one.
    """
    entry = load_manifest()[path]
    dest = Path(path)
    if dest.exists():
        if dest.stat().st_size == entry["bytes"] and sha256_of(dest) == entry["sha256"]:
            print(f"{path} is already the published file")
            return path
        print(f"{path} differs from the published file: replacing it")

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest, done, total = hashlib.sha256(), 0, entry["bytes"]
    try:
        with urllib.request.urlopen(f"{CHECKPOINTS_URL}/{entry['asset']}") as r, \
             open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                print(f"\r  {path}: {done/1e6:.1f} / {total/1e6:.1f} MB", end="")
        print()
        if digest.hexdigest() != entry["sha256"]:
            raise OSError(f"{path}: the download is corrupted, please try again")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    return path

if __name__ == "__main__":
    import sys

    dest_dir = Path("data")
    dest_dir.mkdir(exist_ok=True)
    download_poker(dest_dir)
    download_tinystories(VALID_FILE, dest_dir)
    download_tinystories(INSTRUCT_VALID_FILE, dest_dir, INSTRUCT_URL)
    if "--train" in sys.argv:
        download_tinystories(TRAIN_FILE, dest_dir)
        download_tinystories(INSTRUCT_TRAIN_FILE, dest_dir, INSTRUCT_URL)
    else:
        print(f"Skipping {TRAIN_FILE} (2.23 GB) and {INSTRUCT_TRAIN_FILE} (2.66 GB)"
              f" — pass --train to download them.")
    if "--checkpoints" in sys.argv:
        for path in load_manifest():
            if path != TOKENS_FILE:
                fetch_checkpoint(path)
    if "--tokens" in sys.argv:
        fetch_checkpoint(TOKENS_FILE)
