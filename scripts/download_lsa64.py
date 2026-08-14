"""
Download the LSA64 dataset (Argentinian Sign Language, Ronchetti et al.).

Source: https://facundoq.github.io/datasets/lsa64/
Citation: Ronchetti, F., Quiroga, F., Estrebou, C., Lanzarini, L., Rosete, A.
  "LSA64: An Argentinian Sign Language Dataset." XXII Congreso Argentino de
  Ciencias de la Computacion (CACIC), 2016.

Raw version: 3200 videos = 64 signs x 10 signers x 5 repetitions, ~1.9GB.
Filename convention: {sign_id:03d}_{signer_id:03d}_{rep_id:03d}.mp4
"""
import argparse
import sys
import zipfile
from pathlib import Path

RAW_FILE_ID = "1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh"
RAW_URL = f"https://drive.google.com/uc?id={RAW_FILE_ID}"

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DATA_RAW))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "lsa64_raw.zip"

    if not zip_path.exists():
        import gdown

        print(f"Downloading LSA64 raw videos to {zip_path} ...")
        gdown.download(RAW_URL, str(zip_path), quiet=False)
    else:
        print(f"Zip already present at {zip_path}, skipping download.")

    if not zip_path.exists() or zip_path.stat().st_size < 10_000:
        print("Download failed or file too small.", file=sys.stderr)
        sys.exit(1)

    videos_dir = out_dir / "videos"
    videos_dir.mkdir(exist_ok=True)
    print(f"Extracting to {videos_dir} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(videos_dir)

    n_videos = len(list(videos_dir.rglob("*.mp4")))
    print(f"Done. {n_videos} .mp4 files found under {videos_dir}")


if __name__ == "__main__":
    main()
