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
import os
import sys
import zipfile
from pathlib import Path

RAW_FILE_ID = "1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh"
RAW_URL = f"https://drive.google.com/uc?id={RAW_FILE_ID}"

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"


def _sanitize_windows_arcname(arcname: str, pathsep: str) -> str:
    """Port of CPython's zipfile.ZipFile._sanitize_windows_name: replace
    Windows-illegal filename characters with "_" and strip trailing dots
    from each path component. CPython only applies this when running on
    Windows (os.path.sep == "\\\\"); ported locally rather than calling that
    private method directly, so _cpython_zipfile_arcname below applies the
    identical transformation under the identical condition.
    """
    illegal = ':<>|"?*'
    table = str.maketrans(illegal, "_" * len(illegal))
    arcname = arcname.translate(table)
    parts = (part.rstrip(".") for part in arcname.split(pathsep))
    return pathsep.join(part for part in parts if part)


def _cpython_zipfile_arcname(filename: str) -> str:
    """Reproduce the path zipfile.ZipFile._extract_member() actually builds
    for a member's filename, so validation can check the identical path
    that gets written rather than a differently-computed one.

    Ported directly from CPython's zipfile source: it deletes "../", ".",
    and empty path components outright (rather than semantically collapsing
    "x/.." against the preceding "x"), strips drive letters/UNC prefixes,
    and — only on Windows — replaces illegal characters and trailing dots
    in each component (see _sanitize_windows_arcname). Naively resolving the
    member's raw filename against dest_dir can therefore disagree with what
    actually gets written whenever a member name contains an internal "."
    or ".." — e.g. "a/../link/evil.txt" naively resolves to
    ".../link/evil.txt", but zipfile actually writes ".../a/link/evil.txt".
    That mismatch is exploitable, not just cosmetic: if dest_dir/a/link is a
    pre-existing symlink pointing outside dest_dir, checking the naively-
    resolved (and non-existent) ".../link/evil.txt" path never touches that
    symlink at all, while the real write does — an earlier version of this
    function had exactly this gap for POSIX-style "../" traversal, confirmed
    empirically and fixed by matching CPython's own path construction here;
    the Windows-only character/trailing-dot sanitization step existed for
    the same reason (a differently-sanitized component could likewise hide
    a pre-existing symlink from validation) but was initially missing here
    and has since been added, matching this project's documented Windows
    support in README.md.
    """
    arcname = filename.replace("/", os.path.sep)
    if os.path.altsep:
        arcname = arcname.replace(os.path.altsep, os.path.sep)
    arcname = os.path.splitdrive(arcname)[1]
    invalid_path_parts = ("", os.path.curdir, os.path.pardir)
    arcname = os.path.sep.join(x for x in arcname.split(os.path.sep) if x not in invalid_path_parts)
    if os.path.sep == "\\":
        arcname = _sanitize_windows_arcname(arcname, os.path.sep)
    return arcname


def _safe_extract(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """Extract `zf` into `dest_dir`, refusing to extract anything if any
    entry's real write location (as zipfile.ZipFile._extract_member() will
    actually compute it, not a differently-collapsed reading of the raw
    member name) falls outside dest_dir.

    CPython's own extractall() already strips "../", ".", and absolute-
    path/drive components from a member's filename before joining it to the
    target directory, so filename content *alone* — e.g. a member literally
    named "../evil.txt" — can never make extractall() write outside
    dest_dir on a real Python install; it lands safely inside dest_dir
    under a different (component-stripped) name instead. Confirmed
    empirically. So this function does not reject those on their own —
    doing so isn't necessary to prevent an actual escape, since none
    occurs. (Refusing suspicious-looking names on principle, independent of
    whether they'd actually escape, would be a reasonable separate policy
    for a dataset archive that's meant to expose tampering — just not the
    same thing as containment, and not implemented here; this function's
    only job is the latter.)

    What extractall() genuinely cannot defend against is a symlink already
    present inside dest_dir (left over from a prior run, or a shared/
    compromised directory) pointing elsewhere: it opens the computed
    target path with a plain open(), which follows real filesystem
    symlinks with no containment check at all. Confirmed empirically two
    ways: (1) a pre-existing dest_dir/link -> /outside symlink plus a
    member named "link/evil.txt" writes outside dest_dir; (2) less
    obviously, a member name with an internal ".." plus a symlink deeper in
    the tree — e.g. dest_dir/a/link -> /outside plus a member named
    "a/../link/evil.txt" — also escapes, because zipfile deletes the ".."
    token outright rather than semantically collapsing "a/.." against the
    preceding "a", so the real write path keeps "a" (and passes through
    dest_dir/a/link) even though a naive collapse of the raw name would
    resolve to ".../link/evil.txt" and never touch that symlink. That
    second case is exactly why validation below uses
    _cpython_zipfile_arcname to compute the SAME path zipfile will write,
    rather than resolving the raw member name directly — a prior version
    of this check did the latter and missed that combined case, confirmed
    empirically and fixed.

    Every member is validated before extracting any of them, so a rejected
    entry doesn't leave a partially-extracted directory from validation
    failing partway through (extraction itself can still fail partway from
    unrelated causes like a corrupt/truncated archive or a full disk).

    Not covered: a symlink that appears inside dest_dir *after* validation
    but before extractall() reaches that entry (a TOCTOU race, only
    relevant if something else can write into dest_dir concurrently — not
    a concern for this script's own single-threaded, single-process use).
    """
    dest_dir = dest_dir.resolve()
    for member in zf.infolist():
        arcname = _cpython_zipfile_arcname(member.filename)
        member_path = (dest_dir / arcname).resolve()
        if not member_path.is_relative_to(dest_dir):
            raise ValueError(f"Refusing to extract unsafe zip entry: {member.filename!r}")
    zf.extractall(dest_dir)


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
        _safe_extract(zf, videos_dir)

    n_videos = len(list(videos_dir.rglob("*.mp4")))
    print(f"Done. {n_videos} .mp4 files found under {videos_dir}")


if __name__ == "__main__":
    main()
