import zipfile

import pytest

from scripts.download_lsa64 import _safe_extract, _sanitize_windows_arcname


def _make_zip(zip_path, entries):
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, content in entries.items():
            zf.writestr(name, content)


def test_safe_extract_writes_normal_entries(tmp_path):
    zip_path = tmp_path / "good.zip"
    _make_zip(zip_path, {"videos/001_001_001.mp4": b"fake video bytes"})

    dest = tmp_path / "out"
    dest.mkdir()
    with zipfile.ZipFile(zip_path) as zf:
        _safe_extract(zf, dest)

    extracted = dest / "videos" / "001_001_001.mp4"
    assert extracted.read_bytes() == b"fake video bytes"


@pytest.mark.parametrize(
    "traversal_name, expected_relative_path",
    [
        ("../evil.txt", "evil.txt"),
        ("../../etc/evil.txt", "etc/evil.txt"),
        ("videos/../../evil.txt", "videos/evil.txt"),
    ],
)
def test_safe_extract_neutralizes_traversal_names_without_a_symlink(
    tmp_path, traversal_name, expected_relative_path
):
    """A traversal-looking name with no pre-existing symlink involved can't
    actually escape dest_dir — CPython's own zipfile strips the "../"/"."
    components and writes it to a safe, if differently-named, location
    inside dest_dir instead (confirmed empirically). _safe_extract's job is
    containment, not flagging suspicious-looking names on principle, so it
    lets this through rather than reject an entry that wouldn't actually
    escape."""
    zip_path = tmp_path / "traversal.zip"
    _make_zip(zip_path, {traversal_name: b"content"})

    dest = tmp_path / "out"
    dest.mkdir()
    with zipfile.ZipFile(zip_path) as zf:
        _safe_extract(zf, dest)

    extracted = dest / expected_relative_path
    assert extracted.read_bytes() == b"content"
    assert not (tmp_path / "evil.txt").exists()


def test_safe_extract_aborts_entirely_when_one_entry_actually_escapes(tmp_path):
    """A zip with one good entry and one entry that actually escapes (via a
    pre-existing symlink) should extract nothing at all — validating every
    member before extracting any of them avoids leaving a partially-
    extracted directory from a tampered archive."""
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "link").symlink_to(outside)

    zip_path = tmp_path / "mixed.zip"
    _make_zip(
        zip_path,
        {
            "videos/001_001_001.mp4": b"fake video bytes",
            "link/evil.txt": b"escaped!",
        },
    )

    with zipfile.ZipFile(zip_path) as zf:
        with pytest.raises(ValueError, match="unsafe zip entry"):
            _safe_extract(zf, dest)

    assert not (outside / "evil.txt").exists()
    # only the pre-existing symlink itself remains; nothing from the zip was extracted
    assert [p.name for p in dest.iterdir()] == ["link"]


def test_safe_extract_rejects_escape_through_pre_existing_symlink(tmp_path):
    """Unlike pure filename traversal (which zipfile's own extractall()
    already neutralizes), a pre-existing symlink inside dest_dir pointing
    elsewhere lets plain extractall() write outside dest_dir for real —
    confirmed directly against plain zipfile.ZipFile.extractall() below.
    _safe_extract must catch this via Path.resolve() following the symlink.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "link").symlink_to(outside)

    zip_path = tmp_path / "symlink_escape.zip"
    _make_zip(zip_path, {"link/evil_via_symlink.txt": b"escaped!"})

    # Confirm the underlying risk is real: plain extractall() actually
    # writes through the symlink and outside dest.
    plain_dest = tmp_path / "plain_out"
    plain_dest.mkdir()
    (plain_dest / "link").symlink_to(outside)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(plain_dest)
    assert (outside / "evil_via_symlink.txt").exists()
    (outside / "evil_via_symlink.txt").unlink()  # reset for the real assertion below

    with zipfile.ZipFile(zip_path) as zf:
        with pytest.raises(ValueError, match="unsafe zip entry"):
            _safe_extract(zf, dest)

    assert not (outside / "evil_via_symlink.txt").exists()


def test_safe_extract_rejects_internal_dotdot_combined_with_nested_symlink(tmp_path):
    """A member name with an internal ".." combined with a pre-existing
    symlink deeper in the tree is a distinct bypass from the simple cases
    above: naively resolving the raw member name (e.g. "a/../link/x.txt")
    collapses "a/.." away and never even looks at dest/a/link, while
    zipfile's real extraction deletes the ".." token instead of collapsing
    it and so writes through dest/a/link, which is where the escape
    actually happens. Confirmed empirically (and previously missed by an
    earlier version of _safe_extract that resolved the member's raw
    filename directly instead of reproducing zipfile's own path
    construction first).
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "out"
    (dest / "a").mkdir(parents=True)
    (dest / "a" / "link").symlink_to(outside)

    zip_path = tmp_path / "nested_escape.zip"
    _make_zip(zip_path, {"a/../link/evil.txt": b"nested escape!"})

    with zipfile.ZipFile(zip_path) as zf:
        with pytest.raises(ValueError, match="unsafe zip entry"):
            _safe_extract(zf, dest)

    assert not (outside / "evil.txt").exists()


@pytest.mark.parametrize(
    "name, expected",
    [
        ("link:evil", "link_evil"),
        ('a:b<c>d|e"f?g*h', "a_b_c_d_e_f_g_h"),
        ("trailing.dots...", "trailing.dots"),
        ("normal_name.mp4", "normal_name.mp4"),
    ],
)
def test_sanitize_windows_arcname_matches_cpython(name, expected):
    """Cross-checked directly against zipfile.ZipFile._sanitize_windows_name
    (the private CPython method this is a local port of) for each case, not
    just asserted against a hand-computed expected value — this is a pure
    string transformation, so it's testable on any platform even though
    _cpython_zipfile_arcname only actually calls it when os.path.sep is a
    backslash (i.e. on Windows)."""
    assert _sanitize_windows_arcname(name, "\\") == expected
    assert _sanitize_windows_arcname(name, "\\") == zipfile.ZipFile._sanitize_windows_name(name, "\\")
