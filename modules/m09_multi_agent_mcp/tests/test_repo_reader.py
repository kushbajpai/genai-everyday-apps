from __future__ import annotations

from pathlib import Path

import pytest

from m09_multi_agent_mcp.repo_reader import RepoAccessError, RepoReader


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("a = 1\nb = 2\nc = 3\n")
    (root / ".env").write_text("SECRET=1\n")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "outside.txt").write_text("secret\n")
    (tmp_path / "repo-evil").mkdir()
    (tmp_path / "repo-evil" / "x.py").write_text("x = 1\n")
    return root


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "C:/Windows/win.ini", "pkg/../../outside.txt", "../repo-evil/x.py"])
def test_escapes_are_rejected(repo: Path, path: str) -> None:
    with pytest.raises(RepoAccessError):
        RepoReader(repo).read_file(path)


def test_symlink_escape_is_rejected(repo: Path, tmp_path: Path) -> None:
    (repo / "link.txt").symlink_to(tmp_path / "outside.txt")
    reader = RepoReader(repo)
    with pytest.raises(RepoAccessError, match="escapes"):
        reader.read_file("link.txt")
    assert "link.txt" not in reader.list_files("*").files


def test_policy_denies_secrets_and_binary(repo: Path) -> None:
    reader = RepoReader(repo)
    with pytest.raises(RepoAccessError, match="denied"):
        reader.read_file(".env")
    with pytest.raises(RepoAccessError, match="binary"):
        reader.read_file("blob.bin")


def test_read_slice_is_numbered(repo: Path) -> None:
    sliced = RepoReader(repo).read_file("pkg/mod.py", 2, 3)
    assert sliced.content == "b = 2\nc = 3\n"
    assert sliced.numbered == "2 | b = 2\n3 | c = 3"
    assert sliced.total_lines == 3


def test_size_limit(repo: Path) -> None:
    with pytest.raises(RepoAccessError, match="limit"):
        RepoReader(repo, max_file_bytes=4).read_file("pkg/mod.py")


def test_search_literal_and_regex(repo: Path) -> None:
    reader = RepoReader(repo)
    assert [(m.path, m.line) for m in reader.search("b = 2").matches] == [("pkg/mod.py", 2)]
    assert len(reader.search(r"^[abc] =", regex=True).matches) == 3
    with pytest.raises(RepoAccessError):
        reader.search("(", regex=True)


def test_glob_cannot_climb(repo: Path) -> None:
    with pytest.raises(RepoAccessError):
        RepoReader(repo).list_files("../**/*.py")
