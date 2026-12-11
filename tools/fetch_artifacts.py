#!/usr/bin/env python3
"""List and download the published robotics artifacts, including private GitHub assets."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile


REPOSITORY = Path(__file__).resolve().parents[1]


def catalog():
    rows = {}
    for line in (REPOSITORY / "artifacts/index.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError(f"Duplicate artifact ID: {row['id']}")
        rows[row["id"]] = row
    return rows


def github_token(repository):
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
    if token:
        return token
    if shutil.which("gh"):
        result = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    if shutil.which("git"):
        result = subprocess.run(
            ["git", "-c", "credential.interactive=false", "credential", "fill"],
            input=f"protocol=https\nhost=github.com\npath={repository}.git\n\n",
            capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        for line in result.stdout.splitlines():
            if line.startswith("password="):
                return line.partition("=")[2]
    return None


def checked(path, expected):
    if path.is_file() and path.stat().st_size == expected:
        return path
    raise ValueError(f"Expected {expected:,} bytes at {path}. Move aside any incomplete copy and retry.")


def download(row, destination):
    """Stream into a sibling temporary file so interruptions leave no partial destination."""
    if destination.exists():
        return checked(destination, row["bytes"])
    repo = row["repository"]
    is_blob = row["kind"] == "git_file"
    endpoint = f"git/blobs/{row['blob']}" if is_blob else f"releases/assets/{row['asset_id']}"
    accept = "application/vnd.github.raw+json" if is_blob else "application/octet-stream"
    request = urllib.request.Request(f"https://api.github.com/repos/{repo}/{endpoint}",
                                     headers={"Accept": accept, "User-Agent": "mahjong-artifact-client"})
    token = github_token(repo)
    if token:
        # Credentials apply only to the API endpoint. Signed storage redirects are anonymous.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        partial = Path(temp) / "download"
        try:
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"GitHub returned HTTP {exc.code} for {row['id']}. "
                             f"Use a GitHub login with read access to {repo}.") from None
        checked(partial, row["bytes"])
        partial.replace(destination)
    return destination


def store_file(source, destination):
    if destination.exists():
        return checked(destination, source.stat().st_size)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        partial = Path(temp) / "copy"
        try:
            os.link(source, partial)
        except OSError:
            shutil.copyfile(source, partial)
        partial.replace(destination)
    return destination


def archive_file(row, root, cache, scratch):
    permanent = root / row["path"] if row["kind"] == "archive" else None
    if permanent and permanent.exists():
        return checked(permanent, row["bytes"])
    if cache is not None:
        return download(row, cache / row["asset"])
    return download(row, permanent if permanent is not None else scratch / row["asset"])


def extract_member(archive, member, expected, destination):
    if destination.exists():
        return checked(destination, expected)
    if archive.getinfo(member).file_size != expected:
        raise ValueError(f"Unexpected member size for {member}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        partial = Path(temp) / "member"
        with archive.open(member) as data, partial.open("wb") as out:
            shutil.copyfileobj(data, out, length=1024 * 1024)
        checked(partial, expected)
        partial.replace(destination)
    return destination


def install_adapter(row, archive_path, target):
    members = row["checkpoint_members"]
    if target.exists():
        for member, size in members.items():
            checked(target / member, size)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp, zipfile.ZipFile(archive_path) as zf:
        staged = Path(temp) / "checkpoint"
        for member, size in members.items():
            parts = Path(member)
            if parts.is_absolute() or ".." in parts.parts:
                raise ValueError(f"Invalid checkpoint path: {member}")
            extract_member(zf, member, size, staged / parts)
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            for member, size in members.items():
                checked(target / member, size)
    return target


def fetch(row, rows, root, cache, scratch):
    kind = row["kind"]
    if kind == "openpi":
        from openpi.shared import download as openpi_download
        return openpi_download.maybe_download(row["uri"], gs={"token": "anon"})
    target = root / row["path"]
    if kind == "huggingface":
        from huggingface_hub import snapshot_download
        return snapshot_download(row["repository"], revision=row["revision"], local_dir=target,
                                 allow_patterns=row["files"])
    if kind == "git_group":
        with (REPOSITORY / row["manifest"]).open() as stream:
            for line in stream:
                item = json.loads(line)
                relative = Path(item["member"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Invalid collection member: {relative}")
                download(dict(item, repository=row["repository"], kind="git_file",
                              id=f"{row['id']}/{relative}"), target / relative)
        return target
    if kind == "git_file":
        return download(row, target)
    if kind == "member":
        if target.exists():
            return checked(target, row["bytes"])
        source = archive_file(rows[row["archive"]], root, cache, scratch)
        with zipfile.ZipFile(source) as archive:
            return extract_member(archive, row["member"], row["bytes"], target)
    if kind == "adapter" and target.is_dir():
        for member, size in row["checkpoint_members"].items():
            checked(target / member, size)
        return target
    source = archive_file(row, root, cache, scratch)
    if kind == "adapter":
        return install_adapter(row, source, target)
    if kind == "archive":
        return source if source == target else store_file(source, target)
    raise ValueError(f"Unknown artifact kind: {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List artifact IDs, kinds and sizes")
    listing.add_argument("search", nargs="?", default="", help="Filter IDs and descriptions")
    commands.add_parser("show", help="Print an artifact's provenance and destination").add_argument("id")
    get = commands.add_parser("fetch", help="Fetch one or more IDs")
    get.add_argument("ids", nargs="+")
    get.add_argument("--root", type=Path, default=REPOSITORY, help="Output tree for project and encoder files")
    get.add_argument("--cache", type=Path, help="Keep or reuse release archives here under original filenames")
    args = parser.parse_args()
    rows = catalog()
    if args.command == "list":
        for key, row in rows.items():
            if args.search.lower() in (key + " " + row.get("description", "")).lower():
                size = f"{row['bytes']:,} bytes" if "bytes" in row else "upstream"
                print(f"{key:54} {row['kind']:12} {size}")
        return
    ids = [args.id] if args.command == "show" else args.ids
    for key in ids:
        if key not in rows:
            parser.error(f"Unknown artifact {key!r}. Use list to see the available IDs.")
    if args.command == "show":
        print(json.dumps(rows[args.id], indent=2, ensure_ascii=False))
        return
    root = args.root.expanduser().resolve()
    cache = args.cache.expanduser().resolve() if args.cache is not None else None
    with tempfile.TemporaryDirectory() as temp:
        for key in ids:
            path = fetch(rows[key], rows, root, cache, Path(temp))
            print(f"{key} -> {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
