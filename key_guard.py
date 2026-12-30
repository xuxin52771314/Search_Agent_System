#!/usr/bin/env python3
"""Check staged Git blobs or publishable files without printing matching text."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# This value is pinned to the project subdirectory when installing the hook.
HOOK_SCOPE = None
CREDENTIALS = Path.home() / "Library/Application Support/AA_banchmark/credentials.env"
TOKEN = re.compile(
    rb"(?i)(?:\b(?:querit-sk-|sk-|tvly-|gh[pousr]_|github_pat_)[a-z0-9_.-]{16,}"
    rb"|\bbearer[ \t]+[a-z0-9._~+/-]{16,}"
    rb"|-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    rb"|(?:api[_-]?key|access[_-]?token|client[_-]?secret)['\"]?\s*[:=][ \t]*['\"]?[a-z0-9_.+/-]{16,})"
)


def has_secret(data):
    if TOKEN.search(data):
        return True
    return any(
        value.encode() in data
        for name, value in os.environ.items()
        if name.endswith(("_API_KEY", "_ACCESS_TOKEN", "_CLIENT_SECRET"))
        and len(value) >= 12
    )


def check_output(text):
    if has_secret(text.encode()):
        raise ValueError("Possible credential in output. Refusing to write it.")
    return text


def git(*args):
    return subprocess.check_output(["git", *args])


def private_path(path):
    name = path.name.lower()
    return (
        (name != ".env.example" and (name.endswith(".env") or ".env." in name))
        or name.startswith(("credentials.", "secrets."))
        or name.endswith(
            (".pem", ".key", ".p12", ".pfx", ".log", ".local.toml", ".local.json")
        )
        or bool({"runs", ".venv"} & set(path.parts))
        or (
            "data" in path.parts
            and not re.fullmatch(
                r"data/(?:browsecomp/\d{3,4}|(?:deepsearchqa|omniscience)/\d{3}) [^/]+\.json",
                path.as_posix(),
            )
        )
    )


def scan(staged):
    if staged:
        paths = git(
            "diff",
            "--cached",
            "--name-only",
            "--relative",
            "--no-renames",
            "--diff-filter=AMT",
            "-z",
            "--",
            ".",
        )
    else:
        paths = git(
            "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."
        )
    failed = False
    for raw in filter(None, paths.split(b"\0")):
        path = Path(os.fsdecode(raw))
        blocked = private_path(path) or has_secret(raw)
        if not blocked:
            if staged:
                data = git("show", ":./" + str(path))
            elif path.is_symlink():
                data = os.fsencode(os.readlink(path))
            elif path.is_file():
                data = path.read_bytes()
            else:
                continue
            blocked = has_secret(data)
        if blocked:
            label = "[redacted path]" if has_secret(raw) else repr(str(path))
            print(
                "Blocked private file or possible credential:", label, file=sys.stderr
            )
            failed = True
    return int(failed)


def install():
    scope = os.fsdecode(git("rev-parse", "--show-prefix")).rstrip("\n")
    hook = Path(
        os.fsdecode(git("rev-parse", "--git-path", "hooks/pre-commit")).rstrip("\n")
    )
    if (
        subprocess.run(
            ["git", "config", "--get", "core.hooksPath"],
            stdout=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    ):
        raise SystemExit(
            "Custom hooksPath detected. Integrate key_guard.py --staged manually."
        )
    if hook.exists() or hook.is_symlink():
        raise SystemExit("Existing pre-commit hook left unchanged.")
    source = (
        Path(__file__)
        .read_text()
        .replace("HOOK_SCOPE = None", f"HOOK_SCOPE = {scope!r}", 1)
    )
    hook.parent.mkdir(exist_ok=True)
    with hook.open("x") as file:
        file.write(source)
    hook.chmod(0o700)
    print("Installed pre-commit check for", scope or ".")


def main():
    if HOOK_SCOPE is not None:
        if HOOK_SCOPE and not Path(HOOK_SCOPE).is_dir():
            return 0
        os.chdir(HOOK_SCOPE or ".")
        return scan(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if args.install:
        install()
        return 0
    return scan(args.staged)


if __name__ == "__main__":
    sys.exit(main())
