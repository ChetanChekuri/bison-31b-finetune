"""Run on the trusted workstation. Requires Python 3.11 and OpenSSH."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "ChetanChekuri/bison-31b-finetune"
ADAPTERS = tuple(f"adapter-{i}.safetensors" for i in range(1, 5))
FILES = ("latest.pt", *ADAPTERS)
# Keep the same open file descriptor through hashing and streaming, even if
# train.py atomically replaces latest.pt while a transfer is in flight.
SEND = """
import hashlib, os, shutil, sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.is_file() or p.is_symlink():
    print("absent")
else:
    with p.open("rb") as f:
        size=os.fstat(f.fileno()).st_size
        digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest==sys.argv[2]:
            print("unchanged")
        else:
            print(digest,size,flush=True)
            f.seek(0)
            shutil.copyfileobj(f,sys.stdout.buffer,1024*1024)
"""


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def commit(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def receive(stream, folder, name):
    header = stream.readline(128).decode("ascii").strip()
    if header in ("absent", "unchanged"):
        return None
    if not re.fullmatch(r"[a-f0-9]{64} [0-9]{1,10}", header):
        raise ValueError("Missing or invalid transfer header")
    digest, count = header.split()
    size = int(count)
    limit = 450 if name == "latest.pt" else 160
    if not 0 < size <= limit * 1024**2:
        raise ValueError("Unexpected artifact size")
    tmp = folder / (name + ".partial")
    h = hashlib.sha256()
    try:
        with tmp.open("wb") as f:
            while size:
                chunk = stream.read(min(1024 * 1024, size))
                if not chunk:
                    raise ValueError("Short transfer")
                size -= len(chunk)
                h.update(chunk)
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        if digest != h.hexdigest():
            raise ValueError("Failed SHA-256 verification")
        return tmp, digest
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def pull(args, folder, state, name):
    previous = state.get(name, {})
    dest = folder / previous.get("file", name)
    known = previous.get("sha256", "")
    if not dest.is_file() or sha(dest) != known:
        known = ""
    source = str(Path(args.remote) / name)
    command = ["python3", "-c", SEND, source, known]
    if args.host:
        command = [
            "ssh",
            "-a",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=15",
            "-oServerAliveInterval=10",
            "-oServerAliveCountMax=3",
            "-p",
            str(args.port),
            args.host,
            shlex.join(command),
        ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            received = receive(proc.stdout, folder, name)
            if proc.wait(timeout=20):
                raise RuntimeError(f"Source failed for {name}")
        except BaseException:
            proc.kill()
            raise
    if received is None:
        return
    tmp, digest = received
    if name == "latest.pt":
        dest = folder / (
            "resume-b.pt" if previous.get("file") == "resume-a.pt" else "resume-a.pt"
        )
        if known:
            state["previous"] = previous
    elif previous and previous["sha256"] != digest:
        tmp.unlink()
        raise ValueError(
            "Adapter changed. Use a separate backup directory for a new run."
        )
    os.replace(tmp, dest)
    state[name] = {"file": dest.name, "sha256": digest, "saved_at": int(time.time())}
    commit(folder / "index.json", state)
    print(f"Verified {name} -> {dest} ({digest[:12]})", flush=True)


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True, timeout=240).strip()


def assets(tag):
    release = json.loads(gh("api", f"repos/{REPO}/releases/tags/{tag}"))
    if release["tag_name"] != tag or not release["prerelease"]:
        raise ValueError("Unexpected GitHub release")
    return {item["name"]: item for item in release["assets"]}


def mirror(folder, state):
    # An unpredictable per-run tag isolates these rotating slots from other runs.
    if not any(k in state for k in FILES):
        return
    tag = state["release"]
    if not state.get("created"):
        note = (
            "Two rotating training checkpoints and completed LoRA adapters. "
            "Use the most recently updated resume file with a verified SHA-256 digest. "
            "The dataset is excluded. See the repository README for recovery."
        )
        existing = json.loads(gh("api", f"repos/{REPO}/releases?per_page=100"))
        if not any(r["tag_name"] == tag for r in existing):
            gh(
                "release",
                "create",
                tag,
                "-R",
                REPO,
                "--prerelease",
                "--latest=false",
                "--title",
                tag,
                "--notes",
                note,
            )
        state["created"] = True
        commit(folder / "index.json", state)
    remote = assets(tag)
    for key in ("latest.pt", *ADAPTERS):
        if key not in state:
            continue
        record = state[key]
        if record["file"] not in (
            ("resume-a.pt", "resume-b.pt") if key == "latest.pt" else (key,)
        ):
            raise ValueError("Unexpected file in backup index")
        path = folder / record["file"]
        if path.is_symlink():
            raise ValueError("Backup cannot be a symlink")
        digest = record["sha256"]
        if sha(path) != digest:
            raise ValueError(f"Local corruption in {path}")
        if key == "latest.pt":
            slots = ["resume-a.pt", "resume-b.pt"]
            matched = next(
                (
                    s
                    for s in slots
                    if remote.get(s, {}).get("digest") == "sha256:" + digest
                ),
                None,
            )
            if matched:
                if state.get("managed", {}).get(matched) != remote[matched]["id"]:
                    state.setdefault("managed", {})[matched] = remote[matched]["id"]
                    commit(folder / "index.json", state)
                continue

            # Always replace a missing or incomplete slot first, then the oldest.
            def order(s, remote=remote):
                item = remote.get(s, {})
                return item.get("updated_at", "") if item.get("digest") else ""

            name = min(slots, key=order)
        else:
            name = key
            if remote.get(name, {}).get("digest") == "sha256:" + digest:
                continue
            if remote.get(name, {}).get("digest"):
                raise ValueError("Refusing to replace a completed adapter")
        if (
            name in remote
            and state.get("managed", {}).get(name) != remote[name]["id"]
            and remote[name].get("digest")
        ):
            raise ValueError("Unexpected asset owner. Use a fresh run directory.")
        with tempfile.TemporaryDirectory(dir=folder) as d:
            link = Path(d) / name
            os.link(path, link)
            gh(
                "release",
                "upload",
                tag,
                str(link),
                "-R",
                REPO,
                *(["--clobber"] if name in remote else []),
            )
        remote = assets(tag)
        if remote[name].get("digest") != "sha256:" + digest:
            raise ValueError(f"GitHub did not verify {name}")
        state.setdefault("managed", {})[name] = remote[name]["id"]
        commit(folder / "index.json", state)
        print(
            f"Verified https://github.com/{REPO}/releases/tag/{tag} / {name}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--host", help="SSH destination, e.g. root@HOST")
    source.add_argument(
        "--local", type=Path, help="Local test source. Uploads disabled."
    )
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote", default="/workspace/bison-night/run")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory per run, reuse for resume",
    )
    parser.add_argument(
        "--github",
        action="store_true",
        help=f"Publish checkpoints and adapters to {REPO}",
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--minutes", type=int, default=240, help="Maximum local polling window"
    )
    args = parser.parse_args()
    if args.local:
        if args.github:
            parser.error("Local test sources cannot be published")
        args.remote = str(args.local.resolve())
    elif not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", args.host):
        parser.error("Invalid SSH host")
    if args.minutes < 1:
        parser.error("Use a positive number of minutes")
    os.umask(0o077)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index = folder / "index.json"
    if index.exists():
        state = json.loads(index.read_text())
    else:
        state = {
            "release": "bison-run-" + os.urandom(8).hex(),
            "test": bool(args.local),
        }
        commit(index, state)
    if bool(args.local) != state["test"]:
        parser.error("Use a separate output folder for test runs")
    print(
        "Backup folder",
        folder,
        "GitHub",
        REPO if args.github else "disabled",
        flush=True,
    )
    deadline = time.monotonic() + args.minutes * 60
    while True:
        started = time.monotonic()
        failed = False
        try:
            for name in FILES:
                pull(args, folder, state, name)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            print("Download failed", e, file=sys.stderr, flush=True)
            failed = True
        # Retry an interrupted GitHub upload even if the GPU has gone offline.
        if args.github:
            try:
                mirror(folder, state)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
                print("GitHub mirror failed", e, file=sys.stderr, flush=True)
                failed = True
        if args.once or time.monotonic() >= deadline:
            return int(failed)
        time.sleep(max(0, min(deadline, started + 300) - time.monotonic()))


if __name__ == "__main__":
    sys.exit(main())
