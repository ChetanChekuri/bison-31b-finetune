"""Pull only known outputs. Validate streamed bytes before making each file visible."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

OUT = Path("data/round4/results")
ADAPTERS = [f"adapter-{j}.safetensors" for j in range(1, 5)]
DATA = ["dev.json", "selection.json", "parent.jsonl", "candidate.jsonl", "latest.pt"]
SEND = """
import os,sys,shutil,hashlib
from pathlib import Path
p=Path(sys.argv[1])
if not p.is_file() or p.is_symlink():
    print("absent")
else:
    with p.open('rb') as f:
        print(os.fstat(f.fileno()).st_size,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
        f.seek(0)
        shutil.copyfileobj(f,sys.stdout.buffer,1024*1024)
"""


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pull(ssh, remote, dest, limit):
    proc = subprocess.Popen(
        ssh + [shlex.join(["python3", "-c", SEND, "/workspace/round4/" + remote])],
        stdout=subprocess.PIPE,
    )
    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        header = proc.stdout.readline(128).decode().strip()
        if header == "absent" and proc.wait(timeout=10) == 0:
            return False
        if not re.fullmatch(r"[0-9]{1,10} [0-9a-f]{64}", header):
            raise ValueError("unexpected response " + repr(header))
        n, h = header.split()
        remaining = int(n)
        if not 0 < remaining <= limit:
            raise ValueError("unexpected size")
        with tmp.open("wb") as f:
            while remaining:
                buf = proc.stdout.read(min(remaining, 1024 * 1024))
                if not buf:
                    raise ValueError("short download")
                remaining -= len(buf)
                f.write(buf)
            f.flush()
            os.fsync(f.fileno())
        if proc.wait(timeout=20) != 0 or sha(tmp) != h:
            raise ValueError("transfer failed")
        os.replace(tmp, dest)
        print("verified", dest.name, n, h[:12], flush=True)
        return True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def check():
    selected = json.loads((OUT / "selection.json").read_text())["selected"]
    files = set(ADAPTERS + DATA)
    if selected == 0:
        files.remove("candidate.jsonl")
    manifest = (OUT / "final.sha256").read_text().splitlines()
    assert len(manifest) == len(files)
    for line in manifest:
        h, name = line.split()
        assert name in files and sha(OUT / name) == h
        files.remove(name)
    assert not files
    print("All final hashes verified", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    if not re.fullmatch(r"[A-Za-z0-9.\-]+", args.host):
        raise ValueError("host")
    ssh = [
        "ssh",
        "-a",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=15",
        "-oServerAliveInterval=10",
        "-oServerAliveCountMax=3",
        "-p",
        str(args.port),
        "root@" + args.host,
    ]
    OUT.mkdir(exist_ok=True, parents=True)
    end = int((OUT.parent / "start").read_text()) + 5220
    while time.time() < end:
        try:
            status = subprocess.check_output(
                ssh
                + [
                    "cd /workspace/round4; ls -1 run/ 2>/dev/null; if test -f exitcode; then echo exit=$(cat exitcode); fi"
                ],
                timeout=40,
                text=True,
            ).splitlines()
            done = "exit=0" in status and "final.sha256" in status
            for name in [
                *ADAPTERS,
                "parent.jsonl",
                "candidate.jsonl",
                "selection.json",
                "dev.json",
                "latest.pt",
                "final.sha256",
            ]:
                if name not in status or (
                    (OUT / name).is_file() and name != "dev.json"
                ):
                    continue
                if name in ("dev.json", "latest.pt", "final.sha256") and not done:
                    continue
                maxsize = (
                    360000000
                    if name == "latest.pt"
                    else 122000000
                    if name in ADAPTERS
                    else 2000000
                )
                if not pull(ssh, "run/" + name, OUT / name, maxsize):
                    raise ValueError(name + " gone")
            if done:
                check()
                if not pull(ssh, "full.log", OUT / "full.log", 2000000):
                    raise ValueError("missing log")
                return
            if any(s.startswith("exit=") for s in status):
                raise SystemExit("Job exited without completion")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print("backup error", exc, flush=True)
            if args.once:
                raise
        if args.once:
            return
        time.sleep(55)
    raise SystemExit("Backup timeout")


if __name__ == "__main__":
    main()
