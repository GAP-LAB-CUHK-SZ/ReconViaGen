"""Cross-host atomic claims on the shared CephFS (no heavy imports: also used from the RecGen pixi env)."""
import os, socket, time
from pathlib import Path

HOST = socket.gethostname()
STALE_S = 3 * 3600  # a claim from another host is taken over only after this long (pids are not visible across hosts)


def claim(path):
    """Serialize stale-owner replacement on a cross-host CephFS advisory lock."""
    import fcntl
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                host, pid, t = path.read_text().split()
                if host == HOST:
                    os.kill(int(pid), 0); return False
                if time.time() - float(t) < STALE_S: return False
            except (ProcessLookupError, ValueError, FileNotFoundError):
                pass
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC)
        try:
            os.write(fd, f'{HOST} {os.getpid()} {time.time():.0f}'.encode())
        finally:
            os.close(fd)
    return True
