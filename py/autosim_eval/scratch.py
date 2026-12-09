"""Node-local scratch budget for the data plane.

Two families of directory dominate a run's disk footprint, and both land on `/tmp` by default:

* the split-decode cache (`autosim-split-cache-*`, one pickle per decode key) — see `_cached_load` in
  `runner.py`;
* the per-evaluation scratch (`autosim-eval-*`) that carries request/fit/response `.npz` between the
  parent and the sandboxed child.

Both scale with the dataset: decoded field data is `float32` (see `decode.py`), so one frame costs
`prod(grid) * n_fields * 4` bytes, and a split costs that times `(n_input + horizon)` times the
number of samples. Measured for a 128^3 dataset with 4 fields decoded as float64 (67 MB/frame): a
single cache entry was 5-10 GB, a whole run's cache reached 48 GB, and one eval scratch reached
29 GB. Each halves under the float32 decode (33 MB/frame); the caps below are sized to the float64
numbers. On these compute nodes `/tmp` is NOT a separate filesystem — it sits on
the 194 GB root disk shared with every other tenant — so an unbounded run is a denial of service
against its neighbours even while it is perfectly healthy, and jobs scheduled onto the node
afterwards die of ENOSPC.

This module is the budget: a byte cap with LRU eviction for the cache, a free-space floor that both
families respect, and registration so a scratch directory is removed when the process is signalled
rather than only when it returns normally.

Everything here is *storage* policy. Evicting a cache entry costs a re-decode and nothing else — the
decode is deterministic in its key, so cached and re-decoded arrays are identical. No knob in this
module can change a score.
"""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

GIB = 1 << 30

#: Backstop on the total size of one run's split-decode cache. The loop varies `splits` and
#: `rolloutHorizon` between the selection, gate and control evals, and each combination is a separate
#: entry holding the same underlying windows, so the directory grows in whole multiples of a split.
#:
#: The default is a BACKSTOP, not a target, and deliberately above the largest measured run
#: (`mixing_ds`: 20.4 + 20.4 + 10.2 = 51 GB in three entries). A tighter cap is a
#: throughput decision, not a free win: an entry evicted while it is still hot is re-decoded on the
#: next eval, and with two hot keys of 20.4 GB each, any cap between 21 and 41 GB evicts one of them
#: on every alternation and re-decodes forever. Tune it per workload — the headroom check below is
#: what actually keeps a run from filling a shared disk, and it never thrashes because it only
#: declines when the disk really is nearly full.
CACHE_MAX_BYTES = 64 * GIB

#: Headroom that must remain on the scratch filesystem after a write, ON TOP of the bytes that write
#: is about to consume. Below it the cache silently declines (a miss is only slower) and an eval
#: scratch refuses LOUDLY — filling a shared root disk fails other users' jobs, which is strictly
#: worse than failing this one with a message that names the filesystem.
#:
#: It is headroom rather than an absolute floor on purpose. An absolute floor cannot be right for
#: both a 2D dataset (a ~0.5 GB eval, which a node with 8 GB free should absolutely run) and a 3D one
#: (a ~29 GB eval, which the same node should absolutely refuse); sizing the check against the
#: caller's own estimate is right for both.
#:
#: THIS is the setting that makes a run unable to fill a node.
#:
#: THE DEFAULT IS PROPORTIONAL, NOT FLAT. A flat 16 GiB, sized for a 29 GiB eval, is 6.7x the
#: requirement of a 2.4 GiB eval, and refuses that eval on a node with 18.2 GiB free
#: (18.2 - 2.4 = 15.8 < 16.0). A lower flat constant keeps the same cliff further down and weakens
#: the protection for the large datasets. The headroom is sized against the same estimate the
#: check already receives:
#:
#:     headroom = max(MIN_FREE_FLOOR_BYTES, MIN_FREE_REQUIRED_MULTIPLE * required_bytes)
#:
#: so a 2.4 GiB eval asks for 4.8 GiB of margin while a 29 GiB eval asks for 58 GiB (refused earlier
#: than under a flat floor, on purpose: that is the class that can take a shared root disk down).
#: Messages about this check name it the "scratch free-space floor".
#:
#: Floor under the proportional rule, for the small evals and for a caller that passes no estimate at
#: all (`required_bytes=0`, where proportional says nothing). Not zero: some margin must survive on a
#: shared root disk even when this eval is tiny, because the disk is not ours alone.
MIN_FREE_FLOOR_BYTES = 4 * GIB
#: Multiple of the caller's own estimate. 2x, because the estimate is an estimate: `runner.py`
#: already passes twice the decoded bytes, and doubling again absorbs the gap between a pickle-size
#: projection and what the filesystem actually allocates, without inventing a dataset table here.
MIN_FREE_REQUIRED_MULTIPLE = 2

#: --- bounded retry before an eval refusal becomes an infrastructure failure ---------------------
#:
#: 156758's condition was TRANSIENT, and the run's own trace proves it: iteration 15 succeeded
#: between refused iterations 14 and 17, and free space recovered by 16.6 GiB inside 87 minutes. The
#: run then died on three consecutive refusals having used 19.7 h of a 3-day wall. A refusal that
#: costs the run nothing to re-check should be re-checked before it counts toward the abort.
#:
#: THE BOUND IS THE LOAD-BEARING PART, for two separate reasons:
#:   1. a genuinely full disk must still abort — the whole value of the fail-fast guard is not
#:      spending an agent budget against a standing condition;
#:   2. 🔴 the wait must stay FAR below the control-plane eval timeout (default 3_720_000 ms,
#:      `src/eval/subprocess.ts`). `loop/infraFailure.ts` deliberately classifies a TIMEOUT as a
#:      *candidate* failure, so a retry that outran the timeout would convert a true infrastructure
#:      abort into a false statement about the agent — the exact misattribution this guard exists to
#:      prevent, re-introduced by its own mitigation.
#:
#: Defaults: 3 attempts, 60 s doubling => waits of 60 s and 120 s, so at most 180 s of added wall
#: time per refused eval and at most ~9 min across the three consecutive refusals that trigger an
#: abort. That is ~5 % of the eval timeout and ~0.25 % of a 3-day wall.
RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 60.0
#: Hard ceiling on the TOTAL sleep across one refusal's retries, whatever the attempt/backoff pair
#: says. A second limit rather than arithmetic on the first, so raising the attempt count can never
#: walk the wait into the eval timeout.
RETRY_MAX_SECONDS = 300.0

#: Directory the per-eval scratch is created under. Unset => `tempfile`'s default (TMPDIR, else
#: /tmp). Set it to a roomier filesystem (a job's NFS workspace, a local SSD) to move the bulk off
#: the shared root disk without moving the small, path-length-sensitive directories with it.
EVAL_SCRATCH_DIR_ENV = "AUTOSIM_EVAL_SCRATCH_DIR"


def _note(line: str) -> None:
    """Best-effort stderr write — scratch bookkeeping must never be the thing that fails an eval."""
    try:
        sys.stderr.write(line)
    except Exception:  # noqa: BLE001 - a full disk is exactly when this fires
        pass


def min_free_bytes(required_bytes: int = 0) -> int:
    """Headroom that must remain after a scratch write, given what this write needs:
    `max(MIN_FREE_FLOOR_BYTES, MIN_FREE_REQUIRED_MULTIPLE * required)`, so the margin tracks the eval
    instead of being sized for the largest dataset in the corpus and then applied to the smallest.

    `required_bytes=0` means "the caller has no estimate", not "this write is free", so it yields the
    floor rather than nothing.
    """
    return max(MIN_FREE_FLOOR_BYTES, MIN_FREE_REQUIRED_MULTIPLE * max(0, int(required_bytes)))


#: Seam for tests, so the retry schedule can be asserted without spending its wall time.
_sleep = time.sleep

#: The pressure dump is ONE-SHOT per process: the diagnosis it serves is "what is on this disk right
#: now", and repeating it per refused eval would bury the run's log in identical listings.
_PRESSURE_DIAGNOSED = False
#: Bounds on the dump itself. It runs on a node that is already in trouble, so it must never be the
#: thing that hangs an eval: `du` over a large `/tmp` is exactly the command that would.
DIAGNOSTIC_TIMEOUT_SECONDS = 20.0
DIAGNOSTIC_MAX_ENTRIES = 200
DIAGNOSTIC_TOP_N = 10


def _run_bounded(argv: list[str]) -> str | None:
    """Run a diagnostic command with a hard timeout. Never raises; None when it produced nothing."""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=DIAGNOSTIC_TIMEOUT_SECONDS, check=False)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never fail the thing it diagnoses
        _note(f"[scratch] diagnostic `{argv[0]}` unavailable: {type(exc).__name__}: {exc}\n")
        return None
    return proc.stdout.strip() or None


def diagnose_disk_pressure(target: str) -> None:
    """Dump `df` for the scratch filesystem and its largest occupants, once per process.

    WHY. A refusal that says only that the headroom check fired names neither how full the
    filesystem is nor what holds it (for example an orphan of another, finished job on a root disk
    `/tmp` shares with every tenant). These two commands answer that at the moment of refusal. It is
    log-only: nothing here
    can change an admission decision, a score, or a byte on disk.
    """
    global _PRESSURE_DIAGNOSED
    if _PRESSURE_DIAGNOSED:
        return
    _PRESSURE_DIAGNOSED = True
    _note(f"[scratch] disk pressure on {target} — one-shot diagnostic follows\n")

    df = _run_bounded(["df", "-h", target])
    if df:
        for line in df.splitlines():
            _note(f"[scratch] df: {line}\n")

    # The largest occupants of the scratch filesystem's own directory — ours and everyone else's,
    # because the point of the dump is that the pressure is usually NOT ours.
    try:
        names = sorted(os.listdir(target))[:DIAGNOSTIC_MAX_ENTRIES]
    except OSError as exc:
        _note(f"[scratch] cannot list {target}: {exc}\n")
        return
    if not names:
        return
    # -x stays on one filesystem (a mounted dataset root under the target must not be walked) and -k
    # gives a sortable integer. Unreadable entries are another tenant's; `du` reports them on stderr,
    # which is dropped, and still totals everything it can reach.
    du = _run_bounded(["du", "-sxk", *[os.path.join(target, n) for n in names]])
    if not du:
        _note(f"[scratch] top-consumer scan of {target} produced nothing "
              f"(timed out at {DIAGNOSTIC_TIMEOUT_SECONDS:.0f}s, or nothing readable)\n")
        return
    sized: list[tuple[int, str]] = []
    for line in du.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        try:
            sized.append((int(parts[0]), parts[1]))
        except ValueError:
            continue
    sized.sort(reverse=True)
    for kib, path in sized[:DIAGNOSTIC_TOP_N]:
        _note(f"[scratch] holds {kib / (1 << 20):8.1f} GiB  {path}\n")


def free_bytes(path: str) -> int | None:
    """Free bytes on `path`'s filesystem, or None when it cannot be determined (never fatal)."""
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        return shutil.disk_usage(probe or os.sep).free
    except OSError:
        return None


def estimate_payload_bytes(data: Any) -> int:
    """Approximate the on-disk size of pickling `data`.

    The decoded splits are nested dict/list containers of numpy arrays, and the pickle protocol
    stores each array's buffer verbatim, so summing `nbytes` is accurate to within the (tiny)
    container overhead. Estimating BEFORE writing matters: the alternative — write, stat, delete —
    puts the very bytes we are trying to withhold onto the disk first.

    The estimate is derived from each array's actual `nbytes`, never from an assumed element width,
    so it tracked the float64 -> float32 decode change with no edit — a cap expressed in bytes keeps
    meaning the same thing when the dtype moves. `test_scratch_budget` pins that.
    """
    total = 0
    stack = [data]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        nbytes = getattr(item, "nbytes", None)
        if isinstance(nbytes, int):
            total += nbytes
            continue
        if isinstance(item, dict):
            if id(item) in seen:
                continue
            seen.add(id(item))
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            if id(item) in seen:
                continue
            seen.add(id(item))
            stack.extend(item)
    return total


def _entries(cache_dir: str) -> list[tuple[float, int, str]]:
    """(mtime, size, path) for every cache entry, oldest first. Missing dir => empty."""
    out: list[tuple[float, int, str]] = []
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return out
    for name in names:
        if not name.endswith(".pkl"):
            continue
        path = os.path.join(cache_dir, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        out.append((st.st_mtime, st.st_size, path))
    out.sort()
    return out


def admit_cache_write(cache_dir: str, payload_bytes: int) -> bool:
    """Make room for a `payload_bytes` cache entry, or decline the write.

    Evicts least-recently-written entries until the cap and the free-space floor are both
    satisfiable. Returns False when they are not — an entry larger than the whole cap, or a
    filesystem already too full — in which case the caller simply does not cache. Declining is
    always safe: the next eval re-decodes, byte-identically.
    """
    cap = CACHE_MAX_BYTES
    if payload_bytes > cap:
        _note(
            f"[cache] not caching a {payload_bytes / GIB:.1f} GiB entry: it alone exceeds the "
            f"{cap / GIB:.1f} GiB split cache cap\n"
        )
        return False

    entries = _entries(cache_dir)
    used = sum(size for _, size, _ in entries)
    # Sized against THIS entry, like the eval-scratch check below: a 0.2 GiB pickle and a 10 GiB one
    # do not warrant the same margin, and a flat floor is what refused a healthy run (see
    # MIN_FREE_FLOOR_BYTES). Declining to cache is harmless either way: the next eval re-decodes.
    floor = min_free_bytes(payload_bytes)
    free = free_bytes(cache_dir)

    for mtime, size, path in entries:
        room_ok = used + payload_bytes <= cap
        disk_ok = free is None or free - payload_bytes >= floor
        if room_ok and disk_ok:
            break
        try:
            os.remove(path)
        except OSError as exc:
            _note(f"[cache] could not evict {path}: {exc}\n")
            continue
        used -= size
        if free is not None:
            free += size
        _note(f"[cache] evicted {os.path.basename(path)} ({size / GIB:.1f} GiB, LRU)\n")
        del mtime

    if used + payload_bytes > cap:
        _note(f"[cache] not caching: cannot fit {payload_bytes / GIB:.1f} GiB under the cap\n")
        return False
    if free is not None and free - payload_bytes < floor:
        _note(
            f"[cache] not caching: {free / GIB:.1f} GiB free on {cache_dir} would fall below the "
            f"{floor / GIB:.1f} GiB scratch free-space floor\n"
        )
        diagnose_disk_pressure(cache_dir)
        return False
    return True


# --- per-eval scratch ------------------------------------------------------------------------
#
# The scratch is deleted in the runner's `finally`, which covers a normal return and a raised
# exception. It does NOT cover the process being signalled — and the control plane kills a timed-out
# eval's whole process group, so before this registry every timed-out eval orphaned its entire
# scratch (tens of GB) while the run carried on to the next iteration. Hence atexit + the terminating
# signals. A SIGKILL still cannot be caught by anyone; that case is the surrounding job script's
# trap, which is why the directories are created under one advertised root.

_ACTIVE: set[str] = set()
_HOOKS_INSTALLED = False
_CLEANUP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def _drop(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
    _ACTIVE.discard(path)


def _drop_all() -> None:
    for path in list(_ACTIVE):
        _drop(path)


def _install_hooks() -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True
    atexit.register(_drop_all)
    for sig in _CLEANUP_SIGNALS:
        try:
            previous = signal.getsignal(sig)
        except (OSError, ValueError):
            continue

        def handler(signum: int, frame: Any, _previous: Any = previous, _sig: int = sig) -> None:
            _drop_all()
            # Re-raise so the process still dies of the signal it was sent: a run that swallowed a
            # SIGTERM (say, a walltime kill) would be a worse bug than the leak we are closing.
            if callable(_previous):
                _previous(signum, frame)
                return
            signal.signal(_sig, signal.SIG_DFL)
            os.kill(os.getpid(), _sig)

        try:
            signal.signal(sig, handler)
        except (OSError, ValueError):
            # Not the main thread, or the platform has no such signal: the `finally` and atexit
            # paths still apply.
            continue


def eval_scratch_root() -> str | None:
    """Directory the per-eval scratch is created under, or None for `tempfile`'s default."""
    root = os.environ.get(EVAL_SCRATCH_DIR_ENV, "").strip()
    return root or None


def make_eval_scratch(prefix: str = "autosim-eval-", required_bytes: int = 0) -> str:
    """Create a registered per-eval scratch directory.

    `required_bytes` is the caller's estimate of what this evaluation will write, and it now sizes
    the headroom as well as the check (see `min_free_bytes`). Raises `OSError` when that plus the
    headroom does not fit AFTER a bounded retry, naming the filesystem, the numbers and how long it
    waited. Failing the eval loudly is the intended behaviour: silently writing tens of GB onto an
    almost-full shared disk turns this run's optimism into somebody else's ENOSPC, and an
    infrastructure failure that reads like a scientific result is the worse of the two bugs.

    The retry exists because the condition is often transient (refused, then a healthy iteration,
    then refused again) and is bounded because it must not become a way to spend a run's
    wall clock against a disk that is genuinely full — nor to outrun the control plane's eval
    timeout, which would be re-read as a candidate failure. See `RETRY_ATTEMPTS`.
    """
    root = eval_scratch_root()
    if root:
        os.makedirs(root, exist_ok=True)
    headroom = min_free_bytes(required_bytes)
    target = root or tempfile.gettempdir()
    attempts = max(1, RETRY_ATTEMPTS)
    waited = 0.0
    for attempt in range(1, attempts + 1):
        free = free_bytes(target)
        if free is None or free - required_bytes >= headroom:
            break
        # The dump is one-shot per process and fires at the FIRST refusal, so the log carries the
        # state of the disk at the moment it started refusing rather than after the run died.
        diagnose_disk_pressure(target)
        delay = min(RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1)), max(0.0, RETRY_MAX_SECONDS - waited))
        if attempt >= attempts or delay <= 0:
            raise OSError(
                f"refusing to create eval scratch under {target}: this evaluation needs about "
                f"{required_bytes / GIB:.1f} GiB and only {free / GIB:.1f} GiB is free, which "
                f"leaves less than the {headroom / GIB:.1f} GiB headroom (scratch free-space floor). "
                f"Re-checked {attempt} time(s) over {waited:.0f}s and the condition persisted. "
                f"Point {EVAL_SCRATCH_DIR_ENV} at a filesystem with room."
            )
        _note(
            f"[scratch] {free / GIB:.1f} GiB free on {target} is below the "
            f"{headroom / GIB:.1f} GiB headroom for a {required_bytes / GIB:.1f} GiB eval; "
            f"re-checking in {delay:.0f}s (attempt {attempt}/{attempts})\n"
        )
        _sleep(delay)
        waited += delay
    path = tempfile.mkdtemp(prefix=prefix, dir=root)
    _ACTIVE.add(path)
    _install_hooks()
    return path


def drop_eval_scratch(path: str) -> None:
    """Remove a scratch directory and deregister it. Idempotent; never raises."""
    try:
        _drop(path)
    except Exception as exc:  # noqa: BLE001 - cleanup must never fail an eval
        _note(f"[scratch] could not remove {path}: {exc}\n")


def drop_paths(paths: list[str]) -> None:
    """Unlink files that are finished with, before the rest of the scratch is.

    The request/fit arrays are dead the moment the child exits, but the response arrays are read
    after it. Measured on a 128^3 eval: `request.npz` 3.2 GB +
    `train_fit.npz` 10.2 GB + `response.npz` 17.2 GB = 30.6 GB, so releasing the inputs first drops
    the tail to 17.2 GB and shrinks anything an uncatchable kill in that window can orphan.
    """
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            _note(f"[scratch] could not release {path}: {exc}\n")
