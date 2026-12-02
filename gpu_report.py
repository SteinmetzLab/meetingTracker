"""
Per-process VRAM report — who on this machine is holding GPU memory, and is
anyone's share growing?

Why this exists: `nvidia-smi` cannot attribute memory per process under Windows'
WDDM driver model (it prints "[N/A]" for every process), which makes it useless
for answering "is my app hoarding VRAM?". Windows' own GPU performance counters
*can*, and they are what Task Manager reads. This wraps them.

    python gpu_report.py                      # one-shot snapshot
    python gpu_report.py --watch 120           # sample for 120 s, report drift

Reading the watch output:
  - GROWING  — a process's share climbs steadily while idle. That is a leak.
  - flat     — a process holds a large but constant share. Not a leak: it loaded
               models and never released them. Restarting it reclaims the memory.

A meetingTracker instance sitting idle on the trainee list holds Whisper (~1.5 GiB
fp16 for `medium`), pyannote if it has processed a meeting (~1-2 GiB), plus a
per-process CUDA context (~0.3-0.6 GiB) that no amount of model unloading can
avoid. Two idle instances therefore cost several GiB before any work is done.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time

_MIB = 1024 ** 2
_GIB = 1024 ** 3

# Windows GPU counters, in the form Task Manager uses. Instance names look like
# "pid_34244_luid_0x00000000_0x00053f22_phys_0" — one per physical adapter, so a
# single process can appear more than once and the values must be summed.
_COUNTER_PS = (
    "$ErrorActionPreference='Stop';"
    "$s = (Get-Counter '\\GPU Process Memory(*)\\Local Usage' -MaxSamples 1).CounterSamples |"
    " Where-Object { $_.CookedValue -gt 0 } |"
    " Select-Object InstanceName, CookedValue;"
    "ConvertTo-Json -InputObject @($s) -Compress"
)


def _powershell(script: str) -> str:
    """Run a PowerShell snippet non-interactively and return stdout."""
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if exe is None:
        raise RuntimeError("PowerShell not found; this tool is Windows-only.")
    proc = subprocess.run(
        [exe, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PowerShell failed: {proc.stderr.strip()[:400]}")
    return proc.stdout.strip()


def per_process_vram() -> dict[int, int]:
    """{pid: bytes of dedicated GPU memory}, summed across adapters."""
    raw = _powershell(_COUNTER_PS)
    if not raw:
        return {}
    samples = json.loads(raw)
    if isinstance(samples, dict):  # single row comes back unwrapped
        samples = [samples]

    totals: dict[int, int] = {}
    for s in samples:
        name = str(s.get("InstanceName", ""))
        if not name.startswith("pid_"):
            continue
        try:
            pid = int(name.split("_")[1])
        except (IndexError, ValueError):
            continue
        totals[pid] = totals.get(pid, 0) + int(s.get("CookedValue") or 0)
    return totals


def process_names(pids) -> dict[int, str]:
    """Best-effort {pid: image name}. Missing entries mean the process exited."""
    if not pids:
        return {}
    ids = ",".join(str(p) for p in pids)
    script = (
        f"$ErrorActionPreference='SilentlyContinue';"
        f"$p = Get-Process -Id {ids} | Select-Object Id, ProcessName, Path;"
        f"ConvertTo-Json -InputObject @($p) -Compress"
    )
    try:
        raw = _powershell(script)
    except RuntimeError:
        return {}
    if not raw:
        return {}
    rows = json.loads(raw)
    if isinstance(rows, dict):
        rows = [rows]

    names: dict[int, str] = {}
    for r in rows:
        pid = int(r["Id"])
        name = r.get("ProcessName") or "?"
        path = r.get("Path") or ""
        # Distinguish this project's python from any other python on the box.
        if "meetingtracker" in path.lower():
            name = f"{name}  <-- meetingTracker"
        names[pid] = name
    return names


def adapter_totals() -> tuple[float, float]:
    """(used, total) VRAM in GiB from nvidia-smi. (0, 0) if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return 0.0, 0.0
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout.strip().splitlines()[0]
        used, total = (float(x) for x in out.split(","))
        return used * _MIB / _GIB, total * _MIB / _GIB
    except Exception:
        return 0.0, 0.0


def snapshot() -> dict[int, int]:
    used, total = adapter_totals()
    if total:
        print(f"Adapter: {used:.2f} GiB used of {total:.2f} GiB "
              f"({total - used:.2f} GiB free)")

    procs = per_process_vram()
    if not procs:
        print("No per-process GPU counters returned. On a non-English Windows "
              "the counter names are localised and this tool needs adjusting.")
        return {}

    names = process_names(procs.keys())
    print(f"\n{'PID':>7}  {'GPU MiB':>9}  Process")
    print("-" * 60)
    for pid, nbytes in sorted(procs.items(), key=lambda kv: -kv[1]):
        print(f"{pid:>7}  {nbytes / _MIB:>9.0f}  {names.get(pid, '(exited)')}")
    print("-" * 60)
    print(f"{'':>7}  {sum(procs.values()) / _MIB:>9.0f}  attributed to processes")
    return procs


def watch(seconds: int, interval: int) -> None:
    """
    Sample repeatedly and report per-process drift, separating a genuine leak
    (share climbs) from steady-state retention (share large but flat).
    """
    print(f"Sampling every {interval}s for {seconds}s "
          f"({max(2, seconds // interval)} samples)...\n")
    first = per_process_vram()
    names = process_names(first.keys())
    history: dict[int, list[int]] = {p: [v] for p, v in first.items()}

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
        for pid, nbytes in per_process_vram().items():
            history.setdefault(pid, []).append(nbytes)

    print(f"{'PID':>7}  {'start MiB':>10}  {'end MiB':>9}  {'delta':>8}  Process")
    print("-" * 78)
    for pid, series in sorted(history.items(), key=lambda kv: -kv[1][-1]):
        start, end = series[0], series[-1]
        delta = (end - start) / _MIB
        # 32 MiB of noise is normal for a compositing app; beyond that, and
        # monotonically, is worth investigating.
        verdict = "GROWING" if delta > 32 and end == max(series) else ""
        print(f"{pid:>7}  {start / _MIB:>10.0f}  {end / _MIB:>9.0f}  "
              f"{delta:>+8.0f}  {names.get(pid, '?')} {verdict}")
    print("-" * 78)
    print("A large but flat share is retention, not a leak — restart that "
          "process to reclaim it.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", type=int, metavar="SECONDS",
                    help="sample over time and report per-process drift")
    ap.add_argument("--interval", type=int, default=10, metavar="SECONDS",
                    help="seconds between samples in --watch mode (default 10)")
    args = ap.parse_args()

    try:
        if args.watch:
            watch(args.watch, max(1, args.interval))
        else:
            snapshot()
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
