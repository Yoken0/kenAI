"""Stop training if the NVIDIA GPU gets too hot.

Reads the GPU temperature with nvidia-smi every few seconds. When it goes above
--limit, it writes a STOP file into the run folder; kenai.train notices the
file within one step, saves latest.pt, and exits, just as with Ctrl+C. With
--pid, it also ends that process if it has not stopped after --grace seconds,
and exits by itself once that process has ended.

    python -m kenai.gpu_guard runs/fineweb-medium --limit 92 --pid 1234
"""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read_temperature(gpu):
    """Current temperature in degrees C, or None if nvidia-smi gave no reading."""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def is_running(pid):
    if sys.platform == "win32":
        # os.kill(pid, 0) would terminate the process on Windows, so ask the kernel instead.
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def guard(run, limit, interval, gpu, pid, grace, report_every):
    stop_file = run / "STOP"
    print(f"{stamp()} Watching GPU {gpu}: training in {run} stops above {limit} C"
          + (f" (process {pid})" if pid else ""), flush=True)
    hottest, last_report, failures = None, 0.0, 0
    while True:
        if pid and not is_running(pid):
            print(f"{stamp()} Process {pid} has ended; hottest reading {hottest} C. Guard exiting.", flush=True)
            return 0
        temperature = read_temperature(gpu)
        if temperature is None:
            failures += 1
            if failures in (1, 10) or failures % 60 == 0:
                print(f"{stamp()} WARNING: could not read the GPU temperature ({failures} times in a row)", flush=True)
        else:
            failures = 0
            hottest = temperature if hottest is None else max(hottest, temperature)
            if time.monotonic() - last_report >= report_every:
                print(f"{stamp()} GPU {temperature} C (hottest {hottest} C)", flush=True)
                last_report = time.monotonic()
            if temperature > limit:
                stop_file.write_text(f"{stamp()} kenai.gpu_guard: GPU at {temperature} C, above {limit} C\n",
                                     encoding="utf-8")
                print(f"{stamp()} GPU at {temperature} C, above {limit} C: wrote {stop_file}", flush=True)
                if pid:
                    deadline = time.monotonic() + grace
                    while is_running(pid) and time.monotonic() < deadline:
                        time.sleep(1)
                    if is_running(pid):
                        print(f"{stamp()} Process {pid} still running after {grace}s; ending it.", flush=True)
                        os.kill(pid, signal.SIGTERM)
                    else:
                        print(f"{stamp()} Training saved its checkpoint and stopped.", flush=True)
                return 1
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="Run folder of the training job, e.g. runs/fineweb-medium")
    parser.add_argument("--limit", type=int, default=92, help="Stop when the temperature is above this, in C (default: 92)")
    parser.add_argument("--interval", type=float, default=5, help="Seconds between readings (default: 5)")
    parser.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index (default: 0)")
    parser.add_argument("--pid", type=int, help="Training process ID: end it if the STOP file is ignored, and exit when it ends")
    parser.add_argument("--grace", type=float, default=120, help="Seconds to wait for a clean stop before ending --pid (default: 120)")
    parser.add_argument("--report-every", type=float, default=600, help="Seconds between temperature log lines (default: 600)")
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error(f"run folder {args.run} does not exist")
    if read_temperature(args.gpu) is None:
        parser.error("nvidia-smi gave no temperature reading; is an NVIDIA GPU and driver installed?")
    try:
        sys.exit(guard(args.run, args.limit, args.interval, args.gpu, args.pid, args.grace, args.report_every))
    except KeyboardInterrupt:
        print(f"\n{stamp()} Guard stopped by Ctrl+C.", flush=True)


if __name__ == "__main__":
    main()
