"""Own-process Qwen watchdog. systemd bounds restarts; manual stop stays stopped."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen


class Watchdog:
    def __init__(self, started, *, startup_seconds=120, limit_mib=8192):
        self.deadline = started + startup_seconds
        self.limit_mib = limit_mib
        self.ready = False
        self.health_failures = 0
        self.monitor_failures = 0
        self.peak_mib = 0

    def observe(self, memory_mib, health_ok, now):
        if memory_mib is None:
            self.monitor_failures += 1
        else:
            self.monitor_failures = 0
            self.peak_mib = max(self.peak_mib, memory_mib)
            if memory_mib > self.limit_mib:
                return 'MEMORY_LIMIT'
        if self.monitor_failures >= 3:
            return 'GPU_MONITOR_FAILURE'
        if health_ok is True:
            self.ready = True
            self.health_failures = 0
        elif health_ok is False and (self.ready or now >= self.deadline):
            self.health_failures += 1
        if self.health_failures >= 3:
            return 'UNHEALTHY'
        return None


def health(url):
    try:
        with urlopen(url, timeout=2) as response:
            return response.status == 200
    except (URLError, OSError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.home()/'hnue-router-context-20261104')
    parser.add_argument('--serve', type=Path, default=Path.home()/'hnue-router-8b-20261102/serve.sh')
    parser.add_argument('--health-url', default='http://127.0.0.1:18749/health')
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    child = None
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    watch = Watchdog(time.monotonic())
    reason = None
    last_health = 0
    with (args.root/'server.log').open('a') as log:
        child = subprocess.Popen(['bash', str(args.serve)], stdout=log, stderr=subprocess.STDOUT)
        (args.root/'owned-pid').write_text(str(child.pid))
        while child.poll() is None and not stopping:
            now = time.monotonic()
            try:
                output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                    '--format=csv,noheader,nounits'], text=True, timeout=5)
                memory = sum(int(parts[1].strip()) for line in output.splitlines()
                    if len(parts := line.split(',')) == 2 and parts[0].strip() == str(child.pid))
            except (subprocess.SubprocessError, ValueError, OSError):
                memory = None
            checked = None
            if now - last_health >= 5:
                checked = health(args.health_url)
                last_health = now
            reason = watch.observe(memory, checked, now)
            if reason:
                break
            time.sleep(1)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                child.kill()
        code = child.wait()
    # Safety-limit stops are not automatically restarted into the same violation.
    exit_code = 0 if stopping or reason in {'MEMORY_LIMIT','GPU_MONITOR_FAILURE'} else 1
    (args.root/'receipt.json').write_text(json.dumps({'pid':child.pid,'peak_mib':watch.peak_mib,
        'limit_mib':watch.limit_mib,'reason':'MANUAL_STOP' if stopping else reason or 'PROCESS_EXIT',
        'health_failures':watch.health_failures,'exit_code':code,'supervisor_exit_code':exit_code},indent=2))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
