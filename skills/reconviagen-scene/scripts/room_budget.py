"""Per-room reservation ledger for metered reviews and timed local jobs."""
import fcntl
import json
import math
import os
import signal
import resource
import subprocess
import time
import uuid
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

# Commands dispatched inside a controller are independently metered workers.
_worker_cpu_limit = None

def restore_worker_cpu_limit():
    if _worker_cpu_limit is not None:
        resource.setrlimit(resource.RLIMIT_CPU, _worker_cpu_limit)

def write(path, value):
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)

class RoomBudget:
    def __init__(self, directory):
        self.room = Path(directory)
        self.events = self.room / 'ledger'
        self.events.mkdir(exist_ok=True)
        self.profile = json.loads((self.room / 'billing.json').read_text())
        self.limit = Decimal(str(self.profile['limit_usd']))
        self.include_local_in_limit = bool(self.profile.get('include_local_in_limit', False))

    def _counts_toward_limit(self, event):
        if self.include_local_in_limit:
            return True
        return event.get('source') in ('model service', 'prior run mixed cost')

    @contextmanager
    def locked(self):
        with (self.events / 'lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def remaining(self):
        used = Decimal(0)
        for path in self.events.glob('*.json'):
            event = json.loads(path.read_text())
            if self._counts_toward_limit(event):
                used += Decimal(event.get('usd', event['reservation_usd']))
        return self.limit - used

    def reserve(self, stage, maximum, **details):
        if maximum < 0 or not maximum.is_finite():
            raise ValueError('Invalid reservation')
        counts = self._counts_toward_limit(details)
        with self.locked():
            if counts and maximum > self.remaining():
                raise ValueError('Insufficient budget for ' + stage)
            record = dict(stage=stage, status='reserved', reservation_usd=str(maximum),
                          started=time.time(), counts_toward_limit=counts, **details)
            path = self.events / (stage + '-' + uuid.uuid4().hex[:10] + '.json')
            write(path, record)
        return path

    def settle(self, path, usd, status, **details):
        with self.locked():
            record = json.loads(path.read_text())
            if record['status'] != 'reserved':
                raise RuntimeError('Reservation already closed')
            record.update(status=status, ended=time.time(), **details)
            if usd is not None:
                record['usd'] = str(usd)
            write(path, record)
            if usd is not None and usd > Decimal(record['reservation_usd']):
                raise RuntimeError('Charge exceeded reservation; verify tariff before further work')

    def command(self, stage, args, *, gpu=False, seconds, log, env=None):
        rate = Decimal(str(self.profile.get('cpu_worker_hour_usd', '0')))
        if gpu:
            rate += Decimal(str(self.profile.get('gpu_hour_usd', '0')))
        # Local compute is always timed; it only draws from limit_usd if include_local_in_limit is True.
        cap = rate * (seconds + 10) / Decimal(3600) if self.include_local_in_limit else Decimal(0)
        receipt = self.reserve(stage, cap, source='local allocation timing', gpu=gpu,
                               rate_usd_per_hour=str(rate), deadline_seconds=seconds)
        start = time.monotonic()
        try:
            with open(log, 'w') as stream:
                p = subprocess.Popen(list(map(str, args)), stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=env, preexec_fn=restore_worker_cpu_limit if _worker_cpu_limit is not None else None)
                try:
                    p.wait(timeout=seconds)
                except BaseException:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    raise
                if p.returncode:
                    raise RuntimeError(f'{stage} exited {p.returncode}; see {log}')
        finally:
            elapsed = Decimal(str(time.monotonic() - start))
            charged = (rate * elapsed / Decimal(3600)) if self.include_local_in_limit else Decimal(0)
            self.settle(receipt, charged,
                        'complete' if 'p' in locals() and p.returncode == 0 else 'failed',
                        elapsed_seconds=float(elapsed))

    @contextmanager
    def controller(self, stage, cpu_seconds=120):
        """Count controller CPU time separately from timed subprocess allocations."""
        global _worker_cpu_limit
        start = time.process_time()
        rate = Decimal(str(self.profile.get('cpu_worker_hour_usd', '0')))
        cap = rate * Decimal(cpu_seconds + 2) / Decimal(3600) if self.include_local_in_limit else Decimal(0)
        receipt = self.reserve(stage, cap, source='controller CPU timing')
        prior = resource.getrlimit(resource.RLIMIT_CPU)
        soft = math.ceil(start + cpu_seconds)
        if prior[0] != resource.RLIM_INFINITY:
            soft = min(soft, prior[0])
        resource.setrlimit(resource.RLIMIT_CPU, (soft, prior[1]))
        inherited_worker_limit = _worker_cpu_limit
        if inherited_worker_limit is None:
            _worker_cpu_limit = prior
        success = False
        try:
            yield
            success = True
        finally:
            _worker_cpu_limit = inherited_worker_limit
            resource.setrlimit(resource.RLIMIT_CPU, prior)
            elapsed = Decimal(str(time.process_time() - start))
            charged = (rate * elapsed / Decimal(3600)) if self.include_local_in_limit else Decimal(0)
            self.settle(receipt, charged,
                        'complete' if success else 'failed', cpu_seconds=float(elapsed))
