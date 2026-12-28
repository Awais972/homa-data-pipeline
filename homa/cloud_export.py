"""Optional, asynchronous, bounded export of 1-2 Hz summary rows to Supabase (PostgREST).

Off by default: it only turns on when all three environment variables are set. Nothing in
the failsafe path imports this module or waits on it. submit_*() only appends to a bounded
in-memory buffer and never blocks, raises or does I/O. A single daemon thread does the
HTTP, with a short timeout and exponential backoff, and drops the oldest rows when it
cannot keep up. The local CSV is the record of truth.

    HOMA_SUPABASE_URL           https://<project>.supabase.co  (http only for localhost)
    HOMA_SUPABASE_ANON_KEY      the public anon key (sent as the apikey header)
    HOMA_SUPABASE_ACCESS_TOKEN  the signed-in owner's JWT (sent as the bearer token)

Never the service_role key. The migration grants only the `authenticated` role, scoped to
the owner by row-level security. Secrets are never printed, logged or put in an exception
message from this module: errors are reduced to a class name or an HTTP status.

Retries are idempotent: telemetry and alert rows get a random client_row_id when submitted,
the id is kept through every retry, and inserts use ON CONFLICT (mission_id, client_row_id)
DO NOTHING, so a request that the server committed but that timed out is not duplicated.

Standard library only.
"""
import collections
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field

ENV_URL = "HOMA_SUPABASE_URL"
ENV_ANON = "HOMA_SUPABASE_ANON_KEY"
ENV_TOKEN = "HOMA_SUPABASE_ACCESS_TOKEN"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

TELEMETRY_CAP = 300   # rows held while the network is down (about 2.5 min at 2 Hz)
ALERT_CAP = 200
BATCH_ROWS = 50
TIMEOUT_S = 3.0
BACKOFF_START_S, BACKOFF_MAX_S = 1.0, 30.0
MAX_ROW_BYTES = 4096
INSERT_CONFLICT = "?on_conflict=mission_id,client_row_id"
INSERT_PREFER = "resolution=ignore-duplicates,return=minimal"  # ON CONFLICT DO NOTHING
RETRY_STATUS = {401, 403, 408, 425, 429}  # may clear on its own, so keep the rows

TELEMETRY_FIELDS = (
    "mission_id", "client_row_id", "recorded_at", "t_s", "window_index", "replay_recording",
    "rms_mps2",
    "peak_hz", "band_power_50_250_m2ps4", "crest_factor", "fault_score", "health_score",
    "abnormal", "consecutive_abnormal", "fsm_state", "lat_deg", "lon_deg", "alt_m",
    "rel_alt_m", "battery_pct", "landed_state")
ALERT_FIELDS = (
    "mission_id", "client_row_id", "recorded_at", "event", "window_index",
    "consecutive_abnormal",
    "from_state", "to_state", "action", "trigger_source", "replay_recording", "detail")
MISSION_FIELDS = ("id", "name", "vehicle", "mode", "started_at", "replay_healthy_id",
                  "replay_faulty_id")


@dataclass(frozen=True)
class CloudConfig:
    url: str
    anon_key: str = field(repr=False)
    access_token: str = field(repr=False)

    @classmethod
    def from_env(cls, env=None):
        """Return a config, or None when export is not configured. Raises ValueError when
        it is configured wrongly, with a message that never contains a secret."""
        env = os.environ if env is None else env
        url, anon, token = (env.get(k, "").strip() for k in (ENV_URL, ENV_ANON, ENV_TOKEN))
        if not (url or anon or token):
            return None
        if not (url and anon and token):
            raise ValueError("cloud export needs all of " + ", ".join((ENV_URL, ENV_ANON,
                                                                        ENV_TOKEN)))
        parts = urllib.parse.urlsplit(url)
        local = (parts.hostname or "") in LOCAL_HOSTS
        if parts.scheme != "https" and not (parts.scheme == "http" and local):
            raise ValueError(f"{ENV_URL} must be https (http only for localhost)")
        if not parts.hostname or parts.username or parts.password or parts.query:
            raise ValueError(f"{ENV_URL} must be a bare host URL")
        return cls(url.rstrip("/"), anon, token)


def _clean(row, allowed):
    """Keep only allowed columns and make every value JSON-safe (NaN and inf become null)."""
    out = {}
    for key in allowed:
        value = row.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if isinstance(value, str):
            value = value[:200]
        out[key] = value
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # never forward the bearer token elsewhere
        return None


def http_transport(config):
    """Return transport(method, path, body, prefer) -> HTTP status or raises. No retries."""
    opener = urllib.request.build_opener(_NoRedirect)

    def send(method, path, body, prefer):
        data = json.dumps(body, allow_nan=False).encode()
        request = urllib.request.Request(
            config.url + "/rest/v1/" + path, data=data, method=method,
            headers={"apikey": config.anon_key, "Authorization": "Bearer " + config.access_token,
                     "Content-Type": "application/json", "Prefer": prefer})
        try:
            with opener.open(request, timeout=TIMEOUT_S) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            return exc.code

    return send


class CloudExporter:
    def __init__(self, transport, now=time.monotonic, telemetry_cap=TELEMETRY_CAP,
                 alert_cap=ALERT_CAP):
        self._send = transport
        self._now = now
        self._lock = threading.Condition()
        self._telemetry = collections.deque(maxlen=telemetry_cap)
        self._alerts = collections.deque(maxlen=alert_cap)
        self._mission = None        # row waiting to be registered
        self._mission_id = None
        self._registered = False
        self._end = None            # mission-end patch waiting to be sent
        self._closing = False
        self._close_timeout = 2.0
        self._backoff = 0.0
        self._retry_at = 0.0
        self.sent = {"missions": 0, "alerts": 0, "telemetry_logs": 0}
        self.dropped = 0
        self.failures = 0
        self.last_error = ""        # a class name or "HTTP 401", never a message or a URL
        self._thread = threading.Thread(target=self._run, name="homa-cloud-export", daemon=True)
        self._thread.start()

    # --- called from the control loop: O(1), never blocks on I/O, never raises ---------------
    def _put(self, queue, row):
        try:
            if len(json.dumps(row, allow_nan=False)) > MAX_ROW_BYTES:
                return
            with self._lock:
                if len(queue) == queue.maxlen:
                    self.dropped += 1
                queue.append(row)
                self._lock.notify()
        except Exception:
            self.dropped += 1

    def submit_mission(self, row):
        try:
            self._mission = _clean(row, MISSION_FIELDS)
            self._mission_id = self._mission["id"]
            with self._lock:
                self._lock.notify()
        except Exception:
            self.dropped += 1

    # Each row gets its id once, here, and keeps it through every retry. The server ignores a
    # row whose (mission_id, client_row_id) it already holds, so a batch that was committed
    # but timed out on the client can be sent again without duplicates.
    def submit_telemetry(self, row):
        self._put(self._telemetry, self._with_id(_clean(row, TELEMETRY_FIELDS)))

    def submit_alert(self, row):
        self._put(self._alerts, self._with_id(_clean(row, ALERT_FIELDS)))

    @staticmethod
    def _with_id(row):
        row["client_row_id"] = str(uuid.uuid4())
        return row

    def submit_mission_end(self, ended_at, final_state):
        self._end = {"ended_at": ended_at, "final_state": final_state}
        with self._lock:
            self._lock.notify()

    def stats(self):
        return {"sent": dict(self.sent), "dropped": self.dropped, "failures": self.failures,
                "queued": len(self._telemetry) + len(self._alerts), "last_error": self.last_error}

    def close(self, timeout=2.0):
        """Try to flush for at most `timeout` seconds, then stop. Never raises."""
        self._close_timeout = timeout
        with self._lock:
            self._closing = True
            self._lock.notify_all()
        self._thread.join(timeout)

    # --- worker thread ----------------------------------------------------------------------
    def _post(self, method, path, body, prefer):
        """Return "ok", "retry" (network or server trouble, keep rows) or "reject" (the server
        refused these rows for good, so drop them instead of blocking the ones behind)."""
        try:
            status = int(self._send(method, path, body, prefer))
        except Exception as exc:
            self._fail(type(exc).__name__)
            return "retry"
        if 200 <= status < 300:
            self._backoff = 0.0
            return "ok"
        self._fail(f"HTTP {status}")
        return "retry" if status in RETRY_STATUS or status >= 500 else "reject"

    def _fail(self, reason):
        self.failures += 1
        self.last_error = reason
        self._backoff = min(BACKOFF_MAX_S, self._backoff * 2 or BACKOFF_START_S)
        self._retry_at = self._now() + self._backoff

    def _take(self, queue):
        with self._lock:
            return [queue.popleft() for _ in range(min(BATCH_ROWS, len(queue)))]

    def _requeue(self, queue, batch):
        with self._lock:
            room = queue.maxlen - len(queue)
            self.dropped += max(0, len(batch) - room)
            if room:
                queue.extendleft(reversed(batch[len(batch) - room:]))

    def _has_work(self):  # call with the lock held
        return bool(self._alerts or self._telemetry or self._end is not None
                    or (self._mission is not None and not self._registered))

    def _flush_once(self):
        if self._mission is not None and not self._registered:
            result = self._post("POST", "missions?on_conflict=id", [self._mission],
                                "resolution=ignore-duplicates,return=minimal")
            if result == "ok":
                self._registered = True
                self.sent["missions"] += 1
            elif result == "reject":
                self._mission = None  # without a mission row the other tables cannot be stored
                self.dropped += 1
        if not self._registered:
            return
        for table, queue in (("alerts", self._alerts), ("telemetry_logs", self._telemetry)):
            batch = self._take(queue)
            if not batch:
                continue
            path = table + INSERT_CONFLICT
            result = self._post("POST", path, batch, INSERT_PREFER)
            if result == "ok":
                self.sent[table] += len(batch)
            elif result == "retry":
                self._requeue(queue, batch)
                return
            elif len(batch) > 1:  # find the bad row(s) so the good ones are not lost with them
                for i, row in enumerate(batch):
                    single = self._post("POST", path, [row], INSERT_PREFER)
                    if single == "ok":
                        self.sent[table] += 1
                    elif single == "retry":  # transient trouble: keep this row and the rest
                        self._requeue(queue, batch[i:])
                        return
                    else:
                        self.dropped += 1
            else:
                self.dropped += 1
        if self._end is not None and not self._alerts and not self._telemetry:
            path = "missions?id=eq." + urllib.parse.quote(str(self._mission_id), safe="")
            if self._post("PATCH", path, self._end, "return=minimal") != "retry":
                self._end = None

    def _run(self):
        deadline = None
        while True:
            with self._lock:
                if self._closing and deadline is None:
                    deadline = self._now() + self._close_timeout
                if not self._has_work() or not self._registered and self._mission is None:
                    if self._closing:
                        return
                    self._lock.wait(0.5)
                    continue
            if deadline is not None and self._now() >= deadline:
                return
            wait = self._retry_at - self._now()
            if wait > 0:
                if self._closing:
                    return  # shutting down while the network is down: the CSV has it all
                with self._lock:
                    self._lock.wait(min(wait, 0.5))
                continue
            try:
                self._flush_once()
            except Exception as exc:  # the worker must not die while rows are still arriving
                self._fail(type(exc).__name__)
            time.sleep(0.02)


def exporter_from_env(env=None):
    """Return a CloudExporter, or None when cloud export is not configured."""
    config = CloudConfig.from_env(env)
    return None if config is None else CloudExporter(http_transport(config))
