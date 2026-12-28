"""Tests for the optional cloud exporter and a static check of the Supabase migration.

Nothing here touches the network: the exporter gets a fake transport. The SQL is only read as
text, so these checks cannot prove the policies behave; run the migration on a local Supabase
or Postgres to do that (see supabase/checks).
"""
import re
import threading
import time
import unittest
from pathlib import Path

from homa.cloud_export import (ALERT_FIELDS, TELEMETRY_FIELDS, CloudConfig, CloudExporter,
                               ENV_ANON, ENV_TOKEN, ENV_URL, INSERT_CONFLICT)

ROOT = Path(__file__).resolve().parent.parent
MIGRATION = next((ROOT / "supabase" / "migrations").glob("*_telemetry.sql"))
SECRET = "SECRET-TOKEN-VALUE"


def wait_for(pred, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


class Recorder:
    def __init__(self, statuses=None, raise_exc=None):
        self.calls, self.statuses, self.raise_exc = [], list(statuses or []), raise_exc

    def __call__(self, method, path, body, prefer):
        self.calls.append((method, path, body, prefer))
        if self.raise_exc:
            raise self.raise_exc
        return self.statuses.pop(0) if self.statuses else 201


class ConfigTest(unittest.TestCase):
    ENV = {ENV_URL: "https://abc.supabase.co/", ENV_ANON: "anon", ENV_TOKEN: SECRET}

    def test_off_unless_configured(self):
        self.assertIsNone(CloudConfig.from_env({}))

    def test_partial_config_is_an_error_without_secrets(self):
        with self.assertRaises(ValueError) as ctx:
            CloudConfig.from_env({ENV_URL: "https://x.supabase.co", ENV_TOKEN: SECRET})
        self.assertNotIn(SECRET, str(ctx.exception))

    def test_only_https_or_local_http(self):
        for url in ("http://abc.supabase.co", "ftp://x", "https://u:p@x.co", "https://x.co?a=1"):
            with self.assertRaises(ValueError):
                CloudConfig.from_env({**self.ENV, ENV_URL: url})
        self.assertIsNotNone(CloudConfig.from_env({**self.ENV, ENV_URL: "http://127.0.0.1:54321"}))

    def test_repr_hides_the_keys(self):
        text = repr(CloudConfig.from_env(self.ENV))
        self.assertNotIn(SECRET, text)
        self.assertNotIn("anon", text.replace("anon_key", ""))


class ExporterTest(unittest.TestCase):
    def make(self, transport, **kw):
        exporter = CloudExporter(transport, **kw)
        self.addCleanup(exporter.close, 0.5)
        return exporter

    def test_mission_first_then_alerts_then_telemetry_with_only_allowed_columns(self):
        rec = Recorder()
        ex = self.make(rec)
        ex.submit_telemetry({"mission_id": "m", "rms_mps2": 5.0, "service_role": "x",
                             "ts_utc": "ignored", "rel_alt_m": float("nan")})
        ex.submit_alert({"mission_id": "m", "event": "ACTION_DECIDED", "detail": "d" * 500})
        ex.submit_mission({"id": "m", "name": "n", "token": SECRET})
        self.assertTrue(wait_for(lambda: ex.sent["telemetry_logs"] == 1 and ex.sent["alerts"] == 1))
        self.assertEqual([c[1] for c in rec.calls[:3]],
                         ["missions?on_conflict=id", "alerts" + INSERT_CONFLICT,
                          "telemetry_logs" + INSERT_CONFLICT])
        (_, _, tel, _), (_, _, alert, _) = rec.calls[2], rec.calls[1]
        self.assertEqual(set(tel[0]), set(TELEMETRY_FIELDS))
        self.assertEqual(set(alert[0]), set(ALERT_FIELDS))
        self.assertIsNone(tel[0]["rel_alt_m"])           # NaN became null
        self.assertEqual(len(alert[0]["detail"]), 200)    # bounded
        self.assertNotIn(SECRET, repr(rec.calls))

    def test_submit_never_blocks_when_the_network_hangs(self):
        gate = threading.Event()

        def hang(*args):
            gate.wait(5)
            return 201
        ex = self.make(hang)
        ex.submit_mission({"id": "m", "name": "n"})
        start = time.monotonic()
        for i in range(2000):
            ex.submit_telemetry({"mission_id": "m", "t_s": float(i)})
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertLessEqual(ex.stats()["queued"], 300)   # bounded
        self.assertGreater(ex.dropped, 1500)
        started = time.monotonic()
        ex.close(0.3)
        self.assertLess(time.monotonic() - started, 1.0)  # close is bounded too
        gate.set()

    def test_network_errors_back_off_and_keep_only_a_class_name(self):
        rec = Recorder(raise_exc=ConnectionRefusedError(f"https://x.co?key={SECRET}"))
        ex = self.make(rec)
        ex.submit_mission({"id": "m", "name": "n"})
        self.assertTrue(wait_for(lambda: ex.failures >= 1))
        time.sleep(0.2)
        self.assertEqual(ex.last_error, "ConnectionRefusedError")
        self.assertNotIn(SECRET, repr(ex.stats()))
        self.assertLessEqual(len(rec.calls), 2)  # backing off, not hammering

    def test_server_errors_keep_rows_and_retry(self):
        rec = Recorder(statuses=[201, 503])
        ex = self.make(rec, now=time.monotonic)
        ex.submit_mission({"id": "m", "name": "n"})
        ex.submit_telemetry({"mission_id": "m", "t_s": 1.0})
        self.assertTrue(wait_for(lambda: ex.failures == 1))
        self.assertEqual(ex.last_error, "HTTP 503")
        self.assertEqual(ex.stats()["queued"], 1)

    def test_rejected_rows_are_dropped_so_they_do_not_block_the_queue(self):
        rec = Recorder(statuses=[201, 400, 201])
        ex = self.make(rec)
        ex.submit_mission({"id": "m", "name": "n"})
        ex.submit_telemetry({"mission_id": "m", "t_s": -1.0})
        self.assertTrue(wait_for(lambda: ex.dropped == 1))
        ex.submit_alert({"mission_id": "m", "event": "RUN_END"})
        self.assertTrue(wait_for(lambda: ex.sent["alerts"] == 1))

    def test_mission_end_is_a_patch_for_that_mission_only(self):
        rec = Recorder()
        ex = self.make(rec)
        ex.submit_mission({"id": "a-b", "name": "n"})
        ex.submit_mission_end("2026-12-25T00:00:00Z", "FAILSAFE_RTL")
        self.assertTrue(wait_for(lambda: any(c[0] == "PATCH" for c in rec.calls)))
        method, path, body, _ = next(c for c in rec.calls if c[0] == "PATCH")
        self.assertEqual(path, "missions?id=eq.a-b")
        self.assertEqual(set(body), {"ended_at", "final_state"})

    def test_accepted_but_timed_out_batch_is_resent_without_duplicates(self):
        """The server commits the first telemetry batch, the client sees a timeout and resends.
        The server (like ON CONFLICT DO NOTHING) keeps one row per (mission_id, client_row_id)."""
        stored, seen_ids, state = {}, [], {"timed_out": False}

        def server(method, path, body, prefer):
            if method == "POST" and path.startswith("telemetry_logs"):
                self.assertEqual(path, "telemetry_logs" + INSERT_CONFLICT)
                self.assertIn("ignore-duplicates", prefer)
                seen_ids.append([r["client_row_id"] for r in body])
                for row in body:
                    stored.setdefault((row["mission_id"], row["client_row_id"]), row)
                if not state["timed_out"]:
                    state["timed_out"] = True
                    raise TimeoutError("committed, but the answer was lost")
            return 201
        ex = self.make(server)
        ex.submit_mission({"id": "m", "name": "n"})
        for i in range(3):
            ex.submit_telemetry({"mission_id": "m", "t_s": float(i)})
        self.assertTrue(wait_for(lambda: ex.sent["telemetry_logs"] == 3, 6))
        self.assertEqual(len(stored), 3)                  # no duplicate rows on the server
        self.assertEqual(len(seen_ids), 2)                # it was sent twice
        self.assertEqual(seen_ids[0], seen_ids[1])        # with the same ids and order
        self.assertEqual(len(set(seen_ids[0])), 3)        # each row has its own id
        self.assertEqual(ex.last_error, "TimeoutError")

    def test_alert_retry_by_single_rows_keeps_each_rows_id(self):
        seen = []

        def server(method, path, body, prefer):
            if path.startswith("alerts"):
                seen.append([r["client_row_id"] for r in body])
                return 400 if len(body) > 1 else 201
            return 201
        ex = self.make(server)
        ex.submit_mission({"id": "m", "name": "n"})
        ex.submit_alert({"mission_id": "m", "event": "RUN_END"})
        ex.submit_alert({"mission_id": "m", "event": "TIMEOUT"})
        self.assertTrue(wait_for(lambda: ex.sent["alerts"] == 2))
        self.assertEqual(seen[1:], [[seen[0][0]], [seen[0][1]]])

    def test_transient_error_during_row_by_row_retry_keeps_the_remaining_rows(self):
        state = {"n": 0}
        stored = []

        def server(method, path, body, prefer):
            if not path.startswith("telemetry_logs"):
                return 201
            state["n"] += 1
            if len(body) > 1:
                return 400                      # the batch has a bad row
            if state["n"] == 3:
                raise TimeoutError("network drop during the single-row pass")
            if body[0]["t_s"] == -1:
                return 400                      # the genuinely bad row
            stored.append(body[0]["client_row_id"])
            return 201
        ex = self.make(server)
        ex.submit_mission({"id": "m", "name": "n"})
        for t in (1.0, 2.0, -1.0, 4.0, 5.0):
            ex.submit_telemetry({"mission_id": "m", "t_s": t})
        self.assertTrue(wait_for(lambda: ex.sent["telemetry_logs"] == 4, 8))
        self.assertEqual(len(set(stored)), 4)   # every good row arrived once
        self.assertEqual(ex.dropped, 1)         # only the bad row was dropped


class MigrationTest(unittest.TestCase):
    SQL = re.sub(r"--.*", "", MIGRATION.read_text(encoding="utf-8"))
    TABLES = ("missions", "telemetry_logs", "alerts", "commands")

    def test_four_tables_each_with_forced_rls(self):
        created = re.findall(r"create table public\.(\w+)", self.SQL)
        self.assertEqual(sorted(created), sorted(self.TABLES))
        for t in self.TABLES:
            self.assertIn(f"alter table public.{t} enable row level security", self.SQL)
            self.assertIn(f"alter table public.{t} force row level security", self.SQL)

    def test_only_authenticated_gets_access_and_never_all(self):
        self.assertNotRegex(self.SQL, r"(?i)grant\s+all")
        self.assertNotRegex(self.SQL, r"(?i)grant[^;]*\bto\s+(anon|public|service_role)")
        self.assertRegex(self.SQL, r"(?s)revoke all on table[^;]*from public, anon, authenticated")
        for grant in re.findall(r"(?is)grant\s+(.*?)\s+to\s+(\w+)", self.SQL):
            self.assertEqual(grant[1], "authenticated")
            self.assertNotRegex(grant[0], r"(?i)\b(delete|truncate|references|trigger)\b")
        self.assertIn("grant update (ended_at, final_state) on public.missions", self.SQL)
        self.assertIn("grant insert (mission_id, command) on public.commands", self.SQL)

    def test_every_policy_is_scoped_to_authenticated_and_to_the_owner(self):
        policies = re.findall(r"(?is)create policy (\w+) on public\.(\w+)\s+for (\w+) to (\w+)"
                              r"(.*?);", self.SQL)
        self.assertEqual(len(policies), 9)
        for name, table, command, role, rest in policies:
            self.assertEqual(role, "authenticated", name)
            self.assertIn("owner_id = (select auth.uid())", rest, name)
            self.assertNotRegex(rest, r"(?i)\btrue\b", name)
            if command in ("insert", "update"):
                self.assertIn("with check", rest, name)
        self.assertEqual(sorted({(t, c) for _, t, c, _, _ in policies if c == "update"}),
                         [("missions", "update")])
        self.assertFalse([p for p in policies if p[2] == "delete"])

    def test_owner_defaults_to_the_caller_and_children_are_tied_to_the_owner(self):
        self.assertEqual(self.SQL.count("owner_id uuid not null default auth.uid()"), 4)
        self.assertEqual(self.SQL.count("references public.missions (id, owner_id)"), 3)
        self.assertIn("unique (id, owner_id)", self.SQL)

    def test_alert_trigger_source_and_events_are_listed(self):
        self.assertIn("trigger_source in ('CUSTOM_FDI', 'PX4_INTERNAL')", self.SQL)
        for event in ("RECORDING_SWITCH", "STATE_CHANGE", "ACTION_DECIDED", "COMMAND_SENT",
                      "COMMAND_FAILED", "OVERRIDE_ON", "OVERRIDE_OFF", "PX4_FAILSAFE_OBSERVED",
                      "BAD_WINDOW", "TIMEOUT", "ON_GROUND", "RUN_END"):
            self.assertIn(f"'{event}'", self.SQL)

    def test_retries_are_idempotent_and_the_client_stays_append_only(self):
        self.assertEqual(self.SQL.count("unique (mission_id, client_row_id)"), 2)
        self.assertEqual(self.SQL.count("client_row_id uuid not null default gen_random_uuid()"), 2)
        # ON CONFLICT DO NOTHING needs INSERT only: no update or delete grant on child tables
        self.assertNotRegex(self.SQL, r"grant[^;]*\b(update|delete)\b[^;]*(telemetry_logs|alerts)")
        self.assertNotRegex(self.SQL, r"create policy (telemetry_logs|alerts)_\w+ on public\.\w+\s+"
                                      r"for (update|delete|all)")

    def test_columns_the_exporter_sends_exist_in_the_tables(self):
        def columns(table):
            body = re.search(rf"create table public\.{table} \((.*?)\n\);", self.SQL, re.S).group(1)
            return {m.group(1) for m in re.finditer(r"^\s{2}(\w+) ", body, re.M)}
        self.assertLessEqual(set(TELEMETRY_FIELDS), columns("telemetry_logs"))
        self.assertLessEqual(set(ALERT_FIELDS), columns("alerts"))
        from homa.cloud_export import MISSION_FIELDS
        self.assertLessEqual(set(MISSION_FIELDS), columns("missions"))


if __name__ == "__main__":
    unittest.main()
