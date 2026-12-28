-- Tables for simulator runs and their telemetry.
-- Not re-runnable: it creates tables without IF NOT EXISTS, and the transaction rolls back
-- cleanly if they already exist.
--
-- Access model (least privilege):
--   * Only the `authenticated` role gets any access, and only to rows it owns
--     (owner_id = auth.uid()). `anon` and PUBLIC get nothing.
--   * The Python exporter signs in as the owner and sends that user's JWT. It never needs the
--     service_role key, which bypasses RLS and must not be used by the exporter or any browser.
--   * Rows are append-only for the client: select + insert, no update or delete, except that
--     a mission's end time and final state can be set once the run is over.
--   * Child rows carry owner_id and a composite foreign key to (missions.id, missions.owner_id),
--     so a row cannot be attached to someone else's mission even by guessing its id.
--   * Retries are idempotent. Every telemetry and alert row carries a client_row_id chosen by
--     the exporter once, and (mission_id, client_row_id) is unique. The exporter inserts with
--     ON CONFLICT (mission_id, client_row_id) DO NOTHING. With a conflict target this needs
--     SELECT on those columns as well as INSERT (it works because authenticated has both; do
--     not revoke SELECT). A batch that the server
--     committed but the client saw time out can be resent without duplicating rows, and the
--     client still has no update or delete.
--   * Text and numeric columns are bounded so one owner cannot fill the table with junk.
--
-- Supabase grants broad default privileges on new public tables, so they are revoked first.

begin;

create table public.missions (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  name text not null check (char_length(name) between 1 and 120),
  vehicle text not null default 'px4_sitl_x500' check (char_length(vehicle) <= 60),
  mode text not null default 'simulation' check (mode = 'simulation'),
  started_at timestamptz not null default now(),
  ended_at timestamptz,
  final_state text check (final_state in
    ('NOMINAL', 'CAUTION', 'FAILSAFE_RTL', 'FAILSAFE_LAND', 'MANUAL_OVERRIDE')),
  replay_healthy_id text check (char_length(replay_healthy_id) <= 80),
  replay_faulty_id text check (char_length(replay_faulty_id) <= 80),
  unique (id, owner_id)
);

create table public.telemetry_logs (
  id bigint generated always as identity primary key,
  owner_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  mission_id uuid not null,
  client_row_id uuid not null default gen_random_uuid(),
  recorded_at timestamptz not null default now(),
  t_s double precision check (t_s >= 0),
  window_index integer check (window_index >= 0),
  replay_recording text check (char_length(replay_recording) <= 80),
  -- the FFT features of the latest 256-sample window (sensor B, m/s^2 and Hz)
  rms_mps2 double precision check (rms_mps2 >= 0),
  peak_hz double precision check (peak_hz between 0 and 250),
  band_power_50_250_m2ps4 double precision check (band_power_50_250_m2ps4 >= 0),
  crest_factor double precision check (crest_factor >= 0),
  fault_score double precision check (fault_score >= 0),
  health_score double precision check (health_score between 0 and 100),
  abnormal boolean,
  consecutive_abnormal smallint check (consecutive_abnormal between 0 and 10000),
  fsm_state text check (fsm_state in
    ('NOMINAL', 'CAUTION', 'FAILSAFE_RTL', 'FAILSAFE_LAND', 'MANUAL_OVERRIDE')),
  lat_deg double precision check (lat_deg between -90 and 90),
  lon_deg double precision check (lon_deg between -180 and 180),
  alt_m double precision,
  rel_alt_m double precision,
  battery_pct double precision check (battery_pct between 0 and 100),
  landed_state text check (char_length(landed_state) <= 30),
  foreign key (mission_id, owner_id) references public.missions (id, owner_id)
    on delete cascade,
  unique (mission_id, client_row_id)
);

create table public.alerts (
  id bigint generated always as identity primary key,
  owner_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  mission_id uuid not null,
  client_row_id uuid not null default gen_random_uuid(),
  recorded_at timestamptz not null default now(),
  event text not null check (event in
    ('RECORDING_SWITCH', 'STATE_CHANGE', 'ACTION_DECIDED', 'COMMAND_SENT', 'COMMAND_FAILED',
     'OVERRIDE_ON', 'OVERRIDE_OFF', 'PX4_FAILSAFE_OBSERVED', 'BAD_WINDOW', 'TIMEOUT',
     'ON_GROUND', 'RUN_END')),
  window_index integer check (window_index >= 0),
  consecutive_abnormal smallint check (consecutive_abnormal between 0 and 10000),
  from_state text check (char_length(from_state) <= 30),
  to_state text check (char_length(to_state) <= 30),
  action text check (action in ('', 'NONE', 'RTL', 'LAND')),
  trigger_source text not null default 'CUSTOM_FDI'
    check (trigger_source in ('CUSTOM_FDI', 'PX4_INTERNAL')),
  replay_recording text check (char_length(replay_recording) <= 80),
  detail text check (char_length(detail) <= 200),
  foreign key (mission_id, owner_id) references public.missions (id, owner_id)
    on delete cascade,
  unique (mission_id, client_row_id)
);

-- Operator commands for the simulator. Not used by the pipeline in this repository.
create table public.commands (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  mission_id uuid not null,
  command text not null check (command in
    ('REQUEST_RTL', 'REQUEST_LAND', 'OVERRIDE_ON', 'OVERRIDE_OFF')),
  status text not null default 'pending'
    check (status in ('pending', 'acked', 'rejected', 'expired')),
  created_at timestamptz not null default now(),
  expires_at timestamptz not null default now() + interval '30 seconds',
  foreign key (mission_id, owner_id) references public.missions (id, owner_id)
    on delete cascade
);

create index telemetry_logs_mission_time_idx on public.telemetry_logs (mission_id, recorded_at);
create index telemetry_logs_owner_idx on public.telemetry_logs (owner_id);
create index alerts_mission_time_idx on public.alerts (mission_id, recorded_at);
create index alerts_owner_idx on public.alerts (owner_id);
create index commands_mission_idx on public.commands (mission_id, created_at);
create index commands_owner_idx on public.commands (owner_id);
create index missions_owner_idx on public.missions (owner_id);

-- Privileges: start from nothing, then grant only what the client uses.
revoke all on table public.missions, public.telemetry_logs, public.alerts, public.commands
  from public, anon, authenticated;

grant select, insert on public.missions, public.telemetry_logs, public.alerts
  to authenticated;
-- Commands: the client chooses only what and for which mission. Status and expiry are set by
-- the column defaults, so a client cannot insert an already-acked or never-expiring command.
grant select on public.commands to authenticated;
grant insert (mission_id, command) on public.commands to authenticated;
revoke all on sequence public.telemetry_logs_id_seq, public.alerts_id_seq
  from public, anon, authenticated;
grant update (ended_at, final_state) on public.missions to authenticated;

-- Row-level security. FORCE applies it to the table owner too. It does not bind roles with
-- BYPASSRLS (Supabase's postgres, service_role), so keep those keys out of the exporter and
-- review any SECURITY DEFINER function added later.
alter table public.missions enable row level security;
alter table public.telemetry_logs enable row level security;
alter table public.alerts enable row level security;
alter table public.commands enable row level security;
alter table public.missions force row level security;
alter table public.telemetry_logs force row level security;
alter table public.alerts force row level security;
alter table public.commands force row level security;

-- (select auth.uid()) is evaluated once per statement, not once per row.
create policy missions_select_own on public.missions
  for select to authenticated using (owner_id = (select auth.uid()));
create policy missions_insert_own on public.missions
  for insert to authenticated with check (owner_id = (select auth.uid()));
create policy missions_update_own on public.missions
  for update to authenticated using (owner_id = (select auth.uid()))
  with check (owner_id = (select auth.uid()));

create policy telemetry_logs_select_own on public.telemetry_logs
  for select to authenticated using (owner_id = (select auth.uid()));
create policy telemetry_logs_insert_own on public.telemetry_logs
  for insert to authenticated with check (owner_id = (select auth.uid()));

create policy alerts_select_own on public.alerts
  for select to authenticated using (owner_id = (select auth.uid()));
create policy alerts_insert_own on public.alerts
  for insert to authenticated with check (owner_id = (select auth.uid()));

create policy commands_select_own on public.commands
  for select to authenticated using (owner_id = (select auth.uid()));
create policy commands_insert_own on public.commands
  for insert to authenticated with check (owner_id = (select auth.uid()));

commit;
