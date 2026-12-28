import { PGlite } from '@electric-sql/pglite';
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const pg = new PGlite();
const alice = '10000000-0000-4000-8000-000000000001';
const bob = '10000000-0000-4000-8000-000000000002';
await pg.exec(`
  create role anon nologin;
  create role authenticated nologin;
  create schema auth;
  create table auth.users(id uuid primary key);
  create function auth.uid() returns uuid language sql stable
  as $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
  grant usage on schema auth to anon, authenticated;
  insert into auth.users values ('${alice}'), ('${bob}');
`);
await pg.exec(await readFile(process.argv[2], 'utf8'));
const metadata = await pg.query(`
 select relname, relrowsecurity, relforcerowsecurity
 from pg_class where relnamespace = 'public'::regnamespace
 and relname in ('missions','alerts','commands','telemetry_logs') order by relname
`);
assert.equal(metadata.rows.length, 4);
assert(metadata.rows.every(v => v.relrowsecurity && v.relforcerowsecurity));
async function setUser(id) {
  await pg.exec('reset role');
  await pg.query("select set_config('request.jwt.claim.sub', $1, false)", [id]);
  await pg.exec('set role authenticated');
}
await setUser(alice);
const { rows: [mission] } = await pg.query("insert into public.missions (name) values ('test') returning id,owner_id");
assert.equal(mission.owner_id, alice);
await pg.query("insert into public.telemetry_logs (mission_id,rms_mps2) values ($1,2)", [mission.id]);
const rid = '30000000-0000-4000-8000-000000000001';
const idem = "insert into public.telemetry_logs (mission_id,client_row_id,rms_mps2) values ($1,$2,2) on conflict (mission_id,client_row_id) do nothing";
assert.equal((await pg.query(idem, [mission.id, rid])).affectedRows, 1);
assert.equal((await pg.query(idem, [mission.id, rid])).affectedRows, 0);   // resent batch: ignored
await assert.rejects(pg.query("insert into public.telemetry_logs (mission_id,client_row_id) values ($1,$2)", [mission.id, rid]), {code:'23505'});
assert.equal((await pg.query('select count(*)::int n from public.telemetry_logs where client_row_id=$1', [rid])).rows[0].n, 1);
await assert.rejects(pg.query("update public.telemetry_logs set rms_mps2=9 where mission_id=$1", [mission.id]), {code:'42501'});
await assert.rejects(pg.query("delete from public.alerts where mission_id=$1", [mission.id]), {code:'42501'});
await pg.query("insert into public.alerts (mission_id,event,trigger_source) values ($1,'ACTION_DECIDED','CUSTOM_FDI')", [mission.id]);
await pg.query("insert into public.commands (mission_id,command) values ($1,'REQUEST_LAND')", [mission.id]);
await pg.query("update public.missions set ended_at=now() where id=$1", [mission.id]);
await assert.rejects(pg.query("update public.missions set name='changed' where id=$1", [mission.id]), {code:'42501'});
await setUser(bob);
for (const table of ['missions','telemetry_logs','alerts','commands']) {
  assert.equal((await pg.query('select * from public.'+table)).rows.length, 0);
}
await assert.rejects(pg.query('insert into public.telemetry_logs (mission_id) values ($1)', [mission.id]), {code:'23503'});
assert.equal((await pg.query(idem, [mission.id, rid])).affectedRows, 0);  // alice's id: ignored, nothing written
await assert.rejects(pg.query(idem, [mission.id, '30000000-0000-4000-8000-000000000002']), {code:'23503'});
await assert.rejects(pg.query("insert into public.missions (owner_id,name) values ($1,'spoof')", [alice]), {code:'42501'});
await pg.exec('reset role; set role anon');
for (const table of ['missions','telemetry_logs','alerts','commands']) {
  await assert.rejects(pg.query('select * from public.'+table), {code:'42501'});
}
await pg.close();
console.log('PASS: migration applied, all 4 tables force RLS, owner can write/read, cross-owner reads and inserts blocked, duplicate client_row_id ignored, no update/delete, anon denied.');
