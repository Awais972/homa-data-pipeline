# SQL checks

Runs the migration against an embedded Postgres (PGlite) and checks the access rules: only the owner can read and write their rows, a resent row is ignored, and anonymous access is denied.

    cd supabase/checks
    npm install
    node verify.mjs ../migrations/001_telemetry.sql
