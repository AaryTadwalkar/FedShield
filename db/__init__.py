"""
db — SQLite database initialization and profile-scoped account seeding package.

What this file does:
    Marks `db/` as an importable Python package containing database engine setup
    and deterministic profile seeding scripts.

Overall design:
    Provides shared engine initialization (`db/database.py`) and idempotent seeding
    (`db/seed.py`) without requiring external DB servers or Docker containers.

Elements:
    Submodules: database, seed

Final output:
    Importable `db` Python package for backend, evaluation, and dashboard layers.
"""
