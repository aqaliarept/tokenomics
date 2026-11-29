# User decisions

2026-11-29, after the director explained that replays of already-played episodes are a data-collection gap:

> Нам надо собирать сырые события в стстему процессинга событий и дальше можно аналтэизировать и строить
> агрегаты уже в ней, без проведения повторных эмуляций. Если согласен то предложи дизайн

The director proposed the design (domain event record, completeness test, decision log, columnar files,
SQL analyses with parity checks) and asked three questions. Answers, 2026-11-29:

- Engine: **ClickHouse** (the director had recommended Parquet + DuckDB).
- Where raw events live: **Hetzner Object Storage** ("Объектное хранилище Hetzner").
- When to start: no option chosen; the user wrote instead:
  > Clickhouse можно запускать на воркере, если нужна аналитика то ее так же можно запускать на воркер машине

Director's reading: ClickHouse is the engine, without a permanent server; it runs on an ephemeral worker (or as
`clickhouse local`), and the object storage is the only durable copy. Start: after EXP-0142 is reported (one
stream of work, the standing rule); the director writes the plan meanwhile.
