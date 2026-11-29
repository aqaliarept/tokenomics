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

## 2026-11-29, later: environment first, then a pragmatic assessment

The user declined the credentials card and wrote:

> Сделай среду, потом уже сконфигурируем ключи

and, while the environment was being built:

> Я бы хотел чтобы ты оценил насколько это поможет и оценил прагматично

The director's assessment: the compute saved is under one euro for the last three reads; the gain is agent time
(about 63% of EXP-0142's compute and about half of each read's code tasks are data collection) and the delay
from a hypothesis to its evidence; the plan as written costs 3–5 days and taxes every later rule change; the
state fold, the server scripts and a program of observer ports are more than the need. Asked for the scope, the
user chose **"Урезанный вариант"**: the decision log with exact replay, a full state snapshot and the flows
every cycle, Parquet in the bucket, `clickhouse local`; no fold, no server scripts, no port program; the first
consumer is the fund-rule diagnostic. Engine and storage choices stand.
