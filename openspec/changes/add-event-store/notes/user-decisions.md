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

## 2026-11-30: DuckDB instead of ClickHouse

Asked for a pragmatic comparison, the director answered: at this volume the two engines are equal in
capability; DuckDB saves about half a day of glue code (in process, no output parsing) and avoids ClickHouse's
dialect traps (a join without a match gives 0 or an empty string instead of NULL by default); ClickHouse pays
off only with a permanent analytics service, which is not planned; the files are Parquet either way, so the
choice is reversible. The user:

> Окей, согласен. Давай строить на дак дб доя начала

The plan moved to DuckDB the same day. The ClickHouse scripts of task 0.1 are in git history at commit
caa2621c if a server is ever wanted.

## 2026-11-30: a prototype, by a cheaper model, through the superviser

Right after the switch to DuckDB the user wrote:

> Делегируй прототип более дешевой можели

> Делегируй скпервизору

Director's reading: build a prototype of this design now, through the superviser thread, with an implementer on
a cheaper model. The user's earlier order (fund-rule diagnostic first) stands: the prototype runs beside it in
an isolated worktree and yields the machine to it. Task 0.2.
