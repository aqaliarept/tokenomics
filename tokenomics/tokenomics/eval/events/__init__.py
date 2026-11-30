"""Event store prototype (add-event-store task 0.2, branch proto/event-store, never merged): the writer and
converter (`store`), the played-episode tables (`record`), replay from decisions (`replay`), the local slice driver
(`slice`), `schema.sql` and `analyses/fund_accounting.sql`. Needs the `events` extra (duckdb) except `record`."""
