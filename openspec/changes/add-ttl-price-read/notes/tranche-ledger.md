# Tranche ledger: add-ttl-price-read (25 vCPU-h, billed)

| run | date | pod | billed vCPU-h | cumulative |
|---|---|---|---|---|
| 2.1 timing seed (EXP-0139) | 2026-11-28 | `bhhcvryw2b00n5` cpu5c 4 vCPU, host 185.226.157.242, EUR-IS-1; created 15:08:55Z, terminated 15:11:45Z (170 s) | 0.189 | 0.189 |
| 3.1 read, attempt 1 (EXP-0139) | 2026-11-28 | `dzixh71f355ihv` cpu5c 32 vCPU, host 185.226.156.237, EUR-IS-1; created 15:16:39Z, deleted on RunPod's side between 15:32:51 and 15:33:35Z (≤ 1,016 s; screen + 256 reading rows saved); likely cause: account balance negative (−0.065 USD at ~16:03); logs give no reason | 9.03 (upper bound; 8.64 to the SSH loss) | 9.22 |
| 3.1 blind resume (EXP-0139) | 2026-11-28 | 7 creates 15:42-16:01Z refused, EUR-IS-1, 32 vCPU (error text: no stock; balance negative, −0.065 USD); no pod | 0 | 9.22 |
