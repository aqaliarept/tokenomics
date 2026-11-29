# Tranche ledger: add-ttl-price-read (25 vCPU-h, billed)

| run | date | pod | billed vCPU-h | cumulative |
|---|---|---|---|---|
| 2.1 timing seed (EXP-0139) | 2026-11-28 | `bhhcvryw2b00n5` cpu5c 4 vCPU, host 185.226.157.242, EUR-IS-1; created 15:08:55Z, terminated 15:11:45Z (170 s) | 0.189 | 0.189 |
| 3.1 read, attempt 1 (EXP-0139) | 2026-11-28 | `dzixh71f355ihv` cpu5c 32 vCPU, host 185.226.156.237, EUR-IS-1; created 15:16:39Z, deleted on RunPod's side between 15:32:51 and 15:33:35Z (≤ 1,016 s; screen + 256 reading rows saved); likely cause: account balance negative (−0.065 USD at ~16:03); logs give no reason | 9.03 (upper bound; 8.64 to the SSH loss) | 9.22 |
| 3.1 blind resume (EXP-0139) | 2026-11-28 | 7 creates 15:42-16:01Z refused, EUR-IS-1, 32 vCPU (error text: no stock; balance negative, −0.065 USD); no pod | 0 | 9.22 |
| 3.1 Hetzner finish (EXP-0139) | 2026-11-28 | `worker-ttl31` Hetzner `cax41` 16 vCPU arm64, nbg1, id 178112093; created 20:00:48Z, destroyed 20:19:05Z (1,097 s = 0.305 h); stopped at the estimate check (whole ≈ 2.76 h > 2.5 h cap); 64 arm64 reading rows saved, no reading | 4.88 (Hetzner, 0.020 EUR prorated / 0.066 EUR if hour billed whole; cax41 0.0657 EUR/h) | RunPod 9.22 closed + Hetzner 4.88 |
| 3.1 x86 Hetzner attempt (EXP-0139) | 2026-11-28 | `ccx53` and `ccx43` in hel1 / fsn1 / nbg1, 20:23:17-19Z: all refused (`dedicated core limit exceeded`, account quota); no server. Prices net hel1: ccx53 €0.7259/h, ccx43 €0.3758/h | 0 | RunPod 9.22 closed + Hetzner 4.88 |
| 3.1 Hetzner x86 finish (EXP-0139) | 2026-11-28 | `worker-ttl31x` Hetzner `ccx33` 8 dedicated vCPU x86 (EPYC-Milan), hel1, id 178114331, €0.1883/h net; created 20:25:08Z, destroyed 22:47:09Z (8,521 s = 2.367 h); all 1,728 reading rows; stop 15,250 s (1.5 × estimate) < cap 5 h; steal 0 | 18.94 (Hetzner, €0.565 billed / €0.446 prorated) | RunPod 9.22 closed + Hetzner 23.82 (€0.63 billed) |
