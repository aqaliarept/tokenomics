# infra-1: pod launcher moved to RunPod REST API v2

Date: 2026-11-26. Kind: code (unblocking). Files: `run_pod_training.py`,
`tokenomics/tests/test_run_pod_rest.py`, `tokenomics/tests/test_run_pod_clone.py`,
`CLAUDE.md` (Runpod section, one bullet). `test_run_pod_detached.py` needed no change because it
makes no REST calls.

## Root cause (evidence)

- DNS: `rest.runpod.io` is NXDOMAIN at the local resolver and at both 1.1.1.1 and 8.8.8.8
  (`dig @1.1.1.1 rest.runpod.io` returns `status: NXDOMAIN` with an authority SOA for `runpod.io`).
  `api.runpod.io` and `api.runpod.ai` resolve.
- Docs: https://docs.runpod.io/api-reference-v2/migrate-from-v1 says: "REST API v1 is deprecated
  and will be retired on November 15, 2026", and "The base URL moves from
  `https://rest.runpod.io/v1` to `https://api.runpod.io/v2`". The overview page
  https://docs.runpod.io/api-reference-v2/overview says: "REST API v1 is deprecated and no longer
  available", with base URL `https://api.runpod.io/v2`.
- The earlier claim that v1 was retired on 2026-11-15 in favour of v2 is therefore **confirmed**.
- runpodctl 3.0.1 still works because it talks to `api.runpod.io`. strace shows its connections
  go to the `api.runpod.io` Cloudflare addresses. `pod get`, `pod stop`, `pod delete` and
  `ssh info` all worked in the live check, so the launcher keeps using runpodctl for those.

## New route (source of truth)

The schema is the v2 OpenAPI spec `https://api.runpod.io/v2/openapi.json` (title "Runpod REST
API", version 2.0.0), plus these pages:
- Create: `POST /v2/pods` (`CreatePodRequest`), https://docs.runpod.io/api-reference-v2/pods/create-a-pod
- Get: `GET /v2/pods/{id}` (`Pod`), https://docs.runpod.io/api-reference-v2/pods/get-a-pod
- Terminate: `DELETE /v2/pods/{id}`, https://docs.runpod.io/api-reference-v2/pods/terminate-a-pod.
  Not used; `runpodctl pod delete` still works.
- CPU catalog: `GET /v2/catalog/cpus/cpu5c` → `ramGbPerVcpu: 2`, `vcpu: {min 2, max 32}`.
- Auth is unchanged (`Authorization: Bearer <key>`). The explicit User-Agent is kept, although
  v2 also accepted urllib's default one in a probe.

v2 can set the vCPU count of a CPU pod: `cpu: {id: <flavor>, vcpuCount}`. Both fields are
required, and `vcpuCount` must be a power of two and valid for the flavor. Memory is derived
from the flavor's RAM multiplier, and the request has no memory field.

### Field mapping v1 → v2 (create)

| v1 | v2 |
|---|---|
| `imageName` | `image` |
| `containerDiskInGb` | `disk` |
| `cloudType` | `cloud` (`SECURE` default / `COMMUNITY`) |
| `computeType` + `vcpuCount` + `cpuFlavorIds` | `cpu: {id, vcpuCount}` |
| `computeType` + `gpuTypeIds` + `gpuCount` | `gpu: {id, count}` (one GPU type only) |
| `volumeInGb` + `volumeMountPath` | `mounts.persistent: {size ≥ 10, path}`; **refused on CPU pods** |
| `networkVolumeId` | `mounts.network: [{volumeId, path}]` |
| `dataCenterIds` | `dataCenterIds` (unchanged) |
| `ports` (v1 defaulted `8888/http,22/tcp`) | `ports`, **no default**; we always send `22/tcp` first |
| (v1 injected SSH keys implicitly) | `startSsh: true` injects the account's registered keys (`PUBLIC_KEY`) |

v2 rejects unknown fields with a 422, so the body contains only these fields.
Response (`Pod`): `image`, `disk`, `ports`, `cloud`, `dataCenterId`, `cpu {id, vcpuCount,
memory}` or `gpu {id, count, …}`, `mounts`, `status`.

## Changes

- `RUNPOD_REST = "https://api.runpod.io/v2"`, with the doc citations in a comment. A new
  `DEFAULT_CPU_FLAVOR = "cpu5c"` is the `--cpu-flavor` default and the fallback for a cloned CPU
  pod that names no flavor (v2 requires `cpu.id`).
- `build_create_body` now builds the v2 `CreatePodRequest` from the mapping above. A CPU pod never
  gets `mounts.persistent`; v1 silently gave CPU pods no volume anyway (memory note "CPU pods: no
  volume"). `create_pod` logs a note when a CPU `--volume-size` is dropped.
- `pod_spec_from_json` reads the v2 `Pod` shape first: `cpu` / `gpu` blocks, `mounts`, `cloud`,
  `disk`, `image`. The v1 / runpodctl names stay as fallbacks. `"gpu": null` on CPU pods is
  handled.
- `fetch_pod_spec`, `resolve_pod_image` and `create_pod` hit `/v2/pods[/{id}]`. Their docstrings,
  the module docstring and the `--mem` help were updated: `--mem` is informational because v2
  derives memory from the flavor.
- Unchanged: API key from `RUNPOD_API_KEY` or `~/.runpod/config.toml`, never logged (tested);
  start / stop / delete / ssh info through runpodctl; stop and terminate only for a pod created
  by the run, after `--pull`.

## Tests

`cd tokenomics && ../.venv/bin/python -m pytest -q tests/test_run_pod_rest.py tests/test_run_pod_clone.py tests/test_run_pod_detached.py`
→ **55 passed**.

The clone tests compare whole request bodies (`==`) for: a GPU clone with a persistent volume,
a CPU clone with a network volume and community cloud, CPU flags (2 vCPU, EUR-IS-1, secure),
the community and flavor flags, the default flavor, a CPU pod with no persistent volume, and GPU
flags with a volume. The REST test checks the method and URL of all three calls against
`https://api.runpod.io/v2/pods[/pod123]`, checks the POST data against the body, and checks the
User-Agent and Authorization headers and that the key is never logged. Other tests cover a
legacy v1 blob and a v2 pod with empty `mounts`.

## Live end-to-end check (supervisor-authorised infra verification)

Command, run from the repo root (scratch dir `$S`; the local dir holds a `.venv -> pyenv`
symlink, so `.venv/bin/python` resolves to the image's `/usr/bin/python3` and `--no-install`
works):
```
python3 run_pod_training.py --create-pod --pod-name infra1-livecheck \
  --image runpod/base:0.7.0-ubuntu2004 --vcpu 2 --mem 4 --disk 10 --data-center EUR-IS-1 \
  --local-dir $S/src --remote-dir /root/livecheck --remote-log /root/livecheck/train.log \
  --no-install --ready-timeout 360 \
  --train "-c 'import sys, os; print(sys.version); print(\"cpus\", os.cpu_count()); open(\"out.txt\",\"w\").write(\"ok\\n\")'" \
  --pull "/root/livecheck/out.txt:$S/out/out.txt"
```
A watchdog was armed to delete the pod at 590 s. It was not needed and was stopped.

- Body sent: `{"name":"infra1-livecheck","image":"runpod/base:0.7.0-ubuntu2004","disk":10,"cloud":"SECURE","ports":["22/tcp"],"startSsh":true,"cpu":{"id":"cpu5c","vcpuCount":2},"dataCenterIds":["EUR-IS-1"]}`.
- Pod **whiiqvcpq868vs**. `GET /v2/pods/whiiqvcpq868vs` returned `status RUNNING`,
  `cpu {id cpu5c, vcpuCount 2, memory 4}`, `cloud SECURE`, `dataCenterId EUR-IS-1`, `disk 10`,
  `ports ["22/tcp"]`, `cost 0.07 $/h`. `runpodctl pod get` agreed: `vcpuCount 2, memoryInGb 4`.
  `pod_spec_from_json` round-trips that response to the same spec, which is the clone path.
- SSH came up at 157.157.221.29:28769 within seconds. rsync up, the detached launch, the log
  mirror and `exit 0` all worked. Python 3.8.10 ran. `os.cpu_count()` printed 32: that is the
  host's core count, while the pod's own allocation is 2 vCPU per the API. The `--pull` brought
  back `out.txt = ok`.
- The pod was stopped and then terminated by the launcher (`launcher rc=0`). Afterwards
  `runpodctl pod list` → `[]`, and both `GET /v2/pods/whiiqvcpq868vs` and `runpodctl pod get`
  → 404 "pod not found".
- Lifetime: created 22:58:26.87Z, terminated before 22:58:53Z, so **≈ 26 s**. Billed ≈ 2 vCPU ×
  26 s = **≈ 0.015 vCPU-h** (≈ $0.0005 at $0.07/h). The v2 billing endpoint
  (`GET /v2/billing/pods?podId=…`) had no record for the pod yet at check time.
