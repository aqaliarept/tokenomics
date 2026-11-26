"""Tests for the clone-a-pod lifecycle in run_pod_training.py.

`--clone-from <template>` enrols a FRESH pod copying an existing pod's characteristics
(image, GPU/CPU shape, disks, volume), runs the experiment, then stops AND terminates the
created pod — for when an existing pod's host is stuck and `pod start` keeps failing. These
tests cover the pure helpers (spec extraction, create-command build, created-id parse) so
the billable lifecycle is verified without touching runpodctl.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_PATH = _ROOT / "run_pod_training.py"
_spec = importlib.util.spec_from_file_location("run_pod_training", _PATH)
assert _spec and _spec.loader
rpt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rpt
_spec.loader.exec_module(rpt)


# REST v2 `GET /v2/pods/{id}` shapes (https://docs.runpod.io/api-reference-v2/pods/get-a-pod).
_GPU_POD_JSON = {
    "id": "tmpl123",
    "name": "old-gpu-pod",
    "status": "EXITED",
    "image": "runpod/pytorch:2.4.0-cu124",
    "gpu": {"id": "NVIDIA GeForce RTX 3090", "count": 2, "vcpuCount": 16, "memory": 62},
    "disk": 40,
    "mounts": {"persistent": {"size": 50, "path": "/workspace"}},
    "ports": ["8888/http", "22/tcp"],
    "cloud": "SECURE",
    "dataCenterId": "US-OR-1",
}

_CPU_POD_JSON = {
    "id": "cpu9",
    "name": "old-cpu-pod",
    "status": "RUNNING",
    "image": "runpod/base:0.6.1",
    "cpu": {"id": "cpu5c", "vcpuCount": 32, "memory": 64},
    "disk": 30,
    "mounts": {"network": [{"volumeId": "netvolABC", "path": "/data"}]},
    "ports": [],
    "cloud": "COMMUNITY",
    "dataCenterId": "EU-RO-1",
}

# A legacy v1 / runpodctl blob still parses (fallback field names).
_LEGACY_CPU_JSON = {
    "id": "cpu9", "imageName": "runpod/base:0.6.1", "gpuCount": 0, "vcpuCount": 25,
    "memoryInGb": 50, "containerDiskInGb": 30, "volumeInGb": 20, "volumeMountPath": "/workspace",
    "networkVolumeId": "netvolABC", "cpuFlavorId": "cpu5c",
    "machine": {"secureCloud": False, "dataCenterId": "EU-RO-1"},
}


def test_pod_spec_from_json_extracts_gpu_characteristics() -> None:
    s = rpt.pod_spec_from_json(_GPU_POD_JSON)
    assert s.image == "runpod/pytorch:2.4.0-cu124"
    assert s.compute_type == "GPU"
    assert s.gpu_type == "NVIDIA GeForce RTX 3090"
    assert s.gpu_count == 2
    assert s.container_disk_gb == 40
    assert s.volume_gb == 50
    assert s.volume_path == "/workspace"
    assert s.secure_cloud is True
    assert s.data_center_id == "US-OR-1"
    assert s.network_volume_id is None
    assert s.cpu_flavor is None and s.ports == ["8888/http", "22/tcp"]


def test_pod_spec_from_json_extracts_cpu_and_network_volume() -> None:
    s = rpt.pod_spec_from_json(_CPU_POD_JSON)
    assert s.compute_type == "CPU"       # a `cpu` block -> CPU pod
    assert s.gpu_type is None
    assert s.vcpu == 32 and s.mem_gb == 64
    assert s.cpu_flavor == "cpu5c"
    assert s.container_disk_gb == 30
    assert s.network_volume_id == "netvolABC"
    assert s.volume_path == "/data"
    assert s.volume_gb == 0              # v2 Pod with mounts but no persistent volume
    assert s.secure_cloud is False       # cloud COMMUNITY
    assert s.data_center_id == "EU-RO-1"


def test_pod_spec_from_json_cpu_pod_without_mounts_requests_no_volume() -> None:
    raw = {k: v for k, v in _CPU_POD_JSON.items() if k != "mounts"}
    raw["mounts"] = {}
    s = rpt.pod_spec_from_json(raw)
    assert s.volume_gb == 0 and s.network_volume_id is None and s.volume_path == "/workspace"


def test_pod_spec_from_json_still_reads_a_legacy_v1_blob() -> None:
    s = rpt.pod_spec_from_json(_LEGACY_CPU_JSON)
    assert s.compute_type == "CPU"       # gpuCount 0 -> CPU pod
    assert s.vcpu == 25 and s.mem_gb == 50 and s.cpu_flavor == "cpu5c"
    assert s.network_volume_id == "netvolABC" and s.volume_gb == 20
    assert s.secure_cloud is False and s.data_center_id == "EU-RO-1"


def test_build_create_body_for_gpu_pod_carries_gpu_shape() -> None:
    body = rpt.build_create_body(rpt.pod_spec_from_json(_GPU_POD_JSON), name="clone-x")
    assert body == {
        "name": "clone-x",
        "image": "runpod/pytorch:2.4.0-cu124",
        "disk": 40,
        "cloud": "SECURE",
        "ports": ["22/tcp", "8888/http"],   # driver needs SSH to reach the pod; 22 first
        "startSsh": True,                   # v2: injects the account's SSH keys
        "gpu": {"id": "NVIDIA GeForce RTX 3090", "count": 2},
        "mounts": {"persistent": {"size": 50, "path": "/workspace"}},
        "dataCenterIds": ["US-OR-1"],
    }


def test_build_create_body_for_cpu_pod_carries_vcpu_flavor_and_network_volume() -> None:
    body = rpt.build_create_body(rpt.pod_spec_from_json(_CPU_POD_JSON), name="clone-cpu")
    # REST honours vCPU + flavor (the CLI could not — it gave 2 vCPU); memory is derived by
    # v2 from the flavor, so it is not sent. No gpu block, no v1 field names.
    assert body == {
        "name": "clone-cpu",
        "image": "runpod/base:0.6.1",
        "disk": 30,
        "cloud": "COMMUNITY",               # cloud COMMUNITY is cloned as is
        "ports": ["22/tcp"],
        "startSsh": True,
        "cpu": {"id": "cpu5c", "vcpuCount": 32},
        # a network-volume pod attaches the volume at its path + its datacenter, and does
        # NOT also request a persistent volume (v2 refuses persistent with network anyway).
        "mounts": {"network": [{"volumeId": "netvolABC", "path": "/data"}]},
        "dataCenterIds": ["EU-RO-1"],
    }


def test_build_create_body_normalizes_a_cloned_port_list() -> None:
    # a real RunPod REST payload has ports as a JSON list; cloning a template that exposes
    # ports must not blow up (regression: re.split on a list raised TypeError).
    raw = dict(_CPU_POD_JSON, ports=["8888/http", "22/tcp"])
    body = rpt.build_create_body(rpt.pod_spec_from_json(raw), name="clone-ports")
    assert body["ports"][0] == "22/tcp"          # SSH port always first
    assert "8888/http" in body["ports"]
    assert body["ports"].count("22/tcp") == 1     # not duplicated


def test_build_create_body_accepts_a_port_string_too() -> None:
    raw = dict(_CPU_POD_JSON, ports="8888/http,22/tcp")
    body = rpt.build_create_body(rpt.pod_spec_from_json(raw), name="c")
    assert set(body["ports"]) == {"22/tcp", "8888/http"}


def test_do_pulls_returns_failed_specs() -> None:
    # bad spec (no REMOTE:LOCAL colon) is reported as failed, not silently skipped, so the
    # driver keeps a created pod instead of terminating it and losing the artifacts.
    failed = rpt._do_pulls(ssh=None, pull_specs=["no-colon-here"])
    assert failed == ["no-colon-here"]


def test_do_pulls_reports_rsync_failure(monkeypatch) -> None:
    def boom(ssh, remote, local):
        raise RuntimeError("rsync exit 23")
    monkeypatch.setattr(rpt, "rsync_down", boom)
    failed = rpt._do_pulls(ssh="fake", pull_specs=["/remote/out:./local/out"])
    assert failed == ["/remote/out:./local/out"]


def test_parse_created_pod_id_from_json_and_text() -> None:
    assert rpt.parse_created_pod_id('{"id": "newpod42", "desiredStatus": "RUNNING"}') == "newpod42"
    assert rpt.parse_created_pod_id('pod "newpod42" created for $0.44/hr') == "newpod42"
    assert rpt.parse_created_pod_id('pod newpod42 created') == "newpod42"


def test_parse_created_pod_id_raises_on_garbage() -> None:
    import pytest
    with pytest.raises(RuntimeError):
        rpt.parse_created_pod_id("something went wrong, no id here!!!")


import argparse


def _args(**kw):
    base = dict(image="runpod/pytorch:py3.11", compute_type="CPU", vcpu=16, mem=32,
                disk=30, cpu_flavor="cpu5c", volume_size=0, volume_path="/workspace",
                gpu_type=None, gpu_count=1, data_center=None, network_volume_id=None,
                community=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_pod_spec_from_args_defaults_to_the_cpu_shape() -> None:
    s = rpt.pod_spec_from_args(_args())
    assert s.compute_type == "CPU"
    assert s.vcpu == 16 and s.mem_gb == 32 and s.container_disk_gb == 30
    assert s.cpu_flavor == "cpu5c"
    assert s.image == "runpod/pytorch:py3.11"
    assert s.gpu_type is None
    assert s.secure_cloud is True   # --community not set -> secure cloud


def test_create_body_from_explicit_cpu_flags_sets_vcpu_and_omits_zero_volume() -> None:
    body = rpt.build_create_body(
        rpt.pod_spec_from_args(_args(vcpu=2, mem=4, data_center="EUR-IS-1")), name="mine-run")
    # volume_size 0 -> no mounts (/workspace on container disk); secure unless --community.
    assert body == {
        "name": "mine-run",
        "image": "runpod/pytorch:py3.11",
        "disk": 30,
        "cloud": "SECURE",
        "ports": ["22/tcp"],
        "startSsh": True,
        "cpu": {"id": "cpu5c", "vcpuCount": 2},
        "dataCenterIds": ["EUR-IS-1"],
    }


def test_create_body_community_flag_and_cpu_flavor_flag() -> None:
    body = rpt.build_create_body(
        rpt.pod_spec_from_args(_args(community=True, cpu_flavor="cpu3g", vcpu=8)), name="r")
    assert body["cloud"] == "COMMUNITY"
    assert body["cpu"] == {"id": "cpu3g", "vcpuCount": 8}


def test_cpu_pod_without_a_flavor_gets_the_default_flavor() -> None:
    spec = rpt.PodSpec(image="i", compute_type="CPU", vcpu=16, cpu_flavor=None, volume_gb=0)
    assert rpt.build_create_body(spec, "r")["cpu"] == {"id": "cpu5c", "vcpuCount": 16}


def test_cpu_pod_never_requests_a_persistent_volume() -> None:
    """v2 refuses `mounts.persistent` on CPU pods (v1 silently gave them none)."""
    body = rpt.build_create_body(rpt.pod_spec_from_args(_args(volume_size=40)), name="r")
    assert "mounts" not in body


def test_create_body_for_gpu_flags_requests_volume_when_sized() -> None:
    body = rpt.build_create_body(rpt.pod_spec_from_args(_args(
        compute_type="GPU", gpu_type="NVIDIA A40", gpu_count=1, volume_size=40,
        volume_path="/vol")), name="r")
    assert body["gpu"] == {"id": "NVIDIA A40", "count": 1}
    assert "cpu" not in body
    assert body["mounts"] == {"persistent": {"size": 40, "path": "/vol"}}
