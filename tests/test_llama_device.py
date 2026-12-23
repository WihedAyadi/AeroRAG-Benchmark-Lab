"""GPU detection and placement tests use recorded formats, without GPU hardware."""

import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import pytest

from evaluation import llama_device as device
from evaluation import llama_tune


def trace(names):
    gpu = names[-1]
    lines = [f"print_info: n_layer_all = {len(names) - 1}"]
    lines.extend(
        f"load_tensors: layer {i:3d} assigned to device {name}, is_swa = 0"
        for i, name in enumerate(names)
    )
    lines.extend(
        [
            f"load_tensors: {gpu} model buffer size = 267.55 MiB",
            f"sched_reserve: {gpu} compute buffer size = 30.18 MiB",
        ]
    )
    return "\n".join(lines) + "\n"


def test_only_hardware_from_the_device_list_can_be_selected(monkeypatch):
    output = """CUDA0: initialization failed
Available devices:
  Vulkan0: llvmpipe (LLVM)
  Vulkan1: SwiftShader Device
  RPC0: remote
  CPU: processor
  CUDA1: NVIDIA L4 (23034 MiB, 22010 MiB free)
"""

    def fake(command, **kwargs):
        assert command == ["bench", "--list-devices"]
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(device.subprocess, "run", fake)
    assert device.select("bench") == device.select("bench", "CUDA1") == "CUDA1"
    with pytest.raises(device.DeviceError, match="unavailable"):
        device.select("bench", "CUDA0")
    output = "CUDA0: initialization failed\nAvailable devices:\n  (none)\n"
    with pytest.raises(device.DeviceError, match="No supported hardware GPU"):
        device.select("bench")


def test_missing_gpu_rejected_before_reading_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "devices", lambda _: {})
    args = SimpleNamespace(bench="bench", device=None, gpu_layers=99, model=tmp_path / "absent")
    with pytest.raises(device.DeviceError, match="No supported hardware GPU"):
        llama_tune.benchmark(args)


def test_cpu_control_explicitly_disables_gpu_even_on_a_cuda_host():
    rows = [{"n_gpu_layers": 0, "devices": "none", "gpu_info": "NVIDIA L4"}]
    log = trace(["CPU", "CPU"])
    assert device.verify(log, rows, 0, "none")["offloaded_layers"] == 0
    with pytest.raises(device.DeviceError, match="disable"):
        device.verify(log, [{**rows[0], "devices": "auto"}], 0, "none")
    with pytest.raises(device.DeviceError, match="GPU buffer"):
        device.verify(log + "CUDA0 compute buffer size = 1.50 MiB", rows, 0, "none")


@pytest.mark.parametrize("layers,num", [(1, 1), (2, 2), (99, 3)])
def test_gpu_placement_checks_every_load(layers, num):
    log = trace(["CPU"] * (3 - num) + ["CUDA0"] * num)
    rows = [{"n_gpu_layers": layers, "devices": "CUDA0", "gpu_info": "NVIDIA L4"}]
    assert device.verify(log + log, rows, layers, "CUDA0") == {
        "device": "CUDA0",
        "offloaded_layers": num,
        "total_layers": 3,
    }
    for bad in (
        "",
        log.replace("CUDA0 compute", "CPU compute"),
        log.replace("CUDA0 model", "CUDA0_Host model"),
        log.replace("layer   1", "layer   0"),
        log.replace("n_layer_all = 2", "n_layer_all = 4"),
        log + trace(["CPU"] * 3),
    ):
        with pytest.raises(device.DeviceError):
            device.verify(bad, rows, layers, "CUDA0")
    for change in ({"gpu_info": ""}, {"devices": "auto"}, {"n_gpu_layers": 0}):
        with pytest.raises(device.DeviceError):
            device.verify(log, [rows[0], {**rows[0], **change}], layers, "CUDA0")


def test_an_offload_summary_can_be_wrong_on_cpu_only_builds():
    # The Qwen3 b13665 CPU run really printed this line for -ngl 99.
    log = trace(["CPU"] * 37) + "load_tensors: offloaded 37/37 layers to GPU\n"
    rows = [{"devices": "CUDA0", "n_gpu_layers": 99, "gpu_info": "NVIDIA L4"}]
    with pytest.raises(device.DeviceError, match="placement"):
        device.verify(log, rows, 99, "CUDA0")


def test_tuner_pins_the_verified_device_in_benchmark_and_server(tmp_path, monkeypatch):
    def run(command, **kwargs):
        def flag(name):
            return command[command.index(name) + 1]

        assert "-v" in command
        assert flag("-dev") == "CUDA1"
        assert flag("-ngl") == "99"
        records = []
        for u in flag("-ub").split(","):
            for prompt, generate in [(8, 0), (0, 2)]:
                records.append(
                    {
                        "devices": "CUDA1",
                        "n_gpu_layers": 99,
                        "gpu_info": "NVIDIA L4",
                        "build_commit": "test",
                        "build_number": 1,
                        "cpu_info": "test",
                        "model_type": "test",
                        "model_n_params": 42,
                        "n_batch": 512,
                        "n_threads": 4,
                        "n_ubatch": int(u),
                        "n_prompt": prompt,
                        "n_gen": generate,
                        "samples_ns": [1000, 1010],
                        "flash_attn": int(flag("-fa") == "on"),
                    }
                )
        return SimpleNamespace(stdout=json.dumps(records), stderr=trace(["CUDA1"] * 3))

    monkeypatch.setattr(device, "devices", lambda _: {"CUDA1": "NVIDIA L4"})
    monkeypatch.setattr(llama_tune.subprocess, "run", run)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    result = llama_tune.benchmark(
        SimpleNamespace(
            bench="bench",
            device="CUDA1",
            gpu_layers=99,
            model=model,
            threads=[4],
            prompt=8,
            generate=2,
            repeats=2,
        )
    )
    assert result["runtime"]["offloaded_layers"] == 3
    assert result["server_flags"][-2:] == ["-dev", "CUDA1"]


def test_recorded_device_check_is_a_cpu_control_only():
    folder = Path(__file__).resolve().parents[1] / "results/step23"
    check = json.loads((folder / "device-check.json").read_text())
    tuner = json.loads((folder / "llama.json").read_text())
    assert check["model_sha256"] == tuner["model_sha256"]
    assert check["gpu_measurements"] == 0
    assert not any(check["available_devices"].values())
    example = check["raw_cpu_build_negative_control"]
    assert example["accepted_as_gpu"] is False
    run = check["cpu_combined"]
    assert run["placement"]["device"] == "none"
    assert run["placement"]["total_layers"] == example["cpu_assignments"]
    assert run["placement"]["offloaded_layers"] == 0
    assert run["median_ms"] == median(run["samples_ms"])
    assert run["prompt_tokens"] == tuner["prompt_tokens"]
    assert run["generated_tokens"] == tuner["generated_tokens"]

    paired = json.loads((folder / "combined_cpu.json").read_text())
    assert paired["model_sha256"] == check["model_sha256"]
    for ubatch, value in paired["median_ms"].items():
        samples = [
            n / 1e6
            for pair in paired["runs"]
            for row in pair["measurements"]
            if row["n_ubatch"] == int(ubatch)
            for n in row["samples_ns"]
        ]
        assert len(samples) == 4 and median(samples) == value
