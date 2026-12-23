"""Check actual llama.cpp layer placement. A nonzero -ngl alone is not evidence."""

import re
import subprocess

# Accept only local accelerator names. Software Vulkan implementations can report
# a device and allocate "GPU" model buffers on an entirely CPU-based host.
DEVICE = re.compile(r"^(CUDA|ROCm|HIP|Vulkan|Metal|SYCL|MUSA)\d*$", re.IGNORECASE)
SOFTWARE = re.compile(
    r"llvmpipe|lavapipe|swiftshader|softpipe|software rasterizer|\bcpu\b", re.IGNORECASE
)
ASSIGNED = re.compile(r"layer\s+(\d+) assigned to device ([^,\s]+)")
COMPUTE = re.compile(r"(\S+)\s+compute buffer size =\s*([0-9.]+) MiB")
MODEL = re.compile(r"(\S+)\s+model buffer size =\s*([0-9.]+) MiB")


class DeviceError(ValueError):
    """The requested benchmark would have an unverified execution device."""


def devices(binary):
    result = subprocess.run(
        [str(binary), "--list-devices"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
        check=True,
    )
    found = {}
    listing = result.stdout.partition("Available devices:")[2]
    for line in listing.splitlines():
        name, sep, description = line.strip().partition(":")
        if (
            sep
            and DEVICE.fullmatch(name)
            and description.strip()
            and not SOFTWARE.search(description)
        ):
            found[name] = description.strip()
    return found


def select(binary, requested=None):
    detected = devices(binary)
    if not detected:
        raise DeviceError(
            "No supported hardware GPU reported by llama-bench --list-devices. "
            "Check the GPU, driver and llama.cpp build. No CPU fallback was accepted."
        )
    if requested is not None and requested not in detected:
        raise DeviceError(
            f"GPU {requested!r} unavailable. Available devices: {', '.join(detected)}"
        )
    return requested or next(iter(detected))


def verify(log, rows, layers, device):
    """Verify every verbose load and the device named in all JSON rows."""
    if not rows or any(row.get("n_gpu_layers") != layers for row in rows):
        raise DeviceError("llama-bench did not report the requested layer setting")
    if not layers:
        if device != "none" or any(row.get("devices") != "none" for row in rows):
            raise DeviceError("CPU baseline must explicitly disable all GPU devices")
    elif not DEVICE.fullmatch(device) or any(
        not isinstance(row.get("gpu_info"), str)
        or not row["gpu_info"].strip()
        or row.get("devices") != device
        or SOFTWARE.search(row["gpu_info"])
        for row in rows
    ):
        raise DeviceError("The GPU device could not be confirmed in llama-bench output")
    # b13665 can print "offloaded 37/37 layers to GPU" even when every
    # assignment went to CPU. Only count real, contiguous layer assignments.
    groups = []
    for index, name in ASSIGNED.findall(log):
        i = int(index)
        if i == 0:
            groups.append([])
        if not groups or len(groups[-1]) != i or name not in {"CPU", device}:
            raise DeviceError("Invalid or mixed llama.cpp device assignments")
        groups[-1].append(name)
    # Count the output layer in addition to the architecture's repeating layers.
    totals = {int(x) + 1 for x in re.findall(r"n_layer_all\s*=\s*(\d+)", log)}
    totals.update(int(x) for x in re.findall(r"offloaded\s+\d+/(\d+) layers to GPU", log))
    if not groups or totals != {len(groups[0])}:
        raise DeviceError("Missing or incomplete llama.cpp layer assignments")
    total = len(groups[0])
    expected = min(layers, total)
    if any(len(group) != total or group.count(device) != expected for group in groups):
        raise DeviceError("Requested GPU layer placement was not honored")
    for pattern in (MODEL, COMPUTE):
        names = {name for name, size in pattern.findall(log) if float(size) > 0}
        if layers and device not in names:
            raise DeviceError("No active GPU model or compute buffer was reported")
        if not layers and not names:
            raise DeviceError("CPU buffer allocation could not be verified")
        if not layers and any(DEVICE.fullmatch(name) for name in names):
            raise DeviceError("GPU buffer detected in CPU control")
    return {"device": device, "offloaded_layers": expected, "total_layers": total}
