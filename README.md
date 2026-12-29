<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright (C) 2026 Thalles Campagnani -->

# testGpuFwVulkan

Vulkan workloads, headless except for two groups, that drive GPU firmware paths through a normal Vulkan driver.
Every result is **checked on the CPU**, pixel by pixel or word by word.

The NoBlobs clean-room GPU firmwares use it as their main test battery:
- Imagination BXE-2-32;
- Imagination BXM-4-64.

On their boards it runs through the mainline `powervr` kernel driver and Mesa.

A test returns 0 only if both of these hold:
- every fence signalled within the timeout;
- every value read back matches the expected one.

A firmware that skips work, discards a command or renders garbage therefore fails, even
when nothing faults.

## Build

Requirements: GCC with C23 (`-std=gnu23`, GCC ≥ 14), the Vulkan headers and loader
(`vulkan/vulkan.h`, `libvulkan`), and `glslangValidator`. The Wayland and X11 tests are built
where the headers of those are installed. The shaders are compiled at build
time and embedded as `uint32_t` arrays, so the target needs no shader compiler.

```
make                 # build/testGpuFwVulkan
make CC=riscv64-linux-gnu-gcc PKG_CONFIG=riscv64-linux-gnu-pkg-config   # cross
```

The code does not depend on the CPU architecture: no assembly, no intrinsics, fixed-width
types, and byte-wise checks.

## Run

```
testGpuFwVulkan list                  # the tests, and which ones are not in 'all'
testGpuFwVulkan -v all                # everything that is safe on any GPU
testGpuFwVulkan -k -j all             # go on after a failure, one JSON line per test
testGpuFwVulkan group:transfer bigpb  # a group and a test
```

It needs only Vulkan 1.0: what uses newer features is skipped where the device lacks them.
The exit code is 0 when every test passed.

Two groups use a screen, and are not in `all`: `present` (a swapchain on the display itself) and
`desktop` (Wayland and X11 windows, full screen or not). They read the screen back and compare it
with a test card, so they need root:

```
sudo testGpuFwVulkan -k group:present   # stop the desktop first
sudo tools/desktop.sh                   # starts cage, labwc, Xorg and openbox in turn
```

**Do not run the `hwr-*` tests on a desktop GPU that drives your display**: the screen can
freeze until the driver recovers.

## Documentation

The documentation is in [`docs/`](docs/index.rst), and `make` in that folder builds it as HTML:

| Page | Content |
|---|---|
| [Build](docs/building.rst) | requirements, cross builds |
| [Usage](docs/usage.rst) | options, output, exit codes, reference runs |
| [Tests](docs/tests.rst) | what each test does to the firmware, and what is checked |
| [Tests by Vulkan version](docs/versions.rst) | what a driver of each version runs |
| [Architecture](docs/architecture.rst), [Writing a test](docs/writing-tests.rst) | the source code |
| [Troubleshooting](docs/troubleshooting.rst) | shader caches, the PowerVR driver, wrong images |
| [Status and limits](docs/status.rst) | results on the boards, known limits |

## Clean-room note

This program is written only from the public Vulkan API and the published clean-room
specification (`docsClean`, `board-testing-oracle.md` section 4). Contributions must follow
the same rule. Do not contribute if you have seen the vendor's driver (DDK) or firmware
sources, binaries or disassembly.

## Licence

GPL-3.0-or-later; see `LICENSE`.
