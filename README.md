<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
<!-- Copyright (C) 2026 Thalles Campagnani -->

# testGpuFwVulkan

Headless Vulkan workloads that drive GPU firmware paths through a normal Vulkan driver.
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
(`vulkan/vulkan.h`, `libvulkan`), and `glslangValidator`. The shaders are compiled at build
time and embedded as `uint32_t` arrays, so the target needs no shader compiler.

```
make                 # build/testGpuFwVulkan
make CC=riscv64-linux-gnu-gcc PKG_CONFIG=riscv64-linux-gnu-pkg-config   # cross
```

The code does not depend on the CPU architecture: no assembly, no intrinsics, fixed-width
types, and byte-wise checks.

## Usage

```
testGpuFwVulkan [options] <test|group:NAME>... | all | list
  all runs every test not marked '[not in all]' in 'testGpuFwVulkan list'
  groups: render second compute transfer texture sync memory robust power stress hwr prio bench

  -f, --frames N         frames / rounds per test (default per test)
  -s, --size WxH         render target size (or N for NxN)
  -t, --tris N[K|M]      triangles (pre-ta, bigpb)
  -i, --iters N          LCG iterations per pixel / invocation
  -g, --groups N         compute workgroups (pre-cdm, indirect)
  -S, --seed N           pattern seed (default 1)
  -T, --timeout SEC      per-fence timeout (default 60)
  -L, --test-timeout SEC abort the run if one test takes longer (exit 2)
  -r, --repeat N         run each test N times
  -b, --bench N          run each test N times and print min/avg/max times
  -p, --priority P       low|medium|high (VK_KHR/EXT_global_priority)
  -d, --device N         physical device index (default: first PowerVR, else 0)
  -K, --keep-device      run all the tests on one device (in order)
  -A, --api X.Y          use at most Vulkan X.Y (instance and device)
  -I, --idle-ms MS       idle-resume: idle time (default: autosuspend delay + 500)
  -D, --dump DIR         write got/expected/diff PPM images of mismatches to DIR
  -B, --baseline FILE    compare each result with FILE ("<test> <RESULT>" lines);
                         the exit code then fails only when a test is worse
  -P, --require-preempt  prio-*: fail unless the probes overtake the long job
  -k, --keep-going       run the remaining tests after a failure
  -j, --json             one JSON line per test, and a summary line, on stdout
  -v, --verbose / -q, --quiet / -V, --version / -h, --help
```

Each test creates its own `VkDevice`, so the kernel creates fresh firmware contexts for it.

**Read-back barrier.** Every read-back copy is preceded by an explicit pipeline barrier.
The render passes' dependency to `VK_SUBPASS_EXTERNAL` is enough by the Vulkan spec, but Mesa
`pvr` ignores it, and the copy then races the render. The `second-*` tests (except
`second-split` and `second-barrier`) keep relying on the dependency alone, to show that bug.

**Baselines.** `--baseline FILE` compares every result with a reference run and prints a `BASE`
line for each test that is better, worse or not in the file, plus a summary
(`== baseline FILE: N same, N better, N worse, N not in it`). With a baseline, the exit code is
0 unless some test is worse. `baselines/` holds the reference runs published in `docsClean`
(`testGpuFwVulkan-results.md`):
- `mainline-mesa-f7c93a1-manufacturer-fw-1.1.txt`: Linux `7.4.0-rc1-img` + Mesa `pvr`
  `f7c93a1352` + the manufacturer's open firmware v1.1;
- `vendor-6.6.63-libVK_IMG.txt`: the vendor kernel, driver and closed firmware.

```
testGpuFwVulkan -k -B baselines/mainline-mesa-f7c93a1-manufacturer-fw-1.1.txt all
```

**Vulkan versions.** testGpuFwVulkan requires only Vulkan 1.0. It asks for the instance version
the loader offers (falling back to 1.0 if the driver refuses) and uses the lower of the
instance and device versions. Features of newer versions are used only when present, by core
version or by extension; otherwise the test, or the part of it, reports `SKIP`. `--api X.Y`
caps the version, to see what a driver of that version would run. See
`docs/versions.rst` for the tests by minimum version.

**Shader caches.** On NVIDIA, run with `__GL_SHADER_DISK_CACHE=0`: the on-disk cache can
return a pipeline built without `VK_PIPELINE_CREATE_DISPATCH_BASE_BIT` for the same SPIR-V,
and `compute-dims` then fails. On Mesa drivers, `MESA_SHADER_CACHE_DISABLE=true` does the
same, when a cached pipeline must be ruled out.
Output is one line per test:

```
PASS    multiframe     226.7 ms  256x256, 8 frames
```

With `--json`:

```json
{"test":"multiframe","iteration":0,"result":"PASS","code":0,"ms":226.7,"frames":8,
 "checked":524288,"mismatches":0,"device":"PowerVR B-Series BXE-2-32 MC1","detail":"…"}
```

On a mismatch, the first 8 wrong values are printed on stderr as `(x,y) got … expected …`.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | all tests passed |
| 1 | output mismatch |
| 2 | fence timeout |
| 3 | `VK_ERROR_DEVICE_LOST` |
| 4 | setup error or bad option |
| 77 | every test skipped (not supported) |

## Tests

| Test (alias) | Firmware paths | What is checked |
|---|---|---|
| `multiframe` (`pre-3d`) | geometry + fragment over several frames on one device and framebuffer, so the driver alternates the two HWRTData of the render target | every pixel of every frame: a per-frame colour, or with `--iters` a per-pixel integer LCG |
| `pre-ta` | geometry-heavy frames: layers of tiny tiled triangles, 100 K by default | every pixel equals the last layer's colour for its cell |
| `load-store-none` | attachments with `STORE_OP_NONE` (1.3) and `LOAD_OP_NONE` (1.4), or `VK_KHR/EXT_load_store_op_none`: bound but never written, their uploaded pattern must survive | every pixel of both attachments |
| `local-read` | dynamic rendering local read (1.4 or `VK_KHR_dynamic_rendering_local_read`): one rendering, a draw, a by-region barrier, then the attachment read as an input attachment | both attachments, every pixel |
| `vertex-ext` | 8-bit indices and instance-rate divisors including 0 (1.4, or `index_type_uint8` / `vertex_attribute_divisor` extensions) | every pixel |
| `sync2` | `vkQueueSubmit2` with semaphores and `vkCmdPipelineBarrier2` (1.3 or `VK_KHR_synchronization2`) | every word, in the order both barriers impose |
| `submit-flood` | 1500 dependent dispatches submitted without waiting (`--frames`), among renders and copies: the command rings wrap and fill up | every word; a lost, repeated or reordered submission changes them |
| `timestamp-load` | timestamps around compute, fragment, geometry and transfer work: alone, next to a busy device, and after an idle time (`--idle-ms`, 700) | in order; never longer than the CPU measured; the clock keeps running while idle |
| `pre-cdm` | compute dispatches (local size 64) | every word equals `lcg(id ^ seed, iters)` |
| `xfer` | 3D-pipe transfers on a 137×91 (NPOT) and a 256×256 image: upload, copy with offsets onto a cleared image, mirrored 1:1 blit, 4× MSAA clear + resolve | every byte |
| `bigpb` | parameter-buffer out-of-memory: millions of triangles (4 M by default) into 1024×1024 + `D32_SFLOAT` (stored), so free-list grows and partial renders happen | every pixel equals the **first** layer's colour (later layers are farther away), so a partial render that loses depth or colour fails |
| `bigpb-layers` | `bigpb` in a 4-layer colour + `D32` array: the grid on layer 0, a clear of its own colour on layers 1-3, so with render-target arrays the partial renders must keep every layer | layer 0 as `bigpb`, layers 1-3 every pixel |
| `partial-render` | partial renders in every kind of target: cleared, loaded, 4× MSAA with resolve, the same loaded, up to 8 attachments, 2 multiview views; stencil and an occlusion query across them. A probe first raises the triangle count (from `--tris`, 4 M; at most 24 M) until vertices of the last draw see what fragments of the first one wrote, which on a tile-based GPU means a partial render | every pixel of every attachment and view: lost colour, depth or stencil each give wrong pixels; the exact sample count. The report says `NO partial render seen` when the probe never saw one |
| `input-attach` | one render pass with two subpasses (two HWRTData). Subpass 0: clear and a depth-tested rectangle. Subpass 1: reads colour + `D32` depth as input attachments | both colour attachments, every pixel |
| `rta` | a 6-layer colour + `D32` render target (render-target arrays): the render pass clear, a draw without `gl_Layer` (layer 0 only), per-layer colour and depth `vkCmdClearAttachments`, one clear rect over layers 2-4, and, with `VK_EXT_shader_viewport_index_layer`, one `gl_Layer` draw per layer; then a `LOAD` pass that clears only layers 1 and 5, per-layer stencil (D24S8/D32S8), a 3D image viewed as a 6-layer 2D array (Vulkan 1.1), and a 6-view multiview draw (one colour per layer, on a fresh device) | every pixel, depth texel and stencil value of every layer; untouched layers keep their contents |
| `texture` | texture unit: a 37×23 (NPOT) texture with REPEAT, MIRRORED_REPEAT, CLAMP_TO_EDGE, CLAMP_TO_BORDER (white, transparent), LINEAR halfway between texels, and 6 mip levels | every texel or border colour; the linear case allows ±1 |
| `zs-load` | depth + stencil (D24S8 or D32S8, else depth only) stored by one render pass and loaded by the next two | the depth test and the stencil test of the later passes select the expected halves |
| `msaa` | 2×/4×/8× rendering resolved by a resolve attachment + depth resolve; a 4× triangle edge along the diagonal; the 4× sample positions measured with `gl_SamplePosition` | full pixels exact; 4× diagonal pixels equal the mix of the samples inside ±1; measured positions equal the standard ones when the device says so |
| `mrt` | up to 8 colour attachments written by one subpass | every pixel of every attachment |
| `sizes` | render targets of 1×1, 7×5, 33×17, 97×61, 256×1, 1×256, 1000×3, 1920×1080, 4096×4096, plus a partial `renderArea` with LOAD | a unique per-pixel value everywhere; pixels outside the render area keep their colour |
| `render-cread` | the `sizes` render (1×1 to 256×256, `-s` for one size) read back by a compute shader (`imageLoad`) instead of `vkCmdCopyImageToBuffer`, so no transfer (TQ) job runs | every pixel; separates a wrong render from a wrong transfer read-back |
| `vertex` | vertex and index buffers (16- and 32-bit indices, `firstIndex`, `vertexOffset`, `firstInstance`), instancing, point and line lists | every pixel |
| `indirect` | `vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`, multi-draw indirect (when supported), `vkCmdDispatchIndirect` | the drawn cells; the dispatched words, with a sentinel after them |
| `queries` | occlusion queries (exact with `occlusionQueryPrecise`), read on the host and copied by the GPU; timestamps | 960 / 0 / 0 samples; increasing timestamps |
| `formats` | R5G6B5, B8G8R8A8, R8G8B8A8_SRGB, R16G16B16A16_SFLOAT, R32_UINT targets; additive blending; `discard` | the raw bytes of every pixel (sRGB ±1) |
| `secondary` | secondary command buffers (`VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS`) and partial-rect `vkCmdClearAttachments` between draws | every pixel |
| `multiview` | `VK_KHR_multiview` (core 1.1): one draw into 2 layers with `gl_ViewIndex` | every pixel of both views |
| `raster` | viewport offset + negative height, triangle strip + primitive restart, fan, line strip, depth bias/clamp/bounds, wide lines, large points, 4× sample mask, sample shading + alpha-to-coverage, no-attachment pass, dynamic rendering | every pixel and atomic fragment count |
| `resources` | UBO, dynamic SSBO offset, `r32ui` storage image, uniform/storage texel buffers, buffer + image atomics, shared memory + `barrier()`, fragment `imageLoad`/`imageStore`, push descriptors | every word, texel and sentinel |
| `compute-dims` | 3D `vkCmdDispatchBase` and largest 1D workgroup size (specialisation constant) with shared-memory reduction | every element of the 3D grid and every workgroup sum |
| `subgroups` | compute subgroup size, `subgroupElect`, `subgroupBallot`, `subgroupAdd` (when supported) | every invocation |
| `bda` | buffer device addresses (1.2, optional): 3 devices walk linked lists of their own, likely at the same GPU addresses; the largest workgroup up to 256 with a `barrier()` | every word; another device's memory gives other values |
| `overlap` | a render and a dispatch with no dependency between them (two queues when available): plain, fragment atomics, a workgroup barrier, 60 varying components | every pixel, word and workgroup sum; the exact number of atomic increments |
| `buffers` | `vkCmdFillBuffer`, `vkCmdUpdateBuffer`, `vkCmdCopyBuffer` (multiple regions, odd sizes/offsets, 1 B) | every byte |
| `ds-copy` | `vkCmdClearDepthStencilImage` and depth/stencil image ↔ buffer copies | every texel |
| `blit-mips` | scaled `VK_FILTER_LINEAR` blits (upscale/downscale) and 7-level mip-chain generation | every pixel (±1) |
| `image-copy` | 3D sub-volume, multi-layer 2D array, and format-compatible (`R32_UINT` → `RGBA8`) copies | every texel |
| `xfer-async` | 1024×1024 copies queued next to compute, fragment and geometry work, on the transfer-only queue family when there is one (then also a rendered image handed over to it), else on the second or only queue; the report says which | every word and pixel |
| `xfer-msaa` | multisampled renders followed by `xfer` and `sizes` on the same device, then `xfer` next to a second device that always renders multisampled | every byte of the transfers; one that keeps the sample positions of the render reads the wrong texels |
| `xfer-crowd` | **not in `all`**. 12 devices, one thread each, with renders and transfers all the time: more address spaces than MMU slots | every pixel and byte; names the device and the round that failed |
| `texture2` | cube map + cube array, 3D, 2D array, shadow compare, `textureGather`, integer/float `texelFetch`, unnormalized coords, ETC2, ASTC 4×4, anisotropic sampler (when supported) | every probe |
| `sync` | binary semaphores (multi-queue when available), timeline semaphores, host/GPU events, 500 small fence-synced submits, external `sync_file` fence export/import | every word |
| `memory` | large device-local allocation (up to 64 MiB), 256 small allocations, 200 map/unmap cycles | every checked word |
| `sparse` | sparse buffer binding and residency (`vkQueueBindSparse`) when supported | every word of the bound sparse page |
| `mmu-busy` | **not in `all`**. buffers mapped, used and unmapped, and sparse pages moved (when supported), while a long dispatch and a long render run in the same address space: MMU cache maintenance during jobs | the long jobs' output and every buffer used |
| `mmu-xfer` | **not in `all`**. submissions of 108 copies to and from every level and layer of an image, while buffers are mapped and unmapped in the same address space; with sparse images, the memory of every block is bound again between two submissions: MMU cache maintenance during short transfer jobs | every texel of every level and layer |
| `robust` | `robustBufferAccess`: out-of-bounds read returns 0 or in-bounds data, out-of-bounds write discarded, no fault | all 16 words |
| `second-same` | the **second render on a device**, one change at a time (group `second`): two renders into the same framebuffer, a new command buffer each | every pixel of both renders |
| `second-resubmit` | one command buffer (a transfer clearing the image to magenta, then the render) submitted twice | the same |
| `second-newfb` | the second render into a new image and framebuffer | the same |
| `second-newall` | the second render with a new render pass, pipeline and framebuffer (the `indirect` pattern) | the same |
| `second-compute` | render, compute dispatch, render into the same framebuffer | the same, and every word of the dispatch |
| `second-xfer` | render, transfer (buffer fill + image clear), render | the same, and every word of the fill |
| `second-split` | the second render's read-back copy in a later submission, after the render's fence | every pixel of both renders |
| `second-barrier` | the read-back copy also ordered by an explicit `vkCmdPipelineBarrier` | every pixel of both renders |
| `suspend-after` | compute and sync work, then the GPU must runtime-suspend (sysfs `runtime_status`), then a render; skipped without runtime PM | suspended within the autosuspend delay + 3 s; every pixel |
| `idle-resume` | render, wait past runtime-PM autosuspend delay (`--idle-ms` or sysfs + 500 ms), render again on the same device | every pixel of both renders |
| `late-signal` | renders whose colour output waits for a timeline semaphore (1.2) that the host signals after 700 ms (`--idle-ms`): the GPU may power off between the geometry and its fragments, if the driver submits the geometry early | every pixel; the fence must not signal before the semaphore |
| `stress` | four threads with a device each, running `multiframe`, `pre-ta`, `pre-cdm` and `xfer` at the same time | the four tests' own checks |
| `soak` | one device running `multiframe` ×120, `pre-cdm` ×120, `pre-ta` ×20, `xfer` ×10 | the same |
| `churn` | 20 devices created and destroyed, each with 2 frames and a dispatch | the same |
| `ctx-switch` | two devices (two firmware contexts) per round: A renders, B renders or runs a dispatch, both queued before either is waited for | every pixel and word of every round |
| `contexts` | 10 devices, each with compute, fragment, geometry and transfer jobs queued at once: more address spaces than MMU slots | every pixel and word; a job in the wrong address space gives another device's values |
| `contexts-many` | **not in `all`**. the same with 20 devices and every queue of each: 80 firmware contexts or more (`--timeout`, 20 s) | the same; names the device whose job never ended |
| `prio-mix` | 6 devices of LOW, MEDIUM and HIGH global priority (when allowed), with every kind of work queued at once | every pixel and word |
| `pb-contexts` | 5 devices running `bigpb` at once (`--tris`, 6 M): several parameter buffers growing together, next to a device with long fragment jobs | `bigpb`'s and `multiframe`'s checks |
| `kill-busy` | **not in `all`**. 8 processes killed while their 12 long jobs run or wait: contexts removed with work in them | another device's jobs after each; reports how many died before their work ended |
| `hwr-lockup` | **not in `all`**. A compute shader that spins forever. The submission must end in `VK_ERROR_DEVICE_LOST` (watchdog recovery); then `multiframe` and `pre-cdm` must pass on new devices, without reloading the driver | device lost, then the two tests |
| `hwr-fault` | **not in `all`**. A compute shader that writes and reads 1 GiB beyond its storage buffer: an MMU page fault. Then the same recovery checks as `hwr-lockup` | device lost, then the two tests |
| `hwr-frag` | **not in `all`**. A fragment shader that spins forever. Must end in `VK_ERROR_DEVICE_LOST`, then `multiframe` and `pre-cdm` must pass on new devices | device lost, then the two tests |
| `hwr-3d-fault` | **not in `all`**. A fragment shader that writes and reads far beyond its SSBO: a 3D-pipe MMU page fault. Then the same recovery checks | device lost, then the two tests |
| `hwr-cs-fault` | **not in `all`**. a compute shader reaches 1 GiB past its buffer, while a neighbour device works in a loop and another is idle | device lost for the guilty one only; at most one neighbour round wrong per failure, then right ones; the idle device and new ones work |
| `hwr-fs-fault` | **not in `all`**. the same with a fragment shader, after 200 K triangles in the render | the same |
| `hwr-geom-fault` | **not in `all`**. the same with a vertex shader, after 200 K triangles: a fault in the geometry phase, with parameter-buffer pages in use | the same |
| `hwr-xfer-fault` | **not in `all`**. the same with a buffer copy whose source is out of range (invalid usage, on purpose) | the same |
| `hwr-geom-lockup` | **not in `all`**. the same with a vertex shader that never ends | the same |
| `hwr-repeat` | **not in `all`**. the four page faults in turn, twice, in one process | the same after each failure |
| `prio-3d`, `prio-ta`, `prio-cdm` | **not in `all`**. A long job calibrated to about 1.5 s on a LOW-priority device, while 10 short probes run on a HIGH-priority device | every output. It reports whether the probes were delayed; with `--require-preempt`, a delay is a failure |
| `bench-latency` | **not in `all`**. submission to fence of one tiny dispatch, render or copy | time depends on: firmware: starting and ending a job |
| `bench-throughput` | **not in `all`**. time per tiny job with 250 to 500 of them queued | time depends on: firmware: the command rings and the next kick |
| `bench-contexts` | **not in `all`**. time per tiny dispatch, alternating between 1, 2, 4, 7, 8 and 16 devices | time depends on: firmware: context switches and MMU slot recycling |
| `bench-preempt` | **not in `all`**. a HIGH-priority job, alone and behind a long LOW-priority one; the detail says when priorities were not available | time depends on: firmware, when context switching is enabled; else the long job |
| `bench-recovery` | **not in `all`**. group `hwr`, **disruptive**. From a page fault to `VK_ERROR_DEVICE_LOST`, then to the end of another device's job | time depends on: firmware reset, and the kernel |
| `bench-wakeup` | **not in `all`**. a tiny job on a GPU that runtime PM powered off (`--idle-ms` measures without confirming the power-off) | time depends on: firmware boot, and the kernel |
| `bench-partial` | **not in `all`**. time per million triangles with half and all of the count that gives a partial render; skipped when there is none, and on GPUs that are not tile-based | time depends on: hardware, and the firmware in the partial render |
| `bench-hw` | **not in `all`**. long compute, fragment, geometry and copy jobs of a fixed size | time depends on: hardware and its clock: the control for the others |

All geometry is generated from `gl_VertexIndex`, with no vertex buffers. Cell edges fall on
pixel edges, so every expected colour is exact.

The shaders' integer LCG (`--iters`) is checked with its closed form: the n-fold
composition of the affine map, computed by squaring. Even jobs of hundreds of millions of
iterations are checked exactly.

**Do not run the `hwr-*` tests on a desktop GPU that drives your display**: the screen can
freeze until the driver recovers.

## Clean-room note

This program is written only from the public Vulkan API and the published clean-room
specification (`docsClean`, `board-testing-oracle.md` section 4). Contributions must follow
the same rule. Do not contribute if you have seen the vendor's driver (DDK) or firmware
sources, binaries or disassembly.

## Licence

GPL-3.0-or-later; see `LICENSE`.
