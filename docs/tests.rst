.. SPDX-License-Identifier: GPL-3.0-or-later
.. Copyright (C) 2026 Thalles Campagnani

=====
Tests
=====

Every test computes its expected values on the CPU and compares the whole
output. Most geometry comes from ``gl_VertexIndex``, and cell edges fall on
pixel edges, so expected colours are exact. Filtering, sRGB and multisample
averages allow ±1. The shaders' integer LCG (``--iters``) is checked with its
closed form, so jobs of millions of iterations are still checked exactly.

A test, or the part of a test, that the device cannot run (a missing feature,
format, extension or Vulkan version) reports ``SKIP``. :doc:`versions` lists
the tests by the Vulkan version they need.

Render
======

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``multiframe``
     - geometry + fragment over several frames on one device and framebuffer, so the driver alternates the two HWRTData of the render target
     - every pixel of every frame: a per-frame colour, or with ``--iters`` a per-pixel integer LCG
   * - ``pre-ta``
     - geometry-heavy frames: layers of tiny tiled triangles, 100 K by default
     - every pixel equals the last layer's colour for its cell
   * - ``bigpb``
     - parameter-buffer out-of-memory: millions of triangles (4 M by default) into 1024×1024 + ``D32_SFLOAT`` (stored), so free-list grows and partial renders happen
     - every pixel equals the **first** layer's colour (later layers are farther away), so a partial render that loses depth or colour fails
   * - ``bigpb-layers``
     - ``bigpb`` in a 4-layer colour + ``D32`` array: the grid on layer 0, a clear of its own colour on layers 1-3; with render-target arrays the partial renders must keep every layer
     - layer 0 as ``bigpb``; layers 1-3 every pixel
   * - ``partial-render``
     - partial renders in every kind of target: cleared, loaded, 4× MSAA with resolve, the same loaded, up to 8 attachments, 2 multiview views; stencil and an occlusion query across them. A probe first raises the triangle count (from ``--tris``, 4 M; at most 24 M) until vertices of the last draw see what fragments of the first one wrote, which on a tile-based GPU means a partial render
     - every pixel of every attachment and view: lost colour, depth or stencil each give wrong pixels; the exact sample count. The report says ``NO partial render seen`` when the probe never saw one
   * - ``input-attach``
     - one render pass with two subpasses (two HWRTData). Subpass 0: clear and a depth-tested rectangle. Subpass 1: reads colour + ``D32`` depth as input attachments
     - both colour attachments, every pixel
   * - ``rta``
     - a 6-layer colour + ``D32`` render target (render-target arrays; on PowerVR with firmware 1.1, one render for all layers): the render pass clear, a draw without ``gl_Layer`` (layer 0 only), per-layer colour and depth ``vkCmdClearAttachments``, one clear rect over layers 2-4, and, with ``VK_EXT_shader_viewport_index_layer``, one ``gl_Layer`` draw per layer; then a ``LOAD`` pass that clears only layers 1 and 5 (the firmware renders only the touched layers), per-layer stencil (D24S8/D32S8), a 3D image viewed as a 6-layer 2D array (Vulkan 1.1, PBE z slice), and a 6-view multiview draw that gives every layer geometry of its own colour (on a fresh device; stands in for ``gl_Layer``)
     - every pixel, depth texel and stencil value of every layer; untouched layers keep their contents
   * - ``zs-load``
     - depth + stencil (D24S8 or D32S8, else depth only) stored by one render pass and loaded by the next two
     - the depth test and the stencil test of the later passes select the expected halves
   * - ``msaa``
     - 2×/4×/8× rendering resolved by a resolve attachment + depth resolve; a 4× triangle edge along the diagonal
     - full pixels exact; 4× diagonal pixels equal the average ±1; resolved depth exact
   * - ``mrt``
     - up to 8 colour attachments written by one subpass
     - every pixel of every attachment
   * - ``sizes``
     - render targets of 1×1, 7×5, 33×17, 97×61, 256×1, 1×256, 1000×3, 1920×1080, 4096×4096, plus a partial ``renderArea`` with LOAD
     - a unique per-pixel value everywhere; pixels outside the render area keep their colour
   * - ``render-cread``
     - the ``sizes`` render (1×1 to 256×256, ``-s`` for one size) read back by a compute shader (``imageLoad`` into a storage buffer) instead of ``vkCmdCopyImageToBuffer``, so no transfer (TQ) job runs
     - every pixel; when ``sizes`` fails and this passes, the render is right and the transfer read-back is wrong
   * - ``vertex``
     - vertex and index buffers (16- and 32-bit indices, ``firstIndex``, ``vertexOffset``, ``firstInstance``), instancing, point and line lists
     - every pixel
   * - ``indirect``
     - ``vkCmdDrawIndirect``, ``vkCmdDrawIndexedIndirect``, multi-draw indirect (when supported), ``vkCmdDispatchIndirect``
     - the drawn cells; the dispatched words, with a sentinel after them
   * - ``queries``
     - occlusion queries (exact with ``occlusionQueryPrecise``), read on the host and copied by the GPU; timestamps only when the queue family has ``timestampValidBits``
     - 960 / 0 / 0 samples; increasing timestamps
   * - ``formats``
     - R5G6B5, B8G8R8A8, R8G8B8A8_SRGB, R16G16B16A16_SFLOAT, R32_UINT targets; additive blending; ``discard``
     - the raw bytes of every pixel (sRGB ±1)
   * - ``secondary``
     - secondary command buffers (``VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS``) and partial-rect ``vkCmdClearAttachments`` between draws
     - every pixel
   * - ``multiview``
     - ``VK_KHR_multiview`` (core 1.1): one draw into 2 layers with ``gl_ViewIndex``
     - every pixel of both views
   * - ``raster``
     - viewport offset + negative height, triangle strip + primitive restart, fan, line strip, depth bias/clamp/bounds, wide lines, large points, 4× sample mask, sample shading + alpha-to-coverage, no-attachment pass, dynamic rendering
     - every pixel and atomic fragment count
   * - ``load-store-none``
     - attachments with ``STORE_OP_NONE`` (1.3) and ``LOAD_OP_NONE`` (1.4), or ``VK_KHR/EXT_load_store_op_none``: bound but never written, their uploaded pattern must survive
     - every pixel of both attachments
   * - ``local-read``
     - dynamic rendering local read (1.4 or ``VK_KHR_dynamic_rendering_local_read``): one rendering, a draw, a by-region barrier, then the attachment read as an input attachment
     - both attachments, every pixel
   * - ``vertex-ext``
     - 8-bit indices and instance-rate divisors including 0 (1.4, or ``index_type_uint8`` / ``vertex_attribute_divisor`` extensions)
     - every pixel

Second render (group ``second``)
================================

The same two renders on a fresh device (a full-screen triangle of a solid
colour into 64x64 RGBA8), with one change before the second. The first render
must pass; which second renders fail shows which change the stack mishandles.

Unlike every other test, these read the image back relying only on the render
pass's dependency to ``VK_SUBPASS_EXTERNAL`` (``second-barrier`` and
``second-split`` excepted). Mesa ``pvr`` ignores that dependency, so on it the
copy races the render and the first six fail; ``second-barrier`` and
``second-split`` pass. They are the detectors of that driver bug.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Change before the second render
     - Checked
   * - ``second-same``
     - none: the same framebuffer, a new command buffer
     - every pixel of both renders
   * - ``second-resubmit``
     - none: the same command buffer submitted again; it clears the image to magenta with a transfer first, so a render that writes nothing shows
     - the same
   * - ``second-newfb``
     - a new image and framebuffer (same render pass and pipeline)
     - the same
   * - ``second-newall``
     - a new render pass, pipeline layout, pipeline, image and framebuffer
     - the same
   * - ``second-compute``
     - a compute dispatch
     - the same, and every word of the dispatch
   * - ``second-xfer``
     - a transfer: buffer fill and image clear
     - the same, and every word of the fill
   * - ``second-split``
     - none, but the second render's read-back copy is a later submission, sent after the render's fence
     - every pixel of both renders
   * - ``second-barrier``
     - none, but the read-back copy is also ordered by an explicit ``vkCmdPipelineBarrier``
     - every pixel of both renders

Compute
=======

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``pre-cdm``
     - compute dispatches (local size 64)
     - every word equals ``lcg(id ^ seed, iters)``
   * - ``resources``
     - UBO, dynamic SSBO offset, ``r32ui`` storage image, uniform/storage texel buffers, buffer + image atomics, shared memory + ``barrier()``, fragment ``imageLoad``/``imageStore``, push descriptors
     - every word, texel and sentinel
   * - ``compute-dims``
     - 3D ``vkCmdDispatchBase`` and largest 1D workgroup size (specialisation constant) with shared-memory reduction
     - every element of the 3D grid and every workgroup sum
   * - ``subgroups``
     - compute subgroup size, ``subgroupElect``, ``subgroupBallot``, ``subgroupAdd`` (when supported)
     - every invocation
   * - ``bda``
     - buffer device addresses (1.2, optional): 3 devices walk linked lists of their own, likely at the same GPU addresses; the largest workgroup up to 256 with a ``barrier()``
     - every word; another device's memory gives other values
   * - ``overlap``
     - a render and a dispatch with no dependency between them (two queues when available): plain, fragment atomics, a workgroup barrier, 60 varying components
     - every pixel, word and workgroup sum; the exact number of atomic increments
   * - ``alone``
     - a dispatch with a workgroup barrier next to one render and between 8 of them, with no dependency: drivers may ask the firmware to run it alone, and Mesa ``pvr`` does. Without a barrier, as the control
     - fragments of the renders are counted when the dispatch starts and when it ends: the same number if it ran alone. Only the ``pvr`` driver fails on a difference

Transfer
========

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``xfer``
     - 3D-pipe transfers on a 137×91 (NPOT) and a 256×256 image: upload, copy with offsets onto a cleared image, mirrored 1:1 blit, 4× MSAA clear + resolve
     - every byte
   * - ``buffers``
     - ``vkCmdFillBuffer``, ``vkCmdUpdateBuffer``, ``vkCmdCopyBuffer`` (multiple regions, odd sizes/offsets, 1 B)
     - every byte
   * - ``ds-copy``
     - ``vkCmdClearDepthStencilImage`` and depth/stencil image ↔ buffer copies
     - every texel
   * - ``blit-mips``
     - scaled ``VK_FILTER_LINEAR`` blits (upscale/downscale) and 7-level mip-chain generation
     - every pixel (±1)
   * - ``image-copy``
     - 3D sub-volume, multi-layer 2D array, and format-compatible (``R32_UINT`` → ``RGBA8``) copies
     - every texel
   * - ``xfer-async``
     - 1024×1024 copies queued next to compute, fragment and geometry work, on the transfer-only queue family when there is one (then also a rendered image handed over to it), else on the second or only queue; the report says which
     - every word and pixel
   * - ``xfer-msaa``
     - multisampled renders followed by ``xfer`` and ``sizes`` on the same device, then ``xfer`` next to a second device that always renders multisampled
     - every byte of the transfers; one that keeps the sample positions of the render reads the wrong texels
   * - ``xfer-crowd``
     - **not in ``all``**. 12 devices, one thread each, with renders and transfers all the time: more address spaces than MMU slots
     - every pixel and byte; names the device and the round that failed

Textures
========

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``texture``
     - texture unit: a 37×23 (NPOT) texture with REPEAT, MIRRORED_REPEAT, CLAMP_TO_EDGE, CLAMP_TO_BORDER (white, transparent), LINEAR halfway between texels, and 6 mip levels
     - every texel or border colour; the linear case allows ±1
   * - ``texture2``
     - cube map + cube array, 3D, 2D array, shadow compare, ``textureGather``, integer/float ``texelFetch``, unnormalized coords, ETC2, ASTC 4×4, anisotropic sampler (when supported)
     - every probe

Synchronisation
===============

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``sync``
     - binary semaphores (multi-queue when available), timeline semaphores, host/GPU events, 500 small fence-synced submits, external ``sync_file`` fence export/import
     - every word
   * - ``sync2``
     - ``vkQueueSubmit2`` with semaphores and ``vkCmdPipelineBarrier2`` (1.3 or ``VK_KHR_synchronization2``)
     - every word, in the order both barriers impose
   * - ``submit-flood``
     - 1500 dependent dispatches submitted without waiting (``--frames``), among renders and copies: the command rings wrap and fill up
     - every word; a lost, repeated or reordered submission changes them
   * - ``timestamp-load``
     - timestamps around compute, fragment, geometry and transfer work: alone, next to a busy device, and after an idle time (``--idle-ms``, 700)
     - in order; never longer than the CPU measured; the clock keeps running while idle

Memory
======

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``memory``
     - large device-local allocation (up to 64 MiB), 256 small allocations, 200 map/unmap cycles
     - every checked word
   * - ``sparse``
     - sparse buffer binding and residency (``vkQueueBindSparse``) when supported
     - every word of the bound sparse page
   * - ``mmu-busy``
     - **not in ``all``**. buffers mapped, used and unmapped, and sparse pages moved (when supported), while a long dispatch and a long render run in the same address space: MMU cache maintenance during jobs
     - the long jobs' output and every buffer used
   * - ``mmu-xfer``
     - **not in ``all``**. submissions of 108 copies to and from every level and layer of an image, while buffers are mapped and unmapped in the same address space; with sparse images, the memory of every block is bound again between two submissions: MMU cache maintenance during short transfer jobs
     - every texel of every level and layer

Robustness
==========

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``robust``
     - ``robustBufferAccess``: out-of-bounds read returns 0 or in-bounds data, out-of-bounds write discarded, no fault
     - all 16 words
   * - ``robust2``
     - ``robustBufferAccess2``: a buffer bound in the middle of a vector, read and written inside, across and after its end; skipped without the feature
     - what is bound has its value, the rest reads exactly zero and is not written

Power
=====

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``suspend-after``
     - compute and sync work, then the GPU must runtime-suspend (sysfs ``runtime_status``), then a render; skipped without runtime PM (``control`` = ``auto``)
     - suspended within the autosuspend delay + 3 s; every pixel of the render
   * - ``idle-resume``
     - render, wait past runtime-PM autosuspend delay (``--idle-ms`` or sysfs + 500 ms), render again on the same device
     - every pixel of both renders
   * - ``late-signal``
     - renders whose colour output waits for a timeline semaphore (1.2) that the host signals after 700 ms (``--idle-ms``): the GPU may power off between the geometry and its fragments, if the driver submits the geometry early
     - every pixel; the fence must not signal before the semaphore

Stress
======

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``stress``
     - four threads with a device each, running ``multiframe``, ``pre-ta``, ``pre-cdm`` and ``xfer`` at the same time
     - the four tests' own checks
   * - ``soak``
     - one device running ``multiframe`` ×120, ``pre-cdm`` ×120, ``pre-ta`` ×20, ``xfer`` ×10
     - the same
   * - ``churn``
     - 20 devices created and destroyed, each with 2 frames and a dispatch
     - the same
   * - ``ctx-switch``
     - two devices (two firmware contexts); per round A renders and B renders or runs a dispatch, both queued before either is waited for
     - every pixel and word of every round
   * - ``contexts``
     - 10 devices, each with compute, fragment, geometry and transfer jobs queued at once: more address spaces than MMU slots
     - every pixel and word; a job in the wrong address space gives another device's values
   * - ``contexts-many``
     - **not in ``all``**. the same with 20 devices and every queue of each: 80 firmware contexts or more (``--timeout``, 20 s)
     - the same; names the device whose job never ended
   * - ``prio-mix``
     - 6 devices of LOW, MEDIUM and HIGH global priority (when allowed), with every kind of work queued at once
     - every pixel and word
   * - ``pb-contexts``
     - 5 devices running ``bigpb`` at once (``--tris``, 6 M): several parameter buffers growing together, next to a device with long fragment jobs
     - ``bigpb``'s and ``multiframe``'s checks
   * - ``kill-busy``
     - **not in ``all``**. 8 processes killed while their 12 long jobs run or wait: contexts removed with work in them
     - another device's jobs after each; reports how many died before their work ended

Hardware recovery (not in all)
==============================

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``hwr-lockup``
     - **not in ``all``**. A compute shader that spins forever. The submission must end in ``VK_ERROR_DEVICE_LOST`` (watchdog recovery); then ``multiframe`` and ``pre-cdm`` must pass on new devices, without reloading the driver
     - device lost, then the two tests
   * - ``hwr-fault``
     - **not in ``all``**. A compute shader that writes and reads 1 GiB beyond its storage buffer: an MMU page fault. Then the same recovery checks as ``hwr-lockup``
     - device lost, then the two tests
   * - ``hwr-frag``
     - **not in ``all``**. A fragment shader that spins forever. Must end in ``VK_ERROR_DEVICE_LOST``, then ``multiframe`` and ``pre-cdm`` must pass on new devices
     - device lost, then the two tests
   * - ``hwr-3d-fault``
     - **not in ``all``**. A fragment shader that writes and reads far beyond its SSBO: a 3D-pipe MMU page fault. Then the same recovery checks
     - device lost, then the two tests
   * - ``hwr-cs-fault``
     - **not in ``all``**. a compute shader reaches 1 GiB past its buffer, while a neighbour device works in a loop and another is idle
     - device lost for the guilty one; at most one neighbour round wrong, or reported as lost, per failure, then right ones; the idle device and new ones work
   * - ``hwr-fs-fault``
     - **not in ``all``**. the same with a fragment shader, after 200 K triangles in the render
     - the same
   * - ``hwr-geom-fault``
     - **not in ``all``**. the same with a vertex shader, after 200 K triangles: a fault in the geometry phase, with parameter-buffer pages in use
     - the same
   * - ``hwr-xfer-fault``
     - **not in ``all``**. the same with a buffer copy whose source is out of range (invalid usage, on purpose)
     - the same
   * - ``hwr-geom-lockup``
     - **not in ``all``**. the same with a vertex shader that never ends
     - the same
   * - ``hwr-repeat``
     - **not in ``all``**. the four page faults in turn, twice, in one process
     - the same after each failure

Priority and preemption (not in all)
====================================

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Firmware paths
     - Checked
   * - ``prio-3d``, ``prio-ta``, ``prio-cdm``
     - **not in ``all``**. A long job calibrated to about 1.5 s on a LOW-priority device, while 10 short probes run on a HIGH-priority device
     - every output. It reports whether the probes were delayed; with ``--require-preempt``, a delay is a failure. Delayed: the worst probe waited for more than a quarter of the long job
   * - ``prio-cdm-shared``
     - **not in ``all``**. As ``prio-cdm``, but with thousands of short workgroups, shared memory, barriers and 128 bytes of push constants. A GPU that stores a dispatch between two workgroups must bring all of it back
     - every output: each workgroup adds to a buffer, so one that is lost, runs twice or reads wrong constants changes a sum. The delays as above
   * - ``prio-layers``
     - **not in ``all``**. As ``prio-3d``, but the long job is one render with 6 layers. It has to stop inside a layer and go on there
     - every pixel of every layer. The delays as above
   * - ``prio-ta-draws``
     - **not in ``all``**. As ``prio-ta``, but with the triangles in thousands of draws, for a GPU that only stops its geometry between two draws
     - every output. The delays as above

On the screen (not in all)
==========================

These two groups show a test card through a swapchain. They then ask the kernel which
buffer the display controller scans out, map it, and compare every pixel with the card
computed on the CPU. A frame has 2 s to appear.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - What it does
     - Checked
   * - ``present-swap``
     - group ``present``. A swapchain on the display itself (``VK_KHR_display``), with no window system. ``--size`` chooses the resolution
     - 1 frame in 8, and the last one
   * - ``present-heavy``
     - the same with frames slower than the refresh (``--iters``, 50)
     - every frame; with ``VK_KHR_present_wait``, the frame's fence must be signalled when the frame is shown
   * - ``present-modes``
     - up to 5 resolutions (``--frames``), first the widths that are not a multiple of 64
     - every frame
   * - ``present-formats``
     - every surface format that the test can read back, with every present mode
     - every frame
   * - ``wayland-full``
     - group ``desktop``. A full-screen Wayland window
     - 1 frame in 8, and that it covers the screen
   * - ``wayland-window``
     - a Wayland window that is not maximized (800×600, or ``--size``), resized halfway: the swapchain is made again
     - 1 frame in 8
   * - ``x11-full``
     - a full-screen X11 window, with or without a window manager
     - 1 frame in 8, and that it covers the screen
   * - ``x11-window``
     - as ``wayland-window``, on X11 with a window manager
     - 1 frame in 8, and that it is where the server says

They need root, to read the screen. ``present`` also needs the display for itself: stop
the desktop first. ``desktop`` runs in the session of ``WAYLAND_DISPLAY`` or ``DISPLAY``.
``tools/desktop.sh`` starts four environments in turn and runs in each the tests that
belong to it:

.. code-block:: sh

   sudo build/testGpuFwVulkan -k group:present
   sudo tools/desktop.sh                          # cage, labwc, xorg and openbox
   sudo tools/desktop.sh -e labwc -- -k -f 8      # one of them, with test options

Tolerances: none for 8-bit formats, 1 for 10-bit ones, 9 for RGB565, 1 more for sRGB, and
2 more for Wayland windows, which the compositor draws with a linear filter.

The buffer that the controller reads is checked, not the signal that it sends. A window
must not be covered by another one.

Benchmarks (not in all)
=======================

Times, ordered from what depends most on the firmware to what depends most on the
hardware. Run them with ``group:bench``; ``bench-recovery`` is in the group ``hwr``,
because it causes page faults. Every one works in this order:

#. **Integrity check.** One job of every kind on each device used, and the jobs to
   measure, run and compared with the expected output. Nothing is timed.
#. **Measurement**, only if that passed. The clock covers just the submission and
   the wait for its fence. Each sample is read back and checked with the clock
   stopped.
#. **The integrity check again.**

A wrong value at any point fails the test, and no time is reported.

The report has the minimum, the median and the 95th percentile (``metrics`` in
``--json``). All are times: lower is better. ``--frames`` sets the number of samples.

A time includes the driver and the kernel. To compare two firmwares, change only the
firmware: the same kernel, Mesa, GPU clock and test version, and nothing else running.
If ``bench-hw`` changes too, the clock changed and the other figures do not compare.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Test
     - Measured
     - Depends on
   * - ``bench-latency``
     - submission to fence of one tiny dispatch, render or copy
     - firmware: starting and ending a job
   * - ``bench-throughput``
     - time per tiny job with 250 to 500 of them queued
     - firmware: the command rings and the next kick
   * - ``bench-contexts``
     - time per tiny dispatch, alternating between 1, 2, 4, 7, 8 and 16 devices
     - firmware: context switches and MMU slot recycling
   * - ``bench-preempt``
     - a HIGH-priority job, alone and behind a long LOW-priority one; the detail says when priorities were not available
     - firmware, when context switching is enabled; else the long job
   * - ``bench-recovery``
     - group ``hwr``, **disruptive**. From a page fault to ``VK_ERROR_DEVICE_LOST``, then to the end of another device's job
     - firmware reset, and the kernel
   * - ``bench-wakeup``
     - a tiny job on a GPU that runtime PM powered off (``--idle-ms`` measures without confirming the power-off)
     - firmware boot, and the kernel
   * - ``bench-partial``
     - time per million triangles with half and all of the count that gives a partial render; skipped when there is none, and on GPUs that are not tile-based
     - hardware, and the firmware in the partial render
   * - ``bench-hw``
     - long compute, fragment, geometry and copy jobs of a fixed size
     - hardware and its clock: the control for the others
   * - ``bench-bandwidth``
     - 64 MiB written by a shader, read by a shader and copied by a transfer, and a 2048×2048 frame drawn from a texture of the same size. The detail line has them in GB/s (10\ :sup:`9` bytes)
     - memory, and what the GPU can ask of it
   * - ``bench-read``
     - 64 MiB read by a compute shader in 20 shapes: bytes in one step of the loop, arithmetic, order of the addresses, number of invocations, and 8 KiB that stay in the caches
     - what of a slow read is the shader's, and what the GPU's
   * - ``bench-memlat``
     - time per read when each read needs the value of the one before, in random 64-byte lines of 4 KiB to 64 MiB
     - caches, address translation and memory

``bench-bandwidth``, ``bench-read`` and ``bench-memlat`` repeat their job inside one submission until it
lasts about 100 ms. Every word is checked, and every repetition leaves a trace of its
own, so a lost one fails the test instead of looking fast.

* The copy and the texture count the bytes read and the bytes written.
* A figure below what the memory can give may be the limit of the GPU. Run the test at two
  GPU clocks and at two memory rates: what the figure follows is the limit.
* The shape of the shader counts too. The read of ``bench-bandwidth`` is the one that was
  fastest on a BXE-2-32 (*128 invocations, all in turns*). On another GPU, see with
  ``bench-read`` how far it is from the best one. Compare a GPU
  only with itself, or with the same shape on another.
* The latency includes address translation and the loop of the shader. Use it to compare
  two memory settings, not as the latency of the memory alone. The sizes at which it
  rises are those of the caches.
* The buffers are host-visible. On a GPU with its own memory they can be outside of it.
