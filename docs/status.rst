.. SPDX-License-Identifier: GPL-3.0-or-later
.. Copyright (C) 2026 Thalles Campagnani

=================
Status and limits
=================

State on 2026-11-27:

* 88 tests since version 0.4 (2026-12-24): 62 in ``all``, 8 ``bench-*``, 10 ``hwr-*``,
  ``prio-3d``/``-ta``/``-cdm``, ``mmu-busy``, ``mmu-xfer``, ``contexts-many``,
  ``kill-busy`` and ``xfer-crowd``. On the
  BXM-4-64 board the 61 tests that ``all`` had before ``xfer-msaa`` pass; ``xfer-msaa`` and
  ``xfer-crowd`` have only run on an Intel UHD 620. Of the 20 tests added before them, on an
  Intel UHD 620 and on llvmpipe (Mesa 25.0.7) the 14 that are not ``hwr-*``
  pass (``mmu-xfer`` only on llvmpipe), and the 6 ``hwr-*`` ones were only run
  with a simulated device loss;
* ``hwr-fault`` and ``hwr-3d-fault`` reach 1 GiB past their buffer since
  2026-12-24. The offset before, close to 4 GiB, could wrap to a valid address
  and raise no fault. They have not run with the new one;
* ``bench-*``: run only on the same two GPUs; ``bench-recovery`` only with a
  simulated device loss, and ``bench-wakeup`` only with ``--idle-ms``;
* the figures below are of version 0.3 and earlier, with 50 tests in ``all``;
* on a desktop GPU (NVIDIA GTX 1060), 49 of the 50 tests of ``all`` pass and
  ``suspend-after`` is skipped (no runtime PM); the earlier 39 pass at every
  ``--api`` from 1.1 to 1.4, and 34 (5 skipped) at 1.0 (:doc:`versions`);
* only Vulkan 1.0 is required: newer features are used when present;
* on the BXE-2-32 board, the failures point at firmware bugs, not at the
  harness. With the read-back barrier, the clean firmware passes 42 of 50; the
  6 failures are the ``second-*`` Mesa-bug detectors (firmware experiment
  E047).
  ``--baseline`` compares a run with the reference runs in ``baselines/``.

The work list is ``docs/steps.md`` in the repository.

Read-back barrier
=================

Every read-back copy (``cmd_copy_to_buffer``, ``cmd_copy_layer_to_buffer``) is
preceded by an explicit pipeline barrier (all writes -> transfer reads). The
render passes already declare a dependency to ``VK_SUBPASS_EXTERNAL`` for the
transfer, which is enough by the Vulkan spec, but Mesa ``pvr`` ignores external
subpass dependencies: without the barrier the copy raced the render, and most
render tests failed on the board with any firmware (firmware experiment E047).
The ``second-*`` tests keep the old behaviour to show the driver bug.

Known limits
============

* ``rta``: the ``gl_Layer`` draw needs
  ``VK_EXT_shader_viewport_index_layer``, which the current PowerVR driver
  lacks; there, the layered clears, the layer-0 draw, the depth and stencil
  layers, the 3D image and the 6-view multiview draw run.
  They are what exercises the firmware's layer loop: with firmware 1.1 the
  driver turns on ``gs_rta_support`` and sends all six layers as one render.
* ``indirect``: the multi-draw part needs ``multiDrawIndirect``.
* ``queries``: exact occlusion counts need ``occlusionQueryPrecise``;
  without it only zero / non-zero is checked.
* ``msaa``: the diagonal coverage uses the measured sample positions when the
  device has ``sampleRateShading`` and ``fragmentStoresAndAtomics``, else the
  standard table; with custom positions and no measurement it is skipped.
* ``hwr-*``: never run on a GPU that drives a display.
* ``xfer-async``: the hand-over between queue families only runs on a device
  with a transfer-only family; no development machine had one.
* ``late-signal``: whether the geometry reaches the GPU before the semaphore is
  signalled depends on the driver; the test cannot tell.
* Optional features (sparse binding, subgroups, ETC2/ASTC, push descriptors,
  dynamic rendering, ``sync_file``) are skipped where the device lacks them.
