.. SPDX-License-Identifier: GPL-3.0-or-later
.. Copyright (C) 2026 Thalles Campagnani

=================
Status and limits
=================

Version 0.4 has 90 tests: 63 in ``all``, and 27 that have to be asked for by name or
by group (:doc:`usage`).

Results
=======

The results of each GPU, with the versions of everything that took part, are kept with the firmware, in the
`acceptance tests of Imagination_Rogue
<https://github.com/NoBlobs/Imagination_Rogue/blob/main/docs/acceptance-tests/testgpufwvulkan.rst>`__.

To check the program itself without a GPU, run it with llvmpipe (software): 62 of the 63 tests of ``all`` pass, and
``suspend-after`` is skipped, because there is no runtime PM. ``docs/steps.md`` has the work list.

Recovery: whose job is lost
===========================

When the GPU is reset, the firmware discards the jobs that were running, and not only
the guilty one. A driver may report this to the innocent device as
``VK_ERROR_DEVICE_LOST``, and the patched Mesa does it. The tests with a neighbour
device (``hwr-cs-fault`` and the others of ``t_hwr_more.c``) therefore accept it at most
once per failure. The neighbour then makes a new device, and must go on without errors. The
report says how many losses were reported.

Read-back barrier
=================

Every read-back copy (``cmd_copy_to_buffer``, ``cmd_copy_layer_to_buffer``) is
preceded by an explicit pipeline barrier (all writes -> transfer reads). The
render passes already declare a dependency to ``VK_SUBPASS_EXTERNAL`` for the
transfer, which is enough by the Vulkan spec, but Mesa ``pvr`` ignored external
subpass dependencies: without the barrier the copy raced the render, and most
render tests failed on the board with any firmware.

The ``second-*`` tests rely on the dependency alone, to show that bug of the driver. They
pass with the patch ``01-subpass-external-deps`` of Imagination_Rogue.

Known limits
============

* ``rta``: the ``gl_Layer`` draw needs ``VK_EXT_shader_viewport_index_layer``. Without
  it, the layered clears, the layer-0 draw, the depth and stencil layers, the 3D image
  and the 6-view multiview draw still run.
* ``indirect``: the multi-draw part needs ``multiDrawIndirect``.
* ``queries``: exact occlusion counts need ``occlusionQueryPrecise``;
  without it only zero / non-zero is checked.
* ``msaa``: the diagonal coverage uses the measured sample positions when the
  device has ``sampleRateShading`` and ``fragmentStoresAndAtomics``, else the
  standard table; with custom positions and no measurement it is skipped.
* ``hwr-*``: never run on a GPU that drives a display.
* ``xfer-async``: the hand-over between queue families only runs on a device
  with a transfer-only family.
* ``late-signal``: whether the geometry reaches the GPU before the semaphore is
  signalled depends on the driver; the test cannot tell.
* Optional features (sparse binding, subgroups, ETC2/ASTC, push descriptors,
  dynamic rendering, ``sync_file``) are skipped where the device lacks them.
