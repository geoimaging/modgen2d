DiscretizedInterfaces2D
=======================

Surface depths and the vertical datum
--------------------------------------

Depth increases downward from the model's vertical datum. A negative
surface depth places that part of the surface above the datum and above
the grid. Rough interface generators can produce signed depths as they
build topography. Locking accepts finite signed depths and preserves the
datum unless zero adjustment was requested. It emits an advisory when
locking a generated surface without zero adjustment. When
``generate_surface=False``, the surface column is a flat zero placeholder.

Use ``adjust_top_of_surface_interface_to_zero()`` to shift every interface
by the same amount and place the shallowest surface point at zero. The
default generation pipeline does this when ``adjust_surface_top_to_zero``
is true. ``check_if_surface_is_okay()`` is an optional check for workflows
that require the surface to lie at or below the datum, within a tolerance of
``1e-10`` in the domain's physical length units.

.. currentmodule:: modgen2d.interface._main

.. autoclass:: DiscretizedInterfaces2D
   :members:
   :inherited-members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: modgen2d.interface._read_only.DiscretizedInterfaces2DReadOnly
