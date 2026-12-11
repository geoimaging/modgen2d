Installation
============

ModGen2D requires Python 3.11 or later. Use Python 3.11 through 3.14 for
a wheel-based installation. On Windows with Python 3.15, ``h5py`` currently
requires a source build with HDF5 development libraries.

Obstruction placement raises an error with NumPy 2.4 and later because
those versions reject an implicit array-to-scalar conversion.

Install from PyPI
-----------------

Once ModGen2D v1.0.0 is published to PyPI, run the following command.

.. code-block:: bash

   python -m pip install modgen2d

Install from source
-------------------

To install the GitHub source, clone the repository and run pip from its
root directory.

.. code-block:: bash

   git clone https://github.com/geoimaging/modgen2d.git
   cd modgen2d
   python -m pip install .

The `repository README <https://github.com/geoimaging/modgen2d#quick-start>`_
has a runnable example and links to the three notebook workflows.
