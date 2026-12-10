Installation
============

tracketch runs on Linux (x86_64, glibc 2.27 or newer) and Windows (x64), with
Python 3.10 to 3.13.  It should run on macOS 12 or newer on Apple silicon as
well, but is not yet tested there.  On all three, its dependencies install from
prebuilt wheels, so no compiler is needed.

Install in a virtual environment.  On Linux and macOS:

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate
   pip install "tracketch[examples] @ git+https://github.com/jbrage/tracketch"

To work on the code, clone the repository and install it editable (``-e``), so
that the package runs from the checkout:

.. code-block:: bash

   git clone https://github.com/jbrage/tracketch
   cd tracketch
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[examples]"

On Debian and Ubuntu, ``venv`` needs the ``python3-venv`` package.  On macOS,
the ``python3`` that comes with the Xcode Command Line Tools is Python 3.9, too
old for tracketch: take Python from `python.org
<https://www.python.org/downloads/>`_ or Homebrew.

On Windows, in PowerShell:

.. code-block:: powershell

   py -3.13 -m venv .venv          # or any Python from 3.10 to 3.13
   .venv\Scripts\Activate.ps1
   pip install "tracketch[examples] @ git+https://github.com/jbrage/tracketch"

and, to work on the code, after ``git clone https://github.com/jbrage/tracketch``
and ``cd tracketch``, ``pip install -e ".[examples]"`` in place of the last line.

In cmd, activate with ``.venv\Scripts\activate.bat``, in Git Bash with
``source .venv/Scripts/activate``.  If PowerShell refuses to run
``Activate.ps1``, allow it for the session with
``Set-ExecutionPolicy -Scope Process RemoteSigned``.

The envelope of spheres is written with Numba, which compiles it on the first
run and caches the result beside the source.


Optional extras
---------------

Extras go in the brackets, several separated by commas, e.g.
``pip install -e ".[examples,docs]"``:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Extra
     - Adds
   * - ``examples``
     - matplotlib, for the scripts in ``examples/``
   * - ``docs``
     - Sphinx, for the docs


Windows notes
-------------

- If an import fails with ``DLL load failed``, install the `Microsoft Visual
  C++ 2015-2022 Redistributable (x64)
  <https://aka.ms/vs/17/release/vc_redist.x64.exe>`_.
- Numba caches the compiled code beside its source, in files up to about 110
  characters below the checkout folder (below ``site-packages`` for a plain
  ``pip install .``).  Windows refuses paths over 260 characters unless long
  paths are enabled, and the run then stops with a ``FileNotFoundError``: keep
  the checkout path short (e.g. ``C:\src\tracketch``) or enable long paths
  (needs admin rights; the Python installer offers it as "Disable path length
  limit").
- Python writes output redirected to a file in the Windows code page, which
  has no Greek letters, so a script that prints them stops with a
  ``UnicodeEncodeError``: set ``PYTHONUTF8=1`` first (PowerShell:
  ``$env:PYTHONUTF8 = 1``).


Building the documentation
--------------------------

.. code-block:: bash

   pip install -e ".[docs]"
   sphinx-build -M html docs docs/_build

Then open ``docs/_build/html/index.html`` in a browser.  For the PDF, run
``make latexpdf`` (Linux and macOS) or ``.\make.bat latexpdf`` (Windows) in
``docs/``; it copies the PDF to ``docs/tracketch.pdf`` and needs a LaTeX
distribution with ``latexmk``, which runs on Perl.
