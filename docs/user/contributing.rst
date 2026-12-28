Contributing
============

Report bugs or suggest changes on `GitHub Issues <https://github.com/torchgeo/geo-eval-harness/issues>`__, and open `pull requests <https://github.com/torchgeo/geo-eval-harness/pulls>`__ against ``main``. To add a model or dataset to the benchmark, follow :ref:`add-your-model-to-the-catalog` or :doc:`contribute_dataset`.

Development workflow
--------------------

Fork and clone the repository, create a branch from ``main``, and set up the development environment with ``uv sync --extra dev`` (see :doc:`installation` for details and alternatives). Coding and review conventions live in `AGENTS.md <https://github.com/torchgeo/geo-eval-harness/blob/main/AGENTS.md>`__.

Tests and continuous integration
--------------------------------

When you change behavior, add a unit test under :file:`tests/` that would fail without your change. For example, :file:`tests/test_loveda.py` requests the blue and red bands from a local test image and checks that the loader returns them in that order. While developing, run just the relevant file:

.. code-block:: console

   $ uv run pytest --no-cov tests/test_loveda.py

Before opening a pull request, run the default suite and pre-commit checks. The suite includes unit tests and small integration tests that run parts of the harness together without downloading data or weights. Select ``-m slow`` separately for tests that need real datasets or pretrained weights.

.. code-block:: console

   $ uv run pytest
   $ uv run pre-commit run --all-files

For code pull requests, GitHub Actions runs the offline tests on Linux, macOS, and Windows. It also checks formatting and types and builds the documentation. If a check fails, open the pull request's **Checks** tab to see the failing command and test name so you can rerun it locally.

If your change updates documentation, build the Sphinx site with warnings treated as errors and inspect :file:`docs/_build/html/index.html`:

.. code-block:: console

   $ uv run --extra docs sphinx-build -W --keep-going -b html docs docs/_build/html
