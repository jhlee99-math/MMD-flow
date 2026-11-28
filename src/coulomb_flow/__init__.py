"""coulomb_flow: particle and mean-field Coulomb flows on the torus, with
evaluation that runs only on stored results.

Layers (import rules are checked by ``tests/test_import_rules.py``)::

    model       -> (nothing in the package)
    trajectory  -> (nothing in the package)
    solvers     -> model, trajectory
    evaluation  -> model, trajectory
    runrecord   -> trajectory

This file deliberately imports no submodule, so importing
``coulomb_flow.evaluation`` never loads a solver.
"""

__version__ = "0.1.0"
