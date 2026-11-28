"""The mathematical model: domain, interaction, target, initial law, temperature.

Nothing here is a numerical approximation.  Time steps, grids, computation
bands and tolerances belong to ``coulomb_flow.solvers``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .domain import TWOPI, ModeBand, square_modes
from .interaction import Interaction, RieszInteraction, multiplier
from .targets import TrigDensity, band4, initial_preset, pi1, target_preset, uniform


@dataclass(frozen=True)
class Model:
    """``dX = -grad K*(mu - pi)(X) dt + sqrt(2 tau) dB`` on the unit torus.

    ``interaction`` is either a finite-Fourier Coulomb :class:`Interaction`
    (every solver applies) or an untruncated :class:`RieszInteraction`
    (particles with the Ewald backend only).
    """

    target: TrigDensity
    initial: TrigDensity
    interaction: Interaction | RieszInteraction
    tau: float

    def require_finite_fourier(self) -> Interaction:
        """The interaction, if it has finitely many modes; otherwise raise."""
        if not isinstance(self.interaction, Interaction):
            raise TypeError(
                f"this solver needs a finite-Fourier Interaction; got "
                f"{type(self.interaction).__name__}, which has no Fourier cutoff "
                "(use the particle solver with force_backend='ewald')"
            )
        return self.interaction

    def identity(self) -> dict:
        """JSON-ready identity stored with every result computed from this model."""
        return {
            "domain": "T2_unit",
            "target": self.target.identity(),
            "initial": self.initial.identity(),
            "interaction": self.interaction.identity(),
            "tau": float(self.tau),
        }


__all__ = [
    "TWOPI",
    "Interaction",
    "Model",
    "ModeBand",
    "RieszInteraction",
    "TrigDensity",
    "band4",
    "initial_preset",
    "multiplier",
    "pi1",
    "square_modes",
    "target_preset",
    "uniform",
]
