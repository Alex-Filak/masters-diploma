"""Live detector and optional replay of the archived four-corner policy."""

from .detector import Detector as CornerDetector
from .geometry import CROP_POLICIES
from .grid import GridContextSelector, GridDiverseSelector, GridSelector


class Detector(CornerDetector):
    """Use grid selection for large face-free images by default."""

    def __init__(self, weights, profile="research", *, crop_policy="grid"):
        if crop_policy not in CROP_POLICIES:
            raise ValueError(f"Unknown crop policy {crop_policy!r}. Expected one of {CROP_POLICIES}.")
        super().__init__(weights, profile)
        self.crop_policy = crop_policy
        if crop_policy == "grid":
            self.bank.selector = GridSelector()
        elif crop_policy == "grid-extra":
            self.bank.selector = GridContextSelector()
        elif crop_policy == "grid-diverse":
            self.bank.selector = GridDiverseSelector()

    def predict(self, source, *, exhaustive=False):
        if self.crop_policy == "grid-extra":
            self.bank.selector.last_windows = ()
        result = super().predict(source, exhaustive=exhaustive)
        if self.crop_policy == "grid-extra" and self.bank.selector.last_windows:
            result["probe_views"] = len(self.bank.selector.last_windows)
        return dict(crop_policy=self.crop_policy, **result)
