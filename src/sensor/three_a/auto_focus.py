"""Auto focus (AF) controller.

AF decides the focus distance and never touches the lens. ``Camera`` applies
it with ``lens.refocus``.
"""


class AutoFocus:
    """Auto focus controller.

    Only manual focus is modeled: a fixed focus distance. The lens has a single
    focus setting, so AF decides once per batch, not per sample.
    """

    def __init__(self, foc_dist=None):
        """Initialize the controller.

        Args:
            foc_dist (float, optional): Focus distance [mm], in the lens's
                object-space convention (negative z for GeoLens, e.g. -10000
                focuses at 10 m). None keeps the lens's current focus.
                Defaults to None.
        """
        self.foc_dist = foc_dist

    def __call__(self):
        """Pick the focus distance.

        Returns:
            float or None: Focus distance [mm], or None to keep the current focus.
        """
        return self.foc_dist
