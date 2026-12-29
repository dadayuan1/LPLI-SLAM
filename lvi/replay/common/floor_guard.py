"""Validity of the old BA's vertical reference at each scheduled floor scan."""
from floor import Floor as OriginalFloor


class Floor(OriginalFloor):
    def __init__(self, up, config):
        super().__init__(up, config)
        self.status = 'collecting_seeds'
        self.innovation_m = None

    @property
    def active_correction(self):
        return self.correction if self.status == 'supported' else 0.

    def observe(self, pose, local):
        initializing = self.reference is None
        result = super().observe(pose, local)
        self.innovation_m = None
        if result is None:
            # The plane is a map landmark and remains valid. The last inferred
            # body displacement is time-specific and must not seed reacquisition.
            self.correction = 0.
            self.status = 'collecting_seeds' if self.reference is None else 'missing_support'
            return None

        measured_height = result[3]
        center = pose[:3, 3] @ self.xy
        reference_height = self.reference[:2] @ center + self.reference[2]
        self.innovation_m = float(reference_height - measured_height)
        # The first completed fit did not go through the existing 10.5 cm
        # point-to-reference band, because the median plane did not yet exist.
        if initializing and abs(self.innovation_m) >= .105:
            self.correction = 0.
            self.status = 'inconsistent_seed'
            return None

        self.status = 'supported'
        return result
