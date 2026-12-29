"""Shrink the visual correction using agreement with a separately computed scan reference."""
import numpy as np

def correction(native, reference, candidate, sigma=.004):
    # A position step is exported only along displacement independently supported by both estimates.
    baseline=reference-native
    discrepancy=candidate-reference
    length=np.linalg.norm(baseline)
    if length < sigma:
        return reference.copy(),0.
    scale=np.linalg.norm(discrepancy)/sigma
    weight=1/(1+scale**2)
    along=discrepancy @ (baseline/length)
    # Do not extend beyond the two geometrical estimates.
    extra=np.clip(along,-min(.002,length),.002)
    return reference+(baseline/length)*extra*weight,weight
