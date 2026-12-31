"""Estimate how the light changed between a reference and an aligned photo.

The model is ref = photo * (gain, varying linearly over the area) + offset. The light on a
part is estimated from its surroundings and never from the part itself, so a missing,
darker or different part is not corrected into looking right.
"""
import cv2
import numpy as np

STEP = 4  # Light varies slowly, so it is estimated on a reduced copy.
GAIN = (.4, 2.5)
OFFSET = .16
SATURATED = 250


def _fit(ref, cur, u, v, prior):
    """Robust least squares, pulled towards the prior where the pixels say little."""
    design = np.stack([cur, cur*u, cur*v, np.ones_like(cur)], 1)
    pull = np.diag(np.float64([.001, .001, .001, .01])) * len(cur)
    found = prior
    for spread in (.3, .15, .08, .04, .04, .04):
        error = ref - design @ found
        weight = 1 / (1 + (error/spread)**2)**2
        weighted = design * weight[:, None]
        found = np.linalg.solve(weighted.T @ design + pull, weighted.T @ ref + pull @ prior)
    agreeing = np.mean(np.abs(ref - design @ found) < .08)
    plausible = GAIN[0] <= found[0] <= GAIN[1] and abs(found[3]) <= OFFSET
    return found if agreeing >= .5 and plausible else None


class Light:
    def __init__(self, ref, current, visible):
        h, w = ref.shape
        size = (max(1, w // STEP), max(1, h // STEP))

        def small(image):
            reduced = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(reduced, (3, 3), 0).astype(np.float64) / 255

        self.ref, self.cur = small(ref), small(current)
        inside = cv2.resize(visible * 255, size, interpolation=cv2.INTER_AREA) == 255
        self.usable = inside & (self.cur < .96)
        self.v, self.u = np.mgrid[:size[1], :size[0]].astype(np.float64)
        self.u, self.v = (self.u + .5)/size[0], (self.v + .5)/size[1]
        self.area = np.float64([1, 0, 0, 0])
        on = self.usable
        if on.sum() >= 50:
            gain = np.clip(np.median(self.ref[on]) / max(.02, np.median(self.cur[on])), *GAIN)
            start = np.float64([gain, 0, 0, 0])
            found = _fit(self.ref[on], self.cur[on], self.u[on]-.5, self.v[on]-.5, start)
            self.area = start if found is None else found

    def around(self, part):
        """Light at one part, as (centre u, centre v, coefficients)."""
        cu, cv = part["x"] + part["w"]/2, part["y"] + part["h"]/2
        prior = self.area.copy()
        prior[0] += prior[1]*(cu-.5) + prior[2]*(cv-.5)
        prior[0] = np.clip(prior[0], *GAIN)
        rows, cols = self.ref.shape
        half_u, half_v = part["w"]/2, part["h"]/2
        reach_u = half_u + max(8/cols, part["w"]*.4)
        reach_v = half_v + max(8/rows, part["h"]*.4)
        near = np.s_[max(0, round((cv-reach_v)*rows)):round((cv+reach_v)*rows),
                     max(0, round((cu-reach_u)*cols)):round((cu+reach_u)*cols)]
        u, v = self.u[near] - cu, self.v[near] - cv
        # Leave a margin so that blur and small shifts do not leak the part into the estimate.
        outside = (np.abs(u) > half_u + 1.5/cols) | (np.abs(v) > half_v + 1.5/rows)
        on = outside & self.usable[near]
        if on.sum() < 40:
            return cu, cv, prior
        found = _fit(self.ref[near][on], self.cur[near][on], u[on], v[on], prior)
        return cu, cv, prior if found is None else found

    def correct_area(self, current):
        h, w = current.shape
        return apply_light(current, 0, 0, w, h, (.5, .5, self.area))[0]


def apply_light(pixels, left, top, width, height, light):
    """Return the pixels in reference light, and the level at which the photo clipped."""
    cu, cv, (gain, slope_u, slope_v, offset) = light
    rows, cols = pixels.shape
    u = (np.arange(cols, dtype=np.float32) + left + .5)/width - cu
    v = (np.arange(rows, dtype=np.float32) + top + .5)/height - cv
    gains = np.clip(gain + slope_u*u[None] + slope_v*v[:, None], *GAIN).astype(np.float32)
    ceiling = np.clip(255*gains + 255*offset, 0, 255).astype(np.float32)
    return np.clip(pixels*gains + 255*offset, 0, 255).astype(np.float32), ceiling
