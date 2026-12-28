"""WGS84 Ne candidate bound to the validated 120–160 km FNDA/IRI splice."""

import numpy as np
from scipy.interpolate import BSpline

from .ne_provider_composite import CompositeWGS84NeProvider3D
from .ne_provider_geocentric import _hash_value


_BUNDLE_SHA256 = "cf22250dab1de72c5dcd5d732f320e83db437a9a6c6979bcd69b25d2d15f14e4"
_HEIGHT_STEP = 20.0
_LOG_SECANT_WIDTH = 1.0e-4
_WEIGHT_KNOTS = (120.,) * 4 + (125., 130., 135., 140., 145., 150., 155.) + (160.,) * 4
_WEIGHT_COEFFICIENTS = (
    0., 0., .01605224609375, .13071849308067707, .6616090443955733,
    .864651613149424, .9362941347217819, .9653945181050607,
    .9844540522438513, 1., 1.,
)


def _positive_secant(s):
    positive = np.maximum(s, 0.0)
    t = np.minimum(positive / _LOG_SECANT_WIDTH, 1.0)
    return positive * t * (2 - t), t * (4 - 3 * t)


def _positive_harmonic(x, y):
    a, da = _positive_secant(x)
    b, db = _positive_secant(y)
    total = a + b
    fraction_a = np.divide(a, total, out=np.zeros_like(a), where=total != 0)
    fraction_b = np.divide(b, total, out=np.zeros_like(b), where=total != 0)
    return 2 * a * fraction_b, 2 * fraction_b**2 * da, 2 * fraction_a**2 * db


class ShapePreservingFndaNeProvider3D(CompositeWGS84NeProvider3D):
    """Finite-corridor production-query candidate for the frozen frame_0684."""

    name = "iri2020_fnda_shape_160"

    def __init__(self, path, earth_radius_km: float, *, blend_top_km: float = 160):
        if float(blend_top_km) != 160.0:
            raise ValueError("the FNDA shape-preserving candidate requires the 120–160 km main band")
        super().__init__(path, earth_radius_km, blend_top_km=160)
        if self._metadata["bundle_sha256"] != _BUNDLE_SHA256:
            raise ValueError("the FNDA shape-preserving weight requires the frozen frame_0684 bundle")
        self.ground_vacuum_top_km = self.vacuum_bottom_km
        self._weight = BSpline(_WEIGHT_KNOTS, _WEIGHT_COEFFICIENTS, 3, extrapolate=False)
        self._metadata.update(
            interpolation="horizontal_log10_cubic_vertical_limited_hermite_bspline_weight_v1",
            ground_vacuum_top_km=self.ground_vacuum_top_km,
            log_secant_width_per_km=_LOG_SECANT_WIDTH,
            blend_weight_knots_km=list(_WEIGHT_KNOTS),
            blend_weight_coefficients=list(_WEIGHT_COEFFICIENTS),
        )
        self._metadata.pop("provider_hash")
        self._metadata["provider_hash"] = _hash_value(self._metadata)

    def _limited_fnda(self, points, gradient):
        # The four levels needed for the queried Hermite cell share one horizontal column.
        last = len(self._fnda.grid[2]) - 1
        cell = np.minimum(((points[:, 2] - 120) / _HEIGHT_STEP).astype(int), last - 1)
        indices = np.clip(cell[:, None] + [-1, 0, 1, 2], 0, last)
        nodes = np.repeat(points[:, None, :], 4, axis=1)
        nodes[:, :, 2] = self._fnda.grid[2][indices]
        levels = self._fnda(nodes)
        secants = np.diff(levels, axis=1) / _HEIGHT_STEP
        left, right = secants[:, :2], secants[:, 1:]
        pos, pos_l, pos_r = _positive_harmonic(left, right)
        neg, neg_l, neg_r = _positive_harmonic(-left, -right)
        slopes = pos - neg
        before, after = cell == 0, cell == last - 1
        slopes[before, 0] = secants[before, 1]
        slopes[after, 1] = secants[after, 1]
        u = (points[:, 2] - nodes[:, 1, 2]) / _HEIGHT_STEP
        right_weight = u**2 * (3 - 2 * u)
        left_slope_weight = _HEIGHT_STEP * u * (1 - u)**2
        right_slope_weight = _HEIGHT_STEP * u**2 * (u - 1)
        log_ne = ((1 - right_weight) * levels[:, 1] + right_weight * levels[:, 2]
                  + left_slope_weight * slopes[:, 0] + right_slope_weight * slopes[:, 1])
        density = 10.0 ** log_ne
        if not gradient:
            return density, None

        dlevel = np.stack((self._fnda(nodes, nu=(1, 0, 0)),
                           self._fnda(nodes, nu=(0, 1, 0))), axis=2)
        dsecant = np.diff(dlevel, axis=1) / _HEIGHT_STEP
        dslopes = ((pos_l + neg_l)[..., None] * dsecant[:, :2]
                   + (pos_r + neg_r)[..., None] * dsecant[:, 1:])
        dslopes[before, 0] = dsecant[before, 1]
        dslopes[after, 1] = dsecant[after, 1]
        horizontal = ((1 - right_weight[:, None]) * dlevel[:, 1] + right_weight[:, None] * dlevel[:, 2]
                      + left_slope_weight[:, None] * dslopes[:, 0] + right_slope_weight[:, None] * dslopes[:, 1])
        vertical = (6 * u * (1 - u) * secants[:, 1]
                    + (1 - u) * (1 - 3 * u) * slopes[:, 0] + u * (3 * u - 2) * slopes[:, 1])
        return density, (np.log(10) * density[:, None]) * np.column_stack((horizontal, vertical))

    def sample_geodetic(self, coordinates, *, gradient: bool = False):
        points = np.asarray(coordinates, dtype=float)
        low, high = self._bounds.T
        if points.ndim == 0 or points.shape[-1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("geodetic query must contain finite latitude, longitude and height")
        if np.any((points < low - self._roundoff) | (points > high + self._roundoff)):
            raise ValueError("Ne query is outside the WGS84 composite support")
        p = np.clip(points.reshape(-1, 3), low, high)
        below = p[:, 2] <= 120.0
        upper = p[:, 2] >= self.blend_top_km
        overlap = ~(below | upper)
        density = np.empty(len(p))
        partials = np.empty_like(p) if gradient else None
        if np.any(below):
            low_values = super().sample_geodetic(p[below], gradient=gradient)
            if gradient:
                density[below], partials[below] = low_values
            else:
                density[below] = low_values
        if np.any(upper):
            density[upper], upper_gradient = self._limited_fnda(p[upper], gradient)
            if gradient:
                partials[upper] = upper_gradient
        if np.any(overlap):
            z = p[overlap, 2]
            w = self._weight(z)
            a, da = self._source(self._iri, p[overlap], gradient)
            b, db = self._limited_fnda(p[overlap], gradient)
            density[overlap] = (1 - w) * a + w * b
            if gradient:
                mixed = (1 - w[:, None]) * da + w[:, None] * db
                mixed[:, 2] += (b - a) * self._weight(z, 1)
                partials[overlap] = mixed
        value = density.reshape(points.shape[:-1])
        return (value, partials.reshape(points.shape)) if gradient else value

    def domain_margin_upper_lateral_ecef(self, ecef_km, earth_radius_km: float) -> float:
        point = self._geodetic_ecef(ecef_km, earth_radius_km)
        low, high = self._bounds.T
        distance = high - point
        distance[:2] = np.minimum(distance[:2], point[:2] - low[:2])
        distance[np.abs(distance) <= self._roundoff] = 0.0
        distance[:2] *= self._km_per_degree(point[0], point[2])
        return float(np.min(distance))
