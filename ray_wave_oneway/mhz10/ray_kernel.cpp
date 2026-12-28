// WGS84 medium interpolation and Appleton-Hartree ray Hamiltonian for the 10 MHz case.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>

#if defined(_WIN32)
#define RAY_API extern "C" __declspec(dllexport)
#else
#define RAY_API extern "C"
#endif

namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double degrees = 180. / pi;
constexpr double a_km = 6378.137;
constexpr double flattening = 1. / 298.257223563;
constexpr double e2 = flattening * (2. - flattening);
constexpr double c_km_s = 299792.458;
constexpr double amplitude_neper_to_db = 20. / 2.302585092994045684;
constexpr int fields = 7;
using V = std::array<double, 3>;

double dot(const V &a, const V &b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
V scale(const V &v, double x) { return {x*v[0], x*v[1], x*v[2]}; }
V sub(const V &a, const V &b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
V load(const double *v) { return {v[0], v[1], v[2]}; }

struct Geo {
    V lla;
    V east, north, up;
    double lat_km_to_deg, lon_km_to_deg;
};

Geo geodetic(const V &r) {
    const double p = std::hypot(r[0], r[1]), lon = std::atan2(r[1], r[0]);
    double lat = std::atan2(r[2], p*(1.-e2));
    for (int i = 0; i < 7; ++i) {
        const double s = std::sin(lat);
        lat = std::atan2(r[2] + e2*a_km*s/std::sqrt(1.-e2*s*s), p);
    }
    const double s = std::sin(lat), c = std::cos(lat), u = std::sin(lon), v = std::cos(lon);
    const double w = std::sqrt(1.-e2*s*s), n = a_km/w, m = a_km*(1.-e2)/(w*w*w);
    const double h = p*c + r[2]*s - a_km*w;
    return {{lat*degrees, lon*degrees, h}, {-u, v, 0.}, {-s*v, -s*u, c},
            {c*v, c*u, s}, degrees/(m+h), degrees/((n+h)*c)};
}

struct Grid {
    const double *lat, *lon, *height;
    const double *data;  // C-order [lat,lon,height,{log1p(Ne),log1p(nu_en),Bx,By,Bz,log1p(nu_ei),lnLambda}].
    int nlat, nlon, nh;
    double plasma_coefficient, gyro_mhz_per_t;
    V bubble_center, bubble_axis;
    double bubble_amplitude, sigma_parallel_km, sigma_perpendicular_km;
};

struct Stencil {
    std::array<int, 4> i;
    std::array<double, 4> w, dw;
};

Stencil cubic(const double *x, int n, double xq) {
    const int i = std::clamp(static_cast<int>(std::upper_bound(x, x+n, xq)-x)-1, 0, n-2);
    const int j = i+1;
    const bool first = i == 0, last = j == n-1;
    const double dx = x[j]-x[i], dxl = first ? dx : x[i]-x[i-1],
        dxr = last ? dx : x[j+1]-x[j];
    const double z = (xq-x[i])/dx, z2 = z*z, z3 = z2*z;
    const double h = 2.*z3-3.*z2+1., dh = (6.*z2-6.*z)/dx;
    const double l = dx*(z3-2.*z2+z), r = dx*(z3-z2),
        dl = 3.*z2-4.*z+1., dr = 3.*z2-2.*z;
    const double lm = first ? 0. : dx/(dxl*(dxl+dx));
    const double lp = first ? 1./dx : dxl/(dx*(dxl+dx));
    const double rm = last ? 1./dx : dxr/(dx*(dx+dxr));
    const double rp = last ? 0. : dx/(dxr*(dx+dxr));
    return {{first ? i : i-1, i, j, last ? j : j+1},
            {-lm*l, h+(lm-lp)*l-rm*r, 1.-h+lp*l+(rm-rp)*r, rp*r},
            {-lm*dl, dh+(lm-lp)*dl-rm*dr, -dh+lp*dl+(rm-rp)*dr, rp*dr}};
}

double domain_margin(const Grid &g, const Geo &geo) {
    const auto &x = geo.lla;
    return std::min({(x[0]-g.lat[0])/geo.lat_km_to_deg,
                     (g.lat[g.nlat-1]-x[0])/geo.lat_km_to_deg,
                     (x[1]-g.lon[0])/geo.lon_km_to_deg,
                     (g.lon[g.nlon-1]-x[1])/geo.lon_km_to_deg,
                     x[2]-g.height[0], g.height[g.nh-1]-x[2]});
}

struct Medium {
    std::array<double, fields> value{};
    std::array<V, fields> gradient{};
};

template<bool Grad>
bool medium(const Grid &g, const V &point, const Geo &geo, Medium &result) {
    const Stencil fi = cubic(g.lat, g.nlat, geo.lla[0]);
    const Stencil fj = cubic(g.lon, g.nlon, geo.lla[1]);
    const Stencil fk = cubic(g.height, g.nh, geo.lla[2]);
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        const double xy = fi.w[i]*fj.w[j];
        const int base = ((fi.i[i]*g.nlon+fj.i[j])*g.nh)*fields;
        for (int k = 0; k < 4; ++k) {
            const double w = xy*fk.w[k];
            const double *node = g.data + base + fk.i[k]*fields;
            const V dw = {fi.dw[i]*fj.w[j]*fk.w[k], fi.w[i]*fj.dw[j]*fk.w[k], xy*fk.dw[k]};
            for (int m = 0; m < fields; ++m) {
                result.value[m] += w*node[m];
                if constexpr (Grad) {
                    for (int l = 0; l < 3; ++l) result.gradient[m][l] += dw[l]*node[m];
                }
            }
        }
    }
    if constexpr (Grad) {
        for (auto &grad : result.gradient) {
            const double gn = grad[0]*geo.lat_km_to_deg, ge = grad[1]*geo.lon_km_to_deg, gu = grad[2];
            for (int d = 0; d < 3; ++d) grad[d] = gn*geo.north[d] + ge*geo.east[d] + gu*geo.up[d];
        }
    }
    for (int i : {0, 1, 5}) {
        const double logv = result.value[i];
        if (logv <= 0.) {
            result.value[i] = 0.;
            if constexpr (Grad) result.gradient[i] = V{};
        } else {
            result.value[i] = std::expm1(logv);
            if constexpr (Grad) result.gradient[i] = scale(result.gradient[i], result.value[i]+1.);
        }
    }
    if (g.bubble_amplitude > 0.) {
        const V d = sub(point, g.bubble_center);
        const double along = dot(d, g.bubble_axis);
        const V across = sub(d, scale(g.bubble_axis, along));
        const double sp2 = g.sigma_parallel_km*g.sigma_parallel_km,
            st2 = g.sigma_perpendicular_km*g.sigma_perpendicular_km;
        const double tanh_h = std::tanh((geo.lla[2]-200.)/20.);
        const double envelope = g.bubble_amplitude * std::exp(-.5*(along*along/sp2+dot(across, across)/st2));
        const double depletion = envelope*.5*(1.+tanh_h);
        V depletion_gradient{};
        if constexpr (Grad) {
            const double gate_slope = envelope*.025*(1.-tanh_h*tanh_h);
            for (int i = 0; i < 3; ++i) {
                const double slope = gate_slope*geo.up[i]-depletion*(along*g.bubble_axis[i]/sp2+across[i]/st2);
                depletion_gradient[i] = slope;
                result.gradient[0][i] = (1.-depletion)*result.gradient[0][i]-result.value[0]*slope;
            }
        }
        const double ratio = 1.-depletion;
        result.value[0] *= ratio;
        if (result.value[5] > 0. && result.value[6] > 0.) {
            // Recompute the Debye screening correction at the changed electron density.
            const double twice_log = 2.*result.value[6], screening = std::expm1(twice_log);
            const double adjusted_log = std::log1p(screening/ratio);
            const double factor = ratio*adjusted_log/twice_log;
            if constexpr (Grad) {
                const double ratio_derivative = (adjusted_log-screening/(ratio+screening))/twice_log;
                const double log_derivative =
                    2.*ratio*((1.+screening)/(ratio+screening)-adjusted_log/twice_log)/twice_log;
                for (int i = 0; i < 3; ++i) {
                    result.gradient[5][i] = factor*result.gradient[5][i]+result.value[5]*(
                        -ratio_derivative*depletion_gradient[i]+log_derivative*result.gradient[6][i]);
                }
            }
            result.value[5] *= factor;
            result.value[6] = .5*adjusted_log;
        }
    }
    return std::all_of(result.value.begin(), result.value.end(), [](double x) { return std::isfinite(x); });
}

template<class C>
struct Root {
    C n2, x, t, l, z;
};

template<class C>
Root<C> magnetoionic(double x, double t, double l, C u, C du, bool extraordinary) {
    constexpr double tiny = 1.e-28;
    const C p = u-x;
    if (t+l < tiny) {
        return {1.-x/u, -1./u, 0., 0., x*du/(u*u)};
    }
    const C delta = std::sqrt(t*t+4.*l*p*p), envelope = t+delta;
    const C ax = 4.*l*p/delta, at = 1.+t/delta, al = 2.*p*p/delta;
    if (extraordinary) {
        const C d = 2.*u*p-envelope, b = 2.*x*p, d2 = d*d, dp = 2.*u-ax;
        return {1.-b/d, -2.*(p-x)/d-b*dp/d2, -b*at/d2, -b*al/d2,
                du*(-2.*x/d+b*(dp+2.*p)/d2)};
    }
    // Rationalized Booker ordinary sheet for stable continuation through X=1.
    const C q = 2.*l*p/envelope, d = u+q, b = x/(d*d);
    const C qp = (2.*l-q*ax)/envelope, qt = -q*at/envelope, ql = (2.*p-q*al)/envelope;
    return {1.-x/d, -1./d-b*qp, b*qt, b*ql, b*du*(1.+qp)};
}

struct Dispersion {
    double n2, on_shell, time_s_km, attenuation_db_km, dnorm;
    V direction, momentum_rhs;
};

bool dispersion(const Grid &grid, double frequency, bool extraordinary, bool real_collision,
                const V &point, const V &q, Dispersion &out) {
    const Geo geo = geodetic(point);
    if (domain_margin(grid, geo) < -1.1) return false;  // Integration stages outside the stop surface.
    Medium med;
    if (!medium<true>(grid, point, geo, med)) return false;
    const double q2 = dot(q, q), qmag = std::sqrt(q2);
    if (!(qmag > 1.e-9)) return false;
    const V k_hat = scale(q, 1./qmag);
    const double x_scale = grid.plasma_coefficient/(frequency*frequency*1.e12);
    const double y_scale = grid.gyro_mhz_per_t/frequency;
    const double omega = 2.*pi*frequency*1.e6;
    const double x = med.value[0]*x_scale, z = (med.value[1]+med.value[5])/omega;
    const V y = scale({med.value[2], med.value[3], med.value[4]}, y_scale);
    const double parallel = dot(y, k_hat), l = parallel*parallel;
    const V transverse = sub(y, scale(k_hat, parallel));
    const double t = dot(transverse, transverse);
    const auto lossless = magnetoionic(x, t, l, 1., 0., extraordinary);
    using C = std::complex<double>;
    const auto lossy = z > 0. && x > 0.
        ? magnetoionic(x, t, l, C(1., z), C(0., 1.), extraordinary)
        : Root<C>{lossless.n2, lossless.x, lossless.t, lossless.l, 0.};
    const double nx = real_collision ? lossy.x.real() : lossless.x;
    const double nt = real_collision ? lossy.t.real() : lossless.t;
    const double nl = real_collision ? lossy.l.real() : lossless.l;
    const double nz = real_collision ? lossy.z.real() : 0.;
    const double n2 = real_collision ? lossy.n2.real() : lossless.n2;
    const V ql = scale(transverse, 2.*parallel/qmag);
    if (!(std::isfinite(n2) && n2 > -0.05 && n2 < 100.)) return false;
    V dq, dn;
    for (int i = 0; i < 3; ++i) {
        const V dy = scale({med.gradient[2][i], med.gradient[3][i], med.gradient[4][i]}, y_scale);
        dq[i] = 2.*q[i]-(nl-nt)*ql[i];
        dn[i] = nx*x_scale*med.gradient[0][i]+nz*(med.gradient[1][i]+med.gradient[5][i])/omega
             + 2.*nt*dot(transverse, dy)+2.*nl*parallel*dot(k_hat, dy);
    }
    const double dnorm = std::sqrt(dot(dq, dq));
    const double nw = -2.*(x*nx+t*nt+l*nl)-z*nz;
    const double time_s_km = (2.*n2+nw)/(c_km_s*dnorm);
    if (!(dnorm > 0. && time_s_km > 0. && std::isfinite(time_s_km)
          && std::isfinite(lossy.n2.imag()) && std::isfinite(dot(dn,dn)))) return false;
    // First-order imaginary wavevector projected onto the energy-flow direction.
    const double atten = amplitude_neper_to_db*(omega/c_km_s)*std::max(0., lossy.n2.imag())/dnorm;
    out = {n2, q2-n2, time_s_km, atten, dnorm, scale(dq, 1./dnorm), scale(dn, 1./dnorm)};
    return true;
}
}  // namespace

RAY_API int ray_rhs(const Grid *grid, double f, int mode_x, int collisional, const double *s, double *out) {
    Dispersion d;
    if (!dispersion(*grid, f, mode_x, collisional, load(s), load(s+3), d)) return 1;
    for (int i = 0; i < 3; ++i) {
        out[i] = d.direction[i];
        out[i+3] = d.momentum_rhs[i];
    }
    out[6] = d.time_s_km;
    out[7] = (2.*pi*f*1.e6/c_km_s)*dot(load(s+3), d.direction);
    out[8] = d.attenuation_db_km;
    return 0;
}

RAY_API int ray_diagnostics(const Grid *grid, double f, int mode_x, int collisional, const double *s,
                            int n, double *out) {
    for (int j = 0; j < n; ++j) {
        Dispersion d;
        const double *one = s+6*j;
        if (!dispersion(*grid, f, mode_x, collisional, load(one), load(one+3), d)) return j+1;
        for (int i = 0; i < 3; ++i) out[6*j+i] = d.direction[i]/d.time_s_km;
        out[6*j+3] = d.on_shell;
        out[6*j+4] = d.n2;
        out[6*j+5] = d.dnorm;
    }
    return 0;
}

RAY_API int ray_medium(const Grid *grid, const double *points, int n, double *out) {
    for (int i = 0; i < n; ++i) {
        const auto point = load(points+3*i);
        const auto geo = geodetic(point);
        Medium med;
        if (!(domain_margin(*grid, geo) >= -1.e-7 && medium<false>(*grid, point, geo, med))) return i+1;
        std::copy_n(med.value.begin(), fields, out+i*fields);
    }
    return 0;
}

RAY_API void ray_geodetic(const Grid *grid, const double *points, int n, double *out) {
    for (int i = 0; i < n; ++i) {
        const auto geo = geodetic(load(points+3*i));
        std::copy_n(geo.lla.begin(), 3, out+4*i);
        out[4*i+3] = domain_margin(*grid, geo);
    }
}
