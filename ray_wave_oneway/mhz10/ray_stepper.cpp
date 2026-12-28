// Optional compiled DOP853 loop. The Python caller supplies SciPy's tableau.
#include "ray_kernel.cpp"

#include <new>
#include <vector>

namespace {
constexpr int nv = 9;
constexpr int stages = 12;
constexpr double safety = .9;
using State = std::array<double, nv>;
using Node = std::array<double, nv+1>;
static_assert(sizeof(Node) == sizeof(double)*(nv+1));

struct Settings {
    double frequency, max_step, max_path, rtol, top;
    V plane_point, plane_direction;
    int mode_x, collisional, ground, plane, terminal_only;
};

struct Tableau {
    double a[stages][stages], b[stages], e3[stages+1], e5[stages+1];
};

struct Run {
    std::vector<Node> samples;
    double peak;
    int status, accepted;
};

enum Termination { MaxPath, Plane, Ground, Top, Side, Unsupported, Failed };

std::array<double, 4> events(const Grid &grid, const Settings &s, const State &state, double &height) {
    const V r = load(state.data());
    const auto geo = geodetic(r);
    height = geo.lla[2];
    return {s.plane ? dot(sub(r, s.plane_point), s.plane_direction) : -1.,
            s.ground ? -height : -1., height-s.top, -domain_margin(grid, geo)};
}

double events_at(const Grid &grid, const Settings &s, const State &state, int index) {
    double h;
    return events(grid, s, state, h)[index];
}

bool rhs(const Grid &grid, const Settings &s, const State &state, State &out) {
    return ray_rhs(&grid, s.frequency, s.mode_x, s.collisional, state.data(), out.data()) == 0;
}

bool take_step(const Grid &grid, const Settings &s, const Tableau &t, const State &state,
               const State &f, double ds, State &end, std::array<State, stages+1> &k) {
    k[0] = f;
    for (int i = 1; i < stages; ++i) {
        State comb{};
        for (int j = 0; j < i; ++j) {
            const double a = t.a[i][j];
            for (int k_ = 0; k_ < nv; ++k_) comb[k_] += a*k[j][k_];
        }
        for (int j = 0; j < nv; ++j) comb[j] = state[j]+ds*comb[j];
        if (!rhs(grid, s, comb, k[i])) return false;
    }
    end.fill(0.);
    for (int i = 0; i < stages; ++i) {
        const double b = t.b[i];
        for (int j = 0; j < nv; ++j) end[j] += b*k[i][j];
    }
    for (int j = 0; j < nv; ++j) end[j] = state[j]+ds*end[j];
    return rhs(grid, s, end, k[stages]);
}

double error_norm(const Settings &s, const Tableau &t, const double *atol, const State &x,
                  const State &y, const std::array<State, stages+1> &k, double ds) {
    double norm5 = 0., norm3 = 0.;
    for (int d = 0; d < nv; ++d) {
        double e5 = 0., e3 = 0.;
        for (int i = 0; i <= stages; ++i) {
            e5 += t.e5[i]*k[i][d];
            e3 += t.e3[i]*k[i][d];
        }
        const double scale = atol[d]+s.rtol*std::max(std::abs(x[d]), std::abs(y[d]));
        norm5 += (e5/scale)*(e5/scale);
        norm3 += (e3/scale)*(e3/scale);
    }
    return norm5 == 0. ? 0. : ds*norm5/std::sqrt((norm5+.01*norm3)*nv);
}

void save(Run &r, const State &state, double path, bool terminal_only) {
    Node node;
    node[0] = path;
    std::copy(state.begin(), state.end(), node.begin()+1);
    if (terminal_only && r.samples.size() == 2) r.samples[1] = node;
    else r.samples.push_back(node);
}

bool locate(const Grid &grid, const Settings &s, const Tableau &tab, const State &initial,
            const State &f, int boundary, double first, double last, double max_distance,
            double &distance, State &location) {
    // Recompute a fractional DOP853 step for each trial of the bracketed root.
    double lo = 0., hi = max_distance, flo = first, fhi = last;
    std::array<State, stages+1> unused;
    for (int i = 0; i < 45; ++i) {
        const double w = std::clamp(-flo/(fhi-flo), .01, .99);
        distance = (1.-w)*lo+w*hi;
        if (!take_step(grid, s, tab, initial, f, distance, location, unused)) return false;
        const double residual = events_at(grid, s, location, boundary);
        if (std::abs(residual) < 5.e-12 || hi-lo < 1.e-12) return true;
        if (residual >= 0.) { hi = distance; fhi = residual; }
        else { lo = distance; flo = residual; }
    }
    return false;
}

void forward(const Grid &grid, const Settings &s, const Tableau &tab, const double *atol,
             State state, Run &r) {
    save(r, state, 0., s.terminal_only);
    double height;
    auto previous = events(grid, s, state, height);
    r.peak = height;
    State f;
    if (!rhs(grid, s, state, f)) {
        r.status = Unsupported;
        return;
    }
    if (s.ground && std::abs(height) <= 1.e-9) {
        State offset = state;
        for (int i = 0; i < 3; ++i) offset[i] += .001*f[i];
        if (events_at(grid, s, offset, 1) > 0.) {
            r.status = Ground;
            return;
        }
    }
    double distance = 0., ds = .002;
    r.status = MaxPath;
    while (distance < s.max_path) {
        const double minstep = 10.*(std::nextafter(distance, std::numeric_limits<double>::infinity())-distance);
        if (minstep > s.max_step) { r.status = Failed; return; }
        ds = std::clamp(ds, minstep, s.max_step);
        bool rejected = false;
        State end;
        std::array<State, stages+1> deriv;
        double next;
        for (;;) {
            if (ds < minstep) { r.status = Failed; return; }
            next = std::min(distance+ds, s.max_path);
            ds = next-distance;
            if (!take_step(grid, s, tab, state, f, ds, end, deriv)) {
                r.status = Unsupported;
                return;
            }
            const double error = error_norm(s, tab, atol, state, end, deriv, ds);
            if (!std::isfinite(error)) { r.status = Failed; return; }
            if (error < 1.) {
                double factor = error == 0. ? 10. : std::min(10., safety*std::pow(error,-.125));
                if (rejected) factor = std::min(1., factor);
                ds *= factor;
                break;
            }
            ds *= std::max(.2, safety*std::pow(error,-.125));
            rejected = true;
        }
        ++r.accepted;
        const auto current = events(grid, s, end, height);
        double closest = std::numeric_limits<double>::infinity();
        int stopped = -1;
        State hit;
        for (int i = 0; i < 4; ++i) {
            if (!(previous[i] < 0. && current[i] >= 0.)) continue;
            double step_to_boundary;
            State candidate;
            if (!locate(grid, s, tab, state, f, i, previous[i], current[i], next-distance,
                        step_to_boundary, candidate)) {
                r.status = Failed;
                return;
            }
            if (step_to_boundary < closest) {
                closest = step_to_boundary;
                hit = candidate;
                stopped = i;
            }
        }
        if (stopped >= 0) {
            events(grid, s, hit, height);
            r.peak = std::max(r.peak, height);
            save(r, hit, distance+closest, s.terminal_only);
            r.status = Plane+stopped;
            return;
        }
        distance = next;
        state = end;
        f = deriv[stages];
        previous = current;
        r.peak = std::max(r.peak, height);
        save(r, state, distance, s.terminal_only);
    }
}
}  // namespace

RAY_API Run *ray_step_run(const Grid *g, const Settings *s, const Tableau *tab, const double *atol,
                          const double *input) {
    Run *r = nullptr;
    try {
        r = new Run{};
        State state;
        std::copy_n(input, nv, state.begin());
        forward(*g, *s, *tab, atol, state, *r);
        return r;
    } catch (const std::bad_alloc &) {
        delete r;
        return nullptr;
    }
}

RAY_API const double *ray_step_result(const Run *r, int *size, int *status, double *peak, int *accepted) {
    *size = static_cast<int>(r->samples.size());
    *status = r->status;
    *peak = r->peak;
    *accepted = r->accepted;
    return r->samples.front().data();
}

RAY_API void ray_step_free(Run *r) { delete r; }
