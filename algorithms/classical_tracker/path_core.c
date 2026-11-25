/* Causal discounted max-plus path endpoint on 86 HR states.
 * Every frequency retains an independent predecessor score. No backtrace,
 * retrospective delay, global jump, reset trigger, labels or learnt weights. */
#include <math.h>
#include <stddef.h>
#include <string.h>

#define N 86
#define REACH 3
#if defined(_WIN32)
#define PUBLIC __declspec(dllexport)
#else
#define PUBLIC
#endif

typedef struct {
    int initialized;
    double alpha, last, cost[REACH + 1], score[N];
} PathState;

PUBLIC size_t cd_bytes(void) { return sizeof(PathState); }

PUBLIC void cd_init(void *mem, int mode) {
    PathState *s = (PathState *)mem;
    memset(s, 0, sizeof(*s));
    static const double half_life[] = {14., 35., 70., 105.};
    s->alpha = pow(.5, 1. / half_life[mode]);
    s->last = NAN;
    for (int d = 0; d <= REACH; ++d)
        s->cost[d] = .30 * d + .15 * d * d;
}

/* First tied endpoint wins by the same tolerance as the NumPy reference.
 * Interpolate the concave local maximum, at most one BPM from its bin. */
static double readout(const double *v) {
    int best = 0;
    while (best < N - 1 && v[best] < -1e-11) ++best;
    double offset = 0.;
    if (best > 0 && best + 1 < N) {
        double curvature = 2 * v[best] - v[best - 1] - v[best + 1];
        if (curvature > 1e-10)
            offset = fmin(1., fmax(-1., (v[best + 1] - v[best - 1]) / curvature));
    }
    return 40. + 2. * best + offset;
}

PUBLIC double cd_push(void *mem, const double *z, double q) {
    PathState *s = (PathState *)mem;
    double lo = INFINITY, hi = -INFINITY;
    for (int j = 0; j < N; ++j) {
        if (z[j] < lo) lo = z[j];
        if (z[j] > hi) hi = z[j];
    }
    int valid = q > 0. && isfinite(hi) && hi - lo > 1e-10;
    if (!s->initialized && !valid) return NAN;

    double v[N], top = -INFINITY;
    for (int j = 0; j < N; ++j) {
        double previous = 0.;
        if (s->initialized) {
            previous = s->alpha * s->score[j];
            for (int d = 1; d <= REACH; ++d) {
                if (j >= d)
                    previous = fmax(previous, s->alpha * s->score[j - d] - s->cost[d]);
                if (j + d < N)
                    previous = fmax(previous, s->alpha * s->score[j + d] - s->cost[d]);
            }
        }
        double obs = valid ? q * fmax(-2.5, z[j] - hi) : 0.;
        v[j] = previous + obs;
        if (v[j] > top) top = v[j];
    }
    for (int j = 0; j < N; ++j)
        s->score[j] = v[j] - top;
    if (valid) {
        s->last = readout(s->score);
        s->initialized = 1;
    }
    return s->last;
}

PUBLIC void cd_run(void *mem, const double *z, const double *q, size_t n, double *out) {
    for (size_t i = 0; i < n; ++i)
        out[i] = cd_push(mem, z + i * N, q[i]);
}
