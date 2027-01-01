#include <mujoco/mujoco.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <algorithm>
#include <vector>

static_assert(sizeof(mjtNum) == sizeof(double));

struct PairGroup {
    int n;
    const std::int32_t* a;
    const std::int32_t* b;
    const double* limit;
    const std::uint8_t* inclusive;
    const double* threshold;
    const std::uint8_t* bounded;
};

extern "C" int kernel_version() {
    return mj_version();
}

extern "C" int native_sweep(
    const mjModel* m, mjData* d,
    int samples, const double* poses,
    const PairGroup* all,
    const PairGroup* moving,
    int* failed_sample,
    int* failed_index,
    double* distance
) {
    std::vector<int> candidates;
    candidates.reserve(std::max(all->n, moving->n));

    constexpr double eps =
        8 * std::numeric_limits<double>::epsilon();

    for (int i = 0; i < samples; ++i) {

        std::memcpy(
            d->qpos,
            poses + static_cast<std::size_t>(i) * m->nq,
            m->nq * sizeof(mjtNum)
        );

        mj_kinematics(m, d);

        const PairGroup& p = i == 0 ? *all : *moving;

        candidates.clear();

        for (int j = 0; j < p.n; ++j) {

            const mjtNum* x = d->geom_xpos + 3*p.a[j];
            const mjtNum* y = d->geom_xpos + 3*p.b[j];

            const double dx = x[0] - y[0];
            const double dy = x[1] - y[1];
            const double dz = x[2] - y[2];

            const double sep = (dx*dx + dy*dy) + dz*dz;

            if (!std::isfinite(sep))
                return 2;

            if (!p.bounded[j] ||
                sep <= p.threshold[j] +
                    eps*std::max({1., sep, p.threshold[j]}))
                candidates.push_back(j);
        }

        for (int j : candidates) {

            const double v = mj_geomDistance(
                m, d, p.a[j], p.b[j], 10., nullptr
            );

            if (!std::isfinite(v) ||
                v < p.limit[j] ||
                (p.inclusive[j] && v == p.limit[j])) {

                *failed_sample = i;
                *failed_index = j;
                *distance = v;

                return 1;
            }
        }
    }

    return 0;
}
