// Dense input and output order is [update, x, y, z]. No scoring geometry here.
#include <cmath>
#include <cstdint>
#include <octomap/OcTree.h>
#include <vector>

namespace {
constexpr int X = 48, Y = 64, Z = 32, N = X * Y * Z;
using Byte = std::uint8_t;
struct Offset {
  int x, y, z;
  double w;
};
} // namespace

// A new tree per visit. Fuse already voxelized observations, without generating
// any extra free rays or updating the inner levels used for coarse queries.
extern "C" void octree(int frames, const std::int8_t *labels,
                       const Byte *protect, Byte *out) {
  octomap::OcTree tree(0.0125);
  std::vector<Byte> previous(N, 0);
  for (int t = 0; t < frames; t++) {
    for (int i = 0; i < N; i++) {
      int j = t * N + i;
      if (!labels[j]) {
        out[j] = previous[i];
        continue;
      }
      const octomap::OcTreeKey key(32768 + i / (Y * Z), 32768 + i / Z % Y,
                                   32768 + i % Z);
      const bool hit = labels[j] > 0;
      if (protect[j]) {
        // Preview the same leaf update but retain its old state. Clamping to
        // the library limits cannot change the side of the decision threshold.
        const auto *old = tree.search(key);
        const float updated =
            (old ? old->getLogOdds() : 0.f) +
            (hit ? tree.getProbHitLog() : tree.getProbMissLog());
        out[j] = updated >= tree.getOccupancyThresLog();
      } else {
        const auto *node = tree.updateNode(key, hit, true);
        out[j] = previous[i] = tree.isNodeOccupied(node);
      }
    }
  }
  tree.updateInnerOccupancy();
}

// Direct grid implementation of Doherty et al. (ICRA 2017), Eqs. 3-6, 9-10.
// The stencil only visits centers in the compact support of each observation.
extern "C" void kernel_map(int frames, const std::int8_t *labels,
                           const Byte *protect, Byte *out, double radius) {
  std::vector<Offset> offsets;
  const int r = std::ceil(radius) - 1;
  const double tau = 2 * std::acos(-1.0);
  for (int a = -r; a <= r; a++)
    for (int b = -r; b <= r; b++)
      for (int c = -r; c <= r; c++) {
        double u = std::sqrt(a * a + b * b + c * c) / radius;
        if (u < 1)
          offsets.push_back({a, b, c,
                             10 * ((2 + std::cos(tau * u)) * (1 - u) / 3 +
                                   std::sin(tau * u) / tau)});
      }
  std::vector<double> alpha(N, 0.001), beta(N, 0.001), delta_a(N), delta_b(N);
  for (int t = 0; t < frames; t++) {
    for (int i = 0; i < N; i++) {
      int observation = labels[t * N + i];
      if (!observation)
        continue;
      auto &d = observation > 0 ? delta_a : delta_b;
      int x = i / (Y * Z), y = i / Z % Y, z = i % Z;
      for (const auto &k : offsets) {
        if (unsigned(x + k.x) < X && unsigned(y + k.y) < Y &&
            unsigned(z + k.z) < Z)
          d[i + (k.x * Y + k.y) * Z + k.z] += k.w;
      }
    }
    for (int i = 0; i < N; i++) {
      double a = alpha[i] + delta_a[i], b = beta[i] + delta_b[i];
      double p = a / (a + b);
      out[t * N + i] = p > 0.5 && p * (1 - p) / (a + b + 1) < 0.05;
      if (!protect[t * N + i]) {
        alpha[i] = a;
        beta[i] = b;
      }
      delta_a[i] = delta_b[i] = 0;
    }
  }
}
