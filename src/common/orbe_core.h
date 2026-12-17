#ifndef OPTIMAL_BINNING_ORBE_CORE_H
#define OPTIMAL_BINNING_ORBE_CORE_H

#include <Rcpp.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/**
 * @file orbe_core.h
 * @brief Order-Restricted Bayesian Evidence (ORBE) binning: shared engine
 *
 * The feature is reduced to an ordered sequence of atoms (distinct values or
 * categories). A partition of the atoms into contiguous bins is scored by the
 * sum over its bins of a Beta-Binomial log score (leave-one-out predictive
 * or marginal likelihood), minus an optional penalty per additional bin. The
 * dynamic program maximizes this additive score exactly for every bin count,
 * with the minimum bin size, the number of bins and the shape of the
 * posterior WoE (monotone or unimodal) as constraints of the recursion. With
 * the evidence, the log prior of the partition, which depends only on its
 * number of bins, and the Bayes factor of the order restriction are added
 * afterwards to the best partition of each size.
 */

namespace OptimalBinning {
namespace orbe {

const double NEG_INF = -std::numeric_limits<double>::infinity();

// Shape imposed on the posterior WoE across bins.
enum class Shape { None, Ascending, Descending, Peak, Valley };

inline std::string shape_to_string(Shape s) {
  switch (s) {
    case Shape::Ascending: return "ascending";
    case Shape::Descending: return "descending";
    case Shape::Peak: return "peak";
    case Shape::Valley: return "valley";
    default: return "none";
  }
}

// Beta(a, b) prior with mean pi0 and `strength` pseudo-events of the minority
// class, so min(a, b) = strength and the prior is uniform when pi0 = 0.5.
inline void prior_parameters(double pi0, double strength, double& a, double& b) {
  const double minority = std::min(pi0, 1.0 - pi0);
  a = strength * pi0 / minority;
  b = strength * (1.0 - pi0) / minority;
}

// log(exp(x) + exp(y)) without overflow; -Inf is the log of zero.
inline double log_add(double x, double y) {
  if (x == NEG_INF) return y;
  if (y == NEG_INF) return x;
  const double m = std::max(x, y), d = std::fabs(x - y);
  // exp(-45) < 3e-20 is below half an ulp of m, so the sum rounds to m
  if (d > 45.0 && std::fabs(m) > 1.0) return m;
  return m + std::log1p(std::exp(-d));
}

/**
 * Log of the number of partitions of u atoms into at most k nonempty groups,
 * for k = 0..kmax (entry 0 is -Inf). Groups are runs of consecutive atoms
 * (contiguous = true; C(u - 1, i - 1) partitions into exactly i groups) or
 * any subsets (contiguous = false; Stirling numbers S(u, i)). The counts are
 * nondecreasing in k, so the prior 1 / count penalizes extra groups.
 */
inline std::vector<double> log_partitions_at_most(int u, int kmax, bool contiguous) {
  const size_t ks = static_cast<size_t>(std::max(kmax, 0));
  std::vector<double> exact(ks + 1, NEG_INF);
  if (contiguous) {
    for (int i = 1; i <= std::min(kmax, u); ++i) {
      exact[static_cast<size_t>(i)] = R::lchoose(u - 1.0, i - 1.0);
    }
  } else {
    // log S(n, i) by S(n, i) = i S(n - 1, i) + S(n - 1, i - 1), rows n = 1..u
    std::vector<double> next(ks + 1, NEG_INF);
    std::vector<double> log_i(ks + 1, 0.0);
    for (size_t i = 1; i <= ks; ++i) log_i[i] = std::log(static_cast<double>(i));
    exact[0] = 0.0;  // S(0, 0) = 1
    for (int n = 1; n <= u; ++n) {
      next[0] = NEG_INF;
      for (size_t i = 1; i <= ks; ++i) {
        const double stay = exact[i] == NEG_INF ? NEG_INF : log_i[i] + exact[i];
        next[i] = log_add(stay, exact[i - 1]);
      }
      exact.swap(next);
    }
    exact[0] = NEG_INF;
  }
  std::vector<double> out(ks + 1, NEG_INF);
  for (size_t i = 1; i <= ks; ++i) out[i] = log_add(out[i - 1], exact[i]);
  return out;
}

/**
 * f(base + c) for integer counts c, computed on first use and kept for the
 * counts below `limit`; the other counts are computed at every call.
 */
class CountTable {
  double (*f_)(double);
  double base_;
  std::vector<double> value_;  // NaN = not computed yet

public:
  CountTable(double (*f)(double), double base, double limit)
      : f_(f), base_(base),
        value_(static_cast<size_t>(limit), std::numeric_limits<double>::quiet_NaN()) {}

  double operator()(double c) {
    if (!(c < static_cast<double>(value_.size()))) return f_(base_ + c);
    double& v = value_[static_cast<size_t>(c)];
    if (std::isnan(v)) v = f_(base_ + c);
    return v;
  }
};

inline double lgamma_fn(double x) { return R::lgammafn(x); }
inline double digamma_fn(double x) { return R::digamma(x); }

// Leave-one-out log predictive score of a bin: every row is predicted from
// the posterior given the other rows of the bin.
inline double bin_log_predictive(double n, double e, double a, double b) {
  const double den = a + b + n - 1.0;
  double s = 0.0;
  if (e > 0.0) s += e * std::log((a + e - 1.0) / den);
  if (n - e > 0.0) s += (n - e) * std::log((b + (n - e - 1.0)) / den);
  return s;
}

// Beta(A, B) posteriors for which a bound or the monotonicity of the quantiles
// can replace an evaluation of R's functions: elsewhere qbeta() can warn that
// a quantile is not accurate, and the bounds lose precision.
inline bool regular_beta(double A, double B) { return A >= 1.0 && B >= 1.0 && A + B <= 1e9; }

/**
 * log x and log(1 - x) for the lower p-quantile x of Beta(A, B), accurate when
 * x is near 0 or 1. Near zero F(x) = x^A / (A B(A, B)) (1 + O(B x)), so
 * log x = (log p + log A + lbeta(A, B)) / A once B x is negligible; near one
 * the same expansion applies to 1 - x ~ Beta(B, A) at probability 1 - p.
 */
class BetaQuantile {
  double A_, B_, log_A_, log_B_, lbeta_;
  double small_x_, small_1mx_;  // log limits of the expansions
  double p_upper_;              // a probability whose quantile is above 1/2

  // The relative error |1 - shape| x of the expansion is below 1e-12 here
  static double small_limit(double other) {
    return std::log(1e-12) - std::log(std::max(1.0, std::fabs(1.0 - other)));
  }

public:
  BetaQuantile(double A, double B)
      : A_(A), B_(B), log_A_(std::log(A)), log_B_(std::log(B)), lbeta_(R::lbeta(A, B)),
        small_x_(small_limit(B)), small_1mx_(small_limit(A)),
        p_upper_(std::numeric_limits<double>::infinity()) {}

  void operator()(double p, double& log_x, double& log_1mx) {
    const double la = (std::log(p) + log_A_ + lbeta_) / A_;
    if (la < small_x_) {
      log_x = la;
      log_1mx = std::log1p(-std::exp(la));
      return;
    }
    const double lc = (std::log1p(-p) + log_B_ + lbeta_) / B_;
    if (lc < small_1mx_) {
      log_1mx = lc;
      log_x = std::log1p(-std::exp(lc));
      return;
    }
    // The quantile increases with p: above p_upper_ only 1 - x is needed
    if (p < p_upper_) {
      const double x = R::qbeta(p, A_, B_, 1, 0);
      if (x <= 0.5) {
        log_x = std::log(x);
        log_1mx = std::log1p(-x);
        return;
      }
      if (x > 0.5 + 1e-6 && regular_beta(A_, B_)) p_upper_ = p;
    }
    // 1 - x from the upper tail of Beta(B, A), without rounding x to 1
    const double r = R::qbeta(p, B_, A_, 0, 0);
    log_1mx = std::log(r);
    log_x = std::log1p(-r);
  }
};

// Posterior mean of logit(theta) for a bin: digamma(A) - digamma(B).
inline double posterior_logit(double n, double e, double a, double b) {
  return R::digamma(a + e) - R::digamma(b + (n - e));
}

// ---------------------------------------------------------------------------
// Posterior probability of an order among independent Beta(A_k, B_k) rates
// ---------------------------------------------------------------------------

// One step of the chain G_k(t) = integral_0^t G_{k-1}(u) dF_k(u), evaluated on
// the grid by the trapezoid rule in F_k (a Stieltjes sum).
inline void chain_step(const std::vector<double>& g_prev, const std::vector<double>& cdf,
                       std::vector<double>& g_out) {
  const size_t t = cdf.size();
  g_out.assign(t, 0.0);
  for (size_t l = 1; l < t; ++l) {
    g_out[l] = g_out[l - 1] + 0.5 * (g_prev[l - 1] + g_prev[l]) * (cdf[l] - cdf[l - 1]);
  }
}

/// Posterior CDFs of the bins on a common grid of quantiles
struct PosteriorGrid {
  std::vector<std::vector<double>> cdf;  // one per bin, on the sorted grid
  size_t size = 0;                       // points of the grid
};

/**
 * CDF of Beta(A, B) on an ascending grid in [0, 1]. The value is exactly 1 (0)
 * where the upper tail is far below the spacing of doubles at 1 (the lower tail
 * far below the smallest double), so those points are not evaluated. Away from
 * the mode the density f is monotone, hence P(X <= x) <= x f(x) below it and
 * P(X > x) <= (1 - x) f(x) above it, and both bounds shrink outward.
 */
inline void beta_cdf(const std::vector<double>& grid, double A, double B,
                     std::vector<double>& cdf) {
  const size_t t = grid.size();
  cdf.resize(t);
  size_t from = 0, to = t;  // points to evaluate
  if (regular_beta(A, B) && A + B > 2.0) {
    const double mode = (A - 1.0) / (A + B - 2.0), log_beta = R::lbeta(A, B);
    const auto begin = grid.begin(), end = grid.end();
    const auto split = std::lower_bound(begin, end, mode);
    from = static_cast<size_t>(std::partition_point(begin, split, [&](double x) {
      return A * std::log(x) + (B - 1.0) * std::log1p(-x) - log_beta < -800.0;
    }) - begin);
    to = static_cast<size_t>(std::partition_point(split, end, [&](double x) {
      return !((A - 1.0) * std::log(x) + B * std::log1p(-x) - log_beta < -46.0);
    }) - begin);
  }
  std::fill(cdf.begin(), cdf.begin() + static_cast<std::ptrdiff_t>(from), 0.0);
  for (size_t l = from; l < to; ++l) cdf[l] = R::pbeta(grid[l], A, B, 1, 0);
  std::fill(cdf.begin() + static_cast<std::ptrdiff_t>(to), cdf.end(), 1.0);
  cdf[0] = 0.0;
  cdf[t - 1] = 1.0;
}

inline PosteriorGrid posterior_grid(const std::vector<double>& A, const std::vector<double>& B) {
  const size_t k = A.size();
  // Common grid: 0, 1 and equally spaced quantiles of every posterior. The
  // quadrature error grows with k, so the grid is refined with it.
  const int per_bin = std::max(64, 16 * static_cast<int>(k));
  std::vector<double> grid;
  grid.reserve(k * static_cast<size_t>(per_bin) + 2);
  grid.push_back(0.0);
  grid.push_back(1.0);
  for (size_t i = 0; i < k; ++i) {
    BetaQuantile quantile(A[i], B[i]);
    for (int l = 0; l < per_bin; ++l) {
      double lq, l1q;
      quantile((l + 0.5) / per_bin, lq, l1q);
      const double q = std::exp(lq);
      if (q > 0.0 && q < 1.0) grid.push_back(q);
    }
  }
  std::sort(grid.begin(), grid.end());
  grid.erase(std::unique(grid.begin(), grid.end()), grid.end());

  PosteriorGrid out;
  out.size = grid.size();
  out.cdf.resize(k);
  for (size_t i = 0; i < k; ++i) beta_cdf(grid, A[i], B[i], out.cdf[i]);
  return out;
}

// Probability that the rates follow the shape, from their posterior CDFs; for
// Valley, the CDFs of 1 - theta, which turn it into a peak. For Peak and
// Valley the result is summed over the position of the mode, so it includes
// the monotone orders.
inline double order_probability(const PosteriorGrid& post, Shape shape) {
  const size_t k = post.cdf.size(), t = post.size;
  const std::vector<double> ones(t, 1.0);
  double prob = 0.0;

  if (shape == Shape::Ascending || shape == Shape::Descending) {
    std::vector<double> g = ones, g_next;
    for (size_t i = 0; i < k; ++i) {
      chain_step(g, post.cdf[shape == Shape::Ascending ? i : k - 1 - i], g_next);
      g.swap(g_next);
    }
    prob = g[t - 1];
  } else {
    // left[p]: P(theta_1 < ... < theta_p < t); right[p]: P(theta_K < ... < theta_p < t)
    std::vector<std::vector<double>> left(k + 1), right(k + 2);
    left[0] = ones;
    for (size_t p = 1; p <= k; ++p) chain_step(left[p - 1], post.cdf[p - 1], left[p]);
    right[k + 1] = ones;
    for (size_t p = k; p >= 1; --p) chain_step(right[p + 1], post.cdf[p - 1], right[p]);
    // Mode at bin p: both sides stay below theta_p
    for (size_t p = 1; p <= k; ++p) {
      const std::vector<double>& lo = left[p - 1];
      const std::vector<double>& hi = right[p + 1];
      const std::vector<double>& f = post.cdf[p - 1];
      for (size_t l = 1; l < t; ++l) {
        prob += 0.5 * (lo[l - 1] * hi[l - 1] + lo[l] * hi[l]) * (f[l] - f[l - 1]);
      }
    }
  }
  return std::min(1.0, std::max(0.0, prob));
}

// Same, from the Beta(A, B) posteriors of the bins.
inline double order_probability(const std::vector<double>& A, const std::vector<double>& B,
                                Shape shape) {
  if (A.size() <= 1 || shape == Shape::None) return 1.0;
  // theta -> 1 - theta turns a valley into a peak
  return order_probability(shape == Shape::Valley ? posterior_grid(B, A) : posterior_grid(A, B),
                           shape);
}

// ---------------------------------------------------------------------------
// Exact dynamic program
// ---------------------------------------------------------------------------

// Uninitialized array: every entry is written before it is read.
template <typename T>
std::unique_ptr<T[]> raw_array(size_t n) { return std::unique_ptr<T[]>(new T[n]); }

// Array that grows on demand and keeps its memory between uses; its entries
// are undefined after resize().
class Buffer {
  std::unique_ptr<double[]> data_;
  size_t size_ = 0;

public:
  double* resize(size_t n) {
    if (n > size_) {
      data_.reset();
      data_ = raw_array<double>(n);
      size_ = n;
    }
    return data_.get();
  }
};

// Tables of the shaped recursion, shared by successive fits.
struct DpWorkspace {
  Buffer best1, best2;
};

// Entries before row j of a lower triangle with rows of 1, 2, ... entries.
inline size_t tri(size_t j) { return j * (j + 1) / 2; }

/**
 * Order of the posterior logits of the candidate bins, as the recursion needs
 * it. The bins (h, i] that end at a boundary i are sorted by logit and split
 * into groups of equal logits; for every bin (i, j] that may follow them, the
 * groups below it and the groups not above it are counted.
 *
 * Two logits are compared through exp(digamma(a + e)) / exp(digamma(b + n - e)),
 * which needs no transcendental function for counts above a few dozen; when
 * the two ratios are too close to decide, the logits themselves are compared.
 */
class RateOrder {
  static constexpr size_t kSmall = 32;
  static constexpr double kMargin = 1e-9;  // relative, far above the error of a ratio

  const std::vector<double>* cum_n_ = nullptr;
  const std::vector<double>* cum_e_ = nullptr;
  double a_ = 0.0, b_ = 0.0;
  size_t w_ = 0;
  double small_a_[kSmall], small_b_[kSmall];
  std::unique_ptr<CountTable> psi_a_, psi_b_;

  // exp(digamma(x)) for x >= kSmall, relative error below 1e-13
  static double exp_digamma(double x) {
    const double y = x - 0.5, z = 1.0 / (y * y);
    return y * (1.0 + z * (1.0 / 24.0 + z * (-37.0 / 5760.0 + z * (10313.0 / 2903040.0))));
  }

  double ratio(size_t i, size_t j) const {
    const double e = (*cum_e_)[j] - (*cum_e_)[i];
    const double ne = ((*cum_n_)[j] - (*cum_n_)[i]) - e;
    const double top = e < kSmall ? small_a_[static_cast<size_t>(e)] : exp_digamma(a_ + e);
    const double bottom = ne < kSmall ? small_b_[static_cast<size_t>(ne)] : exp_digamma(b_ + ne);
    return top / bottom;
  }

  // posterior_logit() of the bin (i, j]
  double logit(size_t i, size_t j) {
    const double e = (*cum_e_)[j] - (*cum_e_)[i];
    const double n = (*cum_n_)[j] - (*cum_n_)[i];
    return (*psi_a_)(e) - (*psi_b_)(n - e);
  }

  // -1, 0 or 1 as the logit of (i, j] is below, equal to or above that of (k, l]
  int compare(double x, size_t i, size_t j, double y, size_t k, size_t l) {
    if (x < y * (1.0 - kMargin)) return -1;
    if (x > y * (1.0 + kMargin)) return 1;
    const double p = logit(i, j), q = logit(k, l);
    return p < q ? -1 : (p > q ? 1 : 0);
  }

public:
  static constexpr std::uint16_t kGroupStart = 0x8000;

  // Entry tri(i - 1) + t: t-th bin ending at boundary i, as its start h, with
  // kGroupStart set on the first bin of each group; h increases in a group.
  std::unique_ptr<std::uint16_t[]> perm;
  // Entry j * w + i: groups ending at i below / not above the bin (i, j].
  std::unique_ptr<std::uint16_t[]> below, upto;

  void build(const std::vector<double>& cum_n, const std::vector<double>& cum_e,
             double a, double b) {
    cum_n_ = &cum_n;
    cum_e_ = &cum_e;
    a_ = a;
    b_ = b;
    w_ = cum_n.size();
    const size_t u = w_ - 1;
    const double limit = std::min(cum_n[u] + 1.0, static_cast<double>(tri(u)) + 1.0);
    psi_a_.reset(new CountTable(digamma_fn, a, limit));
    psi_b_.reset(new CountTable(digamma_fn, b, limit));
    for (size_t c = 0; c < kSmall; ++c) {
      // Values near underflow lose precision: at 0 the logits are compared
      small_a_[c] = std::exp((*psi_a_)(static_cast<double>(c)));
      small_b_[c] = std::exp((*psi_b_)(static_cast<double>(c)));
      if (small_a_[c] < 1e-290) small_a_[c] = 0.0;
      if (small_b_[c] < 1e-290) small_b_[c] = 0.0;
    }
    perm = raw_array<std::uint16_t>(tri(u));
    below = raw_array<std::uint16_t>(w_ * w_);
    upto = raw_array<std::uint16_t>(w_ * w_);

    std::vector<double> key(w_);           // ratio of (h, i], by h
    std::vector<std::uint16_t> order;      // starts h, sorted by logit, then h
    std::vector<std::uint16_t> group(w_);  // first start of each group
    std::vector<double> group_key(w_);     // its ratio
    order.reserve(w_);
    for (size_t i = 1; i < u; ++i) {
      for (size_t h = 0; h < i; ++h) key[h] = ratio(h, i);
      auto less = [&](std::uint16_t x, std::uint16_t y) {
        const int c = compare(key[x], x, i, key[y], y, i);
        return c != 0 ? c < 0 : x < y;
      };
      // The order at i is close to the order at i - 1: insertion sort from it,
      // up to a number of moves, then a full sort
      order.push_back(static_cast<std::uint16_t>(i - 1));
      size_t moves = 0;
      const size_t budget = 8 * i;
      for (size_t t = 1; t < i && moves <= budget; ++t) {
        const std::uint16_t x = order[t];
        size_t s = t;
        while (s > 0 && less(x, order[s - 1])) { order[s] = order[s - 1]; --s; }
        order[s] = x;
        moves += t - s;
      }
      if (moves > budget) std::sort(order.begin(), order.end(), less);

      std::uint16_t* out = perm.get() + tri(i - 1);
      size_t groups = 0;
      for (size_t t = 0; t < i; ++t) {
        const std::uint16_t x = order[t];
        const bool start = t == 0 || compare(key[order[t - 1]], order[t - 1], i, key[x], x, i) != 0;
        if (start) { group[groups] = x; group_key[groups++] = key[x]; }
        out[t] = start ? static_cast<std::uint16_t>(x | kGroupStart) : x;
      }

      // Neighboring j have similar logits: search outward from the last position
      size_t at = 0;
      for (size_t j = i + 1; j <= u; ++j) {
        const double q = ratio(i, j);
        const double q_low = q * (1.0 - kMargin), q_high = q * (1.0 + kMargin);
        // Sign of logit(group g) - logit(i, j)
        auto side = [&](size_t g) {
          const double x = group_key[g];
          if (x < q_low) return -1;
          if (x > q_high) return 1;
          const double p = logit(group[g], i), r = logit(i, j);
          return p < r ? -1 : (p > r ? 1 : 0);
        };
        size_t lo = 0, hi = groups;  // groups [0, lo) are below, [hi, groups) are not
        size_t jump = 1;
        if (at < groups && side(at) < 0) {
          lo = at + 1;
          while (lo + jump <= groups && side(lo + jump - 1) < 0) { lo += jump; jump *= 2; }
          hi = std::min(groups, lo + jump - 1);
        } else {
          hi = at;
          while (hi >= jump && side(hi - jump) >= 0) { hi -= jump; jump *= 2; }
          lo = hi >= jump ? hi - jump + 1 : 0;
        }
        while (lo < hi) {
          const size_t mid = (lo + hi) / 2;
          if (side(mid) < 0) lo = mid + 1; else hi = mid;
        }
        at = lo;
        below[j * w_ + i] = static_cast<std::uint16_t>(lo);
        upto[j * w_ + i] = static_cast<std::uint16_t>(lo + (lo < groups && side(lo) == 0 ? 1 : 0));
      }
    }
  }
};

// Scores of the candidate bins (i, j], stored by j, with the first boundary
// that leaves fewer than n_min rows: bins (i, j] with i >= stop[j] are excluded.
struct BinScores {
  std::unique_ptr<double[]> value;  // entry tri(j - 1) + i, set for i < stop[j]
  std::vector<int> stop;

  BinScores(const std::vector<double>& cum_n, double n_min) : stop(cum_n.size(), 0) {
    size_t s = 0;
    for (size_t j = 1; j < cum_n.size(); ++j) {
      while (s < j && cum_n[j] - cum_n[s] >= n_min) ++s;
      stop[j] = static_cast<int>(s);
    }
    value = raw_array<double>(tri(cum_n.size() - 1));
  }
  const double* column(int j) const { return value.get() + tri(static_cast<size_t>(j) - 1); }
  double* column(int j) { return value.get() + tri(static_cast<size_t>(j) - 1); }
};

// Best additive score and bin ends (atom prefix indices) for every bin count.
struct DpResult {
  std::vector<double> best;            // best[k], NEG_INF when infeasible
  std::vector<std::vector<int>> ends;  // ends[k]: k increasing indices, last = u
};

/**
 * The dynamic program without a shape. Every bin may follow (h, i], so the
 * state is the last boundary alone. Time O(kmax u^2).
 */
inline DpResult run_dp_free(int u, int kmax, const BinScores& score) {
  const size_t w = static_cast<size_t>(u) + 1;
  DpResult out;
  out.best.assign(static_cast<size_t>(kmax) + 1, NEG_INF);
  out.ends.resize(static_cast<size_t>(kmax) + 1);

  // prev[i]: best partition of atoms 1..i into k - 1 bins
  std::vector<double> prev(w, NEG_INF), cur(w, NEG_INF), sum(w);
  std::vector<std::vector<int>> back(static_cast<size_t>(kmax) + 1);
  for (int j = 1; j <= u; ++j) {
    // NaN scores are never selected as predecessors
    if (score.stop[static_cast<size_t>(j)] > 0 && score.column(j)[0] > NEG_INF) {
      prev[static_cast<size_t>(j)] = score.column(j)[0];
    }
  }
  if (score.stop[static_cast<size_t>(u)] > 0) out.best[1] = score.column(u)[0];
  int last_layer = 1;
  for (int k = 2; k <= kmax; ++k) {
    const size_t ks = static_cast<size_t>(k);
    back[ks].assign(w, -1);
    std::fill(cur.begin(), cur.end(), NEG_INF);
    bool any = false;
    // The last layer is read at the last boundary only
    for (int j = k == kmax ? u : k; j <= u; ++j) {
      const double* f = score.column(j);
      const int from = k - 1, to = score.stop[static_cast<size_t>(j)];
      if (from >= to) continue;
      // Maximum in four lanes, then its first position
      double m0 = NEG_INF, m1 = NEG_INF, m2 = NEG_INF, m3 = NEG_INF;
      int i = from;
      for (; i + 3 < to; i += 4) {
        const double v0 = f[i] + prev[static_cast<size_t>(i)];
        const double v1 = f[i + 1] + prev[static_cast<size_t>(i) + 1];
        const double v2 = f[i + 2] + prev[static_cast<size_t>(i) + 2];
        const double v3 = f[i + 3] + prev[static_cast<size_t>(i) + 3];
        m0 = v0 > m0 ? v0 : m0;
        m1 = v1 > m1 ? v1 : m1;
        m2 = v2 > m2 ? v2 : m2;
        m3 = v3 > m3 ? v3 : m3;
      }
      for (; i < to; ++i) {
        const double v = f[i] + prev[static_cast<size_t>(i)];
        m0 = v > m0 ? v : m0;
      }
      m0 = m1 > m0 ? m1 : m0;
      m2 = m3 > m2 ? m3 : m2;
      m0 = m2 > m0 ? m2 : m0;
      if (!(m0 > NEG_INF)) continue;
      i = from;
      while (i + 1 < to && f[i] + prev[static_cast<size_t>(i)] != m0) ++i;
      cur[static_cast<size_t>(j)] = f[i] + prev[static_cast<size_t>(i)];
      back[ks][static_cast<size_t>(j)] = i;
      any = true;
    }
    if (!any) break;  // no partition with k bins, hence none with more
    last_layer = k;
    out.best[ks] = cur[static_cast<size_t>(u)];
    prev.swap(cur);
    Rcpp::checkUserInterrupt();
  }

  for (int k = 1; k <= last_layer; ++k) {
    const size_t ks = static_cast<size_t>(k);
    if (out.best[ks] == NEG_INF) continue;
    std::vector<int>& ends = out.ends[ks];
    ends.resize(ks);
    int j = u;
    for (int kk = k; kk >= 1; --kk) {
      ends[static_cast<size_t>(kk) - 1] = j;
      if (kk > 1) j = back[static_cast<size_t>(kk)][static_cast<size_t>(j)];
    }
  }
  return out;
}

/**
 * The dynamic program under a shape. State (i, j): the last bin holds atoms
 * i+1..j. A bin may follow (h, i] only when its posterior logit respects the
 * shape, so for every boundary i the bins ending there are visited in the
 * order of their logits, keeping the best score of the partitions that end
 * with them; the position of every bin (i, j] in that order is known from
 * RateOrder. All the bin counts advance together. Time O(kmax u^2).
 *
 * Phase 1: the logit still moves in its first direction. Phase 2 (unimodal
 * shapes): the direction has been reversed.
 */
class ShapedDp {
  const int u_;
  const size_t w_, layers_;  // layers_: bin counts 1..kmax - 1 can be extended
  const bool two_phases_, up_;
  const BinScores& score_;
  const RateOrder& order_;
  const std::uint16_t *pos1_, *pos2_;  // position of (i, j], entry j * w + i
  // Best score by boundary i, position and bin count, for a following bin in
  // phase 1 (over the bins it may follow without turning) and in phase 2
  double *best1_, *best2_;

  size_t row(size_t i, size_t pos) const { return (tri(i) + pos) * layers_; }

  // run[c] = max(run[c], f + from[c]); NaN scores never win
  static void raise(double* run, const double* from, double f, size_t n) {
    size_t c = 0;
    for (; c + 4 <= n; c += 4) {
      const double v0 = f + from[c], v1 = f + from[c + 1];
      const double v2 = f + from[c + 2], v3 = f + from[c + 3];
      const double r0 = run[c], r1 = run[c + 1], r2 = run[c + 2], r3 = run[c + 3];
      run[c] = v0 > r0 ? v0 : r0;
      run[c + 1] = v1 > r1 ? v1 : r1;
      run[c + 2] = v2 > r2 ? v2 : r2;
      run[c + 3] = v3 > r3 ? v3 : r3;
    }
    for (; c < n; ++c) {
      const double v = f + from[c];
      run[c] = v > run[c] ? v : run[c];
    }
  }

  // Adds the partitions that end with the bin (h, i] to the running maxima.
  void visit(double* run, int i, int h, bool turned) const {
    if (h >= score_.stop[static_cast<size_t>(i)]) return;
    const double f = score_.column(i)[h];
    if (h == 0) {
      if (f > run[0]) run[0] = f;  // a single bin
      return;
    }
    const size_t hs = static_cast<size_t>(h), cell = static_cast<size_t>(i) * w_ + hs;
    raise(run + 1, best1_ + row(hs, pos1_[cell]), f, layers_ - 1);
    if (turned) raise(run + 1, best2_ + row(hs, pos2_[cell]), f, layers_ - 1);
  }

  // Maxima over the groups before each position, from the lowest logit up.
  void sweep_up(int i, bool turned, double* out) const {
    const std::uint16_t* perm = order_.perm.get() + tri(static_cast<size_t>(i) - 1);
    std::vector<double> run(layers_, NEG_INF);
    for (int t = 0; t < i; ++t) {
      if (perm[t] & RateOrder::kGroupStart) {
        std::copy(run.begin(), run.end(), out);
        out += layers_;
      }
      visit(run.data(), i, perm[t] & ~RateOrder::kGroupStart, turned);
    }
    std::copy(run.begin(), run.end(), out);
  }

  // Maxima over the groups from each position on, from the highest logit down.
  void sweep_down(int i, bool turned, double* out) const {
    const std::uint16_t* perm = order_.perm.get() + tri(static_cast<size_t>(i) - 1);
    size_t groups = 0;
    for (int t = 0; t < i; ++t) groups += perm[t] >> 15;
    out += groups * layers_;
    std::vector<double> run(layers_, NEG_INF);
    std::copy(run.begin(), run.end(), out);
    for (int t = i; t-- > 0;) {
      visit(run.data(), i, perm[t] & ~RateOrder::kGroupStart, turned);
      if (perm[t] & RateOrder::kGroupStart) {
        out -= layers_;
        std::copy(run.begin(), run.end(), out);
      }
    }
  }

  // Score of the best partition into k bins ending with (h, i], in a phase.
  double value(size_t k, int h, int i, int phase) const {
    if (h >= score_.stop[static_cast<size_t>(i)]) return NEG_INF;
    const double f = score_.column(i)[h];
    if (k == 1) return h == 0 && phase == 1 ? f : NEG_INF;
    if (h == 0) return NEG_INF;
    const size_t hs = static_cast<size_t>(h), cell = static_cast<size_t>(i) * w_ + hs;
    return f + (phase == 1 ? best1_[row(hs, pos1_[cell]) + k - 2]
                           : best2_[row(hs, pos2_[cell]) + k - 2]);
  }

  /**
   * Last bin (h, i] of the best partition of atoms 1..i into k bins that the
   * bin (i, j] may follow; `phase` is the one of (i, j], then of (h, i]. Equal
   * scores: first group visited from the far end of the order; in a group,
   * phase 2 by decreasing h, then phase 1 by increasing h.
   */
  int predecessor(size_t k, int i, int j, int& phase) const {
    const std::uint16_t* perm = order_.perm.get() + tri(static_cast<size_t>(i) - 1);
    const size_t is = static_cast<size_t>(i), cell = static_cast<size_t>(j) * w_ + is;
    const bool turned = phase == 2, upward = turned ? !up_ : up_;
    const double target = turned ? best2_[row(is, pos2_[cell]) + k - 1]
                                 : best1_[row(is, pos1_[cell]) + k - 1];
    int from = upward ? 0 : i;  // end of the groups already visited
    while (upward ? from < i : from > 0) {
      int first = from, last = from;  // the group is [first, last)
      if (upward) {
        do ++last; while (last < i && !(perm[last] & RateOrder::kGroupStart));
      } else {
        do --first; while (!(perm[first] & RateOrder::kGroupStart));
      }
      if (turned) {
        for (int t = last; t-- > first;) {
          const int h = perm[t] & ~RateOrder::kGroupStart;
          if (value(k, h, i, 2) == target) return h;
        }
      }
      for (int t = first; t < last; ++t) {
        const int h = perm[t] & ~RateOrder::kGroupStart;
        if (value(k, h, i, 1) == target) { phase = 1; return h; }
      }
      from = upward ? last : first;
    }
    throw std::logic_error("ORBE: partition not recovered.");
  }

public:
  ShapedDp(int u, int kmax, const BinScores& score, const RateOrder& order, Shape shape)
      : u_(u), w_(static_cast<size_t>(u) + 1), layers_(static_cast<size_t>(std::max(kmax - 1, 1))),
        two_phases_(shape == Shape::Peak || shape == Shape::Valley),
        up_(shape == Shape::Ascending || shape == Shape::Peak), score_(score), order_(order),
        pos1_(up_ ? order.below.get() : order.upto.get()),
        pos2_(up_ ? order.upto.get() : order.below.get()), best1_(nullptr), best2_(nullptr) {}

  DpResult run(int kmax, DpWorkspace& work) {
    DpResult out;
    const size_t ks = static_cast<size_t>(kmax);
    out.best.assign(ks + 1, NEG_INF);
    out.ends.resize(ks + 1);
    if (score_.stop[static_cast<size_t>(u_)] > 0) out.best[1] = score_.column(u_)[0];
    if (out.best[1] != NEG_INF) out.ends[1] = {u_};
    if (kmax < 2) return out;

    const size_t cells = tri(static_cast<size_t>(u_)) * layers_;
    best1_ = work.best1.resize(cells);
    if (two_phases_) best2_ = work.best2.resize(cells);
    for (int i = 1; i < u_; ++i) {
      double* out1 = best1_ + row(static_cast<size_t>(i), 0);
      if (up_) sweep_up(i, false, out1); else sweep_down(i, false, out1);
      if (two_phases_) {
        double* out2 = best2_ + row(static_cast<size_t>(i), 0);
        if (up_) sweep_down(i, true, out2); else sweep_up(i, true, out2);
      }
      if (i % 128 == 0) Rcpp::checkUserInterrupt();
    }

    // Best partition of all the atoms into k bins, and its bin ends
    for (size_t k = 2; k <= ks; ++k) {
      int i = -1, phase = 1;
      for (int h = static_cast<int>(k) - 1; h < u_; ++h) {
        for (int p = 1; p <= (two_phases_ ? 2 : 1); ++p) {
          const double v = value(k, h, u_, p);
          if (v > out.best[k]) { out.best[k] = v; i = h; phase = p; }
        }
      }
      if (i < 0) continue;
      std::vector<int>& ends = out.ends[k];
      ends.resize(k);
      ends[k - 1] = u_;
      for (size_t kk = k - 1, j = static_cast<size_t>(u_); kk >= 1; --kk) {
        ends[kk - 1] = i;
        if (kk == 1) break;
        const int h = predecessor(kk, i, static_cast<int>(j), phase);
        j = static_cast<size_t>(i);
        i = h;
      }
    }
    return out;
  }
};

// Best partitions under a shape; `order` is read only when there is one.
inline DpResult run_dp(int u, int kmax, const BinScores& score, const RateOrder& order,
                       Shape shape, DpWorkspace& work) {
  if (shape == Shape::None) return run_dp_free(u, kmax, score);
  return ShapedDp(u, kmax, score, order, shape).run(kmax, work);
}

// ---------------------------------------------------------------------------
// Model selection across bin counts and shapes
// ---------------------------------------------------------------------------

struct Fit {
  std::vector<int> ends;           // bin ends as atom prefix indices
  Shape shape = Shape::None;       // shape of the selected model
  double log_score = NEG_INF;      // score of the selected partition
  double order_probability = 1.0;  // posterior probability of the shape
  std::vector<double> score_by_k;  // score of the best partition of each size
  bool shape_dropped = false;      // two bins without a shape, for min_bins
};

// Standard error of the difference between the leave-one-out log predictive
// scores of two partitions of the same atoms, from the row-wise differences.
inline double predictive_se(const std::vector<double>& cum_n, const std::vector<double>& cum_e,
                            const std::vector<int>& ends_x, const std::vector<int>& ends_y,
                            double a, double b) {
  const size_t u = cum_n.size() - 1;
  // Log predictive probability of an event and of a non-event, per atom
  auto row_scores = [&](const std::vector<int>& ends, std::vector<double>& ev,
                        std::vector<double>& ne) {
    ev.assign(u, 0.0);
    ne.assign(u, 0.0);
    int lo = 0;
    for (int hi : ends) {
      const double n = cum_n[static_cast<size_t>(hi)] - cum_n[static_cast<size_t>(lo)];
      const double e = cum_e[static_cast<size_t>(hi)] - cum_e[static_cast<size_t>(lo)];
      const double den = a + b + n - 1.0;
      const double l1 = e > 0.0 ? std::log((a + e - 1.0) / den) : 0.0;
      const double l0 = n - e > 0.0 ? std::log((b + (n - e - 1.0)) / den) : 0.0;
      for (int t = lo; t < hi; ++t) {
        ev[static_cast<size_t>(t)] = l1;
        ne[static_cast<size_t>(t)] = l0;
      }
      lo = hi;
    }
  };
  std::vector<double> ev_x, ne_x, ev_y, ne_y;
  row_scores(ends_x, ev_x, ne_x);
  row_scores(ends_y, ev_y, ne_y);

  const double tot = cum_n[u];
  if (tot < 2.0) return 0.0;
  // Two passes over the rows (weighted by atom counts): mean, then squared
  // deviations, which avoids the cancellation of sum_sq - sum^2 / N.
  double sum = 0.0;
  for (size_t t = 0; t < u; ++t) {
    const double n = cum_n[t + 1] - cum_n[t], e = cum_e[t + 1] - cum_e[t];
    sum += e * (ev_x[t] - ev_y[t]) + (n - e) * (ne_x[t] - ne_y[t]);
  }
  const double mean = sum / tot;
  double ss = 0.0;
  for (size_t t = 0; t < u; ++t) {
    const double n = cum_n[t + 1] - cum_n[t], e = cum_e[t + 1] - cum_e[t];
    const double d1 = ev_x[t] - ev_y[t] - mean, d0 = ne_x[t] - ne_y[t] - mean;
    ss += e * d1 * d1 + (n - e) * d0 * d0;
  }
  return std::sqrt(tot * ss / (tot - 1.0));
}

// Beta(A, B) posteriors of the bins of a partition.
inline void bin_posteriors(const std::vector<double>& cum_n, const std::vector<double>& cum_e,
                           const std::vector<int>& ends, double a, double b,
                           std::vector<double>& A, std::vector<double>& B) {
  A.clear();
  B.clear();
  size_t lo = 0;
  for (int end : ends) {
    const size_t hi = static_cast<size_t>(end);
    const double n = cum_n[hi] - cum_n[lo], e = cum_e[hi] - cum_e[lo];
    A.push_back(a + e);
    B.push_back(b + (n - e));
    lo = hi;
  }
}

/// Order probabilities of partitions, keeping the last posterior CDFs of each
/// size: shapes often share the partition, and then they share the CDFs.
class OrderProbability {
  struct Entry {
    std::vector<int> ends;
    PosteriorGrid grid;
  };
  static constexpr size_t kKeep = 20;  // sizes whose CDFs are kept (about 1 MB each)

  const std::vector<double>& cum_n_;
  const std::vector<double>& cum_e_;
  double a_, b_;
  std::vector<Entry> kept_;  // entry 2 k, or 2 k + 1 for the CDFs of 1 - theta

public:
  OrderProbability(const std::vector<double>& cum_n, const std::vector<double>& cum_e, double a,
                   double b)
      : cum_n_(cum_n), cum_e_(cum_e), a_(a), b_(b), kept_(2 * kKeep + 2) {}

  double operator()(const std::vector<int>& ends, Shape shape) {
    const size_t k = ends.size();
    if (k <= 1 || shape == Shape::None) return 1.0;
    std::vector<double> A, B;
    if (k > kKeep) {
      bin_posteriors(cum_n_, cum_e_, ends, a_, b_, A, B);
      return order_probability(A, B, shape);
    }
    const bool mirror = shape == Shape::Valley;
    Entry& entry = kept_[2 * k + (mirror ? 1 : 0)];
    if (entry.ends != ends) {
      bin_posteriors(cum_n_, cum_e_, ends, a_, b_, A, B);
      entry.grid = mirror ? posterior_grid(B, A) : posterior_grid(A, B);
      entry.ends = ends;
    }
    return order_probability(entry.grid, shape);
  }
};

// Partitions of one shape, by bin count k (entry k).
struct Candidates {
  DpResult dp;
  std::vector<double> total;   // penalized score; NA when there is no partition
  std::vector<double> factor;  // minus the log prior mass of the order
  std::vector<double> prob;    // order probability; NA until it is computed
  bool dropped = false;        // cannot be selected
};

/**
 * Adds the log Bayes factor of the order restriction to the scores. Only the
 * scores of the selected shape are reported, and the factor is largest when the
 * posterior probability of the order is 1, so a shape is dropped as soon as
 * this bound leaves it below a score already reached by another one.
 */
inline void add_order_factors(std::vector<Candidates>& cand, const std::vector<Shape>& shapes,
                              int min_bins, OrderProbability& probability) {
  // Bounds compare scores of in-range bin counts, when there are any
  bool in_range = false, finite = true;
  for (const Candidates& c : cand) {
    for (size_t k = 1; k < c.total.size(); ++k) {
      if (ISNA(c.total[k])) continue;
      if (static_cast<int>(k) >= min_bins) in_range = true;
      if (!std::isfinite(c.total[k])) finite = false;
    }
  }
  const bool bounded = in_range && finite;

  // Bin counts of each shape by decreasing bound, and shapes by their best bound
  struct Plan { size_t shape; double bound; std::vector<size_t> ks; };
  std::vector<Plan> plans;
  auto bound_of = [&](size_t s, size_t k) {
    return k > 1 ? cand[s].total[k] + (0.0 + cand[s].factor[k]) : cand[s].total[k];
  };
  for (size_t s = 0; s < cand.size(); ++s) {
    Plan plan{s, NEG_INF, {}};
    for (size_t k = 1; k < cand[s].total.size(); ++k) {
      if (ISNA(cand[s].total[k])) continue;
      plan.ks.push_back(k);
      if (static_cast<int>(k) >= min_bins) plan.bound = std::max(plan.bound, bound_of(s, k));
    }
    if (bounded) {
      // Counts below min_bins last: they cannot decide
      std::stable_sort(plan.ks.begin(), plan.ks.end(), [&](size_t x, size_t y) {
        const bool in_x = static_cast<int>(x) >= min_bins, in_y = static_cast<int>(y) >= min_bins;
        if (in_x != in_y) return in_x;
        return bound_of(s, x) > bound_of(s, y);
      });
    }
    plans.push_back(plan);
  }
  if (bounded) {
    std::stable_sort(plans.begin(), plans.end(),
                     [](const Plan& x, const Plan& y) { return x.bound > y.bound; });
  }

  double reached = NEG_INF;  // best in-range score so far
  for (const Plan& plan : plans) {
    Candidates& c = cand[plan.shape];
    double own = NEG_INF;  // best in-range score of this shape
    for (size_t k : plan.ks) {
      const bool counts = static_cast<int>(k) >= min_bins;
      if (bounded) {
        const double open = counts ? bound_of(plan.shape, k) : NEG_INF;
        if (std::max(own, open) < reached) { c.dropped = true; break; }
      }
      if (k > 1) {
        if (ISNA(c.prob[k])) c.prob[k] = probability(c.dp.ends[k], shapes[plan.shape]);
        c.total[k] += std::log(std::max(c.prob[k], 1e-300)) + c.factor[k];
      }
      if (counts) own = std::max(own, c.total[k]);
    }
    if (!c.dropped) reached = std::max(reached, own);
  }
}

/**
 * Best partition for a fixed minimum bin size (see fit()).
 *
 * @param order order of the posterior logits of the candidate bins, built when
 *   some shape is not None
 * @param work memory kept between fits
 * @param cum_n,cum_e prefix sums of rows and events over the atoms (size u + 1)
 * @param n_min minimum number of rows in a bin
 * @param shapes candidate shapes, each with prior probability 1 / shapes.size()
 * @param order_factor add the Bayes factor of the order restriction; used only
 *   with the evidence, where it is a ratio of marginal likelihoods
 * @param bin_penalty cost of each bin beyond the first, in log-score units
 * @param predictive score bins by leave-one-out prediction, else by evidence
 * @param se_rule with the predictive score, return the partition with the
 *   fewest bins whose score is within se_rule standard errors of the best
 *   (one-standard-error rule; 0 = best)
 * @param log_prior_k with the evidence, minus the log prior weight of a
 *   partition with k bins, subtracted from its score (entry k; empty = none)
 */
inline Fit fit_at(const RateOrder& order, DpWorkspace& work, const std::vector<double>& cum_n,
                  const std::vector<double>& cum_e,
                  int min_bins, int max_bins, double n_min, double a, double b,
                  const std::vector<Shape>& shapes, bool order_factor,
                  double bin_penalty, bool predictive, double se_rule,
                  const std::vector<double>& log_prior_k) {
  const int u = static_cast<int>(cum_n.size()) - 1;
  const int kmax = std::min(max_bins, u);

  // Score of every candidate bin (i, j]
  BinScores score(cum_n, n_min);
  if (predictive) {
    for (int j = 1; j <= u; ++j) {
      double* f = score.column(j);
      const size_t js = static_cast<size_t>(j);
      for (int i = 0; i < score.stop[js]; ++i) {
        const size_t is = static_cast<size_t>(i);
        f[i] = bin_log_predictive(cum_n[js] - cum_n[is], cum_e[js] - cum_e[is], a, b);
      }
    }
  } else {
    // Log marginal likelihood of the 0/1 sequence of a bin with n rows and e events
    const double c0 = R::lgammafn(a + b) - R::lgammafn(a) - R::lgammafn(b);
    const double limit = std::min(cum_n.back() + 1.0,
                                  static_cast<double>(tri(static_cast<size_t>(u))) + 1.0);
    CountTable lg_a(lgamma_fn, a, limit), lg_b(lgamma_fn, b, limit), lg_ab(lgamma_fn, a + b, limit);
    for (int j = 1; j <= u; ++j) {
      double* f = score.column(j);
      const size_t js = static_cast<size_t>(j);
      for (int i = 0; i < score.stop[js]; ++i) {
        const size_t is = static_cast<size_t>(i);
        const double n = cum_n[js] - cum_n[is], e = cum_e[js] - cum_e[is];
        f[i] = lg_a(e) + lg_b(n - e) - lg_ab(n) + c0;
      }
    }
  }

  // Candidates of every shape, by bin count
  std::vector<Candidates> cand(shapes.size());
  for (size_t s = 0; s < shapes.size(); ++s) {
    Candidates& c = cand[s];
    c.dp = run_dp(u, kmax, score, order, shapes[s], work);
    c.total.assign(static_cast<size_t>(kmax) + 1, NA_REAL);
    c.factor.assign(static_cast<size_t>(kmax) + 1, 0.0);
    c.prob.assign(static_cast<size_t>(kmax) + 1, NA_REAL);
    for (int k = 1; k <= kmax; ++k) {
      const size_t ks = static_cast<size_t>(k);
      if (c.dp.best[ks] == NEG_INF) continue;
      c.total[ks] = c.dp.best[ks] - (k - 1.0) * bin_penalty;
      // Prior over partitions: depends on the partition only through k, so
      // the DP maximum of each size stays the maximum of the posterior
      if (!predictive && ks < log_prior_k.size()) c.total[ks] -= log_prior_k[ks];
      // Posterior over prior mass of the order cone: 1/k! for one
      // direction, 2^(k-1)/k! for a unimodal order; with several
      // candidate shapes each has prior 1/|shapes| (2/k! for auto).
      double log_prior_mass = -R::lgammafn(k + 1.0);
      if (shapes[s] == Shape::Peak || shapes[s] == Shape::Valley) {
        log_prior_mass += (k - 1.0) * M_LN2;
      }
      if (shapes.size() > 1) log_prior_mass += std::log(static_cast<double>(shapes.size()));
      c.factor[ks] = -log_prior_mass;
    }
  }

  OrderProbability probability(cum_n, cum_e, a, b);
  // With a shape below about 0.04 or above about 1e9, qbeta() can warn that a
  // quantile is not accurate. The probability of every candidate is then
  // computed, in a fixed order, so that the warnings cover all of them and not
  // the selected partition alone.
  if (std::min(a, b) < 0.1 || a + b + cum_n.back() > 1e9) {
    std::vector<double> A, B;
    for (size_t s = 0; s < shapes.size(); ++s) {
      Shape shape = shapes[s];
      for (size_t k = 2; k < cand[s].total.size(); ++k) {
        if (ISNA(cand[s].total[k])) continue;
        bin_posteriors(cum_n, cum_e, cand[s].dp.ends[k], a, b, A, B);
        if (shapes[s] == Shape::Descending) {
          std::reverse(A.begin(), A.end());
          std::reverse(B.begin(), B.end());
          shape = Shape::Ascending;
        }
        cand[s].prob[k] = order_probability(A, B, shape);
      }
    }
  }
  // The order factor is a log Bayes factor: it belongs to the evidence only
  if (order_factor && !predictive && shapes[0] != Shape::None) {
    add_order_factors(cand, shapes, min_bins, probability);
  }

  // In-range bin counts win; below min_bins the largest count wins.
  size_t best_s = 0;
  int best_k = 0;
  bool best_in_range = false;
  for (size_t s = 0; s < shapes.size(); ++s) {
    if (cand[s].dropped) continue;
    for (int k = 1; k <= kmax; ++k) {
      const double total = cand[s].total[static_cast<size_t>(k)];
      if (ISNA(total)) continue;
      const bool in_range = k >= min_bins;
      bool better = false;
      if (best_k == 0) better = true;
      else if (in_range != best_in_range) better = in_range;
      else if (in_range) better = total > cand[best_s].total[static_cast<size_t>(best_k)];
      else better = k > best_k || (k == best_k &&
                                   total > cand[best_s].total[static_cast<size_t>(best_k)]);
      if (better) { best_s = s; best_k = k; best_in_range = in_range; }
    }
  }
  Fit best;
  if (best_k == 0) return best;

  // Coarsest partition statistically indistinguishable from the best one
  // (one-standard-error rule): scan the in-range bin counts upward.
  if (best_in_range && predictive && se_rule > 0.0) {
    const std::vector<int>& ref_ends = cand[best_s].dp.ends[static_cast<size_t>(best_k)];
    const double ref_total = cand[best_s].total[static_cast<size_t>(best_k)];
    const int ref_k = best_k;
    bool found = false;
    for (int k = std::max(min_bins, 1); k < ref_k && !found; ++k) {
      const size_t ks = static_cast<size_t>(k);
      // Shapes with a partition of k bins, by decreasing score
      std::vector<size_t> by_score;
      for (size_t s = 0; s < shapes.size(); ++s) {
        if (!ISNA(cand[s].total[ks])) by_score.push_back(s);
      }
      std::stable_sort(by_score.begin(), by_score.end(), [&](size_t x, size_t y) {
        return cand[x].total[ks] > cand[y].total[ks];
      });
      for (size_t s : by_score) {
        const double se = predictive_se(cum_n, cum_e, cand[s].dp.ends[ks], ref_ends, a, b);
        if (cand[s].total[ks] >= ref_total - se_rule * se) {
          best_s = s;
          best_k = k;
          found = true;
          break;
        }
      }
    }
  }

  best.ends = cand[best_s].dp.ends[static_cast<size_t>(best_k)];
  best.log_score = cand[best_s].total[static_cast<size_t>(best_k)];
  best.score_by_k.assign(cand[best_s].total.begin() + 1, cand[best_s].total.end());
  // A single bin has no shape
  if (best_k > 1) {
    best.shape = shapes[best_s];
    const double prob = cand[best_s].prob[static_cast<size_t>(best_k)];
    best.order_probability = ISNA(prob) ? probability(best.ends, best.shape) : prob;
  }
  return best;
}

// Largest k <= kmax for which some shape admits a partition into exactly k
// bins of at least n_min rows (1 when only the single bin is feasible).
inline int max_feasible_bins(const std::vector<double>& cum_n, const RateOrder& order,
                             DpWorkspace& work, int kmax, double n_min,
                             const std::vector<Shape>& shapes) {
  const int u = static_cast<int>(cum_n.size()) - 1;
  kmax = std::min(kmax, u);
  BinScores score(cum_n, n_min);
  std::fill(score.value.get(), score.value.get() + tri(static_cast<size_t>(u)), 0.0);
  int best = 1;
  for (Shape shape : shapes) {
    const DpResult dp = run_dp(u, kmax, score, order, shape, work);
    for (int k = kmax; k > best; --k) {
      if (dp.best[static_cast<size_t>(k)] > NEG_INF) { best = k; break; }
    }
    if (best == kmax) break;
  }
  return best;
}

// Largest integer minimum bin size in [lo, hi] at which kt bins are feasible
// (0 when none is). Lowering it only adds candidate bins, so feasibility is
// monotone and a binary search applies.
inline double largest_feasible_min_rows(const std::vector<double>& cum_n,
                                        const RateOrder& order, DpWorkspace& work, int kt,
                                        const std::vector<Shape>& shapes, double lo, double hi) {
  // The shape that succeeded last is tried first
  std::vector<Shape> tries = shapes;
  auto feasible = [&](double m) {
    for (size_t s = 0; s < tries.size(); ++s) {
      if (max_feasible_bins(cum_n, order, work, kt, m, {tries[s]}) == kt) {
        std::swap(tries[0], tries[s]);
        return true;
      }
    }
    return false;
  };
  hi = std::min(hi, std::floor(cum_n.back() / kt));  // kt bins of m rows need kt m rows
  if (hi < lo || !feasible(lo)) return 0.0;
  while (lo < hi) {
    const double mid = std::floor(0.5 * (lo + hi + 1.0));
    if (feasible(mid)) lo = mid; else hi = mid - 1.0;
  }
  return lo;
}

/**
 * Selects the partition: the best one over the shapes and the bin counts
 * between min_bins and max_bins, with at least n_min rows per bin. When that
 * gives fewer than kt = min(min_bins, u) bins, the minimum bin size yields:
 * k* is the largest count up to kt that a candidate shape admits at any size;
 * if it adds bins, the fit is redone with exactly k* bins at the largest
 * minimum size that admits them. The shape is kept, so it can leave fewer
 * than min_bins bins; only when it admits no split at all (tied posterior
 * logits, or a fixed direction against the data) and min_bins >= 2 is the
 * fit redone with two bins and no shape (shape_dropped). With min_bins = 1
 * nothing is relaxed.
 *
 * @param cum_n,cum_e prefix sums of rows and events over the atoms (size u + 1)
 * @param n_min minimum number of rows in a bin, an integer in [1, rows]
 * @param shapes candidate shapes, each with prior probability 1 / shapes.size()
 * @param order_factor add the Bayes factor of the order restriction; used only
 *   with the evidence, where it is a ratio of marginal likelihoods
 * @param bin_penalty cost of each bin beyond the first, in log-score units
 * @param predictive score bins by leave-one-out prediction, else by evidence
 * @param se_rule with the predictive score, return the partition with the
 *   fewest bins whose score is within se_rule standard errors of the best
 *   (one-standard-error rule; 0 = best)
 * @param log_prior_k with the evidence, minus the log prior weight of a
 *   partition with k bins, subtracted from its score (entry k; empty = none)
 */
inline Fit fit(const std::vector<double>& cum_n, const std::vector<double>& cum_e,
               int min_bins, int max_bins, double n_min, double a, double b,
               const std::vector<Shape>& shapes, bool order_factor,
               double bin_penalty, bool predictive, double se_rule,
               const std::vector<double>& log_prior_k = std::vector<double>()) {
  // Order of the posterior logits of the candidate bins, for every fit below
  RateOrder order;
  DpWorkspace work;
  if (std::any_of(shapes.begin(), shapes.end(), [](Shape s) { return s != Shape::None; })) {
    order.build(cum_n, cum_e, a, b);
  }
  Fit best = fit_at(order, work, cum_n, cum_e, min_bins, max_bins, n_min, a, b, shapes,
                    order_factor, bin_penalty, predictive, se_rule, log_prior_k);
  const int u = static_cast<int>(cum_n.size()) - 1;
  const int kt = std::min(std::min(min_bins, max_bins), u);
  const int k0 = static_cast<int>(best.ends.size());
  if (k0 >= kt) return best;

  // Scores by bin count keep their length; counts not refitted are NA
  const size_t len = best.score_by_k.size();
  auto pad = [len](Fit f) {
    f.score_by_k.resize(len, NA_REAL);
    return f;
  };

  // Most bins the shapes admit at any minimum size (one row per bin)
  const int k_star = max_feasible_bins(cum_n, order, work, kt, 1.0, shapes);
  if (k_star >= 2) {
    if (k_star <= k0) return best;  // relaxing the size adds no bin
    // The first fit had no k_star bins at n_min, so the search is below it
    const double m = largest_feasible_min_rows(cum_n, order, work, k_star, shapes, 1.0,
                                               n_min - 1.0);
    return pad(fit_at(order, work, cum_n, cum_e, k_star, k_star, m, a, b, shapes, order_factor,
                      bin_penalty, predictive, se_rule, log_prior_k));
  }
  // No shape admits two bins: two bins without a shape, at the largest size
  // that admits them (at least 1, since u >= 2 here)
  const std::vector<Shape> none = {Shape::None};
  const double m0 = largest_feasible_min_rows(cum_n, order, work, 2, none, 1.0, n_min);
  Fit out = pad(fit_at(order, work, cum_n, cum_e, 2, 2, std::max(m0, 1.0), a, b, none, order_factor,
                       bin_penalty, predictive, se_rule, log_prior_k));
  out.shape_dropped = true;
  return out;
}

// Largest number of atoms whose dynamic program tables stay near 80 MB. A fit
// with u atoms keeps at most min(max_bins, u) layers of (u + 1)^2 entries.
inline int atom_cap(int max_n_prebins, int max_bins, bool unimodal) {
  const double tables = unimodal ? 2.0 : 1.0;
  int cap = std::max(2, std::min(max_n_prebins, 1000));
  while (cap > 2) {
    const double layers = static_cast<double>(std::min(std::max(max_bins, 1), cap));
    if (tables * layers * (cap + 1.0) * (cap + 1.0) <= 2e7) break;
    --cap;
  }
  return cap;
}

/**
 * Atoms of ordered units (distinct values or categories) with row counts d_n:
 * every unit when there are at most cap of them, otherwise runs of adjacent
 * units of about sum(d_n) / cap rows. A dominant unit can absorb its
 * neighbors, so the largest atom of several units is then split where its
 * rows are best balanced, until there are min_atoms atoms (at most the units).
 * Returns one past the last unit of each atom.
 */
inline std::vector<size_t> group_atoms(const std::vector<double>& d_n, size_t cap,
                                       size_t min_atoms) {
  const size_t n_units = d_n.size();
  std::vector<double> pre(n_units + 1, 0.0);
  for (size_t i = 0; i < n_units; ++i) pre[i + 1] = pre[i] + d_n[i];
  std::vector<size_t> ends;
  if (n_units <= cap) {
    for (size_t i = 0; i < n_units; ++i) ends.push_back(i + 1);
    return ends;
  }
  const double step = pre[n_units] / static_cast<double>(cap);
  double next = step;
  for (size_t i = 0; i < n_units; ++i) {
    const double run_n = pre[i + 1];
    if (run_n >= next - 1e-9 || i + 1 == n_units) {
      ends.push_back(i + 1);
      while (next <= run_n + 1e-9) next += step;
    }
  }
  min_atoms = std::min(min_atoms, n_units);
  while (ends.size() < min_atoms) {
    // Largest atom with at least two units (first on ties)
    size_t pick = ends.size();
    double pick_rows = -1.0;
    for (size_t t = 0; t < ends.size(); ++t) {
      const size_t from = t == 0 ? 0 : ends[t - 1];
      const double rows = pre[ends[t]] - pre[from];
      if (ends[t] - from >= 2 && rows > pick_rows) { pick = t; pick_rows = rows; }
    }
    if (pick == ends.size()) break;
    // Boundary inside the atom with the most even split of its rows
    const size_t from = pick == 0 ? 0 : ends[pick - 1], to = ends[pick];
    size_t cut = from + 1;
    double gap = std::fabs(2.0 * pre[cut] - pre[from] - pre[to]);
    for (size_t c = from + 2; c < to; ++c) {
      const double g = std::fabs(2.0 * pre[c] - pre[from] - pre[to]);
      if (g < gap) { gap = g; cut = c; }
    }
    ends.insert(ends.begin() + static_cast<std::ptrdiff_t>(pick), cut);
  }
  return ends;
}

// Minimum rows in a bin; the tolerance absorbs the rounding of cutoff * n.
inline double min_bin_rows(double bin_cutoff, double tot_n) {
  return std::min(tot_n, std::max(1.0, std::ceil(bin_cutoff * tot_n - 1e-9)));
}

// ---------------------------------------------------------------------------
// Posterior summaries of the fitted bins
// ---------------------------------------------------------------------------

struct BinSummary {
  std::vector<double> woe, woe_se, woe_lower, woe_upper, iv, event_rate;
  double total_iv = 0.0;
  double total_iv_corrected = 0.0;
};


/**
 * Posterior-mean WoE digamma(A) - digamma(B) - logit(pi0), its posterior
 * standard deviation, an equal-tailed credible interval, and the plug-in IV
 * of the bins with its second-order sampling bias removed (bins held fixed).
 */
inline BinSummary summarize(const std::vector<double>& n, const std::vector<double>& e,
                            double a, double b, double level) {
  const size_t k = n.size();
  double tot_n = 0.0, tot_e = 0.0;
  for (size_t i = 0; i < k; ++i) { tot_n += n[i]; tot_e += e[i]; }
  const double tot_ne = tot_n - tot_e;
  const double logit0 = std::log(tot_e) - std::log(tot_ne);
  const double tail = 0.5 * (1.0 - level);

  BinSummary s;
  s.woe.resize(k); s.woe_se.resize(k); s.woe_lower.resize(k);
  s.woe_upper.resize(k); s.iv.resize(k); s.event_rate.resize(k);
  bool pure = false;
  for (size_t i = 0; i < k; ++i) {
    const double A = a + e[i], B = b + (n[i] - e[i]);
    s.woe[i] = R::digamma(A) - R::digamma(B) - logit0;
    s.woe_se[i] = std::sqrt(R::trigamma(A) + R::trigamma(B));
    // Logits of the Beta quantiles from log x and log(1 - x), so neither
    // limit is clamped when a quantile is within rounding of 0 or 1
    double lx, l1x;
    BetaQuantile quantile(A, B);
    quantile(tail, lx, l1x);
    s.woe_lower[i] = lx - l1x - logit0;
    quantile(1.0 - tail, lx, l1x);
    s.woe_upper[i] = lx - l1x - logit0;
    s.event_rate[i] = n[i] > 0.0 ? e[i] / n[i] : 0.0;
    const double p = e[i] / tot_e, q = (n[i] - e[i]) / tot_ne;
    s.iv[i] = (p - q) * s.woe[i];
    s.total_iv += s.iv[i];
    if (e[i] == 0.0 || n[i] - e[i] == 0.0) pure = true;
  }

  // Plug-in IV sum (p - q) log(p / q) of the bins and its second-order bias
  // sum (1 - p)(1 + q / p) / (2E) + (1 - q)(1 + p / q) / (2(N - E)), with the
  // bins fixed. A bin without events or non-events makes the plug-in
  // infinite, so then every count gets 1/2 added (normalized Jeffreys shares).
  const double add = pure ? 0.5 : 0.0;
  const double den_e = tot_e + add * k, den_ne = tot_ne + add * k;
  double raw = 0.0, bias = 0.0;
  for (size_t i = 0; i < k; ++i) {
    const double p = (e[i] + add) / den_e, q = (n[i] - e[i] + add) / den_ne;
    raw += (p - q) * (std::log(p) - std::log(q));
    bias += (1.0 - p) * (1.0 + q / p) / (2.0 * tot_e) +
            (1.0 - q) * (1.0 + p / q) / (2.0 * tot_ne);
  }
  // The true IV is non-negative, so the estimate is floored at zero
  s.total_iv_corrected = std::max(0.0, raw - bias);
  return s;
}

} // namespace orbe
} // namespace OptimalBinning

#endif // OPTIMAL_BINNING_ORBE_CORE_H
