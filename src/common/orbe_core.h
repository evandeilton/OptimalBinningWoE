#ifndef OPTIMAL_BINNING_ORBE_CORE_H
#define OPTIMAL_BINNING_ORBE_CORE_H

#include <Rcpp.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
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
  const double m = std::max(x, y);
  return m + std::log1p(std::exp(-std::fabs(x - y)));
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
    exact[0] = 0.0;  // S(0, 0) = 1
    for (int n = 1; n <= u; ++n) {
      next[0] = NEG_INF;
      for (size_t i = 1; i <= ks; ++i) {
        const double stay = exact[i] == NEG_INF ? NEG_INF
                                                : std::log(static_cast<double>(i)) + exact[i];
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

// Log marginal likelihood of the 0/1 sequence of a bin with n rows and e
// events; c0 = lgamma(a + b) - lgamma(a) - lgamma(b).
inline double bin_log_evidence(double n, double e, double a, double b, double c0) {
  return R::lgammafn(a + e) + R::lgammafn(b + (n - e)) - R::lgammafn(a + b + n) + c0;
}

// Leave-one-out log predictive score of a bin: every row is predicted from
// the posterior given the other rows of the bin.
inline double bin_log_predictive(double n, double e, double a, double b) {
  const double den = a + b + n - 1.0;
  double s = 0.0;
  if (e > 0.0) s += e * std::log((a + e - 1.0) / den);
  if (n - e > 0.0) s += (n - e) * std::log((b + (n - e - 1.0)) / den);
  return s;
}

/**
 * log x and log(1 - x) for the lower p-quantile x of Beta(A, B), accurate when
 * x is near 0 or 1. Near zero F(x) = x^A / (A B(A, B)) (1 + O(B x)), so
 * log x = (log p + log A + lbeta(A, B)) / A once B x is negligible; near one
 * the same expansion applies to 1 - x ~ Beta(B, A) at probability 1 - p.
 */
inline void qbeta_log(double p, double A, double B, double& log_x, double& log_1mx) {
  // Use the expansion when its relative error |1 - shape| x is below 1e-12
  auto small = [](double lx, double other) {
    return lx < std::log(1e-12) - std::log(std::max(1.0, std::fabs(1.0 - other)));
  };
  const double la = (std::log(p) + std::log(A) + R::lbeta(A, B)) / A;
  if (small(la, B)) {
    log_x = la;
    log_1mx = std::log1p(-std::exp(la));
    return;
  }
  const double lc = (std::log1p(-p) + std::log(B) + R::lbeta(A, B)) / B;
  if (small(lc, A)) {
    log_1mx = lc;
    log_x = std::log1p(-std::exp(lc));
    return;
  }
  const double x = R::qbeta(p, A, B, 1, 0);
  if (x <= 0.5) {
    log_x = std::log(x);
    log_1mx = std::log1p(-x);
  } else {
    // 1 - x from the upper tail of Beta(B, A), without rounding x to 1
    const double r = R::qbeta(p, B, A, 0, 0);
    log_1mx = std::log(r);
    log_x = std::log1p(-r);
  }
}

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

// Probability that the rates follow the shape. For Peak and Valley the result
// is summed over the position of the mode, so it includes the monotone orders.
inline double order_probability(std::vector<double> A, std::vector<double> B, Shape shape) {
  const size_t k = A.size();
  if (k <= 1 || shape == Shape::None) return 1.0;
  if (shape == Shape::Descending) {
    std::reverse(A.begin(), A.end());
    std::reverse(B.begin(), B.end());
  }
  // theta -> 1 - theta turns a valley into a peak
  if (shape == Shape::Valley) std::swap(A, B);

  // Common grid: 0, 1 and equally spaced quantiles of every posterior. The
  // quadrature error grows with k, so the grid is refined with it.
  const int per_bin = std::max(64, 16 * static_cast<int>(k));
  std::vector<double> grid;
  grid.reserve(k * static_cast<size_t>(per_bin) + 2);
  grid.push_back(0.0);
  grid.push_back(1.0);
  for (size_t i = 0; i < k; ++i) {
    for (int l = 0; l < per_bin; ++l) {
      double lq, l1q;
      qbeta_log((l + 0.5) / per_bin, A[i], B[i], lq, l1q);
      const double q = std::exp(lq);
      if (q > 0.0 && q < 1.0) grid.push_back(q);
    }
  }
  std::sort(grid.begin(), grid.end());
  grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
  const size_t t = grid.size();

  // Posterior CDF of every bin on the grid
  std::vector<std::vector<double>> cdf(k, std::vector<double>(t));
  for (size_t i = 0; i < k; ++i) {
    for (size_t l = 0; l < t; ++l) cdf[i][l] = R::pbeta(grid[l], A[i], B[i], 1, 0);
    cdf[i][0] = 0.0;
    cdf[i][t - 1] = 1.0;
  }

  const std::vector<double> ones(t, 1.0);
  double prob = 0.0;

  if (shape == Shape::Ascending || shape == Shape::Descending) {
    std::vector<double> g = ones, g_next;
    for (size_t i = 0; i < k; ++i) {
      chain_step(g, cdf[i], g_next);
      g.swap(g_next);
    }
    prob = g[t - 1];
  } else {
    // left[p]: P(theta_1 < ... < theta_p < t); right[p]: P(theta_K < ... < theta_p < t)
    std::vector<std::vector<double>> left(k + 1), right(k + 2);
    left[0] = ones;
    for (size_t p = 1; p <= k; ++p) chain_step(left[p - 1], cdf[p - 1], left[p]);
    right[k + 1] = ones;
    for (size_t p = k; p >= 1; --p) chain_step(right[p + 1], cdf[p - 1], right[p]);
    // Mode at bin p: both sides stay below theta_p
    for (size_t p = 1; p <= k; ++p) {
      const std::vector<double>& lo = left[p - 1];
      const std::vector<double>& hi = right[p + 1];
      const std::vector<double>& f = cdf[p - 1];
      for (size_t l = 1; l < t; ++l) {
        prob += 0.5 * (lo[l - 1] * hi[l - 1] + lo[l] * hi[l]) * (f[l] - f[l - 1]);
      }
    }
  }
  return std::min(1.0, std::max(0.0, prob));
}

// ---------------------------------------------------------------------------
// Exact dynamic program
// ---------------------------------------------------------------------------

// Best additive score and bin ends (atom prefix indices) for every bin count.
struct DpResult {
  std::vector<double> best;            // best[k], NEG_INF when infeasible
  std::vector<std::vector<int>> ends;  // ends[k]: k increasing indices, last = u
};

struct Entry {
  double rate;  // sign-adjusted posterior logit of the previous bin
  double value; // best score of a partition ending with that bin
  int code;     // predecessor boundary (and phase, for unimodal shapes)
};

/**
 * State (i, j): the last bin holds atoms i+1..j. A bin may follow (h, i] only
 * when its posterior logit respects the shape, so the predecessors of every
 * boundary i are sorted by rate and queried by binary search on a running
 * maximum. Time O(kmax * u^2 * log u).
 *
 * @param mode 0 = no shape, 1 = increasing in sign * rate, 2 = peak in sign * rate
 */
inline DpResult run_dp(int u, int kmax, const std::vector<double>& score,
                       const std::vector<double>& rate, int mode, double sign) {
  const size_t w = static_cast<size_t>(u) + 1;
  auto ix = [w](int i, int j) { return static_cast<size_t>(i) * w + static_cast<size_t>(j); };

  DpResult out;
  out.best.assign(static_cast<size_t>(kmax) + 1, NEG_INF);
  out.ends.resize(static_cast<size_t>(kmax) + 1);

  // Phase U: still increasing. Phase D (unimodal only): already decreasing.
  std::vector<double> prev_u(w * w, NEG_INF), cur_u(w * w, NEG_INF);
  std::vector<double> prev_d, cur_d;
  if (mode == 2) {
    prev_d.assign(w * w, NEG_INF);
    cur_d.assign(w * w, NEG_INF);
  }
  std::vector<std::vector<int>> back_u(static_cast<size_t>(kmax) + 1);
  std::vector<std::vector<int>> back_d(static_cast<size_t>(kmax) + 1);
  std::vector<int> end_i(static_cast<size_t>(kmax) + 1, -1);
  std::vector<int> end_phase(static_cast<size_t>(kmax) + 1, 0);

  // One bin: atoms 1..j
  for (int j = 1; j <= u; ++j) prev_u[ix(0, j)] = score[ix(0, j)];
  out.best[1] = score[ix(0, u)];
  end_i[1] = 0;

  std::vector<Entry> ent_u, ent_d;
  std::vector<double> run_val;
  std::vector<int> run_code;
  auto by_rate = [](const Entry& x, const Entry& y) {
    if (x.rate != y.rate) return x.rate < y.rate;
    return x.code < y.code;
  };

  int last_layer = 1;
  for (int k = 2; k <= kmax; ++k) {
    const size_t ks = static_cast<size_t>(k);
    std::fill(cur_u.begin(), cur_u.end(), NEG_INF);
    back_u[ks].assign(w * w, -1);
    if (mode == 2) {
      std::fill(cur_d.begin(), cur_d.end(), NEG_INF);
      back_d[ks].assign(w * w, INT_MIN);
    }
    bool any = false;

    for (int i = k - 1; i < u; ++i) {
      // Partitions of atoms 1..i into k-1 bins, by their last bin (h, i]
      ent_u.clear();
      ent_d.clear();
      for (int h = 0; h < i; ++h) {
        const double vu = prev_u[ix(h, i)];
        const double r = sign * rate[ix(h, i)];
        if (vu > NEG_INF) {
          ent_u.push_back({r, vu, h});
          if (mode == 2) ent_d.push_back({r, vu, -(h + 1)});
        }
        if (mode == 2) {
          const double vd = prev_d[ix(h, i)];
          if (vd > NEG_INF) ent_d.push_back({r, vd, h});
        }
      }
      if (ent_u.empty() && ent_d.empty()) continue;

      if (mode == 0) {
        // No shape: every predecessor is admissible
        double bv = NEG_INF;
        int bc = -1;
        for (const Entry& e : ent_u) {
          if (e.value > bv) { bv = e.value; bc = e.code; }
        }
        for (int j = i + 1; j <= u; ++j) {
          const double f = score[ix(i, j)];
          if (f == NEG_INF) continue;
          cur_u[ix(i, j)] = f + bv;
          back_u[ks][ix(i, j)] = bc;
          any = true;
        }
        continue;
      }

      if (!ent_u.empty()) {
        // Running maximum over predecessors with a smaller rate
        std::sort(ent_u.begin(), ent_u.end(), by_rate);
        const size_t m = ent_u.size();
        run_val.assign(m, NEG_INF);
        run_code.assign(m, -1);
        for (size_t t = 0; t < m; ++t) {
          if (t == 0 || ent_u[t].value > run_val[t - 1]) {
            run_val[t] = ent_u[t].value;
            run_code[t] = ent_u[t].code;
          } else {
            run_val[t] = run_val[t - 1];
            run_code[t] = run_code[t - 1];
          }
        }
        for (int j = i + 1; j <= u; ++j) {
          const double f = score[ix(i, j)];
          if (f == NEG_INF) continue;
          const double q = sign * rate[ix(i, j)];
          // Entries strictly below q
          size_t lo = 0, hi = m;
          while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (ent_u[mid].rate < q) lo = mid + 1; else hi = mid;
          }
          if (lo == 0) continue;
          cur_u[ix(i, j)] = f + run_val[lo - 1];
          back_u[ks][ix(i, j)] = run_code[lo - 1];
          any = true;
        }
      }

      if (mode == 2 && !ent_d.empty()) {
        // Running maximum, from the right, over predecessors with a larger rate
        std::sort(ent_d.begin(), ent_d.end(), by_rate);
        const size_t m = ent_d.size();
        run_val.assign(m, NEG_INF);
        run_code.assign(m, INT_MIN);
        for (size_t t = m; t-- > 0;) {
          if (t == m - 1 || ent_d[t].value > run_val[t + 1]) {
            run_val[t] = ent_d[t].value;
            run_code[t] = ent_d[t].code;
          } else {
            run_val[t] = run_val[t + 1];
            run_code[t] = run_code[t + 1];
          }
        }
        for (int j = i + 1; j <= u; ++j) {
          const double f = score[ix(i, j)];
          if (f == NEG_INF) continue;
          const double q = sign * rate[ix(i, j)];
          // First entry strictly above q
          size_t lo = 0, hi = m;
          while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (ent_d[mid].rate <= q) lo = mid + 1; else hi = mid;
          }
          if (lo == m) continue;
          cur_d[ix(i, j)] = f + run_val[lo];
          back_d[ks][ix(i, j)] = run_code[lo];
          any = true;
        }
      }
    }

    if (!any) break;  // no partition with k bins, hence none with more
    last_layer = k;

    // Best partition of all u atoms into k bins
    for (int i = k - 1; i < u; ++i) {
      if (cur_u[ix(i, u)] > out.best[ks]) {
        out.best[ks] = cur_u[ix(i, u)];
        end_i[ks] = i;
        end_phase[ks] = 0;
      }
      if (mode == 2 && cur_d[ix(i, u)] > out.best[ks]) {
        out.best[ks] = cur_d[ix(i, u)];
        end_i[ks] = i;
        end_phase[ks] = 1;
      }
    }
    prev_u.swap(cur_u);
    if (mode == 2) prev_d.swap(cur_d);
    Rcpp::checkUserInterrupt();
  }

  // Recover the bin ends of every feasible bin count
  for (int k = 1; k <= last_layer; ++k) {
    const size_t ks = static_cast<size_t>(k);
    if (out.best[ks] == NEG_INF) continue;
    std::vector<int> ends(ks);
    int j = u, i = end_i[ks], phase = end_phase[ks];
    for (int kk = k; kk >= 1; --kk) {
      ends[static_cast<size_t>(kk) - 1] = j;
      if (kk == 1) break;
      int h;
      if (phase == 0) {
        h = back_u[static_cast<size_t>(kk)][ix(i, j)];
      } else {
        const int code = back_d[static_cast<size_t>(kk)][ix(i, j)];
        if (code < 0) { h = -(code + 1); phase = 0; } else { h = code; }
      }
      j = i;
      i = h;
    }
    out.ends[ks] = ends;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Model selection across bin counts and shapes
// ---------------------------------------------------------------------------

// DP mode and sign of a shape (see run_dp).
inline void shape_mode(Shape shape, int& mode, double& sign) {
  mode = 1;
  sign = 1.0;
  if (shape == Shape::None) mode = 0;
  if (shape == Shape::Peak || shape == Shape::Valley) mode = 2;
  if (shape == Shape::Descending || shape == Shape::Valley) sign = -1.0;
}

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

/**
 * Best partition for a fixed minimum bin size (see fit()).
 *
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
inline Fit fit_at(const std::vector<double>& cum_n, const std::vector<double>& cum_e,
                  int min_bins, int max_bins, double n_min, double a, double b,
                  const std::vector<Shape>& shapes, bool order_factor,
                  double bin_penalty, bool predictive, double se_rule,
                  const std::vector<double>& log_prior_k) {
  const int u = static_cast<int>(cum_n.size()) - 1;
  const int kmax = std::min(max_bins, u);
  const size_t w = static_cast<size_t>(u) + 1;
  const double c0 = R::lgammafn(a + b) - R::lgammafn(a) - R::lgammafn(b);

  // Score and posterior logit of every candidate bin (i, j]
  std::vector<double> score(w * w, NEG_INF), rate(w * w, 0.0);
  for (int i = 0; i < u; ++i) {
    for (int j = i + 1; j <= u; ++j) {
      const double n = cum_n[static_cast<size_t>(j)] - cum_n[static_cast<size_t>(i)];
      if (n < n_min) continue;
      const double e = cum_e[static_cast<size_t>(j)] - cum_e[static_cast<size_t>(i)];
      const size_t id = static_cast<size_t>(i) * w + static_cast<size_t>(j);
      score[id] = predictive ? bin_log_predictive(n, e, a, b)
                             : bin_log_evidence(n, e, a, b, c0);
      rate[id] = posterior_logit(n, e, a, b);
    }
  }

  const bool unknown_direction = shapes.size() > 1;
  // The order factor is a log Bayes factor: it belongs to the evidence only
  const bool add_order_factor = order_factor && !predictive;
  Fit best;
  bool have = false, best_in_range = false;
  int best_k = 0;
  // Candidates of every shape, by bin count
  std::vector<std::vector<double>> all_by_k, all_prob;
  std::vector<std::vector<std::vector<int>>> all_ends;

  for (Shape shape : shapes) {
    int mode;
    double sign;
    shape_mode(shape, mode, sign);

    const DpResult dp = run_dp(u, kmax, score, rate, mode, sign);
    std::vector<double> by_k(static_cast<size_t>(kmax), NA_REAL);
    std::vector<double> prob_k(static_cast<size_t>(kmax) + 1, 1.0);

    for (int k = 1; k <= kmax; ++k) {
      const size_t ks = static_cast<size_t>(k);
      if (dp.best[ks] == NEG_INF) continue;
      double total = dp.best[ks] - (k - 1.0) * bin_penalty;
      // Prior over partitions: depends on the partition only through k, so
      // the DP maximum of each size stays the maximum of the posterior
      if (!predictive && ks < log_prior_k.size()) total -= log_prior_k[ks];
      double prob = 1.0;

      if (k > 1 && shape != Shape::None) {
        // Posterior Beta parameters of the bins
        std::vector<double> A(ks), B(ks);
        int lo = 0;
        for (size_t t = 0; t < ks; ++t) {
          const int hi = dp.ends[ks][t];
          const double n = cum_n[static_cast<size_t>(hi)] - cum_n[static_cast<size_t>(lo)];
          const double e = cum_e[static_cast<size_t>(hi)] - cum_e[static_cast<size_t>(lo)];
          A[t] = a + e;
          B[t] = b + (n - e);
          lo = hi;
        }
        prob = order_probability(A, B, shape);
        if (add_order_factor) {
          // Posterior over prior mass of the order cone: 1/k! for one
          // direction, 2^(k-1)/k! for a unimodal order; with several
          // candidate shapes each has prior 1/|shapes| (2/k! for auto).
          double log_prior_mass = -R::lgammafn(k + 1.0);
          if (mode == 2) log_prior_mass += (k - 1.0) * M_LN2;
          if (unknown_direction) log_prior_mass += std::log(static_cast<double>(shapes.size()));
          total += std::log(std::max(prob, 1e-300)) - log_prior_mass;
        }
      }
      by_k[ks - 1] = total;
      prob_k[ks] = prob;

      // In-range bin counts win; below min_bins the largest count wins.
      const bool in_range = k >= min_bins;
      bool better = false;
      if (!have) better = true;
      else if (in_range != best_in_range) better = in_range;
      else if (in_range) better = total > best.log_score;
      else better = (k > best_k) || (k == best_k && total > best.log_score);

      if (better) {
        have = true;
        best_in_range = in_range;
        best_k = k;
        best.ends = dp.ends[ks];
        best.shape = shape;
        best.log_score = total;
        best.order_probability = prob;
      }
    }
    if (have && best.shape == shape) best.score_by_k = by_k;
    all_by_k.push_back(by_k);
    all_prob.push_back(prob_k);
    all_ends.push_back(dp.ends);
  }

  // Coarsest partition statistically indistinguishable from the best one
  // (one-standard-error rule): scan the in-range bin counts upward.
  if (have && best_in_range && predictive && se_rule > 0.0) {
    const std::vector<int> ref_ends = best.ends;
    const double ref_total = best.log_score;
    bool found = false;
    for (int k = std::max(min_bins, 1); k < best_k && !found; ++k) {
      const size_t ks = static_cast<size_t>(k);
      // Shapes with a partition of k bins, by decreasing score
      std::vector<size_t> order;
      for (size_t t = 0; t < shapes.size(); ++t) {
        if (!ISNA(all_by_k[t][ks - 1]) && !all_ends[t][ks].empty()) order.push_back(t);
      }
      std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
        return all_by_k[x][ks - 1] > all_by_k[y][ks - 1];
      });
      for (size_t s : order) {
        const double total = all_by_k[s][ks - 1];
        const double se = predictive_se(cum_n, cum_e, all_ends[s][ks], ref_ends, a, b);
        if (total >= ref_total - se_rule * se) {
          best.ends = all_ends[s][ks];
          best.shape = shapes[s];
          best.log_score = total;
          best.order_probability = all_prob[s][ks];
          best.score_by_k = all_by_k[s];
          found = true;
          break;
        }
      }
    }
  }
  // A single bin has no shape
  if (best.ends.size() == 1) {
    best.shape = Shape::None;
    best.order_probability = 1.0;
  }
  return best;
}

// Largest k <= kmax for which some shape admits a partition into exactly k
// bins of at least n_min rows (1 when only the single bin is feasible).
inline int max_feasible_bins(const std::vector<double>& cum_n, const std::vector<double>& rate,
                             int kmax, double n_min, const std::vector<Shape>& shapes) {
  const int u = static_cast<int>(cum_n.size()) - 1;
  kmax = std::min(kmax, u);
  const size_t w = static_cast<size_t>(u) + 1;
  std::vector<double> score(w * w, NEG_INF);
  for (int i = 0; i < u; ++i) {
    for (int j = i + 1; j <= u; ++j) {
      if (cum_n[static_cast<size_t>(j)] - cum_n[static_cast<size_t>(i)] >= n_min) {
        score[static_cast<size_t>(i) * w + static_cast<size_t>(j)] = 0.0;
      }
    }
  }
  int best = 1;
  for (Shape shape : shapes) {
    int mode;
    double sign;
    shape_mode(shape, mode, sign);
    const DpResult dp = run_dp(u, kmax, score, rate, mode, sign);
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
                                        const std::vector<double>& rate, int kt,
                                        const std::vector<Shape>& shapes, double lo, double hi) {
  auto feasible = [&](double m) { return max_feasible_bins(cum_n, rate, kt, m, shapes) == kt; };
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
  Fit best = fit_at(cum_n, cum_e, min_bins, max_bins, n_min, a, b, shapes, order_factor,
                    bin_penalty, predictive, se_rule, log_prior_k);
  const int u = static_cast<int>(cum_n.size()) - 1;
  const int kt = std::min(std::min(min_bins, max_bins), u);
  const int k0 = static_cast<int>(best.ends.size());
  if (k0 >= kt) return best;

  // Posterior logits of every candidate bin; they do not depend on n_min
  const size_t w = static_cast<size_t>(u) + 1;
  std::vector<double> rate(w * w, 0.0);
  for (int i = 0; i < u; ++i) {
    for (int j = i + 1; j <= u; ++j) {
      const double n = cum_n[static_cast<size_t>(j)] - cum_n[static_cast<size_t>(i)];
      const double e = cum_e[static_cast<size_t>(j)] - cum_e[static_cast<size_t>(i)];
      rate[static_cast<size_t>(i) * w + static_cast<size_t>(j)] = posterior_logit(n, e, a, b);
    }
  }
  // Scores by bin count keep their length; counts not refitted are NA
  const size_t len = best.score_by_k.size();
  auto pad = [len](Fit f) {
    f.score_by_k.resize(len, NA_REAL);
    return f;
  };

  // Most bins the shapes admit at any minimum size (one row per bin)
  const int k_star = max_feasible_bins(cum_n, rate, kt, 1.0, shapes);
  if (k_star >= 2) {
    if (k_star <= k0) return best;  // relaxing the size adds no bin
    // The first fit had no k_star bins at n_min, so the search is below it
    const double m = largest_feasible_min_rows(cum_n, rate, k_star, shapes, 1.0, n_min - 1.0);
    return pad(fit_at(cum_n, cum_e, k_star, k_star, m, a, b, shapes, order_factor,
                      bin_penalty, predictive, se_rule, log_prior_k));
  }
  // No shape admits two bins: two bins without a shape, at the largest size
  // that admits them (at least 1, since u >= 2 here)
  const std::vector<Shape> none = {Shape::None};
  const double m0 = largest_feasible_min_rows(cum_n, rate, 2, none, 1.0, n_min);
  Fit out = pad(fit_at(cum_n, cum_e, 2, 2, std::max(m0, 1.0), a, b, none, order_factor,
                       bin_penalty, predictive, se_rule, log_prior_k));
  out.shape_dropped = true;
  return out;
}

// Largest number of atoms whose back-pointer tables stay near 80 MB. A fit
// with u atoms allocates min(max_bins, u) layers of (u + 1)^2 entries.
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
    qbeta_log(tail, A, B, lx, l1x);
    s.woe_lower[i] = lx - l1x - logit0;
    qbeta_log(1.0 - tail, A, B, lx, l1x);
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
