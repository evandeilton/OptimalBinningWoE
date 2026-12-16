// [[Rcpp::plugins(cpp11)]]
// [[Rcpp::depends(Rcpp)]]

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @file OBC_ORBE_v5.cpp
 * @brief Order-Restricted Bayesian Evidence binning for categorical features
 *
 * Atoms are the categories ordered by their observed event rate. The groups
 * are contiguous in that order and maximize a Beta-Binomial score of the
 * grouping (marginal likelihood with a prior over groupings, or leave-one-out
 * predictive), so a category merges when the data do not support a rate of
 * its own. The evidence is convex in the counts and the prior weight does
 * not increase with the number of groups, so without a minimum group size
 * its best grouping of the categories is contiguous in that order. The
 * groups are returned in increasing order of posterior WoE.
 */

#include "common/fast_prebin.h"
#include "common/orbe_core.h"

using namespace OptimalBinning;

namespace {

struct Level {
  const char* name;      // bytes of a string of the feature
  double n;
  double e;
  bool missing;          // the missing-value category, labeled "NA"
  std::uint64_t prefix;  // first 8 bytes of the name, in byte-wise order
};

// Byte-wise order of the names, as strcmp(); the prefix settles most pairs.
int compare_names(const Level& x, const Level& y) {
  if (x.prefix != y.prefix) return x.prefix < y.prefix ? -1 : 1;
  return std::strcmp(x.name, y.name);
}

// Observed event rate order, compared exactly as e_x n_y < e_y n_x; ties by
// count, then by name (byte-wise), then the missing category last.
bool rate_less(const Level& x, const Level& y) {
  const double lhs = x.e * y.n, rhs = y.e * x.n;
  if (lhs != rhs) return lhs < rhs;
  if (x.n != y.n) return x.n < y.n;
  const int c = compare_names(x, y);
  if (c != 0) return c < 0;
  return !x.missing && y.missing;
}

// First 8 bytes as a big-endian integer, zero-padded: ordered as strcmp().
std::uint64_t name_prefix(const char* s) {
  std::uint64_t p = 0;
  for (int i = 0; i < 8; ++i) {
    p = (p << 8) | static_cast<unsigned char>(*s);
    if (*s) ++s;
  }
  return p;
}

bool is_ascii(const char* s) {
  for (; *s; ++s) {
    if (static_cast<unsigned char>(*s) > 127) return false;
  }
  return true;
}

// Rows and events of each category. Equal bytes in two encodings are one
// category; R keeps a single copy of every ASCII string, so only the other
// names can repeat.
std::vector<Level> count_levels(SEXP feature, const int* y) {
  std::vector<Level> levels, other;
  for (const CategoryCount& c : count_categories(feature, y)) {
    const double e = c.count_pos, n = e + c.count_neg;
    const Level lv = {c.name, n, e, c.name == CHAR(NA_STRING), name_prefix(c.name)};
    (is_ascii(c.name) ? levels : other).push_back(lv);
  }
  std::sort(other.begin(), other.end(), [](const Level& p, const Level& q) {
    return compare_names(p, q) < 0;
  });
  for (size_t i = 0; i < other.size(); ++i) {
    if (i > 0 && compare_names(other[i], other[i - 1]) == 0) {
      levels.back().n += other[i].n;
      levels.back().e += other[i].e;
    } else {
      levels.push_back(other[i]);
    }
  }
  return levels;
}

} // namespace

// [[Rcpp::export]]
Rcpp::List optimal_binning_categorical_orbe(
    Rcpp::IntegerVector target,
    Rcpp::StringVector feature,
    int min_bins = 2,
    int max_bins = 10,
    double bin_cutoff = 0.05,
    int max_n_prebins = 200,
    std::string bin_separator = "%;%",
    double prior_strength = 1.0,
    double credible_level = 0.95,
    double bin_penalty = 0.0,
    std::string criterion = "predictive",
    double se_rule = 0.0,
    std::string partition_prior = "bins") {

  try {
    // ---- Validation -------------------------------------------------------
    const R_xlen_t len = feature.size();
    if (len != target.size()) {
      throw std::invalid_argument("feature and target must have the same size.");
    }
    if (len == 0) throw std::invalid_argument("Input vectors cannot be empty.");
    if (min_bins < 1) throw std::invalid_argument("min_bins must be >= 1.");
    if (max_bins < min_bins) throw std::invalid_argument("max_bins must be >= min_bins.");
    if (!(bin_cutoff >= 0.0 && bin_cutoff < 1.0)) {
      throw std::invalid_argument("bin_cutoff must be in [0, 1).");
    }
    if (max_n_prebins < 2) throw std::invalid_argument("max_n_prebins must be >= 2.");
    if (!(prior_strength > 0.0) || !std::isfinite(prior_strength)) {
      throw std::invalid_argument("prior_strength must be a positive finite number.");
    }
    if (!(credible_level > 0.0 && credible_level < 1.0)) {
      throw std::invalid_argument("credible_level must be in (0, 1).");
    }
    if (!(bin_penalty >= 0.0 && bin_penalty <= 1e6)) {
      throw std::invalid_argument("bin_penalty must be in [0, 1e6].");
    }
    if (criterion != "predictive" && criterion != "evidence") {
      throw std::invalid_argument("criterion must be 'predictive' or 'evidence'.");
    }
    if (!(se_rule >= 0.0 && se_rule <= 1e6)) {
      throw std::invalid_argument("se_rule must be in [0, 1e6].");
    }
    if (partition_prior != "bins" && partition_prior != "uniform") {
      throw std::invalid_argument("partition_prior must be 'bins' or 'uniform'.");
    }

    // ---- Counts per category ----------------------------------------------
    // Missing values form their own category, kept apart from a category
    // named "NA"; it is labeled "NA" in the output, as in the other engines.
    const int* y = INTEGER(target);
    unsigned not_binary = 0;
    R_xlen_t events = 0;
    for (R_xlen_t i = 0; i < len; ++i) {
      not_binary |= static_cast<unsigned>(y[i]) & ~1u;
      events += y[i] & 1;
    }
    if (not_binary != 0) {
      // NA_INTEGER is not binary either; the first invalid row gives the error
      for (R_xlen_t i = 0; i < len; ++i) {
        if (y[i] == NA_INTEGER) {
          throw std::invalid_argument("Target cannot contain missing values.");
        }
        if (y[i] != 0 && y[i] != 1) {
          throw std::invalid_argument("Target must contain only values 0 and 1.");
        }
      }
    }
    const double tot_e = static_cast<double>(events);
    const double tot_n = static_cast<double>(len);
    if (tot_e == 0.0 || tot_e == tot_n) {
      throw std::invalid_argument("Target must contain both values 0 and 1.");
    }

    // ---- Order by observed event rate -------------------------------------
    double a, b;
    orbe::prior_parameters(tot_e / tot_n, prior_strength, a, b);
    std::vector<Level> levels = count_levels(feature, INTEGER(target));
    bool missing = false, named_na = false;
    for (const Level& lv : levels) {
      if (lv.missing) missing = true;
      else if (std::strcmp(lv.name, "NA") == 0) named_na = true;
    }
    if (missing && named_na) {
      Rcpp::warning("The feature has missing values and a category named \"NA\". They "
                    "are fitted as separate categories, but both are labeled \"NA\", so "
                    "applying the bins scores missing rows with the WoE of the first bin "
                    "labeled \"NA\". Recode the category \"NA\" before fitting.");
    }
    std::sort(levels.begin(), levels.end(), rate_less);
    const size_t n_levels = levels.size();

    // A separator inside a category name makes the bin labels ambiguous
    size_t hits = 0;
    std::string example;
    for (const Level& lv : levels) {
      if (!bin_separator.empty() && std::strstr(lv.name, bin_separator.c_str()) != nullptr) {
        if (hits == 0 || example.compare(lv.name) > 0) example = lv.name;
        ++hits;
      }
    }
    if (hits > 0) {
      Rcpp::warning("bin_separator \"%s\" occurs inside %d categor%s of the feature "
                    "(e.g. \"%s\"): the bin labels are ambiguous and cannot be split "
                    "back into categories. Choose a bin_separator that does not occur "
                    "in the category names.",
                    bin_separator, static_cast<int>(hits), (hits == 1 ? "y" : "ies"), example);
    }

    // ---- Atoms: categories, grouped by frequency above the cap ------------
    const size_t cap = static_cast<size_t>(orbe::atom_cap(max_n_prebins, max_bins, false));
    // Enough atoms for min_bins bins, within the cap
    const size_t min_atoms = std::min(static_cast<size_t>(min_bins), cap);
    std::vector<double> lv_n(n_levels);
    for (size_t i = 0; i < n_levels; ++i) lv_n[i] = levels[i].n;
    // One past the last level of each atom
    const std::vector<size_t> atom_end = orbe::group_atoms(lv_n, cap, min_atoms);
    std::vector<double> cum_n(1, 0.0), cum_e(1, 0.0);
    size_t from = 0;
    for (size_t end : atom_end) {
      double run_n = cum_n.back(), run_e = cum_e.back();
      for (size_t i = from; i < end; ++i) { run_n += levels[i].n; run_e += levels[i].e; }
      cum_n.push_back(run_n);
      cum_e.push_back(run_e);
      from = end;
    }
    const int u = static_cast<int>(atom_end.size());

    const int kmax = std::min(max_bins, u);

    // ---- Fit: contiguous groups in the rate order, no shape constraint ----
    // Any grouping can be listed in increasing WoE, so a shape constraint
    // would only exclude groupings.
    const double n_min = orbe::min_bin_rows(bin_cutoff, tot_n);
    const std::vector<orbe::Shape> shapes = {orbe::Shape::None};
    // Prior over groupings (evidence only): each grouping into k groups has weight inversely
    // proportional to the number of set partitions of the categories into at
    // most k; counted on the categories because the pooled atoms depend on y
    std::vector<double> log_prior_k;
    if (partition_prior == "bins" && criterion == "evidence") {
      log_prior_k = orbe::log_partitions_at_most(static_cast<int>(n_levels), kmax, false);
    }
    const orbe::Fit fit = orbe::fit(cum_n, cum_e, min_bins, max_bins, n_min, a, b,
                                    shapes, false, bin_penalty,
                                    criterion == "predictive", se_rule, log_prior_k);
    const size_t k = fit.ends.size();

    // ---- Groups, then sorted by posterior WoE (stable on ties) ------------
    std::vector<double> grp_n(k), grp_e(k), grp_logit(k);
    std::vector<std::string> grp_label(k);
    int lo = 0;
    for (size_t i = 0; i < k; ++i) {
      const int hi = fit.ends[i];
      grp_n[i] = cum_n[static_cast<size_t>(hi)] - cum_n[static_cast<size_t>(lo)];
      grp_e[i] = cum_e[static_cast<size_t>(hi)] - cum_e[static_cast<size_t>(lo)];
      grp_logit[i] = orbe::posterior_logit(grp_n[i], grp_e[i], a, b);
      const size_t first = lo == 0 ? 0 : atom_end[static_cast<size_t>(lo) - 1];
      const size_t to = atom_end[static_cast<size_t>(hi) - 1];
      std::string label;
      for (size_t l = first; l < to; ++l) {
        if (l > first) label += bin_separator;
        label += levels[l].name;
      }
      grp_label[i] = label;
      lo = hi;
    }
    std::vector<size_t> perm(k);
    for (size_t i = 0; i < k; ++i) perm[i] = i;
    std::stable_sort(perm.begin(), perm.end(), [&](size_t p, size_t q) {
      return grp_logit[p] < grp_logit[q];
    });

    // ---- Output -----------------------------------------------------------
    std::vector<double> bin_n(k), bin_e(k), post_a(k), post_b(k);
    Rcpp::CharacterVector labels(k);
    for (size_t i = 0; i < k; ++i) {
      bin_n[i] = grp_n[perm[i]];
      bin_e[i] = grp_e[perm[i]];
      labels[i] = grp_label[perm[i]];
      post_a[i] = a + bin_e[i];
      post_b[i] = b + (bin_n[i] - bin_e[i]);
    }
    const orbe::BinSummary s = orbe::summarize(bin_n, bin_e, a, b, credible_level);
    // Posterior probability that the group rates follow the reported order
    const double order_prob = orbe::order_probability(post_a, post_b, orbe::Shape::Ascending);

    Rcpp::NumericVector ids(k);
    Rcpp::IntegerVector count(k), count_pos(k), count_neg(k);
    for (size_t i = 0; i < k; ++i) {
      ids[i] = static_cast<double>(i + 1);
      count[i] = static_cast<int>(bin_n[i]);
      count_pos[i] = static_cast<int>(bin_e[i]);
      count_neg[i] = static_cast<int>(bin_n[i] - bin_e[i]);
    }

    return Rcpp::List::create(
      Rcpp::Named("id") = ids,
      Rcpp::Named("bin") = labels,
      Rcpp::Named("woe") = Rcpp::wrap(s.woe),
      Rcpp::Named("iv") = Rcpp::wrap(s.iv),
      Rcpp::Named("count") = count,
      Rcpp::Named("count_pos") = count_pos,
      Rcpp::Named("count_neg") = count_neg,
      Rcpp::Named("event_rate") = Rcpp::wrap(s.event_rate),
      Rcpp::Named("woe_se") = Rcpp::wrap(s.woe_se),
      Rcpp::Named("woe_lower") = Rcpp::wrap(s.woe_lower),
      Rcpp::Named("woe_upper") = Rcpp::wrap(s.woe_upper),
      Rcpp::Named("total_iv") = s.total_iv,
      Rcpp::Named("total_iv_corrected") = s.total_iv_corrected,
      Rcpp::Named("log_score") = fit.log_score,
      Rcpp::Named("log_score_by_bins") = Rcpp::wrap(fit.score_by_k),
      Rcpp::Named("criterion") = criterion,
      Rcpp::Named("order_probability") = order_prob,
      Rcpp::Named("converged") = true,
      Rcpp::Named("iterations") = kmax
    );
  } catch (const std::exception& e) {
    Rcpp::stop("Error in optimal binning: " + std::string(e.what()));
  }
}
