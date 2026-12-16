// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Include shared headers
#include "common/bin_structures.h"
#include "common/fast_prebin.h"
#include "common/optimal_binning_common.h"

using namespace Rcpp;
using namespace OptimalBinning;

// Global constants for better precision and readability
static constexpr double EPS = 1e-10;
static constexpr double NEG_INFINITY = -std::numeric_limits<double>::infinity();

// A bin. Its categories are a chain of level indices from `first` to `last`,
// linked by OBC_JEDI::next_level_, so joining two bins is O(1) and copying a
// bin copies no string.
struct LevelBin {
  int first = -1;
  int last = -1;
  int count = 0;
  int count_pos = 0;
  int count_neg = 0;
  double woe = 0.0;
  double iv = 0.0;

  // WoE and IV with the package's Bayesian smoothing.
  void calculate_metrics(int total_pos, int total_neg) {
    CategoricalBin b;
    b.count_pos = count_pos;
    b.count_neg = count_neg;
    b.calculate_metrics(total_pos, total_neg);
    woe = b.woe;
    iv = b.iv;
  }
};

// Position tree over the IV loss of every adjacent pair: the minimum in O(1),
// an update in O(log k), and the pairs below a bound in position order.
class LossTree {
  std::vector<double> min_; // node 1 is the root; leaves start at leaves_
  size_t leaves_;

  void collect(size_t node, double bound, std::vector<size_t> &out) const {
    if (!(min_[node] <= bound))
      return;
    if (node >= leaves_) {
      out.push_back(node - leaves_);
      return;
    }
    collect(2 * node, bound, out);
    collect(2 * node + 1, bound, out);
  }

public:
  explicit LossTree(const std::vector<double> &loss) : leaves_(1) {
    while (leaves_ < loss.size())
      leaves_ *= 2;
    min_.assign(2 * leaves_, std::numeric_limits<double>::infinity());
    std::copy(loss.begin(), loss.end(),
              min_.begin() + static_cast<std::ptrdiff_t>(leaves_));
    for (size_t node = leaves_ - 1; node > 0; --node)
      min_[node] = std::min(min_[2 * node], min_[2 * node + 1]);
  }

  double min() const { return min_[1]; }

  void set(size_t i, double loss) {
    size_t node = i + leaves_;
    min_[node] = loss;
    for (node /= 2; node > 0; node /= 2)
      min_[node] = std::min(min_[2 * node], min_[2 * node + 1]);
  }

  // Positions with a finite loss <= bound, ascending.
  void at_most(double bound, std::vector<size_t> &out) const {
    out.clear();
    collect(1, std::min(bound, std::numeric_limits<double>::max()), out);
  }
};

// Main class. All merge decisions compare the total IV of the binning that a
// candidate merge would produce, summed bin by bin in bin order exactly as
// calculate_iv() does; the fast paths below reproduce that value bit for bit
// (see reduce_bins()).
class OBC_JEDI {
private:
  std::vector<CategoryCount> levels_; // distinct categories, in name order
  std::vector<int> next_level_;       // chains of LevelBin, by level index
  bool binary_target_;
  int min_bins_;
  int max_bins_;
  double bin_cutoff_;
  int max_n_prebins_;
  std::string bin_separator_;
  double convergence_threshold_;
  int max_iterations_;

  std::vector<LevelBin> bins_;
  int total_pos_;
  int total_neg_;
  bool converged_;
  int iterations_run_;

  // Enhanced input validation with comprehensive checks
  void validate_inputs() {
    // min_bins is cast to size_t in the merge loops, so a non-positive value
    // would become a huge bound that blocks every merge.
    if (min_bins_ < 1) {
      throw std::invalid_argument("min_bins must be at least 1");
    }

    // Check for empty strings in feature
    if (std::any_of(levels_.begin(), levels_.end(),
                    [](const CategoryCount &l) { return *l.name == '\0'; })) {
      throw std::invalid_argument("Feature cannot contain empty strings. "
                                  "Consider preprocessing your data.");
    }

    if (!binary_target_) {
      throw std::invalid_argument("Target must be binary (0/1)");
    }

    if (total_pos_ == 0 || total_neg_ == 0) {
      throw std::invalid_argument("Target must contain both 0 and 1 values");
    }
  }

  // Contribution of one bin to calculate_iv(): identical expression, so the
  // value is bit-identical to what calculate_iv() adds for that bin.
  inline double iv_term(int count_pos, int count_neg) const {
    double prior_pos = BAYESIAN_PRIOR_STRENGTH *
                       static_cast<double>(total_pos_) /
                       (total_pos_ + total_neg_);
    double prior_neg = BAYESIAN_PRIOR_STRENGTH - prior_pos;

    double pos_rate = static_cast<double>(count_pos + prior_pos) /
                      static_cast<double>(total_pos_ + BAYESIAN_PRIOR_STRENGTH);
    double neg_rate = static_cast<double>(count_neg + prior_neg) /
                      static_cast<double>(total_neg_ + BAYESIAN_PRIOR_STRENGTH);

    if (pos_rate > EPS && neg_rate > EPS) {
      double woe = std::log(pos_rate / neg_rate);
      double bin_iv = (pos_rate - neg_rate) * woe;
      if (std::isfinite(bin_iv)) {
        return bin_iv;
      }
    }
    return 0.0;
  }

  // Total IV with Bayesian smoothing, summed in bin order.
  double calculate_iv(const std::vector<LevelBin> &current_bins) const {
    double iv = 0.0;
    for (const auto &bin : current_bins) {
      iv += iv_term(bin.count_pos, bin.count_neg);
    }
    return iv;
  }

  // Enhanced WoE and IV calculation for all bins
  void compute_woe_iv(std::vector<LevelBin> &current_bins) {
    for (auto &bin : current_bins) {
      bin.calculate_metrics(total_pos_, total_neg_);
    }
  }

  // Enhanced monotonicity check with adaptive threshold
  bool is_monotonic(const std::vector<LevelBin> &current_bins) const {
    if (current_bins.size() <= 2)
      return true;

    // Calculate average WoE gap for context-aware check
    double total_gap = 0.0;
    for (size_t i = 1; i < current_bins.size(); ++i) {
      total_gap += std::abs(current_bins[i].woe - current_bins[i - 1].woe);
    }

    double avg_gap =
        total_gap / static_cast<double>(current_bins.size() - 1);

    // Adaptive threshold based on average gap
    double monotonicity_threshold = std::min(EPS, avg_gap * 0.01);

    // Check the direction in the first two bins
    bool should_increase =
        current_bins[1].woe >= current_bins[0].woe - monotonicity_threshold;

    for (size_t i = 2; i < current_bins.size(); ++i) {
      if (should_increase && current_bins[i].woe < current_bins[i - 1].woe -
                                                       monotonicity_threshold) {
        return false;
      }
      if (!should_increase &&
          current_bins[i].woe >
              current_bins[i - 1].woe + monotonicity_threshold) {
        return false;
      }
    }
    return true;
  }

  // Names of a bin's categories joined by the separator.
  std::string join_categories(const LevelBin &bin) const {
    std::string result = levels_[static_cast<size_t>(bin.first)].name;
    for (int l = bin.first; l != bin.last;) {
      l = next_level_[static_cast<size_t>(l)];
      result += bin_separator_;
      result += levels_[static_cast<size_t>(l)].name;
    }
    return result;
  }

  // Append the categories and counts of src to dst.
  void append_bin(LevelBin &dst, const LevelBin &src) {
    if (dst.first < 0) {
      dst.first = src.first;
    } else {
      next_level_[static_cast<size_t>(dst.last)] = src.first;
    }
    dst.last = src.last;
    dst.count += src.count;
    dst.count_pos += src.count_pos;
    dst.count_neg += src.count_neg;
  }

  // Order the levels by name (bytes) and add up levels with equal names: the
  // same bytes under two encodings, or NA and the string "NA".
  //
  // Names are compared by the eight bytes that follow the prefix common to all
  // of them, packed into an integer; the strings are read only on ties.
  void sort_levels() {
    if (levels_.empty())
      return;
    size_t prefix = std::strlen(levels_[0].name);
    for (const auto &l : levels_) {
      size_t k = 0;
      while (k < prefix && l.name[k] == levels_[0].name[k])
        ++k;
      prefix = k;
    }
    std::vector<std::pair<std::uint64_t, CategoryCount>> keyed;
    keyed.reserve(levels_.size());
    for (const auto &l : levels_) {
      std::uint64_t key = 0;
      const char *c = l.name + prefix;
      for (int shift = 56; shift >= 0 && *c != '\0'; shift -= 8, ++c)
        key |= static_cast<std::uint64_t>(static_cast<unsigned char>(*c)) << shift;
      keyed.emplace_back(key, l);
    }
    std::sort(keyed.begin(), keyed.end(), [](const auto &a, const auto &b) {
      if (a.first != b.first)
        return a.first < b.first;
      return std::strcmp(a.second.name, b.second.name) < 0;
    });
    for (size_t j = 0; j < levels_.size(); ++j)
      levels_[j] = keyed[j].second;

    size_t kept = 0;
    for (size_t j = 0; j < levels_.size(); ++j) {
      if (kept > 0 && std::strcmp(levels_[kept - 1].name, levels_[j].name) == 0) {
        levels_[kept - 1].count_pos += levels_[j].count_pos;
        levels_[kept - 1].count_neg += levels_[j].count_neg;
      } else {
        levels_[kept++] = levels_[j];
      }
    }
    levels_.resize(kept);
    next_level_.assign(kept, -1);
  }

  // Enhanced bin initialization with improved statistical handling
  void initial_binning() {
    // Check for extremely imbalanced datasets
    if (total_pos_ < 5 || total_neg_ < 5) {
      Rcpp::warning("Dataset has fewer than 5 samples in one class. Results "
                    "may be unstable.");
    }

    bins_by_name();
  }

  // One bin per category, in name order: the stable sorts below keep the name
  // order for ties.
  void bins_by_name() {
    bins_.resize(levels_.size());
    for (size_t j = 0; j < levels_.size(); ++j) {
      LevelBin &b = bins_[j];
      b.first = b.last = static_cast<int>(j);
      b.count_pos = levels_[j].count_pos;
      b.count_neg = levels_[j].count_neg;
      b.count = b.count_pos + b.count_neg;
    }
  }

  // Enhanced rare category merging with improved handling
  void merge_low_freq() {
    int total_count = 0;
    for (auto &b : bins_) {
      total_count += b.count;
    }
    double cutoff_count = total_count * bin_cutoff_;

    // Sort by frequency (rarest first); equal counts keep name order.
    std::stable_sort(bins_.begin(), bins_.end(),
                     [](const LevelBin &a, const LevelBin &b) {
                       return a.count < b.count;
                     });

    // Up to min_bins rare categories stay separate; the rest are pooled. The
    // rare categories occupy the front of the ascending order, so the ones
    // kept are the last -- most frequent -- of them (no 1-observation bins).
    size_t n_rare = 0;
    for (const auto &b : bins_) {
      if (b.count < cutoff_count)
        ++n_rare;
    }
    const size_t keep_rare =
        std::min(n_rare, static_cast<size_t>(std::max(min_bins_, 0)));

    std::vector<LevelBin> new_bins;
    new_bins.reserve(bins_.size());

    LevelBin others;

    for (size_t pos = 0; pos < bins_.size(); ++pos) {
      auto &b = bins_[pos];
      if (b.count >= cutoff_count || pos >= n_rare - keep_rare) {
        new_bins.push_back(std::move(b));
      } else {
        append_bin(others, b);
      }
    }

    if (others.count > 0) {
      new_bins.push_back(std::move(others));
    }

    bins_ = std::move(new_bins);
  }

  // Enhanced monotonic ordering with stability improvements
  void ensure_monotonic_order() {
    compute_woe_iv(bins_);
    // Ascending WoE; ties by ascending count, then the current order.
    std::stable_sort(bins_.begin(), bins_.end(),
                     [](const LevelBin &a, const LevelBin &b) {
                       if (a.woe != b.woe) return a.woe < b.woe;
                       return a.count < b.count;
                     });
  }

  // Merge bin idx+1 into bin idx. Only the merged bin's WoE/IV change (each
  // bin's metrics depend on its own counts and the fixed totals), so it is the
  // only one recomputed.
  void merge_bins(size_t idx) {
    LevelBin &dst = bins_[idx];
    append_bin(dst, bins_[idx + 1]);
    dst.calculate_metrics(total_pos_, total_neg_);
    bins_.erase(bins_.begin() + static_cast<std::ptrdiff_t>(idx) + 1);
  }

  // Total IV of the binning obtained by merging bins i and i+1, summed in the
  // same order as calculate_iv() on that binning: prefix[i] is the running
  // sum of terms[0..i-1], then the merged bin, then terms[i+2..].
  static double iv_after_merge(const std::vector<double> &prefix,
                               const std::vector<double> &terms, size_t i,
                               double merged_term) {
    double acc = prefix[i];
    acc += merged_term;
    for (size_t j = i + 2; j < terms.size(); ++j) {
      acc += terms[j];
    }
    return acc;
  }

  // Greedy minimum-IV-loss merging of WoE-adjacent bins while the bin count
  // is above `target` (and above `floor_bins`). Each step merges the first pair
  // i minimizing calculate_iv(bins) - calculate_iv(bins with i, i+1 merged).
  //
  // Evaluating that exact difference for every pair is O(B^2) per merge, so
  // the local form terms[i] + terms[i+1] - merged, which equals it up to
  // rounding, is kept in a tree; only the pairs within a rigorous rounding
  // bound of the best can be the exact minimizer. A single such pair is the
  // answer; several are told apart by their exact values (first_exact_min()).
  void reduce_bins(size_t target, size_t floor_bins) {
    const size_t stop = std::max(std::max(target, floor_bins), size_t(1));
    const size_t nb = bins_.size();
    if (nb <= stop)
      return;

    // Linked list over the initial positions; next[i] == nb after the last.
    std::vector<size_t> next(nb), prev(nb);
    std::vector<double> terms(nb), merged(nb, 0.0);
    std::vector<double> loss(nb, std::numeric_limits<double>::infinity());
    double abs_sum = 0.0, max_merged = 0.0;
    for (size_t i = 0; i < nb; ++i) {
      next[i] = i + 1;
      prev[i] = i > 0 ? i - 1 : nb;
      terms[i] = iv_term(bins_[i].count_pos, bins_[i].count_neg);
      abs_sum += std::fabs(terms[i]);
    }
    auto pair_loss = [&](size_t i) {
      const LevelBin &a = bins_[i], &b = bins_[next[i]];
      merged[i] = iv_term(a.count_pos + b.count_pos, a.count_neg + b.count_neg);
      max_merged = std::max(max_merged, std::fabs(merged[i]));
      return (terms[i] + terms[next[i]]) - merged[i];
    };
    for (size_t i = 0; i + 1 < nb; ++i)
      loss[i] = pair_loss(i);
    LossTree tree(loss);

    std::vector<size_t> near_min;
    for (size_t alive = nb; alive > stop; --alive) {
      // |exact - local| is bounded by the rounding of two length-nb sums plus
      // a few operations; 4x that bound on each side keeps every pair that
      // could be the exact minimizer. nb, abs_sum and max_merged never
      // decrease, so they bound the current values from above.
      const double bound = 4.0 * static_cast<double>(2 * nb + 8) *
                           DBL_EPSILON * (abs_sum + max_merged);
      tree.at_most(tree.min() + 2.0 * bound, near_min);
      const size_t i = near_min.size() == 1
                           ? near_min[0]
                           : first_exact_min(near_min, terms, merged, next);

      const size_t j = next[i];
      append_bin(bins_[i], bins_[j]);
      abs_sum += std::max(0.0, std::fabs(merged[i]) - std::fabs(terms[i]) -
                                   std::fabs(terms[j]));
      terms[i] = merged[i];
      next[i] = next[j];
      if (next[j] < nb)
        prev[next[j]] = i;
      tree.set(j, std::numeric_limits<double>::infinity());
      tree.set(i, next[i] < nb ? pair_loss(i)
                               : std::numeric_limits<double>::infinity());
      if (prev[i] < nb)
        tree.set(prev[i], pair_loss(prev[i]));
      Rcpp::checkUserInterrupt();
    }

    size_t kept = 0;
    for (size_t i = 0; i < nb; i = next[i]) {
      bins_[kept] = bins_[i];
      bins_[kept].calculate_metrics(total_pos_, total_neg_);
      ++kept;
    }
    bins_.resize(kept);
  }

  // First of the ascending pairs whose exact IV loss is minimal: the total IV
  // minus the total after the merge, both summed in bin order.
  //
  // The sums of all the pairs advance together over the bins, sorted by value;
  // adding the same term keeps the order. Sums that become equal stay equal, so
  // they are followed as one, and the scan stops when a single value is left.
  static size_t first_exact_min(const std::vector<size_t> &pairs,
                                const std::vector<double> &terms,
                                const std::vector<double> &merged,
                                const std::vector<size_t> &next) {
    const size_t nb = terms.size();
    std::vector<std::pair<double, size_t>> sums; // partial sum, first pair
    std::pair<double, size_t> started(0.0, nb);  // already holds the next bin
    size_t q = 0;
    double prefix = 0.0; // sum of the bins before i
    for (size_t i = 0; i < nb; i = next[i]) {
      size_t kept = 0;
      for (const auto &s : sums) {
        const double sum = s.first + terms[i];
        if (kept > 0 && sums[kept - 1].first == sum) {
          sums[kept - 1].second = std::min(sums[kept - 1].second, s.second);
        } else {
          sums[kept++] = {sum, s.second};
        }
      }
      sums.resize(kept);
      if (started.second < nb) {
        const auto at = std::lower_bound(
            sums.begin(), sums.end(), started.first,
            [](const std::pair<double, size_t> &s, double v) { return s.first < v; });
        // An equal sum belongs to an earlier pair, which wins the tie.
        if (at == sums.end() || at->first != started.first)
          sums.insert(at, started);
        started.second = nb;
      }
      if (q < pairs.size() && pairs[q] == i) {
        started = {prefix + merged[i], i};
        ++q;
      } else if (q == pairs.size() && sums.size() == 1) {
        return sums[0].second;
      }
      prefix += terms[i];
    }

    double min_loss = std::numeric_limits<double>::infinity();
    size_t best = nb;
    for (const auto &s : sums) {
      const double loss = prefix - s.first;
      if (loss < min_loss || (loss == min_loss && s.second < best)) {
        min_loss = loss;
        best = s.second;
      }
    }
    return best;
  }

  // Enhanced pre-bin merging with improved IV consideration
  void merge_adjacent_bins_for_prebins() {
    reduce_bins(static_cast<size_t>(std::max(max_n_prebins_, 0)),
                static_cast<size_t>(std::max(min_bins_, 0)));
  }

  // Enhanced monotonicity improvement with smarter bin selection
  void improve_monotonicity_step() {
    std::vector<std::pair<size_t, double>> violations;

    for (size_t i = 1; i + 1 < bins_.size(); ++i) {
      bool is_peak = bins_[i].woe > bins_[i - 1].woe + EPS &&
                     bins_[i].woe > bins_[i + 1].woe + EPS;
      bool is_valley = bins_[i].woe < bins_[i - 1].woe - EPS &&
                       bins_[i].woe < bins_[i + 1].woe - EPS;

      if (is_peak || is_valley) {
        double severity = std::max(std::abs(bins_[i].woe - bins_[i - 1].woe),
                                   std::abs(bins_[i].woe - bins_[i + 1].woe));
        violations.push_back({i, severity});
      }
    }

    if (violations.empty())
      return;

    // Sort by severity (largest first); ties keep the leftmost first.
    std::stable_sort(violations.begin(), violations.end(),
                     [](const auto &a, const auto &b) { return a.second > b.second; });

    // Fix the worst violation
    size_t i = violations[0].first;

    std::vector<double> terms(bins_.size());
    std::vector<double> prefix(bins_.size() + 1);
    prefix[0] = 0.0;
    for (size_t j = 0; j < bins_.size(); ++j) {
      terms[j] = iv_term(bins_[j].count_pos, bins_[j].count_neg);
      prefix[j + 1] = prefix[j] + terms[j];
    }
    double orig_iv = prefix[bins_.size()];

    double iv_merge_1 = iv_after_merge(
        prefix, terms, i - 1,
        iv_term(bins_[i - 1].count_pos + bins_[i].count_pos,
                bins_[i - 1].count_neg + bins_[i].count_neg));
    double iv_merge_2 = iv_after_merge(
        prefix, terms, i,
        iv_term(bins_[i].count_pos + bins_[i + 1].count_pos,
                bins_[i].count_neg + bins_[i + 1].count_neg));

    double loss1 = orig_iv - iv_merge_1;
    double loss2 = orig_iv - iv_merge_2;

    if (loss1 < loss2) {
      merge_bins(i - 1);
    } else {
      merge_bins(i);
    }
  }

  // Enhanced main optimization algorithm with better convergence properties
  void optimize() {
    double prev_iv = calculate_iv(bins_);
    converged_ = false;
    iterations_run_ = 0;

    // Track best solution seen so far
    double best_iv = prev_iv;
    std::vector<LevelBin> best_bins = bins_;

    while (iterations_run_ < max_iterations_) {
      if (is_monotonic(bins_) &&
          bins_.size() <= static_cast<size_t>(max_bins_) &&
          bins_.size() >= static_cast<size_t>(min_bins_)) {

        double current_iv = calculate_iv(bins_);
        if (current_iv > best_iv) {
          best_iv = current_iv;
          best_bins = bins_;
        }

        converged_ = true;
        break;
      }

      if (bins_.size() > static_cast<size_t>(min_bins_)) {
        if (bins_.size() > static_cast<size_t>(max_bins_)) {
          merge_adjacent_bins_for_prebins();
        } else {
          improve_monotonicity_step();
        }
      } else {
        // Can't achieve min_bins, stop
        break;
      }

      double current_iv = calculate_iv(bins_);

      // Track best solution even if not converged
      if (current_iv > best_iv &&
          bins_.size() <= static_cast<size_t>(max_bins_) &&
          bins_.size() >= static_cast<size_t>(min_bins_)) {
        best_iv = current_iv;
        best_bins = bins_;
      }

      if (std::abs(current_iv - prev_iv) < convergence_threshold_) {
        converged_ = true;
        break;
      }
      prev_iv = current_iv;
      iterations_run_++;
    }

    // Restore best solution if we've seen a valid one
    if (best_iv > NEG_INFINITY && !best_bins.empty()) {
      bins_ = std::move(best_bins);
    }

    // Adjust bins if still above max_bins_
    reduce_bins(static_cast<size_t>(std::max(max_bins_, 1)), 1);

    ensure_monotonic_order();
    compute_woe_iv(bins_);
  }

public:
  OBC_JEDI(std::vector<CategoryCount> levels, bool binary_target,
           int min_bins, int max_bins, double bin_cutoff, int max_n_prebins,
           std::string bin_separator, double convergence_threshold,
           int max_iterations)
      : levels_(std::move(levels)), binary_target_(binary_target),
        min_bins_(min_bins), max_bins_(max_bins), bin_cutoff_(bin_cutoff),
        max_n_prebins_(max_n_prebins),
        bin_separator_(std::move(bin_separator)),
        convergence_threshold_(convergence_threshold),
        max_iterations_(max_iterations), bins_(), total_pos_(0),
        total_neg_(0), converged_(false), iterations_run_(0) {
    for (const auto &l : levels_) {
      total_pos_ += l.count_pos;
      total_neg_ += l.count_neg;
    }
    validate_inputs();

    // Adjust parameters based on unique category count
    sort_levels();
    const int ncat = static_cast<int>(levels_.size());

    if (ncat < min_bins_) {
      min_bins_ = std::max(1, ncat);
    }
    if (max_bins_ < min_bins_) {
      max_bins_ = min_bins_;
    }
    if (max_n_prebins_ < min_bins_) {
      max_n_prebins_ = min_bins_;
    }
  }

  void fit() {
    if (levels_.size() <= 2) {
      // Trivial case: <= 2 categories, one bin each, in name order.
      bins_by_name();
      compute_woe_iv(bins_);
      converged_ = true;
      iterations_run_ = 0;
      return;
    }

    // Normal flow for many categories
    initial_binning();
    merge_low_freq();
    compute_woe_iv(bins_);
    ensure_monotonic_order();

    if (static_cast<int>(bins_.size()) > max_n_prebins_) {
      merge_adjacent_bins_for_prebins();
    }

    optimize();
  }

  Rcpp::List get_results() const {
    const size_t n_bins = bins_.size();

    CharacterVector bin_names(n_bins);
    NumericVector woes(n_bins);
    NumericVector ivs(n_bins);
    IntegerVector counts(n_bins);
    IntegerVector counts_pos(n_bins);
    IntegerVector counts_neg(n_bins);
    NumericVector ids(n_bins);

    double total_iv = 0.0;

    for (size_t i = 0; i < n_bins; ++i) {
      bin_names[i] = join_categories(bins_[i]);
      woes[i] = bins_[i].woe;
      ivs[i] = bins_[i].iv;
      counts[i] = bins_[i].count;
      counts_pos[i] = bins_[i].count_pos;
      counts_neg[i] = bins_[i].count_neg;
      ids[i] = static_cast<double>(i + 1);

      total_iv += bins_[i].iv;
    }

    return Rcpp::List::create(
        Named("id") = ids, Named("bin") = bin_names, Named("woe") = woes,
        Named("iv") = ivs, Named("count") = counts,
        Named("count_pos") = counts_pos, Named("count_neg") = counts_neg,
        Named("total_iv") = total_iv, Named("converged") = converged_,
        Named("iterations") = iterations_run_);
  }
};

// [[Rcpp::export]]
Rcpp::List optimal_binning_categorical_jedi(
    Rcpp::IntegerVector target, Rcpp::StringVector feature, int min_bins = 3,
    int max_bins = 5, double bin_cutoff = 0.05, int max_n_prebins = 20,
    std::string bin_separator = "%;%", double convergence_threshold = 1e-6,
    int max_iterations = 1000) {
  // Preliminary validations
  if (feature.size() == 0 || target.size() == 0) {
    stop("Feature and target vectors cannot be empty");
  }

  if (feature.size() != target.size()) {
    stop("Feature and target vectors must have the same length");
  }

  const R_xlen_t n = target.size();
  const int *y = INTEGER(target);
  int other_bits = 0;
  for (R_xlen_t i = 0; i < n; ++i) {
    other_bits |= y[i] & ~1; // NA_INTEGER also sets a bit
  }
  const bool binary_target = other_bits == 0;

  // Any other class is an error raised below; only the levels matter then.
  std::vector<int> no_events;
  if (!binary_target) {
    const int *na = std::find(y, y + n, NA_INTEGER);
    if (na != y + n) {
      stop("Target cannot contain NA values at position %d",
           static_cast<long long>(na - y) + 1);
    }
    no_events.assign(static_cast<size_t>(n), 0);
    y = no_events.data();
  }
  std::vector<CategoryCount> levels = count_categories(feature, y);

  // NA is counted as the category "NA".
  int na_feature_count = 0;
  for (const auto &l : levels) {
    if (l.name == CHAR(NA_STRING))
      na_feature_count = l.count_pos + l.count_neg;
  }

  // Warn about NA values in feature
  if (na_feature_count > 0) {
    Rcpp::warning(
        "%d missing values found in feature and converted to \"NA\" category.",
        na_feature_count);
  }

  try {
    OBC_JEDI jedi(std::move(levels), binary_target, min_bins, max_bins,
                  bin_cutoff, max_n_prebins, bin_separator,
                  convergence_threshold, max_iterations);
    jedi.fit();
    return jedi.get_results();
  } catch (const std::exception &e) {
    Rcpp::stop("Error in optimal_binning_categorical_jedi: %s", e.what());
  }
}
