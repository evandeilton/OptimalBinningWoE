// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>


// Include shared headers
#include "common/chi_square_utils.h"
#include "common/fast_prebin.h"
#include "common/optimal_binning_common.h"

using namespace Rcpp;
using namespace OptimalBinning;

// =============================================================================
// NUMERICAL STABILITY UTILITIES
// =============================================================================

// Unnamed namespace: OBC_CM_v5.cpp defines helpers with the same signatures.
namespace {

/**
 * @brief Safe logarithm with underflow protection
 * @param x Input value
 * @param epsilon Minimum value before log (default: EPSILON, 1e-10)
 * @return log(max(x, epsilon))
 *
 * Uses OptimalBinning::EPSILON (1e-10, common/optimal_binning_common.h) so
 * the WoE/IV underflow floor matches the other algorithms.
 */
inline double safe_log(double x, double epsilon = EPSILON) {
  return std::log(std::max(x, epsilon));
}

/**
 * @brief Safe division with zero denominator protection
 * @param num Numerator
 * @param denom Denominator
 * @param epsilon Minimum denominator magnitude (default: 1e-12)
 * @return num/denom with protection against division by zero
 */
inline double safe_divide(double num, double denom, double epsilon = 1e-12) {
  if (std::abs(denom) < epsilon) {
    return 0.0;
  }
  return num / denom;
}

/**
 * @brief Clamp value to range [min_val, max_val]
 * @param value Value to clamp
 * @param min_val Minimum allowed value
 * @param max_val Maximum allowed value
 * @return Clamped value
 */
inline double clamp(double value, double min_val, double max_val) {
  return std::max(min_val, std::min(value, max_val));
}

// =============================================================================
// BIN STRUCTURE
// =============================================================================

/**
 * @brief Bin (lower_bound, upper_bound] with its counts, WoE and IV
 */
struct CMBin {
  double lower_bound;
  double upper_bound;
  int count;
  int count_pos;
  int count_neg;
  double woe;
  double iv;

  /// Only events or only non-events
  bool is_pure() const { return count_pos == 0 || count_neg == 0; }
};

// =============================================================================
// OPTIMAL BINNING NUMERICAL CLASS (ENHANCED)
// =============================================================================

/**
 * @brief Optimal Binning for Numerical Variables using Chi-Merge
 *
 * Implementation of the Chi-Merge and Chi2 algorithms for numerical variables,
 * based on Kerber (1992) and Liu & Setiono (1995)
 *
 * Time Complexity: expected O(n + k^2) where n = observations and k = initial
 * bins (about max(max_bins, sqrt(n)), capped by max_n_prebins)
 * Space Complexity: O(n)
 */
class OBN_CM {
private:
  // Input data (not owned; no missing values, target is 0/1)
  const double *feature;
  const int *target;
  const size_t n_obs;
  int min_bins;
  int max_bins;
  const double bin_cutoff;
  int max_n_prebins;
  const double convergence_threshold;
  const int max_iterations;
  const std::string init_method;
  const double chi_merge_threshold;
  const bool use_chi2_algorithm;

  // Internal state
  std::vector<CMBin> bins;
  bool converged;
  int iterations_run;
  int total_pos;
  int total_neg;
  bool is_increasing;
  std::vector<std::string> warnings;

  // Chi-square statistic of every adjacent pair: chi_adj[i] belongs to
  // (bins[i], bins[i+1]). Merging bins i and i+1 only changes the two pairs
  // that touch the merged bin, so merge_bins() drops one entry and recomputes
  // at most two -- O(B) per merge instead of recomputing every pair. The
  // vector stays aligned with bins, so no entry can refer to a merged pair.
  std::vector<double> chi_adj;

  // Number of bins without events or without non-events.
  size_t pure_bins;

  /**
   * @brief Calculate chi-square statistic between two bins with continuity
   * correction
   *
   * Calculates the chi-square statistic as per Kerber (1992)
   *
   * @param bin1 First bin
   * @param bin2 Second bin
   * @return double Chi-square statistic
   */
  static double calculate_chi_square(const CMBin &bin1, const CMBin &bin2) {
    return OptimalBinning::calculate_chi_square(bin1.count_pos, bin1.count_neg,
                                                bin2.count_pos, bin2.count_neg);
  }

  /**
   * @brief Merge adjacent bins
   *
   * @param index Index of the first bin to merge
   */
  void merge_bins(size_t index) {
    if (index >= bins.size() - 1)
      return;

    CMBin &left = bins[index];
    const CMBin &right = bins[index + 1];

    pure_bins -= static_cast<size_t>(left.is_pure()) + static_cast<size_t>(right.is_pure());

    left.upper_bound = right.upper_bound;
    left.count += right.count;
    left.count_pos += right.count_pos;
    left.count_neg += right.count_neg;
    pure_bins += static_cast<size_t>(left.is_pure());

    bins.erase(bins.begin() + static_cast<std::ptrdiff_t>(index) + 1);

    // Keep the adjacent-pair statistics in sync (see chi_adj).
    if (chi_adj.size() == bins.size()) {
      chi_adj.erase(chi_adj.begin() + static_cast<std::ptrdiff_t>(index));
      if (index > 0)
        chi_adj[index - 1] = calculate_chi_square(bins[index - 1], bins[index]);
      if (index + 1 < bins.size())
        chi_adj[index] = calculate_chi_square(bins[index], bins[index + 1]);
    } else {
      rebuild_chi_adj();
    }
  }

  /**
   * @brief Recompute the chi-square statistic of every adjacent pair
   */
  void rebuild_chi_adj() {
    chi_adj.assign(bins.size() > 0 ? bins.size() - 1 : 0, 0.0);
    for (size_t i = 0; i + 1 < bins.size(); ++i)
      chi_adj[i] = calculate_chi_square(bins[i], bins[i + 1]);
  }

  /**
   * @brief Merge bins with zero counts in any class
   *
   * A bin without events (or without non-events) is the MOST informative bin,
   * not an invalid one: its WoE is finite thanks to the +0.5 smoothing and the
   * MIN_WOE/MAX_WOE clamp of calculate_woe_iv(). Merging pure bins is therefore
   * optional and never takes the bin count below min_bins, so a perfectly
   * separating feature such as y = 1[x > 0] keeps its separating bins.
   */
  void merge_zero_bins() {
    if (pure_bins == 0)
      return;

    bool merged = true;
    int merge_attempts = 0;
    const int max_merge_attempts = static_cast<int>(bins.size());
    const size_t floor_bins = static_cast<size_t>(std::max(min_bins, 1));

    while (merged && bins.size() > floor_bins &&
           merge_attempts < max_merge_attempts) {
      merged = false;

      // Two adjacent pure bins of the same class have the same empirical
      // rate, so merging them loses nothing: do those merges first, so that
      // min_bins never leaves two pure bins of one class side by side.
      size_t best_idx = bins.size();
      for (size_t i = 0; i + 1 < bins.size(); ++i) {
        const bool both_no_events =
            bins[i].count_pos == 0 && bins[i + 1].count_pos == 0;
        const bool both_no_nonevents =
            bins[i].count_neg == 0 && bins[i + 1].count_neg == 0;
        if (both_no_events || both_no_nonevents) {
          best_idx = i;
          break;
        }
      }
      // Otherwise the leftmost pure bin goes to its only neighbor (edge bins)
      // or to the neighbor with the smaller chi-square.
      if (best_idx == bins.size()) {
        for (size_t i = 0; i < bins.size(); ++i) {
          if (bins[i].count_pos == 0 || bins[i].count_neg == 0) {
            if (i == 0) {
              best_idx = 0;
            } else if (i == bins.size() - 1) {
              best_idx = i - 1;
            } else {
              const double chi_left = calculate_chi_square(bins[i - 1], bins[i]);
              const double chi_right = calculate_chi_square(bins[i], bins[i + 1]);
              best_idx = chi_left < chi_right ? i - 1 : i;
            }
            break;
          }
        }
      }

      if (best_idx < bins.size()) {
        merge_bins(best_idx);
        merged = true;
        merge_attempts++;
      }
    }
  }

  /**
   * @brief Calculate Weight of Evidence and Information Value for all bins
   */
  void calculate_woe_iv() {
    if (total_pos < 1 || total_neg < 1) {
      // Recalculate totals if needed
      total_pos = 0;
      total_neg = 0;
      for (const auto &bin : bins) {
        total_pos += bin.count_pos;
        total_neg += bin.count_neg;
      }
    }

    // Avoid division by zero
    if (total_pos < 1 || total_neg < 1) {
      for (auto &bin : bins) {
        bin.woe = 0.0;
        bin.iv = 0.0;
      }
      return;
    }

    for (auto &bin : bins) {
      // Calculate proportions with Laplace smoothing
      const double pos_rate =
          safe_divide(bin.count_pos + 0.5, total_pos + 1.0, EPSILON);
      const double neg_rate =
          safe_divide(bin.count_neg + 0.5, total_neg + 1.0, EPSILON);

      // Calculate WoE with safeguards
      bin.woe = safe_log(pos_rate / neg_rate);
      bin.woe = clamp(bin.woe, MIN_WOE, MAX_WOE);

      bin.iv = (pos_rate - neg_rate) * bin.woe;
    }
  }

  /**
   * @brief Record a low/high total-IV note for the FINAL binning
   *
   * Called once on the final binning (not from calculate_woe_iv(), which runs
   * after every merge), so the note quotes the IV of the result only once.
   */
  void add_iv_warning() {
    double total_iv = 0.0;
    for (const auto &bin : bins) total_iv += bin.iv;
    if (total_iv < 0.02) {
      warnings.push_back("Low total IV (" + std::to_string(total_iv) +
                         ") - feature may have low predictive power");
    } else if (total_iv > 0.5) {
      warnings.push_back("High total IV (" + std::to_string(total_iv) +
                         ") - check for overfitting");
    }
  }

  /**
   * @brief Determine if WoE is monotonically increasing or decreasing
   *
   * @return true if monotonic
   */
  bool is_monotonic() const {
    if (bins.size() <= 2)
      return true;

    // Determine direction (increasing or decreasing) from first two bins
    const bool increasing = (bins[1].woe >= bins[0].woe - EPSILON);

    // Check the entire sequence for monotonicity
    for (size_t i = 2; i < bins.size(); ++i) {
      if ((increasing && bins[i].woe < bins[i - 1].woe - EPSILON) ||
          (!increasing && bins[i].woe > bins[i - 1].woe + EPSILON)) {
        return false;
      }
    }

    return true;
  }

  /**
   * @brief Determine monotonicity direction using linear regression
   */
  void determine_monotonicity_direction() {
    if (bins.size() < 3) {
      is_increasing = true;
      return;
    }

    // Calculate trend using linear regression
    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;
    int n = static_cast<int>(bins.size());

    for (int i = 0; i < n; ++i) {
      double x = static_cast<double>(i);
      double y = bins[i].woe;
      sum_x += x;
      sum_y += y;
      sum_xy += x * y;
      sum_x2 += x * x;
    }

    double slope_numerator = n * sum_xy - sum_x * sum_y;
    double slope_denominator = n * sum_x2 - sum_x * sum_x;

    if (std::abs(slope_denominator) < EPSILON) {
      is_increasing = true; // Default to increasing if trend is flat
    } else {
      double slope = slope_numerator / slope_denominator;
      is_increasing = (slope >= 0);
    }
  }

  /**
   * @brief Number of initial bins, at least 2 and adjusted to respect max_bins
   */
  int initial_bin_count() const {
    const int root = static_cast<int>(std::sqrt(static_cast<double>(n_obs)));
    return std::max(2, std::min(max_n_prebins, std::max(max_bins, root)));
  }

  /**
   * @brief Turn consecutive blocks into bins, dropping the empty ones
   *
   * The range of an empty block joins the next bin, which is what the remaining
   * cutpoints imply. Labels are contiguous: each lower bound is the previous
   * upper bound, and the outer bounds are infinite.
   */
  void set_bins(const std::vector<ValueBlock> &blocks) {
    bins.clear();
    bins.reserve(blocks.size());
    pure_bins = 0;
    for (const ValueBlock &block : blocks) {
      if (block.count == 0)
        continue;
      CMBin bin{};
      bin.lower_bound = bins.empty() ? -std::numeric_limits<double>::infinity()
                                     : bins.back().upper_bound;
      bin.upper_bound = block.upper;
      bin.count = static_cast<int>(block.count);
      bin.count_pos = static_cast<int>(block.count_pos);
      bin.count_neg = bin.count - bin.count_pos;
      pure_bins += static_cast<size_t>(bin.is_pure());
      bins.push_back(bin);
    }
    if (!bins.empty())
      bins.back().upper_bound = std::numeric_limits<double>::infinity();
    chi_adj.clear();
  }

  /**
   * @brief Initial binning via equal frequency (quantiles)
   *
   * Chunks of records_per_bin ordered observations; a chunk that ends inside a
   * run of tied values is extended to the end of the run, so no value is ever
   * split across two bins, including a run of ties that reaches into the
   * final chunk. Each bin is labeled (previous upper; own upper], so
   * consecutive labels leave no gap.
   */
  void initial_binning_equal_frequency() {
    const size_t records_per_bin =
        std::max<size_t>(1, n_obs / static_cast<size_t>(initial_bin_count()));
    set_bins(EqualFrequencyBlocks(feature, target, n_obs).cut(records_per_bin));
  }

  /**
   * @brief Initial binning via equal width
   *
   * Observations are assigned with the same right-closed rule that the emitted
   * cutpoints imply: a value lies in the first bin whose upper bound is >= it,
   * so a value on a boundary stays in the bin below, as the "(a;b]" labels
   * say. No floor((x - min) / width) is taken, which also avoids Inf / Inf
   * when max - min overflows (e.g. -1e308 and 1e308).
   */
  void initial_binning_equal_width() {
    // Range of the FINITE values: -Inf/+Inf observations fall in the
    // first/last bin and must not make the width infinite.
    double min_val = std::numeric_limits<double>::infinity();
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n_obs; ++i) {
      const double v = feature[i];
      if (!std::isfinite(v)) continue;
      if (v < min_val) min_val = v;
      if (v > max_val) max_val = v;
    }
    if (!(max_val > min_val)) {
      // Fewer than two distinct finite values: no width to divide. At most
      // three distinct values are left (-Inf, the finite one and +Inf).
      initial_binning_unique_values(distinct_up_to(feature, n_obs, 4));
      return;
    }

    // Interior boundaries min + k * width, k = 1 .. n_prebins - 1. When the
    // range itself overflows, the same boundaries are formed from half-values.
    const int n_prebins = initial_bin_count();
    std::vector<double> cuts(static_cast<size_t>(n_prebins - 1));
    const double range = max_val - min_val;
    if (std::isfinite(range)) {
      const double bin_width = range / n_prebins;
      for (int i = 0; i < n_prebins - 1; ++i)
        cuts[static_cast<size_t>(i)] = min_val + (i + 1) * bin_width;
    } else {
      const double half_width = (max_val * 0.5 - min_val * 0.5) / n_prebins;
      for (int i = 0; i < n_prebins - 1; ++i)
        cuts[static_cast<size_t>(i)] = 2.0 * (min_val * 0.5 + (i + 1) * half_width);
    }
    set_bins(count_intervals(feature, target, n_obs, cuts));
  }

  /**
   * @brief Initial binning with one bin per distinct value
   *
   * @param unique_values All the distinct values, ascending
   */
  void initial_binning_unique_values(const std::vector<double> &unique_values) {
    // Cut points: every distinct value except the largest, finite only (a
    // -Inf cut would create the bin "(-Inf;-Inf]").
    std::vector<double> cuts;
    for (size_t i = 0; i + 1 < unique_values.size(); ++i)
      if (std::isfinite(unique_values[i])) cuts.push_back(unique_values[i]);
    set_bins(count_intervals(feature, target, n_obs, cuts));
  }

  /**
   * @brief Enforce bin limit constraints
   *
   * Make sure we respect max_bins by merging bins with lowest chi-square
   */
  void enforce_bin_limits() {
    // If we have more than max_bins, continue merging until we reach max_bins
    while (bins.size() > static_cast<size_t>(max_bins)) {
      // Find pair with minimum chi-square
      std::pair<double, size_t> min_chi_pair = find_min_chi_square_pair();
      merge_bins(min_chi_pair.second);

      // Handle bins with zero counts
      merge_zero_bins();
    }

    // If we somehow end up with fewer than min_bins, reset min_bins
    if (bins.size() < static_cast<size_t>(min_bins)) {
      min_bins = static_cast<int>(bins.size());
    }

    // Update WoE/IV after bin limit enforcement
    calculate_woe_iv();
  }

  /**
   * @brief Main Chi-Merge algorithm implementation
   *
   * Based on Kerber (1992)
   */
  void chi_merge() {
    // Get chi-square critical value based on threshold
    double critical_value = chi_square_critical_value(chi_merge_threshold);

    double prev_total_iv = 0.0;
    converged = false;

    for (iterations_run = 0; iterations_run < max_iterations;
         ++iterations_run) {
      // Stop if we've reached minimum bins
      if (bins.size() <= static_cast<size_t>(min_bins)) {
        converged = true;
        break;
      }

      // Find pair with minimum chi-square
      std::pair<double, size_t> min_chi_pair = find_min_chi_square_pair();
      double min_chi_square = min_chi_pair.first;
      size_t merge_index = min_chi_pair.second;

      // Check if we should stop based on statistical significance OR bin count
      // This prioritizes bin count over significance
      if (bins.size() <= static_cast<size_t>(max_bins)) {
        converged = true;
        break;
      }

      // If chi-square exceeds critical value and we're within bin count limits,
      // we can stop
      if (min_chi_square > critical_value &&
          bins.size() <= static_cast<size_t>(max_bins + 3)) {
        converged = true;
        break;
      }

      // Merge bins with lowest chi-square
      merge_bins(merge_index);

      // Handle bins with zero counts
      merge_zero_bins();

      // Calculate WoE and IV
      calculate_woe_iv();

      // Calculate total IV for convergence check
      double total_iv = std::accumulate(
          bins.begin(), bins.end(), 0.0,
          [](double sum, const CMBin &b) { return sum + b.iv; });

      // Check for convergence based on IV change
      if (std::abs(total_iv - prev_total_iv) < convergence_threshold) {
        converged = true;
        break;
      }

      prev_total_iv = total_iv;
    }

    // Mark as converged if we've reached max iterations
    if (iterations_run >= max_iterations) {
      converged = true;
    }

    // Enforce max_bins constraint regardless of other criteria
    enforce_bin_limits();
  }

  /**
   * @brief Implementation of Chi2 algorithm
   *
   * Based on Liu & Setiono (1995)
   */
  void chi2_algorithm() {
    // Chi2 uses multiple phases with decreasing significance levels
    const std::vector<double> significance_levels = {0.5,  0.1,   0.05,
                                                     0.01, 0.005, 0.001};

    converged = false;
    iterations_run = 0;

    // Multiple phases with different significance levels
    for (double significance : significance_levels) {
      // Set current significance level
      double current_critical_value =
          chi_square_critical_value(significance);

      // Continue merging until no more bins can be merged
      bool continue_merging = true;
      int phase_iterations = 0;

      while (continue_merging && phase_iterations < max_iterations) {
        // Stop if we've reached minimum bins
        if (bins.size() <= static_cast<size_t>(min_bins)) {
          converged = true;
          break;
        }

        // Check if we're already at max_bins
        if (bins.size() <= static_cast<size_t>(max_bins)) {
          converged = true;
          break;
        }

        // Find pair with minimum chi-square
        std::pair<double, size_t> min_chi_pair = find_min_chi_square_pair();
        double min_chi_square = min_chi_pair.first;
        size_t merge_index = min_chi_pair.second;

        // Stop if chi-square exceeds threshold for this phase
        if (min_chi_square > current_critical_value) {
          continue_merging = false;
          break;
        }

        // Merge bins with lowest chi-square
        merge_bins(merge_index);

        // Handle bins with zero counts
        merge_zero_bins();

        // Calculate WoE and IV
        calculate_woe_iv();

        // Track iterations
        phase_iterations++;
        iterations_run++;
      }

      // Check inconsistency rate (Chi2 feature selection)
      if (calculate_inconsistency_rate() < 0.05) {
        break; // Feature is discriminative enough
      }

      // Check if we've reached target bins
      if (bins.size() <= static_cast<size_t>(max_bins)) {
        converged = true;
        break;
      }
    }

    // Enforce bin limits regardless of previous steps
    enforce_bin_limits();

    // Final adjustments to enforce monotonicity
    enforce_monotonicity();
  }

  /**
   * @brief Calculate inconsistency rate for Chi2 algorithm
   *
   * @return double Inconsistency rate (0-1)
   */
  double calculate_inconsistency_rate() const {
    // An observation is inconsistent when it is not of the majority class of
    // its bin, so each bin contributes its minority count.
    double inconsistent_count = 0.0;
    for (const auto &bin : bins)
      inconsistent_count += std::min(bin.count_pos, bin.count_neg);
    return safe_divide(inconsistent_count, static_cast<double>(n_obs));
  }

  /**
   * @brief Merge rare bins
   *
   * Merges bins with frequency less than bin_cutoff
   */
  void merge_rare_bins() {
    const double total_count = static_cast<double>(n_obs);
    bool merged_bins = true;

    while (merged_bins && bins.size() > static_cast<size_t>(min_bins)) {
      merged_bins = false;

      for (size_t i = 0; i < bins.size();) {
        const double freq = safe_divide(bins[i].count, total_count);

        if (freq < bin_cutoff) {
          // At the start, merge with the next bin
          if (i == 0) {
            if (bins.size() > 1) {
              merge_bins(0);
              merged_bins = true;

              // Reset and check from beginning
              i = 0;
              continue;
            }
          }
          // At the end, merge with the previous bin
          else if (i == bins.size() - 1) {
            merge_bins(i - 1);
            merged_bins = true;

            // Reset and check from beginning
            i = 0;
            continue;
          }
          // In the middle, merge with the more similar bin
          else {
            double chi_left = calculate_chi_square(bins[i - 1], bins[i]);
            double chi_right = calculate_chi_square(bins[i], bins[i + 1]);

            merge_bins(chi_left < chi_right ? i - 1 : i);
            merged_bins = true;

            // Reset and check from beginning
            i = 0;
            continue;
          }
        }

        // Move to next bin if no merge happened
        ++i;
      }

      if (merged_bins) {
        merge_zero_bins();
        calculate_woe_iv();
      }
    }

    // Enforce bin limits after merging rare bins
    enforce_bin_limits();
  }

  /**
   * @brief Enforce monotonicity of Weight of Evidence
   *
   * Merges bins to create monotonic WoE pattern
   */
  void enforce_monotonicity() {
    if (bins.size() <= 2)
      return;

    // Determine monotonicity direction
    determine_monotonicity_direction();

    int monotonicity_iterations = 0;
    const int max_monotonicity_iterations = 100; // Avoid infinite loops

    while (!is_monotonic() && bins.size() > static_cast<size_t>(min_bins) &&
           monotonicity_iterations < max_monotonicity_iterations) {

      // Find first violation of monotonicity
      size_t violation_index = 0;

      for (size_t i = 1; i < bins.size(); ++i) {
        bool is_violation = is_increasing
                                ? (bins[i].woe < bins[i - 1].woe - EPSILON)
                                : (bins[i].woe > bins[i - 1].woe + EPSILON);

        if (is_violation) {
          violation_index = i - 1;
          break;
        }
      }

      // Merge bins at violation point
      merge_bins(violation_index);
      merge_zero_bins();
      calculate_woe_iv();

      monotonicity_iterations++;
    }

    // If we can't achieve monotonicity through merging, enforce it by sorting
    if (!is_monotonic() &&
        monotonicity_iterations >= max_monotonicity_iterations) {
      // Sort bins by their boundaries (they should already be in this order)
      std::sort(bins.begin(), bins.end(),
                [](const CMBin &a, const CMBin &b) {
                  return a.lower_bound < b.lower_bound;
                });

      // Recalculate WoE and IV
      calculate_woe_iv();
    }

    // Make sure we still respect bin limits
    enforce_bin_limits();
  }

  /**
   * @brief Find the pair of adjacent bins with lowest chi-square
   *
   * @return std::pair<double, size_t> Minimum chi-square value and index
   */
  std::pair<double, size_t> find_min_chi_square_pair() {
    double min_chi_square = std::numeric_limits<double>::max();
    size_t min_index = 0;

    if (chi_adj.size() + 1 != bins.size())
      rebuild_chi_adj();

    for (size_t i = 0; i < chi_adj.size(); ++i) {
      const double chi_square = chi_adj[i];

      if (chi_square < min_chi_square) {
        min_chi_square = chi_square;
        min_index = i;
      }
    }

    return {min_chi_square, min_index};
  }

  /**
   * @brief Chi-square critical value (df = 1) for a significance level
   *
   * The documented meaning of chi_merge_threshold is a significance level
   * alpha: a pair is significantly different when its p-value is below alpha,
   * i.e. when chi2 > qchisq(1 - alpha, 1) (3.841 for alpha = 0.05). Any alpha
   * in (0, 1) is computed exactly, not looked up in a table.
   *
   * @param significance Significance level in (0, 1)
   * @return double Critical chi-square value
   */
  static double chi_square_critical_value(double significance) {
    return R::qchisq(1.0 - significance, 1.0, 1, 0);
  }

public:
  /**
   * @brief Construct a new Optimal Binning Numerical CM object
   *
   * @param feature_ Feature values, without NaN
   * @param target_ Binary target values (0/1)
   * @param n_obs_ Number of observations
   * @param min_bins_ Minimum number of bins
   * @param max_bins_ Maximum number of bins
   * @param bin_cutoff_ Minimum frequency for a bin
   * @param max_n_prebins_ Maximum number of initial bins
   * @param convergence_threshold_ Convergence threshold for IV
   * @param max_iterations_ Maximum number of iterations
   * @param init_method_ Initialization method ("equal_width",
   * "equal_frequency")
   * @param chi_merge_threshold_ Significance level for chi-square test
   * @param use_chi2_algorithm_ Whether to use Chi2 algorithm
   */
  OBN_CM(const double *feature_, const int *target_, size_t n_obs_,
         int min_bins_, int max_bins_, double bin_cutoff_, int max_n_prebins_,
         double convergence_threshold_, int max_iterations_,
         std::string init_method_ = "equal_frequency",
         double chi_merge_threshold_ = 0.05, bool use_chi2_algorithm_ = false)
      : feature(feature_), target(target_), n_obs(n_obs_), min_bins(min_bins_),
        max_bins(max_bins_), bin_cutoff(bin_cutoff_),
        max_n_prebins(max_n_prebins_),
        convergence_threshold(convergence_threshold_),
        max_iterations(max_iterations_), init_method(init_method_),
        chi_merge_threshold(chi_merge_threshold_),
        use_chi2_algorithm(use_chi2_algorithm_), converged(false),
        iterations_run(0), total_pos(0), total_neg(0), is_increasing(true),
        warnings(), pure_bins(0) {

    // Validate inputs (basic validation, additional validation in fit())
    if (n_obs == 0) {
      throw std::invalid_argument("Input vectors cannot be empty.");
    }
    if (min_bins < 2) {
      throw std::invalid_argument("min_bins must be >= 2.");
    }
    if (max_bins < min_bins) {
      Rcpp::warning("max_bins (%d) is less than min_bins (%d), setting "
                    "max_bins = min_bins",
                    max_bins, min_bins);
      max_bins = min_bins;
    }
    if (bin_cutoff <= 0 || bin_cutoff >= 1) {
      throw std::invalid_argument("bin_cutoff must be between 0 and 1.");
    }
    if (max_n_prebins < max_bins) {
      Rcpp::warning("max_n_prebins (%d) is less than max_bins (%d), setting "
                    "max_n_prebins = max_bins",
                    max_n_prebins, max_bins);
      max_n_prebins = max_bins;
    }
    if (convergence_threshold <= 0) {
      throw std::invalid_argument("convergence_threshold must be positive.");
    }
    if (max_iterations <= 0) {
      throw std::invalid_argument("max_iterations must be positive.");
    }
    if (chi_merge_threshold <= 0 || chi_merge_threshold >= 1) {
      throw std::invalid_argument(
          "chi_merge_threshold must be between 0 and 1.");
    }
  }

  /**
   * @brief Perform binning optimization
   */
  void fit() {
    auto start_time = std::chrono::high_resolution_clock::now();

    // Count positive and negative cases
    total_pos = std::accumulate(target, target + n_obs, 0);
    total_neg = static_cast<int>(n_obs) - total_pos;

    // Validate target composition
    if (total_pos == 0 || total_neg == 0) {
      throw std::runtime_error(
          "Target is constant (all 0s or all 1s), making binning impossible.");
    }

    // Distinct values, counted only as far as the checks below need them
    const std::vector<double> unique_values = distinct_up_to(
        feature, n_obs, static_cast<size_t>(std::max(min_bins, 3)));

    // If we have very few unique values, adjust bin limits
    if (unique_values.size() < static_cast<size_t>(min_bins)) {
      warnings.push_back("Feature has only " +
                         std::to_string(unique_values.size()) +
                         " unique values, setting min_bins = " +
                         std::to_string(unique_values.size()));
      min_bins = static_cast<int>(unique_values.size());
      if (max_bins < min_bins) {
        max_bins = min_bins;
      }
    }

    // Special case for very few unique values. One bin per value; pure bins
    // are kept, so a binary flag whose level 0 has no events keeps two bins.
    if (unique_values.size() <= 2) {
      initial_binning_unique_values(unique_values);
      calculate_woe_iv();
      add_iv_warning();
      converged = true;
      iterations_run = 0;
      return;
    }

    // Initial binning based on method
    if (init_method == "equal_width") {
      initial_binning_equal_width();
    } else {
      // Default to equal frequency
      initial_binning_equal_frequency();
    }

    // Immediately enforce max_bins constraint if we have too many initial bins
    if (bins.size() > static_cast<size_t>(max_bins)) {
      enforce_bin_limits();
    }

    // Merge bins with zero counts and calculate initial WoE/IV
    merge_zero_bins();
    calculate_woe_iv();

    // Apply Chi-Merge or Chi2 algorithm
    if (use_chi2_algorithm) {
      chi2_algorithm();
    } else {
      chi_merge();
      merge_rare_bins();
      enforce_monotonicity();

      // Final enforcement of bin limits
      enforce_bin_limits();
    }

    // Final WoE/IV calculation
    calculate_woe_iv();
    add_iv_warning();

    // Verify bin count constraints
    if (bins.size() > static_cast<size_t>(max_bins)) {
      warnings.push_back("Failed to respect max_bins constraint. Requested " +
                         std::to_string(max_bins) + " bins, got " +
                         std::to_string(bins.size()) + " bins.");
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                        end_time - start_time)
                        .count();
    warnings.push_back("Execution time: " + std::to_string(duration) + " ms");
  }

  /**
   * @brief Get binning results as R list
   *
   * @return Rcpp::List Results of binning
   */
  Rcpp::List get_results() const {
    // Initialize vectors for results
    Rcpp::StringVector bin_names(bins.size());
    Rcpp::NumericVector bin_woe(bins.size());
    Rcpp::NumericVector bin_iv(bins.size());
    Rcpp::IntegerVector bin_count(bins.size());
    Rcpp::IntegerVector bin_count_pos(bins.size());
    Rcpp::IntegerVector bin_count_neg(bins.size());
    Rcpp::NumericVector bin_cutpoints;

    // Format output with appropriate precision
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);

    for (size_t i = 0; i < bins.size(); ++i) {
      const auto &bin = bins[i];
      oss.str("");

      // Format bin name with infinity handling
      if (bin.lower_bound == -std::numeric_limits<double>::infinity()) {
        oss << "(-Inf";
      } else {
        oss << "(" << bin.lower_bound;
      }

      oss << ";";

      if (bin.upper_bound == std::numeric_limits<double>::infinity()) {
        oss << "+Inf]";
      } else {
        oss << bin.upper_bound << "]";
      }

      bin_names[i] = oss.str();
      bin_woe[i] = bin.woe;
      bin_iv[i] = bin.iv;
      bin_count[i] = bin.count;
      bin_count_pos[i] = bin.count_pos;
      bin_count_neg[i] = bin.count_neg;

      // Save cutpoints (for use in prediction)
      if (bin.upper_bound != std::numeric_limits<double>::infinity() &&
          i != bins.size() - 1) {
        bin_cutpoints.push_back(bin.upper_bound);
      }
    }

    // Create 1-based indices for R
    Rcpp::NumericVector ids(bin_names.size());
    for (int i = 0; i < bin_names.size(); i++) {
      ids[i] = i + 1;
    }

    // Calculate total IV
    double total_iv = std::accumulate(
        bins.begin(), bins.end(), 0.0,
        [](double sum, const CMBin &b) { return sum + b.iv; });

    // Build result list
    return Rcpp::List::create(
        Rcpp::Named("id") = ids, Rcpp::Named("bin") = bin_names,
        Rcpp::Named("woe") = bin_woe, Rcpp::Named("iv") = bin_iv,
        Rcpp::Named("count") = bin_count,
        Rcpp::Named("count_pos") = bin_count_pos,
        Rcpp::Named("count_neg") = bin_count_neg,
        Rcpp::Named("cutpoints") = bin_cutpoints,
        Rcpp::Named("converged") = converged,
        Rcpp::Named("iterations") = iterations_run,
        Rcpp::Named("total_iv") = total_iv,
        Rcpp::Named("monotonic") = is_monotonic(),
        Rcpp::Named("algorithm") = use_chi2_algorithm ? "Chi2" : "ChiMerge",
        Rcpp::Named("requested_min_bins") = min_bins,
        Rcpp::Named("requested_max_bins") = max_bins,
        Rcpp::Named("warnings") = warnings);
  }
};

} // namespace

// [[Rcpp::export]]
Rcpp::List optimal_binning_numerical_cm(
    Rcpp::IntegerVector target, Rcpp::NumericVector feature, int min_bins = 3,
    int max_bins = 5, double bin_cutoff = 0.05, int max_n_prebins = 20,
    double convergence_threshold = 1e-6, int max_iterations = 1000,
    std::string init_method = "equal_frequency",
    double chi_merge_threshold = 0.05, bool use_chi2_algorithm = false) {
  // Validate inputs with clear error messages
  if (target.size() != feature.size()) {
    Rcpp::stop(
        "Target and feature must have the same size (target: %d, feature: %d)",
        target.size(), feature.size());
  }
  if (target.size() == 0) {
    Rcpp::stop("Input vectors cannot be empty.");
  }
  if (min_bins < 2) {
    Rcpp::stop("min_bins must be >= 2 (received: %d)", min_bins);
  }
  if (max_bins < min_bins) {
    Rcpp::warning(
        "max_bins (%d) is less than min_bins (%d), setting max_bins = min_bins",
        max_bins, min_bins);
    max_bins = min_bins;
  }
  if (bin_cutoff <= 0 || bin_cutoff >= 1) {
    Rcpp::stop("bin_cutoff must be between 0 and 1 (received: %f)", bin_cutoff);
  }
  if (max_n_prebins < max_bins) {
    Rcpp::warning("max_n_prebins (%d) is less than max_bins (%d), setting "
                  "max_n_prebins = max_bins",
                  max_n_prebins, max_bins);
    max_n_prebins = max_bins;
  }
  if (convergence_threshold <= 0) {
    Rcpp::stop("convergence_threshold must be positive (received: %f)",
               convergence_threshold);
  }
  if (max_iterations <= 0) {
    Rcpp::stop("max_iterations must be positive (received: %d)",
               max_iterations);
  }
  if (chi_merge_threshold <= 0 || chi_merge_threshold >= 1) {
    Rcpp::stop("chi_merge_threshold must be between 0 and 1 (received: %f)",
               chi_merge_threshold);
  }
  if (init_method != "equal_width" && init_method != "equal_frequency") {
    Rcpp::warning("Unknown init_method '%s', defaulting to 'equal_frequency'",
                  init_method.c_str());
    init_method = "equal_frequency";
  }

  const R_xlen_t n = feature.size();
  if (n > std::numeric_limits<int>::max()) {
    Rcpp::stop("More than 2^31 - 1 observations are not supported.");
  }

  // Validate target values
  const int *y = target.begin();
  for (R_xlen_t i = 0; i < n; ++i) {
    if (y[i] == NA_INTEGER) {
      Rcpp::stop("Target contains NA values.");
    }
    if (y[i] != 0 && y[i] != 1) {
      Rcpp::stop("Target must contain only 0 or 1 values.");
    }
  }

  // Rows with a missing feature (NA/NaN) are excluded from the fit, as in
  // every other numerical engine; -Inf/+Inf are kept as extreme values and
  // fall in the first/last bin. The data are copied only when a row is dropped.
  const double *x = feature.begin();
  size_t n_used = static_cast<size_t>(n);
  std::vector<double> feature_vec;
  std::vector<int> target_vec;
  const R_xlen_t n_missing =
      std::count_if(x, x + n, [](double v) { return std::isnan(v); });
  if (n_missing == n) {
    Rcpp::stop("Feature has no non-missing values.");
  }
  if (n_missing > 0) {
    n_used = static_cast<size_t>(n - n_missing);
    feature_vec.reserve(n_used);
    target_vec.reserve(n_used);
    for (R_xlen_t i = 0; i < n; ++i) {
      if (std::isnan(x[i])) continue;
      feature_vec.push_back(x[i]);
      target_vec.push_back(y[i]);
    }
    x = feature_vec.data();
    y = target_vec.data();
  }

  try {
    // Create binner object
    OBN_CM binner(x, y, n_used, min_bins, max_bins, bin_cutoff,
                  max_n_prebins, convergence_threshold, max_iterations,
                  init_method, chi_merge_threshold, use_chi2_algorithm);

    // Perform binning
    binner.fit();

    // Return results
    return binner.get_results();
  } catch (const std::exception &e) {
    Rcpp::stop("Error in optimal binning: %s", e.what());
  }
}
