/**
 * @file chi_square_utils.h
 * @brief Chi-square calculations for ChiMerge algorithms
 * 
 * Used by: OptimalBinningNumericalCM, OptimalBinningCategoricalCM
 */

#ifndef OPTIMAL_BINNING_CHI_SQUARE_UTILS_H
#define OPTIMAL_BINNING_CHI_SQUARE_UTILS_H

#include "optimal_binning_common.h"
#include <unordered_map>
#include <utility>
#include <vector>

namespace OptimalBinning {

// The table is a static local of a function: one shared copy with C++11-safe
// initialization, instead of one copy per translation unit.

/**
 * @brief Get the chi-square critical value table (DF=1)
 * Initialized once as a static local — C++11 guarantees thread-safe init.
 */
inline const std::unordered_map<double, double>& chi_square_critical_values_table() {
  static const std::unordered_map<double, double> table = {
    {0.995, 7.879},
    {0.99,  6.635},
    {0.975, 5.024},
    {0.95,  3.841},
    {0.90,  2.706},
    {0.80,  1.642},
    {0.70,  1.074},
    {0.50,  0.455},
    {0.30,  0.148},
    {0.20,  0.064},
    {0.10,  0.016},
    {0.05,  0.004},
    {0.01,  0.0002},
    {0.001, 0.00001}
  };
  return table;
}

/**
 * @brief Get chi-square critical value for given significance level (DF=1)
 * @param significance Significance level (alpha)
 * @return Critical value
 */
inline double get_chi_critical_value(double significance) {
  const auto& table = chi_square_critical_values_table();
  auto it = table.find(significance);
  if (it != table.end()) {
    return it->second;
  }
  // Find closest threshold
  double closest_val = 3.841; // default to 0.95
  double min_diff = std::numeric_limits<double>::max();
  for (const auto& kv : table) {
    double diff = std::abs(kv.first - significance);
    if (diff < min_diff) {
      min_diff = diff;
      closest_val = kv.second;
    }
  }
  return closest_val;
}

/**
 * @brief Calculate chi-square statistic between two bins
 * 
 * Uses Yates' continuity correction.
 * 
 * @param pos1 Positive count in bin 1
 * @param neg1 Negative count in bin 1
 * @param pos2 Positive count in bin 2
 * @param neg2 Negative count in bin 2
 * @param continuity_correction Whether to apply Yates' correction
 * @return Chi-square statistic
 */
inline double calculate_chi_square(
    int pos1, int neg1,
    int pos2, int neg2,
    bool continuity_correction = true
) {
  int total_pos = pos1 + pos2;
  int total_neg = neg1 + neg2;
  int total = total_pos + total_neg;
  int n1 = pos1 + neg1;
  int n2 = pos2 + neg2;
  
  if (total == 0 || total_pos == 0 || total_neg == 0 || n1 == 0 || n2 == 0) {
    return 0.0;
  }
  
  // Products are formed in double: n1 * total_pos overflows int (undefined
  // behavior, garbage expected counts) once the two factors exceed ~46341,
  // i.e. for any pair of bins totalling a few hundred thousand rows. For
  // smaller counts the double product is exact, so the result is unchanged.
  const double dtotal = static_cast<double>(total);
  double expected_pos1 = static_cast<double>(n1) * total_pos / dtotal;
  double expected_neg1 = static_cast<double>(n1) * total_neg / dtotal;
  double expected_pos2 = static_cast<double>(n2) * total_pos / dtotal;
  double expected_neg2 = static_cast<double>(n2) * total_neg / dtotal;
  
  double chi_square = 0.0;
  auto add_term = [&chi_square, continuity_correction](double observed, double expected) {
    if (expected > EPSILON) {
      double diff = std::abs(observed - expected);
      if (continuity_correction) diff -= 0.5;
      diff = std::max(0.0, diff);
      chi_square += (diff * diff) / expected;
    }
  };
  
  add_term(pos1, expected_pos1);
  add_term(neg1, expected_neg1);
  add_term(pos2, expected_pos2);
  add_term(neg2, expected_neg2);
  
  return chi_square;
}

/**
 * @brief Adjacent-pair chi-square merging over a fixed sequence of bins
 *
 * The bins form a linked list over their initial positions, and a tournament
 * tree holds the statistic of each pair (bin, next bin), stored at the position
 * of the left bin. The minimum is read in O(1), leftmost pair first on ties; a
 * merge updates at most three leaves in O(log k).
 */
class ChiMergeList {
private:
  static constexpr double kNoPair = std::numeric_limits<double>::infinity();

  std::vector<int> pos_, neg_;
  std::vector<size_t> prev_, next_; // next_ == k: last bin
  std::vector<double> chi_;         // padded with kNoPair to leaves_ entries
  std::vector<size_t> tree_;        // position of the minimum of each node
  size_t leaves_;
  size_t alive_;

  size_t winner(size_t node) const {
    const size_t l = tree_[2 * node], r = tree_[2 * node + 1];
    return chi_[r] < chi_[l] ? r : l; // ties go to the left
  }

  void refresh(size_t i) {
    chi_[i] = next_[i] < pos_.size()
                  ? calculate_chi_square(pos_[i], neg_[i], pos_[next_[i]], neg_[next_[i]])
                  : kNoPair;
    climb(i);
  }

  void climb(size_t i) {
    for (size_t node = (i + leaves_) / 2; node > 0; node /= 2) tree_[node] = winner(node);
  }

public:
  ChiMergeList(std::vector<int> pos, std::vector<int> neg)
      : pos_(std::move(pos)), neg_(std::move(neg)), prev_(pos_.size()),
        next_(pos_.size()), leaves_(2), alive_(pos_.size()) {
    const size_t k = pos_.size();
    while (leaves_ < k) leaves_ *= 2;
    chi_.assign(leaves_, kNoPair);
    tree_.resize(2 * leaves_);
    for (size_t i = 0; i < k; ++i) {
      prev_[i] = i > 0 ? i - 1 : 0;
      next_[i] = i + 1;
      if (i + 1 < k) chi_[i] = calculate_chi_square(pos_[i], neg_[i], pos_[i + 1], neg_[i + 1]);
    }
    for (size_t i = 0; i < leaves_; ++i) tree_[leaves_ + i] = i;
    for (size_t node = leaves_ - 1; node > 0; --node) tree_[node] = winner(node);
  }

  /// Number of bins left
  size_t size() const { return alive_; }
  /// Position of the left bin of the most similar pair
  size_t best() const { return tree_[1]; }
  /// Chi-square of the most similar pair (+Inf when one bin is left)
  double min_chi() const { return chi_[best()]; }
  /// Position following bin i, or the initial number of bins after the last one
  size_t next(size_t i) const { return next_[i]; }
  int count_pos(size_t i) const { return pos_[i]; }
  int count_neg(size_t i) const { return neg_[i]; }

  /// Merge bin i with the bin that follows it
  void merge(size_t i) {
    const size_t j = next_[i];
    if (j >= pos_.size()) return;
    pos_[i] += pos_[j];
    neg_[i] += neg_[j];
    next_[i] = next_[j];
    if (next_[i] < pos_.size()) prev_[next_[i]] = i;
    chi_[j] = kNoPair;
    climb(j);
    refresh(i);
    if (i > 0) refresh(prev_[i]);
    --alive_;
  }
};

} // namespace OptimalBinning

#endif // OPTIMAL_BINNING_CHI_SQUARE_UTILS_H
