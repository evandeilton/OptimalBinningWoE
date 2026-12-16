// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstring>
#include <numeric>
#include <chrono>


// Include shared headers
#include "common/optimal_binning_common.h"
#include "common/chi_square_utils.h"
#include "common/fast_prebin.h"

using namespace Rcpp;
using namespace OptimalBinning;

namespace {

// Category names that contain bin_separator. A bin label is its categories
// joined with the separator, and obwoe_apply() recovers the categories by
// splitting the label on it, so such a name is cut into pieces that are not
// categories (and a piece equal to another category claims it too). The
// binning itself is unaffected; the caller is warned that its labels are
// ambiguous. Checked over the distinct categories only, so the cost is O(k).
std::size_t count_separator_hits(const std::vector<CategoryCount>& categories,
                                 const std::string& sep, std::string& example) {
  std::size_t hits = 0;
  if (sep.empty()) return 0;
  for (const auto& item : categories) {
    if (std::strstr(item.name, sep.c_str()) != nullptr) {
      // Smallest name, so the warning text does not depend on the order.
      if (hits == 0 || std::strcmp(item.name, example.c_str()) < 0) example = item.name;
      ++hits;
    }
  }
  return hits;
}

inline void warn_separator_hits(const std::string& sep, std::size_t hits,
                                const std::string& example) {
  if (hits == 0) return;
  Rcpp::warning("bin_separator \"%s\" occurs inside %d categor%s of the feature "
                "(e.g. \"%s\"): the bin labels are ambiguous and cannot be split "
                "back into categories. Choose a bin_separator that does not occur "
                "in the category names.",
                sep, hits, (hits == 1 ? "y" : "ies"), example);
}

} // namespace


// =============================================================================
// NUMERICAL STABILITY UTILITIES
// =============================================================================
//
// Unnamed namespace: OBN_CM_v5.cpp defines helpers with the same signatures.
namespace {

/**
 * @brief Safe logarithm with underflow protection
 * @param x Input value
 * @param epsilon Minimum value before log (default: EPSILON, 1e-10)
 * @return log(max(x, epsilon))
 *
 * The floor is OptimalBinning::EPSILON (common/optimal_binning_common.h), so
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
 * @return num/denom, or 0 when |denom| < epsilon
 */
inline double safe_divide(double num, double denom, double epsilon = 1e-12) {
  if (std::abs(denom) < epsilon) {
    return 0.0;
  }
  return num / denom;
}

/**
 * @brief Clamp value to range [min_val, max_val]
 */
inline double clamp(double value, double min_val, double max_val) {
  return std::max(min_val, std::min(value, max_val));
}

} // namespace

// =============================================================================
// BIN STRUCTURE
// =============================================================================

namespace {

/**
 * @brief Bin of a categorical feature
 *
 * Only neighbors in the initial WoE order are merged, so a bin is always a
 * contiguous range [first, last) of the ordered categories and a merge copies
 * no category name.
 */
struct CategoryRangeBin {
  size_t first;
  size_t last;
  int count_pos;
  int count_neg;
  double woe;
  double iv;

  int total() const { return count_pos + count_neg; }
};

} // namespace

// =============================================================================
// OPTIMAL BINNING CATEGORICAL CLASS (ENHANCED)
// =============================================================================

/**
 * @brief Chi-Merge optimal binning for categorical variables
 * 
 * Implements the ChiMerge algorithm (Kerber, 1992) with optional Chi2 
 * enhancement (Liu & Setiono, 1995) for categorical variable discretization.
 * 
 * Time Complexity: O(n + k log k) where n = observations, k = categories
 * Space Complexity: O(k)
 */
class OBC_ {
private:
  // Input parameters (const references)
  const Rcpp::CharacterVector feature;
  const Rcpp::IntegerVector target;
  
  // Configuration parameters
  int min_bins;
  int max_bins;
  const double bin_cutoff;
  const int max_n_prebins;
  const std::string bin_separator;
  const double convergence_threshold;
  const int max_iterations;
  double chi_merge_threshold;
  const bool use_chi2_algorithm;
  
  // Internal state
  std::vector<CategoryCount> categories; // ascending WoE once initialized
  std::vector<CategoryRangeBin> bins;
  int total_pos;
  int total_neg;
  int unique_categories;
  bool is_increasing;
  bool converged;
  int iterations_run;
  std::vector<std::string> warnings;
  
public:
  /**
   * @brief Constructor with comprehensive parameter validation
   */
  OBC_(
    const Rcpp::CharacterVector& feature_,
    const Rcpp::IntegerVector& target_,
    int min_bins_,
    int max_bins_,
    double bin_cutoff_,
    int max_n_prebins_,
    const std::string& bin_separator_,
    double convergence_threshold_,
    int max_iterations_,
    double chi_merge_threshold_ = 0.05,
    bool use_chi2_algorithm_ = false
  ) : feature(feature_),
  target(target_),
  min_bins(min_bins_),
  max_bins(max_bins_),
  bin_cutoff(bin_cutoff_),
  max_n_prebins(max_n_prebins_),
  bin_separator(bin_separator_),
  convergence_threshold(convergence_threshold_),
  max_iterations(max_iterations_),
  chi_merge_threshold(chi_merge_threshold_),
  use_chi2_algorithm(use_chi2_algorithm_),
  total_pos(0),
  total_neg(0),
  unique_categories(0),
  is_increasing(true),
  converged(false),
  iterations_run(0)
  {
    warnings.reserve(10);
  }
  
  /// Number of categories whose name contains bin_separator (and one of them)
  std::size_t separator_hits(std::string& example) const {
    return count_separator_hits(categories, bin_separator, example);
  }

  /**
   * @brief Main method to perform optimal binning
   * @return Rcpp::List with binning results and diagnostics
   */
  Rcpp::List perform_binning() {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
      // 1. Validate inputs
      validate_inputs();
      
      // 2. Initialize bins
      initialize_bins();
      
      // 3. Apply selected algorithm
      if (use_chi2_algorithm) {
        perform_chi2_binning();
      } else {
        perform_chimerge_binning();
      }
      
      // 4. Calculate final metrics
      calculate_woe_iv();
      
      // 5. Validate final bins
      validate_final_bins();
      
      // 6. Prepare output
      auto end_time = std::chrono::high_resolution_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count();
      
      return prepare_output(duration);
      
    } catch (const std::exception& e) {
      Rcpp::stop("OBC_ error: " + std::string(e.what()));
    }
  }
  
private:
  /**
   * @brief Comprehensive input validation with informative errors
   */
  void validate_inputs() {
    // Size validation
    if (feature.size() == 0 || target.size() == 0) {
      Rcpp::stop("OBC_: Feature and target cannot be empty");
    }
    
    if (feature.size() != target.size()) {
      Rcpp::stop("OBC_: Feature size (" + 
        std::to_string(feature.size()) + ") != target size (" + 
        std::to_string(target.size()) + ")");
    }
    
    // Parameter validation
    if (min_bins < 2) {
      Rcpp::stop("OBC_: min_bins must be >= 2, got " + 
        std::to_string(min_bins));
    }
    
    if (max_bins < min_bins) {
      Rcpp::stop("OBC_: max_bins (" + 
        std::to_string(max_bins) + ") < min_bins (" + 
        std::to_string(min_bins) + ")");
    }
    
    if (bin_cutoff <= 0 || bin_cutoff >= 1) {
      Rcpp::stop("OBC_: bin_cutoff must be in (0,1), got " + 
        std::to_string(bin_cutoff));
    }
    
    if (max_n_prebins < 2) {
      Rcpp::stop("OBC_: max_n_prebins must be >= 2, got " + 
        std::to_string(max_n_prebins));
    }
    
    if (convergence_threshold <= 0) {
      Rcpp::stop("OBC_: convergence_threshold must be > 0, got " + 
        std::to_string(convergence_threshold));
    }
    
    if (max_iterations <= 0) {
      Rcpp::stop("OBC_: max_iterations must be > 0, got " + 
        std::to_string(max_iterations));
    }
    
    if (chi_merge_threshold <= 0 || chi_merge_threshold >= 1) {
      Rcpp::stop("OBC_: chi_merge_threshold must be in (0,1), got " + 
        std::to_string(chi_merge_threshold));
    }
    
    // Process data and validate target values
    process_input_data();
    
    // Adjust constraints based on data
    adjust_constraints();
  }
  
  /**
   * @brief Validate the target and count events per category
   */
  void process_input_data() {
    const int* y = target.begin();
    const R_xlen_t n = target.size();
    if (n > std::numeric_limits<int>::max()) {
      Rcpp::stop("OBC_: more than 2^31 - 1 observations are not supported");
    }
    
    total_pos = 0;
    for (R_xlen_t i = 0; i < n; ++i) {
      if (y[i] != 0 && y[i] != 1) {
        Rcpp::stop("OBC_: Target must be binary (0/1), found " + 
          std::to_string(y[i]) + " at position " + std::to_string(i));
      }
      total_pos += y[i];
    }
    total_neg = static_cast<int>(n) - total_pos;
    
    // Validate we have both classes
    if (total_pos == 0) {
      Rcpp::stop("OBC_: No positive cases (target=1) found");
    }
    if (total_neg == 0) {
      Rcpp::stop("OBC_: No negative cases (target=0) found");
    }
    
    // Categories in name order: the hash order depends on memory addresses and
    // would decide the ties of the WoE sort.
    categories = count_categories(feature, y);
    std::sort(categories.begin(), categories.end(),
              [](const CategoryCount& a, const CategoryCount& b) {
                return std::strcmp(a.name, b.name) < 0;
              });
    // The same bytes stored under two encodings are one category.
    size_t kept = 0;
    for (size_t i = 0; i < categories.size(); ++i) {
      if (kept > 0 && std::strcmp(categories[kept - 1].name, categories[i].name) == 0) {
        categories[kept - 1].count_pos += categories[i].count_pos;
        categories[kept - 1].count_neg += categories[i].count_neg;
      } else {
        categories[kept++] = categories[i];
      }
    }
    categories.resize(kept);
    unique_categories = static_cast<int>(kept);
    
    if (unique_categories < 2) {
      Rcpp::stop("OBC_: Need at least 2 unique categories, found " + 
        std::to_string(unique_categories));
    }
  }
  
  /**
   * @brief Adjust constraints based on actual data
   */
  void adjust_constraints() {
    // Ensure min_bins doesn't exceed unique categories
    if (min_bins > unique_categories) {
      warnings.push_back("Adjusted min_bins from " + std::to_string(min_bins) + 
        " to " + std::to_string(unique_categories) + 
        " (number of unique categories)");
      min_bins = unique_categories;
    }
    
    // Ensure max_bins doesn't exceed unique categories
    if (max_bins > unique_categories) {
      warnings.push_back("Adjusted max_bins from " + std::to_string(max_bins) + 
        " to " + std::to_string(unique_categories) + 
        " (number of unique categories)");
      max_bins = unique_categories;
    }
    
    // Final sanity check
    min_bins = std::max(2, min_bins);
    max_bins = std::max(min_bins, max_bins);
  }
  
  /**
   * @brief Initialize bins with one category per bin, in ascending WoE order
   */
  void initialize_bins() {
    std::vector<std::pair<double, CategoryCount>> ordered;
    ordered.reserve(categories.size());
    for (const auto& cat : categories)
      ordered.emplace_back(calculate_woe(cat.count_pos, cat.count_neg), cat);
    
    // Equal WoE: ascending count, then name order (kept by the stable sort).
    std::stable_sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second.count_pos + a.second.count_neg <
             b.second.count_pos + b.second.count_neg;
    });
    
    bins.clear();
    bins.reserve(ordered.size());
    for (size_t i = 0; i < ordered.size(); ++i) {
      categories[i] = ordered[i].second;
      bins.push_back({i, i + 1, categories[i].count_pos, categories[i].count_neg,
                      ordered[i].first, 0.0});
    }
  }
  
  /// Merge list over the current bins
  ChiMergeList make_merge_list() const {
    std::vector<int> pos, neg;
    pos.reserve(bins.size());
    neg.reserve(bins.size());
    for (const auto& bin : bins) {
      pos.push_back(bin.count_pos);
      neg.push_back(bin.count_neg);
    }
    return ChiMergeList(std::move(pos), std::move(neg));
  }
  
  /// Write the merges recorded in the list back to bins
  void apply_merges(const ChiMergeList& merges) {
    const size_t k = bins.size();
    size_t kept = 0;
    for (size_t i = 0; i < k; i = merges.next(i)) {
      CategoryRangeBin bin = bins[i];
      bin.last = bins[merges.next(i) - 1].last;
      bin.count_pos = merges.count_pos(i);
      bin.count_neg = merges.count_neg(i);
      bins[kept++] = bin;
    }
    bins.resize(kept);
  }
  
  /**
   * @brief Perform standard ChiMerge binning
   */
  void perform_chimerge_binning() {
    // Step 1: Handle rare categories
    handle_rare_categories();
    
    // Step 2: Limit to max_n_prebins
    limit_prebins();
    
    // Step 3: Main ChiMerge loop. Every step stops at min_bins, so the bin
    // count never falls below it.
    merge_bins_chimerge();
    
    // Step 4: Enforce monotonicity
    enforce_monotonicity();
  }
  
  /**
   * @brief Perform Chi2 algorithm with multiple passes
   */
  void perform_chi2_binning() {
    const std::vector<double> significance_levels = {
      0.5, 0.25, 0.1, 0.05, 0.01, 0.005, 0.001
    };
    
    for (double sig_level : significance_levels) {
      chi_merge_threshold = sig_level;
      merge_bins_chimerge();
      
      if (bins.size() <= static_cast<size_t>(max_bins)) {
        break;
      }
      
      // merge_bins_chimerge() always merges down to max_bins before its
      // significance loop, so the check above ends this loop after the first
      // level and the inconsistency rule below is never reached.
      // # nocov start
      // Check inconsistency rate (optional early stopping)
      double inconsistency = calculate_inconsistency_rate();
      if (inconsistency < 0.05) { // 5% threshold
        warnings.push_back("Chi2: Stopped at significance " + 
          std::to_string(sig_level) + 
          " due to low inconsistency rate");
        break;
      }
      // # nocov end
    }
    
    enforce_monotonicity();
  }
  
  /**
   * @brief Handle rare categories by merging with most similar neighbor
   *
   * Leftmost rare bin first. Merging never makes a bin rare, so the bins to
   * the left of the last merge stay settled and one sweep is enough.
   */
  void handle_rare_categories() {
    const double n_obs = total_pos + total_neg;
    size_t alive = bins.size();
    size_t kept = 0;  // bins[0 .. kept) are settled
    size_t i = 0;     // bins[i] is the bin under test
    
    while (i < bins.size()) {
      const bool rare = bins[i].total() / n_obs < bin_cutoff;
      if (!rare || alive <= static_cast<size_t>(min_bins)) {
        bins[kept++] = bins[i++];
        continue;
      }
      
      const bool has_left = kept > 0, has_right = i + 1 < bins.size();
      const double chi_left = has_left ? pair_chi_square(bins[kept - 1], bins[i]) : 0.0;
      const double chi_right = has_right ? pair_chi_square(bins[i], bins[i + 1]) : 0.0;
      
      if (has_left && (!has_right || chi_left <= chi_right)) {
        absorb(bins[kept - 1], bins[i]);
        ++i;
      } else {
        absorb(bins[i], bins[i + 1]);
        // The merged bin is tested again, in the place of its right half.
        bins[i + 1] = bins[i];
        ++i;
      }
      --alive;
    }
    bins.resize(kept);
  }
  
  /// Merge a bin with the one to its right; the label keeps the category order
  static void absorb(CategoryRangeBin& left, const CategoryRangeBin& right) {
    left.last = right.last;
    left.count_pos += right.count_pos;
    left.count_neg += right.count_neg;
  }
  
  /**
   * @brief Limit number of prebins
   */
  void limit_prebins() {
    const size_t limit = static_cast<size_t>(std::max(max_n_prebins, min_bins));
    if (bins.size() <= limit) return;
    
    const double critical_value = get_chi_square_critical_value();
    ChiMergeList merges = make_merge_list();
    // Stop early if all pairs are significantly different
    while (merges.size() > limit && merges.min_chi() <= critical_value) {
      merges.merge(merges.best());
    }
    apply_merges(merges);
  }
  
  /**
   * @brief Main ChiMerge merging loop
   */
  void merge_bins_chimerge() {
    iterations_run = 0;
    converged = false;
    const double critical_value = get_chi_square_critical_value();
    ChiMergeList merges = make_merge_list();
    
    // First ensure we're within max_bins
    while (merges.size() > static_cast<size_t>(max_bins)) {
      merges.merge(merges.best());
      iterations_run++;
    }
    
    // Then merge statistically similar bins. The only stopping rules are those
    // of Kerber (1992): every adjacent pair differs significantly
    // (min chi-square above the critical value) or no merge is left
    // (min_bins). No convergence-threshold stop: with the Yates term clamped at
    // zero many pairs score exactly 0, and categories with equal rates must merge.
    while (merges.size() > static_cast<size_t>(min_bins) &&
           iterations_run < max_iterations) {
      // Stop if bins are significantly different
      if (merges.min_chi() > critical_value) {
        converged = true;
        break;
      }
      
      merges.merge(merges.best());
      iterations_run++;
    }
    apply_merges(merges);
    
    if (iterations_run >= max_iterations) {
      warnings.push_back("ChiMerge reached max_iterations (" +
        std::to_string(max_iterations) + ")");
    } else {
      // The loop above can also end because no further merge is possible --
      // typically because min_bins is already reached, possibly by the first
      // loop. Those are valid stopping states, not failures; only
      // exhausting max_iterations leaves converged == false.
      converged = converged || (bins.size() <= static_cast<size_t>(max_bins));
    }
  }
  
  /**
   * @brief Enforce monotonicity of WoE
   */
  void enforce_monotonicity() {
    if (bins.size() <= 1) return;
    
    determine_monotonicity_direction();
    
    bool changed = true;
    int mono_iterations = 0;
    const int max_mono_iterations = static_cast<int>(bins.size()) * 2;
    
    while (changed && mono_iterations < max_mono_iterations) {
      changed = false;
      
      for (size_t i = 0; i < bins.size() - 1; ++i) {
        bool violation = is_increasing ? 
        (bins[i].woe > bins[i + 1].woe + EPSILON) :
        (bins[i].woe < bins[i + 1].woe - EPSILON);
        
        if (violation && bins.size() > static_cast<size_t>(min_bins)) {
          absorb(bins[i], bins[i + 1]);
          bins.erase(bins.begin() + static_cast<std::ptrdiff_t>(i) + 1);
          bins[i].woe = calculate_woe(bins[i].count_pos, bins[i].count_neg);
          changed = true;
          break; // Restart
        }
      }
      
      mono_iterations++;
    }
    
    if (mono_iterations >= max_mono_iterations) {
      warnings.push_back("Monotonicity enforcement reached iteration limit");
    }
  }
  
  /**
   * @brief Determine monotonicity direction using regression
   */
  void determine_monotonicity_direction() {
    if (bins.size() < 2) {
      is_increasing = true;
      return;
    }
    
    // Use simple linear regression
    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;
    for (size_t i = 0; i < bins.size(); ++i) {
      double x = static_cast<double>(i);
      double y = bins[i].woe;
      sum_x += x;
      sum_y += y;
      sum_xy += x * y;
      sum_x2 += x * x;
    }
    
    double n = static_cast<double>(bins.size());
    double denom = n * sum_x2 - sum_x * sum_x;
    
    if (std::abs(denom) < EPSILON) {
      is_increasing = (bins.back().woe >= bins.front().woe);
    } else {
      double slope = (n * sum_xy - sum_x * sum_y) / denom;
      is_increasing = (slope >= 0);
    }
  }
  
  /**
   * @brief Calculate WoE and IV for all bins
   */
  void calculate_woe_iv() {
    double total_iv = 0.0;
    
    for (auto& bin : bins) {
      bin.woe = calculate_woe(bin.count_pos, bin.count_neg);
      
      double dist_pos = safe_divide(bin.count_pos, total_pos, EPSILON);
      double dist_neg = safe_divide(bin.count_neg, total_neg, EPSILON);
      
      bin.iv = (dist_pos - dist_neg) * bin.woe;
      total_iv += bin.iv;
    }
    
    // Add total IV to metadata
    if (total_iv < 0.02) {
      warnings.push_back("Low total IV (" + std::to_string(total_iv) + 
        ") - feature may have low predictive power");
    } else if (total_iv > 0.5) {
      warnings.push_back("High total IV (" + std::to_string(total_iv) + 
        ") - check for overfitting");
    }
  }
  
  /**
   * @brief Validate final bins
   */
  void validate_final_bins() {
    for (size_t i = 0; i < bins.size(); ++i) {
      if (bins[i].total() < 0) {
        Rcpp::stop("Invalid bin detected at position " + std::to_string(i));
      }
      
      if (bins[i].first >= bins[i].last) {
        Rcpp::stop("Empty bin detected at position " + std::to_string(i));
      }
    }
    
    // Check monotonicity
    bool mono_violated = false;
    for (size_t i = 0; i < bins.size() - 1; ++i) {
      if (is_increasing && bins[i].woe > bins[i + 1].woe + EPSILON) {
        mono_violated = true;
      } else if (!is_increasing && bins[i].woe < bins[i + 1].woe - EPSILON) {
        mono_violated = true;
      }
    }
    
    if (mono_violated) {
      warnings.push_back("Monotonicity not perfectly achieved");
    }
  }
  
  /**
   * @brief Calculate Weight of Evidence with numerical stability
   */
  double calculate_woe(int count_pos, int count_neg) const {
    double dist_pos = safe_divide(count_pos + 0.5, total_pos + 1.0, EPSILON);
    double dist_neg = safe_divide(count_neg + 0.5, total_neg + 1.0, EPSILON);
    
    double woe = safe_log(dist_pos / dist_neg);
    return clamp(woe, MIN_WOE, MAX_WOE);
  }
  
  /**
   * @brief Yates-corrected chi-square statistic between two bins
   */
  static double pair_chi_square(const CategoryRangeBin& a, const CategoryRangeBin& b) {
    return calculate_chi_square(a.count_pos, a.count_neg, b.count_pos, b.count_neg);
  }
  
  /**
   * @brief Get chi-square critical value
   */
  //
  // ChiMerge (Kerber, 1992) keeps merging the adjacent pair with the smallest
  // chi-square while that statistic is below the chi-square quantile at the
  // chosen significance level: two intervals are merged unless they differ
  // significantly at level alpha. chi_merge_threshold is documented as that
  // significance level, so the threshold is the upper-tail quantile
  // qchisq(1 - alpha, df = 1) -- 3.841 for the default alpha = 0.05.
  // Any alpha in (0, 1) is used exactly; there is no table of tabulated levels.
  double get_chi_square_critical_value() const {
    return R::qchisq(chi_merge_threshold, 1.0, /*lower_tail=*/0, /*log_p=*/0);
  }
  
  /**
   * @brief Calculate inconsistency rate
   */
  // Only reached from the Chi2 loop past its first pass (see there). # nocov start
  double calculate_inconsistency_rate() const {
    double inconsistent_count = 0;
    
    for (const auto& bin : bins) {
      int minority = std::min(bin.count_pos, bin.count_neg);
      inconsistent_count += minority;
    }
    
    return safe_divide(inconsistent_count, total_pos + total_neg);
  }
  // # nocov end
  
  /**
   * @brief Join categories with separator
   */
  std::string join_categories(const CategoryRangeBin& bin) const {
    std::string label = categories[bin.first].name;
    for (size_t i = bin.first + 1; i < bin.last; ++i) {
      label += bin_separator;
      label += categories[i].name;
    }
    return label;
  }
  
  /**
   * @brief Prepare final output
   */
  Rcpp::List prepare_output(long duration_ms) const {
    size_t n_bins = bins.size();
    
    Rcpp::IntegerVector ids(n_bins);
    Rcpp::StringVector bin_names(n_bins);
    Rcpp::NumericVector woe_values(n_bins);
    Rcpp::NumericVector iv_values(n_bins);
    Rcpp::IntegerVector counts(n_bins);
    Rcpp::IntegerVector counts_pos(n_bins);
    Rcpp::IntegerVector counts_neg(n_bins);
    
    double total_iv = 0.0;
    for (size_t i = 0; i < n_bins; ++i) {
      ids[i] = static_cast<int>(i + 1);
      bin_names[i] = join_categories(bins[i]);
      woe_values[i] = bins[i].woe;
      iv_values[i] = bins[i].iv;
      counts[i] = bins[i].total();
      counts_pos[i] = bins[i].count_pos;
      counts_neg[i] = bins[i].count_neg;
      total_iv += bins[i].iv;
    }
    
    return Rcpp::List::create(
      Rcpp::Named("id") = ids,
      Rcpp::Named("bin") = bin_names,
      Rcpp::Named("woe") = woe_values,
      Rcpp::Named("iv") = iv_values,
      Rcpp::Named("count") = counts,
      Rcpp::Named("count_pos") = counts_pos,
      Rcpp::Named("count_neg") = counts_neg,
      Rcpp::Named("converged") = converged,
      Rcpp::Named("iterations") = iterations_run,
      // Exposed at top level like every other categorical algorithm. It stays
      // in `metadata` as well, so callers reading it from there keep working.
      Rcpp::Named("total_iv") = total_iv,
      Rcpp::Named("algorithm") = use_chi2_algorithm ? "Chi2" : "ChiMerge",
      Rcpp::Named("warnings") = warnings,
      Rcpp::Named("metadata") = Rcpp::List::create(
        Rcpp::Named("version") = "2.0.0",
        Rcpp::Named("total_iv") = total_iv,
        Rcpp::Named("n_bins") = static_cast<int>(n_bins),
        Rcpp::Named("unique_categories") = unique_categories,
        Rcpp::Named("total_obs") = total_pos + total_neg,
        Rcpp::Named("execution_time_ms") = duration_ms,
        Rcpp::Named("monotonic") = is_increasing ? "increasing" : "decreasing"
      )
    );
  }
};

// [[Rcpp::export]]
Rcpp::List optimal_binning_categorical_cm(
   Rcpp::IntegerVector target,
   Rcpp::CharacterVector feature,
   int min_bins = 3,
   int max_bins = 5,
   double bin_cutoff = 0.05,
   int max_n_prebins = 20,
   std::string bin_separator = "%;%",
   double convergence_threshold = 1e-6,
   int max_iterations = 1000,
   double chi_merge_threshold = 0.05,
   bool use_chi2_algorithm = false
) {
 // Input validation and conversion
 if (target.size() != feature.size()) {
   Rcpp::stop("OBC_: target and feature must have same length");
 }
 
 // Missing targets are rejected; a missing feature counts as the level "NA".
 for (int y : target) {
   if (y == NA_INTEGER) {
     Rcpp::stop("OBC_: target cannot contain NA values");
   }
 }
 
 // Create and run the binning algorithm
 try {
   OBC_ binner(
       feature, target,
       min_bins, max_bins,
       bin_cutoff, max_n_prebins,
       bin_separator,
       convergence_threshold, max_iterations,
       chi_merge_threshold, use_chi2_algorithm
   );
   
   Rcpp::List res = binner.perform_binning();
   std::string example;
   warn_separator_hits(bin_separator, binner.separator_hits(example), example);
   return res;
   
 } catch (const std::exception& e) {
   Rcpp::stop(std::string("OBC_ error: ") + e.what());
 }
}


