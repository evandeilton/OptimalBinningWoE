// [[Rcpp::plugins(cpp11)]]

#include <Rcpp.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#include <cstddef>


// Include shared headers
#include "common/optimal_binning_common.h"
#include "common/bin_structures.h"
#include "common/distinct_ranks.h"
#include "common/ob_core.h"

using namespace Rcpp;
using namespace OptimalBinning;


static constexpr double EPS = 1e-10;

// Prior strength (pseudo-observations per bin) of the empirical-Bayes IV used
// to DECIDE merges (minimum-evidence rule). See
// find_min_iv_merge().
static constexpr double kJediEbM = 50.0;

// Data layout
// -----------
// The engine never orders the observations: the pre-bin edges are a few order
// statistics of the distinct finite values, and DistinctRanks returns them with
// the class counts up to each one. Every step after the pre-binning works on
// those counts.

// Feature rows with a value, split into finite values and infinite extremes.
struct JediSample {
  const double* x;   // finite values
  const int* y;      // their classes, 0/1
  size_t n;          // number of finite values
  int low, low_pos;  // rows with -Inf: all of them, positives
  int total, total_pos;  // rows with a value, infinite ones included
};

class OBN_Jedi {
private:
  JediSample sample;
  int min_bins;
  int max_bins;
  double bin_cutoff;
  int max_n_prebins;
  double convergence_threshold;
  int max_iterations;

  std::vector<NumericalBin> bins;
  bool converged;
  int iterations_run;

public:
  OBN_Jedi(const JediSample& data,
           int min_b, int max_b, double cutoff,
           int max_pre, double conv_thr, int max_iter)
    : sample(data),
      min_bins(std::max(min_b,2)),
      max_bins(std::max(max_b,min_b)),
      bin_cutoff(cutoff),
      max_n_prebins(std::max(max_pre,min_b)),
      convergence_threshold(conv_thr),
      max_iterations(max_iter),
      converged(false),
      iterations_run(0) {

    if(bin_cutoff<=0||bin_cutoff>=1)
      throw std::invalid_argument("bin_cutoff must be in (0,1).");
    if(convergence_threshold<=0)
      throw std::invalid_argument("convergence_threshold must be positive.");
    if(max_iterations<=0)
      throw std::invalid_argument("max_iterations must be positive.");
    if(sample.total_pos==0 || sample.total_pos==sample.total)
      throw std::invalid_argument("Target must contain both classes (0 and 1).");
  }

  void fit() {
    DistinctRanks ranks(sample.x, sample.y, sample.n);

    if(ranks.size()<=2) {
      handle_low_unique(ranks);
      converged=true;
      iterations_run=0;
      return;
    }

    // Pre-binning: use quantiles
    initial_prebin(ranks);
    merge_small_bins();
    calculate_woe_iv();

    // Noise can mislead the count of WoE increments, so both directions are
    // merged from the same bins and the better result is kept. The direction of
    // the majority of the increments goes first and wins ties.
    const std::vector<NumericalBin> start = bins;
    const int start_iterations = iterations_run;
    const bool increasing = guess_trend();
    merge_towards(increasing);

    const std::vector<NumericalBin> first = bins;
    const bool first_converged = converged;
    const int first_iterations = iterations_run;
    const int first_rank = trend_rank(increasing);
    const double first_iv = eb_total_iv();

    bins = start;
    iterations_run = start_iterations;
    converged = false;
    merge_towards(!increasing);

    // The better trend wins; at equal rank, the larger empirical-Bayes IV, the
    // criterion of the merges, decides.
    const int second_rank = trend_rank(!increasing);
    const bool better = second_rank != first_rank ? second_rank > first_rank
                                                  : eb_total_iv() > first_iv;
    if (!better) {
      bins = first;
      converged = first_converged;
      iterations_run = first_iterations;
    }
  }

  List create_output() const {
    const R_xlen_t nb = static_cast<R_xlen_t>(bins.size());
    CharacterVector bin_names(nb);
    NumericVector woe_vals(nb);
    NumericVector iv_vals(nb);
    IntegerVector count_vals(nb);
    IntegerVector cpos_vals(nb);
    IntegerVector cneg_vals(nb);
    NumericVector cutpoints;
    if(nb>1) cutpoints = NumericVector(nb-1);

    for (R_xlen_t i=0;i<nb;i++){
      const NumericalBin& b = bins[static_cast<size_t>(i)];
      std::ostringstream oss;
      oss<<"("<<edge_to_str(b.lower_bound)<<";"<<edge_to_str(b.upper_bound)<<"]";
      bin_names[i]=oss.str();
      woe_vals[i]=b.woe;
      iv_vals[i]=b.iv;
      count_vals[i]=b.count;
      cpos_vals[i]=b.count_pos;
      cneg_vals[i]=b.count_neg;
      if(i<nb-1) {
        cutpoints[i]=b.upper_bound;
      }
    }

    Rcpp::NumericVector ids(nb);
    for(R_xlen_t i = 0; i < nb; i++) {
      ids[i] = static_cast<double>(i + 1);
    }

    return Rcpp::List::create(
      Named("id") = ids,
      Named("bin")=bin_names,
      Named("woe")=woe_vals,
      Named("iv")=iv_vals,
      Named("count")=count_vals,
      Named("count_pos")=cpos_vals,
      Named("count_neg")=cneg_vals,
      Named("cutpoints")=cutpoints,
      Named("converged")=converged,
      Named("iterations")=iterations_run
    );
  }

private:

  // Merges the current bins until the WoE follows the given direction and
  // max_bins is met, or the total IV stops changing.
  void merge_towards(bool increasing) {
    double prev_iv = total_iv();
    for(int iter=0;iter<max_iterations;iter++) {
      enforce_monotonicity(increasing);
      merge_to_max_bins();
      calculate_woe_iv();
      double current_iv = total_iv();
      if(std::fabs(current_iv - prev_iv)<convergence_threshold) {
        converged=true;
        iterations_run=iter+1;
        break;
      }
      prev_iv=current_iv;
      iterations_run=iter+1;
    }

    if(!converged) iterations_run=max_iterations;
  }

  //-------------------------------------------------------------------------
  // Detailed Steps and Mathematical Formulation
  //-------------------------------------------------------------------------
  // The Weight of Evidence for bin i is:
  // WOE_i = ln((Pos_i / Total_Pos) / (Neg_i / Total_Neg))
  //        = ln( (Pos_i / Neg_i) * (Total_Neg / Total_Pos) )
  // IV_i = (Pos_i/Total_Pos - Neg_i/Total_Neg)*WOE_i
  //
  // Let total_pos = sum Pos_i and total_neg = sum Neg_i over all bins.
  // If total_pos=0 or total_neg=0, WOE and IV can't be computed meaningfully, fallback to zero.
  //
  // Monotonicity:
  // We define monotonic order as either strictly increasing or decreasing WOE across bin edges.
  // Both directions are tried; see fit() for the choice between them.
  // If not monotonic, merge adjacent bins that cause violations until monotonic order is restored or min_bins reached.
  //
  // Minimizing IV loss merges:
  // When the number of bins exceeds max_bins, merge the adjacent pair whose
  // fusion loses the least IV (see find_min_iv_merge()).
  //
  // Convergence:
  // Convergence is reached when |IV_current - IV_previous| < convergence_threshold or max_iterations is hit.

  // Bins (-Inf, cut_1], ..., (cut_k, +Inf] with their class counts. The cuts
  // are finite, so -Inf values land in the first bin and +Inf in the last.
  void set_bins(const std::vector<DistinctRanks::Rank>& cuts) {
    const double inf = std::numeric_limits<double>::infinity();
    bins.clear();
    bins.reserve(cuts.size() + 1);
    double lower = -inf;
    int below = 0, below_pos = 0;
    auto add = [&](double upper, int upto, int upto_pos) {
      const int c = upto - below, p = upto_pos - below_pos;
      bins.emplace_back(lower, upper, c, p, c - p);
      lower = upper;
      below = upto;
      below_pos = upto_pos;
    };
    for (const auto& r : cuts) {
      add(r.value, sample.low + static_cast<int>(r.count),
          sample.low_pos + static_cast<int>(r.count_pos));
    }
    add(inf, sample.total, sample.total_pos);
  }

  // One bin per distinct finite value; a single bin when there are none.
  void handle_low_unique(DistinctRanks& ranks) {
    std::vector<DistinctRanks::Rank> cuts;
    if (ranks.size() == 2) cuts.push_back(ranks.at(0));
    set_bins(cuts);
    calculate_woe_iv();
  }

  void initial_prebin(DistinctRanks& ranks) {
    int n_unique=(int)ranks.size();
    int n_pre = std::min(max_n_prebins,n_unique);
    n_pre=std::max(n_pre,min_bins);

    // Edges at equally spaced positions among the distinct values.
    //
    // When the feature has at least min_bins distinct values the positions are
    // all different and this yields exactly n_pre bins. When it has fewer, the
    // positions collide and the edges reduce to every distinct value but the
    // largest: one bin per distinct value, the finest binning the data allow.
    // (Halving intervals further could only create bins containing no
    // observation at all.)
    std::vector<DistinctRanks::Rank> cuts;
    int last=-1;
    for(int i=1;i<n_pre;i++){
      double p=(double)i/n_pre;
      int idx=(int)std::floor(p*(n_unique-1));
      if(idx>last) {
        cuts.push_back(ranks.at(static_cast<size_t>(idx)));
        last=idx;
      }
    }
    set_bins(cuts);
  }

  void merge_small_bins() {
    bool merged=true;
    double total=(double)sample.total;
    while(merged && (int)bins.size()>min_bins && iterations_run<max_iterations) {
      merged=false;
      for (size_t i=0;i<bins.size();i++){
        double prop=(double)bins[i].count/total;
        if(prop<bin_cutoff && (int)bins.size()>min_bins) {
          if(i==0) {
            if(bins.size()<2)break;
            merge_bins(0,1);
          } else if(i==bins.size()-1) {
            merge_bins(bins.size()-2,bins.size()-1);
          } else {
            // Merge with neighbor minimal count
            if(bins[i-1].count<=bins[i+1].count) {
              merge_bins(i-1,i);
            } else {
              merge_bins(i,i+1);
            }
          }
          merged=true;
          break;
        }
      }
      iterations_run++;
    }
  }

  void calculate_woe_iv() {
    int total_pos=0;
    int total_neg=0;
    for (auto &b:bins) {
      total_pos+=b.count_pos;
      total_neg+=b.count_neg;
    }
    if(total_pos==0||total_neg==0) {
      for (auto &b:bins) {b.woe=0.0;b.iv=0.0;}
      return;
    }
    for(auto &b:bins) {
      double p=(b.count_pos>0)?(double)b.count_pos/total_pos:EPS;
      double q=(b.count_neg>0)?(double)b.count_neg/total_neg:EPS;
      double w=std::log(p/q);
      double iv=(p-q)*w;
      b.woe=w;
      b.iv=iv;
    }
  }

  double total_iv() const {
    double sum=0.0;
    for (auto &b:bins) sum+=b.iv;
    return sum;
  }

  // Direction of the majority of the WoE increments.
  bool guess_trend() const {
    if(bins.size()<2)return true;
    int inc=0;int dec=0;
    for(size_t i=1;i<bins.size();i++) {
      if(bins[i].woe>bins[i-1].woe)inc++;
      else if(bins[i].woe<bins[i-1].woe)dec++;
    }
    return inc>=dec;
  }

  // Whether the WoE never moves against the given direction.
  bool follows(bool increasing) const {
    for(size_t i=1;i<bins.size();i++) {
      if((increasing && bins[i].woe<bins[i-1].woe)||
         (!increasing && bins[i].woe>bins[i-1].woe)) return false;
    }
    return true;
  }

  // 2 when the bins reached the direction they were merged towards, 1 when
  // min_bins stopped them before but they are monotone the other way, else 0.
  int trend_rank(bool increasing) const {
    if(follows(increasing)) return 2;
    return follows(!increasing) ? 1 : 0;
  }

  // Total empirical-Bayes IV of the current bins; see find_min_iv_merge().
  double eb_total_iv() const {
    const int K = static_cast<int>(bins.size());
    double sum = 0.0;
    for (const auto &b:bins)
      sum += ob::eb_woe_iv(b.count_pos, b.count_neg, sample.total_pos,
                           sample.total - sample.total_pos, K, kJediEbM).iv;
    return sum;
  }

  void enforce_monotonicity(bool increasing) {
    bool merged=true;
    while(merged && (int)bins.size()>min_bins && iterations_run<max_iterations) {
      merged=false;
      for (size_t i=1;i<bins.size();i++){
        if((increasing && bins[i].woe<bins[i-1].woe)||
           (!increasing && bins[i].woe>bins[i-1].woe)) {
          merge_bins(i-1,i);
          calculate_woe_iv();
          merged=true;
          break;
        }
      }
      iterations_run++;
    }
  }

  // Left index of the adjacent pair whose merge keeps the largest total IV.
  // Two adjacent bins without events each keep a large EPS-floored IV, yet
  // merging them loses nothing, so the loss of a candidate is the change of
  // the total IV over all bins (K bins before the merge, K - 1 after, every
  // bin renormalized), the exact one-step greedy.
  //
  // Minimum evidence: the IV that DECIDES the merge is
  // the empirical-Bayes IV ob::eb_woe_iv() -- each bin's rate is shrunk
  // towards the overall rate by a beta prior worth kJediEbM pseudo-
  // observations -- not the raw IV reported by calculate_woe_iv(). With the
  // raw IV, isolating a handful of rows with an extreme observed rate earns a
  // large IV, and in small samples (n = 40-60) the greedy would keep such
  // tiny bins; shrinkage makes them worth little while leaving large bins
  // unchanged. The reported WoE / IV are the raw ones.
  // Ties keep the leftmost pair.
  size_t find_min_iv_merge() const {
    const size_t nb = bins.size();
    if(nb<2)return nb;
    double tp=0.0, tn=0.0;
    for (const auto &b:bins) { tp+=b.count_pos; tn+=b.count_neg; }
    if (tp == 0.0 || tn == 0.0) return 0;  // one class: every merge is neutral
    const int K = static_cast<int>(nb);
    auto eb = [&](double p, double n, int k) {
      return ob::eb_woe_iv(p, n, tp, tn, k, kJediEbM).iv;
    };
    // Every bin enters the K - 1 total with the same renormalization, so the
    // total after merging (i, i+1) is S - e_i - e_{i+1} + e_merged: O(K).
    double now = 0.0, s_after = 0.0;
    std::vector<double> e(nb);
    for (size_t j=0;j<nb;++j) {
      now += eb(bins[j].count_pos, bins[j].count_neg, K);
      e[j] = eb(bins[j].count_pos, bins[j].count_neg, K-1);
      s_after += e[j];
    }
    double best=std::numeric_limits<double>::infinity();
    size_t idx=nb;
    for(size_t i=0;i+1<nb;i++){
      const double after = s_after - e[i] - e[i+1] +
        eb(bins[i].count_pos+bins[i+1].count_pos, bins[i].count_neg+bins[i+1].count_neg, K-1);
      const double loss = now - after;
      if(loss<best){best=loss;idx=i;}
    }
    return idx;
  }

  void merge_to_max_bins() {
    while((int)bins.size()>max_bins && iterations_run<max_iterations){
      size_t idx=find_min_iv_merge();
      if(idx>=bins.size()-1)break;
      merge_bins(idx,idx+1);
      calculate_woe_iv();
      iterations_run++;
    }
  }

  void merge_bins(size_t i, size_t j) {
    if(i>j)std::swap(i,j);
    if(j>=bins.size())return;
    bins[i].upper_bound=bins[j].upper_bound;
    bins[i].count+=bins[j].count;
    bins[i].count_pos+=bins[j].count_pos;
    bins[i].count_neg+=bins[j].count_neg;
    bins.erase(bins.begin()+static_cast<std::ptrdiff_t>(j));
  }

  std::string edge_to_str(double val) const {
    if(std::isinf(val)) {
      return val<0?"-Inf":"+Inf";
    } else {
      std::ostringstream oss;
      oss<<std::fixed<<std::setprecision(6)<<val;
      return oss.str();
    }
  }
};


// [[Rcpp::export]]
List optimal_binning_numerical_jedi(SEXP target,
                                   SEXP feature,
                                   int min_bins=3,
                                   int max_bins=5,
                                   double bin_cutoff=0.05,
                                   int max_n_prebins=20,
                                   double convergence_threshold=1e-6,
                                   int max_iterations=1000) {
 const NumericVector feature_num = as<NumericVector>(feature);
 // An integer target is read in place; any other type is coerced to double.
 const bool int_target = TYPEOF(target) == INTSXP;
 NumericVector target_num;
 if (!int_target) target_num = as<NumericVector>(target);
 const R_xlen_t n_target = int_target ? Rf_xlength(target) : target_num.size();
 if(feature_num.size()!=n_target) {
   stop("Feature and target must have the same length.");
 }
 const size_t n = static_cast<size_t>(n_target);

 bool na_target = false, bad_target = false;
 std::vector<int> classes;
 const int* y = nullptr;
 if (int_target) {
   y = INTEGER(target);
   int na = 0, bad = 0;
   for (size_t i = 0; i < n; ++i) {
     na |= static_cast<int>(y[i] == NA_INTEGER);
     bad |= y[i] & ~1;
   }
   na_target = na != 0;
   bad_target = bad != 0;
 } else {
   const double* t = target_num.begin();
   classes.resize(n);
   for (size_t i = 0; i < n; ++i) {
     na_target = na_target || std::isnan(t[i]);
     bad_target = bad_target || (t[i] != 1.0 && t[i] != 0.0);
     classes[i] = static_cast<int>(t[i] == 1.0);
   }
   y = classes.data();
 }

 try {
   if (na_target)
     throw std::invalid_argument("Target contains missing values (NA).");
   if (bad_target)
     throw std::invalid_argument("Target must contain only 0 and 1.");

   // Numerical NA contract: rows whose feature is NA / NaN are excluded; -Inf
   // and +Inf are ordinary extreme values (first / last bin, never a cutpoint);
   // a missing target is an error.
   JediSample data = {feature_num.begin(), y, n, 0, 0, static_cast<int>(n), 0};
   size_t n_finite = 0;
   for (size_t i = 0; i < n; ++i) {
     n_finite += static_cast<size_t>(std::fabs(data.x[i]) <= std::numeric_limits<double>::max());
     data.total_pos += y[i];
   }
   std::vector<double> x_finite;
   std::vector<int> y_finite;
   if (n_finite < n) {
     x_finite.reserve(n_finite);
     y_finite.reserve(n_finite);
     const double* f = feature_num.begin();
     for (size_t i = 0; i < n; ++i) {
       if (std::isnan(f[i])) {
         --data.total;
         data.total_pos -= y[i];
       } else if (std::isfinite(f[i])) {
         x_finite.push_back(f[i]);
         y_finite.push_back(y[i]);
       } else if (f[i] < 0) {
         ++data.low;
         data.low_pos += y[i];
       }
     }
     data.x = x_finite.data();
     data.y = y_finite.data();
     data.n = n_finite;
   }
   if (data.total == 0)
     throw std::invalid_argument("Feature has no non-missing values.");

   OBN_Jedi model(data, min_bins, max_bins,
                  bin_cutoff, max_n_prebins,
                  convergence_threshold, max_iterations);
   model.fit();
   return model.create_output();
 } catch(const std::exception &e) {
   stop("Error in optimal_binning_numerical_jedi: "+std::string(e.what()));
 }
}
