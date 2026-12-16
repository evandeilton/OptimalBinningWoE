/**
 * @file distinct_ranks.h
 * @brief Order statistics of the distinct values of a sample, without a full sort
 *
 * Quantile cuts placed at positions among the distinct values need three
 * things: how many distinct values there are, the value of a few ranks, and the
 * observations at or below each of those values.
 */

#ifndef OPTIMAL_BINNING_DISTINCT_RANKS_H
#define OPTIMAL_BINNING_DISTINCT_RANKS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace OptimalBinning {

/// Bits of a finite double after -0.0 becomes 0.0: equal values, equal bits
inline std::uint64_t value_bits(double v) {
  std::uint64_t u;
  v += 0.0;
  std::memcpy(&u, &v, sizeof u);
  return u;
}

/// Slot of a value in a hash table of 2^bits entries, bits >= 1
inline std::size_t value_slot(std::uint64_t u, unsigned bits) {
  return static_cast<std::size_t>(((u ^ (u >> 32)) * 0x9E3779B97F4A7C15ULL) >> (64u - bits));
}

/**
 * @brief lower_bound over ascending keys, started from a grid
 *
 * A non-decreasing map sends every value to one of cells_ cells; the keys of
 * lower cells are below the value and the keys of higher cells above it, so
 * only the keys of its own cell are searched. The cells have equal width in the
 * value or in its floating-point representation (nearly logarithmic, for skewed
 * data), whichever spreads the keys better. The map decides the speed, never
 * the result. Keys and values must be finite.
 */
class GridIndex {
  std::size_t cells_;
  std::vector<double> keys_;         // padded with +Inf for the last search
  std::vector<std::uint32_t> start_; // keys in lower cells
  std::size_t size_;
  unsigned steps_;
  bool linear_;
  double lo_, scale_;
  std::uint64_t image_lo_;
  unsigned shift_;

  // Order-preserving unsigned image of a double.
  static std::uint64_t image(double v) {
    const std::uint64_t u = value_bits(v);
    const std::uint64_t sign = std::uint64_t(1) << 63;
    return (u & sign) ? ~u : (u | sign);
  }

  std::uint32_t linear_cell(double v) const {
    // Subtraction and product are monotone under rounding, also on overflow.
    const double top = static_cast<double>(cells_ - 1);
    double t = (v - lo_) * scale_;
    t = t > 0.0 ? t : 0.0;
    t = t < top ? t : top;
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(t));
  }

  std::uint32_t image_cell(double v) const {
    const std::uint64_t u = image(v);
    if (u <= image_lo_) return 0;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>((u - image_lo_) >> shift_, cells_ - 1));
  }

  // Fill start_ for the current map; returns the search steps it needs.
  unsigned build() {
    start_.assign(cells_ + 1, 0);
    for (std::size_t j = 0; j < size_; ++j)
      ++start_[(linear_ ? linear_cell(keys_[j]) : image_cell(keys_[j])) + 1];
    const std::size_t most = *std::max_element(start_.begin(), start_.end());
    for (std::size_t c = 0; c < cells_; ++c) start_[c + 1] += start_[c];
    unsigned steps = 0;
    while ((std::size_t(1) << steps) - 1 < most) ++steps;
    return steps;
  }

public:
  explicit GridIndex(const std::vector<double>& keys)
      : cells_(64), keys_(keys), size_(keys.size()), steps_(0), linear_(false), lo_(0.0),
        scale_(0.0), image_lo_(0), shift_(0) {
    while (cells_ < 4 * size_) cells_ *= 2;
    if (size_ > 0) {
      lo_ = keys_.front();
      image_lo_ = image(lo_);
      while (((image(keys_.back()) - image_lo_) >> shift_) >= cells_) ++shift_;
      scale_ = static_cast<double>(cells_ - 1) / (keys_.back() - lo_);
      // Too narrow or too wide a range overflows the linear map.
      const bool usable = scale_ > 0.0 && std::isfinite(scale_);
      linear_ = usable;
      steps_ = build();
      if (usable && steps_ > 2) {
        linear_ = false;
        const unsigned image_steps = build();
        // The image map costs more per value: use it only for a clear gain.
        if (image_steps + 1 < steps_) {
          steps_ = image_steps;
        } else {
          linear_ = true;
          steps_ = build();
        }
      }
    } else {
      start_.assign(cells_ + 1, 0);
    }
    keys_.resize(size_ + (std::size_t(1) << steps_), std::numeric_limits<double>::infinity());
  }

  std::size_t size() const { return size_; }
  /// Key j, or +Inf for j = size()
  double key(std::size_t j) const { return keys_[j]; }

  static constexpr std::size_t kBlock = 64;

  /// Index of the first key >= x[i], i < m <= kBlock; idx has kBlock entries
  void find(const double* x, std::size_t m, std::uint32_t* idx) const {
    // Always a full block: a constant trip count lets the compiler vectorize.
    double tail[kBlock];
    if (m < kBlock) {
      std::fill(std::copy(x, x + m, tail), tail + kBlock, 0.0);
      x = tail;
    }
    const double* k = keys_.data();
    if (linear_) {
      for (std::size_t i = 0; i < kBlock; ++i) idx[i] = linear_cell(x[i]);
    } else {
      for (std::size_t i = 0; i < kBlock; ++i) idx[i] = image_cell(x[i]);
    }
    for (std::size_t i = 0; i < kBlock; ++i) idx[i] = start_[idx[i]];
    for (unsigned level = steps_; level-- > 0;) {
      const std::uint32_t last = (std::uint32_t(1) << level) - 1;
      for (std::size_t i = 0; i < kBlock; ++i)
        idx[i] += static_cast<std::uint32_t>(k[idx[i] + last] < x[i]) << level;
    }
  }
};

/**
 * @brief Ranks among the distinct values of x, with the counts up to each one
 *
 * Few distinct values are tallied in a small hash table. Otherwise sampled
 * values split the data into open ranges and points, as in
 * EqualFrequencyBlocks; the distinct values of an open range are counted by
 * hashing, and only the ranges that hold a requested rank are sorted.
 * Expected O(n). x must be finite and y must be 0/1.
 */
class DistinctRanks {
public:
  /// A distinct value and the observations <= value
  struct Rank {
    double value;
    std::size_t count;
    std::size_t count_pos;
  };

private:
  static constexpr std::size_t kFew = 256;
  static constexpr std::size_t kMinBucketed = 512;
  static constexpr std::size_t kPerBucket = 64;
  static constexpr std::size_t kMaxBuckets = 1024;
  static constexpr std::size_t kOversample = 2;

  std::size_t distinct_;
  std::vector<Rank> few_;

  // Range 2j is the open range below key j, range 2j + 1 the point {key j}.
  // Items are grouped by range and, within a range, by class.
  std::vector<double> keys_;
  std::unique_ptr<double[]> items_;
  std::vector<std::size_t> offset_;    // of (range, class) in items_
  std::vector<std::size_t> cum_pos_;   // positives before each range
  std::vector<std::size_t> cum_dist_;  // distinct values before each range

  // Cursor over the range of the last requested rank.
  std::size_t range_;
  bool sorted_;
  std::size_t at_neg_, at_pos_, at_rank_;

  bool tally_few(const double* x, const int* y, std::size_t n) {
    constexpr unsigned kBits = 10;
    constexpr std::size_t kMask = (std::size_t(1) << kBits) - 1;
    std::vector<Rank> table(kMask + 1, Rank{0.0, 0, 0});
    std::size_t used = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = x[i] + 0.0;
      std::size_t p = value_slot(value_bits(v), kBits);
      while (table[p].count > 0 && table[p].value != v) p = (p + 1) & kMask;
      if (table[p].count == 0) {
        if (++used > kFew) return false;
        table[p].value = v;
      }
      table[p].count += 1;
      table[p].count_pos += static_cast<std::size_t>(y[i]);
    }
    few_.reserve(used);
    for (const Rank& r : table)
      if (r.count > 0) few_.push_back(r);
    std::sort(few_.begin(), few_.end(),
              [](const Rank& a, const Rank& b) { return a.value < b.value; });
    for (std::size_t j = 1; j < few_.size(); ++j) {
      few_[j].count += few_[j - 1].count;
      few_[j].count_pos += few_[j - 1].count_pos;
    }
    distinct_ = used;
    return true;
  }

  static std::vector<double> sample_keys(const double* x, std::size_t n) {
    std::vector<double> keys;
    if (n < kMinBucketed) return keys;
    std::size_t buckets = 4;
    while (buckets < kMaxBuckets && buckets * kPerBucket < n) buckets *= 2;
    const std::size_t m = buckets * kOversample;
    const std::size_t width = n / m;
    std::vector<double> sample(m);
    // One pseudo-random draw per stratum; fixed seed, R's RNG is not touched.
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < m; ++i) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      sample[i] = x[i * width + static_cast<std::size_t>(state >> 33) % width] + 0.0;
    }
    std::sort(sample.begin(), sample.end());
    keys.reserve(buckets - 1);
    for (std::size_t i = 1; i < buckets; ++i) keys.push_back(sample[i * kOversample]);
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
  }

  // Distinct values among items_[from, to).
  std::size_t count_distinct(std::size_t from, std::size_t to,
                             std::vector<std::uint64_t>& table) const {
    if (to - from < 2) return to - from;
    // Load <= 1/4 while the table is small enough for the cache, else <= 1/2.
    const std::size_t room = (to - from) * (to - from <= 4096 ? 4 : 2);
    unsigned bits = 2;
    while ((std::size_t(1) << bits) < room) ++bits;
    const std::size_t mask = (std::size_t(1) << bits) - 1;
    const std::uint64_t empty = ~std::uint64_t(0); // a NaN, never a finite value
    table.assign(mask + 1, empty);
    std::size_t distinct = 0;
    for (std::size_t i = from; i < to; ++i) {
      const std::uint64_t u = value_bits(items_[i]);
      std::size_t p = value_slot(u, bits);
      while (table[p] != u && table[p] != empty) p = (p + 1) & mask;
      distinct += static_cast<std::size_t>(table[p] != u);
      table[p] = u;
    }
    return distinct;
  }

  void partition(const double* x, const int* y, std::size_t n) {
    keys_ = sample_keys(x, n);
    const GridIndex index(keys_);
    const std::size_t ranges = 2 * (keys_.size() + 1);

    std::unique_ptr<std::uint16_t[]> group(new std::uint16_t[n]); // 2 * range + class
    offset_.assign(2 * ranges + 1, 0);
    const std::size_t kBlock = GridIndex::kBlock;
    std::uint32_t idx[GridIndex::kBlock];
    for (std::size_t i = 0; i < n; i += kBlock) {
      const std::size_t m = std::min(kBlock, n - i);
      index.find(x + i, m, idx);
      for (std::size_t q = 0; q < m; ++q) {
        const std::size_t j = idx[q];
        const std::size_t g = 4 * j + 2 * static_cast<std::size_t>(x[i + q] == index.key(j)) +
                              static_cast<std::size_t>(y[i + q]);
        group[i + q] = static_cast<std::uint16_t>(g);
        ++offset_[g + 1];
      }
    }
    for (std::size_t g = 0; g < 2 * ranges; ++g) offset_[g + 1] += offset_[g];

    items_.reset(new double[n]);
    std::vector<std::size_t> fill(offset_.begin(), offset_.end() - 1);
    for (std::size_t i = 0; i < n; ++i) items_[fill[group[i]]++] = x[i] + 0.0;
    group.reset();

    cum_pos_.assign(ranges + 1, 0);
    cum_dist_.assign(ranges + 1, 0);
    std::vector<std::uint64_t> table;
    for (std::size_t r = 0; r < ranges; ++r) {
      const std::size_t from = offset_[2 * r], to = offset_[2 * r + 2];
      cum_pos_[r + 1] = cum_pos_[r] + (to - offset_[2 * r + 1]);
      cum_dist_[r + 1] = cum_dist_[r] + ((r & 1u) ? static_cast<std::size_t>(to > from)
                                                  : count_distinct(from, to, table));
    }
    distinct_ = cum_dist_.back();
  }

public:
  DistinctRanks(const double* x, const int* y, std::size_t n)
      : distinct_(0), range_(0), sorted_(false), at_neg_(0), at_pos_(0), at_rank_(0) {
    if (!tally_few(x, y, n)) partition(x, y, n);
  }

  /// Number of distinct values
  std::size_t size() const { return distinct_; }

  /// Distinct value of 0-based rank r < size(); successive calls need increasing r
  Rank at(std::size_t r) {
    if (!few_.empty()) return few_[r];
    while (cum_dist_[range_ + 1] <= r) {
      ++range_;
      sorted_ = false;
    }
    const std::size_t from = offset_[2 * range_], mid = offset_[2 * range_ + 1],
                      to = offset_[2 * range_ + 2];
    if (range_ & 1u) return {keys_[range_ / 2], to, cum_pos_[range_ + 1]};
    if (!sorted_) {
      std::sort(items_.get() + from, items_.get() + mid);
      std::sort(items_.get() + mid, items_.get() + to);
      sorted_ = true;
      at_neg_ = from;
      at_pos_ = mid;
      at_rank_ = cum_dist_[range_];
    }
    // Merge the two classes up to the end of the run of rank r.
    double v = 0.0;
    while (at_rank_ <= r) {
      if (at_neg_ < mid && (at_pos_ >= to || items_[at_neg_] < items_[at_pos_])) v = items_[at_neg_];
      else v = items_[at_pos_];
      while (at_neg_ < mid && items_[at_neg_] == v) ++at_neg_;
      while (at_pos_ < to && items_[at_pos_] == v) ++at_pos_;
      ++at_rank_;
    }
    const std::size_t pos = at_pos_ - mid;
    return {v, at_neg_ + pos, cum_pos_[range_] + pos};
  }
};

} // namespace OptimalBinning

#endif // OPTIMAL_BINNING_DISTINCT_RANKS_H
