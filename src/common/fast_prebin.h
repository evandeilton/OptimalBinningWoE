/**
 * @file fast_prebin.h
 * @brief Linear-time building blocks for the pre-binning stage
 *
 * Exact replacements for "sort everything, then cut": quantile cuts by bucketed
 * selection, right-closed interval counts, bounded distinct-value collection,
 * and category counts keyed by the R string pointer.
 */

#ifndef OPTIMAL_BINNING_FAST_PREBIN_H
#define OPTIMAL_BINNING_FAST_PREBIN_H

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace OptimalBinning {

/**
 * @brief Branch-free lower_bound over a small non-decreasing vector
 *
 * The keys are padded with +Inf to 2^levels - 1 entries, so every search runs
 * the same number of steps, and a block of kBlock values is searched level by
 * level: the searches are independent, so the processor overlaps them. The
 * index of x is the first key >= x, or size() above every key. x must not be
 * NaN.
 */
class SplitterIndex {
  std::vector<double> keys_;
  std::size_t size_;
  unsigned levels_;

public:
  explicit SplitterIndex(const std::vector<double>& keys)
      : keys_(keys), size_(keys.size()), levels_(0) {
    std::size_t width = 1;
    while (width - 1 < size_) {
      width *= 2;
      ++levels_;
    }
    // One extra slot, so that key(size()) is always readable (+Inf).
    keys_.resize(width, std::numeric_limits<double>::infinity());
  }

  std::size_t size() const { return size_; }
  double key(std::size_t j) const { return keys_[j]; }

  static constexpr std::size_t kBlock = 64;

  /// Indices of x[0 .. m), m <= kBlock
  void find(const double* x, std::size_t m, std::uint32_t* idx) const {
    const double* k = keys_.data();
    for (std::size_t i = 0; i < m; ++i) idx[i] = 0;
    for (unsigned level = levels_; level-- > 0;) {
      const std::uint32_t last = (std::uint32_t(1) << level) - 1;
      // The comparison is used as a number, which keeps the step branch-free.
      for (std::size_t i = 0; i < m; ++i)
        idx[i] += static_cast<std::uint32_t>(k[idx[i] + last] < x[i]) << level;
    }
  }
};

/// One run of sorted observations: values in (previous upper, upper].
struct ValueBlock {
  double upper;
  std::size_t count;
  std::size_t count_pos;
};

/**
 * @brief Distinct values of x in ascending order, at most `limit` of them
 *
 * Stops as soon as `limit` distinct values have been seen, so a continuous
 * feature is read only up to about row `limit`. When fewer than `limit` values are
 * returned, they are all the distinct values of x. x must not contain NaN.
 */
inline std::vector<double> distinct_up_to(const double* x, std::size_t n,
                                          std::size_t limit) {
  std::vector<double> seen;
  if (limit == 0) return seen;
  constexpr std::size_t kLinear = 8;
  for (std::size_t i = 0; i < n; ++i) {
    const double v = x[i] + 0.0; // -0.0 becomes 0.0
    if (seen.size() <= kLinear) {
      bool found = false;
      for (double s : seen) found |= (s == v);
      if (found) continue;
    }
    const auto it = std::lower_bound(seen.begin(), seen.end(), v);
    if (it != seen.end() && *it == v) continue;
    seen.insert(it, v);
    if (seen.size() >= limit) break;
  }
  return seen;
}

/**
 * @brief Counts per right-closed interval of the ascending cuts
 *
 * Block j holds the values in (cuts[j-1], cuts[j]]; the last block holds
 * everything above the last cut and has upper = +Inf.
 */
inline std::vector<ValueBlock> count_intervals(const double* x, const int* y,
                                               std::size_t n,
                                               const std::vector<double>& cuts) {
  const SplitterIndex index(cuts);
  std::vector<ValueBlock> blocks(cuts.size() + 1);
  for (std::size_t j = 0; j < blocks.size(); ++j)
    blocks[j] = {j < cuts.size() ? cuts[j] : std::numeric_limits<double>::infinity(), 0, 0};
  const std::size_t kBlock = SplitterIndex::kBlock;
  std::uint32_t idx[SplitterIndex::kBlock];
  for (std::size_t i = 0; i < n; i += kBlock) {
    const std::size_t m = std::min(kBlock, n - i);
    index.find(x + i, m, idx);
    for (std::size_t q = 0; q < m; ++q) {
      ValueBlock& b = blocks[idx[q]];
      b.count += 1;
      b.count_pos += static_cast<std::size_t>(y[i + q]);
    }
  }
  return blocks;
}

/**
 * @brief Equal-frequency blocks, identical to cutting the fully sorted data
 *
 * Each block takes `per_block` consecutive order statistics and is extended to
 * the end of a run of ties; a block never ends on -Inf. The last block has
 * upper = +Inf.
 *
 * Observations are first split by sampled values into open ranges (s[j-1], s[j])
 * and points {s[j]}. A cut on a point needs counts only; a cut inside an open
 * range needs a selection within that range. The sample decides the speed, never
 * the result. Expected O(n); worst case O(n log n) when all the data
 * fall in one range. x must not contain NaN and y must be 0/1.
 */
class EqualFrequencyBlocks {
  using Item = std::pair<double, int>;
  static constexpr std::size_t kMinBucketed = 2048;
  static constexpr std::size_t kMaxBuckets = 1024;
  static constexpr std::size_t kOversample = 4;

  const double* x_;
  const int* y_;
  const std::size_t n_;
  SplitterIndex index_;
  std::vector<std::uint16_t> id_;          // 2j: open range j, 2j + 1: point s[j]
  std::vector<std::size_t> cum_, cum_pos_; // counts before each range
  std::vector<char> loaded_;
  std::vector<std::size_t> offset_;        // position of each range in items_
  std::vector<Item> items_;

  static bool by_value(const Item& a, const Item& b) { return a.first < b.first; }

  static std::vector<double> sample_splitters(const double* x, std::size_t n) {
    std::vector<double> s;
    if (n < kMinBucketed) return s;
    std::size_t buckets = 8;
    while (buckets < kMaxBuckets && buckets * 512 < n) buckets *= 2;
    const std::size_t m = buckets * kOversample;
    std::vector<double> sample(m);
    // One pseudo-random draw per stratum; fixed seed, R's RNG is not touched.
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const std::size_t width = n / m;
    for (std::size_t i = 0; i < m; ++i) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      sample[i] = x[i * width + static_cast<std::size_t>(state >> 33) % width] + 0.0;
    }
    std::sort(sample.begin(), sample.end());
    s.reserve(buckets - 1);
    for (std::size_t i = 1; i < buckets; ++i) s.push_back(sample[i * kOversample]);
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return s;
  }

  // Range that holds the order statistic of 0-based rank r, from range b on.
  std::size_t range_of(std::size_t r, std::size_t b) const {
    while (cum_[b + 1] <= r) ++b;
    return b;
  }

  // Copy the observations of the flagged open ranges into items_.
  void load(const std::vector<char>& wanted) {
    std::vector<std::size_t> fill(wanted.size(), 0);
    std::size_t total = 0;
    for (std::size_t b = 0; b < wanted.size(); ++b) {
      offset_[b] = fill[b] = total;
      if (wanted[b]) total += cum_[b + 1] - cum_[b];
    }
    items_.resize(total);
    for (std::size_t i = 0; i < n_; ++i) {
      const std::size_t b = id_[i];
      if (wanted[b]) items_[fill[b]++] = Item(x_[i], y_[i]);
    }
    loaded_ = wanted;
  }

  // Open ranges hit by the cuts when no tie extends a block inside them.
  std::vector<char> expected_ranges(std::size_t per_block) const {
    std::vector<char> wanted(loaded_.size(), 0);
    std::size_t start = 0, b = 0;
    while (n_ - start > per_block) {
      const std::size_t end = start + per_block;
      b = range_of(end - 1, b);
      if (b & 1u) {
        start = cum_[b + 1];
        if (start == n_) break;
      } else {
        wanted[b] = 1;
        start = end;
      }
    }
    return wanted;
  }

public:
  EqualFrequencyBlocks(const double* x, const int* y, std::size_t n)
      : x_(x), y_(y), n_(n), index_(sample_splitters(x, n)), id_(n) {
    const std::size_t ranges = 2 * (index_.size() + 1);
    cum_.assign(ranges + 1, 0);
    cum_pos_.assign(ranges + 1, 0);
    loaded_.assign(ranges, 0);
    offset_.assign(ranges, 0);
    const std::size_t kBlock = SplitterIndex::kBlock;
    std::uint32_t idx[SplitterIndex::kBlock];
    for (std::size_t i = 0; i < n; i += kBlock) {
      const std::size_t m = std::min(kBlock, n - i);
      index_.find(x + i, m, idx);
      for (std::size_t q = 0; q < m; ++q) {
        const std::size_t j = idx[q];
        const std::size_t b = 2 * j + static_cast<std::size_t>(x[i + q] == index_.key(j));
        id_[i + q] = static_cast<std::uint16_t>(b);
        ++cum_[b + 1];
        cum_pos_[b + 1] += static_cast<std::size_t>(y[i + q]);
      }
    }
    for (std::size_t b = 0; b < ranges; ++b) {
      cum_[b + 1] += cum_[b];
      cum_pos_[b + 1] += cum_pos_[b];
    }
  }

  std::vector<ValueBlock> cut(std::size_t per_block) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<ValueBlock> blocks;
    load(expected_ranges(per_block));

    std::size_t start = 0, start_pos = 0; // observations before the block
    std::size_t b = 0;                    // range being consumed
    std::size_t used = 0, used_pos = 0;   // part of range b already consumed
    bool sorted = false;                  // remaining items of range b are sorted

    while (start < n_) {
      std::size_t rank = std::min(start + per_block, n_) - 1;
      double upper = inf;
      std::size_t end = n_, end_pos = cum_pos_.back();

      while (rank + 1 < n_) {
        const std::size_t r = range_of(rank, b);
        if (r != b) {
          b = r;
          used = used_pos = 0;
          sorted = false;
        }
        double v;
        if (b & 1u) {
          v = index_.key(b / 2);
          end = cum_[b + 1];
          end_pos = cum_pos_[b + 1];
        } else {
          if (!loaded_[b]) {
            // Ties moved the cuts away from the expected ranges: load all the
            // open ranges from here on, at most once per call.
            std::vector<char> rest(loaded_.size(), 0);
            for (std::size_t q = b; q < rest.size(); q += 2) rest[q] = 1;
            load(rest);
          }
          const auto first = items_.begin() + static_cast<std::ptrdiff_t>(offset_[b]);
          const auto last = first + static_cast<std::ptrdiff_t>(cum_[b + 1] - cum_[b]);
          const auto from = first + static_cast<std::ptrdiff_t>(used);
          const auto nth = first + static_cast<std::ptrdiff_t>(rank - cum_[b]);
          // Several cuts in one range: one sort is cheaper than many selections.
          if (!sorted && static_cast<std::size_t>(last - from) > 4 * per_block) {
            std::sort(from, last, by_value);
            sorted = true;
          }
          if (!sorted) std::nth_element(from, nth, last, by_value);
          v = nth->first;
          auto stop = nth + 1;
          if (sorted) {
            while (stop != last && stop->first == v) ++stop;
          } else {
            stop = std::partition(stop, last, [v](const Item& it) { return it.first == v; });
          }
          for (auto it = from; it != stop; ++it) used_pos += static_cast<std::size_t>(it->second);
          used = static_cast<std::size_t>(stop - first);
          end = cum_[b] + used;
          end_pos = cum_pos_[b] + used_pos;
        }
        upper = v + 0.0; // -0.0 becomes 0.0
        if (v != -inf || end == n_) break;
        rank = end; // a cut point must be finite: extend to the next value
        end = n_;
        end_pos = cum_pos_.back();
      }

      if (end == n_) upper = inf;
      blocks.push_back({upper, end - start, end_pos - start_pos});
      start = end;
      start_pos = end_pos;
    }
    return blocks;
  }
};

/// Counts of one category; `name` points to the bytes of a live CHARSXP.
struct CategoryCount {
  const char* name;
  int count_pos;
  int count_neg;
};

/**
 * @brief Event and non-event counts per category
 *
 * R keeps one CHARSXP per string and encoding, so rows are counted by pointer
 * and no string is built or hashed per row. The same bytes under two encodings
 * have two pointers: the caller merges equal names. NA_STRING counts as "NA".
 * y must be 0/1.
 */
inline std::vector<CategoryCount> count_categories(SEXP feature, const int* y) {
  struct Slot {
    SEXP key;
    int count;
    int count_pos;
  };
  const R_xlen_t n = Rf_xlength(feature);
  const SEXP* s = STRING_PTR_RO(feature);

  unsigned bits = 8;
  std::vector<Slot> table(std::size_t(1) << bits, Slot{nullptr, 0, 0});
  std::size_t used = 0;
  // Fibonacci hashing: the top bits of the product are well mixed.
  auto slot_of = [&table, &bits](SEXP key) {
    const std::uint64_t h =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(key)) *
        0x9E3779B97F4A7C15ULL;
    const std::size_t mask = table.size() - 1;
    std::size_t p = static_cast<std::size_t>(h >> (64u - bits));
    while (table[p].key != key && table[p].key != nullptr) p = (p + 1) & mask;
    return p;
  };

  for (R_xlen_t i = 0; i < n; ++i) {
    std::size_t p = slot_of(s[i]);
    if (table[p].key == nullptr) {
      if (2 * (used + 1) > table.size()) {
        std::vector<Slot> old(table.size() * 4, Slot{nullptr, 0, 0});
        old.swap(table);
        bits += 2;
        for (const Slot& q : old)
          if (q.key != nullptr) table[slot_of(q.key)] = q;
        p = slot_of(s[i]);
      }
      table[p].key = s[i];
      ++used;
    }
    table[p].count += 1;
    table[p].count_pos += y[i];
  }

  std::vector<CategoryCount> out;
  out.reserve(used);
  for (const Slot& q : table)
    if (q.key != nullptr)
      out.push_back({CHAR(q.key), q.count_pos, q.count - q.count_pos});
  return out;
}

} // namespace OptimalBinning

#endif // OPTIMAL_BINNING_FAST_PREBIN_H
