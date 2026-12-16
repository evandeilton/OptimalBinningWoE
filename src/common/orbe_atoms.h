#ifndef OPTIMAL_BINNING_ORBE_ATOMS_H
#define OPTIMAL_BINNING_ORBE_ATOMS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "distinct_ranks.h"
#include "orbe_core.h"

/**
 * @file orbe_atoms.h
 * @brief Atoms of a numerical feature for ORBE, without sorting every row
 *
 * An atom is a run of adjacent distinct values. Only the rows around the atom
 * boundaries need an order; the others are counted. The result is the one of
 * sorting all the rows and applying group_atoms() to the distinct values.
 */

namespace OptimalBinning {
namespace orbe {

struct Atoms {
  std::vector<double> upper;         // largest value of each atom
  std::vector<double> cum_n, cum_e;  // prefix sums of rows and events (size + 1)
};

// Rows and events with the value -Inf or +Inf.
struct InfiniteRows {
  std::size_t neg_n = 0, neg_e = 0, pos_n = 0, pos_e = 0;
};

class AtomBuilder {
  struct Item {
    double first;  // value
    int second;    // event
  };
  static constexpr std::size_t kMinSampled = 2048;
  static constexpr std::size_t kMaxKeys = 2047;

  const double* x_;
  const int* y_;
  const std::size_t n_;
  const InfiniteRows inf_;
  const std::size_t cap_, min_atoms_;

  // Distinct values of a sample of the rows, one draw per stratum; fixed
  // seed, R's RNG is not touched. The sample decides the speed only.
  std::vector<double> sample_values() const {
    const std::size_t m = std::min<std::size_t>(4096, n_ / 8), width = n_ / m;
    std::vector<double> s(m);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < m; ++i) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      s[i] = x_[i * width + static_cast<std::size_t>(state >> 33) % width] + 0.0;
    }
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return s;
  }

  // Atoms from the distinct finite values, ascending, and their counts.
  Atoms from_values(std::vector<double>& val, std::vector<double>& cnt,
                    std::vector<double>& evt) const {
    if (inf_.pos_n > 0) {
      val.push_back(std::numeric_limits<double>::infinity());
      cnt.push_back(static_cast<double>(inf_.pos_n));
      evt.push_back(static_cast<double>(inf_.pos_e));
    }
    if (inf_.neg_n > 0) {
      if (val.empty()) {
        val.push_back(NEG_INF);
        cnt.push_back(0.0);
        evt.push_back(0.0);
      }
      // -Inf cannot be a cutpoint: it joins the smallest other value
      cnt[0] += static_cast<double>(inf_.neg_n);
      evt[0] += static_cast<double>(inf_.neg_e);
    }
    Atoms out;
    out.cum_n.push_back(0.0);
    out.cum_e.push_back(0.0);
    std::size_t from = 0;
    for (std::size_t end : group_atoms(cnt, cap_, min_atoms_)) {
      double run_n = out.cum_n.back(), run_e = out.cum_e.back();
      for (std::size_t i = from; i < end; ++i) { run_n += cnt[i]; run_e += evt[i]; }
      out.upper.push_back(val[end - 1]);
      out.cum_n.push_back(run_n);
      out.cum_e.push_back(run_e);
      from = end;
    }
    return out;
  }

  static bool by_value(const Item& p, const Item& q) { return p.first < q.first; }

  // Appends the distinct values of items, which are sorted here.
  static void tally(Item* from, Item* to, std::vector<double>& val,
                    std::vector<double>& cnt, std::vector<double>& evt) {
    std::sort(from, to, by_value);
    while (from != to) {
      const double v = from->first;
      double n = 0.0, e = 0.0;
      for (; from != to && from->first == v; ++from) { n += 1.0; e += from->second; }
      val.push_back(v);
      cnt.push_back(n);
      evt.push_back(e);
    }
  }

  Atoms from_sorted_rows() const {
    std::vector<Item> items(n_);
    for (std::size_t i = 0; i < n_; ++i) items[i] = {x_[i] + 0.0, y_[i]};
    std::vector<double> val, cnt, evt;
    tally(items.data(), items.data() + items.size(), val, cnt, evt);
    return from_values(val, cnt, evt);
  }

  // Rows split by the keys: range 2j is open, between keys j - 1 and j, and
  // range 2j + 1 is the point {key j}.
  struct Ranges {
    std::vector<double> keys;
    std::unique_ptr<std::uint16_t[]> id;
    std::vector<std::size_t> cum_n, cum_e;  // rows and events before each range
    std::unique_ptr<Item[]> items;          // rows of the loaded ranges
    std::vector<std::size_t> offset;        // first item of each loaded range
  };

  Ranges split(const std::vector<double>& keys) const {
    Ranges r;
    r.keys = keys;
    const GridIndex index(keys);
    const std::size_t ranges = 2 * keys.size() + 1;
    r.id.reset(new std::uint16_t[n_]);
    // Counts by range and class; one spare range for the padding key
    std::vector<std::size_t> count(2 * (ranges + 1), 0);
    const std::size_t kBlock = GridIndex::kBlock;
    std::uint32_t idx[GridIndex::kBlock];
    for (std::size_t i = 0; i < n_; i += kBlock) {
      const std::size_t m = std::min(kBlock, n_ - i);
      index.find(x_ + i, m, idx);
      for (std::size_t q = 0; q < m; ++q) {
        const std::size_t j = idx[q];
        const std::size_t b = 2 * j + static_cast<std::size_t>(x_[i + q] == index.key(j));
        r.id[i + q] = static_cast<std::uint16_t>(b);
        ++count[2 * b + static_cast<std::size_t>(y_[i + q])];
      }
    }
    r.cum_n.assign(ranges + 1, 0);
    r.cum_e.assign(ranges + 1, 0);
    for (std::size_t b = 0; b < ranges; ++b) {
      r.cum_n[b + 1] = r.cum_n[b] + count[2 * b] + count[2 * b + 1];
      r.cum_e[b + 1] = r.cum_e[b] + count[2 * b + 1];
    }
    return r;
  }

  // Copies the rows of the wanted ranges, grouped by range.
  void load(Ranges& r, const std::vector<char>& wanted) const {
    const std::size_t ranges = wanted.size();
    r.offset.assign(ranges, 0);
    std::size_t total = 0;
    for (std::size_t b = 0; b < ranges; ++b) {
      r.offset[b] = total;
      if (wanted[b]) total += r.cum_n[b + 1] - r.cum_n[b];
    }
    if (total == 0) return;
    r.items.reset(new Item[total + 1]);
    if (total < n_ / 16) {
      std::vector<std::size_t> fill = r.offset;
      for (std::size_t i = 0; i < n_; ++i) {
        const std::size_t b = r.id[i];
        if (wanted[b]) r.items[fill[b]++] = {x_[i] + 0.0, y_[i]};
      }
      return;
    }
    // Branch-free: the rows of the other ranges are written to a spare item
    std::vector<std::size_t> fill(ranges), step(ranges);
    for (std::size_t b = 0; b < ranges; ++b) {
      fill[b] = wanted[b] ? r.offset[b] : total;
      step[b] = wanted[b] ? 1 : 0;
    }
    for (std::size_t i = 0; i < n_; ++i) {
      const std::size_t b = r.id[i];
      r.items[fill[b]] = {x_[i] + 0.0, y_[i]};
      fill[b] += step[b];
    }
  }

  static Item* item(Ranges& r, std::size_t at) {
    return r.items.get() + at;
  }

  // The sampled values are nearly all the distinct values: count them and sort
  // the remaining rows.
  Atoms from_few_values(const std::vector<double>& keys) const {
    Ranges r = split(keys);
    const std::size_t ranges = 2 * keys.size() + 1;
    std::vector<char> wanted(ranges, 0);
    for (std::size_t b = 0; b < ranges; b += 2) wanted[b] = 1;
    load(r, wanted);
    std::vector<double> val, cnt, evt;
    for (std::size_t b = 0; b < ranges; ++b) {
      const std::size_t rows = r.cum_n[b + 1] - r.cum_n[b];
      if (b & 1u) {
        val.push_back(keys[b / 2]);
        cnt.push_back(static_cast<double>(rows));
        evt.push_back(static_cast<double>(r.cum_e[b + 1] - r.cum_e[b]));
      } else {
        tally(item(r, r.offset[b]), item(r, r.offset[b] + rows), val, cnt, evt);
      }
    }
    return from_values(val, cnt, evt);
  }

  // Rows up to the first value that closes an atom: the smallest integer that
  // group_atoms() accepts for the target `next`.
  static std::size_t rows_needed(double next) {
    return static_cast<std::size_t>(std::max(0.0, std::ceil(next - 1e-9)));
  }

  /**
   * More distinct values than atoms: group_atoms() closes an atom at the first
   * value that reaches the next multiple of rows / cap, so only the values at
   * those ranks are selected. False when a dominant value leaves fewer than
   * min_atoms atoms, which group_atoms() then splits.
   */
  bool from_ranks(const std::vector<double>& keys, Atoms& out) const {
    Ranges r = split(keys);
    const std::size_t ranges = 2 * keys.size() + 1;
    const std::size_t below = inf_.neg_n, rows = below + n_ + inf_.pos_n;
    const double step = static_cast<double>(rows) / static_cast<double>(cap_);

    // Ranges that may hold a boundary; the ranks do not depend on the values
    std::vector<char> wanted(ranges, 0);
    std::vector<std::size_t> hits(ranges, 0);
    std::size_t b = 0;
    for (double next = step;; next += step) {
      const std::size_t rank = std::max(rows_needed(next), below + 1) - below - 1;
      if (rank >= n_) break;
      while (r.cum_n[b + 1] <= rank) ++b;
      wanted[b] = (b & 1u) ? 0 : 1;
      ++hits[b];
    }
    load(r, wanted);

    out.upper.clear();
    out.cum_n.assign(1, 0.0);
    out.cum_e.assign(1, 0.0);
    std::size_t start = 0;            // rows in the closed atoms
    std::size_t used = 0, used_e = 0; // rows of range b in the closed atoms
    bool sorted = false;
    double next = step;
    b = 0;
    while (start < rows) {
      const std::size_t need = std::max(std::max(rows_needed(next), start + 1), below + 1);
      double v = std::numeric_limits<double>::infinity();
      std::size_t end = rows, end_e = inf_.neg_e + r.cum_e[ranges] + inf_.pos_e;
      if (need <= below + n_) {
        const std::size_t rank = need - below - 1;
        if (r.cum_n[b + 1] <= rank) {
          while (r.cum_n[b + 1] <= rank) ++b;
          used = used_e = 0;
          sorted = false;
        }
        if (b & 1u) {
          v = r.keys[b / 2];
          end = below + r.cum_n[b + 1];
          end_e = inf_.neg_e + r.cum_e[b + 1];
        } else {
          if (!wanted[b]) return false;
          const std::size_t first = r.offset[b];
          const auto from = item(r, first + used);
          const auto nth = item(r, first + rank - r.cum_n[b]);
          const auto last = item(r, first + r.cum_n[b + 1] - r.cum_n[b]);
          // Several boundaries in one range: one sort is cheaper
          if (!sorted && hits[b] > 4) {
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
          for (auto it = from; it != stop; ++it) used_e += static_cast<std::size_t>(it->second);
          used = static_cast<std::size_t>(stop - item(r, first));
          end = below + r.cum_n[b] + used;
          end_e = inf_.neg_e + r.cum_e[b] + used_e;
        }
      }
      out.upper.push_back(v);
      out.cum_n.push_back(static_cast<double>(end));
      out.cum_e.push_back(static_cast<double>(end_e));
      while (next <= static_cast<double>(end) + 1e-9) next += step;
      start = end;
    }
    return out.upper.size() >= min_atoms_;
  }

public:
  // x and y hold the n rows with a finite value; y is 0/1.
  AtomBuilder(const double* x, const int* y, std::size_t n, const InfiniteRows& inf,
              std::size_t cap, std::size_t min_atoms)
      : x_(x), y_(y), n_(n), inf_(inf), cap_(cap), min_atoms_(min_atoms) {}

  Atoms build() const {
    if (n_ < kMinSampled) return from_sorted_rows();
    const std::vector<double> seen = sample_values();
    if (seen.size() <= std::min(cap_ + 1, kMaxKeys)) return from_few_values(seen);
    if (seen.size() > cap_) {
      // Quantiles of the sample: a few ranges per atom keep the selections short
      const std::size_t m = std::min(std::min<std::size_t>(kMaxKeys, seen.size()),
                                     std::max<std::size_t>(63, n_ / 128));
      std::vector<double> keys;
      for (std::size_t i = 0; i < m; ++i) keys.push_back(seen[i * seen.size() / m]);
      Atoms out;
      if (from_ranks(keys, out)) return out;
    }
    return from_sorted_rows();
  }
};

} // namespace orbe
} // namespace OptimalBinning

#endif // OPTIMAL_BINNING_ORBE_ATOMS_H
