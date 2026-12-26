#include "qhal/benchmark.hpp"
#include "qhal/simultaneous.hpp"
#include "harness.hpp"
#include <cmath>
using namespace qhal;
using namespace qtest;

int main() {
    // per-test levels: no correction is the loosest, and the two corrections
    // agree to within a part in a thousand for m = 51
    const double none = per_test_level(Multiplicity::None, 0.95, 51);
    const double bonf = per_test_level(Multiplicity::Bonferroni, 0.95, 51);
    const double sid = per_test_level(Multiplicity::Sidak, 0.95, 51);
    near("no correction leaves the level alone", none, 0.95, 1e-12);
    near("bonferroni level", bonf, 1.0 - 0.05 / 51.0, 1e-12);
    near("sidak level", sid, std::pow(0.95, 1.0 / 51.0), 1e-12);
    // a higher confidence level is the stricter test, so both corrections sit
    // above the uncorrected level
    truth("both corrections are far stricter than none", bonf > none && sid > none);
    truth("bonferroni is the stricter of the two", bonf >= sid - 1e-9);

    // The family-wise rate, measured rather than assumed.  With no correction
    // almost every null sweep fires; with a correction it does not.
    {
        const double p = 3.19e-4;
        const CoverageResult raw = measure_rare_fwer(Multiplicity::None, p, 10000, 51,
                                                     300, 0.95, 5, {0.0, 0.0}, 11);
        const CoverageResult cor = measure_rare_fwer(Multiplicity::Bonferroni, p, 10000,
                                                     51, 300, 0.95, 5, {0.0, 0.0}, 11);
        truth("an uncorrected scan fires on most null sweeps", raw.measured_fwer > 0.3);
        truth("bonferroni holds the rate near nominal", cor.measured_fwer < 0.08);
        truth("the correction is a large improvement",
              cor.measured_fwer < raw.measured_fwer / 4.0);
        truth("the interval is reported", cor.interval.high > cor.interval.low);
    }

    // A shared calibration drift is not a number-of-tests problem: the same
    // correction stops holding.
    {
        const double p = 3.19e-4;
        const CoverageResult small = measure_rare_fwer(Multiplicity::Bonferroni, p, 10000,
                                                       51, 300, 0.95, 5, {0.20, 0.0}, 11);
        const CoverageResult big = measure_rare_fwer(Multiplicity::Bonferroni, p, 10000,
                                                     51, 300, 0.95, 5, {0.60, 0.0}, 11);
        truth("a shared drift breaks the correction", big.measured_fwer > small.measured_fwer);
        truth("and it breaks it badly", big.measured_fwer > 0.10);
    }

    // The empirical level that delivers the nominal rate sits near Bonferroni.
    {
        const double empirical = empirical_per_test_level(3.19e-4, 10000, 51, 400, 0.05,
                                                          5, {0.20, 0.0}, 11);
        const double bonf = per_test_level(Multiplicity::Bonferroni, 0.95, 51);
        truth("the empirical level is in the right neighbourhood",
              empirical > 0.99 && empirical < 1.0);
        near("and close to bonferroni", empirical, bonf, 0.002);
    }

    // --- blind benchmark --------------------------------------------------
    {
        const auto signals = make_benchmark(12345ULL, 6);
        const auto rows = run_benchmark(signals, 6.0);
        truth("the benchmark has every case", rows.size() >= 7);
        for (const auto& r : rows) {
            if (r.tracking) {
                near("a moving feature is followed", r.association, 1.0, 1e-12);
                continue;
            }
            truth("the clean dip is found", r.detection_probability > 0.9 ||
                                                r.name != "single dip");
            truth("widths are measured to better than 50%", r.width_err < 0.5);
        }
        // the same generator with another seed must not be a different world
        const auto other = run_benchmark(make_benchmark(987654ULL, 6), 6.0);
        truth("a second seed gives the same shape of result", other.size() == rows.size());
    }

    return report("coverage");
}
