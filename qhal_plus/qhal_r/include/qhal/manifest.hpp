// Experiment manifests: one record per run, with everything needed to
// reproduce or audit it.
#pragma once

#include <cstdint>
#include <ctime>
#include <fstream>
#include <string>

#include "qhal/backend.hpp"
#include "qhal/json.hpp"

namespace qhal {

inline std::string utc_timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

// FNV-1a 64-bit.  A change detector, NOT a cryptographic hash - labelled as
// such in the manifest so nobody mistakes it for a security primitive.
inline std::string fnv1a_hex(const std::string& data) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char ch : data) {
        h ^= ch;
        h *= 1099511628211ULL;
    }
    static const char* digits = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[i] = digits[h & 0xF];
        h >>= 4;
    }
    return out;
}

inline std::string manifest_json(const Circuit& c, const Result& r,
                                 const std::string& build) {
    std::vector<std::string> counts;
    for (const auto& kv : r.counts)
        counts.push_back(Json::obj({{"bits", Json::str(kv.first)},
                                    {"count", Json::num(kv.second)}}));
    std::vector<std::string> metrics;
    for (const auto& kv : r.metrics)
        metrics.push_back(Json::obj({{"name", Json::str(kv.first)},
                                     {"value", Json::num(kv.second)}}));
    const std::string body = Json::obj({
        {"schema", Json::str("qhal.experiment/1")},
        {"timestamp_utc", Json::str(utc_timestamp())},
        {"software", Json::obj({{"name", Json::str("qhal_research")},
                                {"build", Json::str(build)}})},
        {"backend", Json::obj({{"name", Json::str(r.backend)},
                               {"shots", Json::num(r.shots)},
                               {"seed", Json::num(static_cast<double>(r.seed))}})},
        {"circuit", Json::obj({{"n_qubits", Json::num(c.num_qubits())},
                               {"n_clbits", Json::num(c.num_clbits())},
                               {"depth", Json::num(c.depth())},
                               {"gates", Json::num(static_cast<double>(c.size()))},
                               {"qasm", Json::str(c.to_qasm())}})},
        // raw measurement record, kept separate from anything derived
        {"raw", Json::obj({{"counts", Json::arr(counts)},
                           {"shots", Json::num(r.shots)},
                           {"seed", Json::num(static_cast<double>(r.seed))}})},
        // derived quantities
        {"processed", Json::obj({{"metrics", Json::arr(metrics)}})},
        {"checksums", Json::obj(
             {{"algorithm", Json::str("fnv1a-64 (not cryptographic)")},
              {"qasm", Json::str(fnv1a_hex(c.to_qasm()))}})},
    });
    return body;
}

inline bool write_manifest(const std::string& path, const Circuit& c,
                           const Result& r, const std::string& build) {
    std::ofstream f(path);
    if (!f) return false;
    f << manifest_json(c, r, build) << "\n";
    return static_cast<bool>(f);
}

}  // namespace qhal
