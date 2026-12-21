// Hardware backend adapter (Layer 7).
//
// The C++ framework has no HTTP client and no external dependencies, so it
// does not talk to a provider itself.  Instead it exports OpenQASM 2.0, a
// small bridge script submits that to the provider, and the counts come back
// as JSON which this header turns into a Result.  That keeps the framework
// dependency-free and makes the network boundary a file, which is also what
// makes the round-trip testable without credentials.
//
// Credentials are NEVER handled here.  The bridge reads them from the
// environment or from the provider's own key file; nothing in this framework
// stores, logs or transmits a secret.
#pragma once

#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "qhal/backend.hpp"
#include "qhal/json_parse.hpp"

namespace qhal {

struct HardwareJob {
    std::string backend;      // e.g. "qr:sim"
    std::string job_id;
    int shots = 0;
    std::map<std::string, int> counts;
    bool from_hardware = false;   // false when the file came from a simulator
};

// Parse the JSON the bridge writes:
//   {"backend":"qr:sim","job_id":"...","shots":1024,
//    "counts":{"00":502,"11":522},"source":"hardware"}
inline HardwareJob load_hardware_result(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("hardware: cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());

    HardwareJob j;
    if (root.has("backend")) j.backend = root.at("backend").as_string();
    if (root.has("job_id")) j.job_id = root.at("job_id").as_string();
    if (root.has("shots")) j.shots = static_cast<int>(root.at("shots").as_number());
    if (root.has("source"))
        j.from_hardware = root.at("source").as_string() == "hardware";
    if (!root.has("counts"))
        throw std::runtime_error("hardware: result has no counts");
    int total = 0;
    for (const auto& kv : root.at("counts").obj) {
        const int c = static_cast<int>(kv.second.as_number());
        j.counts[kv.first] = c;
        total += c;
    }
    if (j.shots == 0) j.shots = total;
    if (total != j.shots)
        throw std::runtime_error(
            "hardware: counts sum to " + std::to_string(total) + " but shots is "
            + std::to_string(j.shots));
    return j;
}

// Convert a hardware job into the framework's Result.  A device has no seed,
// so seed stays 0 and the manifest records the job id instead.
inline Result hardware_result(const HardwareJob& j) {
    Result r;
    r.backend = j.backend.empty() ? "hardware" : j.backend;
    r.shots = j.shots;
    r.seed = 0;
    r.counts = j.counts;
    if (!j.job_id.empty()) r.metrics["job_id_present"] = 1.0;
    return r;
}

// Total variation distance between a hardware result and an ideal
// distribution, so a device run can be scored against the simulator.
inline double distribution_distance(const Result& got,
                                    const std::map<std::string, double>& ideal) {
    std::map<std::string, double> seen;
    for (const auto& kv : got.counts)
        seen[kv.first] = static_cast<double>(kv.second) / got.shots;
    double tv = 0.0;
    for (const auto& kv : ideal) {
        const double a = seen.count(kv.first) ? seen[kv.first] : 0.0;
        tv += std::abs(a - kv.second);
    }
    for (const auto& kv : seen) {
        if (!ideal.count(kv.first)) tv += std::abs(kv.second);
    }
    return 0.5 * tv;
}

}  // namespace qhal
