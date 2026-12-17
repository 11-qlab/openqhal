// Minimal JSON writer for experiment manifests. No dependencies.
#pragma once

#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace qhal {

class Json {
public:
    Json() = default;

    static std::string esc(const std::string& s) {
        std::string o;
        for (char c : s) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\t': o += "\\t"; break;
                case '\r': o += "\\r"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        char b[8];
                        std::snprintf(b, sizeof b, "\\u%04x", c);
                        o += b;
                    } else {
                        o += c;
                    }
            }
        }
        return o;
    }

    static std::string num(double v) {
        if (std::isnan(v) || std::isinf(v)) return "null";
        char b[64];
        std::snprintf(b, sizeof b, "%.17g", v);
        return b;
    }

    static std::string str(const std::string& s) { return "\"" + esc(s) + "\""; }

    static std::string obj(const std::vector<std::pair<std::string, std::string>>& kv) {
        std::string o = "{";
        for (std::size_t i = 0; i < kv.size(); ++i) {
            if (i) o += ",";
            o += str(kv[i].first) + ":" + kv[i].second;
        }
        return o + "}";
    }

    static std::string arr(const std::vector<std::string>& v) {
        std::string o = "[";
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i) o += ",";
            o += v[i];
        }
        return o + "]";
    }

    static std::string obj_s(const std::map<std::string, std::string>& m) {
        std::vector<std::pair<std::string, std::string>> kv(m.begin(), m.end());
        return obj(kv);
    }
};

}  // namespace qhal
