// Minimal JSON reader: objects, arrays, strings, numbers, booleans, null.
// Enough for the golden corpus and for round-tripping manifests.
#pragma once

#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace qhal {

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool has(const std::string& k) const {
        return kind == Kind::Object && obj.count(k) > 0;
    }
    const JsonValue& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("json: missing key " + k);
        return it->second;
    }
    double as_number() const {
        if (kind != Kind::Number) throw std::runtime_error("json: not a number");
        return num;
    }
    const std::string& as_string() const {
        if (kind != Kind::String) throw std::runtime_error("json: not a string");
        return str;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& t) : t_(t) {}

    JsonValue parse() {
        skip();
        JsonValue v = value();
        skip();
        if (i_ != t_.size()) throw std::runtime_error("json: trailing input");
        return v;
    }

private:
    void skip() {
        while (i_ < t_.size() &&
               (t_[i_] == ' ' || t_[i_] == '\n' || t_[i_] == '\r' || t_[i_] == '\t'))
            ++i_;
    }
    char peek() {
        if (i_ >= t_.size()) throw std::runtime_error("json: unexpected end");
        return t_[i_];
    }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("json: expected ") + c);
        ++i_;
    }

    JsonValue value() {
        skip();
        const char c = peek();
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') { JsonValue v; v.kind = JsonValue::Kind::String; v.str = string(); return v; }
        if (c == 't' || c == 'f') {
            JsonValue v; v.kind = JsonValue::Kind::Bool;
            if (t_.compare(i_, 4, "true") == 0) { v.b = true; i_ += 4; }
            else if (t_.compare(i_, 5, "false") == 0) { v.b = false; i_ += 5; }
            else throw std::runtime_error("json: bad literal");
            return v;
        }
        if (t_.compare(i_, 4, "null") == 0) { i_ += 4; return JsonValue{}; }
        return number();
    }

    JsonValue number() {
        const std::size_t start = i_;
        if (peek() == '-' || peek() == '+') ++i_;
        while (i_ < t_.size() &&
               (std::isdigit(static_cast<unsigned char>(t_[i_])) || t_[i_] == '.' ||
                t_[i_] == 'e' || t_[i_] == 'E' || t_[i_] == '-' || t_[i_] == '+'))
            ++i_;
        JsonValue v;
        v.kind = JsonValue::Kind::Number;
        v.num = std::strtod(t_.substr(start, i_ - start).c_str(), nullptr);
        return v;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (i_ < t_.size()) {
            const char c = t_[i_++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            const char e = t_[i_++];
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'u': i_ += 4; out += '?'; break;
                default: out += e;
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    JsonValue object() {
        expect('{');
        JsonValue v;
        v.kind = JsonValue::Kind::Object;
        skip();
        if (peek() == '}') { ++i_; return v; }
        while (true) {
            skip();
            const std::string k = string();
            skip();
            expect(':');
            v.obj[k] = value();
            skip();
            if (peek() == ',') { ++i_; continue; }
            expect('}');
            return v;
        }
    }

    JsonValue array() {
        expect('[');
        JsonValue v;
        v.kind = JsonValue::Kind::Array;
        skip();
        if (peek() == ']') { ++i_; return v; }
        while (true) {
            v.arr.push_back(value());
            skip();
            if (peek() == ',') { ++i_; continue; }
            expect(']');
            return v;
        }
    }

    const std::string& t_;
    std::size_t i_ = 0;
};

inline JsonValue json_parse(const std::string& text) {
    return JsonParser(text).parse();
}

}  // namespace qhal
