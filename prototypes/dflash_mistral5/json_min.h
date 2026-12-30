// Minimal dependency-free JSON parser (pure C++17, CPU only, no CUDA).
// Used for DFlash2 config.json and safetensors JSON headers on host.
#pragma once


#include <memory>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5dfl {
namespace jmin {

struct Value {
    enum Type { Null = 0, Bool = 1, Number = 2, String = 3, Array = 4, Object = 5 } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_num() const { return type == Number; }
    bool is_str() const { return type == String; }
    bool is_arr() const { return type == Array; }
    bool is_obj() const { return type == Object; }

    const Value* find(const std::string* key_ptr) const {
        if (type != Object) return nullptr;
        auto it = obj.find(*key_ptr);
        return it == obj.end() ? nullptr : (&it->second);
    }
    const Value* find(const char* key) const {
        std::string k(key);
        return find((&k));
    }
};

class Parser {
public:
    explicit Parser(const std::string* text) : s_(*text), pos_(0) {}

    Value parse_all() {
        skip_ws();
        Value v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) fail("trailing characters after JSON value");
        return v;
    }

private:
    std::string s_;
    size_t pos_;

    [[noreturn]] void fail(const std::string* msg) const {
        throw std::runtime_error(std::string("json parse error at byte ") + std::to_string(pos_) + ": " + *msg);
    }
    void fail(const char* msg) const {
        std::string m(msg);
        fail((&m));
    }

    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) fail("unexpected end of input");
        return s_[pos_];
    }

    bool consume(char c) {
        if (pos_ < s_.size() and s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (not consume(c)) {
            std::string m = "expected character '";
            m += c;
            m += "'";
            fail((&m));
        }
    }

    void expect_lit(const char* lit) {
        size_t i = 0;
        while (lit[i]) {
            if (pos_ >= s_.size() or s_[pos_] != lit[i]) fail("bad literal");
            ++pos_;
            ++i;
        }
    }

    static void append_utf8(std::string* out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out->push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out->push_back(static_cast<char>(0x80u | (cp bitand 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out->push_back(static_cast<char>(0x80u | ((cp >> 6) bitand 0x3Fu)));
            out->push_back(static_cast<char>(0x80u | (cp bitand 0x3Fu)));
        } else {
            out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out->push_back(static_cast<char>(0x80u | ((cp >> 12) bitand 0x3Fu)));
            out->push_back(static_cast<char>(0x80u | ((cp >> 6) bitand 0x3Fu)));
            out->push_back(static_cast<char>(0x80u | (cp bitand 0x3Fu)));
        }
    }

    uint32_t read_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            if (pos_ >= s_.size()) fail("truncated unicode escape");
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' and c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' and c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' and c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("bad hex digit in unicode escape");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') break;
            if (static_cast<unsigned char>(c) < 0x20u) fail("control character in string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) fail("unterminated escape");
            char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = read_hex4();
                    if (cp >= 0xD800u and cp <= 0xDBFFu) {
                        if (pos_ + 2 > s_.size() or s_[pos_] != '\\' or s_[pos_ + 1] != 'u') fail("lone high surrogate");
                        pos_ += 2;
                        uint32_t lo = read_hex4();
                        if (lo < 0xDC00u or lo > 0xDFFFu) fail("invalid low surrogate");
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    } else if (cp >= 0xDC00u and cp <= 0xDFFFu) {
                        fail("lone low surrogate");
                    }
                    append_utf8((&out), cp);
                    break;
                }
                default: fail("unknown escape sequence");
            }
        }
        return out;
    }

    Value parse_number() {
        size_t start = pos_;
        if (consume('-')) {}
        if (pos_ >= s_.size()) fail("truncated number");
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' and s_[pos_] <= '9') {
            while (pos_ < s_.size() and s_[pos_] >= '0' and s_[pos_] <= '9') ++pos_;
        } else {
            fail("invalid number");
        }
        if (consume('.')) {
            if (pos_ >= s_.size() or s_[pos_] < '0' or s_[pos_] > '9') fail("invalid fraction");
            while (pos_ < s_.size() and s_[pos_] >= '0' and s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() and (s_[pos_] == 'e' or s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() and (s_[pos_] == '+' or s_[pos_] == '-')) ++pos_;
            if (pos_ < s_.size() and (s_[pos_] < '0' or s_[pos_] > '9')) fail("invalid exponent");
            while (pos_ < s_.size() and s_[pos_] >= '0' and s_[pos_] <= '9') ++pos_;
        }
        Value v;
        v.type = Value::Number;
        v.num = std::strtod(s_.c_str() + start, nullptr);
        return v;
    }

    Value parse_value(int depth) {
        if (depth > 128) fail("nesting too deep");
        skip_ws();
        char c = peek();
        if (c == '{') {
            ++pos_;
            Value v;
            v.type = Value::Object;
            skip_ws();
            if (consume('}')) return v;
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                expect(':');
                Value val = parse_value(depth + 1);
                if (v.obj.count(k)) fail("duplicate object key");
                v.obj.emplace(k, std::move(val));
                skip_ws();
                if (consume('}')) break;
                expect(',');
            }
            return v;
        }
        if (c == '[') {
            ++pos_;
            Value v;
            v.type = Value::Array;
            skip_ws();
            if (consume(']')) return v;
            while (true) {
                v.arr.push_back(parse_value(depth + 1));
                skip_ws();
                if (consume(']')) break;
                expect(',');
            }
            return v;
        }
        if (c == '"') {
            Value v;
            v.type = Value::String;
            v.str = parse_string();
            return v;
        }
        if (c == 't') {
            expect_lit("true");
            Value v; v.type = Value::Bool; v.b = true;
            return v;
        }
        if (c == 'f') {
            expect_lit("false");
            Value v; v.type = Value::Bool; v.b = false;
            return v;
        }
        if (c == 'n') {
            expect_lit("null");
            return Value{};
        }
        return parse_number();
    }
};

inline Value parse(const std::string* text) {
    Parser p(text);
    return p.parse_all();
}

}  // namespace jmin
}  // namespace m5dfl
