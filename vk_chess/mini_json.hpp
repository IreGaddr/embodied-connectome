#pragma once
// Tiny self-contained JSON parser for reading .vkchess / verify_ref.bin metadata headers.

#include <cctype>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct JVal {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  const JVal& at(const std::string& k) const {
    auto it = obj.find(k);
    if (it == obj.end()) throw std::runtime_error("JSON missing key: " + k);
    return it->second;
  }
  uint32_t u32(const std::string& k) const { return static_cast<uint32_t>(at(k).num + 0.5); }
  bool flag(const std::string& k) const { return at(k).b; }
};

class JParser {
  const char* p_;
  const char* end_;
  void ws() {
    while (p_ < end_ && std::isspace(static_cast<unsigned char>(*p_))) ++p_;
  }
  char next() {
    ws();
    if (p_ >= end_) throw std::runtime_error("JSON unexpected EOF");
    return *p_++;
  }
  std::string parseStr() {
    if (next() != '"') throw std::runtime_error("JSON expected '\"'");
    std::string s;
    while (p_ < end_ && *p_ != '"') {
      if (*p_ == '\\') {
        ++p_;
        if (p_ >= end_) throw std::runtime_error("JSON bad escape");
        char c = *p_++;
        if (c == 'n') s.push_back('\n');
        else if (c == 't') s.push_back('\t');
        else if (c == 'r') s.push_back('\r');
        else s.push_back(c);
      } else {
        s.push_back(*p_++);
      }
    }
    if (p_ >= end_ || *p_ != '"') throw std::runtime_error("JSON unterminated string");
    ++p_;
    return s;
  }
  JVal parseVal() {
    ws();
    if (p_ >= end_) throw std::runtime_error("JSON EOF");
    char c = *p_;
    JVal v;
    if (c == '"') {
      v.kind = JVal::Str;
      v.str = parseStr();
      return v;
    }
    if (c == '{') {
      ++p_;
      v.kind = JVal::Obj;
      ws();
      if (p_ < end_ && *p_ == '}') { ++p_; return v; }
      while (true) {
        std::string k = parseStr();
        if (next() != ':') throw std::runtime_error("JSON expected ':'");
        v.obj.emplace(std::move(k), parseVal());
        ws();
        if (p_ < end_ && *p_ == ',') { ++p_; continue; }
        if (next() != '}') throw std::runtime_error("JSON expected '}'");
        return v;
      }
    }
    if (c == '[') {
      ++p_;
      v.kind = JVal::Arr;
      ws();
      if (p_ < end_ && *p_ == ']') { ++p_; return v; }
      while (true) {
        v.arr.push_back(parseVal());
        ws();
        if (p_ < end_ && *p_ == ',') { ++p_; continue; }
        if (next() != ']') throw std::runtime_error("JSON expected ']'");
        return v;
      }
    }
    if (c == 't') { p_ += 4; v.kind = JVal::Bool; v.b = true; return v; }
    if (c == 'f') { p_ += 5; v.kind = JVal::Bool; v.b = false; return v; }
    if (c == 'n') { p_ += 4; v.kind = JVal::Null; return v; }
    v.kind = JVal::Num;
    char* endNum = nullptr;
    v.num = std::strtod(p_, &endNum);
    if (endNum == p_) throw std::runtime_error("JSON bad number");
    p_ = endNum;
    return v;
  }

 public:
  JParser(const char* p, const char* end) : p_(p), end_(end) {}
  static JVal parse(const char* data, size_t len) {
    JParser jp(data, data + len);
    return jp.parseVal();
  }
};
