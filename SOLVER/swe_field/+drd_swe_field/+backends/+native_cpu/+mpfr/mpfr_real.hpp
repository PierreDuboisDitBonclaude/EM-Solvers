#pragma once
#include <mpfr.h>
#include <stdexcept>
#include <string>
#include <windows.h>

namespace drd_mpfr {
class Api {
public:
  using Init2 = void (*)(mpfr_ptr, mpfr_prec_t);
  using Clear = void (*)(mpfr_ptr);
  using SetD = int (*)(mpfr_ptr, double, mpfr_rnd_t);
  using Set = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);
  using Binary = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, mpfr_rnd_t);
  using Unary = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);
  using Const = int (*)(mpfr_ptr, mpfr_rnd_t);
  using GetD = double (*)(mpfr_srcptr, mpfr_rnd_t);
  using GetD2Exp = double (*)(mpfr_exp_t *, mpfr_srcptr, mpfr_rnd_t);
  using Compare = int (*)(mpfr_srcptr, mpfr_srcptr);
  using Scale2 = int (*)(mpfr_ptr, mpfr_srcptr, long, mpfr_rnd_t);
  using BuildOption = int (*)();

  explicit Api(const std::string &directory) {
    gmp_ = LoadLibraryExA((directory + "\\libgmp-10.dll").c_str(), nullptr,
                          LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!gmp_)
      throw std::runtime_error("Could not load GMP runtime.");
    mpfr_ = LoadLibraryExA((directory + "\\libmpfr-6.dll").c_str(), nullptr,
                           LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!mpfr_)
      throw std::runtime_error("Could not load MPFR runtime.");
    init2 = symbol<Init2>("mpfr_init2");
    clear = symbol<Clear>("mpfr_clear");
    set_d = symbol<SetD>("mpfr_set_d");
    set = symbol<Set>("mpfr_set");
    add = symbol<Binary>("mpfr_add");
    sub = symbol<Binary>("mpfr_sub");
    mul = symbol<Binary>("mpfr_mul");
    div = symbol<Binary>("mpfr_div");
    sqrt = symbol<Unary>("mpfr_sqrt");
    sin = symbol<Unary>("mpfr_sin");
    cos = symbol<Unary>("mpfr_cos");
    const_pi = symbol<Const>("mpfr_const_pi");
    get_d = symbol<GetD>("mpfr_get_d");
    get_d_2exp = symbol<GetD2Exp>("mpfr_get_d_2exp");
    compare = symbol<Compare>("mpfr_cmp");
    mul_2si = symbol<Scale2>("mpfr_mul_2si");
    buildopt_tls_p = symbol<BuildOption>("mpfr_buildopt_tls_p");
  }
  ~Api() {
    if (mpfr_)
      FreeLibrary(mpfr_);
    if (gmp_)
      FreeLibrary(gmp_);
  }
  Api(const Api &) = delete;
  Api &operator=(const Api &) = delete;

  Init2 init2{};
  Clear clear{};
  SetD set_d{};
  Set set{};
  Binary add{}, sub{}, mul{}, div{};
  Unary sqrt{}, sin{}, cos{};
  Const const_pi{};
  GetD get_d{};
  GetD2Exp get_d_2exp{};
  Compare compare{};
  Scale2 mul_2si{};
  BuildOption buildopt_tls_p{};
  bool thread_safe() const { return buildopt_tls_p() != 0; }

private:
  template <class T> T symbol(const char *name) {
    auto pointer = GetProcAddress(mpfr_, name);
    if (!pointer)
      throw std::runtime_error(std::string("Missing MPFR symbol ") + name);
    return reinterpret_cast<T>(pointer);
  }
  HMODULE gmp_{}, mpfr_{};
};

static const Api *api = nullptr;
static mpfr_prec_t precision_bits = 256;

inline void context(const Api &new_api, mpfr_prec_t bits) {
  api = &new_api;
  precision_bits = bits;
}

class Real {
public:
  Real() {
    api->init2(value_, precision_bits);
    api->set_d(value_, 0.0, MPFR_RNDN);
  }
  Real(double value) {
    api->init2(value_, precision_bits);
    api->set_d(value_, value, MPFR_RNDN);
  }
  Real(int value) : Real(static_cast<double>(value)) {}
  Real(const Real &other) {
    api->init2(value_, precision_bits);
    api->set(value_, other.value_, MPFR_RNDN);
  }
  ~Real() { api->clear(value_); }
  Real &operator=(const Real &other) {
    if (this != &other)
      api->set(value_, other.value_, MPFR_RNDN);
    return *this;
  }
  friend Real operator+(const Real &a, const Real &b) {
    Real result;
    api->add(result.value_, a.value_, b.value_, MPFR_RNDN);
    return result;
  }
  friend Real operator-(const Real &a, const Real &b) {
    Real result;
    api->sub(result.value_, a.value_, b.value_, MPFR_RNDN);
    return result;
  }
  friend Real operator-(const Real &value) { return Real(0) - value; }
  friend Real operator*(const Real &a, const Real &b) {
    Real result;
    api->mul(result.value_, a.value_, b.value_, MPFR_RNDN);
    return result;
  }
  friend Real operator/(const Real &a, const Real &b) {
    Real result;
    api->div(result.value_, a.value_, b.value_, MPFR_RNDN);
    return result;
  }
  friend bool operator==(const Real &a, const Real &b) {
    return api->compare(a.value_, b.value_) == 0;
  }
  friend bool operator!=(const Real &a, const Real &b) { return !(a == b); }
  friend Real sqrt(const Real &value) {
    Real result;
    api->sqrt(result.value_, value.value_, MPFR_RNDN);
    return result;
  }
  friend Real sin(const Real &value) {
    Real result;
    api->sin(result.value_, value.value_, MPFR_RNDN);
    return result;
  }
  friend Real cos(const Real &value) {
    Real result;
    api->cos(result.value_, value.value_, MPFR_RNDN);
    return result;
  }
  Real scaled(long exponent) const {
    Real result;
    api->mul_2si(result.value_, value_, exponent, MPFR_RNDN);
    return result;
  }
  double value() const { return api->get_d(value_, MPFR_RNDN); }
  double normalized_double(long long &exponent) const {
    mpfr_exp_t e = 0;
    const double result = api->get_d_2exp(&e,value_,MPFR_RNDN);
    exponent = static_cast<long long>(e);
    return result;
  }
  mpfr_ptr data() { return value_; }

private:
  mpfr_t value_;
};

inline Real pi() {
  Real result;
  api->const_pi(result.data(), MPFR_RNDN);
  return result;
}
} // namespace drd_mpfr
