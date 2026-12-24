#pragma once
#include <mpfr.h>
#include <stdexcept>
#include <limits>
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
    using GetD2 = double (*)(mpfr_exp_t *, mpfr_srcptr, mpfr_rnd_t);
    using Scale2 = int (*)(mpfr_ptr, mpfr_srcptr, long, mpfr_rnd_t);
  using Compare = int (*)(mpfr_srcptr, mpfr_srcptr);

  explicit Api(const std::string &directory) {
    gmp_ = LoadLibraryExA((directory + "\\libgmp-10.dll").c_str(), nullptr,
                          LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!gmp_)
      throw std::runtime_error("Could not load GMP runtime.");
    mpfr_ = LoadLibraryExA((directory + "\\libmpfr-6.dll").c_str(), nullptr,
                           LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!mpfr_)
      throw std::runtime_error("Could not load MPFR runtime.");
    // Keep the arithmetic runtime mapped for the process lifetime.
    // The separately fixed Windows OpenMP unload crash also occurred without MPFR.
    HMODULE pinned_g{}, pinned_m{};
    const DWORD pin_flags=GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS;
    if(!GetModuleHandleExA(pin_flags,reinterpret_cast<LPCSTR>(gmp_),&pinned_g) ||
       !GetModuleHandleExA(pin_flags,reinterpret_cast<LPCSTR>(mpfr_),&pinned_m))
      throw std::runtime_error("Could not pin the MPFR/GMP runtime for OpenMP workers.");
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
    exp = symbol<Unary>("mpfr_exp");
    log = symbol<Unary>("mpfr_log");
    const_pi = symbol<Const>("mpfr_const_pi");
    get_d = symbol<GetD>("mpfr_get_d");
    get_d_2exp = symbol<GetD2>("mpfr_get_d_2exp");
    mul_2si = symbol<Scale2>("mpfr_mul_2si");
    compare = symbol<Compare>("mpfr_cmp");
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
  Unary sqrt{}, sin{}, cos{}, exp{}, log{};
  Const const_pi{};
  GetD get_d{};
    GetD2 get_d_2exp{};
    Scale2 mul_2si{};
  Compare compare{};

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
static mpfr_prec_t bits = 256;

inline void context(const Api &new_api, mpfr_prec_t new_bits) {
  api = &new_api;
  bits = new_bits;
}

class Real {
public:
  Real() {
    api->init2(value_, bits);
    api->set_d(value_, 0.0, MPFR_RNDN);
  }
  Real(double value) {
    api->init2(value_, bits);
    api->set_d(value_, value, MPFR_RNDN);
  }
  Real(int value) : Real(static_cast<double>(value)) {}
  Real(const Real &other) {
    api->init2(value_, bits);
    api->set(value_, other.value_, MPFR_RNDN);
  }
  ~Real() { api->clear(value_); }
  Real &operator=(const Real &other) {
    if (this != &other)
      api->set(value_, other.value_, MPFR_RNDN);
    return *this;
  }
  Real &operator+=(const Real &other) {
    api->add(value_, value_, other.value_, MPFR_RNDN);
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
  friend bool operator<(const Real &a, const Real &b) {
    return api->compare(a.value_, b.value_) < 0;
  }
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
  friend Real exp(const Real &value) {
    Real result;
    api->exp(result.value_, value.value_, MPFR_RNDN);
    return result;
  }
  friend Real log(const Real &value) {
    Real result;
    api->log(result.value_, value.value_, MPFR_RNDN);
    return result;
  }
  double value() const { return api->get_d(value_, MPFR_RNDN); }
  mpfr_ptr data() { return value_; }

private:
  mpfr_t value_;
};

inline Real pi() {
  Real result;
  api->const_pi(result.data(), MPFR_RNDN);
  return result;
}
inline Real load_components(const double *p,const double *ex,
                            std::size_t i,std::size_t stride,int limbs,double fallback,
                            std::size_t exponent_stride=0) {
  if(!p) return Real(fallback);
  Real result(0);
  for(int l=limbs-1;l>=0;--l) {
    Real part(p[i+stride*l]);
    if(ex) api->mul_2si(part.data(),part.data(),
                       static_cast<long>(ex[i+exponent_stride*l]),MPFR_RNDN);
    result += part;
  }
  return result;
}
inline void store_components(Real value,double *p,double *ex,
                             std::size_t i,std::size_t stride,int limbs) {
  // Normalize each residual separately: even thousand-bit tails stay representable.
  for(int l=0;l<limbs;++l) {
    const std::size_t index=i+stride*l;
    if(value==Real(0)) { p[index]=0; ex[index]=0; continue; }
    mpfr_exp_t exponent=0;
    const double part=api->get_d_2exp(&exponent,value.data(),MPFR_RNDN);
    p[index]=part;
    ex[index]=static_cast<double>(exponent);
    Real exact(part);
    api->mul_2si(exact.data(),exact.data(),static_cast<long>(exponent),MPFR_RNDN);
    value=value-exact;
  }
  if(!(value==Real(0)))
    throw std::runtime_error("MPFR output limb allocation did not retain the residual.");
}
} // namespace drd_mpfr
