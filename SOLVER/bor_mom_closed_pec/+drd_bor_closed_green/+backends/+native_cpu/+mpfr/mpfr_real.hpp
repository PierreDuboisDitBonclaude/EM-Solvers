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
    using ZeroP = int (*)(mpfr_srcptr);
    using Compare = int (*)(mpfr_srcptr, mpfr_srcptr);
    explicit Api(const std::string &d) {
        g = LoadLibraryExA((d + "\\libgmp-10.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!g)
            throw std::runtime_error("Could not load GMP runtime.");
        m = LoadLibraryExA((d + "\\libmpfr-6.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!m)
            throw std::runtime_error("Could not load MPFR runtime.");
        // Keep the arithmetic runtime mapped for the process lifetime.
        // The separately fixed Windows OpenMP unload crash also occurred without MPFR.
        HMODULE pinned_g{}, pinned_m{};
        const DWORD pin_flags=GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS;
        if(!GetModuleHandleExA(pin_flags,reinterpret_cast<LPCSTR>(g),&pinned_g) ||
           !GetModuleHandleExA(pin_flags,reinterpret_cast<LPCSTR>(m),&pinned_m))
            throw std::runtime_error("Could not pin the MPFR/GMP runtime for OpenMP workers.");
        init2 = s<Init2>("mpfr_init2");
        clear = s<Clear>("mpfr_clear");
        set_d = s<SetD>("mpfr_set_d");
        set = s<Set>("mpfr_set");
        add = s<Binary>("mpfr_add");
        sub = s<Binary>("mpfr_sub");
        mul = s<Binary>("mpfr_mul");
        div = s<Binary>("mpfr_div");
        sqrt = s<Unary>("mpfr_sqrt");
        sin = s<Unary>("mpfr_sin");
        cos = s<Unary>("mpfr_cos");
        atan2 = s<Binary>("mpfr_atan2");
        const_pi = s<Const>("mpfr_const_pi");
        get_d = s<GetD>("mpfr_get_d");
    get_d_2exp = s<GetD2>("mpfr_get_d_2exp");
    mul_2si = s<Scale2>("mpfr_mul_2si");
        zero_p = s<ZeroP>("mpfr_zero_p");
        compare = s<Compare>("mpfr_cmp");
    }
    ~Api() {
        if (m)
            FreeLibrary(m);
        if (g)
            FreeLibrary(g);
    }
    Api(const Api &) = delete;
    Api &operator=(const Api &) = delete;
    Init2 init2{};
    Clear clear{};
    SetD set_d{};
    Set set{};
    Binary add{}, sub{}, mul{}, div{};
    Unary sqrt{}, sin{}, cos{};
    Binary atan2{};
    Const const_pi{};
    GetD get_d{};
    GetD2 get_d_2exp{};
    Scale2 mul_2si{};
    ZeroP zero_p{};
    Compare compare{};

  private:
    template <class T> T s(const char *n) {
        auto p = GetProcAddress(m, n);
        if (!p)
            throw std::runtime_error(std::string("Missing MPFR symbol ") + n);
        return reinterpret_cast<T>(p);
    }
    HMODULE g{}, m{};
};
static const Api *api = nullptr;
static mpfr_prec_t bits = 256;
inline void context(const Api &a, mpfr_prec_t b) {
    api = &a;
    bits = b;
}
class Real {
  public:
    Real() {
        api->init2(v, bits);
        api->set_d(v, 0, MPFR_RNDN);
    }
    Real(double x) {
        api->init2(v, bits);
        api->set_d(v, x, MPFR_RNDN);
    }
    Real(const Real &o) {
        api->init2(v, bits);
        api->set(v, o.v, MPFR_RNDN);
    }
    ~Real() { api->clear(v); }
    Real &operator=(const Real &o) {
        if (this != &o)
            api->set(v, o.v, MPFR_RNDN);
        return *this;
    }
    Real &operator+=(const Real &o) {
        api->add(v, v, o.v, MPFR_RNDN);
        return *this;
    }
    friend Real operator+(const Real &a, const Real &b) {
        Real r;
        api->add(r.v, a.v, b.v, MPFR_RNDN);
        return r;
    }
    friend Real operator-(const Real &a, const Real &b) {
        Real r;
        api->sub(r.v, a.v, b.v, MPFR_RNDN);
        return r;
    }
    friend Real operator-(const Real &a) { return Real(0) - a; }
    friend Real operator*(const Real &a, const Real &b) {
        Real r;
        api->mul(r.v, a.v, b.v, MPFR_RNDN);
        return r;
    }
    friend Real operator/(const Real &a, const Real &b) {
        Real r;
        api->div(r.v, a.v, b.v, MPFR_RNDN);
        return r;
    }
    friend bool operator==(const Real &a, const Real &b) {
        Real r = a - b;
        return api->zero_p(r.v) != 0;
    }
    friend Real sqrt(const Real &a) {
        Real r;
        api->sqrt(r.v, a.v, MPFR_RNDN);
        return r;
    }
    friend Real sin(const Real &a) {
        Real r;
        api->sin(r.v, a.v, MPFR_RNDN);
        return r;
    }
    friend Real cos(const Real &a) {
        Real r;
        api->cos(r.v, a.v, MPFR_RNDN);
        return r;
    }
    friend Real atan2(const Real &y, const Real &x) {
        Real r;
        api->atan2(r.v, y.v, x.v, MPFR_RNDN);
        return r;
    }
    friend bool operator<(const Real &a, const Real &b) {
        return api->compare(a.v, b.v) < 0;
    }
    friend bool operator>=(const Real &a, const Real &b) {
        return api->compare(a.v, b.v) >= 0;
    }
    double value() const { return api->get_d(v, MPFR_RNDN); }
    mpfr_ptr data() { return v; }
    mpfr_srcptr data() const { return v; }

  private:
    mpfr_t v;
};
inline Real pi() {
    Real r;
    api->const_pi(r.data(), MPFR_RNDN);
    return r;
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
