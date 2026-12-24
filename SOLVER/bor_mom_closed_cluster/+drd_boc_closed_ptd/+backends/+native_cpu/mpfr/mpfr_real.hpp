#pragma once
#include <mpfr.h>
#include <stdexcept>
#include <string>
#include <windows.h>
namespace drd_mpfr {
class Api {
  public:
    using I = void (*)(mpfr_ptr, mpfr_prec_t);
    using C = void (*)(mpfr_ptr);
    using SD = int (*)(mpfr_ptr, double, mpfr_rnd_t);
    using S = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);
    using B = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, mpfr_rnd_t);
    using U = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);
    using K = int (*)(mpfr_ptr, mpfr_rnd_t);
    using G = double (*)(mpfr_srcptr, mpfr_rnd_t);
    using Z = int (*)(mpfr_srcptr);
    using CMP = int (*)(mpfr_srcptr, mpfr_srcptr);
    using SHIFT = int (*)(mpfr_ptr, mpfr_srcptr, long, mpfr_rnd_t);
    using GETEXP = double (*)(mpfr_exp_t *, mpfr_srcptr, mpfr_rnd_t);
    using CACHE = void (*)(mpfr_free_cache_t);
    using TLS = int (*)();
    explicit Api(const std::string &d) {
      try {
        g = LoadLibraryExA((d + "\\libgmp-10.dll").c_str(), 0, LOAD_WITH_ALTERED_SEARCH_PATH);
        m = LoadLibraryExA((d + "\\libmpfr-6.dll").c_str(), 0, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!g || !m)
            throw std::runtime_error("Could not load MPFR/GMP runtime.");
        init = s<I>("mpfr_init2");
        clear = s<C>("mpfr_clear");
        setd = s<SD>("mpfr_set_d");
        set = s<S>("mpfr_set");
        add = s<B>("mpfr_add");
        sub = s<B>("mpfr_sub");
        mul = s<B>("mpfr_mul");
        div = s<B>("mpfr_div");
        sqrt = s<U>("mpfr_sqrt");
        sin = s<U>("mpfr_sin");
        cos = s<U>("mpfr_cos");
        pi = s<K>("mpfr_const_pi");
        get = s<G>("mpfr_get_d");
        zero = s<Z>("mpfr_zero_p");
        cmp = s<CMP>("mpfr_cmp");
        shift = s<SHIFT>("mpfr_mul_2si");
        getexp = s<GETEXP>("mpfr_get_d_2exp");
        free_cache = s<CACHE>("mpfr_free_cache2");
        if (!s<TLS>("mpfr_buildopt_tls_p")())
            throw std::runtime_error("PTD OpenMP requires a thread-safe MPFR runtime.");
        // Pool threads and their MinGW TLS destructors can outlive this API
        // and the MEX. Pin the DLLs and their imported dependencies until exit.
        pin(g);
        pin(m);
      } catch (...) {
        if (m) FreeLibrary(m);
        if (g) FreeLibrary(g);
        throw;
      }
    }
    ~Api() {
        if (free_cache)
            free_cache(MPFR_FREE_LOCAL_CACHE);
        // Balance per-call loader references; pinned modules stay resident.
        if (m)
            FreeLibrary(m);
        if (g)
            FreeLibrary(g);
    }
    I init{};
    C clear{};
    SD setd{};
    S set{};
    B add{}, sub{}, mul{}, div{};
    U sqrt{}, sin{}, cos{};
    K pi{};
    G get{};
    Z zero{};
    CMP cmp{};
    SHIFT shift{};
    GETEXP getexp{};
    CACHE free_cache{};

  private:
    static void pin(HMODULE module) {
        HMODULE pinned{};
        if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCSTR>(module), &pinned))
            throw std::runtime_error("Could not pin the MPFR/GMP runtime for host lifetime.");
    }
    template <class T> T s(const char *n) {
        auto p = GetProcAddress(m, n);
        if (!p)
            throw std::runtime_error(std::string("Missing MPFR symbol ") + n);
        return reinterpret_cast<T>(p);
    }
    HMODULE g{}, m{};
};
static const Api *a = nullptr;
static mpfr_prec_t b = 256;
inline void context(const Api &x, mpfr_prec_t y) {
    a = &x;
    b = y;
}
class R {
  public:
    R() {
        a->init(v, b);
        a->setd(v, 0, MPFR_RNDN);
    }
    R(double x) {
        a->init(v, b);
        a->setd(v, x, MPFR_RNDN);
    }
    R(const R &o) {
        a->init(v, b);
        a->set(v, o.v, MPFR_RNDN);
    }
    ~R() { a->clear(v); }
    R &operator=(const R &o) {
        if (this != &o)
            a->set(v, o.v, MPFR_RNDN);
        return *this;
    }
    R &operator+=(const R &o) {
        a->add(v, v, o.v, MPFR_RNDN);
        return *this;
    }
    friend R operator+(const R &x, const R &y) {
        R z;
        a->add(z.v, x.v, y.v, MPFR_RNDN);
        return z;
    }
    friend R operator-(const R &x, const R &y) {
        R z;
        a->sub(z.v, x.v, y.v, MPFR_RNDN);
        return z;
    }
    friend R operator-(const R &x) { return R(0) - x; }
    friend R operator*(const R &x, const R &y) {
        R z;
        a->mul(z.v, x.v, y.v, MPFR_RNDN);
        return z;
    }
    friend R operator/(const R &x, const R &y) {
        R z;
        a->div(z.v, x.v, y.v, MPFR_RNDN);
        return z;
    }
    friend bool operator==(const R &x, const R &y) { return a->cmp(x.v, y.v) == 0; }
    friend bool operator!=(const R &x, const R &y) { return a->cmp(x.v, y.v) != 0; }
    friend bool operator<(const R &x, const R &y) { return a->cmp(x.v, y.v) < 0; }
    friend bool operator>(const R &x, const R &y) { return a->cmp(x.v, y.v) > 0; }
    friend bool operator>=(const R &x, const R &y) { return a->cmp(x.v, y.v) >= 0; }
    friend R sqrt(const R &x) {
        R z;
        a->sqrt(z.v, x.v, MPFR_RNDN);
        return z;
    }
    friend R sin(const R &x) {
        R z;
        a->sin(z.v, x.v, MPFR_RNDN);
        return z;
    }
    friend R cos(const R &x) {
        R z;
        a->cos(z.v, x.v, MPFR_RNDN);
        return z;
    }
    double value() const { return a->get(v, MPFR_RNDN); }
    mpfr_ptr data() { return v; }
    mpfr_srcptr data() const { return v; }

  private:
    mpfr_t v;
};
inline R pi() {
    R x;
    a->pi(x.data(), MPFR_RNDN);
    return x;
}
} // namespace drd_mpfr
