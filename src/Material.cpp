/**
 * Module for setting the material properties of Tungsten (W).
 * The material properties are based on the recommendations of: P. Tolias, "Analytical expressions for thermophysical properties of solid and liquid tungsten relevant for fusion applications", Nuclear Materials and Energy 13, 42-57 (2017), https://doi.org/10.1016/j.nme.2017.08.002.
 */

#include "Material.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <cmath>
#include <cstdio>

constexpr double unphysical_value_T = 1e4;

namespace {
// EUROFER97 table as implemented in MEMENTO material_prop_eurofer_mod.f90.
constexpr std::array<double,9> temperatures{293.15,323.15,373.15,473.15,573.15,673.15,773.15,873.15,973.15};
constexpr std::array<double,8> conductivity{28.08,28.86,29.78,30.38,30.01,29.47,29.58,31.12};
constexpr std::array<double,8> heatCapacity{439,462,490,523,546,584,660,800};
constexpr std::array<double,9> density{7744,7750,7740,7723,7691,7657,7625,7592,7559};

double interpolate(double t, std::span<const double> values) {
    auto end = temperatures.begin() + values.size();
    auto it = std::lower_bound(temperatures.begin(), end, t);
    if (it == temperatures.begin()) return values.front();
    if (it == end) return values.back();
    const auto i = it - temperatures.begin();
    return std::lerp(values[i-1], values[i], (t-temperatures[i-1])/(*it-temperatures[i-1]));
}
}

Material Material::eurofer() {
    Material m;
    m.kind = Kind::Eurofer;
    return m;
}

Material Material::constant(double conductivity, double density, double heat_capacity) {
    if (!(conductivity > 0 && density > 0 && heat_capacity > 0))
        throw std::invalid_argument("material properties must be positive");
    Material m;
    m.kind = Kind::Constant;
    m.k = conductivity;
    m.rho = density;
    m.cp = heat_capacity;
    return m;
}

double Material::meanCapacity(double initial, double final) const {
    if (kind == Kind::Constant) return rho * cp;
    if (initial == final) return getRho(initial) * getCp(initial);
    const auto [lo, hi] = std::minmax(initial, final);
    constexpr std::array<double,4> tungstenBreaks{300.,3080.,3695.,10000.};
    const std::span<const double> breaks = kind == Kind::Eurofer
        ? std::span<const double>(temperatures) : std::span<const double>(tungstenBreaks);
    // Three-point Gauss integration on each smooth interval. Exact for the
    // product of two linear EUROFER properties and stable for small changes.
    auto capacity = [this](double t) { return getRho(t) * getCp(t); };
    double integral = 0, left = lo;
    auto integrate = [&](double right) {
        double mid = left + 0.5*(right-left);
        double offset = 0.3872983346207417*(right-left);
        integral += (right-left)*(5*capacity(mid-offset)+8*capacity(mid)+5*capacity(mid+offset))/18.;
        left = right;
    };
    for (double t : breaks) if (left < t && t < hi) integrate(t);
    integrate(hi);
    return integral / (hi-lo);
}

/**
 * Retrieve the thermal conductivity of W at given temperature.
 *
 * T : Temperature at which thermal conductivity is evaluated.
 */
double Material::getK(double T) const {
    if (kind == Kind::Constant) return k;
    if (kind == Kind::Eurofer) return interpolate(T, conductivity);
    T = std::max(300.0, std::min(T, unphysical_value_T));
    double Tm = 3695.0;
    if (299 <= T && T <= Tm) {
        return 149.441 + (3.866e6) / (T * T) - (45.466e-3) * T + (13.193e-6) * (T * T) - (1.484e-9) * T * T * T;
    } else if (T >= Tm) {
        double deltaT = T - Tm;
        return 66.6212 + 0.02086 * deltaT - (3.7585e-6) * (deltaT * deltaT);
    }
    else {
        std::fprintf(stderr, "Warning: Temperature %.2f K is below valid range for getK(). Returning 0.0.\n", T); // Debug info
        return 0.0;
    }
}

/**
 * Retrieve the mass density of W at given temperature.
 *
 * T : Temperature at which mass density is evaluated.
 */
double Material::getRho(double T) const {
    if (kind == Kind::Constant) return rho;
    if (kind == Kind::Eurofer) return interpolate(T, density);
    T = std::max(300.0, std::min(T, unphysical_value_T));
    const double conv = 1000.0;
    const double T0 = 293.15;
    const double Tm = 3695.0;
    double dT = (T0 <= T && T <= Tm) ? T - T0 : T - Tm;

    if (T0 <= T && T <= Tm) {
        return conv * (19.25 - (2.66207e-4) * dT - (3.0595e-9) * (dT * dT) - (9.5185e-12) * dT * dT * dT);
    } else if (T >= Tm) {
        return conv * (16.267 - (7.679e-4) * dT - (8.091e-8) * (dT * dT));
    }
    else {
        std::fprintf(stderr, "Warning: Temperature %.2f K is below valid range for getRho(). Returning 0.0.\n", T); // Debug info
        return 0.0;
    }
}

/**
 * Retrieve the heat capacity of W at given temperature.
 *
 * T : Temperature at which heat capacity is evaluated.
 */
double Material::getCp(double T) const {
    if (kind == Kind::Constant) return cp;
    if (kind == Kind::Eurofer) return interpolate(T, heatCapacity);
    T = std::max(300.0, std::min(T, unphysical_value_T));
    const double conv = 1000.0 / 183.84;

    if (299 <= T && T <= 3080.0) {
        return conv * (21.868372 + (8.068661e-3) * T - (3.756196e-6) * (T * T) + (1.075862e-9) * T * T * T + (1.406637e4) / (T * T));
    } else if (3080.0 <= T && T <= 3695.0) {
        return conv * (2.022 + (1.315e-2) * T);
    } else if (T >= 3695.0) {
        return conv * 51.3;
    }
    else {
        std::fprintf(stderr, "Warning: Temperature %.2f K is below valid range for getCp(). Returning 0.0.\n", T); // Debug info
        return 0.0;
    }

}

void Material::getProperties(const std::vector<double>& t, std::vector<double>& k_values,
                             std::vector<double>& densities, std::vector<double>& heat_capacities) const {
    k_values.resize(t.size());
    densities.resize(t.size());
    heat_capacities.resize(t.size());
    for (size_t i=0; i<t.size(); ++i) {
        k_values[i] = getK(t[i]);
        densities[i] = getRho(t[i]);
        heat_capacities[i] = getCp(t[i]);
    }
}
