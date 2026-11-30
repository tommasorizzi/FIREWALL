#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Solver.h"

using Vec = std::vector<double>;
namespace fs = std::filesystem;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Vec uniformGrid(double length, int intervals) {
    Vec x(intervals + 1);
    for (int i = 0; i <= intervals; ++i) x[i] = length * i / intervals;
    return x;
}

double width(const Vec& x, size_t i) {
    return 0.5 * (x[std::min(i + 1, x.size() - 1)] - x[i == 0 ? 0 : i - 1]);
}

void steady(std::ostream& out) {
    const Vec x{0., 0.0004, 0.0017, 0.0029, 0.006, 0.012, 0.0184};
    const Material w = Material::constant(150, 19000, 140), e = Material::constant(30, 7700, 550);
    out << "bond_m,depth_m,computed_K,analytic_K,q_W_m2,q_exact,T_bond_K\n";
    // Off-centre positions, a midpoint, a bond exactly on a node, and pure limits.
    for (double bond : {0.002, 0.0023, 0.0028, x[2], 0., x.back()}) {
        Solver column(w, x, {bond, e});
        Vec t(x.size(), 573.), q(x.size());
        for (int n = 0; n < 16; ++n) t = column.implicit_step(t, q, 100., std::pair{629., 573.});
        double exact_flux = 56. / (bond / 150. + (x.back() - bond) / 30.);
        auto state = column.interfaceState(t);
        for (size_t i = 0; i < x.size(); ++i) {
            double analytic =
                629. - exact_flux * (std::min(x[i], bond) / 150. + std::max(0., x[i] - bond) / 30.);
            check(std::abs(t[i] - analytic) < 1.e-8, "steady nodal profile");
            out << bond << ',' << x[i] << ',' << t[i] << ',' << analytic << ',' << state.flux << ','
                << exact_flux << ',' << state.temperature << '\n';
        }
        if (bond > 0 && bond < x.back()) {
            check(std::abs(state.flux / exact_flux - 1.) < 1.e-9, "steady bond flux");
            check(std::abs(state.temperature - (629. - exact_flux * bond / 150.)) < 1.e-8,
                  "steady bond temperature");
        } else {
            check(std::isnan(state.flux), "pure-material limit has no bond");
        }
    }
    // Fixed wall temperatures lie outside the extreme points on a cell-centred grid.
    Vec centres{.0002, .0017, .0029, .006, .012, .0175};
    Solver centred(w, centres, {.002, e, .0184});
    Vec t(centres.size(), 573.), source(centres.size());
    for (int n = 0; n < 16; ++n) t = centred.implicit_step(t, source, 100., std::pair{629., 573.});
    check(std::abs(centred.interfaceState(t).flux / 1.e5 - 1.) < 1.e-9, "cell-centred end faces");
}

// Independent enthalpy audit: composite Simpson quadrature of rho*cp,
// subdivided at table knots; uses no solver storage or secant-capacity method.
double enthalpyChange(const Material& m, double initial, double final) {
    if (final < initial) return -enthalpyChange(m, final, initial);
    double value = 0., left = initial;
    auto integrate = [&](double right) {
        double h = (right - left) / 8.;
        for (int j = 0; j <= 8; ++j) {
            double t = left + j * h;
            value += h / 3. * (j == 0 || j == 8 ? 1 : j % 2 ? 4 : 2) * m.getRho(t) * m.getCp(t);
        }
        left = right;
    };
    for (double knot : {293.15, 323.15, 373.15, 473.15, 573.15, 673.15, 773.15, 873.15, 973.15})
        if (knot > left && knot < final) integrate(knot);
    integrate(final);
    return value;
}

void conservation(std::ostream& out) {
    const Material w, e = Material::eurofer();
    check(e.getK(100.) == 28.08 && e.getRho(1100.) == 7559 && e.getCp(900.) == 800, "table endpoint holds");
    check(std::abs(e.getCp(623.15) - 565.) < 1.e-10 && e.getK(573.15) == 30.01,
          "table units and interpolation");
    double worst = 0., worst_layer = 0.;
    const Vec x = uniformGrid(.00256, 80);
    const double bond = .0005, dt = 2.e-6, applied = 60000., initial = 565.;
    Solver column(w, x, {bond, e});
    out << "case,time_s,applied_J_m2,stored_W_J_m2,stored_E_J_m2,W_source_J_m2,E_source_J_m2,W_to_E_J_m2\n";
    for (int scenario = 0; scenario < 3; ++scenario) {
        Vec t(x.size(), initial), power(x.size()), off(x.size());
        double norm = 0.;
        for (size_t i = 0; i < x.size(); ++i) {
            bool armour = x[i] <= bond;
            bool active = scenario == 2 || (scenario == 0 && armour) || (scenario == 1 && !armour);
            power[i] = active ? std::max(0., 1. - std::abs(x[i] - bond) / .00048) : 0.;
            norm += power[i] * width(x, i);
        }
        for (double& q : power) q *= applied / (100 * dt * norm);
        std::array<double, 2> input{};
        double transfer = 0.;
        for (int n = 1; n <= 400; ++n) {
            const Vec& q = n <= 100 ? power : off;
            t = column.implicit_step(t, q, dt);
            transfer += dt * column.interfaceState(t).flux;
            std::array<double, 2> stored{};
            for (size_t i = 0; i < x.size(); ++i) {
                int j = x[i] > bond;
                stored[j] += width(x, i) * enthalpyChange(j ? e : w, initial, t[i]);
                input[j] += width(x, i) * dt * q[i];
            }
            const double supplied = input[0] + input[1];
            worst = std::max(worst, std::abs(stored[0] + stored[1] - supplied) / applied);
            worst_layer = std::max({worst_layer, std::abs(stored[0] - input[0] + transfer) / applied,
                                    std::abs(stored[1] - input[1] - transfer) / applied});
            out << scenario << ',' << n * dt << ',' << supplied << ',' << stored[0] << ',' << stored[1] << ','
                << input[0] << ',' << input[1] << ',' << transfer << '\n';
        }
        check(std::abs(input[0] + input[1] - applied) < 1.e-6, "prescribed dose");
        if (scenario != 2) check((scenario == 0 ? transfer : -transfer) > 100., "heat must cross the bond");
    }
    check(worst < 1.e-8 && worst_layer < 1.e-8, "conservation residual");
    std::cout << "peak total and layer residuals / 60000 J/m2 = " << worst << ", " << worst_layer << '\n';
}

double interpolate(const Vec& x, const Vec& y, double query) {
    if (query <= x.front()) return y.front();
    if (query >= x.back()) return y.back();
    size_t j = std::lower_bound(x.begin(), x.end(), query) - x.begin();
    return std::lerp(y[j - 1], y[j], (query - x[j - 1]) / (x[j] - x[j - 1]));
}

void comparison(const fs::path& directory, std::ostream& out) {
    Vec depth, power;
    std::ifstream source(directory / "source.tsv");
    double s, q;
    while (source >> s >> q) {
        depth.push_back(s);
        power.push_back(q);
    }
    check(depth.size() == 4, "shared depth source is missing or malformed");
    out << "grid,dy_um,time_s,depth_m,firewall_K,memento_K,fw_bond_K,fw_bond_flux_W_m2,me_bond_K,me_bond_flux_"
           "W_m2\n";
    for (bool aligned : {false, true}) {
        double previous_error = 1e6;
        for (int ny : {64, 128, 256}) {
            double dy = .004096 / ny;
            const double bond = .0005, dt = 1.e-6;
            std::ifstream ref(directory / ("memento_" + std::to_string(ny) + ".tsv"));
            std::string header;
            std::getline(ref, header);
            std::vector<std::array<double, 6>> reference;
            std::array<double, 6> row;
            while (ref >> row[0] >> row[1] >> row[2] >> row[3] >> row[4] >> row[5]) reference.push_back(row);
            Vec x = uniformGrid(.00256, static_cast<int>(std::lround(.00256 / dy)));
            check(reference.size() + 1 == x.size(), "incomplete MEMENTO reference");
            Solver::Layer spec{bond};
            if (aligned) {
                x.clear();
                for (const auto& r : reference) x.push_back(r[0]);
                spec.back_face = .00256;
            }
            Solver column({}, x, spec);
            Vec t(x.size(), 573.15), src(x.size());
            double integral = 0.;
            for (size_t i = 0; i < x.size(); ++i) {
                src[i] = interpolate(depth, power, x[i]);
                integral += (aligned ? dy : width(x, i)) * src[i];
            }
            check(std::abs(integral * 400 * dt - 19200.) < 1.e-6, "common integrated area loading");
            double worst = 0., squared = 0., worst_flux_error = 0.;
            for (int n = 1; n <= 400; ++n) {
                t = column.implicit_step(t, src, dt);
                if (n % 100) continue;
                auto state = column.interfaceState(t);
                // Reconstruct each profile through its physical bond temperature.
                Vec xp = x, tp = t;
                auto idx = column.firstSubstrate();
                xp.insert(xp.begin() + idx, bond);
                tp.insert(tp.begin() + idx, state.temperature);
                size_t col = n / 100 + 1;
                auto right = std::find_if(reference.begin(), reference.end(),
                                          [bond](const auto& r) { return r[0] > bond; });
                const auto& left = *(right - 1);
                double r_w = (bond - left[0]) / Material{}.getK(left[col]);
                double r_e = ((*right)[0] - bond) / Material::eurofer().getK((*right)[col]);
                double qm = (left[col] - (*right)[col]) / (r_w + r_e);
                double ti = left[col] - qm * r_w;
                worst_flux_error = std::max(worst_flux_error, std::abs(state.flux / qm - 1.));
                for (const auto& r : reference) {
                    double tf = interpolate(xp, tp, r[0]), tm = r[col];
                    double delta = tf - tm;
                    worst = std::max(worst, std::abs(delta));
                    squared += delta * delta;
                    out << aligned << ',' << dy * 1.e6 << ',' << n * dt << ',' << r[0] << ',' << tf << ',' << tm
                        << ',' << state.temperature << ',' << state.flux << ',' << ti << ',' << qm << '\n';
                }
            }
            std::cout << (aligned ? "aligned" : "native") << ", dy " << dy * 1.e6 << " um, max / RMS K "
                      << worst << " / " << std::sqrt(squared / (4 * reference.size())) << ", max flux rel "
                      << worst_flux_error << '\n';
            if (!aligned) {
                check(worst < previous_error && worst < .8, "profile refinement or coarse tolerance");
                if (ny == 256)
                    check(worst < .25 && worst_flux_error < .15, "fine native-grid profile or flux tolerance");
                previous_error = worst;
            }
            if (aligned && ny == 256)
                check(worst < .05 && worst_flux_error < .02, "matched-centre profile or flux tolerance");
        }
    }
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("expected test name, fixture directory and output CSV");
    std::ofstream out(argv[3]);
    check(out.good(), "cannot write benchmark output");
    out << std::setprecision(17);
    std::string name = argv[1];
    if (name == "steady")
        steady(out);
    else if (name == "conservation")
        conservation(out);
    else if (name == "memento")
        comparison(argv[2], out);
    else
        throw std::invalid_argument("unknown benchmark");
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
