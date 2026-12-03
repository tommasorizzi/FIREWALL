#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "Solver.h"

// Input columns are the depth-bin centre (m) and common volumetric power (W/m3).
int main(int argc, char** argv) {
    if (argc != 4) return 1;
    const double armour = std::stod(argv[2]), dx = 2.e-6, dt = 1.e-7;
    std::ifstream in(argv[1]);
    std::vector<double> bins;
    double centre, power;
    while (in >> centre >> power) {
        if (std::abs(centre - (bins.size() + 0.5) * dx) > 1.e-12 || power < 0.) return 2;
        bins.push_back(power);
    }
    if (bins.size() != 12000) return 3;
    std::vector<double> x(bins.size() + 1), q(x.size()), t(x.size(), 300.);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = i * dx;
        q[i] = 0.5 * (bins[i ? i - 1 : 0] + bins[std::min(i, bins.size() - 1)]);
    }
    Solver solver({}, x, {armour});
    double previous = 300.;
    for (int step = 1; step <= 10000; ++step) {
        t = solver.implicit_step(t, q, dt);
        auto hottest = std::max_element(t.begin(), t.begin() + solver.firstSubstrate());
        if (*hottest >= 3695. || step == 10000) {
            std::ofstream out(argv[3]);
            out << std::setprecision(17);
            for (size_t i = 0; i < x.size(); ++i) out << x[i] << " " << t[i] << "\n";
            std::cout << std::setprecision(17) << step << " " << step * dt << " " << previous << " "
                      << *hottest << " " << x[hottest - t.begin()] << " " << t.front() << "\n";
            return out ? 0 : 4;
        }
        previous = *hottest;
    }
    return 5;
}
