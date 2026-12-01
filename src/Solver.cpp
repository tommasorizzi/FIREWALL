/**
 * Module for solving the 1D nonlinear heat equation for a given triangle.
 */

#include "Solver.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <iostream>

/**
 * Constructor.
 */
Solver::Solver(const Material& material, const std::vector<double>& x) : mat(material) { build_two_region_grid(x); }

Solver::Solver(const Material& armour, const std::vector<double>& depths, Layer spec)
    : layer(spec), mat(armour) { build_two_region_grid(depths); }

double Solver::interfaceResistance(double left_T, double right_T) const {
    double substrate_distance = h_face[first_substrate-1] - armour_distance;
    return armour_distance / mat.getK(left_T) + substrate_distance / layer->substrate.getK(right_T);
}

Solver::InterfaceState Solver::interfaceState(const std::vector<double>& t) const {
    if (!layer || first_substrate == 0 || first_substrate == dx_cell.size()) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan};
    }
    double left = t.at(first_substrate-1), right = t.at(first_substrate);
    double flux = (left-right) / interfaceResistance(left, right);
    return {left - flux*armour_distance/mat.getK(left), flux};
}

/**
 * Build the vectors of inter-node distances and cell volumes.
 *
 * depths:  In depth grid.
 * h_face:  Vector containing inter-node distances.
 * dx_cell: Vector containing the volumes around each node.
 */
void Solver::build_two_region_grid(const std::vector<double>& depths) {
    size_t N = depths.size();
    if (layer) {
        if (N < 2) throw std::invalid_argument("layer grid requires two or more temperature points");
        const double back = layer->back_face.value_or(depths.back());
        if (!(depths.front() >= 0 && depths.back() <= back && std::isfinite(back)) ||
            (!layer->back_face && depths.front() != 0) ||
            !(layer->thickness >= 0 && layer->thickness <= back))
            throw std::invalid_argument("grid and tungsten thickness must lie inside the slab");
        for (size_t i = 1; i < N; ++i)
            if (!std::isfinite(depths[i]) || !(depths[i] > depths[i-1]))
                throw std::invalid_argument("layer grid must be finite and strictly increasing");
        first_substrate = layer->thickness == 0 ? 0 :
            std::upper_bound(depths.begin(), depths.end(), layer->thickness) - depths.begin();
        if (layer->thickness > 0 && layer->thickness < back &&
            (first_substrate == 0 || first_substrate == N))
            throw std::invalid_argument("temperature points must bracket the material bond");
        if (first_substrate > 0 && first_substrate < N)
            armour_distance = layer->thickness - depths[first_substrate-1];
    }
    if (N > 1) {
        h_face.resize(N - 1);
        for (size_t f = 0; f < N - 1; ++f) {
            h_face[f] = depths[f + 1] - depths[f];
        }
    } else {
        h_face.clear();
    }

    dx_cell.resize(N);
    for (size_t i = 0; i < N; ++i) {
        if (N == 1) {
            dx_cell[i] = 0.0;
        } else {
            if (i == 0) {
                dx_cell[i] = 0.5 * h_face[0];
            } else if (i == N - 1) {
                dx_cell[i] = 0.5 * h_face[N - 2];
            } else {
                dx_cell[i] = 0.5 * (h_face[i - 1] + h_face[i]);
            }
        }
    }
    if (layer && layer->back_face) {
        dx_cell.front() += depths.front();
        dx_cell.back() += *layer->back_face - depths.back();
    }
}

/**
 * Assembles the source term.
 *
 * dE_dx:       Matrix containing the energy deposition profiles for each
 * incident macroparticle. weights:     Vector containing the weight (number of
 * physical particles) for each incident macroparticle. active_mask: Vector
 * containing the time intervals over which a macroparticle deposits energy.
 * N_x:         Number of nodes in the in depth grid. N_p:         Number of
 * macroparticles. src:         Source term.
 */
void Solver::compute_source(const std::vector<double>& dE_dx, const std::span<double>& weights, const std::vector<double>& active_mask, double coeff, std::vector<double>& src) const {
    size_t width = active_mask.size();

    // Parallelize over spatial grid
    const int n_nodes = static_cast<int>(src.size());
    const int n_width = static_cast<int>(width);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_nodes; ++i) {
        double s = 0.0;
        
        // Hoist the row offset calculation out of the inner loop
        size_t row_offset = i * width; 

        #pragma omp simd reduction(+:s)
        for (int j = 0; j < n_width; ++j) {
            s += dE_dx[row_offset + j] * weights[j] * active_mask[j];
        }
        src[i] = coeff * s;
    }
}

/**
 * Assembles the tridiagonal heat system.
 *
 * T_guess:      Guess of the solution in the fixed point iteration.
 * Tn:           Actual temperature profile.
 * rho_cp_nodes: Vector containing the values of rho*c_p.
 * src:          Source term.
 * dt:           Time step.
 * h_face:       Vector containing inter-node distances.
 * dx_cell:      Vector containing the volumes around each node.
 * a:            Vector containing the a_i values.
 * b:            Vector containing the b_i values.
 * c:            Vector containing the c_i values.
 * d:            Vector containing the d_i values.
 */
void Solver::assemble_tridiag(const std::vector<double>& T_guess, const std::vector<double>& Tn, const std::vector<double>& rho_cp_nodes,
                              const std::vector<double>& src, double dt,
                              std::vector<double>& a, std::vector<double>& b, std::vector<double>& c, std::vector<double>& d, EndTemperatures ends) const {
    size_t N = T_guess.size();
    a.assign(N, 0.0);
    b.assign(N, 0.0);
    c.assign(N, 0.0);
    d.assign(N, 0.0);

    // Get k at nodes
    std::vector<double> k_nodes;
    if (!layer) {
        k_nodes.resize(N);
        for (size_t i = 0; i < N; ++i) k_nodes[i] = mat.getK(T_guess[i]);
    }

    std::vector<double> k_face;
    if (N > 1) {
        k_face.resize(N - 1);
        for (size_t f = 0; f < N - 1; ++f) {
            if (layer) {
                if (f+1 == first_substrate) {
                    k_face[f] = h_face[f] / interfaceResistance(T_guess[f], T_guess[f+1]);
                } else {
                    const Material& m = f < first_substrate ? mat : layer->substrate;
                    k_face[f] = m.getK(0.5*(T_guess[f]+T_guess[f+1]));
                }
                continue;
            }
            double kL = k_nodes[f];
            double kR = k_nodes[f + 1];
            if (kL > 0.0 && kR > 0.0) {
                k_face[f] = 2.0 * kL * kR / (kL + kR);
            } else {
                k_face[f] = 0.5 * (kL + kR);
            }
        }
    }

    for (size_t i = 0; i < N; ++i) {
        double b_i = rho_cp_nodes[i];

        if (i > 0) {
            double hL = h_face[i - 1];
            double dx_i = dx_cell[i];
            double val = dt * (k_face[i - 1] / (dx_i * hL));
            a[i] = -val;
            b_i += val;
        } else {
            a[i] = 0.0;
        }

        if (i < N - 1) {
            double hR = h_face[i];
            double dx_i = dx_cell[i];
            double val = dt * (k_face[i] / (dx_i * hR));
            c[i] = -val;
            b_i += val;
        } else {
            c[i] = 0.0;
        }

        b[i] = b_i;
        d[i] = rho_cp_nodes[i] * Tn[i] + dt * src[i];
    }

    if (layer) {
        // With zero external flux the endpoint half-volumes retain storage and source.
        if (ends) {
            auto fixTemperature = [&](size_t i, double distance, double temperature, double& neighbour) {
                if (distance == 0) {
                    b[i] = 1;
                    neighbour = 0;
                    d[i] = temperature;
                } else {
                    const Material& m = i < first_substrate ? mat : layer->substrate;
                    const double k = m.getK(0.5*(temperature+T_guess[i]));
                    const double coupling = dt*k/(dx_cell[i]*distance);
                    b[i] += coupling;
                    d[i] += coupling*temperature;
                }
            };
            fixTemperature(0, dx_cell.front()-0.5*h_face.front(), ends->first, c.front());
            fixTemperature(N-1, dx_cell.back()-0.5*h_face.back(), ends->second, a.back());
        }
        return;
    }
    // Legacy homogeneous boundary rows.
    if (N >= 2) {
        b[0] = 1.0;
        c[0] = -1.0;
        a[0] = 0.0;
        d[0] = 0.0;
        b[N - 1] = 1.0;
        a[N - 1] = -1.0;
        c[N - 1] = 0.0;
        d[N - 1] = 0.0;
    } else {
        b[0] = 1.0;
        a[0] = 0.0;
        c[0] = 0.0;
        d[0] = Tn[0];
    }
}

/**
 * Solves the tridiagonal system using the Thomas algorithm.
 *
 * a: Vector containing the a_i values.
 * b: Vector containing the b_i values.
 * c: Vector containing the c_i values.
 * d: Vector containing the d_i values.
 */
std::vector<double> Solver::thomas_solve(const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& c,
                                         const std::vector<double>& d) const {
    size_t N = b.size();
    std::vector<double> cp(N);
    std::vector<double> dp(N);
    std::vector<double> x(N);

    double denom = b[0];
    if (std::abs(denom) < 1e-30) denom = 1e-30;

    cp[0] = c[0] / denom;
    dp[0] = d[0] / denom;

    for (size_t i = 1; i < N; ++i) {
        denom = b[i] - a[i] * cp[i - 1];
        if (std::abs(denom) < 1e-30) denom = 1e-30;
        if (i < N - 1) {
            cp[i] = c[i] / denom;
        }
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }

    x[N - 1] = dp[N - 1];
    for (int i = N - 2; i >= 0; --i) {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    return x;
}

/**
 * Perform an implicit step of the solver.
 *
 * Tn:      Actual temperature profile.
 * src:     Time dependent source term.
 * dt:      Time step.
 * h_face:  Vector containing inter-node distances.
 * dx_cell: Vector containing the volumes around each node.
 */
std::vector<double> Solver::implicit_step(const std::vector<double>& Tn, const std::vector<double>& src, double dt, EndTemperatures ends) const {
    size_t N = Tn.size();
    if (N != dx_cell.size() || src.size() != N || !(dt > 0))
        throw std::invalid_argument("invalid temperature/source size or timestep");
    if (ends && !layer) throw std::invalid_argument("fixed temperatures require the layered solver");
    std::vector<double> T_guess = Tn;  // Copy
    std::vector<double> T_new;

    std::vector<double> rho_cp_nodes(N);

    std::vector<double> a, b, c, d;

    int max_iter = 50;
    double tol = 1e-11;

    int m; double maxdiff;
    for (m = 0; m < max_iter; ++m) {
        for (size_t i = 0; i < N; ++i) {
            if (layer) {
                const Material& m = i < first_substrate ? mat : layer->substrate;
                rho_cp_nodes[i] = m.meanCapacity(Tn[i], T_guess[i]);
            } else {
                rho_cp_nodes[i] = mat.getRho(T_guess[i]) * mat.getCp(T_guess[i]);
            }
        }

        assemble_tridiag(T_guess, Tn, rho_cp_nodes, src, dt, a, b, c, d, ends);
        T_new = thomas_solve(a, b, c, d);

        maxdiff = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double diff = std::abs(T_new[i] - T_guess[i]);
            if (diff > maxdiff) maxdiff = diff;
        }

        T_guess = T_new;
        // The attainable absolute change scales with temperature. At high loads
        // a few floating-point spacings can exceed the nominal tolerance.
        const double roundoff = layer ? 32 * std::numeric_limits<double>::epsilon()
            * *std::max_element(T_guess.begin(), T_guess.end()) : 0.;
        if (maxdiff < tol + roundoff) break;
    }

    if (layer && (!std::all_of(T_guess.begin(), T_guess.end(), [](double t){return std::isfinite(t);}) || m == max_iter))
        throw std::runtime_error("layered heat step failed to converge; max change (nanokelvin) " + std::to_string(maxdiff*1.e9) + ", peak K " + std::to_string(*std::max_element(T_guess.begin(),T_guess.end())));
    if (m == max_iter) {
        std::cerr << "Warning: implicit_step did not converge in " << max_iter << " iterations. maxdiff=" << maxdiff << std::endl;
    }

    return T_guess;
}

/**
 * Solve 1D nonlinear heat equation.
 *
 * dE_dx:      Matrix containing the energy deposition profiles for each
 * incident macroparticle. weights:    Vector containing the weight (number of
 * physical particles) for each incident macroparticle. coll_times: Vector
 * containing the time of impact of each macroparticle. depths: In depth grid on
 * which the Temperature profile is evaluated. params:     Parameters used for
 * the simulation. out_T:      Matrix containing the temperature profile for
 * every time step. out_times: Vector containing the times at which the
 * temperature profile is evaluated. out_Nx:     Number of nodes in the in depth
 * grid. out_Nt:     Number of time points at which the temperature profile is
 * evaluated.
 */
void Solver::solve(const std::vector<double>& dE_dx, const std::span<double>& weights, const std::span<double>& coll_times,
                   const SimulationParams& params, double coeff, const std::vector<double>& times, std::vector<std::vector<double>>& out_T) const {

    std::vector<double> active_mask(coll_times.size(), 0);
    std::vector<double> src(out_T[0].size(), 0.0);

    
    for (size_t i = 1; i < times.size(); ++i) {
        
        // Active mask
        for (size_t j = 0; j < coll_times.size(); ++j) {
            if (layer) {
                double overlap = std::min(times[i], coll_times[j]+params.t_dep)
                               - std::max(times[i-1], coll_times[j]);
                active_mask[j] = std::max(0., overlap)/(times[i]-times[i-1]);
            } else {
                active_mask[j] = (coll_times[j] <= times[i]) && (times[i] <= coll_times[j]+params.t_dep);
            }
        }
        
        compute_source(dE_dx, weights, active_mask, coeff, src);
        
        out_T[i] = implicit_step(out_T[i-1], src, times[i] - times[i-1]);  
    }
}
