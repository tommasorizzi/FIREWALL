#ifndef INCLUDE_MATERIAL_H_
#define INCLUDE_MATERIAL_H_

#include <vector>

class Material {
   public:
    Material() = default;  // Tungsten
    static Material eurofer();
    static Material constant(double conductivity, double density, double heat_capacity);

    double getK(double temperature) const;    // W/(m K)
    double getRho(double temperature) const;  // kg/m^3
    double getCp(double temperature) const;   // J/(kg K)
    void getProperties(const std::vector<double>& temperatures, std::vector<double>& k,
                       std::vector<double>& rho, std::vector<double>& cp) const;
    // Secant slope of volumetric sensible enthalpy, J/(m^3 K).
    double meanCapacity(double initial, double final) const;

   private:
    enum class Kind { Tungsten, Eurofer, Constant };
    Kind kind = Kind::Tungsten;
    double k = 0, rho = 0, cp = 0;
};
#endif
