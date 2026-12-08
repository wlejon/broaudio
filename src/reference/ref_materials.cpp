// Handbook elastic constants for the impact reference (include/broaudio/reference/impact.h).
//
// Moduli and densities are typical room-temperature values. Loss factors are
// mid-range figures of the spread published for each material (Cremer, Heckl
// & Petersson, "Structure-Borne Sound", table of loss factors). yieldPa is
// the limiting (peak) contact pressure of Thornton's elastic-plastic contact:
// about 2.8 x the yield stress for metals, and for brittle materials a few
// times the compressive strength, which local confinement under a contact
// raises. Glass and rubber are given none: glass cracks rather than flows,
// and rubber stays elastic.

#include "broaudio/reference/impact.h"

#include <array>

namespace broaudio::reference {

namespace {

struct Entry {
    const char* name;
    const char* alias;
    double youngPa, poisson, density, lossFactor, yieldPa;
};

constexpr std::array<Entry, 9> kMaterials{{
    {"granite", "stone", 50e9, 0.25, 2650, 0.004, 0.5e9},
    {"concrete", "", 30e9, 0.20, 2400, 0.006, 0.12e9},
    {"steel", "sheet_metal", 200e9, 0.29, 7850, 0.0003, 0.8e9},
    {"glass", "", 72e9, 0.22, 2500, 0.001, 0.0},
    {"oak", "wood", 12e9, 0.35, 700, 0.01, 0.03e9},
    {"aluminium", "aluminum", 70e9, 0.33, 2700, 0.0001, 0.75e9},
    {"brick", "", 15e9, 0.20, 1900, 0.015, 0.06e9},
    {"marble", "", 55e9, 0.27, 2700, 0.003, 0.3e9},
    {"rubber", "", 0.01e9, 0.48, 1100, 0.1, 0.0},
}};

} // namespace

bool namedMaterial(const std::string& name, Material& out) {
    for (const Entry& e : kMaterials) {
        if (name == e.name || (e.alias[0] != '\0' && name == e.alias)) {
            out.name = e.name;
            out.youngPa = e.youngPa;
            out.poisson = e.poisson;
            out.density = e.density;
            out.lossFactor = e.lossFactor;
            out.yieldPa = e.yieldPa;
            return true;
        }
    }
    return false;
}

std::vector<std::string> materialNames() {
    std::vector<std::string> names;
    for (const Entry& e : kMaterials) names.emplace_back(e.name);
    return names;
}

} // namespace broaudio::reference
