#pragma once

#include <QString>
#include <gaussian_surface/simulator_settings.h>

namespace gaussian_surface::ui {

// An empty string means the settings can be used. Checks that need the input
// surface or control points are performed when the application builds Simulator.
QString validationError(const FormSettings& settings);

} // namespace gaussian_surface::ui
