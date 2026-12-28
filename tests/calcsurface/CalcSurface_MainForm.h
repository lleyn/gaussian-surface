#pragma once

// Minimal host contracts for compiling the external calculateGauss example in form_tests.
#include <QObject>
#include <vector>

namespace MathStructures {
struct GeoSurface {
    int nx = 5, ny = 3;
    int countX() const { return nx; }
    int countY() const { return ny; }
    double xMin() const { return 100.; }
    double yMin() const { return 200.; }
    double stepX() const { return 25.; }
    double stepY() const { return 10.; }
    std::vector<double> values = std::vector<double>(static_cast<std::size_t>(nx) * ny, -999.);
    bool writable = true;
    double* buffer() { return writable ? values.data() : nullptr; }
};
}

namespace GeoCalc::Solvers {
class ProgresSender : public QObject {
    Q_OBJECT
public:
    explicit ProgresSender(QObject* parent = nullptr): QObject(parent) {}
signals:
    void progress(bool& abort, const int percent);
    void get_progress(int& progress);
};
}

namespace GeoOperations::CalcSurface {
class OptionGaussData;
struct SourceTableModel {
    struct P2DVW { double x, y, value, weight; };
    std::vector<P2DVW> points;
    const auto& extractDotValues() const { return points; }
};
struct Anizotropy {
    double getRatio() const { return .5; }
    double getAngle() const { return 30.; }
};
struct DataModel {
    SourceTableModel* m_source;
    Anizotropy* m_anizotropy;
    OptionGaussData* data;
    OptionGaussData* optionGauss() { return data; }
    void calculateGauss(MathStructures::GeoSurface&, GeoCalc::Solvers::ProgresSender&);
};
}
