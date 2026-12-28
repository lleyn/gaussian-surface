#pragma once

// Проверяем сценарии независимо. Ошибка одного набора параметров не останавливает перебор.
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace stress {

inline void check(bool valid, const std::string& message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

template <class Error, class Function> void rejects(Function call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Ошибочные данные приняты без исключения");
}

inline void close(double actual, double expected, double absolute, double relative,
                  const std::string& label) {
    const double limit = absolute + relative * std::abs(expected);
    if (std::isfinite(expected) && std::isfinite(actual) && absolute >= 0. && relative >= 0. &&
        std::isfinite(limit) && std::abs(actual - expected) <= limit) {
        return;
    }
    std::ostringstream error;
    error << std::setprecision(std::numeric_limits<double>::max_digits10) << label << " actual=" << actual
          << " expected=" << expected << " tolerance=" << limit;
    throw std::runtime_error(error.str());
}

class Suite {
    bool extended_;
    std::string filter_;
    std::size_t cases_ = 0;
    std::size_t failures_ = 0;

public:
    explicit Suite(bool extended = false, std::string filter = {})
        : extended_(extended), filter_(std::move(filter)) {}

    [[nodiscard]] bool extended() const noexcept { return extended_; }
    [[nodiscard]] std::size_t cases() const noexcept { return cases_; }
    [[nodiscard]] std::size_t failures() const noexcept { return failures_; }

    template <class Function> void run(const std::string& name, Function call) {
        if (name.find(filter_) == std::string::npos) {
            return;
        }
        ++cases_;
        try {
            call();
        } catch (const std::exception& e) {
            ++failures_;
            std::cerr << "FAIL\t" << name << '\t' << e.what() << '\n';
        } catch (...) {
            ++failures_;
            std::cerr << "FAIL\t" << name << "\tНеизвестное исключение\n";
        }
    }

    [[nodiscard]] int finish() const {
        std::cout << "TOTAL cases=" << cases_ << " passed=" << cases_ - failures_ << " failed=" << failures_
                  << '\n';
        if (cases_ == 0) {
            std::cerr << "Нет подходящих сценариев\n";
            return 2;
        }
        return failures_ == 0 ? 0 : 1;
    }
};
} // namespace stress

void test_grfs(stress::Suite& suite);
void test_sgs(stress::Suite& suite);
void test_numerics(stress::Suite& suite);

void test_kriging(stress::Suite& suite);
