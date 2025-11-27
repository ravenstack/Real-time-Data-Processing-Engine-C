#pragma once
#include <chrono>
#include <cstdint>
#include <string>

namespace realtime_engine {

struct SensorData {
    std::uint64_t timestamp_us;
    double temperature_celsius;     // Graus Celsius
    std::string sensor_id;

    SensorData() = default;

    SensorData(std::uint64_t ts, double temp, std::string id)
        : timestamp_us(ts)
        , temperature_celsius(temp)
        , sensor_id(std::move(id))  // Move para performance
    {}
};

}
