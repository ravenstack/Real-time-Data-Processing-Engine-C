#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <chrono>
#include <limits>

namespace fraud_engine {

// Raw transaction data
struct Transaction {
    std::string id;
    double amount{0.0};
    int64_t timestamp{0};
    std::vector<double> features;  // V1-V28 + Amount + Time (30 features)

    Transaction() = default;
    Transaction(const std::string& id, double amount, int64_t timestamp)
        : id(id), amount(amount), timestamp(timestamp), features(30, 0.0) {}
};

// Feature vector (normalized)
struct FeatureVector {
    std::vector<double> values;  // 30 normalized features
    int64_t transaction_id{0};

    explicit FeatureVector(size_t n_features = 30)
        : values(n_features, 0.0) {}
};

// Model prediction output
struct FraudScore {
    std::string transaction_id;
    double fraud_probability{0.0};  // 0.0 - 1.0
    std::string model_name;
    std::string model_version;
    double latency_ms{0.0};
    bool is_fraud{false};  // Based on threshold (default 0.5)
    std::string decision;  // "NORMAL", "FRAUD", "REVIEW"

    FraudScore() = default;
    explicit FraudScore(const std::string& txn_id)
        : transaction_id(txn_id) {}
};

// Model metadata
struct ModelMetadata {
    std::string name;
    std::string version;
    std::string algorithm;
    std::string training_date;
    std::string file_path;
    std::string file_format;  // "onnx" or "json"

    // Performance metrics
    double auc_roc{0.0};
    double auc_pr{0.0};
    double f1_score{0.0};
    double precision{0.0};
    double recall{0.0};
    double inference_time_ms{0.0};

    // Model info
    size_t n_features{30};
    size_t file_size_bytes{0};
};

// Feature scaler parameters (StandardScaler or RobustScaler)
struct ScalerParams {
    std::string scaler_type;  // "standard" or "robust"
    std::vector<double> means;
    std::vector<double> stds;
    std::vector<double> mins;     // For robust scaler
    std::vector<double> maxs;     // For robust scaler
    std::vector<double> iqr;      // For robust scaler

    ScalerParams() = default;
    ScalerParams(size_t n_features)
        : means(n_features, 0.0),
          stds(n_features, 1.0),
          mins(n_features, 0.0),
          maxs(n_features, 1.0),
          iqr(n_features, 1.0) {}
};

}  // namespace fraud_engine
