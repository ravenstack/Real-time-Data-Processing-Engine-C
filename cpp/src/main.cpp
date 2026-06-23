#include "../include/fraud_engine/types.h"
#include "../include/fraud_engine/feature_extractor.h"
#include "../include/fraud_engine/model_inference.h"
#include <iostream>
#include <vector>
#include <chrono>

using namespace fraud_engine;

int main(int argc, char* argv[]) {
    std::cout << "\n" << std::string(60, '=') << std::endl;
    std::cout << "🚀 Fraud Detection Engine - Real-time Scoring Server\n";
    std::cout << std::string(60, '=') << std::endl;

    // Initialize scaler parameters (from Python pickle)
    ScalerParams scaler("standard");
    scaler.means.resize(30, 0.0);
    scaler.stds.resize(30, 1.0);

    FeatureExtractor extractor(scaler);
    std::cout << "\n✅ Feature extractor initialized (" << extractor.n_features() << " features)\n";

    // Create sample transaction
    Transaction txn("txn_12345", 150.50, 1609459200);
    for (int i = 0; i < 30; ++i) {
        txn.features[i] = (i - 15.0) / 10.0;  // Sample normalized features
    }

    // Extract features
    auto features = extractor.extract(txn);
    std::cout << "✅ Extracted features for transaction: " << txn.id << "\n";
    std::cout << "   Amount: " << txn.amount << " USD\n";
    std::cout << "   Features: " << features.values.size() << " dimensions\n";

    // Mock model loading (will be implemented with ONNX/JSON)
    std::cout << "\n📦 Loading models...\n";
    std::vector<std::string> model_names = {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "svm"
    };

    for (const auto& name : model_names) {
        std::cout << "   ⏳ " << name << "... (not implemented yet)\n";
    }

    std::cout << "\n💡 Next steps:\n";
    std::cout << "   1. Implement ONNX Runtime integration\n";
    std::cout << "   2. Implement JSON tree model parser\n";
    std::cout << "   3. Add HTTP server (Crow/Beast)\n";
    std::cout << "   4. Add REST API endpoints\n";
    std::cout << "   5. Benchmark performance\n";

    std::cout << "\n📊 Quick Stats:\n";
    std::cout << "   - Feature dimensions: " << extractor.n_features() << "\n";
    std::cout << "   - Transaction ID: " << txn.id << "\n";
    std::cout << "   - Scaler type: " << scaler.scaler_type << "\n";

    std::cout << "\n" << std::string(60, '=') << std::endl;
    std::cout << "✅ Engine initialized successfully!\n";
    std::cout << std::string(60, '=') << "\n\n";

    return 0;
}
