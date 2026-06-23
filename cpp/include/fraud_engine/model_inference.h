#pragma once

#include "types.h"
#include <vector>
#include <memory>
#include <string>

namespace fraud_engine {

class ModelInference {
public:
    virtual ~ModelInference() = default;

    // Load model from file
    virtual bool load(const std::string& model_path) = 0;

    // Single inference
    virtual double predict(const FeatureVector& features) = 0;

    // Batch inference
    virtual std::vector<double> predict_batch(
        const std::vector<FeatureVector>& features
    ) = 0;

    // Model metadata
    virtual const ModelMetadata& get_metadata() const = 0;

    // Check if model is loaded
    virtual bool is_loaded() const = 0;

    // Model type
    virtual std::string get_type() const = 0;
};

// ONNX-based inference (for LR, SVM)
class ONNXModelInference : public ModelInference {
public:
    ONNXModelInference();
    ~ONNXModelInference();

    bool load(const std::string& model_path) override;
    double predict(const FeatureVector& features) override;
    std::vector<double> predict_batch(
        const std::vector<FeatureVector>& features
    ) override;

    const ModelMetadata& get_metadata() const override { return metadata_; }
    bool is_loaded() const override { return session_ != nullptr; }
    std::string get_type() const override { return "onnx"; }

private:
    void* session_{nullptr};  // Opaque ONNX Runtime session
    ModelMetadata metadata_;
};

// JSON Tree Model Inference (for XGBoost, LightGBM, RandomForest)
class JSONTreeModelInference : public ModelInference {
public:
    JSONTreeModelInference();
    ~JSONTreeModelInference();

    bool load(const std::string& model_path) override;
    double predict(const FeatureVector& features) override;
    std::vector<double> predict_batch(
        const std::vector<FeatureVector>& features
    ) override;

    const ModelMetadata& get_metadata() const override { return metadata_; }
    bool is_loaded() const override { return !trees_.empty(); }
    std::string get_type() const override { return "json_tree"; }

private:
    ModelMetadata metadata_;
    std::vector<void*> trees_;  // Vector of tree nodes

    // Parse JSON and build tree structure
    void* parse_tree_json(const std::string& json_str);

    // Tree traversal for prediction
    double traverse_tree(void* node, const FeatureVector& features) const;
};

// Model factory
class ModelFactory {
public:
    static std::unique_ptr<ModelInference> create_model(
        const std::string& model_type
    );

    static std::unique_ptr<ModelInference> load_model(
        const std::string& model_path,
        const std::string& format
    );
};

}  // namespace fraud_engine
