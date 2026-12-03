// Inference engine behind the detector: a Runner owns one MNN session with a
// fixed batch size and host input/output buffers (CUDA, Vulkan or CPU,
// mnn_runner.cpp).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct EngineConfig {
    std::string model_path;            // .mnn
    std::string backend = "auto";      // auto or one of available_backends()
    std::string precision = "normal";  // normal, high, low (fp16 where the backend supports it)
    int threads = 4;                   // CPU threads
    int batch = 8;                     // regions per run (if the model accepts a batch dimension)
    bool fixed_batch = false;          // the model has a fixed batch size: don't try another one
    int in_w = 0, in_h = 0;            // network input size (0 = the model's own)
    std::string in_name;               // input (default: the model's only input)
    std::string boxes_name;            // boxes output, (B, queries, 4) (default: detected)
    std::string logits_name;           // class logits output, (B, queries, classes) (default: detected)
};

struct RunnerInfo {
    std::string backend;  // what actually runs, e.g. "CUDA", "CPU (8 threads)"
    std::string in_name, boxes_name, logits_name;
    int batch = 1;
    int in_w = 0, in_h = 0;
    int queries = 0, classes = 0;
};

class Runner {
public:
    virtual ~Runner() = default;
    // Host buffer for batch * 3 * in_h * in_w floats (NCHW)
    virtual float* input() = 0;
    virtual bool run(std::string& error) = 0;
    // Valid after a successful run(): (batch, queries, 4) cx, cy, w, h in 0..1
    virtual const float* boxes() const = 0;
    // Valid after a successful run(): (batch, queries, classes) logits
    virtual const float* logits() const = 0;
};

// Opens the model on the requested backend (falling back as "auto" allows) with
// cfg.batch regions per run, or 1 if the model has a fixed batch of 1.
std::unique_ptr<Runner> create_runner(const EngineConfig& cfg, RunnerInfo& info, std::string& error);

// Backends of the engine in this build, GPU first; always ends with "cpu".
std::vector<std::string> available_backends();

// Name of the inference engine ("MNN").
const char* engine_name();
