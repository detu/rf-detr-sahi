// MNN engine: CUDA, Vulkan or CPU backend.

#include "runner.hpp"

#include <algorithm>
#include <iostream>
#include <map>

#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>
#include <MNN/Tensor.hpp>

namespace {

const char* forward_name(int t) {
    switch (t) {
        case MNN_FORWARD_CPU:
        case MNN_FORWARD_CPU_EXTENSION: return "CPU";
        case MNN_FORWARD_CUDA: return "CUDA";
        case MNN_FORWARD_VULKAN: return "Vulkan";
        default: return "other";
    }
}

std::string shape_str(const std::vector<int>& s) {
    std::string r;
    for (int v : s) r += (r.empty() ? "" : ",") + std::to_string(v);
    return "[" + r + "]";
}

class MnnRunner : public Runner {
public:
    std::shared_ptr<MNN::Interpreter> net;
    MNN::Session* session = nullptr;
    MNN::Tensor* in = nullptr;
    MNN::Tensor* out_boxes = nullptr;
    MNN::Tensor* out_logits = nullptr;
    std::unique_ptr<MNN::Tensor> host_in, host_boxes, host_logits;
    EngineConfig cfg;
    std::string in_name, boxes_name, logits_name;
    int in_w = 0, in_h = 0;

    ~MnnRunner() override {
        if (net && session) net->releaseSession(session);
    }

    // Pick the boxes and class-logits outputs: names given on the command line,
    // else LibreYOLO's / RF-DETR's names (dets, labels), else of two outputs the
    // one ending in 4 values is the boxes.
    bool pick_outputs(std::string& error) {
        const auto& outs = net->getSessionOutputAll(session);
        auto has = [&](const std::string& n) { return outs.count(n) > 0; };
        if (!cfg.boxes_name.empty() && !has(cfg.boxes_name)) {
            error = "output '" + cfg.boxes_name + "' not found";
            return false;
        }
        if (!cfg.logits_name.empty() && !has(cfg.logits_name)) {
            error = "output '" + cfg.logits_name + "' not found";
            return false;
        }
        boxes_name = cfg.boxes_name;
        logits_name = cfg.logits_name;
        if (boxes_name.empty() && logits_name.empty() && has("dets") && has("labels")) {
            boxes_name = "dets";
            logits_name = "labels";
        }
        if (boxes_name.empty() || logits_name.empty()) {
            std::vector<std::string> others;
            for (const auto& kv : outs)
                if (kv.first != boxes_name && kv.first != logits_name) others.push_back(kv.first);
            if (!boxes_name.empty() || !logits_name.empty()) {
                if (others.size() != 1) {
                    error = "cannot tell which output is the other one; pass both --out-boxes and --out-logits";
                    return false;
                }
                (boxes_name.empty() ? boxes_name : logits_name) = others[0];
            } else {
                if (others.size() != 2) {
                    std::string names;
                    for (const auto& kv : outs) names += (names.empty() ? "" : ", ") + kv.first;
                    error = "the model has " + std::to_string(outs.size()) + " outputs (" + names +
                            "); expected two, boxes (batch, queries, 4) and class logits (batch, queries, "
                            "classes). Pass their names with --out-boxes and --out-logits.";
                    return false;
                }
                const bool b0 = !outs.at(others[0])->shape().empty() && outs.at(others[0])->shape().back() == 4;
                const bool b1 = !outs.at(others[1])->shape().empty() && outs.at(others[1])->shape().back() == 4;
                if (b0 == b1) {
                    error = "cannot tell the boxes output from the class logits (" + others[0] + " " +
                            shape_str(outs.at(others[0])->shape()) + ", " + others[1] + " " +
                            shape_str(outs.at(others[1])->shape()) + "); pass --out-boxes and --out-logits";
                    return false;
                }
                boxes_name = b0 ? others[0] : others[1];
                logits_name = b0 ? others[1] : others[0];
            }
        }
        return true;
    }

    // Shape the session for `batch` regions; false if the model can't take it.
    bool resize(int batch, std::string& error) {
        net->resizeTensor(in, {batch, 3, in_h, in_w});
        net->resizeSession(session);
        out_boxes = net->getSessionOutput(session, boxes_name.c_str());
        out_logits = net->getSessionOutput(session, logits_name.c_str());
        if (!out_boxes || !out_logits) {
            error = "outputs not found after resizing";
            return false;
        }
        const std::vector<int> b = out_boxes->shape(), l = out_logits->shape();
        if (b.size() != 3 || l.size() != 3 || b[0] != batch || l[0] != batch || b[2] != 4 || l[1] != b[1] ||
            l[2] < 1)
            return false;
        host_in.reset(new MNN::Tensor(in, MNN::Tensor::CAFFE));
        host_boxes.reset(new MNN::Tensor(out_boxes, MNN::Tensor::CAFFE));
        host_logits.reset(new MNN::Tensor(out_logits, MNN::Tensor::CAFFE));
        return true;
    }

    float* input() override { return host_in->host<float>(); }

    bool run(std::string& error) override {
        if (!in->copyFromHostTensor(host_in.get())) {
            error = "copy to the backend failed";
            return false;
        }
        const MNN::ErrorCode rc = net->runSession(session);
        if (rc != MNN::NO_ERROR) {
            error = "runSession failed (MNN error " + std::to_string(static_cast<int>(rc)) + ")";
            return false;
        }
        if (!out_boxes->copyToHostTensor(host_boxes.get()) || !out_logits->copyToHostTensor(host_logits.get())) {
            error = "copy from the backend failed";
            return false;
        }
        return true;
    }

    const float* boxes() const override { return host_boxes->host<float>(); }
    const float* logits() const override { return host_logits->host<float>(); }
};

}  // namespace

const char* engine_name() { return "MNN"; }

std::vector<std::string> available_backends() {
    std::vector<std::string> b;
#if RFDETR_WITH_CUDA
    b.push_back("cuda");
#endif
#if RFDETR_WITH_VULKAN
    b.push_back("vulkan");
#endif
    b.push_back("cpu");
    return b;
}

std::unique_ptr<Runner> create_runner(const EngineConfig& cfg, RunnerInfo& info, std::string& error) {
    std::unique_ptr<MnnRunner> m(new MnnRunner);
    m->cfg = cfg;
    m->net.reset(MNN::Interpreter::createFromFile(cfg.model_path.c_str()), MNN::Interpreter::destroy);
    if (!m->net) {
        error = "MNN cannot load " + cfg.model_path;
        return nullptr;
    }
    m->net->setSessionMode(MNN::Interpreter::Session_Release);

    // Backend: the requested one, or the first compiled GPU backend for "auto"
    std::vector<std::string> order;
    if (cfg.backend == "auto") order = available_backends();
    else order = {cfg.backend};
    for (const std::string& b : order) {
        MNN::ScheduleConfig sc;
        sc.type = b == "cuda" ? MNN_FORWARD_CUDA : b == "vulkan" ? MNN_FORWARD_VULKAN : MNN_FORWARD_CPU;
        sc.backupType = MNN_FORWARD_CPU;  // ops a GPU backend lacks run on the CPU
        if (sc.type == MNN_FORWARD_CPU) sc.numThread = std::max(1, cfg.threads);
        MNN::BackendConfig bc;
        bc.precision = cfg.precision == "high" ? MNN::BackendConfig::Precision_High
                     : cfg.precision == "low" ? MNN::BackendConfig::Precision_Low
                                              : MNN::BackendConfig::Precision_Normal;
        sc.backendConfig = &bc;
        MNN::Session* s = m->net->createSession(sc);
        if (!s) continue;
        int used[4] = {MNN_FORWARD_CPU, MNN_FORWARD_CPU, MNN_FORWARD_CPU, MNN_FORWARD_CPU};
        m->net->getSessionInfo(s, MNN::Interpreter::BACKENDS, used);
        if (used[0] == MNN_FORWARD_CPU_EXTENSION) used[0] = MNN_FORWARD_CPU;  // x86/ARM CPU backend
        if (used[0] != sc.type) {
            // MNN fell back to the CPU: the backend isn't available on this machine
            if (cfg.backend != "auto") {
                std::cerr << "Warning: " << b << " backend not available here; MNN uses "
                          << forward_name(used[0]) << "\n";
            } else if (sc.type != MNN_FORWARD_CPU) {
                m->net->releaseSession(s);
                continue;
            }
        }
        m->session = s;
        info.backend = forward_name(used[0]);
        if (used[0] == MNN_FORWARD_CPU) info.backend += " (" + std::to_string(std::max(1, cfg.threads)) + " threads)";
        break;
    }
    if (!m->session) {
        error = "MNN could not create a session";
        return nullptr;
    }

    // One image input
    const auto& ins = m->net->getSessionInputAll(m->session);
    if (cfg.in_name.empty() && ins.size() != 1) {
        error = "the model has " + std::to_string(ins.size()) + " inputs; pass the image input's name with --in";
        return nullptr;
    }
    m->in_name = cfg.in_name.empty() ? ins.begin()->first : cfg.in_name;
    m->in = m->net->getSessionInput(m->session, m->in_name.c_str());
    if (!m->in) {
        error = "input '" + cfg.in_name + "' not found";
        return nullptr;
    }
    // Input size: given, else the model's own (RF-DETR exports have a fixed one)
    const std::vector<int> ishape = m->in->shape();
    m->in_w = cfg.in_w > 0 ? cfg.in_w : (ishape.size() == 4 ? ishape[3] : 0);
    m->in_h = cfg.in_h > 0 ? cfg.in_h : (ishape.size() == 4 ? ishape[2] : 0);
    if (m->in_w < 14 || m->in_h < 14) {
        error = "the model's input " + shape_str(ishape) + " has no fixed size; pass it with --size";
        return nullptr;
    }
    if (!m->pick_outputs(error)) return nullptr;

    // Batch: try the requested size; models exported without a dynamic batch stay at their own
    std::string err;
    const int model_batch = ishape.size() == 4 && ishape[0] > 0 ? ishape[0] : 1;
    info.batch = cfg.fixed_batch ? model_batch : std::max(1, cfg.batch);
    bool ok = m->resize(info.batch, err);
    if (!ok && err.empty() && info.batch != model_batch) {
        info.batch = model_batch;
        ok = m->resize(info.batch, err);
    }
    if (!ok) {
        if (err.empty()) {
            const std::vector<int> b = m->out_boxes ? m->out_boxes->shape() : std::vector<int>{};
            const std::vector<int> l = m->out_logits ? m->out_logits->shape() : std::vector<int>{};
            err = "outputs have shapes " + m->boxes_name + " " + shape_str(b) + " and " + m->logits_name + " " +
                  shape_str(l) + "; expected [batch, queries, 4] and [batch, queries, classes]";
        }
        error = err;
        return nullptr;
    }
    info.in_name = m->in_name;
    info.boxes_name = m->boxes_name;
    info.logits_name = m->logits_name;
    info.in_w = m->in_w;
    info.in_h = m->in_h;
    info.queries = m->out_boxes->shape()[1];
    info.classes = m->out_logits->shape()[2];
    return m;
}
