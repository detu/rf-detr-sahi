// Regions (SAHI slices, the optional full image) are resized on the CPU
// (OpenMP, one region per thread) straight into the engine's input buffer, run
// in batches, and decoded on the CPU with RF-DETR's NMS-free selection (top-K
// over query x class scores above the threshold; no NMS).

#include "region_detector.hpp"

#include <algorithm>
#include <iostream>
#include <utility>

#include "region_ops.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

std::unique_ptr<RegionDetector> RegionDetector::create(const EngineConfig& cfg, DetectorInfo& info,
                                                       std::string& error) {
    std::unique_ptr<RegionDetector> d(new RegionDetector);
    RunnerInfo ri;
    d->runner_ = create_runner(cfg, ri, error);
    if (!d->runner_) return nullptr;
    info.backend = ri.backend;
    info.in_name = ri.in_name;
    info.boxes_name = ri.boxes_name;
    info.logits_name = ri.logits_name;
    info.batch = ri.batch;
    info.in_w = ri.in_w;
    info.in_h = ri.in_h;
    info.queries = ri.queries;
    info.classes = ri.classes;

    // Test run on a blank input: catches backends that load but can't run the model
    const size_t n_in = static_cast<size_t>(info.batch) * 3 * info.in_w * info.in_h;
    std::fill(d->runner_->input(), d->runner_->input() + n_in, 0.f);
    std::string err;
    if (!d->runner_->run(err)) {
        error = "test run failed: " + err;
        return nullptr;
    }
    d->info_ = info;
    return d;
}

int RegionDetector::detect(const cv::Mat& bgr, const std::vector<Region>& regions, float conf, int max_det,
                           bool coco91, std::vector<std::vector<Detection>>& per_region) {
    per_region.assign(regions.size(), {});
    const int W = info_.in_w, H = info_.in_h, B = info_.batch, Q = info_.queries, C = info_.classes;
    const size_t in_per = static_cast<size_t>(3) * W * H;
    const size_t boxes_per = static_cast<size_t>(Q) * 4, logits_per = static_cast<size_t>(Q) * C;
    const InputNorm norm;
    int failed = 0, runs = 0;
    for (size_t start = 0; start < regions.size(); start += B) {
        // Always a full batch: unused slots keep earlier data and are ignored,
        // so the input shape never changes.
        const int n = static_cast<int>(std::min<size_t>(B, regions.size() - start));
        ++runs;
        float* in = runner_->input();

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            const Region& r = regions[start + i];
            fill_region_input(bgr.data, bgr.step[0], RegionXform{r.x, r.y, r.width, r.height}, W, H, norm,
                              in + i * in_per);
        }

        std::string err;
        if (!runner_->run(err)) {
            std::cerr << "Inference failed on regions " << start << ".." << (start + n - 1) << ": " << err << "\n";
            failed += n;
            continue;
        }

        const float* boxes = runner_->boxes();
        const float* logits = runner_->logits();
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            const Region& r = regions[start + i];
            std::vector<Candidate> cands;
            decode_rfdetr(boxes + i * boxes_per, logits + i * logits_per, Q, C, r.width, r.height, conf, max_det,
                          coco91, cands);
            std::vector<Detection> dets;
            dets.reserve(cands.size());
            for (const Candidate& c : cands) {
                if (c.x2 - c.x1 <= 0.0f || c.y2 - c.y1 <= 0.0f) continue;  // empty after clamping
                dets.push_back({cv::Rect2f(c.x1 + r.x, c.y1 + r.y, c.x2 - c.x1, c.y2 - c.y1), c.score, c.cls});
            }
            // One box per object (set prediction), so no NMS inside the region
            per_region[start + i] = std::move(dets);
        }
    }
    last_ = "batch " + std::to_string(B) + ", " + std::to_string(runs) + " run(s)";
    return failed;
}
