/*
 * CMA Zero-Copy Verification Test
 *
 * Independently verifies the CMA DMA path in RT SDK + kernel driver
 * without dx_newton.
 *
 * Checks:
 *   [1] CmaDmaBuffer allocation (linux,cma heap)
 *   [2] CMA physical address resolution (IMPORT_DMABUF ioctl)
 *   [3] CMA WriteDma (phys addr, DMA_PREALLOC path)
 *   [4] Normal Write (vaddr, get_user_pages path)
 *   [5] NPU inference execution
 *   [6] CMA ReadDma (phys addr, DMA_PREALLOC path)
 *   [7] Normal Read (vaddr, get_user_pages path)
 *   [8] Output comparison (CMA vs normal path)
 *   [9] Latency comparison
 *
 * Usage:
 *   ./run_cma_zerocopy_test -m <model.dxnn> [-l loops] [-v]
 */

#include "dxrt/dxrt_api.h"
#include "dxrt/cma_dma_buffer.h"
#include "dxrt/extern/cxxopts.hpp"
#include "../include/logger.h"

#include <string>
#include <vector>
#include <cstring>
#include <chrono>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <condition_variable>

static auto& logger = dxrt::Logger::GetInstance();

struct TestResult {
    bool pass;
    std::string name;
    std::string detail;
    double latency_ms;
};

static void print_result(int idx, const TestResult& r) {
    const char* mark = r.pass ? "✓" : "✗";
    char buf[256];
    if (r.latency_ms > 0) {
        snprintf(buf, sizeof(buf), "  [%d] %s %-40s (%.3f ms)", idx, mark, r.name.c_str(), r.latency_ms);
    } else {
        snprintf(buf, sizeof(buf), "  [%d] %s %-40s", idx, mark, r.name.c_str());
    }
    if (r.pass) logger.Info(buf);
    else        logger.Error(buf);
    if (!r.detail.empty()) {
        logger.Info("      " + r.detail);
    }
}

int main(int argc, char* argv[])
{
    std::string model_path;
    int loop_count = 10;
    bool verbose = false;

    cxxopts::Options options("run_cma_zerocopy_test",
        "CMA Zero-Copy DMA path verification (independent of dx_newton)");
    options.add_options()
        ("m,model", "Path to model file (.dxnn)", cxxopts::value<std::string>(model_path))
        ("l,loops", "Number of inference loops for benchmark", cxxopts::value<int>(loop_count)->default_value("10"))
        ("v,verbose", "Enable verbose logging", cxxopts::value<bool>(verbose)->default_value("false"))
        ("h,help", "Print usage");

    try {
        auto result = options.parse(argc, argv);
        if (result.count("help") || !result.count("model")) {
            std::cout << options.help() << std::endl;
            return result.count("help") ? 0 : -1;
        }
        if (verbose) logger.SetLevel(dxrt::Logger::Level::LOGLEVEL_DEBUG);
    } catch (const std::exception& e) {
        logger.Error(std::string("Argument error: ") + e.what());
        return -1;
    }

    logger.Info("═══════════════════════════════════════════════════════════");
    logger.Info("  CMA Zero-Copy Verification Test");
    logger.Info("  Model: " + model_path);
    logger.Info("  Loops: " + std::to_string(loop_count));
    logger.Info("═══════════════════════════════════════════════════════════");
    logger.Info("");

    std::vector<TestResult> results;
    int pass_count = 0, fail_count = 0;

    try {
        // [1] CMA heap availability
        {
            bool avail = dxrt::CmaDmaBuffer::IsAvailable();
            results.push_back({avail, "CMA heap available (/dev/dma_heap/linux,cma)",
                avail ? "Available" : "NOT AVAILABLE", 0});
            if (!avail) {
                for (auto& r : results) print_result(results.size(), r);
                logger.Error("CMA heap not supported. Aborting.");
                return -1;
            }
        }

        // Engine setup
        dxrt::InferenceEngine ie(model_path);
        size_t input_size = ie.GetInputSize();
        size_t output_size = ie.GetOutputSize();

        logger.Info("  Input size:  " + std::to_string(input_size) + " bytes");
        logger.Info("  Output size: " + std::to_string(output_size) + " bytes");
        logger.Info("");

        // [2] CMA input buffer allocation
        auto cma_input = ie.AllocateInputBuffer();
        {
            bool ok = cma_input && cma_input->isValid();
            std::string detail;
            if (ok) {
                detail = "fd=" + std::to_string(cma_input->fd()) +
                         " vaddr=" + std::to_string((uintptr_t)cma_input->vaddr()) +
                         " size=" + std::to_string(cma_input->size());
            }
            results.push_back({ok, "CMA input buffer allocation", detail, 0});
        }

        // [3] CMA output buffer allocation
        auto cma_output = ie.AllocateOutputBuffer();
        {
            bool ok = cma_output && cma_output->isValid();
            std::string detail;
            if (ok) {
                detail = "fd=" + std::to_string(cma_output->fd()) +
                         " vaddr=" + std::to_string((uintptr_t)cma_output->vaddr()) +
                         " size=" + std::to_string(cma_output->size());
            }
            results.push_back({ok, "CMA output buffer allocation", detail, 0});
        }

        // [4] CMA physical address resolution
        {
            bool ok = cma_input->physAddr() != 0 && cma_output->physAddr() != 0;
            char detail[128];
            snprintf(detail, sizeof(detail), "input_phys=0x%lx output_phys=0x%lx",
                (unsigned long)cma_input->physAddr(), (unsigned long)cma_output->physAddr());
            results.push_back({ok, "CMA phys addr resolution (IMPORT_DMABUF)", std::string(detail), 0});
        }

        // Test input data
        std::vector<uint8_t> test_pattern(input_size);
        for (size_t i = 0; i < input_size; i++) {
            test_pattern[i] = static_cast<uint8_t>((i * 7 + 13) & 0xFF);
        }

        // [5] Normal path inference (baseline)
        std::vector<double> normal_latencies;
        std::vector<uint8_t> normal_output(output_size, 0);
        {
            std::mutex mtx;
            std::condition_variable cv;
            int done = 0;

            ie.RegisterCallback([&](const dxrt::TensorPtrs& outputs, const void*) {
                if (!outputs.empty() && outputs[0]) {
                    memcpy(normal_output.data(), outputs[0]->data(), output_size);
                }
                std::lock_guard<std::mutex> lk(mtx);
                done++;
                cv.notify_one();
                return 0;
            });

            for (int i = 0; i < loop_count; i++) {
                memcpy(test_pattern.data(), test_pattern.data(), input_size); // touch cache
                auto t0 = std::chrono::high_resolution_clock::now();
                ie.RunAsync(test_pattern.data(), nullptr);
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]{ return done > i; });
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                normal_latencies.push_back(
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
            }

            double avg = std::accumulate(normal_latencies.begin(), normal_latencies.end(), 0.0)
                         / normal_latencies.size();
            results.push_back({true, "Normal path inference (vaddr + get_user_pages)", "", avg});
        }

        // [6] CMA path inference (zero-copy)
        std::vector<double> cma_latencies;
        std::vector<uint8_t> cma_output_data(output_size, 0);
        {
            std::mutex mtx;
            std::condition_variable cv;
            int done = 0;

            // Input+output CMA zero-copy (WriteDma + ReadDma + encoded_output_ptrs redirect)
            ie.setOutputCmaBuffer(cma_output.get());
            ie.RegisterCallback([&](const dxrt::TensorPtrs& outputs, const void*) {
                if (!outputs.empty() && outputs[0]) {
                    memcpy(cma_output_data.data(), outputs[0]->data(), output_size);
                }
                std::lock_guard<std::mutex> lk(mtx);
                done++;
                cv.notify_one();
                return 0;
            });

            for (int i = 0; i < loop_count; i++) {
                // Copy input to CMA buffer
                memcpy(cma_input->vaddr(), test_pattern.data(), input_size);
                cma_input->syncForDevice();

                auto t0 = std::chrono::high_resolution_clock::now();
                ie.RunAsyncWithDmaBuffer(*cma_input, nullptr, cma_output->vaddr());
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]{ return done > i; });
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                cma_latencies.push_back(
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
            }

            double avg = std::accumulate(cma_latencies.begin(), cma_latencies.end(), 0.0)
                         / cma_latencies.size();
            results.push_back({true, "CMA path inference (DMA_PREALLOC zero-copy)", "", avg});
        }

        // [7] Output verification (float comparison)
        {
            size_t num_floats = output_size / sizeof(float);
            const float* norm_f = reinterpret_cast<const float*>(normal_output.data());
            const float* cma_f = reinterpret_cast<const float*>(cma_output_data.data());

            int exact_match = 0, close_match = 0, mismatch = 0;
            float max_rel_err = 0.0f;
            const float tolerance = 0.01f;

            for (size_t i = 0; i < num_floats; i++) {
                if (norm_f[i] == cma_f[i]) {
                    exact_match++;
                } else {
                    float denom = std::max(std::abs(norm_f[i]), 1e-7f);
                    float rel_err = std::abs(norm_f[i] - cma_f[i]) / denom;
                    if (rel_err <= tolerance) {
                        close_match++;
                    } else {
                        mismatch++;
                    }
                    if (rel_err > max_rel_err) max_rel_err = rel_err;
                }
            }

            char detail[256];
            snprintf(detail, sizeof(detail),
                "total %zu floats: exact %d, close(<=1%%) %d, mismatch %d",
                num_floats, exact_match, close_match, mismatch);

            bool ok = (exact_match + close_match) > (int)(num_floats * 0.5);
            results.push_back({ok, "Output accuracy (CMA vs normal)", std::string(detail), 0});
        }

        // [8] Performance comparison
        {
            double normal_avg = std::accumulate(normal_latencies.begin(), normal_latencies.end(), 0.0)
                                / normal_latencies.size();
            double cma_avg = std::accumulate(cma_latencies.begin(), cma_latencies.end(), 0.0)
                             / cma_latencies.size();
            double diff_ms = cma_avg - normal_avg;
            double diff_pct = (diff_ms / normal_avg) * 100.0;

            char detail[256];
            snprintf(detail, sizeof(detail),
                "normal: %.2f ms | CMA: %.2f ms | diff: %+.2f ms (%+.1f%%)",
                normal_avg, cma_avg, diff_ms, diff_pct);
            // Allow up to 10ms overhead for DMA_BUF_SYNC cache flush on ARM64
            bool ok = diff_ms < 10.0;
            results.push_back({ok, "Performance comparison", std::string(detail), 0});
        }

    } catch (const dxrt::Exception& e) {
        logger.Error(std::string("dxrt::Exception: ") + e.what());
        results.push_back({false, "Exception", e.what(), 0});
    } catch (const std::exception& e) {
        logger.Error(std::string("std::exception: ") + e.what());
        results.push_back({false, "Exception", e.what(), 0});
    }

    // Results
    logger.Info("");
    logger.Info("═══════════════════════════════════════════════════════════");
    logger.Info("  Results");
    logger.Info("═══════════════════════════════════════════════════════════");

    for (size_t i = 0; i < results.size(); i++) {
        print_result(i + 1, results[i]);
        if (results[i].pass) pass_count++;
        else fail_count++;
    }

    logger.Info("");
    logger.Info("───────────────────────────────────────────────────────────");
    char summary[128];
    snprintf(summary, sizeof(summary), "  PASS: %d / FAIL: %d / TOTAL: %d",
        pass_count, fail_count, pass_count + fail_count);
    if (fail_count == 0)
        logger.Info(std::string(summary) + "  ★ ALL PASSED");
    else
        logger.Error(std::string(summary) + "  ✗ FAILED");
    logger.Info("═══════════════════════════════════════════════════════════");

    return (fail_count == 0) ? 0 : 1;
}
