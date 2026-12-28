// polyembed <model.pte> <side> <views>: float32 NCHW views on stdin, 256 float32 each on stdout.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

namespace {
constexpr size_t kDim = 256;

int fail(const char* what) {
    std::fprintf(stderr, "error: %s\n", what);
    return 1;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace executorch::extension;
    if (argc != 4) return fail("usage: polyembed <model.pte> <side> <views>");
    const int side = std::atoi(argv[2]), views = std::atoi(argv[3]);
    if (side < 1 || side > 1024 || views < 1 || views > 8) return fail("bad side or view count");

    Module module(argv[1]);
    std::vector<float> x(size_t(3) * side * side);
    for (int v = 0; v < views; ++v) {
        if (std::fread(x.data(), sizeof(float), x.size(), stdin) != x.size()) return fail("short input");
        auto out = module.forward(from_blob(x.data(), {1, 3, side, side}));
        if (!out.ok()) return fail("the embedder did not run");
        if (out->empty() || !out->at(0).isTensor()) return fail("the embedder returned no tensor");
        const auto z = out->at(0).toTensor();
        if (size_t(z.numel()) != kDim) return fail("the embedding has the wrong size");
        const float* p = z.const_data_ptr<float>();
        for (size_t i = 0; i < kDim; ++i)
            if (!std::isfinite(p[i])) return fail("the embedding is not finite");
        if (std::fwrite(p, sizeof(float), kDim, stdout) != kDim) return fail("cannot write");
    }
    return 0;
}
