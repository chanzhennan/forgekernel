// fk-cuda-cflags: -arch=sm_120
// sm120_copy -- the student's kernel, CUDA C++ (one file, its own torch binding).
// 
// Value-returning: return the output tensor.
// 
// Shapes (one kernel serves all):
//     small: {"n": 128}
// Inputs:
//     x: float32 [n]
// Outputs:
//     y: float32 [n]
// 
// Judged against the task's judge (eval/leaderboard/problem.json, "reference").

#include <torch/extension.h>

torch::Tensor run(torch::Tensor x) {
    TORCH_CHECK(false, "write the kernel");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
