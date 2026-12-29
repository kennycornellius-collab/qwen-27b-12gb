// fmt_time DLL_DIR : time of one MUL_MAT per quant format on the CUDA backend, for the matrix shapes of Qwen3.8 27B and 1..6 input columns
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
int main(int, char ** argv) {
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) { printf("no GPU backend\n"); return 1; }
    const ggml_type types[] = {GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_S,GGML_TYPE_Q2_K,GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ3_S,GGML_TYPE_Q3_K,GGML_TYPE_IQ4_XS,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K};
    const int64_t shp[][2] = {{5120,17408},{17408,5120},{5120,12288}};
    const int cols[] = {1,5,6}; const int NW = 6, REP = 25;
    std::mt19937 rng(1);
    printf("type,ne0,ne1,cols,MiB,us,GBps\n");
    for (auto t : types) for (auto & s : shp) {
        ggml_init_params p = {ggml_tensor_overhead()*64, nullptr, true};
        ggml_context * cw = ggml_init(p); std::vector<ggml_tensor *> w;
        for (int i = 0; i < NW; i++) w.push_back(ggml_new_tensor_2d(cw, t, s[0], s[1]));
        ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, s[0], 8);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
        std::vector<float> f(s[0]*s[1]); std::normal_distribution<float> nd(0, 0.02f); 
        for (int64_t i = 0; i < 64*s[0]; i++) f[i] = nd(rng);
        for (int64_t r = 64; r < s[1]; r++) std::copy(f.begin()+(r%64)*s[0], f.begin()+(r%64+1)*s[0], f.begin()+r*s[0]);
        // quantize 64 rows, repeat them
        std::vector<uint8_t> q(ggml_nbytes(w[0])); std::vector<float> im(s[0], 1.0f); size_t rs = ggml_row_size(t, s[0]);
        ggml_quantize_chunk(t, f.data(), q.data(), 0, 64, s[0], im.data());
        for (int64_t r = 64; r < s[1]; r++) std::copy(q.begin()+(r%64)*rs, q.begin()+(r%64+1)*rs, q.begin()+r*rs);
        for (auto * a : w) ggml_backend_tensor_set(a, q.data(), 0, q.size());
        std::vector<float> xs(s[0]*8); for (auto & v : xs) v = nd(rng)*50; ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
        for (int c : cols) {
            ggml_init_params pg = {ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true};
            ggml_context * cg = ggml_init(pg); ggml_cgraph * g = ggml_new_graph(cg);
            // chain through a scale so that the multiplications are neither grouped nor fused
            for (auto * a : w) ggml_build_forward_expand(g, ggml_sqr(cg, ggml_mul_mat(cg, a, ggml_view_2d(cg, x, s[0], c, x->nb[1], 0))));
            ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)); ggml_gallocr_alloc_graph(al, g);
            for (int i = 0; i < 5; i++) ggml_backend_graph_compute(be, g);
            std::vector<double> tm;
            for (int i = 0; i < REP; i++) { int64_t t0 = ggml_time_us(); ggml_backend_graph_compute(be, g); tm.push_back(double(ggml_time_us()-t0)/NW); }
            std::sort(tm.begin(), tm.end()); double us = tm[REP/2];
            printf("%s,%d,%d,%d,%.1f,%.1f,%.0f\n", ggml_type_name(t), (int) s[0], (int) s[1], c, ggml_nbytes(w[0])/1048576.0, us, ggml_nbytes(w[0])/us/1000); fflush(stdout);
            ggml_gallocr_free(al); ggml_free(cg);
        }
        ggml_backend_buffer_free(bw); ggml_free(cw);
    }
}
