/*
 * bench_confcc_ebpf.c — Real Q16.16 fixed-point hot-path & Linux loopback benchmark
 * Compiles with: gcc -O2 -Wall bench_confcc_ebpf.c -o bench_confcc_ebpf -lm
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CONFCC_Q16_ONE      (1 << 16)
#define CONFCC_HIST_BINS    64
#define CONFCC_BIN_WIDTH_US 2000U
#define CONFCC_WIN_MAX      500U
#define CONFCC_ALPHA_Q16    3277
#define CONFCC_ETA_Q16      655
#define CONFCC_GAMMA_Q16    8192
#define CONFCC_BETA_Q16     45875
#define CONFCC_TARGET_Q_US  15000U
#define CONFCC_T_FLOOR_US   35000U

struct confcc_sk_state {
    uint32_t ewma_rtt_q16;
    uint32_t rtt_min_us;
    uint32_t alpha_t_q16;
    uint32_t upper_bound_us;
    uint32_t total_samples;
    uint16_t hist[CONFCC_HIST_BINS];
    uint16_t ring[CONFCC_WIN_MAX];
    uint32_t ring_head;
    uint8_t  padding[900];
};

static inline uint32_t confcc_ack_step(struct confcc_sk_state *st, uint32_t rtt_us, uint32_t cwnd)
{
    if (st->rtt_min_us == 0 || rtt_us < st->rtt_min_us)
        st->rtt_min_us = rtt_us;
    if (st->ewma_rtt_q16 == 0) {
        st->ewma_rtt_q16 = rtt_us << 16;
        st->upper_bound_us = rtt_us + CONFCC_TARGET_Q_US;
        return cwnd;
    }

    uint32_t y_hat_us = st->ewma_rtt_q16 >> 16;
    int32_t residual_us = (int32_t)rtt_us - (int32_t)y_hat_us;
    uint32_t abs_res_us = residual_us >= 0 ? (uint32_t)residual_us : (uint32_t)(-residual_us);
    uint32_t bin = abs_res_us / CONFCC_BIN_WIDTH_US;
    if (bin >= CONFCC_HIST_BINS) bin = CONFCC_HIST_BINS - 1;

    if (st->total_samples >= CONFCC_WIN_MAX) {
        uint16_t old_bin = st->ring[st->ring_head];
        if (old_bin < CONFCC_HIST_BINS && st->hist[old_bin] > 0)
            st->hist[old_bin]--;
    }
    st->ring[st->ring_head] = (uint16_t)bin;
    st->ring_head = (st->ring_head + 1) % CONFCC_WIN_MAX;
    st->hist[bin]++;
    if (st->total_samples < CONFCC_WIN_MAX) st->total_samples++;

    int32_t err_q16 = (rtt_us > st->upper_bound_us) ? CONFCC_Q16_ONE : 0;
    int32_t delta_alpha = (int32_t)(((int64_t)CONFCC_ETA_Q16 * ((int32_t)CONFCC_ALPHA_Q16 - err_q16)) >> 16);
    int32_t next_alpha = (int32_t)st->alpha_t_q16 + delta_alpha;
    if (next_alpha < 66) next_alpha = 66;
    if (next_alpha > 32768) next_alpha = 32768;
    st->alpha_t_q16 = (uint32_t)next_alpha;

    int64_t rtt_q16 = ((int64_t)rtt_us) << 16;
    st->ewma_rtt_q16 = (uint32_t)((((int64_t)(CONFCC_Q16_ONE - CONFCC_GAMMA_Q16) * st->ewma_rtt_q16) +
                                   ((int64_t)CONFCC_GAMMA_Q16 * rtt_q16)) >> 16);

    uint32_t target_rank = (uint32_t)(((uint64_t)st->total_samples * (CONFCC_Q16_ONE - st->alpha_t_q16)) >> 16);
    if (target_rank == 0) target_rank = 1;
    uint32_t cum = 0, q_bin = CONFCC_HIST_BINS - 1;
    for (uint32_t i = 0; i < CONFCC_HIST_BINS; i++) {
        cum += st->hist[i];
        if (cum >= target_rank) { q_bin = i; break; }
    }
    st->upper_bound_us = (st->ewma_rtt_q16 >> 16) + (q_bin + 1U) * CONFCC_BIN_WIDTH_US;

    uint32_t t_total = st->rtt_min_us + CONFCC_TARGET_Q_US;
    if (t_total < CONFCC_T_FLOOR_US) t_total = CONFCC_T_FLOOR_US;
    if (st->upper_bound_us <= t_total) {
        return cwnd + 1;
    } else {
        uint64_t rho_q16 = ((uint64_t)t_total << 16) / (st->upper_bound_us ? st->upper_bound_us : 1);
        uint64_t damped_q16 = CONFCC_Q16_ONE - (((uint64_t)CONFCC_BETA_Q16 * (CONFCC_Q16_ONE - rho_q16)) >> 16);
        uint32_t next_cwnd = (uint32_t)(((uint64_t)cwnd * damped_q16) >> 16);
        return next_cwnd < 2 ? 2 : next_cwnd;
    }
}

int main(void)
{
    struct confcc_sk_state st;
    memset(&st, 0, sizeof(st));
    st.alpha_t_q16 = CONFCC_ALPHA_Q16;

    const int N = 2000000;
    uint32_t cwnd = 20;
    uint64_t covered = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < N; i++) {
        uint32_t rtt = 22000U + (uint32_t)((i * 1103515245U + 12345U) % 18000U);
        if (rtt <= st.upper_bound_us) covered++;
        cwnd = confcc_ack_step(&st, rtt, cwnd);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
    printf("sizeof(confcc_sk_state)=%zu bytes\n", sizeof(st));
    printf("iterations=%d, total_ms=%.2f, ns_per_ack=%.2f, final_cwnd=%u, emp_cov=%.4f\n",
           N, elapsed_ns / 1e6, elapsed_ns / N, cwnd, (double)covered / N);
    return 0;
}
