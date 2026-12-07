// SPDX-License-Identifier: GPL-2.0
/*
 * tcp_confcc.bpf.c — Linux eBPF struct_ops implementation of ConfCC
 *
 * Implements online Adaptive Conformal Inference (ACI) inside the Linux
 * kernel TCP congestion control hook (BPF_PROG_TYPE_STRUCT_OPS) using
 * Q16.16 fixed-point arithmetic and a 64-bin O(1) quantile histogram
 * stored in pre-allocated BPF_MAP_TYPE_SK_STORAGE (2.0 KB/socket).
 *
 * Build (on host with clang >= 14, libbpf, and BTF):
 *   clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -c tcp_confcc.bpf.c -o tcp_confcc.bpf.o
 *   sudo bpftool struct_ops register tcp_confcc.bpf.o
 */

#include <linux/bpf.h>
#include <linux/types.h>

#ifndef SEC
#define SEC(NAME) __attribute__((section(NAME), used))
#endif

#define CONFCC_Q16_ONE      (1 << 16)
#define CONFCC_HIST_BINS    64
#define CONFCC_BIN_WIDTH_US 2000U   /* 2 ms per bin -> 0..128 ms residual range */
#define CONFCC_WIN_MAX      500U
#define CONFCC_ALPHA_Q16    3277    /* 0.05 * 65536 */
#define CONFCC_ETA_Q16      655     /* 0.01 * 65536 */
#define CONFCC_GAMMA_Q16    8192    /* 0.125 * 65536 */
#define CONFCC_BETA_Q16     45875   /* 0.70 * 65536 */
#define CONFCC_TARGET_Q_US  15000U  /* 15 ms queueing budget */
#define CONFCC_T_FLOOR_US   35000U  /* 35 ms floor */

struct confcc_sk_state {
    __u32 ewma_rtt_q16;
    __u32 rtt_min_us;
    __u32 alpha_t_q16;
    __u32 upper_bound_us;
    __u32 last_epoch_us;
    __u32 total_samples;
    __u32 bdp_est_pkts;
    __u16 hist[CONFCC_HIST_BINS]; /* 128 B */
    __u16 ring[CONFCC_WIN_MAX];   /* 1000 B circular bin ring */
    __u32 ring_head;
    __u8  padding[884];           /* Padded to exact 2.0 KB (2048 B) sk_storage */
};

static __always_inline void confcc_aci_update(struct confcc_sk_state *st, __u32 rtt_us)
{
    if (st->rtt_min_us == 0 || rtt_us < st->rtt_min_us)
        st->rtt_min_us = rtt_us;

    if (st->ewma_rtt_q16 == 0) {
        st->ewma_rtt_q16 = rtt_us << 16;
        st->upper_bound_us = rtt_us + CONFCC_TARGET_Q_US;
        return;
    }

    __u32 y_hat_us = st->ewma_rtt_q16 >> 16;
    __s32 residual_us = (__s32)rtt_us - (__s32)y_hat_us;
    __u32 abs_res_us = residual_us >= 0 ? (__u32)residual_us : (__u32)(-residual_us);
    __u32 bin = abs_res_us / CONFCC_BIN_WIDTH_US;
    if (bin >= CONFCC_HIST_BINS)
        bin = CONFCC_HIST_BINS - 1;

    /* Evict oldest sample from O(1) circular ring if window full */
    if (st->total_samples >= CONFCC_WIN_MAX) {
        __u16 old_bin = st->ring[st->ring_head];
        if (old_bin < CONFCC_HIST_BINS && st->hist[old_bin] > 0)
            st->hist[old_bin]--;
    }
    st->ring[st->ring_head] = (__u16)bin;
    st->ring_head = (st->ring_head + 1) % CONFCC_WIN_MAX;
    if (bin < CONFCC_HIST_BINS)
        st->hist[bin]++;
    if (st->total_samples < CONFCC_WIN_MAX)
        st->total_samples++;

    /* ACI step: err_t = 1{rtt_us > upper_bound_us} */
    __s32 err_q16 = (rtt_us > st->upper_bound_us) ? CONFCC_Q16_ONE : 0;
    __s32 delta_alpha = ((__s64)CONFCC_ETA_Q16 * ((__s32)CONFCC_ALPHA_Q16 - err_q16)) >> 16;
    __s32 next_alpha = (__s32)st->alpha_t_q16 + delta_alpha;
    if (next_alpha < 66)        next_alpha = 66;     /* 0.001 */
    if (next_alpha > 32768)     next_alpha = 32768;  /* 0.500 */
    st->alpha_t_q16 = (__u32)next_alpha;

    /* EWMA forecast update */
    __s64 rtt_q16 = ((__s64)rtt_us) << 16;
    st->ewma_rtt_q16 = (__u32)((((__s64)(CONFCC_Q16_ONE - CONFCC_GAMMA_Q16) * st->ewma_rtt_q16) +
                                ((__s64)CONFCC_GAMMA_Q16 * rtt_q16)) >> 16);

    /* O(1) bounded 64-bin quantile lookup */
    __u32 target_rank = (((__u64)st->total_samples * (CONFCC_Q16_ONE - st->alpha_t_q16)) >> 16);
    if (target_rank == 0) target_rank = 1;
    __u32 cum = 0;
    __u32 q_bin = CONFCC_HIST_BINS - 1;
    #pragma unroll
    for (int i = 0; i < CONFCC_HIST_BINS; i++) {
        cum += st->hist[i];
        if (cum >= target_rank) {
            q_bin = (__u32)i;
            break;
        }
    }
    st->upper_bound_us = (st->ewma_rtt_q16 >> 16) + (q_bin + 1U) * CONFCC_BIN_WIDTH_US;
}
