"""CUDA Viterbi path search for the single mono sequence produced by pYIN."""
import numpy as np


def viterbi(prob, transition, *, p_init, transition_min_prob=None):
    import cupy as cp

    states, steps = prob.shape[-2:]
    if prob.size != states * steps or not 1 <= states <= 1024:
        raise ValueError(f"unsupported pYIN lattice: {prob.shape}")
    eps = np.finfo(prob.dtype).tiny
    # Pack incoming nonzero transitions, with adjacent destinations contiguous.
    threshold = 0.0 if transition_min_prob is None else float(transition_min_prob)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"invalid transition_min_prob: {threshold}")
    eligible = transition.T >= threshold if threshold else transition.T > 0
    dest, source = np.nonzero(eligible)
    counts = np.bincount(dest, minlength=states)
    if np.any(counts == 0):
        raise ValueError("transition threshold leaves a state without predecessors")
    slot = np.arange(len(dest)) - np.repeat(np.cumsum(counts) - counts, counts)
    sources = np.zeros((counts.max(), states), dtype=np.int32)
    weights = np.full(sources.shape, -np.inf)
    sources[slot, dest] = source
    weights[slot, dest] = np.log(transition[source, dest] + eps)
    observations = cp.ascontiguousarray(cp.log(cp.asarray(prob).reshape(states, steps).T + eps), dtype=cp.float64)
    initial = cp.asarray(np.log(p_init + eps), dtype=cp.float64)
    back = cp.empty((steps, states), dtype=cp.uint16)
    path = cp.empty(steps, dtype=cp.uint16)
    kernel = cp.RawKernel(r"""
    extern "C" __global__ void best_path(const double *obs, const double *init,
            const int *src, const double *weight, unsigned short *back,
            unsigned short *path, int states, int steps, int width, double log_zero) {
        extern __shared__ double prev[];
        __shared__ int peak;
        int j = threadIdx.x;
        prev[j] = obs[j] + init[j];
        __syncthreads();
        for (int t = 1; t < steps; ++t) {
            if (j == 0) {
                int k = 0;
                for (int i = 1; i < states; ++i) if (prev[i] > prev[k]) k = i;
                peak = k;
            }
            __syncthreads();
            int winner = peak;
            double best = prev[peak] + log_zero;
            for (int s = 0; s < width; ++s) {
                int pos = s * states + j;
                int i = src[pos];
                double v = prev[i] + weight[pos];
                if (v > best || (v == best && i < winner)) { winner = i; best = v; }
            }
            __syncthreads();
            prev[j] = best + obs[t * states + j];
            back[t * states + j] = winner;
            __syncthreads();
        }
        if (j == 0) {
            int k = 0;
            for (int i = 1; i < states; ++i) if (prev[i] > prev[k]) k = i;
            for (int t = steps - 1; t >= 0; --t) {
                path[t] = k;
                if (t) k = back[t * states + k];
            }
        }
    }
    """, "best_path")
    kernel((1,), (states,), (observations, initial, cp.asarray(sources), cp.asarray(weights),
           back, path, np.int32(states), np.int32(steps), np.int32(len(sources)), np.float64(-np.inf if threshold else np.log(eps))),
           shared_mem=states * 8)
    return path.get().reshape((*prob.shape[:-2], steps))
