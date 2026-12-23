/* Overlap statistics on whole Poisson random geometric graphs: per-graph sums over all edges.

   overlap space n lam seed0 ngraphs [dev]
     space    torus2 | torus3   unit torus
              sphere2 | sphere3 unit sphere, geodesic distance
              genus2            Bolza surface (genus 2, curvature -1, area 4 pi), geodesic distance
              s2xs1             unit sphere S^2 times a circle of length 2, product distance
     n, lam   mean number of points; expected degree lam = n omega_d r^d / Vol(M) fixes the radius r
     dev      (tori only) append the maximum over all edges of |JL+ - f_d(t)| and |Sorensen - f_d(t)|
   Output, one line per graph, for the seeds seed0, seed0 + 1, ...: seed, number of vertices, number of
   edges, and the sums over edges of (a, b degrees of the endpoints, c number of common neighbours)
     (c/2)(1/a+1/b), (c/2)|1/a-1/b|, 1/a+1/b, the correction e of Lemma 3.2, Sorensen, Jaccard. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- xoshiro256** seeded by splitmix64, and a Poisson sampler by sequential inversion */
static uint64_t rng_state[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next_u64(void) {
    const uint64_t result = rotl(rng_state[1] * 5, 7) * 9, t = rng_state[1] << 17;
    rng_state[2] ^= rng_state[0];
    rng_state[3] ^= rng_state[1];
    rng_state[1] ^= rng_state[2];
    rng_state[0] ^= rng_state[3];
    rng_state[2] ^= t;
    rng_state[3] = rotl(rng_state[3], 45);
    return result;
}
static double unif(void) { return (next_u64() >> 11) * 0x1.0p-53; }
static void seed_rng(uint64_t z) {
    for (int i = 0; i < 4; i++) {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        rng_state[i] = x ^ (x >> 31);
    }
}
static long poisson_small(double mu) {
    double u = unif(), p = exp(-mu), cdf = p;
    long k = 0;
    while (u > cdf && k < 100000) {
        k++;
        p *= mu / k;
        cdf += p;
    }
    return k;
}
static long poisson(double mu) {
    long k = 0;
    while (mu > 500.0) {
        k += poisson_small(500.0);
        mu -= 500.0;
    }
    return k + poisson_small(mu);
}

/* ---- deck transformations of the Bolza surface: words in the eight side pairings of the regular octagon
   with angles pi/4, i.e. translations of length 2a with cosh a = 1 + sqrt 2; circumradius R, cosh R = (1 +
   sqrt 2)^2 */
typedef struct {
    double m[9];
} Mat;
static Mat mul(const Mat *a, const Mat *b) {
    Mat c;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0;
            for (int k = 0; k < 3; k++)
                s += a->m[3 * i + k] * b->m[3 * k + j];
            c.m[3 * i + j] = s;
        }
    return c;
}
static int deck_group(double reach, Mat **out) { /* all g != 1 with d(o, g o) <= reach */
    const double A = acosh(1 + sqrt(2.0));
    int cap = 4096, n = 1, lo = 0;
    Mat gen[8], *g = malloc(sizeof(Mat) * cap);
    for (int k = 0; k < 8; k++) {
        double c = cos(k * M_PI / 4), s = sin(k * M_PI / 4), C = cosh(2 * A), S = sinh(2 * A);
        double m[9] = {C,
                       S * c,
                       S * s,
                       S * c,
                       1 + (C - 1) * c * c,
                       (C - 1) * c * s,
                       S * s,
                       (C - 1) * c * s,
                       1 + (C - 1) * s * s};
        memcpy(gen[k].m, m, sizeof m);
    }
    memset(&g[0], 0, sizeof(Mat));
    g[0].m[0] = g[0].m[4] = g[0].m[8] = 1;
    for (int word = 0; word < 4; word++) {
        int hi = n;
        for (int i = lo; i < hi; i++)
            for (int k = 0; k < 8; k++) {
                Mat c = mul(&g[i], &gen[k]);
                if (acosh(fmax(1, c.m[0])) > reach + 2 * A)
                    continue;
                int seen = 0;
                for (int j = 0; j < n && !seen; j++) {
                    double d = 0;
                    for (int q = 0; q < 9; q++)
                        d = fmax(d, fabs(c.m[q] - g[j].m[q]));
                    seen = d < 1e-6 * (1 + c.m[0]);
                }
                if (!seen) {
                    if (n == cap) {
                        fprintf(stderr, "deck group overflow\n");
                        exit(1);
                    }
                    g[n++] = c;
                }
            }
        lo = hi;
    }
    int m = 0;
    for (int i = 1; i < n; i++)
        if (acosh(fmax(1, g[i].m[0])) <= reach)
            g[m++] = g[i];
    *out = g;
    return m;
}

typedef struct {
    int w;
    uint64_t m;
} Word;
static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static double f_lens(int d, double t) {
    return d == 2 ? 2 / M_PI * (acos(t / 2) - t / 2 * sqrt(1 - t * t / 4)) : 1 - 0.75 * t + t * t * t / 16;
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: overlap space n lam seed0 ngraphs [dev]\n");
        return 2;
    }
    const char *sp = argv[1];
    int torus = !strncmp(sp, "torus", 5), genus2 = !strcmp(sp, "genus2"), prod = !strcmp(sp, "s2xs1");
    int d = genus2 ? 2
            : prod ? 3
                   : sp[strlen(sp) - 1] - '0',
        D = torus || genus2 ? d : d + 1, dev = argc == 7;
    double n0 = atof(argv[2]), lam = atof(argv[3]);
    long seed0 = atol(argv[4]);
    int ng = atoi(argv[5]);
    double omega = d == 2 ? M_PI : 4 * M_PI / 3, vol = torus    ? 1.0
                                                       : prod   ? 8 * M_PI
                                                       : d == 2 ? 4 * M_PI
                                                                : 2 * M_PI * M_PI;
    double r = pow(lam * vol / (n0 * omega), 1.0 / d), R = acosh(pow(1 + sqrt(2.0), 2)),
           reach = torus || genus2 || prod ? r : 2 * sin(r / 2);
    double lo[4], len[4];
    int per[4], G[4], nc = 1, nn = 1;
    for (int k = 0; k < D; k++) {
        per[k] = torus || (prod && k == 3);
        lo[k] = per[k] ? 0 : genus2 ? -(R + r) : -1;
        len[k] = torus ? 1 : (prod && k == 3) ? 2 : -2 * lo[k];
        G[k] = (int)floor(len[k] / reach);
        if (G[k] < 3) {
            fprintf(stderr, "radius too large\n");
            return 1;
        }
        nc *= G[k];
        nn *= 3;
    }
    Mat *deck = NULL;
    int nd = genus2 ? deck_group(2 * R + r, &deck) : 0;
    int *start = malloc(sizeof(int) * (nc + 1)), *fill = malloc(sizeof(int) * (nc + 1)),
        *nbr = malloc(sizeof(int) * nn), *tmp = malloc(sizeof(int) * (1 << 20));
    for (int gi = 0; gi < ng; gi++) {
        long seed = seed0 + gi;
        seed_rng(1000003ULL * (uint64_t)seed + 7);
        int N = (int)poisson(n0), T = N;
        size_t room = genus2 ? (size_t)N * 8 + 64 : (size_t)N + 1;
        double *X = malloc(sizeof(double) * room * D), *H = genus2 ? malloc(sizeof(double) * room * 3) : NULL;
        int *own = malloc(sizeof(int) * room);
        for (int i = 0; i < N; i++) {
            double *x = X + (size_t)i * D;
            own[i] = i;
            if (torus)
                for (int k = 0; k < D; k++)
                    x[k] = unif();
            else if (genus2) {
                double *h = H + 3 * (size_t)i;
                int in;
                do {
                    double c = 1 + unif() * (cosh(R) - 1), p = 2 * M_PI * unif(), s = sqrt(c * c - 1);
                    h[0] = c;
                    h[1] = s * cos(p);
                    h[2] = s * sin(p);
                    in = 1;
                    for (int k = 0; k < 8 && in; k++)
                        in = h[1] * cos(k * M_PI / 4) + h[2] * sin(k * M_PI / 4) <=
                             tanh(acosh(1 + sqrt(2.0))) * c;
                } while (!in);
            } else if (d == 2 || prod) {
                double z = 2 * unif() - 1, p = 2 * M_PI * unif(), q = sqrt(fmax(0.0, 1 - z * z));
                x[0] = q * cos(p);
                x[1] = q * sin(p);
                x[2] = z;
                if (prod)
                    x[3] = 2 * unif();
            } else {
                double u = unif(), a = 2 * M_PI * unif(), b = 2 * M_PI * unif();
                x[0] = sqrt(1 - u) * sin(a);
                x[1] = sqrt(1 - u) * cos(a);
                x[2] = sqrt(u) * sin(b);
                x[3] = sqrt(u) * cos(b);
            }
        }
        if (genus2) { /* images of the points within distance R + r of the centre; X = normal coordinates at
                         the centre */
            for (int g = 0; g < nd; g++)
                for (int i = 0; i < N; i++) {
                    const double *h = H + 3 * (size_t)i, *m = deck[g].m;
                    double c = m[0] * h[0] + m[1] * h[1] + m[2] * h[2];
                    if (c > cosh(R + r))
                        continue;
                    if ((size_t)T == room) {
                        fprintf(stderr, "too many images\n");
                        return 1;
                    }
                    double *q = H + 3 * (size_t)T;
                    q[0] = c;
                    q[1] = m[3] * h[0] + m[4] * h[1] + m[5] * h[2];
                    q[2] = m[6] * h[0] + m[7] * h[1] + m[8] * h[2];
                    own[T++] = i;
                }
            for (int i = 0; i < T; i++) {
                const double *h = H + 3 * (size_t)i;
                double s = hypot(h[1], h[2]), a = s > 0 ? asinh(s) / s : 1;
                X[2 * i] = a * h[1];
                X[2 * i + 1] = a * h[2];
            }
        }
        int *cell = malloc(sizeof(int) * (T + 1)), *ord = malloc(sizeof(int) * (T + 1)),
            *lab = malloc(sizeof(int) * (N + 1));
        for (int i = 0; i < T; i++) {
            int c = 0;
            for (int k = 0; k < D; k++) {
                int ck = (int)((X[(size_t)i * D + k] - lo[k]) / len[k] * G[k]);
                if (ck >= G[k])
                    ck = G[k] - 1;
                if (ck < 0)
                    ck = 0;
                c = c * G[k] + ck;
            }
            cell[i] = c;
        }
        memset(start, 0, sizeof(int) * (nc + 1));
        for (int i = 0; i < T; i++)
            start[cell[i] + 1]++;
        for (int c = 0; c < nc; c++)
            start[c + 1] += start[c];
        memcpy(fill, start, sizeof(int) * (nc + 1));
        for (int i = 0; i < T; i++)
            ord[fill[cell[i]]++] = i;
        int nl = 0;
        for (int s = 0; s < T; s++)
            if (ord[s] < N)
                lab[ord[s]] = nl++; /* vertices are labelled in the order of the cells */
        double *Y = malloc(sizeof(double) * (size_t)(T + 1) * D);
        for (int s = 0; s < T; s++)
            memcpy(Y + (size_t)s * D, X + (size_t)ord[s] * D, sizeof(double) * D);
        /* neighbour sets as sorted lists of non-zero 64-bit words */
        size_t cap = 1 << 20, nw = 0;
        Word *W = malloc(sizeof(Word) * cap);
        size_t *off = malloc(sizeof(size_t) * (N + 1));
        int *deg = calloc(N + 1, sizeof(int));
        double *Z = dev ? malloc(sizeof(double) * (size_t)(N + 1) * D) : NULL;
        double R2 = reach * reach, ch = cosh(r);
        off[0] = 0;
        int v = 0;
        for (int c = 0; c < nc; c++) {
            if (start[c] == start[c + 1])
                continue;
            int co[4], rest = c, m = 0;
            for (int k = D - 1; k >= 0; k--) {
                co[k] = rest % G[k];
                rest /= G[k];
            }
            for (int s = 0; s < nn; s++) {
                int dg = s, c2 = 0, ok = 1;
                for (int k = 0; k < D; k++) {
                    int q = co[k] + dg % 3 - 1;
                    dg /= 3;
                    if (per[k])
                        q = (q + G[k]) % G[k];
                    else if (q < 0 || q >= G[k])
                        ok = 0;
                    c2 = c2 * G[k] + q;
                }
                if (ok)
                    nbr[m++] = c2;
            }
            qsort(nbr, m, sizeof(int), cmp_int);
            for (int a = start[c]; a < start[c + 1]; a++) {
                int oa = ord[a], cnt = 0;
                if (oa >= N)
                    continue;
                const double *ya = Y + (size_t)a * D;
                if (dev)
                    memcpy(Z + (size_t)v * D, ya, sizeof(double) * D);
                for (int s = 0; s < m; s++)
                    for (int b = start[nbr[s]]; b < start[nbr[s] + 1]; b++) {
                        if (b == a)
                            continue;
                        const double *yb = Y + (size_t)b * D;
                        double s2 = 0;
                        for (int k = 0; k < D; k++) {
                            double z = ya[k] - yb[k];
                            if (per[k])
                                z -= len[k] * floor(z / len[k] + 0.5);
                            s2 += z * z;
                        }
                        if (s2 > R2)
                            continue;
                        if (genus2) {
                            const double *p = H + 3 * (size_t)oa, *q = H + 3 * (size_t)ord[b];
                            if (p[0] * q[0] - p[1] * q[1] - p[2] * q[2] > ch)
                                continue;
                        }
                        if (prod) {
                            double z = ya[3] - yb[3];
                            z -= 2 * floor(z / 2 + 0.5);
                            double an = 2 * asin(fmin(1.0, sqrt(fmax(0.0, s2 - z * z)) / 2));
                            if (an * an + z * z > r * r)
                                continue;
                        }
                        tmp[cnt++] = lab[own[ord[b]]];
                    }
                if (genus2)
                    qsort(tmp, cnt, sizeof(int), cmp_int);
                deg[v] = cnt;
                int cur = -1;
                for (int i = 0; i < cnt; i++) {
                    if (tmp[i] >> 6 != cur) {
                        cur = tmp[i] >> 6;
                        if (nw == cap) {
                            cap *= 2;
                            W = realloc(W, sizeof(Word) * cap);
                        }
                        W[nw].w = cur;
                        W[nw++].m = 0;
                    }
                    W[nw - 1].m |= 1ULL << (tmp[i] & 63);
                }
                off[++v] = nw;
            }
        }
        long E = 0;
        double S[6] = {0}, mx[2] = {0};
        for (int a = 0; a < N; a++)
            for (size_t i = off[a]; i < off[a + 1]; i++) {
                uint64_t bits = W[i].m;
                while (bits) {
                    int b = W[i].w * 64 + __builtin_ctzll(bits);
                    bits &= bits - 1;
                    if (b <= a)
                        continue;
                    int c = 0;
                    size_t p = off[a], q = off[b];
                    while (p < off[a + 1] && q < off[b + 1]) {
                        if (W[p].w < W[q].w)
                            p++;
                        else if (W[p].w > W[q].w)
                            q++;
                        else {
                            c += __builtin_popcountll(W[p].m & W[q].m);
                            p++;
                            q++;
                        }
                    }
                    double ia = 1.0 / deg[a], ib = 1.0 / deg[b];
                    int lw = deg[a] < deg[b] ? deg[a] : deg[b], hi = deg[a] + deg[b] - lw;
                    E++;
                    S[0] += 0.5 * c * (ia + ib);
                    S[1] += 0.5 * c * fabs(ia - ib);
                    S[2] += ia + ib;
                    if (lw - 1 - c == 0)
                        S[3] += 1.0 / hi + fmax(0.0, 1.0 / lw - (hi - 1 - c) / (double)hi);
                    S[4] += 2.0 * c / (deg[a] + deg[b]);
                    S[5] += c / (double)(deg[a] + deg[b] - c);
                    if (dev) {
                        double s2 = 0;
                        for (int k = 0; k < D; k++) {
                            double z = Z[(size_t)a * D + k] - Z[(size_t)b * D + k];
                            z -= floor(z + 0.5);
                            s2 += z * z;
                        }
                        double f = f_lens(d, sqrt(s2) / r);
                        mx[0] = fmax(mx[0], fabs(c / (double)hi - f));
                        mx[1] = fmax(mx[1], fabs(2.0 * c / (deg[a] + deg[b]) - f));
                    }
                }
            }
        printf("%ld %d %ld", seed, N, E);
        for (int j = 0; j < 6; j++)
            printf(" %.15g", S[j]);
        if (dev)
            printf(" %.15g %.15g", mx[0], mx[1]);
        printf("\n");
        fflush(stdout);
        free(X);
        free(H);
        free(own);
        free(cell);
        free(ord);
        free(lab);
        free(Y);
        free(W);
        free(off);
        free(deg);
        free(Z);
    }
    return 0;
}
