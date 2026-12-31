/* Packs triangles into the groups the game draws ("meshlets"): at most 128 vertices and 128 triangles each.
 * gcc -O2 -shared -static -s -o meshlets.dll meshlets.c
 * key: triangles with different keys never share a group. order: the triangles as grouped; count: triangles per group. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MAXN 128
__declspec(dllexport) int pack(int nt, const uint32_t *t, int nv, const float *p, const int32_t *key, uint32_t *order, uint32_t *count) {
    uint32_t *start = calloc(nv + 2, 4), *adj = malloc(12u * nt + 4), *left = calloc(nv + 1, 4);
    int32_t *mark = malloc(4u * nv + 4), *seen = malloc(4u * nt + 4), *cand = malloc(4u * nt + 4);
    uint8_t *used = calloc(nt + 1, 1);
    float *c = malloc(12u * nt + 4);
    int groups = 0, done = 0, next = 0;
    if (!start || !adj || !left || !mark || !seen || !cand || !used || !c) return -1;
    for (int i = 0; i < 3 * nt; i++) start[t[i] + 1]++, left[t[i]]++;
    for (int i = 0; i < nv; i++) start[i + 1] += start[i];
    uint32_t *fill = malloc(4u * nv + 4);
    memcpy(fill, start, 4u * nv);
    for (int i = 0; i < nt; i++) for (int k = 0; k < 3; k++) adj[fill[t[3 * i + k]]++] = i;
    for (int i = 0; i < nt; i++) for (int k = 0; k < 3; k++) c[3 * i + k] = (p[3 * t[3 * i] + k] + p[3 * t[3 * i + 1] + k] + p[3 * t[3 * i + 2] + k]) / 3;
    memset(mark, -1, 4u * nv);
    memset(seen, -1, 4u * nt);
    while (done < nt) {
        while (used[next]) next++;
        int nc = 0, verts = 0, tris = 0, cur = next, k0 = key[next];
        float m[3] = {0, 0, 0};
        for (;;) {
            used[cur] = 1; order[done++] = cur; tris++;
            for (int k = 0; k < 3; k++) {
                uint32_t v = t[3 * cur + k];
                left[v]--;
                m[k] += (c[3 * cur + k] - m[k]) / tris;
                if (mark[v] == groups) continue;
                mark[v] = groups; verts++;
                for (uint32_t a = start[v]; a < start[v + 1]; a++) if (!used[adj[a]] && seen[adj[a]] != groups && key[adj[a]] == k0) seen[adj[a]] = groups, cand[nc++] = adj[a];
            }
            if (tris == MAXN || done == nt) break;
            int best = -1; float bs = 1e30f; int w = 0;
            for (int i = 0; i < nc; i++) {
                int x = cand[i];
                if (used[x]) continue;
                cand[w++] = x;
                int add = 0, last = 0;
                for (int k = 0; k < 3; k++) { uint32_t v = t[3 * x + k]; add += mark[v] != groups; last += left[v] == 1; }
                if (verts + add > MAXN) continue;
                float dx = c[3 * x] - m[0], dy = c[3 * x + 1] - m[1], dz = c[3 * x + 2] - m[2], s = (add - 0.5f * last) * 0.02f + sqrtf(dx * dx + dy * dy + dz * dz);
                if (s < bs) bs = s, best = x;
            }
            nc = w;
            if (best < 0) { /* nothing touches it: the nearest loose triangle close by, among the next ones */
                float lim = tris < 56 ? 1e9f : 0.25f;
                for (int i = next, n = 0; i < nt && n < 1500; i++) {
                    if (used[i]) continue;
                    n++;
                    if (key[i] != k0) continue;
                    int add = 0;
                    for (int k = 0; k < 3; k++) add += mark[t[3 * i + k]] != groups;
                    if (verts + add > MAXN) continue;
                    float dx = c[3 * i] - m[0], dy = c[3 * i + 1] - m[1], dz = c[3 * i + 2] - m[2], s = sqrtf(dx * dx + dy * dy + dz * dz);
                    if (s < lim) lim = s, best = i;
                }
            }
            if (best < 0) break;
            cur = best;
        }
        count[groups++] = tris;
    }
    free(start); free(adj); free(left); free(mark); free(seen); free(cand); free(used); free(c); free(fill);
    return groups;
}
