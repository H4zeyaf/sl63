/* Makes a mesh lighter by joining the points that change its shape least (quadric error). Open edges are held in place.
 * gcc -O2 -shared -static -s -o thin.dll thin.c
 * p: nv x 3 doubles, changed in place. t: nt x 3, changed in place. Gives back the number of triangles left. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct { double a[10]; } Quad;                       /* xx xy xz xw yy yz yw zz zw ww */
typedef struct { double cost; int a, b, sa, sb; double x[3]; } Edge;
typedef struct { int *v, n, cap; } List;
static Edge *heap; static int hn, hcap;
static void push(Edge e) {
    if (hn == hcap) heap = realloc(heap, (hcap = hcap ? hcap * 2 : 4096) * sizeof *heap);
    int i = hn++;
    while (i && heap[(i - 1) / 2].cost > e.cost) heap[i] = heap[(i - 1) / 2], i = (i - 1) / 2;
    heap[i] = e;
}
static Edge pop(void) {
    Edge top = heap[0], e = heap[--hn]; int i = 0;
    for (;;) { int c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && heap[c + 1].cost < heap[c].cost) c++; if (heap[c].cost >= e.cost) break; heap[i] = heap[c]; i = c; }
    heap[i] = e; return top;
}
static void add(List *l, int x) { if (l->n == l->cap) l->v = realloc(l->v, (l->cap = l->cap ? l->cap * 2 : 8) * sizeof(int)); l->v[l->n++] = x; }
static void plane(Quad *q, const double *n, double d, double w) {
    double v[4] = {n[0], n[1], n[2], d}; int k = 0;
    for (int i = 0; i < 4; i++) for (int j = i; j < 4; j++) q->a[k++] += w * v[i] * v[j];
}
static double error(const Quad *q, const double *x) {
    const double *a = q->a;
    return a[0] * x[0] * x[0] + 2 * a[1] * x[0] * x[1] + 2 * a[2] * x[0] * x[2] + 2 * a[3] * x[0] + a[4] * x[1] * x[1] + 2 * a[5] * x[1] * x[2] + 2 * a[6] * x[1] + a[7] * x[2] * x[2] + 2 * a[8] * x[2] + a[9];
}
static void cross(const double *a, const double *b, const double *c, double *n) {
    double u[3], v[3];
    for (int k = 0; k < 3; k++) u[k] = b[k] - a[k], v[k] = c[k] - a[k];
    n[0] = u[1] * v[2] - u[2] * v[1]; n[1] = u[2] * v[0] - u[0] * v[2]; n[2] = u[0] * v[1] - u[1] * v[0];
}
static void edge(const double *p, const Quad *q, const int *stamp, int a, int b) {
    Quad s; Edge e = {1e300, a, b, stamp[a], stamp[b], {0, 0, 0}};
    for (int k = 0; k < 10; k++) s.a[k] = q[a].a[k] + q[b].a[k];
    for (int t = 0; t < 5; t++) { double x[3], c; for (int k = 0; k < 3; k++) x[k] = p[3 * a + k] + (p[3 * b + k] - p[3 * a + k]) * t / 4; c = error(&s, x); if (c < e.cost) e.cost = c, memcpy(e.x, x, sizeof x); }
    double l = 0; for (int k = 0; k < 3; k++) l += (p[3 * a + k] - p[3 * b + k]) * (p[3 * a + k] - p[3 * b + k]);
    e.cost = (e.cost < 0 ? 0 : e.cost) + 1e-9 * l;           /* on flat parts take short edges first */
    push(e);
}
static int cmp(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return x < y ? -1 : x > y; }
__declspec(dllexport) int thin(int nv, double *p, int nt, int32_t *t, int want) {
    Quad *q = calloc(nv, sizeof *q); int *stamp = calloc(nv, sizeof(int)); List *f = calloc(nv, sizeof *f); uint8_t *dead = calloc(nt + 1, 1); int64_t *es = malloc(3 * sizeof(int64_t) * (nt + 1)); int left = 0, ne = 0; hn = 0;
    for (int i = 0; i < nt; i++) {
        int *v = t + 3 * i; double n[3];
        if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2]) { dead[i] = 1; continue; }
        left++; cross(p + 3 * v[0], p + 3 * v[1], p + 3 * v[2], n); double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (int k = 0; k < 3; k++) { add(&f[v[k]], i); int a = v[k], b = v[(k + 1) % 3]; es[ne++] = a < b ? (int64_t)a << 32 | b : (int64_t)b << 32 | a; }
        if (l < 1e-14) continue;
        for (int k = 0; k < 3; k++) n[k] /= l;
        double d = -(n[0] * p[3 * v[0]] + n[1] * p[3 * v[0] + 1] + n[2] * p[3 * v[0] + 2]);
        for (int k = 0; k < 3; k++) plane(&q[v[k]], n, d, l / 2);
    }
    qsort(es, ne, sizeof *es, cmp);
    for (int i = 0; i < ne;) {
        int j = i; while (j < ne && es[j] == es[i]) j++;
        int a = (int)(es[i] >> 32), b = (int)es[i];
        if (j - i == 1) {                                    /* an open edge: a wall across it keeps it there */
            for (int x = 0; x < f[a].n; x++) {
                int *v = t + 3 * f[a].v[x]; if (v[0] != b && v[1] != b && v[2] != b) continue;
                double n[3], w[3], u[3], l, len = 0; cross(p + 3 * v[0], p + 3 * v[1], p + 3 * v[2], n);
                for (int k = 0; k < 3; k++) u[k] = p[3 * b + k] - p[3 * a + k], len += u[k] * u[k];
                w[0] = u[1] * n[2] - u[2] * n[1]; w[1] = u[2] * n[0] - u[0] * n[2]; w[2] = u[0] * n[1] - u[1] * n[0]; l = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]); if (l < 1e-16) break;
                for (int k = 0; k < 3; k++) w[k] /= l;
                double d = -(w[0] * p[3 * a] + w[1] * p[3 * a + 1] + w[2] * p[3 * a + 2]); plane(&q[a], w, d, 3 * len); plane(&q[b], w, d, 3 * len); break;
            }
        }
        i = j;
    }
    for (int i = 0; i < ne;) { int j = i; while (j < ne && es[j] == es[i]) j++; edge(p, q, stamp, (int)(es[i] >> 32), (int)es[i]); i = j; }
    while (left > want && hn) {
        Edge e = pop(); int a = e.a, b = e.b;
        if (e.sa != stamp[a] || e.sb != stamp[b]) continue;
        int bad = 0;
        for (int s = 0; s < 2 && !bad; s++) {                /* no triangle may turn over */
            int me = s ? b : a, other = s ? a : b;
            for (int x = 0; x < f[me].n && !bad; x++) {
                int i = f[me].v[x], *v = t + 3 * i; if (dead[i] || v[0] == other || v[1] == other || v[2] == other) continue;
                double n0[3], n1[3]; const double *c[3]; for (int k = 0; k < 3; k++) c[k] = v[k] == me ? e.x : p + 3 * v[k];
                cross(p + 3 * v[0], p + 3 * v[1], p + 3 * v[2], n0); cross(c[0], c[1], c[2], n1);
                double d = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2], l0 = n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2], l1 = n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2];
                if (d < 0.25 * sqrt(l0 * l1) || l1 < 1e-24) bad = 1;
            }
        }
        if (bad) continue;
        memcpy(p + 3 * a, e.x, sizeof e.x); for (int k = 0; k < 10; k++) q[a].a[k] += q[b].a[k];
        for (int x = 0; x < f[b].n; x++) {
            int i = f[b].v[x], *v = t + 3 * i; if (dead[i]) continue;
            if (v[0] == a || v[1] == a || v[2] == a) { dead[i] = 1; left--; continue; }
            for (int k = 0; k < 3; k++) if (v[k] == b) v[k] = a;
            add(&f[a], i);
        }
        stamp[b] = -1; stamp[a]++; f[b].n = 0; int w = 0;
        for (int x = 0; x < f[a].n; x++) if (!dead[f[a].v[x]]) f[a].v[w++] = f[a].v[x];
        f[a].n = w;
        for (int x = 0; x < w; x++) { int *v = t + 3 * f[a].v[x]; for (int k = 0; k < 3; k++) if (v[k] == a) { int c = v[(k + 1) % 3]; edge(p, q, stamp, a, c); c = v[(k + 2) % 3]; edge(p, q, stamp, a, c); } }
    }
    int w = 0; for (int i = 0; i < nt; i++) if (!dead[i]) { memmove(t + 3 * w, t + 3 * i, 12); w++; }
    for (int i = 0; i < nv; i++) free(f[i].v);
    free(q); free(stamp); free(f); free(dead); free(es); return w;
}
