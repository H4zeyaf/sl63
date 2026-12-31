/* <car>.dll of an add-on car: gives it the engine sound of a car of the game, gauges that work, and cabin lights of its own strength and size.
   s21carloader only looks whether this file is there (it is the car's on/off switch). The game's mod loader also loads it.

   Sound: the game looks up a car's sound by the car's own 64 bit name (def480), and a new name isn't in its list. Then it takes a plain default sound,
   whose name its caller (def290) hands over. So for this one car another name is handed over: the call at def2c3 goes through 60 bytes of ours, which
   compare the car's name. Every other car gets what it always got, also the default.
   Gauges: which models have a live display stands in a list of its own, by the same 64 bit name (data.rpf, aa7997c3187b98b9: 390 of them, each with the
   display's name, the texture it takes the place of and its size). A car that isn't in it gets no picture to draw on: dials without needles (GT63 build 12).
   The game reads the list once, at the start (25c7720), and files it with 5538ed0. That call goes through ours: a longer copy of the list, with the donor's
   line once more under our car's name. If the list was read before this file was loaded, nothing happens and the log says so.
   Lights (with -DLIGHTS="file.h", which gt63_build.py writes): the game makes a car's lights from presets, shared by all cars. When it has copied the preset for a
   light (14ae85, call 666ae0), ours goes on: is the row's lamp one of ours, then size, lumens and reach are set, and two bits: 23, do not light what one can see
   through (smoke, glass; the lights have no shadows and shone through the doors into the engine's smoke, GT63 build 19), and 18 off, the preset's cutting plane.
   Registering (with -DNAME="file.h", which make_addon.py --own-name writes): the car's item in the catalogue, one that no car of the game has, lacks two prices:
   registering (f84593a4) and Scooter Bros (b5a20449). Without the first a Pay 'n' Spray can't register the car. Another item, LIKE, has the same prices and those
   two as well. The table of prices is data the game has read in (*abb9aa8): for our item it gets to point at the list of the other one. No code is changed, and
   nothing is written unless every price ours has is the same there. Looked after for as long as the game runs: it may read its table again.
   Mod shops (with -DNAME): what fits a car is said by its item. Each item is of a kind (+14), and each kind has a list of slots; a part goes on if one of the slots its own kind
   names is in the car's list (141a4aa00). An item no car has comes with nearly none (the GT63's: 9, the Drafter's: 119), so every shop said 'Currently sold out' (build 22 to 24). Our kind gets to
   point at the slots of the donor's. The two kinds are the same in all else. Done as early as can be: a saved car's parts lie in these slots.
   Names: the car's sheet names two texts that nothing else uses, and the item is its own. ViceHook 0.16.0 or newer, or VISE, puts our words there.
   Parked (with -DPARK="file.h", needs -DNAME): one stands on the map, see car_park.h.
   Roofs (with -DROOFS=64, for a convertible): the game keeps one small record per car whose roof opens, in a pool of 11 (settings sheet 2a226ee66a346dc0, f9e0c186). Its own ten and one
   add-on fill it; with one more the game stops itself while loading (int3 at 37730de, SL63 build 01 beside the R8). The size is asked for once, when the pool is made (5ab9467): that call
   becomes 'mov eax, ROOFS'. It has to happen before the game reads its settings, so it is done while this file is being loaded.
   Points of light (with -DGLOW="file.h", which thin_lamps.py writes): a car's line in the game's register of car models says where its lamps shine from, a point every 10 mm on the game's cars.
   All add-on cars share one packed list with 41 KB of room, too little for that. So the list brings a few points and, once the game has read it, the car's own line gets to point at a longer
   list in here: the game's register (*9a631e8, 12,822 lines sorted by the car's code), the line's object, its points (+70 how many, +78 where) and the table lamp -> first point, how many (+a8).
   Nothing of the game's list is changed but these three numbers of our own car. The line is part of one big block the game never gives back in pieces, so it never tries to free ours.
   Several cars: each has a copy of this file in the same game, so a call another copy has already sent through its own code is taken as it is, and ours goes on to that one.
   Only on the build this was read from: the bytes at both places must be exactly those. If not, nothing is touched.
   Settings: <car>.ini, [sound] like=schafters, [gauges] on=1, [lights] on=1 and a strength for each group. What it did: <car>.log.
   gcc -O2 -mcx16 -shared -static -s -DCAR=0x58F3F714FC10A770ull -DDONOR=0x23C17EE8ED35894Aull -o gt63.dll car_plugin.c          CAR: the code make_addon.py prints */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <stdlib.h>
#include <stdarg.h>
#include <psapi.h>
#ifndef CAR
#error "-DCAR=0x...ull, the code of the car"
#endif
#ifndef DONOR
#error "-DDONOR=0x...ull, the name code of the car whose gauges it has"
#endif
enum { ASK = 0xdef290, CALL = 0xdef2c3, FIND = 0xdef480, SHOW = 0x25c7842, LISTED = 0x25c7845, FILE_IT = 0x5538ed0, TABLE = 0x76611a8, LINE = 0x38 };
static const uint8_t HERE[] = {0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x81, 0xb0, 0, 0, 0, 0x48, 0x89, 0xce, 0x41, 0xb8, 0xb8, 0xa6, 0xea, 0x5d, 0xba, 0xcb, 0x76, 0x75, 0xfb, 0x8a, 0x80, 0xfa, 0, 0, 0,
                               0x8d, 0x48, 0xf9, 0x80, 0xf9, 0x02, 0x48, 0x89, 0xf1, 0x41, 0x0f, 0x42, 0xd0, 0x3c, 0x02, 0x41, 0x0f, 0x44, 0xd0, 0xe8, 0xb8, 0x01, 0, 0};
enum { DEFAULT_AT = CALL + 1 - ASK };          /* the four bytes in HERE that say where the call goes: another car's copy may have changed them */
static const uint8_t THERE[] = {0xc5, 0xf8, 0x77, 0xe8, 0x86, 0x16, 0xf7, 0x02, 0xe9, 0xea, 0xfe, 0xff, 0xff};          /* vzeroupper; call FILE_IT; jmp to the end */
static char g_path[MAX_PATH];
static void say(const char *t) {
    char p[MAX_PATH + 8]; FILE *o; SYSTEMTIME s; snprintf(p, sizeof p, "%s.log", g_path); if (!(o = fopen(p, "a"))) return;
    GetLocalTime(&s); fprintf(o, "%02d:%02d:%02d  %s\n", s.wHour, s.wMinute, s.wSecond, t); fclose(o);
}
static uint32_t name_code(const char *s) {
    uint32_t h = 0; for (; *s; ++s) { h += (uint8_t)tolower((unsigned char)*s); h += h << 10; h ^= h >> 6; }
    h += h << 3; h ^= h >> 11; return h + (h << 15);
}
/* can these bytes be read? Through the system: says no instead of crashing */
static int peek(const void *p, void *out, size_t n) { SIZE_T got = 0; return p && ReadProcessMemory(GetCurrentProcess(), p, out, n, &got) && got == n; }
#ifdef SPOILER          /* -DSPOILER="...own_spoiler.h": a rear spoiler that moves with the speed, see spoiler.h */
#include "spoiler.h"
#include SPOILER
#endif
/* a page of ours near enough for a call from the game's code */
static uint8_t *room(uint8_t *near_) {
    uint8_t *m = NULL; uintptr_t a;
    for (a = ((uintptr_t)near_ & ~0xffffull) - 0x10000; !m && a > 0x10000 && (uintptr_t)near_ - a < 0x70000000ull; a -= 0x100000) m = VirtualAlloc((void *)a, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    for (a = ((uintptr_t)near_ & ~0xffffull) + 0xc000000; !m && a - (uintptr_t)near_ < 0x70000000ull; a += 0x100000) m = VirtualAlloc((void *)a, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    return m;
}
/* ---- gauges */
typedef struct { uint8_t *line; uint16_t n, room; uint32_t more; } List;
static void (*g_file)(List *);
static void listed(List *l) {
    List big = *l; int i, from = -1, there = 0; uint8_t *m; char t[120]; uint64_t k;
    for (i = 0; i < l->n; ++i) { memcpy(&k, l->line + LINE * i, 8); if (k == DONOR) from = i; if (k == CAR) there = 1; }
    if (from >= 0 && !there && l->n < 0xffff && (m = HeapAlloc(GetProcessHeap(), 0, LINE * (l->n + 1u)))) {          /* never given back: the game may keep pointers into it */
        memcpy(m, l->line, LINE * l->n); memcpy(m + LINE * l->n, l->line + LINE * from, LINE); k = CAR; memcpy(m + LINE * l->n, &k, 8);
        big.line = m; big.n = big.room = l->n + 1; g_file(&big); snprintf(t, sizeof t, "gauges: on the game's list of displays now, as number %d", big.n); say(t); return;
    }
    g_file(l); if (there) say("gauges: already on the list"); else if (from < 0) say("gauges: a list without the donor passed"); else say("gauges: no room for a longer list");
}
/* let a call of the game's (five bytes at 'at', anywhere) go to 'to'. Sixteen bytes in one go: another thread may be there. 0: done */
static const char *redirect(uint8_t *at, const uint8_t *to) {
    uint8_t *cell = (uint8_t *)((uintptr_t)at & ~15ull); DWORD old, tmp; __int128 was, now; int done, k = (int)((uintptr_t)at & 15); int64_t far_ = to - (at + 5); int32_t f = (int32_t)far_;
    if (far_ != f || k > 11) return "too far away";
    if (!VirtualProtect(cell, 16, PAGE_EXECUTE_READWRITE, &old)) return "the game's code can't be changed here";
    memcpy(&was, cell, 16); now = was; memcpy((uint8_t *)&now + k + 1, &f, 4); done = __sync_bool_compare_and_swap((volatile __int128 *)cell, was, now);
    VirtualProtect(cell, 16, old, &tmp); FlushInstructionCache(GetCurrentProcess(), cell, 16); return done ? NULL : "the code changed meanwhile";
}
static void gauges(uint8_t *b) {
    uint8_t there[sizeof THERE], *m; uint32_t filed = 0; DWORD old; const uint64_t to = (uint64_t)(void *)listed; const char *no; char t[120];
    int32_t f; int tries = 0;          /* the call may go to another car's list already (Valet's, or another plugin's): ours hands on to it */
again:
    if (!peek(b + SHOW, there, sizeof there) || memcmp(there, THERE, 4) || memcmp(there + 8, THERE + 8, sizeof there - 8)) { say("gauges: the game's code isn't what it was read from, nothing touched: no needles"); return; }
    if (!peek(b + TABLE, &filed, 4) || filed) { say("gauges: the game had read its list already, nothing touched: no needles"); return; }
    if (!(m = room(b + LISTED))) { say("gauges: no room near the game"); return; }
    memcpy(&f, there + 4, 4); g_file = (void (*)(List *))(void *)(b + LISTED + 5 + f); memcpy(m, "\xff\x25\0\0\0\0", 6); memcpy(m + 6, &to, 8);          /* jmp listed */
    if (!VirtualProtect(m, 4096, PAGE_EXECUTE_READ, &old)) { say("gauges: no room near the game"); return; }
    FlushInstructionCache(GetCurrentProcess(), m, 4096); no = redirect(b + LISTED, m); if (no && ++tries < 20) { Sleep(1); goto again; }          /* someone else changed it at the same moment */
    snprintf(t, sizeof t, "gauges: %s%s", no ? no : "waiting for the game's list of displays", !no && b + LISTED + 5 + f != b + FILE_IT ? ", before another car's" : ""); say(t);
}
/* ---- roofs */
#ifdef ROOFS
enum { SIZED = 0x5ab944d, ASKED = 0x5ab9467, ROOF_POOL = 0x8fe0bb0 };
static const uint8_t MAKES[] = {0x48, 0x8b, 0x05, 0x9c, 0x5a, 0x10, 0x05, 0x41, 0xb8, 0x86, 0xc1, 0xe0, 0xf9, 0x41, 0xb9, 1, 0, 0, 0, 0x48, 0x8b, 0x48, 0x08, 0x8b, 0x50, 0x10, 0xe8, 0xd4, 0x5a, 0x61, 0xff,
                                0x48, 0x89, 0xf1, 0x89, 0xc2, 0x41, 0xb8, 0x18, 0, 0, 0};
/* 1 done, 2 another car did it, 0 too late or not the code we know */
static int roofs(uint8_t *b) {
    uint8_t there[sizeof MAKES], *at = b + ASKED, *cell = (uint8_t *)((uintptr_t)at & ~15ull); uint64_t pool = 0; uint32_t size; DWORD old, tmp; __int128 was, now; int done; const int k = (int)((uintptr_t)at & 15), c = ASKED - SIZED; char t[120];
    if (!peek(b + SIZED, there, sizeof there)) { say("roofs: the game's code can't be read"); return 0; }
    memcpy(&size, there + c + 1, 4); if (there[c] == 0xb8 && size >= ROOFS && size <= 4096 && !memcmp(there, MAKES, c) && !memcmp(there + c + 5, MAKES + c + 5, sizeof MAKES - c - 5)) { say("roofs: another car has made the room already"); return 2; }
    if (memcmp(there, MAKES, sizeof there) || k > 11) { say("roofs: the game's code isn't what it was read from, nothing touched"); return 0; }
    if (!peek(b + ROOF_POOL, &pool, 8) || pool) { say("roofs: too late, the game has made its pool of 11 already. With two add-on convertibles it will stop while loading"); return 0; }
    if (!VirtualProtect(cell, 16, PAGE_EXECUTE_READWRITE, &old)) { say("roofs: the game's code can't be changed here"); return 0; }
    size = ROOFS; memcpy(&was, cell, 16); now = was; ((uint8_t *)&now)[k] = 0xb8; memcpy((uint8_t *)&now + k + 1, &size, 4); done = __sync_bool_compare_and_swap((volatile __int128 *)cell, was, now);          /* mov eax, ROOFS */
    VirtualProtect(cell, 16, old, &tmp); FlushInstructionCache(GetCurrentProcess(), cell, 16); snprintf(t, sizeof t, done ? "roofs: room for %d convertibles instead of 11" : "roofs: the code changed meanwhile", ROOFS); say(t); return done;
}
#endif
/* ---- lights */
#ifdef LIGHTS
typedef struct { uint32_t lamp; int group; float lumens, reach, along, across; } Own;          /* along: the preset's tangent; across: the other way */
#include LIGHTS          /* static const Own OWN[] and static const char *const GROUPS[] */
enum { MAKE = 0x14ae76, MADE = 0x14ae85, COPY = 0x666ae0, N_OWN = sizeof OWN / sizeof *OWN, N_GROUP = sizeof GROUPS / sizeof *GROUPS };
static const uint8_t WHERE[] = {0x4c, 0x89, 0xe9, 0x41, 0x0f, 0x95, 0xc7, 0x48, 0x8b, 0x40, 0x10, 0x48, 0x8b, 0x14, 0xe8, 0xe8, 0x56, 0xbc, 0x51, 0, 0x45, 0x8b, 0xa5, 0x98, 0, 0, 0, 0x41, 0x8b, 0x85, 0xf0, 0, 0, 0};
static float g_strength[N_GROUP], g_haze = 1; static volatile LONG g_seen;
static uint16_t half(float v) {          /* for sizes and strengths: 0, or 0.0001 to 60000 */
    uint32_t u; int e; if (!(v > 0.0001f)) return 0; memcpy(&u, &v, 4); u += 0x1000; e = (int)(u >> 23) - 112; return e > 30 ? 0x7bff : e < 1 ? 0 : (uint16_t)(e << 10 | (u >> 13 & 0x3ff));
}
static float whole(uint16_t h) { uint32_t u = (h & 0x7fffu) << 13; float v; if (!(h & 0x7c00)) return 0; u += 112u << 23; memcpy(&v, &u, 4); return v; }
static void made(uint8_t *light, const uint32_t *row) {          /* the light just made, and the car's row for it: lamp, joint, bulb, preset ... */
    int i; uint32_t f; uint16_t h; float v; for (i = 0; i < N_OWN && OWN[i].lamp != row[0]; ++i) ; if (i == N_OWN) return;
    v = OWN[i].lumens * g_strength[OWN[i].group]; memcpy(light + 0x2c, &v, 4); memcpy(light + 0xc, &OWN[i].reach, 4); h = half(OWN[i].along); memcpy(light + 0xc0, &h, 2); h = half(OWN[i].across); memcpy(light + 0xc2, &h, 2);
    memcpy(&f, light + 0x98, 4); f = (f | 0x800000u) & ~0x40000u; memcpy(light + 0x98, &f, 4);
    if (g_haze != 1) for (i = 0xe0; i <= 0xe2; i += 2) { memcpy(&h, light + i, 2); h = half(whole(h) * g_haze); memcpy(light + i, &h, 2); }
    if (!InterlockedExchange(&g_seen, 1)) say("lights: the car's first own light is made");
}
static void lights(uint8_t *b, const char *ini) {
    static const uint8_t code[32] = {0x48, 0x83, 0xec, 0x28, 0xff, 0x15, 0x16, 0, 0, 0,          /* sub rsp,28; call [the game's copy, at 32] */
                                     0x4c, 0x89, 0xe9, 0x48, 0x89, 0xda, 0xff, 0x15, 0x12, 0, 0, 0,          /* mov rcx,r13 the light; mov rdx,rbx the row; call [made, at 40] */
                                     0x48, 0x83, 0xc4, 0x28, 0xc3};
    uint8_t there[sizeof WHERE], *m; const uint64_t to[2] = {(uint64_t)(b + COPY), (uint64_t)(void *)made}; DWORD old; int i; char v[32], t[160]; const char *no;
    for (i = 0; i < (int)N_GROUP; ++i) { GetPrivateProfileStringA("lights", GROUPS[i], "1", v, sizeof v, ini); g_strength[i] = (float)atof(v); if (!(g_strength[i] >= 0 && g_strength[i] <= 100)) g_strength[i] = 1; }
    GetPrivateProfileStringA("lights", "haze", "1", v, sizeof v, ini); g_haze = (float)atof(v); if (!(g_haze >= 0 && g_haze <= 100)) g_haze = 1;
    if (!peek(b + MAKE, there, sizeof there) || memcmp(there, WHERE, sizeof there)) { say("lights: the game's code isn't what it was read from, nothing touched: the presets as they are"); return; }
    if (!(m = room(b + MADE))) { say("lights: no room near the game"); return; }
    memcpy(m, code, 32); memcpy(m + 32, to, 16); if (!VirtualProtect(m, 4096, PAGE_EXECUTE_READ, &old)) { say("lights: no room near the game"); return; }
    FlushInstructionCache(GetCurrentProcess(), m, 4096); no = redirect(b + MADE, m); snprintf(t, sizeof t, "lights: %s%d of the car's own", no ? no : "ready for ", no ? 0 : N_OWN); say(t);
}
#endif
/* ---- points of light */
#ifdef GLOW
typedef struct { uint32_t lamp; uint16_t first, n; } Bar;
#include GLOW          /* static const Bar BARS[]; static const float SPOTS[][4] */
enum { REGISTER = 0x9a631e8, FROM_HERE = 0xab83ec0, MODEL_KIND = 0x63e2e80, N_BAR = sizeof BARS / sizeof *BARS, N_POINT = sizeof SPOTS / sizeof *SPOTS, GROUP_SIZE = 272 };
static uint8_t *g_line, *g_points, *g_table;
/* our car's line of the register. NULL: not read in yet, or not what we know */
static uint8_t *own_line(uint8_t *b) {
    uint8_t *reg, *from, *list, *o, *line; uint32_t n, far_, lo = 0, hi; uint8_t flag[2]; uint64_t k, kind;
    if (!peek(b + REGISTER, &reg, 8) || !reg || !peek(b + FROM_HERE, &from, 8) || !from || !peek(reg + 0x14, &n, 4) || !peek(reg + 0x18, &list, 8) || !peek(reg + 0x20, flag, 2) || !list || !n || n > 1u << 20) return NULL;
    if (flag[0] != 1 || flag[1] == 1) return NULL;          /* being filled: the game sorts it when it is done */
    for (hi = n; lo < hi;) {
        const uint32_t m = (lo + hi) / 2; if (!peek(list + 4ull * m, &far_, 4) || !far_ || !peek((o = from + far_) + 0x20, &k, 8)) return NULL;
        if (k == CAR) return peek(o + 0x10, &line, 8) && peek(line, &kind, 8) && kind == (uint64_t)(b + MODEL_KIND) && peek(line + 8, &k, 8) && k == CAR ? line : NULL;
        if (k < CAR) lo = m + 1; else hi = m;
    }
    return NULL;
}
static int put8(uint8_t *at, const void *v) { SIZE_T w; return WriteProcessMemory(GetCurrentProcess(), at, v, 8, &w) && w == 8; }
/* 1 done now, 2 was so already, 0 not (yet), -1 not what we know */
static int points(uint8_t *b) {
    uint8_t *line = g_line, *pts, *tab, *t; uint64_t k; uint32_t count[2], groups, i, g, s, code; uint16_t at[2]; const DWORD size = GROUP_SIZE * 16;
    if (g_line && peek(line + 8, &k, 8) && k == CAR && peek(line + 0x78, &pts, 8) && pts == g_points && peek(line + 0xa8, &tab, 8) && tab == g_table) return 2;
    if (!(line = own_line(b))) return 0;
    if (!peek(line + 0x70, count, 8) || !peek(line + 0x78, &pts, 8) || !peek(line + 0xa0, &groups, 4) || !peek(line + 0xa8, &tab, 8)) return 0;
    if (count[0] != count[1] || !count[0] || count[0] + N_POINT > 8000 || !groups || groups > 16) return -1;
    if (!(t = VirtualAlloc(NULL, size + 16ull * (count[0] + N_POINT), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE))) return -1;          /* never given back: the game may be reading it */
    if (!peek(tab, t, GROUP_SIZE * (size_t)groups) || !peek(pts, t + size, 16ull * count[0])) { VirtualFree(t, 0, MEM_RELEASE); return -1; }
    memcpy(t + size + 16ull * count[0], SPOTS, sizeof SPOTS);          /* the old points stay before ours: who still has the old table finds what it says */
    for (i = 0; i < N_BAR; ++i) {
        for (g = 0; g < groups; ++g) { for (s = 0; s < 16; ++s) if (t[GROUP_SIZE * g + s] < 0x80 && (memcpy(&code, t + GROUP_SIZE * g + 16 + 16 * s, 4), code == BARS[i].lamp)) break; if (s < 16) break; }
        if (g == groups || (memcpy(at, t + GROUP_SIZE * g + 24 + 16 * s, 4), at[0] + at[1] > count[0])) { VirtualFree(t, 0, MEM_RELEASE); return -1; }
        at[0] = (uint16_t)(count[0] + BARS[i].first); at[1] = BARS[i].n; memcpy(t + GROUP_SIZE * g + 24 + 16 * s, at, 4);
    }
    count[0] = count[1] = count[0] + N_POINT; pts = t + size;
    if (!put8(line + 0x78, &pts) || !put8(line + 0x70, count) || !put8(line + 0xa8, &t)) return -1;          /* in this order: a longer list first, then how long, then the table that needs it */
    g_line = line; g_points = pts; g_table = t; return 1;
}
static void glow(uint8_t *b) {          /* again and again: the game may read its list anew */
    static int told = 0, bad = 0; char t[120]; int r; if (bad) return;
    r = points(b); if (r == 1 && told < 8) ++told, snprintf(t, sizeof t, "points of light: %d for %d lamps", N_POINT, N_BAR), say(t);
    if (r < 0) bad = 1, say("points of light: the car's line isn't what we know, nothing touched: only the few of the list");
}
#endif
/* ---- registering */
#ifdef NAME
typedef struct { uint32_t text; const char *words; } Word;
#include NAME          /* ITEM, LIKE; static const Word WORDS[] */
enum { PRICES = 0xabb9aa8, ROW = 40, COST = 48, N_WORDS = sizeof WORDS / sizeof *WORDS };
/* where the item's row is in one of the two sorted lists (+30: what it costs, +60: what shops take). 0: not there */
static uint8_t *price_row(const uint8_t *db, int list, uint32_t item) {
    uint8_t *rows; uint16_t n; uint32_t lo = 0, hi, k; if (!peek(db + list, &rows, 8) || !peek(db + list + 8, &n, 2)) return NULL;
    for (hi = n; lo < hi;) { const uint32_t m = (lo + hi) / 2; if (!peek(rows + (size_t)ROW * m, &k, 4)) return NULL; if (k < item) lo = m + 1; else hi = m; }
    return lo < n && peek(rows + (size_t)ROW * lo, &k, 4) && k == item ? rows + (size_t)ROW * lo : NULL;
}
typedef struct { uint8_t *at; uint16_t n, room; } Costs;
/* one price: its kind, and the amount of money (0: none) */
static int price(const uint8_t *cost, uint32_t *kind, uint32_t *money) { uint8_t *p; uint16_t n; uint32_t m[2] = {0, 0}; if (!peek(cost, kind, 4) || !peek(cost + 16, &p, 8) || !peek(cost + 24, &n, 2) || (n && !peek(p, m, 8))) return 0; *money = m[1]; return 1; }
/* 1: ours has the other's list now; 2: had it already; 0: not (yet); -1: not what we know */
static int same_prices(const uint8_t *db, int list, uint32_t wanted) {
    uint8_t *a = price_row(db, list, ITEM), *b = price_row(db, list, LIKE); Costs x, y; uint32_t k, m, k2, m2; int i, j, has = 0; SIZE_T w; if (!a || !b) return -1;
    if (!peek(a + 24, &x, 12) || !peek(b + 24, &y, 12)) return -1;
    if (x.at == y.at && x.n == y.n) return 2;
    if (!x.n || x.n >= y.n || y.n > 32) return -1;
    for (i = 0; i < x.n; ++i) { if (!price(x.at + COST * i, &k, &m)) return -1; for (j = 0; j < y.n; ++j) if (price(y.at + COST * j, &k2, &m2) && k2 == k && m2 == m) break; if (j == y.n) return -1; }
    for (j = 0; j < y.n; ++j) has |= price(y.at + COST * j, &k2, &m2) && k2 == wanted && m2; if (!has) return -1;
    /* the longer list first, then how many: whoever reads in between sees a list of the right length or a shorter one */
    return WriteProcessMemory(GetCurrentProcess(), a + 24, &y.at, 8, &w) && w == 8 && WriteProcessMemory(GetCurrentProcess(), a + 32, &y.n, 4, &w) && w == 4;
}
static void prices(uint8_t *b) {          /* once a second */
    static int told = 0, bad = 0; uint8_t *db; int r, q; if (!peek(b + PRICES, &db, 8) || !db) return;
    r = same_prices(db, 0x30, 0xf84593a4); q = same_prices(db, 0x60, 0xb5a20449);
    if ((r == 1 || q == 1) && told < 8) ++told, say(r > 0 && q > 0 ? "registering: the car's item has its price now, and the one for Scooter Bros" : "registering: only one of the two prices could be set");
    if ((r < 0 || q < 0) && ++bad == 60) say("registering: the game's table of prices isn't what we know, nothing touched: the car can't be registered");
}
/* the words. Only from a script of the hook: it is the hook that knows when the game's texts may be touched */
/* ---- mod shops */
enum { CATALOGUE = 0xabb75a0, ITEM_ROW = 0x68, KIND_ROW = 56 };
static uint8_t *find_row(const uint8_t *db, int list, int size, uint32_t key) {          /* both lists are sorted by the first number */
    uint8_t *at; uint16_t n; int lo = 0, hi, m; uint32_t k; if (!peek(db + list, &at, 8) || !peek(db + list + 8, &n, 2) || !at) return NULL;
    for (hi = n; lo < hi;) { m = (lo + hi) / 2; if (!peek(at + size * m, &k, 4)) return NULL; if (k == key) return at + size * m; if (k < key) lo = m + 1; else hi = m; }
    return NULL;
}
/* 1 done now, 0 was so already, -1 not what we know, -2 not read in yet */
static int same_slots(uint8_t *b) {
    uint8_t *db, *i, *j, *a, *c, *p, *r; uint32_t ka, kc, last = 0, one[3], x[2], y[2]; struct { uint8_t *at; uint16_t n, room; uint32_t more; } s, t, u, v; SIZE_T w; int q;
    if (!peek(b + CATALOGUE, &db, 8) || !db || !peek(db + 0x58, &i, 8) || !i) return -2;
    if (!(i = find_row(db, 0x58, ITEM_ROW, ITEM)) || !(j = find_row(db, 0x58, ITEM_ROW, FROM)) || !peek(i + 0x14, &ka, 4) || !peek(j + 0x14, &kc, 4) || !(a = find_row(db, 8, KIND_ROW, ka)) || !(c = find_row(db, 8, KIND_ROW, kc))) return -1;
    if (!peek(i + 8, &p, 8) || !peek(j + 8, &r, 8) || (p && p != a) || (r && r != c)) return -1;          /* the game's own way from an item to its kind, once it has made it: has to end at the same place */
    if (!peek(a + 0x18, &s, 16) || !peek(c + 0x18, &t, 16)) return -1;
    if (s.at == t.at && s.n == t.n) return 0;
    if (t.n < 60 || t.n > 400 || s.n >= t.n || t.room < t.n) return -1;
    for (q = 0; q < t.n; ++q) { if (!peek(t.at + 12 * q, one, 12) || one[0] <= last || one[2] != 0xffffffffu) return -1; last = one[0]; }
    if (!peek(a + 8, &u, 16) || !peek(c + 8, &v, 16) || u.n != 1 || v.n != 1 || !peek(u.at, x, 8) || !peek(v.at, y, 8) || x[0] != y[0] || x[1] != y[1]) return -1;          /* the same place in the player's hands */
    return WriteProcessMemory(GetCurrentProcess(), a + 0x18, &t.at, 8, &w) && WriteProcessMemory(GetCurrentProcess(), a + 0x20, &t.n, 4, &w) ? 1 : -1;          /* the place first: for a moment the old number of the new slots, no harm */
}
static int slots(uint8_t *b) {          /* again and again; 1: they are right */
    static int told = 0, bad = 0; static DWORD since = 0; const int r = same_slots(b);
    if (r == 1 && told < 8) ++told, say("mod shops: the car's item has the slots for parts now");
    if (r != -1) since = 0; else if (!since) since = GetTickCount() | 1;          /* while it is being read in it may look odd for a moment */
    if (r == -1 && !bad && (int32_t)(GetTickCount() - since) > 60000) bad = 1, say("mod shops: the game's catalogue isn't what we know, nothing touched: shops will say 'sold out'");
    return r >= 0;
}
/* ViceHook and VISE both bring a ViceHook.dll. If both are there only one of them runs scripts, so the car signs up with each and the first that runs it is used */
typedef struct { HMODULE module; void (*scriptRegister)(HMODULE, void (*)(void)); void (*scriptWait)(DWORD); BOOL (*textLabelSet)(uint32_t, const char *); } Hook;
static Hook g_hook, g_hooks[4]; static int g_named; static HMODULE g_self; static volatile LONG g_runs = -1;          /* g_named: how many hooks have it; g_runs: the one that runs it */
#ifdef PARK
#include "car_park.h"
#endif
/* our own work, for reports: how long it took on average and at worst, a minute after the start and then every ten */
typedef struct { const char *what; double sum, worst; int n, told; LARGE_INTEGER a; ULONGLONG since; } Clock;
static void clock_on(Clock *c) { if (!c->since) c->since = GetTickCount64(); QueryPerformanceCounter(&c->a); }
static void clock_off(Clock *c) {
    LARGE_INTEGER b, f; double ms; char t[160]; QueryPerformanceCounter(&b); QueryPerformanceFrequency(&f); ms = 1e3 * (double)(b.QuadPart - c->a.QuadPart) / (double)f.QuadPart; c->sum += ms; ++c->n; if (ms > c->worst) c->worst = ms;
    if (GetTickCount64() - c->since < (c->told ? 600000u : 60000u)) return;
    snprintf(t, sizeof t, "our work, %s: %.3f ms a time, %.2f ms at worst, %d times in %.0f s", c->what, c->sum / c->n, c->worst, c->n, (double)(GetTickCount64() - c->since) / 1e3); say(t); c->told = 1; c->sum = c->worst = 0; c->n = 0; c->since = GetTickCount64();
}
static void name_script(int which) {
    static Clock clock = {"in the game's thread"};
    int i, had = -1, n; const Hook h = g_hooks[which]; if (InterlockedCompareExchange(&g_runs, which, -1) != -1) for (;;) h.scriptWait(60000);          /* the other one already runs it */
    g_hook = h;
#ifdef PARK
#define GET(f) P.f = (void *)GetProcAddress(h.module, #f)
    GET(nativeInit); GET(nativePush64); GET(nativeCall); GET(nativeExists); GET(spawnVehicle); GET(worldGetAll); GET(mapMarkerAdd);
#endif
    if (!h.textLabelSet) say("names: this ViceHook can't change texts (needs 0.16.0): the car has the names of the texts it borrows");
    for (;;) {
        clock_on(&clock); if (h.textLabelSet) { for (i = n = 0; i < N_WORDS; ++i) n += h.textLabelSet(WORDS[i].text, WORDS[i].words) != 0; if (n != had && !(had > n)) { char t[96]; snprintf(t, sizeof t, "names: %d of %d taken by the hook", n, N_WORDS); say(t); had = n; } }
#ifdef PARK
        park();
#endif
        clock_off(&clock);
        h.scriptWait(500);
    }
}
static void script0(void) { name_script(0); }
static void script1(void) { name_script(1); }
static void script2(void) { name_script(2); }
static void script3(void) { name_script(3); }
static void names(void) {          /* asked again and again: a hook may come later */
    static void (*const run[])(void) = {script0, script1, script2, script3}; static HMODULE all[2048]; DWORD n = 0, k; if (g_runs >= 0 || !K32EnumProcessModules(GetCurrentProcess(), all, sizeof all, &n)) return;
    for (k = 0; k < n / sizeof *all && k < 2048 && g_named < 4; ++k) {
        char name[MAX_PATH]; int i; Hook *h = &g_hooks[g_named]; if (!K32GetModuleBaseNameA(GetCurrentProcess(), all[k], name, MAX_PATH) || lstrcmpiA(name, "ViceHook.dll")) continue;
        for (i = 0; i < g_named && g_hooks[i].module != all[k]; ++i) ;
        if (i < g_named) continue;
        h->module = all[k]; h->scriptRegister = (void *)GetProcAddress(all[k], "scriptRegister"); h->scriptWait = (void *)GetProcAddress(all[k], "scriptWait"); h->textLabelSet = (void *)GetProcAddress(all[k], "textLabelSet"); ++g_named;
        if (!h->scriptRegister || !h->scriptWait) { say("names: a ViceHook.dll that runs no scripts"); continue; }
        h->scriptRegister(g_self, run[g_named - 1]);
    }
}
#endif
/* ---- sound. rcx: the car's sound object, edx: the default name */
static uint8_t *stub(uint8_t *near_, uint32_t sound, const uint8_t *next) {
    static const uint8_t code[] = {0x48, 0x8b, 0x81, 0xb0, 0, 0, 0,                         /* mov rax,[rcx+b0]   the vehicle */
                                   0x48, 0x85, 0xc0, 0x74, 0x25,                               /* none: out */
                                   0x48, 0x8b, 0x40, 0x20,                                     /* mov rax,[rax+20]   its model */
                                   0x48, 0x85, 0xc0, 0x74, 0x1c,                               /* none: out */
                                   0x49, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0,                         /* mov r8, CAR        at 23 */
                                   0x4c, 0x39, 0x40, 0x60,                                     /* cmp [rax+60], r8   the model's name */
                                   0x75, 0x05,                                                 /* another car: out */
                                   0xba, 0, 0, 0, 0,                                           /* mov edx, sound     at 38 */
                                   0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
                                   0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};            /* jmp next           at 55 */
    uint8_t *m = room(near_); const uint64_t car = CAR, to = (uint64_t)next; DWORD old;
    if (!m) return NULL;
    memcpy(m, code, sizeof code); memcpy(m + 23, &car, 8); memcpy(m + 38, &sound, 4); memcpy(m + 55, &to, 8);
    if (!VirtualProtect(m, 4096, PAGE_EXECUTE_READ, &old)) { VirtualFree(m, 0, MEM_RELEASE); return NULL; }
    FlushInstructionCache(GetCurrentProcess(), m, 4096); return m;
}
static uint8_t *game(void) {          /* where the game lies: asked of ViceHook (or VISE's), else the program itself */
    static const char *const names[] = {"ViceHook.dll", "game_scarlett_master.exe", NULL}; int i;
    for (i = 0; i < 3; ++i) {
        HMODULE m = GetModuleHandleA(names[i]); uint8_t *b = (uint8_t *)m, there[sizeof HERE]; if (!m) continue;
        if (!i) { void *(*f)(void) = (void *(*)(void))(void *)GetProcAddress(m, "getGameBase"); b = f ? f() : NULL; }
        if (b && peek(b + ASK, there, sizeof there) && !memcmp(there, HERE, DEFAULT_AT) && !memcmp(there + DEFAULT_AT + 4, HERE + DEFAULT_AT + 4, sizeof there - DEFAULT_AT - 4)) return b;
    }
    return NULL;
}
static void sound(uint8_t *b, const char *ini) {
    char like[64], t[200]; uint8_t *m; DWORD old, tmp; int64_t far_; int32_t next; int tries, done;
    GetPrivateProfileStringA("sound", "like", "schafters", like, sizeof like, ini); if (!like[0] || !lstrcmpiA(like, "off")) { say("sound: switched off"); return; }
    if ((uintptr_t)(b + CALL + 1) & 3) { say("sound: too far away"); return; }
    for (tries = 0;; ++tries) {          /* another car's copy may be at it in the same moment: ours only goes in if the call still leads where ours goes on to */
        memcpy(&next, b + CALL + 1, 4); if (!(m = stub(b + CALL, name_code(like), b + CALL + 5 + next))) { say("sound: no room near the game"); return; }
        far_ = m - (b + CALL + 5); if (far_ != (int32_t)far_) { say("sound: too far away"); return; }
        if (!VirtualProtect(b + CALL, 5, PAGE_EXECUTE_READWRITE, &old)) { say("sound: the game's code can't be changed here"); return; }
        done = InterlockedCompareExchange((volatile LONG *)(b + CALL + 1), (LONG)far_, (LONG)next) == (LONG)next; VirtualProtect(b + CALL, 5, old, &tmp); FlushInstructionCache(GetCurrentProcess(), b + CALL, 5);
        if (done) break;
        VirtualFree(m, 0, MEM_RELEASE); if (tries == 20) { say("sound: the code keeps changing"); return; }
    }
    snprintf(t, sizeof t, "sound: like %s (%08X)", like, (unsigned)name_code(like)); say(t);
}
#ifdef ROOFS
static int g_roofs;
#endif
static DWORD WINAPI start(LPVOID x) {
    char ini[MAX_PATH + 8], t[80]; uint8_t *b = NULL; int i; (void)x; snprintf(ini, sizeof ini, "%s.ini", g_path);
    for (i = 0; i < 12000 && !(b = game()); ++i) Sleep(10);          /* two minutes, from the game's start. Every 10 ms: the list of displays is read half a second after this file is loaded */
    if (!b) { say("the game's code isn't what it was read from, nothing touched: default sound, no needles"); return 0; }
#ifdef ROOFS
    if (!g_roofs) roofs(b);
#endif
#ifdef SPOILER
    { const char *no; const int on = GetPrivateProfileIntA("spoiler", "on", 1, ini); sp_cars[0] = own_spoiler; sp_cars[0].car = CAR; if (!on) sp_cars[0].cruise = sp_cars[0].brake = 0; sp_n = 1;          /* ours too when it is off: the game would lift it by 14 cm */ no = sp_install(b); snprintf(t, sizeof t, "spoiler: %s", no ? no : on ? "moves with the speed" : "stays down"); say(t); }
#endif
    if (GetPrivateProfileIntA("gauges", "on", 1, ini)) gauges(b); else say("gauges: switched off");
#ifdef LIGHTS
    if (GetPrivateProfileIntA("lights", "on", 1, ini)) lights(b, ini); else say("lights: switched off");
#endif
#ifdef ROOFS
    Sleep(1000);          /* an older copy of this file (GT63 1.0) only knows the untouched call: let it go first */
#endif
    sound(b, ini); snprintf(t, sizeof t, "ready after %.2f s", i / 100.); say(t);
#ifdef PARK
    park_settings(ini);
#endif
#ifdef NAME
    for (i = 0; i < 6000 && !slots(b); ++i) {
#ifdef GLOW
        glow(b);
#endif
        Sleep(20);
    }          /* before a save is read */
    for (i = 0;; ++i) { static Clock clock = {"beside it"}; clock_on(&clock); slots(b); prices(b);
#ifdef SPOILER
        { const char *s = sp_told(); char l[300]; if (s) { snprintf(l, sizeof l, "spoiler: %s", s); say(l); } }
#endif
#ifdef GLOW
        glow(b);
#endif
        clock_off(&clock); if (i < 300) names(); if (i == 300 && g_runs < 0) say(g_named ? "names: the hook never ran the script: borrowed names, no parked car" : "names: no ViceHook.dll: borrowed names, no parked car"); Sleep(1000); }
#endif
    return 0;
}
BOOL WINAPI DllMain(HINSTANCE self, DWORD why, LPVOID x) {
    char *dot, p[MAX_PATH + 8]; HANDLE t; DWORD n; (void)x; if (why != DLL_PROCESS_ATTACH) return TRUE;
    DisableThreadLibraryCalls(self); n = GetModuleFileNameA(self, g_path, MAX_PATH); if (!n || n >= MAX_PATH) return TRUE;
    if ((dot = strrchr(g_path, '.'))) *dot = 0;
#ifdef NAME
    g_self = self;
#endif
    snprintf(p, sizeof p, "%s.log", g_path); DeleteFileA(p);
#ifdef ROOFS
    { uint8_t *b = game(); if (b) { roofs(b); g_roofs = 1; } }          /* before the game runs on */
#endif
    if ((t = CreateThread(NULL, 0, start, NULL, 0, NULL))) CloseHandle(t);
    return TRUE;
}
