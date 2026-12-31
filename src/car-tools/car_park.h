/* car_plugin.c with -DPARK="park.h": the car stands parked at one place of the map, so nobody needs a menu to get one. The R8's way (r8_versions.cpp, parked(): seen in the game with nine places), without its versions:
   this car is not dressed after it was made, so it can't lose its light jobs that way.
   Come near and it is put in the first free bay; drive or push it out and it is yours, the bay is filled again later; drive on without it and it goes back to the game, which takes it away like any car of the traffic.
   Nothing is ever deleted by hand: DELETE_VEHICLE has crashed the game on cars a script doesn't own.
   park.h: #define PARK_WHERE "..." and static const Bay BAYS[] = {{x, y, z, degrees}, ...}, real bays from the map (map-places/). Settings: <car>.ini, [parked] on, minutes, markers. */
typedef struct { uint64_t a, b; } Entity; typedef struct { float x, y, z, w; } Spot; typedef struct { float x, y, z, h; } Bay;
#include PARK
#include <math.h>
enum { N_BAYS = sizeof BAYS / sizeof *BAYS, N_CARS = 1024 };
static struct {
    void (*nativeInit)(uint64_t); void (*nativePush64)(uint64_t); uint64_t *(*nativeCall)(void); BOOL (*nativeExists)(uint64_t);
    BOOL (*spawnVehicle)(uint64_t, Spot, float, Entity *); int (*worldGetAll)(int, Entity *, int); int (*mapMarkerAdd)(Spot, uint32_t);
} P;
#define PLAYER_PED_ID 0x6471F11FF69D8A77ull
#define VEHICLE_USED 0xE5D157829F6B52FEull
#define IN_VEHICLE 0xE2DA35F466854298ull
#define EXISTS 0xD1F0E9882BD42914ull
#define MODEL_OF 0x6DEF2C9A2589560Cull
#define COORDS 0x6C660BB25792A0F9ull
#define IS_DEAD 0x18AFB44582A4E077ull
#define FREEZE 0x294E68AB82610485ull
#define ON_GROUND 0xFE1F80AD8D9CCCDAull
#define NOT_NEEDED 0xE9D4698BB68E2D07ull
#define LOCKED 0xF8A2AA2669087595ull
#define NEEDS_KEYS 0xE0EF4FFB6A7C23C7ull
#define HOTWIRE 0xEF7185CF3B34C7C6ull
#define DIRT 0x116EA2F58A73CB9Full
#define HEADING_OF 0x91D0AAF83DCF226Aull
static const uint64_t PARK_NEEDS[] = {PLAYER_PED_ID, VEHICLE_USED, IN_VEHICLE, EXISTS, MODEL_OF, COORDS, IS_DEAD, FREEZE, ON_GROUND, NOT_NEEDED, LOCKED, NEEDS_KEYS, HOTWIRE, DIRT, HEADING_OF};
static int g_park = 1, g_minutes = 20, g_settle = 8, g_markers = 0;
static void park_settings(const char *ini) {
    g_park = GetPrivateProfileIntA("parked", "on", 1, ini) != 0; g_minutes = GetPrivateProfileIntA("parked", "minutes", 20, ini); g_settle = GetPrivateProfileIntA("parked", "settle", 8, ini); g_markers = GetPrivateProfileIntA("parked", "markers", 0, ini) != 0;
    if (g_minutes < 0 || g_minutes > 1440) g_minutes = 20;
    if (g_settle < 0 || g_settle > 120) g_settle = 8;
}
/* a native about an entity (or none: e NULL) with up to three more numbers */
static uint64_t *ask(uint64_t id, const Entity *e, int n, uint64_t x, uint64_t y, uint64_t z) {
    P.nativeInit(id); if (e) P.nativePush64(e->a), P.nativePush64(e->b);
    if (n > 0) P.nativePush64(x);
    if (n > 1) P.nativePush64(y);
    if (n > 2) P.nativePush64(z);
    return P.nativeCall();
}
static Entity entity(const uint64_t *r) { Entity e = {r[0], r[1]}; return e; }
static int is(const Entity *e) { return e->a || e->b; }
static int same(const Entity *e, const Entity *f) { return e->a == f->a && e->b == f->b; }
static int there(const Entity *e) { return is(e) && (ask(EXISTS, e, 0, 0, 0, 0)[0] & 0xff); }
static int dead(const Entity *e) { return (ask(IS_DEAD, e, 0, 0, 0, 0)[0] & 0xff) != 0; }
static Spot where(const Entity *e) { Spot s; memcpy(&s, ask(COORDS, e, 1, 0, 0, 0), 16); return s; }
static float flat(const Spot *s, const Bay *b) { const float x = s->x - b->x, y = s->y - b->y; return sqrtf(x * x + y * y); }
static float rad(float d) { d = fmodf(d + 540, 360) - 180; return d * 3.14159265f / 180; }          /* the game's headings are radians, from -pi to pi */
/* metres. BESIDE, ALONG: a car whose middle is nearer than that to a bay's, across and along the bay, stands in it. Not a circle: bays lie 2.9 to 3.2 m apart, and with a circle of 2.8 every car next door that stood a bit askew
   counted too. Build 26 found "no free bay" in a row of three, said nothing, and there was no car (29 December 2026) */
static const float COMING = 170, LEAVE = 300, GROUND = 75, AWAY = 80, BESIDE = 2.1f, ALONG = 4.8f, SEEN = 25;
static Entity g_cars[N_CARS];
/* the first free bay you don't stand at; -1: none, -2: one of ours is there already, also one that sank into the ground. Each car is asked for its place once, however many bays there are */
static int free_bay(const Spot *me, float *side, float *along) {
    char full[N_BAYS] = {0}; int i, k, n = P.worldGetAll(1, g_cars, N_CARS); *side = *along = 0;
    for (i = 0; i < n && i < N_CARS; ++i) {
        Spot s; if (!there(&g_cars[i])) continue; s = where(&g_cars[i]); if (flat(&s, &BAYS[0]) > 80) continue;
        for (k = 0; k < N_BAYS; ++k) {
            const Bay *b = &BAYS[k]; const float a = rad(b->h), x = s.x - b->x, y = s.y - b->y, up = fabsf(s.z - b->z), l = -sinf(a) * x + cosf(a) * y, q = cosf(a) * x + sinf(a) * y; if (fabsf(q) >= BESIDE || fabsf(l) >= ALONG || up >= 40) continue;
            if (ask(MODEL_OF, &g_cars[i], 0, 0, 0, 0)[0] == CAR) return -2;
            if (up < 3) { full[k] = 1; if (!k) *side = q, *along = l; }
        }
    }
    for (k = 0; k < N_BAYS; ++k) if (!full[k] && flat(me, &BAYS[k]) > SEEN) return k;
    return -1;
}
static struct { Entity car; int bay, set, fails; DWORD back, look; } g_stand;          /* back: not before that, and only once you have been away; look: not before that */
static void let_go(void) { _Alignas(16) Entity e = g_stand.car; if (there(&e)) { ask(FREEZE, &e, 1, 0, 0, 0); ask(NOT_NEEDED, NULL, 1, (uint64_t)(uintptr_t)&e, 0, 0); } memset(&g_stand.car, 0, sizeof g_stand.car); g_stand.set = 0; }
static void park_line(const char *f, ...) { static int lines = 0; char t[200]; va_list v; if (++lines > 200) return; va_start(v, f); vsnprintf(t, sizeof t, f, v); va_end(v); say(t); }
static DWORD later(DWORD t, DWORD ms) { return (t + ms) | 1; }          /* 0 says: may be filled */
static void park(void) {          /* some times a second, from the hook's script */
    static int ready = 0, marked = 0, first = 1; static Spot was; static DWORD calm = 0; const DWORD t = GetTickCount(); Entity me, mine = {0, 0}; Spot p; int i, n, bay; float d, side, along;
    if (!g_park || ready < 0) return;
    if (!ready) {
        ready = P.nativeInit && P.nativePush64 && P.nativeCall && P.nativeExists && P.spawnVehicle && P.worldGetAll ? 1 : -1; for (i = 0; ready > 0 && i < (int)(sizeof PARK_NEEDS / 8); ++i) if (!P.nativeExists(PARK_NEEDS[i])) ready = -1;
        say(ready > 0 ? "parked: on, at " PARK_WHERE : "parked: this hook or game can't park cars, none on the map"); if (ready < 0) return;
    }
    me = entity(ask(PLAYER_PED_ID, NULL, 0, 0, 0, 0)); if (!there(&me) || dead(&me)) return;
    p = where(&me); if (p.x == 0 && p.y == 0) return;
    /* While a save loads, the player stands somewhere else for a moment, and the ground isn't there yet: a car made then sinks. So nothing until you have been in one piece of the world for a while, after the start and after every leap */
    { const float x = p.x - was.x, y = p.y - was.y; if (first || x * x + y * y > 200.f * 200.f) calm = t, first = 0; was = p; if (t - calm < (DWORD)g_settle * 1000) return; }
    if (g_markers && !marked && P.mapMarkerAdd) { const Spot m = {BAYS[0].x, BAYS[0].y, BAYS[0].z, 0}; marked = 1; P.mapMarkerAdd(m, 0xFAAB68A9u); }
    if (is(&g_stand.car)) {
        const Bay *b = &BAYS[g_stand.bay]; Spot s; d = flat(&p, b);
        if (!there(&g_stand.car)) { park_line("parked: gone"); memset(&g_stand.car, 0, sizeof g_stand.car); g_stand.set = 0; g_stand.back = later(t, 60000); return; }
        if (ask(IN_VEHICLE, &me, 3, 0, 0, 0)[0] & 0xff) mine = entity(ask(VEHICLE_USED, &me, 1, 0, 0, 0));
        s = where(&g_stand.car); n = same(&mine, &g_stand.car);
        if (n || (g_stand.set && flat(&s, b) > 5) || dead(&g_stand.car)) { park_line("parked: %s", n ? "taken" : "moved or wrecked"); let_go(); g_stand.back = later(t, (DWORD)g_minutes * 60000); return; }
        if (d > LEAVE) { park_line("parked: left behind"); let_go(); g_stand.back = later(t, 5000); return; }
        if (!g_stand.set && d < GROUND) {          /* now the ground is loaded */
            float h; uint32_t u; ask(FREEZE, &g_stand.car, 1, 0, 0, 0); ask(ON_GROUND, &g_stand.car, 3, 1, 0, 1); g_stand.set = 1; u = (uint32_t)ask(HEADING_OF, &g_stand.car, 0, 0, 0, 0)[0]; memcpy(&h, &u, 4); s = where(&g_stand.car);
            park_line("parked: stands %.2f m and %.0f degrees off its bay, %.2f m above its ground", flat(&s, b), fabsf(remainderf(h - rad(b->h), 6.2831853f)) * 57.29578f, s.z - b->z);
        }
        return;
    }
    d = flat(&p, &BAYS[0]); if (g_stand.back) { if ((int32_t)(t - g_stand.back) < 0 || d < AWAY) return; g_stand.back = 0; }          /* a second one never appears before your eyes: you have to be away once its time is up */
    if (d >= COMING || fabsf(p.z - BAYS[0].z) >= 120) return;
    if (g_stand.look && (int32_t)(t - g_stand.look) < 0) return;
    bay = free_bay(&p, &side, &along);          /* asks for the list of all cars, slow with some hooks: only when a car is about to be made */
    if (bay == -2) { park_line("parked: a car of this kind stands there already"); g_stand.back = later(t, 30000); return; }
    if (bay < 0) { park_line("parked: all %d bays full (in the first one a car %.1f m beside, %.1f m along) or you stand too near, looking again", N_BAYS, side, along); g_stand.look = later(t, 5000); return; }
    { const Bay *b = &BAYS[bay]; const Spot at = {b->x, b->y, b->z + .8f, 0}; Entity c = {0, 0}; union { float f; uint32_t u; } clean = {0};
      if (!P.spawnVehicle(CAR, at, rad(b->h), &c) || !there(&c)) { g_stand.back = later(t, ++g_stand.fails > 3 ? 600000 : 20000); if (g_stand.fails < 5) park_line("parked: the game made no car"); return; }
      ask(FREEZE, &c, 1, 1, 0, 0); ask(LOCKED, &c, 1, 1, 0, 0); ask(NEEDS_KEYS, &c, 1, 0, 0, 0); ask(HOTWIRE, &c, 1, 0, 0, 0); ask(DIRT, &c, 1, clean.u, 0, 0);
      g_stand.car = c; g_stand.bay = bay; g_stand.set = g_stand.fails = 0; g_stand.look = 0; park_line("parked: made, bay %d", bay + 1); }
}
