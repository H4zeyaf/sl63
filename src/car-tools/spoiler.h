/* A rear spoiler that moves, for add-on cars. Taken in by car_plugin.c and by Valet's features.c.

   The game (1.0.2.1) has a part for this that it no longer runs: a car whose skeleton has joints named `spoiler` and `struts` gets it (made at 1747870, 40 bytes: +10 the car, +18 how far it is up,
   +1c the struts, +20 its tilt in radians, +24 1 = works), and there is a function that moves it (25112b0), but nothing calls that: it stands in a place of the part's table of functions, the 23rd, that
   is only called on two other kinds of parts (SL63 build 13: the spoiler never moved). Its place for every frame, the 8th, is empty (54b52d0 goes over a car's parts and passes it by).
   Ours goes there. The spoiler turns about its own joint, at the car's own speeds and angles; the game's own would lift it by 14 cm as well.
   All that is changed is two addresses in that table, which only parts of this kind use. The 4th place is run later in the frame: there the joint is put where it should be once more.

   Before including: peek(from, to, bytes) reads without crashing. Then sp_install(game) once, and sp_told() for the log. */
#include <math.h>
typedef struct { uint64_t car; int parent; float at[3]; float cruise, brake, up, down, air; } SpCar;          /* the joint it hangs on, its place there (metres), angles in radians, speeds in m/s: up from, down below, brake position from */
#define SP_TABLE 0x61f8b90          /* the part's functions */
#define SP_ROW (SP_TABLE + 0x38)          /* every frame */
#define SP_LATE (SP_TABLE + 0x18)          /* every frame, later */
#define SP_KIND 0x25112a0          /* the 9th: what kind of part. To know the table by */
#define SP_MOVE 0x25112b0
static const uint8_t SP_WAS[] = {0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x18, 0x01, 0, 0};
static const struct { uint32_t at; uint8_t was[8]; } SP_USES[] = {          /* what is called: all as read, or nothing is touched */
    {0x554b30, {0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec}}, {0x40a9890, {0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48}}, {0x2511920, {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54}},
    {0x26db50, {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54}}, {0x4eb3750, {0x48, 0x83, 0xec, 0x28, 0xe8, 0x27, 0, 0}}, {0x4ec2d10, {0x89, 0xc8, 0x25, 0, 0, 0x3e, 0, 0x3d}},
    {0x4fcf970, {0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89}}, {0x4551d20, {0x41, 0x89, 0xd0, 0xba, 5, 0, 0, 0}}, {0x4551d30, {0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60, 0x8a}}, {0x4551fb0, {0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60, 0x8a}}, {0x4e25990, {0xb8, 0x11, 5, 0, 0, 0x48, 0x8d, 0x15}}};
static uint8_t *sp_b; static void (*sp_next)(uint8_t *, float), (*sp_next_late)(uint8_t *); static SpCar sp_cars[16]; static int sp_n; static volatile LONG sp_state, sp_runs; static volatile float sp_fast, sp_most;          /* for the log, see sp_told */
enum { SP_RUNS = 1, SP_NO_JOINT = 2, SP_NO_BODY = 4, SP_OFF = 8, SP_NO_DRIVER = 16, SP_HELD = 32, SP_FAST = 64, SP_NO_PLACE = 128, SP_TURNED = 256 };
static void sp_note(LONG bit) { if (!(sp_state & bit)) InterlockedOr(&sp_state, bit); }
#define SP_CALL(rva, type) ((type)(void *)(sp_b + (rva)))
static float sp_to(float v, float to, float step) { return v < to ? (v + step < to ? v + step : to) : (v - step > to ? v - step : to); }
/* where it should be. part +18: 1 = up */
static float sp_wanted(const SpCar *c, float *up, float speed, int forward, float pedal) {
    if (!forward || speed < c->down) *up = 0; else if (speed >= c->up) *up = 1;
    return forward && pedal > .3f && speed >= c->air ? c->brake : *up > .5f ? c->cruise : 0;
}
/* the joint's place in the car: its parent's, the spoiler's own place there, turned back by `tilt` about the car's width. Rows: right, forward, up, place */
static void sp_place(const SpCar *c, const float p[16], float tilt, float m[16]) {
    const float s = sinf(-tilt), k = cosf(-tilt); int i;
    for (i = 0; i < 3; ++i) { m[i] = p[i]; m[4 + i] = p[4 + i] * k + p[8 + i] * s; m[8 + i] = p[8 + i] * k - p[4 + i] * s; m[12 + i] = p[12 + i] + c->at[0] * p[i] + c->at[1] * p[4 + i] + c->at[2] * p[8 + i]; }
}
static const SpCar *sp_car(const uint8_t *veh) {
    uint8_t *model; uint64_t name; int i; if (!veh || !(model = *(uint8_t **)(veh + 0x20))) return NULL;
    name = *(uint64_t *)(model + 0x60); for (i = 0; i < sp_n; ++i) if (sp_cars[i].car == name) return &sp_cars[i];
    return NULL;
}
static int sp_joint(const uint8_t *veh) { return *(int16_t *)(**(uint8_t ***)(*(uint8_t **)(veh + 0x20) + 0xf8) + 0x27c); }
/* put the joint there and hand it on to what hangs on it */
static void sp_put(const SpCar *c, uint8_t *veh, int joint, float tilt) {
    _Alignas(16) float m[16], p[16]; void **who = ((void **(*)(void *))(*(void ***)veh)[0x98 / 8])(veh); if (!who || !*who) { sp_note(SP_NO_PLACE); return; }
    memset(p, 0, sizeof p); memset(m, 0, sizeof m); SP_CALL(0x554b30, void (*)(void *, int, float *))(who, joint, m); SP_CALL(0x554b30, void (*)(void *, int, float *))(who, c->parent, p);
    sp_place(c, p, tilt, m); SP_CALL(0x40a9890, void (*)(void *, int, float *))(who, joint, m); SP_CALL(0x2511920, void (*)(void *, int, void *))(*who, joint, *who);
    if (tilt) sp_note(SP_TURNED);
}
static void sp_move(uint8_t *part, float seconds) {
    uint8_t *veh = *(uint8_t **)(part + 0x10), *inst; const SpCar *c = sp_car(veh); int joint; uint32_t id; float *up = (float *)(part + 0x18), *tilt = (float *)(part + 0x20), was = *tilt, dt = seconds, want = 0, step; void *body; uint32_t *told = (uint32_t *)(part + 0x1c), tell; _Alignas(16) float v[4], pedals[8];
    sp_next(part, seconds); if (!c) return;
    sp_note(SP_RUNS); ++sp_runs; id = *(uint32_t *)(veh + 0x9c); joint = sp_joint(veh); if (joint < 0) { sp_note(SP_NO_JOINT); return; }
    inst = SP_CALL(0x4e25990, uint8_t *(*)(uint32_t))(id); if (!inst || !(inst = *(uint8_t **)(inst + 0x18)) || !*(void **)(inst + 0x170)) { sp_note(SP_NO_BODY); return; }          /* far away: no joints to turn */
    if (!(body = *(void **)(veh + 0x38))) { sp_note(SP_NO_BODY); return; }          /* being loaded */
    if (part[0x24] != 1) sp_note(SP_OFF);          /* the game thinks it broken: only told in the log, a knock does not stop it */
    {
        float speed; int on; memset(v, 0, sizeof v); memset(pedals, 0, sizeof pedals);
        SP_CALL(0x26db50, void (*)(float *, void *, uint32_t))(v, body, 0x1bc00);          /* where it goes first, then whose: the other way round it writes over the body (build 05 of Valet: crash while loading) */ speed = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); on = SP_CALL(0x4eb3750, void *(*)(uint32_t))(id) != NULL;
        if (on) { uint8_t *d = SP_CALL(0x4ec2d10, uint8_t *(*)(uint32_t))(id); if (d) SP_CALL(0x4fcf970, void (*)(void *, float *))(d, pedals); } else sp_note(SP_NO_DRIVER);
        { const float *f = (const float *)(veh + 0x50); want = sp_wanted(c, up, speed, on && v[0] * f[0] + v[1] * f[1] + v[2] * f[2] > .8f, pedals[4]); }
        if (speed > sp_fast) sp_fast = speed;
        if (speed >= c->up) sp_note(SP_FAST);
    }
    if (((uint8_t (*)(void *, int))(*(void ***)veh)[0x480 / 8])(veh, 0)) { sp_note(SP_HELD); SP_CALL(0x4551d20, void (*)(void *, int))(veh, 1); return; }          /* as the game's own does */
    SP_CALL(0x4551d20, void (*)(void *, int))(veh, 0);
    if (!(dt > 0)) dt = 0;
    if (dt > .1f) dt = .1f;
    step = (want > c->cruise + .001f || was > c->cruise + .001f ? 1.6f : .30f) * dt; *tilt = sp_to(was, want, step); if (*tilt > sp_most) sp_most = *tilt;          /* folding out takes about a second; the brake position is there at once */
    {          /* the motor: 1 up, 3 down, 2 and 0 at rest. The flap: 0 and 2 on its way, 1 and 3 at rest. Only told when it changes (+1c, 0 in a new part): each one is an event for the sound */
        const int air = want > c->cruise + .001f, quick = air || was > c->cruise + .001f, motor = *tilt != want ? (want > was ? 1 : 3) : want > 0 ? 2 : 0, flap = quick && *tilt != want ? 2 * !air : 2 * !air + 1;
        tell = 0x100 | (uint32_t)motor << 4 | (uint32_t)flap; if (!*told && !motor) *told = tell;          /* new and lying flat: nothing to hear */
        if (*told != tell) { *told = tell; SP_CALL(0x4551d30, void (*)(void *, int))(veh, motor); SP_CALL(0x4551fb0, void (*)(void *, int))(veh, flap); }
    }
    if (*tilt != 0 || was != 0) sp_put(c, veh, joint, *tilt);          /* else it lies flat and lay flat: it goes with the lid by itself */
}
static void sp_late(uint8_t *part) {
    uint8_t *veh = *(uint8_t **)(part + 0x10), *inst; const SpCar *c = sp_car(veh); const float tilt = *(float *)(part + 0x20); int joint; sp_next_late(part);
    if (!c || tilt == 0 || (joint = sp_joint(veh)) < 0 || !(inst = SP_CALL(0x4e25990, uint8_t *(*)(uint32_t))(*(uint32_t *)(veh + 0x9c))) || !(inst = *(uint8_t **)(inst + 0x18)) || !*(void **)(inst + 0x170)) return;
    sp_put(c, veh, joint, tilt);
}
/* one line for the log whenever something new was seen, else NULL. Ask once a second or so */
static const char *sp_told(void) {
    static LONG said = 0; static int lines = 0; static char t[240]; const LONG now = sp_state; if (now == said || lines >= 12) return NULL;
    said = now; ++lines; snprintf(t, sizeof t, "run by the game %ld times, fastest %.0f km/h, tilted up to %.1f degrees%s%s%s%s%s%s%s%s", (long)sp_runs, sp_fast * 3.6f, sp_most * 57.29578f, now & SP_NO_JOINT ? ", NO JOINT" : "", now & SP_NO_BODY ? ", far away for a time" : "", now & SP_OFF ? ", switched off by the game" : "", now & SP_NO_DRIVER ? ", without a driver for a time" : "",
        now & SP_HELD ? ", held by the game for a time" : "", now & SP_FAST ? ", was fast enough" : "", now & SP_NO_PLACE ? ", NO PLACE TO WRITE" : "", now & SP_TURNED ? ", joint turned" : ""); return t;
}
static const char *sp_swap(void **row, void *ours, void **before) {
    void *was; DWORD old, tmp; int tries, done;
    for (tries = 0; tries < 20; ++tries) {          /* another car's copy may be at it in the same moment: whoever comes second goes on to the first */
        if (!peek(row, &was, 8) || !was) return "no table";
        *before = was; if (!VirtualProtect(row, 8, PAGE_READWRITE, &old)) return "the table can't be changed here";
        done = InterlockedCompareExchangePointer(row, ours, was) == was; VirtualProtect(row, 8, old, &tmp); if (done) return NULL;
    }
    return "the table keeps changing";
}
static const char *sp_install(uint8_t *b) {          /* NULL: done, else why not */
    uint8_t there[16]; void *kind; size_t i; const char *no; static const char other[] = "the game's code isn't what it was read from, nothing touched";
    if (!peek(b + SP_MOVE, there, sizeof SP_WAS) || memcmp(there, SP_WAS, sizeof SP_WAS) || !peek(b + SP_TABLE + 0x40, &kind, 8) || kind != b + SP_KIND) return other;
    for (i = 0; i < sizeof SP_USES / sizeof *SP_USES; ++i) if (!peek(b + SP_USES[i].at, there, 8) || memcmp(there, SP_USES[i].was, 8)) return other;
    sp_b = b; if ((no = sp_swap((void **)(b + SP_LATE), (void *)sp_late, (void **)&sp_next_late))) return no;
    return sp_swap((void **)(b + SP_ROW), (void *)sp_move, (void **)&sp_next);
}
