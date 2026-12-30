// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// gratwanderung-gpu: headless load with result checking (EGL + OpenGL ES 3.1 compute) for the iGPU of Ryzen 7000 /
// 9000 (Raphael / Granite Ridge). Memory traffic through the memory controller and Infinity Fabric (complementary
// bit patterns) and ALU work (a chaotic float map in which any bit error spreads), steady or in bursts, so VSOC
// sees both maximum current and load steps. A separate program on purpose: a fault of the GPU driver must not take
// the CPU test down. Exit codes as the engine; an error is wrong data, a GL error or a lost GPU.

#define _GNU_SOURCE
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef GW_VERSION
#define GW_VERSION "unknown"
#endif

#define MAXBUF 64

static struct {
    double duration;            // seconds, 0 = until stopped
    const char *mode;           // steady, burst or mixed
    long mib;                   // memory under test
    const char *match;          // part of the renderer's name
    const char *log_path, *status_path;
    int selftest;
} g_opt = {0, "mixed", 1024, "raphael", NULL, NULL, 0};

static volatile sig_atomic_t g_stop = 0;
static FILE *g_log = NULL;
static double g_t0;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void logline(int echo, const char *fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm;
    localtime_r(&ts.tv_sec, &tm);
    double el = now() - g_t0;
    char line[1200];
    snprintf(line, sizeof line, "%02d:%02d:%02d.%03ld +%02d:%02d:%02d %s\n", tm.tm_hour, tm.tm_min, tm.tm_sec,
             ts.tv_nsec / 1000000, (int)el / 3600, (int)el / 60 % 60, (int)el % 60, msg);
    if (g_log) {
        fputs(line, g_log);
        fflush(g_log);
        fdatasync(fileno(g_log));
    }
    if (echo) fputs(line, stdout), fflush(stdout);
}

static void on_signal(int s) { (void)s; g_stop = 1; }

// ------------------------------------------------------------------ picking the iGPU

// The iGPU of Ryzen 7000 and 9000 calls itself "raphael_mendocino" in Mesa; others (the Ryzen 8000G, for example)
// have other names. A graphics card is skipped: its memory traffic does not go through the SoC.
static int is_igpu(const char *r) { return r && strcasestr(r, g_opt.match) != NULL; }

static int try_display(EGLDisplay dpy, const char **renderer) {
    if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, NULL, NULL)) return 0;
    eglBindAPI(EGL_OPENGL_ES_API);
    const EGLint cattr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, cattr);
    if (ctx != EGL_NO_CONTEXT && eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        const char *r = (const char *)glGetString(GL_RENDERER);
        if (is_igpu(r)) {
            *renderer = r;
            return 1;
        }
        logline(1, "renderer skipped (its name does not contain \"%s\"): %s", g_opt.match, r ? r : "?");
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    }
    if (ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);
    return 0;
}

// EGL devices first (one per GPU), then the default surfaceless display
static int open_igpu(const char **renderer) {
    PFNEGLGETPLATFORMDISPLAYEXTPROC gpd = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    PFNEGLQUERYDEVICESEXTPROC qd = (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
    if (!gpd) return 0;
    if (qd) {
        EGLDeviceEXT devs[16];
        EGLint n = 0;
        if (qd(16, devs, &n))
            for (int i = 0; i < n; i++)
                if (try_display(gpd(EGL_PLATFORM_DEVICE_EXT, devs[i], NULL), renderer)) return 1;
    }
    return try_display(gpd(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL), renderer);
}

// ------------------------------------------------------------------ sensors (amdgpu hwmon)

static char g_hw[512] = "";

static int file_starts_with(const char *path, const char *text) {
    char b[64] = "";
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(b, sizeof b, f) && strncmp(b, text, strlen(text)) == 0;
    fclose(f);
    return ok;
}

// Only the iGPU has the SoC rail "vddnb" (as in1); a graphics card has other labels.
static void find_hwmon(void) {
    DIR *d = opendir("/sys/class/hwmon");
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        char p[300], label[300];
        snprintf(p, sizeof p, "/sys/class/hwmon/%s/name", e->d_name);
        snprintf(label, sizeof label, "/sys/class/hwmon/%s/in1_label", e->d_name);
        if (file_starts_with(p, "amdgpu") && file_starts_with(label, "vddnb")) {
            snprintf(g_hw, sizeof g_hw, "/sys/class/hwmon/%s/", e->d_name);
            break;
        }
    }
    closedir(d);
}

static long hw(const char *file) {
    if (!g_hw[0]) return -1;
    char p[600];
    snprintf(p, sizeof p, "%s%s", g_hw, file);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    long v = -1;
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

// ------------------------------------------------------------------ shaders

static const char *MEM_SRC =
    "#version 310 es\n"
    "layout(local_size_x = 256) in;\n"
    "layout(std430, binding = 0) buffer B { uvec4 w[]; };\n"
    "layout(std430, binding = 1) buffer E { uint err; uint where; uint bad; uint pad; };\n"
    "uniform uint oldseed; uniform uint newseed; uniform uint base; uniform uint verify; uniform uint per;\n"
    "uint h(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }\n"
    "uvec4 pat(uint i, uint s) { uint a = h(i ^ s); uint b = h(a + 0x9e3779b9u); return uvec4(a, ~a, b, ~b); }\n"
    "void main() {\n"
    "  uint n = uint(w.length());\n"
    "  uint stride = gl_NumWorkGroups.x * 256u;\n"
    "  for (uint k = 0u; k < per; k++) {\n"
    "    uint i = gl_GlobalInvocationID.x + k * stride;\n"
    "    if (i >= n) break;\n"
    "    uint gi = base + i;\n"
    "    if (verify != 0u) {\n"
    "      uvec4 v = w[i]; uvec4 e = pat(gi, oldseed);\n"
    "      if (any(notEqual(v, e))) {\n"
    "        uint c = atomicAdd(err, 1u);\n"
    "        if (c == 0u) { where = gi; uvec4 x = v ^ e; bad = x.x | x.y | x.z | x.w; }\n"
    "      }\n"
    "    }\n"
    "    w[i] = pat(gi, newseed);\n"
    "  }\n"
    "}\n";

static const char *ALU_SRC =
    "#version 310 es\n"
    "layout(local_size_x = 256) in;\n"
    "layout(std430, binding = 1) buffer E { uint err; uint where; uint bad; uint pad; };\n"
    "layout(std430, binding = 2) buffer R { uint ref[1024]; };\n"
    "uniform uint iters; uniform uint record;\n"
    "void main() {\n"
    "  uint g = gl_GlobalInvocationID.x & 1023u;\n"
    "  float s = float(g) * (1.0 / 1024.0);\n"
    "  vec4 a = fract(vec4(0.11, 0.37, 0.59, 0.83) + s);\n"
    "  vec4 b = a.yzwx, c = a.zwxy, d = a.wxyz;\n"
    "  const vec4 K = vec4(3.7319, 2.9113, 3.1416, 2.7183);\n"
    "  const vec4 C = vec4(0.1234, 0.5678, 0.9012, 0.3456);\n"
    "  for (uint i = 0u; i < iters; i++) {\n"
    "    a = fract(a * K + C); b = fract(b * K.yzwx + C); c = fract(c * K.zwxy + C); d = fract(d * K.wxyz + C);\n"
    "    a = fract(a * K + b); b = fract(b * K + c); c = fract(c * K + d); d = fract(d * K + a);\n"
    "  }\n"
    "  uvec4 u = floatBitsToUint(a) ^ floatBitsToUint(b) ^ floatBitsToUint(c) ^ floatBitsToUint(d);\n"
    "  uint r = u.x ^ (u.y * 3u) ^ (u.z * 5u) ^ (u.w * 7u);\n"
    "  if (record != 0u) { if (gl_GlobalInvocationID.x < 1024u) ref[g] = r; }\n"
    "  else if (ref[g] != r) {\n"
    "    uint cnt = atomicAdd(err, 1u);\n"
    "    if (cnt == 0u) { where = 0xFFFFFFFFu; bad = r ^ ref[g]; }\n"
    "  }\n"
    "}\n";

// ------------------------------------------------------------------ state

static GLuint g_mem, g_alu, g_err, g_ref, g_buf[MAXBUF];
static GLint u_old, u_new, u_base, u_verify, u_per, u_iters, u_record;
static int g_nbuf;
static GLsizeiptr g_bufbytes;
static uint32_t g_seed[MAXBUF];
static uint32_t g_words;            // uvec4 per buffer
static GLuint g_groups, g_per;
static GLuint g_alu_groups = 64, g_alu_iters = 2048;
static uint64_t g_bytes = 0, g_alu_runs = 0, g_passes = 0;
static uint32_t g_errs = 0;
static int g_fatal = 0;
static double g_gbs = 0;                    // of the last second
static const char *g_renderer = "";
static const char *g_phase = "";            // what the load does now: steady or burst; the mode while it starts

static struct {                             // text "" = none
    char text[400];
    double at;
    const char *kind, *phase;
} g_first_error;

// ------------------------------------------------------------------ status file
// The shape the engine writes (src/status.cpp): gratwanderung-tune reads only this file and the exit code.

static void json_string(char *out, size_t cap, const char *in) {
    size_t n = 0;
    for (; *in && n + 7 < cap; in++) {
        unsigned char c = (unsigned char)*in;
        if (c == '"' || c == '\\') { out[n++] = '\\'; out[n++] = (char)c; }
        else if (c < 0x20 || c >= 0x7f) n += (size_t)snprintf(out + n, cap - n, c < 0x20 ? "\\u%04x" : "?", c);
        else out[n++] = (char)c;
    }
    out[n] = 0;
}

// exit_code: -1 while the test runs. The last one is synced.
static void write_status(int exit_code) {
    if (!g_opt.status_path || g_opt.selftest) return;
    char tmp[4096], renderer[300], first[900], code[16] = "null", sensors[160] = "";
    snprintf(tmp, sizeof tmp, "%s.tmp", g_opt.status_path);
    json_string(renderer, sizeof renderer, g_renderer);
    json_string(first, sizeof first, g_first_error.text);
    if (exit_code >= 0) snprintf(code, sizeof code, "%d", exit_code);
    long temp = hw("temp1_input"), vnb = hw("in1_input");
    size_t k = 0;
    if (temp >= 0) k += (size_t)snprintf(sensors + k, sizeof sensors - k, "\"igpu\": %ld", temp / 1000);
    if (vnb >= 0) snprintf(sensors + k, sizeof sensors - k, "%s\"vsoc_mv\": %ld", k ? ", " : "", vnb);
    unsigned fatal = g_fatal ? 1u : 0u, total = g_errs + fatal;
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "{\"schema\": 1, \"version\": \"%s\", \"test\": \"gpu\", \"state\": \"%s\", \"exit_code\": %s, "
               "\"elapsed_s\": %.0f, \"duration_s\": %.0f, \"seed\": \"0x0\", \"cpus\": [], \"phase\": \"%s\", \"mix\": \"\", "
               "\"errors\": {\"total\": %u, \"compute\": 0, \"memory\": %u, \"child_crash\": 0, \"child_error\": 0, \"gpu\": %u}, "
               "\"errors_by_cpu\": {}, \"errors_without_cpu\": %u, \"first_error\": ",
            GW_VERSION, exit_code < 0 ? "running" : "done", code, now() - g_t0, g_opt.duration, g_phase, total, g_errs, fatal, total);
    if (g_first_error.text[0])
        fprintf(f, "{\"at_s\": %.1f, \"kind\": \"%s\", \"cpu\": null, \"phase\": \"%s\", \"text\": \"%s\"}", g_first_error.at,
                g_first_error.kind, g_first_error.phase, first);
    else
        fputs("null", f);
    fprintf(f, ", \"sensors\": {%s}, \"sensors_max\": {}, \"gpu\": {\"renderer\": \"%s\", \"gb_per_s\": %.1f, \"passes\": %llu, "
               "\"alu_runs\": %llu}}\n",
            sensors, renderer, g_gbs, (unsigned long long)g_passes, (unsigned long long)g_alu_runs);
    fflush(f);
    if (exit_code >= 0) fsync(fileno(f));
    int ok = !ferror(f);
    fclose(f);
    if (ok) rename(tmp, g_opt.status_path);
}

static void note_error(const char *kind, const char *fmt, ...) {
    if (g_first_error.text[0]) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_first_error.text, sizeof g_first_error.text, fmt, ap);
    va_end(ap);
    g_first_error.at = now() - g_t0;
    g_first_error.kind = kind;
    g_first_error.phase = g_phase;
}

static GLuint build(const char *src) {
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char buf[4096];
        glGetShaderInfoLog(sh, sizeof buf, NULL, buf);
        logline(1, "shader compile failed: %s", buf);
        exit(2);
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, sh);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char buf[4096];
        glGetProgramInfoLog(p, sizeof buf, NULL, buf);
        logline(1, "shader link failed: %s", buf);
        exit(2);
    }
    return p;
}

// ------------------------------------------------------------------ the load

static uint32_t g_rng = 0x12345678u;

static uint32_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
static double urand(void) { return (rnd() & 0xFFFFFF) / 16777216.0; }

static void check_gl(const char *what) {
    GLenum e = glGetError();
    if (e != GL_NO_ERROR) {
        logline(1, "!!! GL ERROR 0x%x after %s (the GPU may have been reset)", e, what);
        note_error("gpu", "GL ERROR 0x%x after %s (the GPU may have been reset)", e, what);
        g_fatal = 1;
    }
}

static void mem_pass(int b, int verify) {
    uint32_t ns = rnd() | 1u;
    glUseProgram(g_mem);
    glUniform1ui(u_old, g_seed[b]);
    glUniform1ui(u_new, ns);
    glUniform1ui(u_base, (uint32_t)b * g_words);
    glUniform1ui(u_verify, verify);
    glUniform1ui(u_per, g_per);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, g_buf[b]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, g_err);
    glDispatchCompute(g_groups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    g_seed[b] = ns;
    g_bytes += (uint64_t)g_bufbytes * (verify ? 2 : 1);
}

static void alu_pass(int record) {
    glUseProgram(g_alu);
    glUniform1ui(u_iters, g_alu_iters);
    glUniform1ui(u_record, record);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, g_err);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, g_ref);
    glDispatchCompute(record ? 4 : g_alu_groups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    g_alu_runs++;
}

// waits for the GPU
static void read_errors(void) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_err);
    uint32_t *e = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 16, GL_MAP_READ_BIT);
    if (!e) {
        check_gl("map");
        if (!g_fatal) logline(1, "!!! cannot read the error record");
        note_error("gpu", "cannot read the error record");
        g_fatal = 1;
        return;
    }
    if (e[0] > g_errs) {
        if (e[1] == 0xFFFFFFFFu) {
            logline(1, "!!! GPU COMPUTE ERROR: ALU result differs from the reference (xor 0x%08x), %u errors so far", e[2], e[0]);
            note_error("compute", "GPU COMPUTE ERROR: ALU result differs from the reference (xor 0x%08x)", e[2]);
        } else {
            logline(1, "!!! GPU MEMORY ERROR: word %u (byte offset %llu) wrong, xor 0x%08x, %u errors so far", e[1],
                    (unsigned long long)e[1] * 16, e[2], e[0]);
            note_error("memory", "GPU MEMORY ERROR: word %u (byte offset %llu) wrong, xor 0x%08x", e[1],
                       (unsigned long long)e[1] * 16, e[2]);
        }
        g_errs = e[0];
    }
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    check_gl("read errors");
}

static int g_next = 0;

// one buffer verify+rewrite plus one ALU dispatch, then wait for it
static void work_unit(void) {
    mem_pass(g_next, 1);
    g_next = (g_next + 1) % g_nbuf;
    if (g_next == 0) g_passes++;
    alu_pass(0);
    glFinish();
    check_gl("dispatch");
}

// "90", "90s", "30m", "8h"; -1 for anything else
static double parse_dur(const char *s) {
    char *end;
    double v = strtod(s, &end);
    if (end == s || !(v >= 0) || v > 1e9) return -1;
    if (*end == 's') end++;
    else if (*end == 'm') v *= 60, end++;
    else if (*end == 'h') v *= 3600, end++;
    return *end ? -1 : v;
}

// A reading in a larger unit; -1 (no such sensor) stays -1.
static long scaled(long v, long by) { return v < 0 ? -1 : v / by; }

static void heartbeat(void) {
    static double last_t = 0;
    static uint64_t last_b = 0;
    double t = now();
    g_gbs = last_t ? (g_bytes - last_b) / (t - last_t) / 1e9 : 0;
    last_t = t, last_b = g_bytes;
    logline(0, "HB %-6s mem=%.1fGB/s passes=%llu alu=%llu err=%u | vddgfx=%ldmV vddnb=%ldmV sclk=%ldMHz gpu=%ldC",
            g_phase, g_gbs, (unsigned long long)g_passes, (unsigned long long)g_alu_runs, g_errs, hw("in0_input"),
            hw("in1_input"), scaled(hw("freq1_input"), 1000000), scaled(hw("temp1_input"), 1000));
}

// ------------------------------------------------------------------ the program

static const char USAGE[] =
    "gratwanderung-gpu " GW_VERSION ": iGPU load with result checking, for the integrated GPU of Ryzen 7000 / 9000\n"
    "\n"
    "  gratwanderung-gpu [--duration D] [--mode steady|burst|mixed] [--mib N] [--match NAME]\n"
    "                    [--log FILE] [--status FILE] [--selftest]\n"
    "\n"
    "  --duration D   90s, 30m, 8h; 0 = until stopped (default)\n"
    "  --mode M       steady = constant load, burst = load in bursts, mixed = both in turns (default)\n"
    "  --mib N        memory under test in GPU buffers, MiB (default 1024)\n"
    "  --match NAME   part of the renderer name of the GPU to use (default: raphael, the iGPU of Ryzen\n"
    "                 7000 and 9000); the renderers that were skipped are printed\n"
    "  --log FILE     log file, synced after every line\n"
    "  --status FILE  the state of the test as JSON, rewritten every second (for gratwanderung-tune)\n"
    "  --selftest     flips one bit in GPU memory on purpose: exit code 0 = it was found\n"
    "\n"
    "Exit code: 0 no errors, 1 errors, 2 could not start, 3 stopped before --duration ended.\n";

__attribute__((noreturn, format(printf, 1, 2))) static void refuse(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("gratwanderung-gpu: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(2);
}

static void parse_options(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) { fputs(USAGE, stdout); exit(0); }
        if (!strcmp(a, "--version")) { puts("gratwanderung-gpu " GW_VERSION); exit(0); }
        if (!strcmp(a, "--selftest")) { g_opt.selftest = 1; continue; }
        if (i + 1 == argc) refuse("unknown option or missing value: %s (see --help)", a);
        const char *v = argv[++i];
        if (!strcmp(a, "--duration")) {
            if ((g_opt.duration = parse_dur(v)) < 0) refuse("bad --duration %s (examples: 90s, 30m, 8h)", v);
        } else if (!strcmp(a, "--mode")) g_opt.mode = v;
        else if (!strcmp(a, "--mib")) {
            char *end;
            g_opt.mib = strtol(v, &end, 10);
            if (end == v || *end || g_opt.mib < 16 || g_opt.mib > 65536) refuse("bad --mib %s (16 to 65536)", v);
        } else if (!strcmp(a, "--match")) {
            if (!*v) refuse("--match needs a name");
            g_opt.match = v;
        } else if (!strcmp(a, "--log")) g_opt.log_path = v;
        else if (!strcmp(a, "--status")) g_opt.status_path = v;
        else refuse("unknown option %s (see --help)", a);
    }
    if (strcmp(g_opt.mode, "steady") && strcmp(g_opt.mode, "burst") && strcmp(g_opt.mode, "mixed"))
        refuse("--mode must be steady, burst or mixed");
    if (g_opt.selftest) g_opt.duration = 8, g_opt.mode = "steady";
}

// The memory under test and the two small buffers of the checks. 0 (said) without the memory.
static int make_buffers(void) {
    GLint64 maxblock = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxblock);
    GLsizeiptr chunk = 256LL << 20;
    if (maxblock > 0 && maxblock < chunk) chunk = (GLsizeiptr)maxblock & ~(GLsizeiptr)15;
    // the fewest buffers of at most `chunk` that hold --mib, all of one size
    long long total = (long long)g_opt.mib << 20;
    g_nbuf = (int)((total + chunk - 1) / chunk);
    if (g_nbuf > MAXBUF) {
        g_nbuf = MAXBUF;
        total = (long long)MAXBUF * chunk;
        logline(1, "note: --mib %ld is more than %d buffers of %lld MiB hold: the memory under test is %lld MiB", g_opt.mib, MAXBUF,
                (long long)(chunk >> 20), total >> 20);
    }
    g_bufbytes = (GLsizeiptr)(total / g_nbuf) & ~(GLsizeiptr)15;
    g_words = (uint32_t)(g_bufbytes / 16);
    g_groups = (g_words + 255) / 256;
    if (g_groups > 65535) g_groups = 65535;
    g_per = (g_words + g_groups * 256 - 1) / (g_groups * 256);

    uint32_t zero[4] = {0, 0, 0, 0};
    glGenBuffers(1, &g_err);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_err);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, zero, GL_DYNAMIC_READ);
    glGenBuffers(1, &g_ref);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_ref);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4096, NULL, GL_DYNAMIC_COPY);
    glGenBuffers(g_nbuf, g_buf);
    for (int b = 0; b < g_nbuf; b++) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_buf[b]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, g_bufbytes, NULL, GL_DYNAMIC_COPY);
        if (glGetError() != GL_NO_ERROR) {
            logline(1, "cannot allocate %d x %lld MiB of GPU buffers", g_nbuf, (long long)(g_bufbytes >> 20));
            return 0;
        }
        g_seed[b] = rnd() | 1u;
    }
    return 1;
}

static void build_programs(void) {
    g_mem = build(MEM_SRC);
    g_alu = build(ALU_SRC);
    u_old = glGetUniformLocation(g_mem, "oldseed");
    u_new = glGetUniformLocation(g_mem, "newseed");
    u_base = glGetUniformLocation(g_mem, "base");
    u_verify = glGetUniformLocation(g_mem, "verify");
    u_per = glGetUniformLocation(g_mem, "per");
    u_iters = glGetUniformLocation(g_alu, "iters");
    u_record = glGetUniformLocation(g_alu, "record");
}

// The first fill, the reference of the ALU work, then its size: about 25 ms per dispatch.
static void prepare(void) {
    for (int b = 0; b < g_nbuf; b++) mem_pass(b, 0);
    alu_pass(1);
    glFinish();
    for (int k = 0; k < 6; k++) {
        double t = now();
        alu_pass(0);
        glFinish();
        double dt = now() - t;
        if (dt > 0.0005) {
            long g = lround(g_alu_groups * (0.025 / dt));
            g_alu_groups = (GLuint)(g < 4 ? 4 : g > 65535 ? 65535 : g);
        } else {
            g_alu_groups = g_alu_groups * 8 > 65535 ? 65535 : g_alu_groups * 8;
        }
    }
    check_gl("setup");
    read_errors();
}

// The selftest: one bit in buffer 0 behind the GPU's back. The next pass over it must report it.
static void flip_one_bit(void) {
    glFinish();
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_buf[0]);
    uint32_t *p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 4096, 16, GL_MAP_READ_BIT | GL_MAP_WRITE_BIT);
    if (p) {
        p[1] ^= 1u << 9;
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    }
    logline(1, "selftest: flipped one bit in GPU memory");
}

int main(int argc, char **argv) {
    parse_options(argc, argv);
    g_t0 = now();
    if (g_opt.log_path && !(g_log = fopen(g_opt.log_path, "a"))) refuse("cannot open log %s: %s", g_opt.log_path, strerror(errno));
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    signal(SIGHUP, on_signal);
    signal(SIGPIPE, SIG_IGN);
    g_rng ^= (uint32_t)time(NULL) * 2654435761u;
    find_hwmon();
    if (!open_igpu(&g_renderer)) {
        logline(1, "no GPU whose renderer name contains \"%s\" (iGPU switched off in the BIOS? another name: see the "
                   "skipped renderers above and use --match NAME)", g_opt.match);
        return 2;
    }
    g_phase = g_opt.mode;
    build_programs();
    if (!make_buffers()) return 2;
    logline(1, "gratwanderung-gpu %s  renderer=\"%s\" mode=%s duration=%.0fs buffers=%d x %lld MiB%s", GW_VERSION, g_renderer,
            g_opt.mode, g_opt.duration, g_nbuf, (long long)(g_bufbytes >> 20), g_opt.selftest ? " SELFTEST" : "");
    prepare();
    if (g_fatal || g_errs) {
        logline(1, "!!! errors during setup");
        note_error("gpu", "errors during setup");
        write_status(1);
        return 1;
    }
    write_status(-1);
    logline(0, "ALU dispatch: %u groups x 256 x %u iterations", g_alu_groups, g_alu_iters);

    const double end = g_opt.duration > 0 ? now() + g_opt.duration : HUGE_VAL;
    double next_hb = now() + 1, next_check = now() + 0.25, next_switch = now() + 60;
    double on_until = 0, off_until = 0;
    int steady = strcmp(g_opt.mode, "burst") != 0, injected = 0;
    g_phase = steady ? "steady" : "burst";
    while (!g_stop && !g_fatal && now() < end) {
        double t = now();
        if (!strcmp(g_opt.mode, "mixed") && t >= next_switch) {
            steady = !steady;
            g_phase = steady ? "steady" : "burst";
            next_switch = t + 60;
            logline(0, "PHASE %s", g_phase);
        }
        if (steady || t < on_until) {
            work_unit();
        } else if (t < off_until) {
            double s = off_until - t;
            usleep((useconds_t)((s > 0.05 ? 0.05 : s) * 1e6));
        } else {
            // on 5 ms .. 2 s, off 5 ms .. 2 s (log-uniform), sometimes a long idle
            on_until = t + 0.005 * pow(400.0, urand());
            off_until = on_until + (urand() < 0.1 ? 3 + 7 * urand() : 0.005 * pow(400.0, urand()));
        }
        if (g_opt.selftest && !injected && g_passes >= 1) {
            flip_one_bit();
            injected = 1;
        }
        t = now();
        if (t >= next_check) {
            read_errors();
            next_check = t + 0.25;
            if (g_errs && !g_opt.selftest) break;
        }
        if (t >= next_hb) {
            heartbeat();
            write_status(-1);
            next_hb = t + 1;
        }
    }
    glFinish();
    if (!g_fatal) read_errors();
    heartbeat();
    logline(1, "DONE errors=%u%s passes=%llu alu=%llu data=%.0f GB", g_errs, g_fatal ? " GPU/GL FAILURE" : "",
            (unsigned long long)g_passes, (unsigned long long)g_alu_runs, g_bytes / 1e9);
    if (g_opt.selftest) {
        int ok = g_errs > 0 && !g_fatal;
        logline(1, ok ? "selftest OK: the injected error was found" : "selftest FAILED: the injected error was not found");
        return ok ? 0 : 1;
    }
    int code = (g_fatal || g_errs) ? 1 : (g_stop && now() < end) ? 3 : 0;
    write_status(code);
    return code;
}
