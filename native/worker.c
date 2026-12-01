#include <mgba/core/core.h>
#include <mgba/core/serialize.h>
#include <mgba/core/log.h>
#include <mgba-util/vfs.h>
#include <stdio.h>
#include <stdlib.h>

/* Private local pipe protocol: native-endian uint32 lengths, then opaque bytes. */
static void fail(const char *s) { fprintf(stderr, "emulayer: %s\n", s); exit(1); }
static void read_exact(void *p, size_t n) { if (fread(p, 1, n, stdin) != n) fail("truncated request"); }
static void write_exact(const void *p, size_t n) { if (fwrite(p, 1, n, stdout) != n) fail("broken response pipe"); }
static void respond(struct mCore *core, color_t *pixels) {
    struct VFile *vf = VFileMemChunk(NULL, 0);
    if (!vf || !mCoreSaveStateNamed(core, vf, SAVESTATE_SAVEDATA | SAVESTATE_RTC)) fail("save state failed");
    ssize_t size = vf->size(vf);
    if (size <= 0 || size > 16777216) fail("invalid snapshot size");
    uint32_t n = (uint32_t)size;
    void *buffer = malloc(n);
    if (!buffer) fail("out of memory");
    vf->seek(vf, 0, SEEK_SET);
    if (vf->read(vf, buffer, n) != n) fail("snapshot read failed");
    write_exact(&n, 4); write_exact(buffer, n);
    /* mGBA color_t uses R in the low bits, independently of host byte order. */
    unsigned char rgb[240 * 160 * 3];
    for (size_t i = 0; i < 240 * 160; ++i) {
#ifdef COLOR_16_BIT
#ifdef COLOR_5_6_5
        rgb[3*i] = (pixels[i] & 31) * 255 / 31;
        rgb[3*i+1] = ((pixels[i] >> 5) & 63) * 255 / 63;
        rgb[3*i+2] = ((pixels[i] >> 11) & 31) * 255 / 31;
#else
        rgb[3*i] = (pixels[i] & 31) * 255 / 31;
        rgb[3*i+1] = ((pixels[i] >> 5) & 31) * 255 / 31;
        rgb[3*i+2] = ((pixels[i] >> 10) & 31) * 255 / 31;
#endif
#else
        rgb[3*i] = pixels[i]; rgb[3*i+1] = pixels[i] >> 8; rgb[3*i+2] = pixels[i] >> 16;
#endif
    }
    write_exact(rgb, sizeof(rgb)); fflush(stdout);
    free(buffer); vf->close(vf);
}
static void log_message(struct mLogger *logger, int category, enum mLogLevel level, const char *format, va_list args) {
    (void)logger; (void)category;
    if (level & (mLOG_FATAL | mLOG_ERROR | mLOG_WARN)) {
        vfprintf(stderr, format, args); fputc('\n', stderr);
    }
}
int main(int argc, char **argv) {
    struct mLogger logger = { .log = log_message, .filter = NULL };
    mLogSetDefaultLogger(&logger);
    if (argc != 2) fail("expected a GBA ROM path");
    struct mCore *core = mCoreFind(argv[1]);
    if (!core || !core->init(core)) fail("cannot initialize mGBA");
    mCoreInitConfig(core, NULL);
    if (core->platform(core) != mPLATFORM_GBA || !mCoreLoadFile(core, argv[1])) fail("cannot load GBA ROM");
    color_t *pixels = calloc(240 * 160, sizeof(color_t));
    if (!pixels) fail("out of memory");
    core->setVideoBuffer(core, pixels, 240);
    core->rtc.override = RTC_FIXED; core->rtc.value = 946684800;
    core->reset(core);
    respond(core, pixels);
    int op;
    while ((op = fgetc(stdin)) != EOF) {
        if (op != 'B') fail("unknown operation");
        uint32_t n, keys;
        read_exact(&n, 4); read_exact(&keys, 4);
        if (!n || n > 16777216 || keys > 1023) fail("invalid request");
        void *buffer = malloc(n);
        if (!buffer) fail("out of memory");
        read_exact(buffer, n);
        struct VFile *vf = VFileFromConstMemory(buffer, n);
        if (!vf || !mCoreLoadStateNamed(core, vf, SAVESTATE_SAVEDATA | SAVESTATE_RTC)) fail("restore failed");
        vf->close(vf); free(buffer);
        core->setKeys(core, keys); core->runFrame(core);
        respond(core, pixels);
    }
    core->deinit(core); free(pixels);
    return 0;
}
