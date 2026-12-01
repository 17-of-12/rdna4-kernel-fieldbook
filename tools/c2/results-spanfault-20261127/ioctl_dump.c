// ioctl_dump.c - LD_PRELOAD shim: log KFD (magic 0x31) and amdgpu DRM
// (magic 0x29) ioctl calls with full struct bytes (strace decodes names
// only). Output: SPANFAULT_IOCTL_LOG, one line per call:
//   ts=... pid=... fd=... req=0x... magic=... nr=... sz=... hex=...
// Compiled on [gpu-host]: gcc -shared -fPIC -O2 -o ioctl_dump.so ioctl_dump.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int (*real_ioctl)(int, unsigned long, ...) = NULL;
static FILE *lf = NULL;
static int lf_failed = 0;
static int inited = 0;

static void init_once(void) {
    if (inited)
        return;
    inited = 1;
    real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
    const char *p = getenv("SPANFAULT_IOCTL_LOG");
    if (p) {
        lf = fopen(p, "a");
        if (!lf)
            lf_failed = 1;
    }
}

int ioctl(int fd, unsigned long req, ...) {
    init_once();
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (lf && !lf_failed && arg) {
        uint8_t magic = (uint8_t)((req >> 8) & 0xff);
        if (magic == 0x31 || magic == 0x29) {
            uint32_t sz = (uint32_t)((req >> 16) & 0xfff);
            uint8_t b[128];
            if (sz > 0 && sz <= 128) {
                memcpy(b, arg, sz);
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                fprintf(lf, "ts=%ld.%09ld pid=%d fd=%d req=0x%08lx nr=0x%02x sz=%u hex=",
                        (long)ts.tv_sec, ts.tv_nsec, (int)getpid(), fd, req,
                        (unsigned)(req & 0xff), sz);
                for (uint32_t i = 0; i < sz; i++)
                    fprintf(lf, "%02x", b[i]);
                fprintf(lf, "\n");
                fflush(lf);
            }
        }
    }
    if (real_ioctl)
        return real_ioctl(fd, req, arg);
    // Fallback if dlsym failed (should not happen): variadic forward is not
    // possible portably; treat arg as pointer (correct for all real callers).
    return syscall(16, fd, req, arg);
}
