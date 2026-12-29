#include <sys/prctl.h>
__attribute__((constructor)) static void tengine_disable_dump(void) {
    (void)prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
}
