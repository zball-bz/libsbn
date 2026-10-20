// Run a program with transparent huge pages disabled for it (prctl, inherited across exec).
#include <stdio.h>
#include <sys/prctl.h>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc < 2 || prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)) { perror("nothp"); return 2; }
    execv(argv[1], argv + 1);
    perror("execv");
    return 2;
}
