int probe_main(int argc, const char *const *argv);

int main(int argc, char **argv) {
    return probe_main(argc, (const char *const *)argv);
}
