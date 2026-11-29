#include "npu_protocol.h"
int main() {
    npu_registry_t registry{};
    npu_registry_init(&registry);
    return registry.busy != 0 || registry.quarantined != 0;
}
