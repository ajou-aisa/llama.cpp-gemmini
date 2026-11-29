#pragma once
#include "execution.hpp"
#include "potal_protocol.h"
#include <mutex>

namespace ggml::potal {
// One GGML graph borrows an already-open caller-owned client exclusively.
// No endpoint is manufactured here and no physical fallback is selected.
class protocol_graph_scope {
  public:
    explicit protocol_graph_scope(potal_protocol_client *);
    ~protocol_graph_scope();
    bool ready() const;
  private:
    std::unique_lock<std::mutex> lock_;
    potal_protocol_client *client_;
};
potal_protocol_client *production_protocol_client();
// Propagate the graph's borrowed client to its joined issuer worker.
class protocol_thread_scope {
  public:
    explicit protocol_thread_scope(potal_protocol_client *);
    ~protocol_thread_scope();
};
potal_ws_ops production_protocol_ops(potal_protocol_client *);
potal_status production_session_open(const potal_paired_sink *, potal_paired_session **);
potal_status production_session_close(potal_paired_session **, bool managed);
potal_status production_bind_buffer(potal_paired_session *, const void *, size_t, uint32_t);
potal_status production_resident_open(const potal_resident_ws_options *, potal_paired_session **);
potal_status production_resident_prepare(potal_paired_session *);
potal_status production_resident_close(potal_paired_session **);
}
