#pragma once

#include "../ggml-dio.h"

namespace ggml::gemmini {

// For adjacent stages that share local buffers. Use DIO_SPAN for lexical scopes.
class StageSpan {
public:
#if defined(DIO_EVENTS) && DIO_EVENTS
    explicit StageSpan(const char * name) : name_(name) { dio_span_begin(name_); }
    ~StageSpan() { end(); }
    void end() {
        if (name_) {
            dio_span_end(name_);
            name_ = nullptr;
        }
    }
#else
    explicit StageSpan(const char *) {}
    void end() {}
#endif
    StageSpan(const StageSpan &) = delete;
    StageSpan & operator=(const StageSpan &) = delete;

private:
#if defined(DIO_EVENTS) && DIO_EVENTS
    const char * name_;
#endif
};

} // namespace ggml::gemmini
