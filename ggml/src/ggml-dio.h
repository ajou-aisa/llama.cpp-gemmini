#pragma once

#include <stdint.h>

#if defined(DIO_INSTRUMENTATION) && DIO_INSTRUMENTATION
#include "diollama.h"
#else
static inline void dio_layer(uint32_t layer) { (void) layer; }
static inline void dio_metric(const char * name, int64_t value) { (void) name; (void) value; }
#define DIO_SPAN(name)
#endif
