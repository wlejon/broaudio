#include "broaudio/log.h"

#include <cstdarg>
#include <cstdio>

namespace broaudio {

namespace {
LogCallback g_callback;
LogLevel g_defaultLevel = LogLevel::Warn;
}

void setLogCallback(LogCallback cb)
{
    g_callback = std::move(cb);
}

void setDefaultLogLevel(LogLevel minLevel)
{
    g_defaultLevel = minLevel;
}

void log(LogLevel level, const char* fmt, ...)
{
    char buf[2048];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    if (g_callback) {
        g_callback(level, buf);
        return;
    }

    // No host sink: stderr, but only for what the embedder is
    // likely to want on their console. Routine Info lines stay quiet by
    // default — see setDefaultLogLevel().
    if (level < g_defaultLevel) return;

    std::fprintf(stderr, "%s%s\n", level == LogLevel::Error ? "error: " : level == LogLevel::Warn ? "warning: " : "", buf);
}

} // namespace broaudio
