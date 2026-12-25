#pragma once

// A bus of an Engine heard on a device of its own, beside the engine's output:
// what plays into bus() comes out there and nowhere else. A ringtone on the
// speakers while the call is in the headset.
//
// The device runs on its own clock, so what it plays is held some 25 ms and
// played very slightly fast or slow to stay there.

#include "broaudio/audio_system.h"

#include <memory>
#include <string>

namespace broaudio {

class Engine;

class BusOutput {
public:
    // `system` is where `device` (a DeviceInfo id; empty: the default) is, the
    // engine's own as a rule. The engine has to outlive this. Null, with
    // *error, when no stream can be had.
    static std::unique_ptr<BusOutput> open(Engine& engine, AudioSystem& system, const std::string& device,
                                           std::string* error = nullptr);
    // The bus is deleted; what still plays into it plays into master.
    ~BusOutput();
    BusOutput(const BusOutput&) = delete;
    BusOutput& operator=(const BusOutput&) = delete;

    int bus() const { return bus_; }
    const std::string& device() const { return device_; }
    // From being mixed to being heard.
    double latencySeconds() const;
    StreamSideInfo info() const;

private:
    struct Player;
    BusOutput(Engine& engine, std::string device);
    static void play(void* user, const AudioBlock& block);

    Engine& engine_;
    std::string device_;
    int bus_ = -1;
    std::unique_ptr<Player> player_;
    std::unique_ptr<DeviceStream> stream_;      // last: it stops first
};

} // namespace broaudio
