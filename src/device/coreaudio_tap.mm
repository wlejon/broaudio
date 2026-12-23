// What a device or a program plays, through a process tap (macOS 14.2).
//
// A tap is not readable by itself: a private aggregate device holds it, and
// is read like any other. A tap bound to one device runs on that device's
// time and is a millisecond behind it; one that gathers programs from
// wherever they play is about twenty.

#include "coreaudio_common.h"

#include <dlfcn.h>
#include <libproc.h>

#include <algorithm>

namespace broaudio::detail::coreaudio {

bool tapsAvailable()
{
#if BROAUDIO_HAS_AUDIO_TAPS
    if (@available(macOS 14.2, *)) return true;
#endif
    return false;
}

#if BROAUDIO_HAS_AUDIO_TAPS

namespace {

// Whether `pid` is `root`, or started by it or for it.
bool belongsTo(pid_t pid, pid_t root)
{
    // Helpers that launchd starts for a program (Safari's sound comes from
    // one) are not its children; the system knows whose they are, but only
    // says so in a call with no header. Without it they are missed.
    using Responsible = pid_t (*)(pid_t);
    static const auto responsible =
        reinterpret_cast<Responsible>(dlsym(RTLD_DEFAULT, "responsibility_get_pid_responsible_for_pid"));
    if (responsible && responsible(pid) == root) return true;
    for (int depth = 0; pid > 1 && depth < 64; ++depth) {
        if (pid == root) return true;
        proc_bsdshortinfo info{};
        if (proc_pidinfo(pid, PROC_PIDT_SHORTBSDINFO, 0, &info, sizeof info) != static_cast<int>(sizeof info)) break;
        pid = static_cast<pid_t>(info.pbsi_ppid);
    }
    return false;
}

std::vector<AudioObjectID> programsOf(uint32_t root) API_AVAILABLE(macos(14.2))
{
    std::vector<AudioObjectID> out;
    for (AudioObjectID p : getList(kAudioObjectSystemObject, kAudioHardwarePropertyProcessObjectList))
        if (const pid_t pid = get<pid_t>(p, kAudioProcessPropertyPID, 0);
            pid > 0 && belongsTo(pid, static_cast<pid_t>(root)))
            out.push_back(p);
    std::sort(out.begin(), out.end());
    return out;
}

struct Made {
    AudioObjectID tap = kAudioObjectUnknown;
    NSString* name = nil;
};

// What `input` asks for of `programs`; unknown, with *status, if refused.
Made makeTap(const StreamInput& input, NSString* device, const std::vector<AudioObjectID>& programs, OSStatus* status)
    API_AVAILABLE(macos(14.2))
{
    NSMutableArray<NSNumber*>* list = [NSMutableArray array];
    for (AudioObjectID p : programs) [list addObject:@(p)];
    CATapDescription* d = [CATapDescription alloc];
    if (input.from == StreamInput::From::System) d = [d initExcludingProcesses:@[] andDeviceUID:device withStream:0];
    else if (input.from == StreamInput::From::OutputOf) d = [d initStereoMixdownOfProcesses:list];
    else d = [d initStereoGlobalTapButExcludeProcesses:list];
    [d autorelease];
    d.name = @"broaudio";
    [d setPrivate:YES];
    d.muteBehavior = CATapUnmuted;
    Made m;
    *status = AudioHardwareCreateProcessTap(d, &m.tap);
    if (*status != noErr) m.tap = kAudioObjectUnknown;
    m.name = d.UUID.UUIDString;
    return m;
}

} // namespace

std::unique_ptr<Tap> Tap::create(const EndpointSpec& spec, AudioDeviceID device, std::string* why)
{
    if (@available(macOS 14.2, *)) {
        @autoreleasepool {
            std::unique_ptr<Tap> t(new Tap);
            t->input_ = spec.input;
            if (t->ofPrograms()) t->programs_ = programsOf(spec.input.pid);
            OSStatus s = noErr;
            const Made m = makeTap(spec.input, @(getString(device, kAudioDevicePropertyDeviceUID).c_str()),
                                   t->programs_, &s);
            t->tap_ = m.tap;
            if (m.tap == kAudioObjectUnknown) {
                *why = failure("tapping what is played", s);
                return nullptr;
            }
            NSDictionary* made = @{
                @(kAudioAggregateDeviceNameKey): @"broaudio",
                @(kAudioAggregateDeviceUIDKey): [@(kPrivatePrefix) stringByAppendingString:m.name],
                @(kAudioAggregateDeviceIsPrivateKey): @YES,
                @(kAudioAggregateDeviceIsStackedKey): @NO,
                // (Yes would hold the first block back until something plays.)
                @(kAudioAggregateDeviceTapAutoStartKey): @NO,
                @(kAudioAggregateDeviceTapListKey): @[ @{@(kAudioSubTapUIDKey): m.name} ],
            };
            s = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)made, &t->aggregate_);
            if (s != noErr || t->aggregate_ == kAudioObjectUnknown) {
                *why = failure("making a device of the tap", s);
                return nullptr;
            }
            return t;
        }
    }
    *why = "this needs macOS 14.2";
    return nullptr;
}

Tap::~Tap()
{
    if (aggregate_ != kAudioObjectUnknown) AudioHardwareDestroyAggregateDevice(aggregate_);
    if (@available(macOS 14.2, *))
        if (tap_ != kAudioObjectUnknown) AudioHardwareDestroyProcessTap(tap_);
}

bool Tap::followPrograms()
{
    if (@available(macOS 14.2, *)) {
        std::vector<AudioObjectID> now = programsOf(input_.pid);
        if (now == programs_) return true;
        @autoreleasepool {
            // A tap does not let itself be changed, but the device lets it be
            // exchanged for another while it runs.
            OSStatus s = noErr;
            const Made m = makeTap(input_, nil, now, &s);
            if (m.tap == kAudioObjectUnknown) return false;
            const AudioObjectPropertyAddress a = address(kAudioAggregateDevicePropertyTapList);
            const CFArrayRef list = (__bridge CFArrayRef)@[ m.name ];
            s = AudioObjectSetPropertyData(aggregate_, &a, 0, nullptr, sizeof list, &list);
            AudioHardwareDestroyProcessTap(s == noErr ? tap_ : m.tap);
            if (s != noErr) return false;
            tap_ = m.tap;
            programs_ = std::move(now);
        }
    }
    return true;
}

#else

std::unique_ptr<Tap> Tap::create(const EndpointSpec&, AudioDeviceID, std::string* why)
{
    *why = "this build cannot tap what is played";
    return nullptr;
}
Tap::~Tap() = default;
bool Tap::followPrograms() { return true; }

#endif

} // namespace broaudio::detail::coreaudio
