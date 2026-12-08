#pragma once

// check(): how a clip differs from a reference clip, event against event,
// in the terms a listener's ear separates sounds by: the sharpness of the
// leading edge, how bright the attack is against the body, how much of the
// energy sits in the low end, the balance and decay of each octave band, and
// how tonal it is. It is meant for a reference that physics produced (see
// include/broaudio/reference/impact.h), where "different" means "wrong", but
// any two clips work.
//
// Each finding names the feature, both values, how far apart they are, and
// whether that exceeds a rough audibility threshold; the text is one line
// per finding, worst first. Loudness is not compared (normalise elsewhere).

#include "broaudio/ear/ear.h"

#include <string>
#include <vector>

namespace broaudio::ear {

struct Finding {
    std::string feature;   // "rise", "attackCentroid", "bodyCentroid", "attackHigh", "lowShare",
                           // "band<Hz>", "t60_<Hz>", "duration", "tonality", "events"
    double clip = 0;
    double reference = 0;
    double difference = 0; // in the feature's unit: an octave count for frequencies, a log2 ratio for times, dB for levels
    double severity = 0;   // difference / its audibility threshold (|severity| >= 1: likely audible)
    std::string message;
};

struct CheckOptions {
    // Which event of each clip to compare (the loudest when < 0).
    int clipEvent = -1;
    int referenceEvent = -1;
    TranscriptOptions transcript;
};

struct CheckReport {
    Transcript clip;
    Transcript reference;
    std::vector<Finding> findings;  // worst (largest |severity|) first; every feature compared, audible or not
    int audible = 0;                // findings with |severity| >= 1
    std::string text;               // the audible findings, one line each, worst first
};

CheckReport check(const Clip& clip, const Clip& reference, const CheckOptions& opts = CheckOptions{});

} // namespace broaudio::ear
