#pragma once

namespace broaudio::aac {

/// A number of the filter bank's. (std::complex multiplies with checks for
/// infinities that keep it from being vectorised.)
struct Complex {
    float re = 0, im = 0;
    Complex conjugate() const { return {re, -im}; }
    float power() const { return re * re + im * im; }
    Complex& operator+=(Complex o)
    {
        re += o.re;
        im += o.im;
        return *this;
    }
};
inline Complex operator+(Complex a, Complex b) { return {a.re + b.re, a.im + b.im}; }
inline Complex operator-(Complex a, Complex b) { return {a.re - b.re, a.im - b.im}; }
inline Complex operator*(Complex a, float s) { return {a.re * s, a.im * s}; }
inline Complex operator*(Complex a, Complex b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

/// 32 samples into a slot of 32 bands.
class QmfAnalysis {
public:
    void slot(const float* samples, Complex* bands);

private:
    float past_[320] = {};
};

/// A slot of 64 bands into 64 samples: what 32 were, at twice the rate.
class QmfSynthesis {
public:
    void slot(const Complex* bands, float* samples);

private:
    float past_[1280] = {};
    int at_ = 0;   // where the newest 128 are
};

} // namespace broaudio::aac
