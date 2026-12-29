// A transform in single precision, compiled by the tests as a build with and
// without FFTW's single-precision library would compile it: the one must
// compile, the other must be refused with the message of Core.h.

#include <complex>
#include <vector>

#include "FFTWpp/Core"

int main() {
  auto in = std::vector<std::complex<float>>(8), out = in;
  const auto plan =
      FFTWpp::Plan(8, in.data(), out.data(), FFTW_FORWARD, FFTW_ESTIMATE);
  FFTWpp::Execute(plan);
  FFTWpp::Destroy(plan);
}
