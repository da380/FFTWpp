// A transform in long double precision, compiled by the tests as a build with
// and without FFTW's long double-precision library would compile it: the one
// must compile, the other must be refused with the message of Core.h.

#include <complex>
#include <vector>

#include "FFTWpp/Core"

int main() {
  auto in = std::vector<std::complex<long double>>(8), out = in;
  const auto plan =
      FFTWpp::Plan(8, in.data(), out.data(), FFTW_FORWARD, FFTW_ESTIMATE);
  FFTWpp::Execute(plan);
  FFTWpp::Destroy(plan);
}
