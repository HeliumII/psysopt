#pragma once
#include "physopt/verification/report.hpp"
#include <iosfwd>

namespace physopt::verification {

void write_markdown(const VerificationReport& report, std::ostream& out);
void write_csv(const VerificationReport& report, std::ostream& out);

} // namespace physopt::verification
