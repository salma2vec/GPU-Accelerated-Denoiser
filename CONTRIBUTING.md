# Contributing

Build the CPU reference, run CTest, and run the sanitizer configuration in the README. Changes to matching or transforms should include an analytic, roundtrip, or independently derived regression case. Changes to the CUDA backend should also pass the CPU/CUDA equivalence suite on hardware.

Performance reports must retain the command, compiler, hardware, image dimensions, noise model, quality metric, and measured timing scope. Report transfers and warmup consistently. A compiler-only CI job does not establish GPU runtime correctness or acceleration.

Keep the CPU reference readable and retain the explicit numerical contract. Add features only with working examples and tests; update the documented limitations when a capability has actually been validated.
