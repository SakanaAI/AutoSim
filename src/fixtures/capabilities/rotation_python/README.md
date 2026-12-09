# Rotation capability fixture

This is a hermetic, non-CFD fixture for the generic simulator-capability bundle ABI. It exists to ensure
the protocol and loader stay independent of any one dataset, solver or flow geometry.

The fixture rotates the last observed square grid by a configured number of quarter turns per output
step. It is a protocol test asset, not a seed simulation or an agent-visible default.
