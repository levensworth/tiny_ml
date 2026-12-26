"""Compile a grown graph into a scalar policy and run `act`.

Evaluation uses scalar activations, input/output node assignment, and
thinking-time propagation. Do not apply the GNCA transform MLP here.
"""
