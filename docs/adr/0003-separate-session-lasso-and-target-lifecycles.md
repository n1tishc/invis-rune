# Separate session, Lasso, and Target lifecycles

The application will model session calibration, Lasso interaction, and Target effects as three independent state machines connected by named events. This avoids a single state space whose combinations conflate unrelated transitions, while accepting explicit coordination at the event boundaries.
