# Drop stale frames to bound latency

Capture, inference, and display will communicate through bounded latest-frame buffers and timestamped results. When inference falls behind, the pipeline will discard stale unprocessed frames rather than queueing them, trading smaller frame-to-frame motion for bounded interaction latency and preferring explicit Tracking Loss over a progressively delayed illusion.
