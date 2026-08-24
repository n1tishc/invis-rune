# Use a fixed-camera clean plate for scene replacement

The first version will lock the camera and capture a Clean Plate of every persistent element in the Calibrated Scene before any potential Target enters. Vanish will replace the Target with real pixels from that frozen view instead of a continuously learned or generated background, trading camera mobility and reconstruction of unseen surfaces for predictable local output; any scene change requires a Reset.
