# Use temporal mask propagation for moving Targets

After the Lasso initializes the Target, the live pipeline will use a pretrained video segmentation model to propagate its mask across frames. This accepts a larger runtime and downloaded weights because single-image GrabCut cannot preserve Target identity during movement; EdgeTAM will be benchmarked first on the M2, with SAM 2.1 Tiny as the fallback rather than a predetermined model choice.
