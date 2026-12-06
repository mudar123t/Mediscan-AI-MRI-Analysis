"""Copy detection between benchmark images and literature-figure corpora (proposal A, EXP-016/017).

Modules:
    transforms  dihedral group, renderings and the synthetic copy families F1-F9
    panels      gutter splitting and grid tiles for multi-panel figures
    pmcoa       random access to entries of the remote PMC-OA ``images.zip``
    embed       embedding models (SSCD, DINOv2, ResNet-50), batching and whitening
    search      cosine k-NN and the stage-1 candidate rules
    verify      stage-2 pixel verification (global dihedral correlation, SIFT + RANSAC + NCC)
    baselines   pHash / NCC screens of earlier work (EXP-015, Asare 2026)
    metrics     Wilson intervals and exact McNemar tests
"""
