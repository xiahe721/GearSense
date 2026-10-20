# Research Boundary

Research notebooks and experiment scripts belong under this directory when
they are part of this repository. The deployed application must not import
research paths at runtime. Shared feature extraction, training, and inference
code lives in `platform/backend/app/ml/`; experiments may import those modules
to preserve reproducibility.
