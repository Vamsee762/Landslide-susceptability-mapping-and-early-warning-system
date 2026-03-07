# Static Landslide Susceptibility Mapping

This repository contains the complete implementation of **Model-1: Static Landslide Susceptibility Mapping**, developed as part of a capstone research project.

## Overview
The model identifies spatially inherent landslide susceptibility using static terrain, vegetation, and long-term rainfall features. Temporal triggering and early warning are handled separately in Model-2.

## Project Structure
- Phase A: Dataset collection
- Phase B: Spatial normalization
- Phase C: Feature engineering
- Phase D: Dataset construction
- Phase E: Static ML modeling and explainability

## Methodology
- Pixel-level modeling
- Spatial train–validation split
- XGBoost classifier
- SHAP-based explainability

## Outputs
- Susceptibility probability map
- Classified susceptibility map
- Feature importance and SHAP explanations

## Reproducibility
All scripts are deterministic. Large datasets and rasters are excluded and must be prepared following the documented phases.

## License
For academic and research use only.
