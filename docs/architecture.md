# Architecture

`idextract` is organized as a CPU-only extraction pipeline:

1. Load and validate an image.
2. Prepare the document image and assess quality.
3. Run OCR through a backend protocol.
4. Rebuild reading order and lines.
5. Parse MRZ and optional barcode evidence.
6. Extract visual fields through the universal ontology.
7. Reconcile sources, validate fields, score confidence, and decide review status.

The package API is independent of the FastAPI layer.
