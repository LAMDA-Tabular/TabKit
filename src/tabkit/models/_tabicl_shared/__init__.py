"""Column, row and dataset encoders shared by the TabICL release generations."""

# Public roles for the shared column, row and ICL module layout.
TABICL_COMPONENTS = {
    "column_encoder": "network.col_embedder",
    "row_encoder": "network.row_interactor",
    "icl_predictor": "network.icl_predictor",
    "head": "network.icl_predictor.decoder",
}
