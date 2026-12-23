## ECMWF → EC00 Classification Pipeline (End-to-End)

```text
START
│
├── A) Inputs: ECMWF forecast runs (post-cleaning)
│   ├── EC00 long table
│   └── EC06_extended long table
│
├── B) Normalization
│   ├── EC00 normalization
│   ├── EC06_extended normalization
│   ├── Timestamp policy
│   └── Type coercion and row filtering
│
├── C) Day-keying and Deduplication
│   ├── Create run key
│   └── Deduplicate by mean
│
├── D) Supervised Dataset Construction
│   ├── Create labels from EC00
│   ├── Create features from asof_day runs
│   ├── Join features into labels
│   ├── Lead-time computation
│   └── Missingness handling
│
├── E) Output: Aligned Supervised Parquet Dataset
│
└── F) Classification Training
    ├── Load supervised parquet
    ├── Validate required columns
    ├── Normalize dates
    ├── Perform data quality checks
    ├── Generate safe time features
    └── Build classification target (down/flat/up)
```
