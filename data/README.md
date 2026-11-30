# Data provenance and processing

Dataset: [SNAP email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html), an anonymized organizational email network with department labels. Original SNAP release contains 1,005 nodes, 42 department labels and 25,571 directed edges; it is not a record of individual message volumes.

- `raw/email-Eu-core.txt.gz`: SNAP's directed edge list as supplied in the RQ1 handoff.
- `raw/email-Eu-core-department-labels.txt.gz`: SNAP's department labels as supplied in the RQ1 handoff.
- `processed/nodes.csv`: 1,005 employee nodes, each with `node,department`.
- `processed/edges.csv`: 24,929 distinct non-self directed ties, `source,target`.

Cleaning removes 642 self-loop records. Every labeled node is retained, including 19 isolates. `analysis/rq1/reproduce_rq1.py` reconstructs these processed CSV files from the frozen raw copies. The independently uploaded `nodes(1).csv` and `edges(1).csv` matched the RQ1 handoff byte-for-byte when this repository was prepared.

The node identifiers and departmental labels are from an anonymized *public* dataset. Do not interpret the observed ties as the number of individual emails sent, replies to a specific message, or direct measures of collaboration quality.

Data credit: Stanford Network Analysis Project (SNAP); cite the dataset page above when reusing.
