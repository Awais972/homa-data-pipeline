# Homa data pipeline

A Python pipeline that imports public drone flight recordings, checks them, builds feature tables and compares simple fault detectors. It also has an exporter that loads simulator telemetry into PostgreSQL without creating duplicate rows.

This is a personal prototype. It has not been tested on a real drone, and the detectors are not validated.

## How it fits together

```mermaid
flowchart LR
    A[Public flight recordings] --> B[Download and SHA-256 check]
    B --> C[Unit conversion and data checks]
    C --> D[NumPy and FFT features]
    D --> E[Feature table, 12,620 rows]
    E --> F[Detector comparison]
    G[Simulator telemetry] --> H[Exporter: clean, batch, retry]
    H --> I[(PostgreSQL on Supabase)]
```

These are two separate paths. The feature table is a CSV file. Only simulator telemetry goes to PostgreSQL.

| Step | File |
|---|---|
| Input format and data checks | `homa/vibration_input.py` |
| Pinned download, hash check and unit conversion | `homa/import_padre.py` |
| Split by whole flight, with a leakage check | `homa/padre_flights.py` |
| Feature table | `homa/features.py` |
| Detector comparison | `homa/benchmark.py` |
| Export with retries and duplicate protection | `homa/cloud_export.py` |
| Tables, constraints and row-level security | `supabase/migrations/001_telemetry.sql` |
| Payload study: import, power per flight, survey area | `homa/payload_*.py` |

The simulator code that produces the telemetry is not in this repository. The exporter tests use a fake server instead.

## Quick demo

Needs Python 3.12 or later. This part runs offline on two small synthetic recordings.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m homa.detect fixtures/synthetic_healthy.csv fixtures/synthetic_high_vibration.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

On macOS or Linux, use `python3` instead of `py` and `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

The demo's 1.0 m/s² limit was picked to separate the two synthetic files. It shows that the code runs, not that it finds faults.

## Rebuild the results

```powershell
.\.venv\Scripts\python.exe -m homa.features         # downloads about 400 MB, writes data/padre/features.csv
.\.venv\Scripts\python.exe -m homa.benchmark        # rewrites results/benchmark.md
.\.venv\Scripts\python.exe -m homa.payload_report   # downloads about 107 MB, rewrites results/payload_study/
```

To check the SQL access rules without a Supabase account, see [`supabase/checks`](supabase/checks/README.md).

## Results

**Fault detectors.** 20 flights gave 12,620 half-second windows. The Random Forest flagged 87.5% of windows from nine test flights with damaged propellers (4,967 of 5,679).

That number needs care:

- There is only one healthy flight and it is used for training, so the false alarm rate can't be measured. A detector that flags everything would score 100%.
- When half of the healthy flight was held back, the Random Forest wrongly flagged 8.6% of it.
- Results vary by flight. On one test flight it flagged only 3% of windows.

The full tables are in [`results/benchmark.md`](results/benchmark.md).

**Payload study.** 178 of 209 public flights passed the filters. In one example survey, 500 g of extra payload cut the estimated area by about 19%. Power comes from measured flight data. Survey area is a calculation based on assumed battery size, reserve and camera width. Nobody flew the survey.

## Data sources

The raw datasets are not included. The scripts download them from their publishers.

- **PADRE** (Parrot Bebop 2 flights with damaged propellers): [repository](https://github.com/AeroLabPUT/UAV_measurement_data), [paper](https://doi.org/10.1007/s10846-024-02101-7). The repository has no licence file, so check its terms before reusing the data.
- **DJI Matrice 100 energy data**, Rodrigues et al. (2021), Carnegie Mellon University: [data](https://doi.org/10.1184/R1/12683453.v1), [paper](https://doi.org/10.1038/s41597-021-00930-x), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `results/payload_study/` holds averages and estimates calculated from this data.

## AI help

I own the project and built it with help from AI coding tools (Claude and Codex), which wrote and reviewed a lot of the code. I haven't re-run the payload study myself yet.

## Next steps

- Find more healthy flights so false alarms can be measured.
- Run bench tests with a real motor and sensor.

## Licence

The code is under the [MIT License](LICENSE). The datasets belong to their publishers and keep their own terms.
