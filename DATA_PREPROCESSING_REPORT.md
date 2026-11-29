# JalDrishti | Phase 2 preprocessing report
28 November 2026 · Hyderabad · PS 1705

**Decision.** The supplied evidence supports exploratory well-level forecasting within a historical city footprint. It does not support operational ward alerts. Independent district checks sharply reduce the usable manual history. The screened monthly cohort starts in August 2024, despite the statewide archive starting in 2007. Telemetry offers more examples, but its signed measurements still lack a verified vertical reference. No models were fitted.

## Location and identity

The [register](reports/phase2/verified_station_register.csv) preserves source coordinates and IDs. Each row represents a network, reported district, identifier and coordinate pair. A district match corroborates locality at district scale. A physical well or sensor still needs an agency survey identifier. No station was relocated. The independent reference contains 33 district polygons. Its unspecified vintage, generalization tolerance of 0.00005 degrees and older Warangal labels qualify disagreements, especially near boundaries. District names were normalized for comparison only. [TGRAC layer](https://tgrac.telangana.gov.in/arcgis/rest/services/TGIIC_Folder/BaseLayers/MapServer/2) · [Pinned reference and query](data/reference/tgrac_districts.provenance.json)

| Network | Source locations | District corroborated | Review required | Inside 2018 city, corroborated, single-coordinate ID |
|---|---:|---:|---:|---:|
| Manual | 1,770 | 136 | 1,634 | 32 |
| Groundwater telemetry | 929 | 869 | 60 | 65 |
| Rain gauges | 38 | 29 | 9 | 0 |

Only four Hyderabad-district-labelled manual locations agree with both the district reference and city outline. The remaining city-screened manual locations come from surrounding districts. Broad agreement with a district does not establish a ward, aquifer or sensor installation. The register flags reused names, changing coordinates, district disagreements and missing ward or zone matches. A candidate crosswalk compares manual IDs with telemetry ID suffixes, normalized district/name pairs and locations within 100 m. Of 240 encoded-ID candidate pairs, four are within 100 m. The other 236 have a median separation of about 150 km. None were used to combine measurements. TGRAC describes an agency DGPS well survey that could resolve identities. [Candidate evidence](reports/phase2/identity_candidates.csv) · [TGRAC survey](https://tgrac.telangana.gov.in/trac/water-project-completed.php)

## Cleaning and traceability

| Network | Raw rows | Retained rows | Removed from clean archive |
|---|---:|---:|---:|
| Manual | 188,877 | 187,726 | 1,151 |
| GW telemetry | 3,743,521 | 3,680,870 | 62,651 |
| Rain gauges | 109,653 | 45,544 | 64,109 |

Clean Parquet records carry the source filename, one-based data-record number, station key and original observation time. Manual depth uses mbgl, telemetry uses signed source metres, and gauges use source mm. Source-clock timestamps stay timezone-naive where the source omits the timezone. Open-Meteo daily dates refer to Asia/Kolkata.

Identical payloads differing only by export serial were deduplicated. All distinct alternatives at a conflicting natural key were quarantined, including ambiguous names with simultaneous readings at different coordinates. The manual key is well ID and date. Telemetry keys use reported district, station and acquisition time. The quarantine ledger preserves the raw reading, reason and original record reference. All 42 manual rows at conflicting keys went to review. Dry wells remain identifiable.

Negative manual depths and depths exceeding construction depth were held for review. Absolute telemetry magnitude above 500 m and hourly gauge values above 300 mm trigger conservative review limits. These are screening assumptions, not calibrated physical limits. The gauge rule alone affects 55,218 readings, making gauge interpretation and possible accumulation especially important. Short-term changes above 20 m over at most 40 days for manual or six hours for telemetry are recorded separately. The archive retains these steps, while forecasting histories and labels exclude them (187 manual and 5,410 telemetry flags). Slow drift, plausible-range errors and prolonged stuck sensors remain possible.

Gap intervals cover missing nominal slots between each location's first and last source records, including rejected edge slots. The clean archives lack 12,341 manual months, 2,548,109 six-hour groundwater slots and 1,015,241 gauge hours on this basis. Off-grid observations remain in the archive. No gaps were filled. [Quality comparison](reports/phase2/quality_before_after.csv) · [Disposition counts](reports/phase2/quality_dispositions.csv) · [Missing intervals](reports/phase2/missing_periods.parquet) · [Clean data](data/phase2/clean/) · [Quarantine](data/phase2/quarantine/)

## Rainfall, weather and geography

The three nearest gauges were computed per groundwater location using great-circle distance and actual shared observation dates after cleaning. For city-screened sites the median nearest distance is 49.0 km for manual and 45.4 km for telemetry. The nearest gauge shares a median of only seven observed dates with each screened manual site. An hourly gauge gap provides no evidence of a dry day. Gauge totals therefore stay out of forecast features. [Distances and overlapping days](reports/phase2/nearby_rain_gauges.csv)

Daily mandal weather was joined only using prior manual-well metadata and exact district/mandal spelling after whitespace and case normalization. Weather QC masked flagged field families on 28 of 445,212 rows and retained unaffected fields. Mandal weather ends in January 2025, leaving zero complete mandal rainfall windows in validation and test. The single Hyderabad weather point supplies historical city-scale covariates. IMD district observations have only 99 dates nationwide in the export. Its 897 ND daily amounts were masked and source units retained. Additional local official gauges with documented accumulation intervals, downtime and release times are necessary for local rainfall validation. IMD's 0.25° daily gridded product is a candidate regional comparator and is too coarse to establish block-by-block urban rainfall. [IMD gridded product](https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html)

All 151 supplied OSM geometries passed validity checks. The ward union leaves about 9.78% of the outline uncovered. Zone gaps occupy 0.72% and zone overshoot about 0.021%, using planar longitude/latitude area ratios. The overlay geometries are available for inspection. Official historical material identifies Rein Bazar as 31 and Kurmaguda as 37, explaining one duplicate number in the supplied layer. GHMC lists a 25 December 2025 delimitation notice for 300 wards. Telangana subsequently issued a three-corporation reorganization in February 2026. TGRAC exposes a ward layer, but a versioned, gazette-matched replacement polygon set was not established in this build. The maps therefore show the supplied **2018 footprint**, with gaps preserved. [Boundary discrepancies](reports/phase2/boundary_discrepancies.geojson) · [GHMC notices](https://www.ghmc.gov.in/) · [Historical ward list](https://www.ghmc.gov.in/Proc_Buildingapplications.aspx) · [TGRAC GIS layers](https://tgrac.telangana.gov.in/arcgis/rest/services/TCUR_Folder/TCUR_Telangana_Core_Urban_Region_V2/MapServer/layers)

![City coverage](reports/phase2/ghmc_coverage.png)

![Statewide monitoring locations](reports/phase2/telangana_coverage.png)

## Forecast contracts and validation design

The split-specific examples contain real future labels and a strict predictor allowlist. Only calendar variables are demonstrably known at issuance. The source files lack historical publication/receipt timestamps and revision histories. Therefore groundwater and weather predictors are provided in separate historical candidate tables, keyed by station, origin and horizon. They are suitable for event-time sensitivity analysis. Promoting them to an operational availability claim requires an as-of release archive. Two days of weather lag alone cannot prove release.

Monthly origins are the first day of a month. The target is the actual visit in the month one or three calendar months ahead. Telemetry targets are exact signed source readings 6 or 24 hours after a nominal six-hour origin. Examples require an observed label and a previously observed station. Evaluation therefore measures coverage conditional on obtaining a target. Three exact prior groundwater slots supply lags, mean, change and slope. Missing slots stay missing. Weather uses complete 7- and 30-day windows ending two calendar days before origin, with cumulative rainfall, a seven-day exponentially weighted antecedent index, temperature extrema averaged over days and cumulative ET0. The manual aquifer candidate comes from the same well's immediately prior observed month. District-level CGWB descriptions were not assigned to individual wells. [Feature dictionary](reports/phase2/feature_dictionary.csv)

| Lead | Train | Temporal validation | Temporal test | Spatial validation | Spatial test |
|---|---:|---:|---:|---:|---:|
| 1 month | 230 | 129 | 105 | 5 | 4 |
| 3 months | 180 | 80 | 52 | 3 | 2 |
| 6 hours | 28,723 | 54,548 | 58,765 | 4,212 | 3,494 |
| 24 hours | 28,578 | 54,461 | 58,630 | 4,212 | 3,485 |

Manual example files have eight columns and three calendar predictors. Telemetry files have ten columns and five calendar predictors. Select the horizon as a separate task and exclude IDs, target timestamps and labels from predictor columns. Retrospective candidate files have 22 and 17 columns respectively including keys and lineage. The one-month manual train set has only 160 rows with three complete groundwater lags. The one-month spatial test covers four labels from one well. Three months is especially weak for geographic validation. Both telemetry horizons have substantial label support, although the unresolved sensor datum precludes interpreting forecasts as depth below ground. [Full dimensions and date ranges](reports/phase2/training_dimensions.csv) · [Forecast partitions](data/phase2/forecast/)

Monthly validation begins July 2025 and telemetry validation January 2025. Both tests begin January 2026. A row enters a partition only if both issuance and target stay within it. Connected station groups block potential aliases, matching ID codes, standardized names and sites within 100 m across both networks. SHA-256 of a fixed namespace and component key assigns modulo-10 bucket 0 to spatial validation, 5 to spatial test and the remainder to development. Held stations contribute zero training rows. Spatial evaluation permits an unseen station's own prior measurements as retrospective candidates, so this tests geographic transfer with station history. Test files were checked for integrity and leakage; no estimator, threshold optimization or performance evaluation used them.

## Reproduction

From the project root, use Python 3.13 and [the pinned dependencies](scripts/preprocessing/requirements.txt). The build checks the 15 original hashes against the Phase 1 manifest before and after execution. The separately pinned TGRAC response allows offline reruns. Outputs and executable tests use the same project-relative layout.

```powershell
.\.venv\Scripts\python.exe scripts/preprocessing/prepare.py
.\.venv\Scripts\python.exe scripts/preprocessing/test_preprocessing.py
```

The tests reconcile original record numbers, original coordinates, clean/quarantine separation, source hashes, examples against labels, station separation, chronological cutoffs, missing periods and historical lags. Weather windows are independently recomputed from original daily data, and a prefix check rebuilds features after removing later observations. [Original SHA-256 checks](reports/phase2/original_hashes.csv) · [Automated tests](scripts/preprocessing/test_preprocessing.py)

