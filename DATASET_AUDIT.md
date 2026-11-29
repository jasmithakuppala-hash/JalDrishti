# JalDrishti | Hyderabad water stress dataset audit

**Phase 1 review · 28 November 2026 · DataNyx UrbanTech PS 1705**

The eight observation files contain **4,566,545 records**. The **monthly manual well series** is the strongest candidate for a long-history groundwater target. It spans 229 months, measures depth below ground, and overlaps daily weather at one Hyderabad point throughout. The most consequential obstacle to ward forecasting is well identity and location. Of 35 manual wells labelled Hyderabad district, 31 plot outside the supplied GHMC outline. Several wells labelled for distant districts plot inside it. A spatial join alone would assign years of measurements to the wrong communities if those coordinates are erroneous.

**Decision for review.** A monthly, well-level feasibility study can proceed after review of the target wells and weather provenance. High-frequency groundwater requires a separate sensor and datum review. The supplied records do not establish ward-wide forecast accuracy, an operational stress threshold, or the relationship between groundwater depth and household water supply.

## Source inventory

All 15 originals total **612,695,013 bytes**. File types were checked by parsing contents. CSV counts exclude headers. GeoJSON counts refer to features and the union of property names. A report has pages and no single table schema. Exact times, field names (including embedded newlines), per-field missing counts, file sizes and SHA-256 fingerprints are in the [source summary](reports/audit/dataset_summary.csv).

| Original file | Detected content | Records × fields or pages | Bytes | Observed dates or document vintage |
|---|---|---:|---:|---|
| ground_water_level_manual_monthly_telangna_2007_2026.csv | Manual observation CSV | 188,877 × 14 | 25,564,190 | 1 May 2007 – 1 May 2026 |
| gwl_tel_6_hourly_telangana_gw_ts_2021_2025.csv | Groundwater telemetry CSV | 2,988,506 × 21 | 409,406,501 | 1 Jan 2021 – 31 Dec 2025 |
| gwl_tel_6_hourly_telangana_gw_ts_2026_2030.csv | Groundwater telemetry CSV | 755,015 × 21 | 95,392,651 | 1 Jan – 27 Nov 2026 |
| rainfall_tel_hr_telangana_sw_ts_2021_2025.csv | Rain telemetry CSV | 72,223 × 20 | 9,131,690 | 30 May 2023 – 31 Dec 2025 |
| rainfall_tel_hr_telangana_sw_ts_2026_2030.csv | Rain telemetry CSV | 37,430 × 20 | 4,710,269 | 1 Jan – 27 Nov 2026 |
| Telangana_combined_weather_data.csv | Mandal weather CSV | 445,212 × 10 | 28,477,227 | 1 Feb 2023 – 31 Jan 2025 |
| open-meteo-17.40N78.46E505m.csv | Metadata table and daily weather CSV | 1 × 6 metadata, 7,266 × 5 daily | 226,010 | 1 Jan 2007 – 22 Nov 2026 |
| rainfall_districtwise_daily_imd.csv | National district rainfall CSV | 72,016 × 22 | 11,780,042 | 19 Aug – 26 Nov 2026 |
| ghmc-area.geojson | GeoJSON FeatureCollection | 1 × 10 | 73,069 | 3 Jan 2018 export |
| ghmc-wards.geojson | GeoJSON FeatureCollection | 145 × 10 | 586,420 | 3 Jan 2018 export |
| ghmc-zones.geojson | GeoJSON FeatureCollection | 5 × 10 | 154,881 | 3 Jan 2018 export |
| 17001330861309419758file.pdf | PDF 1.4, Hyderabad | 61 pages | 5,452,022 | June 2022 |
| 1700134996769730988file.pdf | PDF 1.4, Medchal–Malkajgiri | 65 pages | 5,249,881 | March 2022 |
| rangareddy_naquim_final.pdf | PDF 1.4, Rangareddy | 60 pages | 5,818,143 | March 2022 |
| 1772444931125638582file.pdf | PDF 1.7, parts of Vikarabad and Rangareddy | 130 pages | 10,672,017 | 2025 |

The four telemetry exports have disjoint date ranges **within each measurement type**. The 2030 endpoint in two filenames is an export partition label. Open-Meteo declares Asia/Kolkata and UTC +19,800 seconds. The other observation tables supply dates or acquisition times without a timezone or publication timestamp.

## Groundwater observations

| Measure | Manual monthly | GW telemetry 2021–25 | GW telemetry 2026 |
|---|---:|---:|---:|
| Distinct well IDs or station names, statewide | 1,769 | 905 | 665 |
| Distinct district + ID/name keys, statewide | 1,769 | 918 | 678 |
| Raw district labels | 37 | 33 | 33 |
| Finite level observations | 188,850 | 2,988,251 | 755,015 |
| Observed calendar dates statewide | 229 | 1,812 | 331 |
| Finite nominal slots / possible slots within each location's active span | 188,850 / 200,067 | 1,621,631 / 3,942,184 | 752,849 / 875,164 |
| District + ID/name keys plotting inside GHMC | 92 | 96 | 92 |
| Rows plotting inside GHMC | 7,454 | 184,246 | 115,769 |
| Hyderabad district-labelled stations | 35 | 40 | 40 |
| Hyderabad district-labelled rows | 3,481 | 62,518 | 46,331 |

**Manual levels.** SGWD-Telangana supplies well ID, site, district, block, village, coordinates, depth, aquifer class and measurement date. All well types are recorded as `Peizometer`. Of the rows, 146,495 are classified unconfined and 42,382 semi-confined/confined. Well depths span 15–160 m. Larger water levels in mbgl denote deeper water. Numeric values span −0.73 to 102.5 mbgl, including 5 negative and 218 zero readings. In **1,077 rows** the reported water depth exceeds the recorded well depth. Check datum, attribution and construction records before using those labels. Of 27 nonnumeric levels, 23 are blank/whitespace, one is a dash, one a question mark and two say `Dry`. Retain dry-well observations as a separate condition. Turning them into zero would reverse their meaning.

There is a record somewhere in Telangana in each of the 229 months. Dates fall on the 1st (173,189 rows), 18th (11,867) or 19th (3,821). A first-of-month date cannot establish that the whole month's rain was known at measurement. Hyderabad district's 35 well IDs have a median of 97 finite observed months and a range of 1–228. Its 3,480 finite observations offer substantially less training history than the statewide row count suggests.

**Sensor identity and datum.** Telemetry labels the reading only as metres. RL_MSL is missing throughout. Negative values account for 2,745,391 rows in the earlier file and 738,905 in 2026. The finite statewide ranges are −3,014.61 to 84,464.44 m and −106.671 to 2,839,585.5 m respectively. The earlier file also has 255 literal `NaN` readings. Absolute value or global sign reversal would mix sensor conventions and preserve extreme errors. Establish sign, reference, installation history and physically plausible limits per instrument before aggregating or combining sources.

The nominal six-hour grid is 00, 06, 12 and 18 hours on the source clock. **1,365,726** earlier rows and **921** later rows occur outside it. Their timestamps are valid. They need cadence review before resampling. Inside the outline, finite observations occupy 59.87% and 88.41% of nominal slots within active location spans respectively. Hyderabad **district-labelled** GW telemetry begins on **27 January 2024**, even though the statewide export begins in 2021.

**Geographic discrepancies.** The four Hyderabad-labelled manual IDs inside the outline account for only 67 records, from August 2024 to May 2026. The other 31 contribute 3,414 outside. Conversely, 18 manual IDs labelled Mahabubabad and 13 labelled Bhupalpally fall inside. For example, manual well 1047, Jadalpet, is supplied at 17.442333° N, 78.443916° E. Well 20220673 has two coordinates on overlapping dates, one inside GHMC and one outside. The GIS results describe the submitted coordinates. They do not validate the physical wells.

Telemetry also reuses names. Hyderabad station `Bahadurpura_1` appears at both (17.314944, 78.445694) and (17.351000, 78.458000), in latitude–longitude order. Earlier station `TSGWD_8013` has 5,664 records at 37.90944444° N, 77.05222222° E, an implausible Telangana latitude. Reconcile station IDs and coordinates against an agency registry before issuing locality alerts. The [location register](reports/audit/locations.csv) preserves each observed metadata combination, its raw coordinate precision, dates, row counts, and all intersecting ward and zone names.

## Rainfall and weather coverage

| Source | Spatial support | Coverage and consequence |
|---|---|---|
| Hourly rain telemetry | 38 named gauges in 22 districts in each export. None inside the GHMC outline. | 896 distinct dates through 2025 and 320 in 2026. On-the-hour observations occupy 63,587 / 738,796 (8.61%) and 35,533 / 265,948 (13.36%) of active-span hours. Neither partition records a zero. Absence could represent event-only reporting, downtime or omitted dry periods. A gap cannot establish zero rain. |
| Mandal weather | 612 district–mandal combinations in 33 districts. Hyderabad has 16 mandals and 11,696 daily rows. No point coordinates. | 594 combinations have 731 days and 18 have 611. Daily records are complete within each combination's observed first-to-last span. Hyderabad has two years of local rain, temperature, humidity and wind. The source ends in January 2025. |
| Open-Meteo | One point at **17.398945° N, 78.457085° E**, elevation 505 m per filename. Inside Ward 73 Vijay Nagar Colony, Central Zone in the supplied layers. | All 7,266 calendar days are present. Daily precipitation spans 0–82.7 mm and FAO reference evapotranspiration 0.61–10.83 mm. This is a candidate city-scale weather covariate. The export omits the generating product, version and availability history. |
| IMD district daily | 728 state–district combinations nationwide. Telangana has 33 districts and 3,267 rows. Hyderabad has 99 rows. No point coordinates. | Only 99 of 100 calendar days are present, with 31 October 2026 absent across the file. There is no overlap with the manual target, which ends in May 2026. It overlaps recent telemetry and can provide a short district-level cross-check. |

The nearest supplied rain gauge to the Open-Meteo point is **Kondapochamma Resrvoir**, labelled Siddipet, approximately **48.1 km** away by great-circle distance. Assigning that gauge to each Hyderabad ward would imply spatial precision the source cannot support.

Hourly gauge values span −448.5 to 3,406 mm in the earlier export and −438.5 to 525 mm in 2026. There are 19 and 6 negative readings respectively. Verify resets, increments versus accumulated totals, and sensor faults before summing. Mandal rain spans 0–618.5 mm/day. Three rows have minimum temperature above maximum, five have humidity outside 0–100%, and 20 have minimum humidity above maximum. These checks can overlap.

In the IMD file, all 897 rows with daily category `ND` have a numeric daily actual of zero and a blank departure. The same zero/ND pairing occurs for 681 weekly, 423 cumulative and 473 monthly values. Separate ND from measured dry weather pending the category dictionary. Daily, weekly and monthly departure fields contain 552, 242 and 25 nonempty entries respectively without a percent sign. Amount units are absent from the headers. Verify the release dictionary before interpreting amounts as mm or standardizing departure values. The raw state keys include spelling variants such as TAMIL NADU and TAMILNADU.

## Duplicates and missing data

No table has an exact duplicate **across every original field**. Serial numbers conceal repeated telemetry payloads. “Excess” below counts rows after the first in a key group. A conflict counts a key group with multiple distinct finite readings. All eight daily/monthly/telemetry tables had zero unparseable primary dates.

| Source | Excess rows on observation key | Excess identical rows ignoring serial | Conflicting keys | Conflicting keys after adding coordinates |
|---|---:|---:|---:|---:|
| Manual | 21 | n/a | 0 | n/a |
| GW telemetry 2021–25 | 16,027 | 3 | 16,022 | 1,146 |
| GW telemetry 2026 | 13,147 | 2 | 13,145 | 1,243 |
| Rain telemetry 2021–25 | 6,027 | 5,599 | 428 | 428 |
| Rain telemetry 2026 | 1,792 | 1,173 | 619 | 619 |
| Mandal weather, Open-Meteo, IMD | 0 each | n/a | 0 each | n/a |

Manual keys are well ID + date. Telemetry keys are district + station + acquisition time. Daily keys use district + mandal + date for mandal weather, state + district + date for IMD, and date for the single Open-Meteo point. Adding coordinates is a diagnostic for name reuse. Even after doing so, the earlier and later groundwater partitions retain 1,149 and 1,245 excess rows. Arbitrary “last row wins” could change the target.

Missing counts treat empty and whitespace-only strings, dash, question mark, NA, N/A, null and NaN as missing after trimming and case normalization. Dry is counted separately. The raw properties in all three boundary layers are populated. Both weather exports have no missing observation fields under this definition. All rain telemetry rows lack tehsil, block, village and six river/basin fields. Both groundwater telemetry exports lack all six river/basin fields and RL_MSL. The earlier file lacks block and village on 1,645,322 rows each and tehsil on 1,635,993. The later file lacks block and village throughout and tehsil on 751,245 rows. The [numeric profile](reports/audit/numeric_profile.csv) records finite ranges, sign counts and nonnumeric tokens for each profiled measurement.

## GHMC boundary inspection

The files identify OpenStreetMap, ODbL and the Overpass export tool. All three are 3 January 2018 snapshots. District, ward, zone and municipal corporation are different spatial units. A 2026 administrative assignment needs an authoritative, dated boundary and a ward crosswalk.

| Layer | Geometry and extent (west, south, east, north in degrees) | Topology against the supplied GHMC outline |
|---|---|---|
| GHMC | 1 MultiPolygon · 78.2387067, 17.2916377, 78.6223912, 17.5608321 | All geometry valid |
| Wards | 140 Polygons and 5 MultiPolygons · 78.2717512, 17.2916377, 78.6212303, 17.5608321 | Union leaves **9.78%** of outline uncovered and lies entirely inside it |
| Zones | 2 Polygons and 3 MultiPolygons · same bounding box as GHMC | Union leaves **0.72%** uncovered and extends beyond GHMC by **0.021%** of outline area |

All 151 features have valid geometry and unique feature IDs within their layers. Within-layer overlaps are negligible at floating-point precision. Overlay percentages use planar area ratios in the source longitude/latitude system and are approximate. No geometry was changed. The five zone labels are East, South, North, West and Central.

Ward names span numbers 1–150. Numbers 3, 4, 11, 13, 31 and 113 are absent. Two distinct features carry number 37, Rein Bazar and Kurmaguda. Use feature IDs for this snapshot. The submitted groundwater coordinates fall in only **73 of the 145 named wards** across all three groundwater files, before site verification. Five in-outline manual location entries lack a ward match. Missing polygons and unmonitored wards both matter to a government coverage map. The [boundary feature catalogue](reports/audit/boundary_features.csv) preserves names, IDs, extents, validity and OSM properties.

## CGWB hydrogeology

References below use one-based **PDF page numbers**. The extracted values apply to the report's study area, aquifer and assessment year. They provide context for stratifying wells or interpreting stress. Applying a district average to individual wells would imply unsupported local precision.

| Report | Evidence from the supplied PDF | Forecasting implication |
|---|---|---|
| Hyderabad, June 2022 | Weathered granite/gneiss is 5–25 m thick in the detailed district description. Fractured aquifers extend to about 200 m. Reported transmissivity spans 0.48–202 m²/day. The 2020 assessment gives 97.86 million m³ net availability and 95.25 million m³ gross draft. Eight of 16 mandals were overexploited. [PDF pp. 48–49](17001330861309419758file.pdf#page=48) · [p. 52](17001330861309419758file.pdf#page=52) | Separate shallow and fractured aquifers. The report attributes substantial recharge to pipeline losses and sewage/flood contributions. Rainfall alone cannot explain all urban groundwater changes. |
| Medchal–Malkajgiri, March 2022 | Shallow unconfined aquifers generally extend to around 30 m. Weathered granite/gneiss transmissivity is 0.09–93 m²/day. Reported deeper fracture depths span 11–196 m. The 2020 assessment places Bachpalle, Balanagar, Kukatpally and Quthbullapur in the critical class. [PDF p. 44](1700134996769730988file.pdf#page=44) · [p. 49](1700134996769730988file.pdf#page=49) | Use dated management classes for geographic context. Shallow and deep response times may differ even at nearby wells. |
| Rangareddy, March 2022 | Basalt overlies granite in parts of Chevella and Shakarapalle. Deep fractures occur at 25–199 m. The 2020 assessment lists 381 million m³ net availability, 308 million m³ gross draft and 101% development in Serilingampally. [PDF pp. 34–35](rangareddy_naquim_final.pdf#page=34) · [p. 38](rangareddy_naquim_final.pdf#page=38) | Use lithology and aquifer class where mapped or documented for a well. District totals cannot supply a ward's abstraction history. |
| NAQUIM 2.0, 2025 | The study covers about 750 km² in six mandals across parts of Vikarabad and Rangareddy. The executive summary assigns 67% of the area a weathered thickness of 10–20 m. Fractures span 8–196 m and deeper-well yields range from below 1 to 6 L/s. Potential-zone validation uses water-level fluctuations and well observations. [PDF p. 15](1772444931125638582file.pdf#page=15) · [p. 50](1772444931125638582file.pdf#page=50) · [p. 77](1772444931125638582file.pdf#page=77) | Keep the footprint limited to the six studied mandals. Historical backtests using the derived potential zones could reuse information from target wells. |

All four files opened. The 2025 file ends with a truncated PDF end marker and has no extractable text on PDF pages 4–6. Both the 130-page count and the cited text-bearing pages were readable. Figures and mapped aquifers have not been digitized into station attributes.

## Integration and validation decisions

| Target or decision | Evidence of overlap | Eligible use and outstanding decision |
|---|---|---|
| Monthly manual groundwater + Open-Meteo | The daily weather series covers every manual measurement month. | Strongest long-history candidate. Keep one target per verified well-month. Compute antecedent precipitation, ET0 and temperature using only dates available at issue time. A single weather point gives all wells the same weather history. |
| Monthly manual groundwater + mandal weather | 497 Hyderabad-labelled manual rows fall in the weather period. **449** match district, mandal and exact date after case/whitespace normalization. The remaining 48 carry the block spelling Ammerpet. | Verify the Ammerpet/Ameerpet crosswalk and the well register. The exact-date check establishes joinability. Actual features should use completed antecedent periods. |
| GW telemetry + weather | Hyderabad-labelled telemetry overlaps mandal weather from 27 Jan 2024 through 31 Jan 2025. The Open-Meteo point overlaps through 22 Nov 2026. IMD overlaps only the late-2026 window. | Candidate separate daily or monthly target after instrument QA, timestamp harmonization and minimum-observation rules. IMD can check recent district rain. Its short record cannot support a multiyear manual-target experiment. |
| GW telemetry + manual wells | The networks overlap in calendar time up to May 2026. They lack a shared, demonstrated instrument identifier and common vertical datum. | Use an agency well crosswalk, screen depth and same-well paired measurements for calibration. Keep unmatched series separate. Name or nearest-coordinate matches alone cannot establish equivalence. |
| Hourly rain gauges + groundwater | State-level temporal overlap, with zero gauge locations in the supplied city polygon. | Regional sensitivity analysis may be feasible after checking gauge uptime and distances. Direct ward rainfall attribution lacks local gauge support. |
| GHMC boundaries + reports | 2018 spatial snapshots, 2022 district reports and a 2025 peri-urban report have different footprints and vintages. | Use dated spatial attribution, explicit unmatched areas and page-referenced aquifer context. Obtain authoritative boundaries and well-specific aquifer linkage for operational use. |

**Leakage controls for review**

1. Define forecast issue time, horizon and label separately. Predict a future well measurement using only information available by issuance. Manual measurements on the first of the month cannot use that month's realized rainfall, daily extrema or end-of-day ET0.
2. IMD departures, weekly/monthly/cumulative totals and categories summarize periods. Parse both ends of the period and check publication lag. Do not backfill final totals or revised weather into earlier issue dates. The Open-Meteo export has no archived forecast issue times.
3. Resolve duplicate keys and station aliases before forming train/evaluation partitions. Co-located sensors, manual–telemetry pairs and simultaneous regional weather records can cross-contaminate a random row split. Use chronological rolling origins and, separately, hold out entire verified sites or spatial groups to evaluate geographic transfer.
4. Build lags, imputations, climatologies, thresholds, scaling and calibration on the training past only. Leave a horizon-appropriate gap where rolling windows or labels overlap. Centered interpolation across held-out dates would expose future groundwater.
5. Assess groundwater predictions by lead time, season, aquifer and station coverage against persistence and seasonal baselines. Determine stress thresholds with the responsible agency. Extraction classes from a 2020 assessment and zones validated with groundwater records cannot serve as independently observed future ward outcomes.

## Reproduction and file layout

The project root retains the 15 inputs under their supplied names. Audit code lives in [scripts/audit](scripts/audit/). Machine-readable evidence lives in [reports/audit](reports/audit/). Keeping input discovery at the root and generated tables in a separate directory prevents a rerun from ingesting its own output.

| Output | How to use it |
|---|---|
| [dataset_summary.csv](reports/audit/dataset_summary.csv) | One row per source. JSON cells preserve exact field lists, null counts, metadata and diagnostic details. Blank metrics indicate inapplicable fields. |
| [locations.csv](reports/audit/locations.csv) | One row per distinct source location/metadata combination. Filter by source, district, site, coordinates or GHMC match. Administrative aggregates have no fabricated station coordinates. |
| [district_coverage.csv](reports/audit/district_coverage.csv) | Rows, finite primary readings, station IDs, date span and observed days for each source and raw state/district combination. |
| [monthly_coverage.csv](reports/audit/monthly_coverage.csv) | Calendar-month row counts, finite readings, active station IDs and observed days by source and raw district. Missing month combinations have no observations. |
| [numeric_profile.csv](reports/audit/numeric_profile.csv) | Finite ranges and unparsed tokens for groundwater, well depth, rain amounts, weather and IMD actuals/normals. |
| [boundary_features.csv](reports/audit/boundary_features.csv) | Feature-level inventory with full source properties. |

The manual CSV requires a single-byte decoding for some names. The audit used Windows-1252. The other CSVs decoded as UTF-8. IMD has quoted line breaks in labels and period fields. Counting physical lines gives incorrect results. The audit parses Open-Meteo's metadata table independently, preserves source spellings, and keeps district name variants visible. The manual file's 37 distinct district labels reduce to 33 after case folding.

Slot coverage counts distinct finite measurements on nominal slots from each source location's first to last observation. Manual slots are calendar months, including mid-month visits. Hourly slots require minute zero, and groundwater telemetry also requires an hour divisible by six. Counts are summed across location records, so recorded coordinate changes can split a physical site. Coverage excludes time before the first and after the last observation. It measures presence, not sensor accuracy. Point-in-polygon uses longitude first and includes boundary points. Missing coordinates in administrative tables give an unassessed spatial match.

Run from the project root in a Python environment with the [audit dependencies](scripts/audit/requirements.txt).

```powershell
python -m pip install -r scripts/audit/requirements.txt
python scripts/audit/audit.py
python scripts/audit/verify.py
```

The audit hashes every original before and after profiling. The verifier recomputes SHA-256 and byte size, independently parses every observation with Python's CSV reader, checks field names, widths, counts and time ranges, and reconciles location, district and monthly totals. It also checks every feature collection and PDF page count. The Markdown records the scientific interpretation of this snapshot and should be reviewed again if the source hashes change.
