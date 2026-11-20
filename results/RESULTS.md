# ServiceScape AI results: Ogun State, Nigeria

*Produced by `run.py`. Population: WorldPop 2020 constrained. Facilities: GRID3 Nigeria health facilities v4.0 (excluding those recorded as not functional) and GRID3 schools. Roads: OpenStreetMap. Walking times on a 100 m grid (5.0 km/h on roads and paths, 4.0 km/h off-road). Facilities up to 15 km outside the state are included so border areas are not treated as unserved.*

## 1. Headline numbers

| Measure | Value |
|---|---|
| Population | 6,501,806 |
| Living in rural areas (Degree of Urbanisation) | 798,686 (12.3 %) |
| Rural settlements found (DBSCAN) | 8,713 |
| Public health facilities in the state | 909 (of 2,069 functional or unknown) |
| Public primary schools in the state | 1,384 |
| Rural population within 60 min walk of a public health facility | 77.4 % |
| Urban-centre population within 60 min walk of a public health facility | 100.0 % |
| Mean walking time to a public health facility (rural / urban centre) | 44 / 10 min |
| Rural population within 30 min walk of a public primary school | 67.8 % |
| Rural Access Index (rural people within 2 km of a tertiary-or-better road) | 58.2 % |

## 2. Access by area type

| Service | Threshold | All | Urban centre | Urban cluster | Rural | Rural people beyond |
|---|---|---|---|---|---|---|
| Public health facility, walking | 30 min | 85.8 % | 97.8 % | 79.9 % | 44.7 % | 441,344 |
| Public health facility, walking | 60 min | 97.0 % | 100.0 % | 99.3 % | 77.4 % | 180,657 |
| Any health facility (incl. private), walking | 30 min | 90.7 % | 99.4 % | 90.4 % | 51.3 % | 388,690 |
| Any health facility (incl. private), walking | 60 min | 97.9 % | 100.0 % | 99.9 % | 82.7 % | 138,133 |
| Public health facility, motorised | 30 min | 98.8 % | 100.0 % | 100.0 % | 90.4 % | 76,320 |
| Public health facility, motorised | 60 min | 99.7 % | 100.0 % | 100.0 % | 97.9 % | 16,614 |
| Public primary school, walking | 30 min | 93.3 % | 98.9 % | 93.0 % | 67.8 % | 257,045 |
| Any primary school (incl. private), walking | 30 min | 95.6 % | 99.9 % | 97.5 % | 70.8 % | 233,483 |

The motorised row assumes everyone can use the fastest vehicle on every road, so it is an upper bound.

## 3. Degree of Urbanisation

| Area type | Population | Share |
|---|---|---|
| Urban centre | 3,707,485 | 57.0 % |
| Urban cluster | 1,995,635 | 30.7 % |
| Rural | 798,686 | 12.3 % |

## 4. Rural settlements (DBSCAN + k-means)

| Type | Settlements | Population | Share of rural population | Median size (people) | Median area (km²) |
|---|---|---|---|---|---|
| Hamlet | 3,430 | 38,001 | 4.8 % | 10 | 0.04 |
| Village | 3,326 | 148,901 | 18.6 % | 38 | 0.06 |
| Large village | 1,957 | 611,784 | 76.6 % | 173 | 0.23 |

| Type | Public health ≤30 min | Public health ≤60 min | Public primary school ≤30 min | Mean walk to health (min) |
|---|---|---|---|---|
| Hamlet | 22.8 % | 61.7 % | 48.8 % | 68 |
| Village | 30.4 % | 72.0 % | 59.1 % | 55 |
| Large village | 49.6 % | 79.7 % | 71.1 % | 39 |

## 5. LGAs with the weakest access

| LGA | Population | Rural share | Public health ≤60 min walk | Public primary school ≤30 min walk | Rural people beyond 60 min |
|---|---|---|---|---|---|
| Imeko Afon | 169,437 | 48.4 % | 77.3 % | 72.2 % | 38,478 |
| Ijebu East | 188,838 | 38.3 % | 81.6 % | 78.2 % | 34,742 |
| Yewa North | 257,545 | 45.4 % | 88.7 % | 79.4 % | 29,056 |
| Odeda | 174,676 | 31.0 % | 90.1 % | 89.1 % | 15,951 |
| Ogun Waterside | 110,091 | 53.1 % | 93.4 % | 89.8 % | 7,318 |
| Ijebu North | 446,482 | 14.0 % | 95.1 % | 94.8 % | 21,661 |
| Obafemi Owode | 406,771 | 20.6 % | 96.7 % | 92.3 % | 10,956 |
| Abeokuta North | 429,410 | 12.4 % | 97.3 % | 92.9 % | 11,628 |

Full table: `tables/access_by_lga.csv`.

## 6. Where new public health facilities would help most (MCLP, 60-minute walk)

2,907 rural settlements have people living more than 60 minutes' walk from a public health facility, 180,657 people in total. 600 of these settlements were tested as possible sites.

| Budget (new facilities) | People newly within reach | Share of those currently beyond reach | People per facility | Solver |
|---|---|---|---|---|
| 5 | 28,443 | 15.7 % | 5,689 | Optimal |
| 10 | 45,348 | 25.1 % | 4,535 | Optimal |
| 20 | 72,583 | 40.2 % | 3,629 | Optimal |
| 30 | 93,669 | 51.8 % | 3,122 | Optimal |

Checked on the full 100 m grid, the 20 sites chosen for a budget of 20 would bring 66,493 more rural residents within 60 minutes' walk of a public health facility, raising rural coverage from **77.4 %** to **85.7 %**. Site coordinates and the LGA of each site are in `tables/proposed_health_sites_p20.csv`.

## Figures

![01_walking_time_public_health](figures/01_walking_time_public_health.png)

![02_walking_time_public_school](figures/02_walking_time_public_school.png)

![03_urbanisation_and_rural_settlements](figures/03_urbanisation_and_rural_settlements.png)

![04_access_gap_by_area_and_lga](figures/04_access_gap_by_area_and_lga.png)

![05_optimal_new_health_sites](figures/05_optimal_new_health_sites.png)
