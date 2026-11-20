# ServiceScape AI

**Machine learning and spatial optimisation for equitable rural service planning in Nigeria**

Atta Albert · Python, machine learning (DBSCAN, k-means), network travel-time modelling, integer optimisation · Case study: Ogun State

---

## Why this project

Planning a new clinic or school in rural Nigeria usually starts with a question nobody can answer well: *who is actually far from services, and where would one more facility help the most people?* Official settlement lists miss many hamlets, and distance on a map says little about how long a journey really takes on foot.

This project answers that question with open data. It finds every rural settlement, works out how long people there walk to the nearest **public** health facility and **public** primary school, and then uses optimisation to choose sites for new facilities that bring the most people within reach. Everything runs from one script and can be repeated for any Nigerian state by changing one line in [`config.yaml`](config.yaml).

## Main findings for Ogun State

Full results, tables and maps: [`results/RESULTS.md`](results/RESULTS.md).

- **A clear urban–rural gap.** Rural residents walk **44 minutes** on average to the nearest public health facility, compared with **10 minutes** in the urban centres. Only **45 %** of the rural population lives within 30 minutes' walk, against 98 % in the urban centres.
- **Small places are worst off.** In hamlets, only 23 % of people are within 30 minutes of a public health facility, and fewer than half are within 30 minutes of a public primary school.
- **The gaps are concentrated.** Imeko Afon, Ijebu East and Yewa North have the weakest access. Together they hold over 100,000 rural residents who are more than an hour's walk from public health care.
- **Targeted investment works.** About 180,000 rural residents live more than 60 minutes' walk from a public health facility. Twenty well-placed new facilities would bring about **66,000** of them within reach, raising rural coverage from 77 % to 86 %. The first five sites do the most good, at about 5,700 people each.

![Walking time to the nearest public health facility](results/figures/01_walking_time_public_health.png)

## Method

| Step | What happens | Method |
|---|---|---|
| 1. Rural or urban? | Every square kilometre is classed as urban centre, urban cluster or rural | **Degree of Urbanisation**, the method adopted by the UN Statistical Commission (2020) |
| 2. Find rural settlements | Populated 100 m cells close to each other are grouped into settlements | **DBSCAN** clustering (unsupervised machine learning) |
| 3. Describe them | Settlements are grouped into hamlets, villages and large villages by size, area and density | **k-means** clustering |
| 4. Travel time | Walking time from every 100 m cell to the nearest facility, along roads and paths where they exist and across country where they do not | Least-cost path (Dijkstra) over an OpenStreetMap friction surface |
| 5. Who is served? | Share of people within 30 and 60 minutes, by area type, settlement type and LGA; SDG 9.1.1 Rural Access Index | Zonal statistics |
| 6. Where to build | Choose up to *p* new public health facilities to bring the most unserved people within 60 minutes' walk | **Maximal Covering Location Problem**, solved exactly as an integer programme (PuLP + CBC) |

The optimisation is:

$$
\max \sum_i w_i\,y_i \quad \text{subject to} \quad y_i \le \sum_{j \in N_i} x_j,\qquad \sum_j x_j \le p,\qquad x_j, y_i \in \{0,1\}
$$

where $w_i$ is the number of people in settlement $i$ who are currently beyond 60 minutes, $N_i$ is the set of candidate sites that can reach $i$ within 60 minutes, and $x_j = 1$ if a facility is built at site $j$.

### Where machine learning comes in

- **Population itself is AI-derived.** WorldPop's 2020 constrained population uses a Random Forest model to distribute census-based totals onto buildings that were mapped from satellite imagery by deep learning.
- **DBSCAN** turns those 100 m population cells into settlements, without needing a list of village names.
- **k-means** groups the settlements into types so that results can be reported for hamlets, villages and large villages separately.

## Data

All data are open.

| Data | Source | Licence |
|---|---|---|
| Population, 100 m, 2020 | WorldPop, constrained estimates (Bondarenko et al., 2020) | CC BY 4.0 |
| Health facilities | GRID3 Nigeria Health Facilities v4.0 | CC BY 4.0 |
| Schools | GRID3 Nigeria Schools | CC BY 4.0 |
| State and LGA boundaries | geoBoundaries (source: GRID3) | CC BY 4.0 |
| Roads and paths | OpenStreetMap contributors | ODbL |

Facilities recorded as not functional are excluded. Public facilities are the planning focus because they are what government builds and funds; private facilities are reported as a sensitivity test.

## Running it

Python 3.10 or newer.

```bash
git clone https://github.com/GeoAlbertX/servicescape-ai.git
cd servicescape-ai
pip install -r requirements.txt
python tests/test_methods.py
python run.py
```

The first run downloads about 170 MB of data into `data/raw/` and takes 5–10 minutes, most of it the road download. Later runs use the cached data and take about 4 minutes. To study another state, change `state` in `config.yaml`.

## Repository layout

```
config.yaml          study area, speeds, thresholds and optimisation settings
run.py               runs the whole analysis
src/data.py          downloads and prepares the open data
src/settlements.py   Degree of Urbanisation, DBSCAN settlements, k-means typology
src/access.py        friction surface and travel-time model
src/optimise.py      Maximal Covering Location Problem
tests/               checks of each method against known answers
results/             RESULTS.md, figures and CSV tables
```

## Limitations

- **Walking speeds are assumptions** (5 km/h on roads and paths, 4 km/h off-road). Rivers, swamps and seasonal flooding are not yet treated as barriers, so some journeys in the wet season will be longer than modelled.
- **OpenStreetMap is incomplete** in rural areas. Missing paths make the model slightly pessimistic about access.
- **Facility data record location, not quality.** A facility counted as accessible may lack staff, drugs or opening hours.
- **WorldPop 2020** is a modelled estimate, and Ogun has grown since then.
- **Candidate sites** are limited to existing rural settlements of at least 50 people. Land availability, cost and staffing are not modelled.
- OpenStreetMap does not record which roads are passable all year, so tertiary-and-better roads are used as a proxy for the Rural Access Index.

## Next steps

- Add rivers and wetlands from satellite water maps as barriers, and model the rainy season separately.
- Check the travel-time model against journey times reported in household surveys.
- Repeat the analysis for a northern state, such as Niger or Kaduna, to compare settlement patterns.
- Extend the optimisation to schools, and to combined clinic-and-school sites.

## References

- Church, R. & ReVelle, C. (1974). The maximal covering location problem. *Papers of the Regional Science Association* 32: 101–118. https://doi.org/10.1007/BF01942293
- Dijkstra, L., Florczyk, A. J., Freire, S., Kemper, T., Melchiorri, M., Pesaresi, M. & Schiavina, M. (2021). Applying the Degree of Urbanisation to the globe: A new harmonised definition reveals a different picture of global urbanisation. *Journal of Urban Economics* 125: 103312. https://doi.org/10.1016/j.jue.2020.103312
- Ester, M., Kriegel, H.-P., Sander, J. & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of KDD-96*, 226–231.
- Weiss, D. J. et al. (2020). Global maps of travel time to healthcare facilities. *Nature Medicine* 26: 1835–1838. https://doi.org/10.1038/s41591-020-1059-1
- Bondarenko, M., Kerr, D., Sorichetta, A. & Tatem, A. J. (2020). Census/projection-disaggregated gridded population datasets for 51 countries across sub-Saharan Africa in 2020 using building footprints. WorldPop, University of Southampton. https://doi.org/10.5258/SOTON/WP00682
- GRID3 (2025). GRID3 Nigeria Health Facilities v4.0 and Schools. https://data.grid3.org
- UN Statistical Commission (2020). A recommendation on the method to delineate cities, urban and rural areas for international statistical comparisons. https://unstats.un.org/unsd/statcom/51st-session/documents/BG-Item3j-Recommendation-E.pdf

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Data remain under their providers' licences, listed above.
