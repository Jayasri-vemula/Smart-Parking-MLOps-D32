# Dataset data dictionary

| Column | Meaning | Expected form |
|---|---|---|
| `occupancy` | Current parking occupancy | Integer percentage, 0–100 |
| `arrivals` | Expected/observed incoming vehicles | Non-negative count |
| `visitors` | Visitor-related vehicles | Non-negative count |
| `departures` | Vehicles leaving | Non-negative count |
| `occupancy_ratio` | Occupancy divided by 100 | 0–1 ratio; source column retained for reference |
| `arrival_pressure` | Source-provided arrival pressure | Source value; shared feature code recomputes raw arrivals + visitors |
| `risk` | Target class | 0 = Normal, 1 = At Risk |
| `condition` | Observation category | Regular or Festival |

The model feature pipeline recomputes `occupancy_ratio`, `arrival_pressure`, and `projected_occupancy` from the four raw numeric inputs. This avoids relying on precomputed columns that are unavailable in the API request.
