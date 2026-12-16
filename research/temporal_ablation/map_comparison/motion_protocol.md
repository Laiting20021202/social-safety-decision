# Exploratory moving-pouch check

Added **after** the static analysis showed much higher shelf coverage for
both external maps, before computing any moving-pouch method scores. This
separate question tests whether past and present locations remain distinct
when the robot moves the carried item. Count only the same enrolled
updates. Use frozen maps without changing any settings. Longer accumulation
may help retain static stock but also keep evidence at a former location.

Inspection of motion logs for the first four visits found maximum one-second
centroid displacements of 24–29 mm. Use distance instead of a time cutoff.
At each update with supplied-pouch physics within 65 ms, pair the latest
earlier eligible update in the visit at least 75 mm (six voxels) away by
pouch centroid. Check thresholds of 50 and 100 mm separately. Never pool
the three analyses.

Use the recorded material samples of the moving shell. Consider new and
old positions separately, each at least 25 mm outside the opposite pose's
full pouch bounds. Omit points within 25 mm of the stock bounds, the deck
plane or the current visitor hand bounds, within 37.5 mm of the current
fingertips or outside the grid of voxel centers. Require at least ten points
per set. No predicted labels enter selection. Score both sets on the **current**
map using 12.5 mm support. A new-position hit and an old-position miss carry
equal weight in the location score, (new support + 1 − old support)/2.
Also report old support conditional on having a single-update hit at the
previous pose, with its own denominator.

This score asks whether the map distinguishes two recorded locations of one
item. Other scene surfaces can occur at a former position. A hit there is
not proof of a phantom obstacle, a false stop or a failure to grasp. Preserve
individual comparisons, average updates within visit, and bootstrap paired
visits as in the primary study. This is a post hoc diagnostic, not a new
primary endpoint.
