# Point-in-time data design

Future local loaders should preserve event time, actual availability time,
revision/vintage and source identity. At decision time `t`, a feature is usable
only when both event and availability times are no later than `t`. Join
asynchronously using the latest *available* vintage, never a later revision.
Example: an observation dated Monday but released Tuesday cannot inform a
Monday forecast. If vintage or publication time is unknown, do not silently
assume it was available at observation time.

Sort and validate timestamps/time zones, handle duplicates and missing data
explicitly, and calculate rolling features using only observations available
at the decision time. Split chronologically by decision time. Purge training
and validation examples whose label windows cross the next split boundary;
fit imputation and normalization only on the remaining training data. Example:
if training ends at `t=10`, a target spanning `(9,12]` must not enter training.
Define inclusivity and horizon units for each dataset. Avoid random splitting.

Potential sources include FI-2010 or another accessible order-book dataset,
LOBSTER, FRED and Yahoo Finance. Verify each provider's current licensing,
redistribution, access, cost and download instructions before use: availability
and rights vary, and LOBSTER may require paid access. FRED releases and
revisions need point-in-time vintages; ordinary revised downloads are not
automatically point-in-time. These sources are proposals, not bundled data.
Keep downloaded raw datasets local and out of version control.
