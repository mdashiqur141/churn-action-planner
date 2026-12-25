# Data source

| | |
|---|---|
| Dataset | Iranian Churn |
| Publisher | UCI Machine Learning Repository |
| Landing page | https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset |
| Download URL | https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip |
| DOI | https://doi.org/10.24432/C5JW3Z |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Retrieved | 2026-12-25 |

Citation: *Iranian Churn* [Dataset]. (2020). UCI Machine Learning Repository.
https://doi.org/10.24432/C5JW3Z

The publisher describes the data as randomly collected from an Iranian telecom
company's database over 12 months. All attributes except `Churn` are aggregates
of the first 9 months; `Churn` is the customer's state at the end of month 12.

## What is stored here

| File | Rows | SHA-256 |
|---|---|---|
| `customer_churn.csv` | 3,150 (plus header) | `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1` |

`customer_churn.csv` is the file `Customer Churn.csv` from the UCI zip, byte for
byte (only the file name was changed). `scripts/fetch_data.py` reproduces it.

Columns as published (note the double spaces in some names): `Call  Failure`,
`Complains`, `Subscription  Length`, `Charge  Amount`, `Seconds of Use`,
`Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`, `Age Group`,
`Tariff Plan`, `Status`, `Age`, `Customer Value`, `Churn`.

The file contains no customer identifiers. It has 300 rows that exactly repeat
an earlier row; the tool drops them when loading (2,850 rows remain).
