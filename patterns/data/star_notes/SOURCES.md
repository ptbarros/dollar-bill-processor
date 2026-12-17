# Star-note data sources

| Files | Source | Terms |
|---|---|---|
| `bep_printings_<denom>_<series>.csv` | Bureau of Engraving and Printing [monthly production reports](https://www.bep.gov/currency/production-figures/monthly-production-reports), FY2003 on. Built with `tools/fetch_bep_reports.py` + `tools/parse_bep_reports.py`. | US government work, public domain. |
| `printings_<denom>_<series>.csv` | Star-note charts at [USPaperMoney.io](https://www.uspapermoney.io/) (e.g. `/serials/f1995_s.html`). Built with `tools/parse_star_tables.py`. The app uses these rows only for printings before Oct 2002, which the BEP reports don't cover. | The owner invites reuse (below). |
| `extra_printings.csv` | Printings added by hand that the BEP reports leave out. Each row's `note` says where its figures came from. | As noted per row. |

Data from mycurrencycollection.com is **not** used (no permission). The app only
links to its lookup page.

## USPaperMoney terms

From the "Legalese" section of https://www.uspapermoney.io/about.html (identical
on https://www.uspapermoney.info/about.html), retrieved 2026-12-16:

> In theory, this site is © 2000-2020 USPaperMoney.io. So feel free to use,
> copy, steal, &c. anything you'd like; that's what I've put it there for.
>
> Except as noted, all currency images are my own scans of notes that are or
> were in my possession. I don't mind if you copy them, but please, if you use
> any of my images on another site, copy them to your own webspace first;
> don't make me pay for the bandwidth.

We use the site's text tables only, not its images. Credited in the README and in
Tools → Star Note Runs.
