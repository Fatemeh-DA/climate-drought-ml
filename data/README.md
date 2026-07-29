# Data

The datasets used in this study are publicly available and therefore are **not redistributed** with this repository.

Before running the pipeline, download the datasets described below and place them directly in this `data/` directory.

After downloading, the directory should look similar to

```text
data/
├── ir.shp
├── monthly_data.nc
├── NAO.csv
├── ONI.csv
├── SOI.csv
└── README.md
```

---

## ERA5 Climate Data

Download the **ERA5 Monthly Averaged Reanalysis** dataset from the Copernicus Climate Data Store (CDS):

https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means

A free CDS account is required before submitting a data request.

Use the following settings:

| Setting | Value |
|---------|-------|
| Dataset | ERA5 Monthly Averaged Reanalysis |
| Format | NetCDF |
| Region | North: 39°, West: 49°, South: 36°, East: 57° |

Download the following variables:

- 2 m temperature
- 2 m dewpoint temperature
- Total precipitation
- Mean sea level pressure
- 10 m u-component of wind
- 10 m v-component of wind
- 10 m wind speed

Save the downloaded file as

```text
monthly_data.nc
```

and place it in this directory.

---

## Climate Indices

Download the monthly climate indices from NOAA.

| Index | Source |
|-------|--------|
| NAO | https://www.cpc.ncep.noaa.gov/products/precip/CWlink/pna/norm.nao.monthly.b5001.current.ascii.table |
| SOI | https://www.cpc.ncep.noaa.gov/data/indices/soi |
| ONI | https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php |

Rename the downloaded files to

- `NAO.csv`
- `SOI.csv`
- `ONI.csv`


---

## Administrative Boundary

Place the Iran administrative boundary shapefile in this directory.

Save it as `ir.shp`.


---

## Notes

The preprocessing scripts assume that all input files are located directly in the `data/` directory.