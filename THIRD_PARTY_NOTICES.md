# Third-party software, data and attribution

The root MIT LICENSE applies to the authors' custom software and its associated
software documentation. Copyright (c) 2026 Hao Ding.

The MIT software license does not relicense monitoring observations, geographic
data, third-party software, map database contents, photographs or the manuscript.
Retain all existing provider notices, source manifests, citations and license
conditions when using or redistributing these materials.

## Monitoring records

- Chengdu workbooks are author-provided, cleaned archival water-chemistry tables.
  They are not original instrument exports. This software license does not
  assign a separate data license to those observations.
- Dead Run synoptic stream chemistry is attributed to C. Welty and J. Kemper.
  The source resource is https://www.hydroshare.org/resource/be7a2940f47442229a151c151c281c08/
  and is described in Supplementary Note 12 as CC BY 4.0. Preserve the dataset's
  own metadata, attribution and license.
- Hong Kong river chemistry and reports originate from the Environmental
  Protection Department. Daily rainfall originates from the Hong Kong
  Observatory. Preserve the source URLs, download/provenance manifests and
  the applicable terms supplied by those providers.

## Geographic resources

ESA WorldCover, SRTM, ERA5, OpenStreetMap and JRC GHSL retain their respective
provider licenses and attribution requirements. In particular, OpenStreetMap
database-derived content, including PlotData/SourceData/osm_display_geometries.npz,
is not relicensed as MIT software. Retain OpenStreetMap contributor attribution
and comply with applicable ODbL terms. Consult the original provider for the
specific release and any redistribution conditions. The external GHSL GeoTIFFs
are referenced by the download scripts and are not bundled here.

## Software dependencies

NumPy, pandas, SciPy, matplotlib, Pillow, openpyxl, pyproj, Shapely and pypdf
are separately distributed dependencies. Their own licenses apply. No dependency
installation or Python runtime is bundled in the repository upload directory.
