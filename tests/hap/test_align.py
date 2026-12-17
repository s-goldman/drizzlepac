""" This module runs tests on specific datasets to determine if the datasets can
    be aligned to an astrometric catalog. """
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from stwcs.wcsutil import HSTWCS, altwcs

from drizzlepac import align as alignimages
from drizzlepac.haputils import align_utils
from ci_watson.artifactory_helpers import get_bigdata
from .base_test import BaseHLATest

from stsci.tools import logutil

log = logutil.create_logger("test_align", level=logutil.logging.INFO, stream=sys.stdout)

# Nominal acceptable RMS limit for a good solution (IMPROVE THIS)
RMS_LIMIT = 30.0


def _fit_item(nmatches=20, rms=5.0, shift=(0.0, 0.0), status="SUCCESS"):
    return SimpleNamespace(
        meta={
            "name": "test_flt.fits",
            "filename": "test_flt.fits",
            "chip": 1,
            "fit method": "default",
            "num_ref_catalog": 100,
            "fit_info": {
                "status": status,
                "fitgeom": "rscale",
                "ref_mag": np.arange(nmatches),
                "FIT_RMS": rms,
                "TOTAL_RMS": rms,
                "shift": shift,
                "FITQUAL": 255,
            },
        },
        wcs=SimpleNamespace(pscale=0.05),
    )


def _quality_parameters(consistency=False):
    return {
        "general": {"MIN_FIT_MATCHES": 3},
        "run_align": {
            "mosaic_fitgeom_list": {"rscale": 10},
            "mosaic_relgeom_list": {"rscale": 10},
        },
        "determine_fit_quality": {
            "do_consistency_check": consistency,
            "MAX_FIT_RMS": 10,
            "MAX_FIT_LIMIT": 150,
            "MAS_TO_ARCSEC": 1000,
        },
    }


@pytest.mark.parametrize(
    "nmatches,rms,shift,status,correlated,catalogs_remaining,expected,quality",
    [
        (20, 5, (0, 0), "SUCCESS", True, False, 0, 1),
        (5, 5, (0, 0), "SUCCESS", False, False, 16, 2),
        (20, 10, (0, 0), "SUCCESS", True, False, 0, 3),
        (5, 10, (0, 0), "SUCCESS", False, False, 16, 4),
        (5, 0.1, (0, 0), "SUCCESS", True, False, 1, 5),
        (20, 5, (400, 0), "SUCCESS", True, False, 2, 5),
        (20, 200, (0, 0), "SUCCESS", True, False, 4, 5),
        (2, 5, (0, 0), "SUCCESS", True, False, 128, 5),
        (2, 5, (0, 0), "SUCCESS", True, True, 128, 5),
        (0, 5, (0, 0), "FAILED: no matches", True, False, 32, 5),
        (20, 5, (0, 0), "REFERENCE", True, False, 64, 5),
        (1, 200, (400, 0), "SUCCESS", False, False, 151, 5),
    ],
)
def test_fitqual_checks(
    monkeypatch, nmatches, rms, shift, status, correlated,
    catalogs_remaining, expected, quality,
):
    item = _fit_item(nmatches, rms, shift, status)
    monkeypatch.setattr(alignimages.amutils, "check_mag_corr", lambda items: [correlated])
    table = Table({"imageName": ["test_flt.fits"], "status": [0], "processMsg": [" " * 80]})

    result = alignimages.determine_fit_quality(
        [item], table, catalogs_remaining, _quality_parameters(),
        print_fit_parameters=False,
    )

    assert item.meta["fit_info"]["FITQUAL"] == expected
    assert result[4]["test_flt.fits,1"]["FITQUAL"] == expected
    assert result[2] == quality


@pytest.mark.parametrize("consistency,expected,quality", [(True, 8, 5), (False, 0, 1)])
def test_fitqual_consistency(consistency, expected, quality):
    items = [_fit_item(), _fit_item(shift=(1, 0))]
    items[1].meta["chip"] = 2
    table = Table({"imageName": ["test_flt.fits"], "status": [0], "processMsg": [" " * 80]})

    result = alignimages.determine_fit_quality(
        items, table, False, _quality_parameters(consistency),
        print_fit_parameters=False,
    )

    assert [item.meta["fit_info"]["FITQUAL"] for item in items] == [expected, expected]
    assert result[2] == quality


def test_fitqual_missing_fit_information():
    item = _fit_item()
    del item.meta["fit_info"]["FIT_RMS"]
    table = Table({"imageName": ["test_flt.fits"], "status": [0], "processMsg": [" " * 80]})

    result = alignimages.determine_fit_quality(
        [item], table, False, _quality_parameters(), print_fit_parameters=False,
    )

    assert item.meta["fit_info"]["FITQUAL"] == 64
    assert result[2] == 5


@pytest.mark.parametrize("flags", [(0,), (16,), (0, 16), (1, 16)])
def test_fitqual_written_to_exposure_and_headerlet(tmp_path, monkeypatch, flags):
    monkeypatch.chdir(tmp_path)
    image = "test_flt.fits"
    output = "test_flt_hlet.fits"
    primary = fits.PrimaryHDU()
    primary.header["ROOTNAME"] = "test"
    primary.header["INSTRUME"] = "ACS"
    primary.header["DETECTOR"] = "WFC"
    primary.header["IDCTAB"] = "N/A"
    primary.header["FITQUAL"] = 255
    hdus = [primary]
    for chip in range(1, len(flags) + 1):
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [5, 5]
        wcs.wcs.crval = [10, 20]
        wcs.wcs.cd = np.diag([-0.05 / 3600, 0.05 / 3600])
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        sci = fits.ImageHDU(
            np.zeros((10, 10)), header=altwcs.pc2cd(wcs.to_header()), name="SCI",
        )
        sci.header["EXTVER"] = chip
        sci.header["WCSNAME"] = "TEST"
        sci.header["ORIENTAT"] = 0.0
        sci.header["FITQUAL"] = 255
        hdus.append(sci)
    fits.HDUList(hdus).writeto(image)

    items = []
    for chip, flag in enumerate(flags, 1):
        item = _fit_item()
        item.meta.update(filename=image, chip=chip)
        item.meta["fit_info"].update({
            "FITQUAL": flag,
            "catalog": "GAIAeDR3",
            "RMS_RA": Angle(1, unit="mas"),
            "RMS_DEC": Angle(1, unit="mas"),
            "rot": (0, 0),
            "<scale>": 1,
            "skew": 0,
        })
        item.wcs = HSTWCS(image, ext=("SCI", chip))
        item.wcs.wcs.crval[0] += chip / 3600
        items.append(item)

    result = align_utils.update_image_wcs_info(items, {image: output})

    assert result == {image: output}
    expected = int(np.bitwise_or.reduce(flags))
    with fits.open(image) as exposure, fits.open(output) as hlet:
        assert exposure[0].header["FITQUAL"] == hlet[0].header["FITQUAL"] == expected
        embedded = [hdu for hdu in exposure if hdu.name == "HDRLET"]
        assert len(embedded) == 1
        attached = embedded[0].headerlet
        assert attached[0].header["FITQUAL"] == expected
        for chip, flag in enumerate(flags, 1):
            assert exposure["SCI", chip].header["FITQUAL"] == flag
            assert exposure["SCI", chip].header.index("FITQUAL") == (
                exposure["SCI", chip].header.index("WCSNAME") + 1
            )
            assert items[chip - 1].wcs.fitqual == flag
            assert hlet["SIPWCS", chip].header["FITQUAL"] == flag
            assert attached["SIPWCS", chip].header["FITQUAL"] == flag
            assert hlet["SIPWCS", chip].header["CRVAL1"] == pytest.approx(
                items[chip - 1].wcs.wcs.crval[0], abs=1e-12, rel=0,
            )
            assert attached["SIPWCS", chip].header["CRVAL1"] == pytest.approx(
                items[chip - 1].wcs.wcs.crval[0], abs=1e-12, rel=0,
            )


@pytest.mark.bigdata
class TestAlignMosaic(BaseHLATest):
    """Tests which validate whether mosaics can be aligned to an astrometric standard.

    Characteristics of these tests:
      * A reference WCS is generated based upon all the input images for
        the field.
      * A source astrometric catalog is created using the Photutils
        package to detect explicitly sources in the images.
      * An astrometric catalog is created to extract astrometric positions
        for the found sources in the input images' field-of-view using
        GAIADR2 (preferred) or GAIADR1.
      * Cross matching/fitting is done between found sources and catalog
        coordinates with the TweakWCS package.
      * The quality of the fit is evaluated against a minimum threshold and
        potentially another fit algorithm is invoked or an alternative
        catalog is used in an effort to obtain a better quality fit.
      * If the option is set, the WCS information is updated for the
        input exposures. The default is False.
      * No mosaic is generated.
      * An output table containing characterizations of the process and
        associated fit is generated.

    Success Criteria:
      * Success criteria hard-coded for this test represents 10mas RMS for the ACS and
        WFC3 images based on the fit of source positions to the astrometric catalog
        source positions.
          * RMS values are extracted from the table output from `perform_align`

    The environment variable needs to be set in the following manner:
        export TEST_BIGDATA=https://bytesalad.stsci.edu/artifactory/
        OR
        export TEST_BIGDATA=/Users/YourNameHere/TestDataDirectory/

    For this test, the TEST_BIGDATA defines the root of the location where the data
    is stored.  The full path is TEST_BIGDATA plus the path components provided
    in the get_bigdata() invocation.  This test file can be executed in the following
    manner:
        $ pytest -s --bigdata test_align.py >& test_align_output.txt &
        $ tail -f test_align_output.txt

    """

    @pytest.mark.slow
    def test_align_ngc188(self):
        """Verify whether NGC188 exposures can be aligned to an astrometric standard.

        Characteristics of this test:
            of NGC188 suitable for creating a combined mosaic using both instruments.
        """
        total_rms = 0.0
        input_filenames = [
            "iaal01hxq_flc.fits",
            "iaala3btq_flc.fits",
            "iaal01hyq_flc.fits",
            "iaala3bsq_flc.fits",
            "j8boa1m8q_flc.fits",
            "j8boa1m4q_flc.fits",
            "j8boa1maq_flc.fits",
            "j8boa1m6q_flc.fits",
        ]

        # Since these are full file names (*_flc.fits) which cannot be obtained via astroquery from
        # MAST, get the data now using ci_watson.
        for input_file in input_filenames:
            get_bigdata("drizzlepac", "dev", "hap", "mosaic_ngc188", input_file)

        dataset_table = alignimages.perform_align(
            input_filenames,
            catalog_list=["GAIADR2", "GAIADR1"],
            num_sources=250,
            archive=False,
            clobber=False,
            debug=False,
            update_hdr_wcs=False,
            print_fit_parameters=True,
            print_git_info=False,
            product_type="pipeline",
            output=False,
        )

        # Examine the output table to extract the RMS for the entire fit and the compromised
        # information
        if dataset_table:
            total_rms = dataset_table.filtered_table["total_rms"][0]

        assert 0.0 < total_rms <= RMS_LIMIT

    @pytest.mark.slow
    def test_align_47tuc(self):
        """Verify whether 47Tuc exposures can be aligned to an astrometric standard.

        Characteristics of this test:
          * Input exposures include both ACS and WFC3 images of the same general field-of-view
            of 47Tuc suitable for creating a combined mosaic using both instruments.
        """
        total_rms = 0.0
        input_filenames = [
            "ib6v06c4q_flc.fits",
            "ib6v06c7q_flc.fits",
            "ib6v25aqq_flc.fits",
            "ib6v25atq_flc.fits",
            "jddh02gjq_flc.fits",
            "jddh02glq_flc.fits",
            "jddh02goq_flc.fits",
        ]

        # Since these are full file names (*_flc.fits) which cannot be obtained via astroquery from
        # MAST, get the data now using ci_watson.
        for input_file in input_filenames:
            get_bigdata("drizzlepac", "dev", "hap", "mosaic_47tuc", input_file)

        dataset_table = alignimages.perform_align(
            input_filenames,
            catalog_list=["GAIADR2", "GAIADR1"],
            num_sources=250,
            archive=False,
            clobber=False,
            debug=False,
            update_hdr_wcs=False,
            print_fit_parameters=True,
            print_git_info=False,
            product_type="pipeline",
            output=False,
        )

        # Examine the output table to extract the RMS for the entire fit and the compromised
        # information
        if dataset_table:
            total_rms = dataset_table.filtered_table["total_rms"][0]

        assert 0.0 < total_rms <= RMS_LIMIT

    @pytest.mark.parametrize(
        "input_filenames",
        [
            [
                "j92c01b4q_flc.fits",
                "j92c01b5q_flc.fits",
                "j92c01b7q_flc.fits",
                "j92c01b9q_flc.fits",
            ],
            [
                "jbqf02gzq_flc.fits",
                "jbqf02h5q_flc.fits",
                "jbqf02h7q_flc.fits",
                "jbqf02hdq_flc.fits",
                "jbqf02hjq_flc.fits",
                "jbqf02hoq_flc.fits",
                "jbqf02hqq_flc.fits",
                "jbqf02hxq_flc.fits",
                "jbqf02i3q_flc.fits",
                "jbqf02i8q_flc.fits",
                "jbqf02iaq_flc.fits",
            ],
            [
                "ibnh02coq_flc.fits",
                "ibnh02cmq_flc.fits",
                "ibnh02c7q_flc.fits",
                "ibnh02c5q_flc.fits",
                "ibnh02cpq_flc.fits",
                "ibnh02c9q_flc.fits",
                "ibnh02bfq_flc.fits",
                "ibnh02beq_flc.fits",
            ],
        ],
    )
    @pytest.mark.slow
    def test_align_single_visits(self, input_filenames):
        """Verify whether single-visit exposures can be aligned to an astrometric standard.

        Characteristics of these tests:
          * Input exposures include exposures from a number of single visit datasets to explore what
            impact differing observing modes (differing instruments, detectors, filters, subarray
            size, etc.) have on astrometry.

        The following datasets are used in these tests:

            * ACS dataset 10048_a1: 2x F344N, 1x F435W, 1x F475W, 2x F502N, 2x F550M, 1x F555W,
              1x F606W, 1x F625W, 2x F658N, 1x F775W, 1x F814W, 1x F850LP, and
              2x F892N ACS/HRC images
            * ACS dataset 10265_01: 4x F606W full-frame ACS/WFC images
            * ACS dataset 12580_02: 5x F475W & 6x F814W ACS/WFC images
            * WFC3 dataset 11663_12: 4x F160W full-frame WFC3/IR images
            * WFC3 dataset 12379_02: 4X F606W, 4x F502N full-frame WFC3/UVIS images

        """
        total_rms = 0.0

        # Since these are full file names (*_flc.fits) which cannot be obtained via astroquery from
        # MAST, get the data now using ci_watson.
        for input_file in input_filenames:
            get_bigdata("drizzlepac", "dev", "hap", "base_tests", input_file)

        dataset_table = alignimages.perform_align(
            input_filenames,
            catalog_list=["GAIADR2", "GAIADR1"],
            num_sources=250,
            archive=False,
            clobber=False,
            debug=False,
            update_hdr_wcs=False,
            print_fit_parameters=True,
            print_git_info=False,
            product_type="pipeline",
            output=False,
        )

        # Examine the output table to extract the RMS for the entire fit and the compromised
        # information
        if dataset_table:
            total_rms = dataset_table.filtered_table["total_rms"][0]
        assert 0.0 < total_rms <= RMS_LIMIT

    @pytest.mark.xfail
    @pytest.mark.slow
    def test_align_fail_single_visit(self):
        """Verify whether single-visit exposures can be aligned to an astrometric standard.

        Characteristics of this test:
          * Input exposures include exposures from a number of single visit datasets to explore what
            impact differing observing modes (differing instruments, detectors, filters, subarray
            size, etc.) have on astrometry. This test is known to fail due to "RuntimeError: Number
            of output coordinates exceeded allocation (475)a". It will exercise the code using both
            catalogs for each of the three fitting algorithms at this time. Nans will be present
            in the output table.


        The following datasets are used in these tests:
            * WFC3 dataset 12219_01: 8x F160W full-frame WFC3/IR images, 9x F336W full-frame
              WFC3/UVIS images

        """
        total_rms = 0.0
        input_filenames = (
            [
                "ibjt01a1q_flc.fits",
                "ibjt01a8q_flc.fits",
                "ibjt01aiq_flt.fits",
                "ibjt01amq_flt.fits",
                "ibjt01aqq_flt.fits",
                "ibjt01auq_flt.fits",
                "ibjt01yqq_flc.fits",
                "ibjt01z0q_flc.fits",
                "ibjt01zwq_flc.fits",
                "ibjt01a4q_flc.fits",
                "ibjt01acq_flc.fits",
                "ibjt01akq_flt.fits",
                "ibjt01aoq_flt.fits",
                "ibjt01asq_flt.fits",
                "ibjt01avq_flt.fits",
                "ibjt01yuq_flc.fits",
                "ibjt01ztq_flc.fits",
            ],
        )

        # Since these are full file names (*_flc.fits) which cannot be obtained via astroquery from
        # MAST, get the data now using ci_watson.
        for input_file in input_filenames:
            get_bigdata("drizzlepac", "dev", "hap", "base_tests", input_file)

        dataset_table = alignimages.perform_align(
            input_filenames,
            catalog_list=["GAIADR2", "GAIADR1"],
            num_sources=250,
            archive=False,
            clobber=False,
            debug=False,
            update_hdr_wcs=False,
            print_fit_parameters=True,
            print_git_info=False,
            product_type="pipeline",
            output=False,
        )

        # Examine the output table to extract the RMS for the entire fit and the compromised
        # information
        if dataset_table:
            total_rms = dataset_table.filtered_table["total_rms"][0]

        assert 0.0 < total_rms <= RMS_LIMIT