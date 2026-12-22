#!/usr/bin/env python3
"""
=================================================================
Main wrapper module for all spectral shifting+stacking procedures
=================================================================
:Authors:   Shi-Jiang Chen (MPE, USTC)
            Johannes Buchner (MPE)
            Teng Liu (USTC)
:Email:     JohnnyCsj666@gmail.com

"""
import numpy as np
from astropy.io import fits
from joblib import Parallel,delayed
from tqdm import tqdm
import os
from pathlib import Path
import time
from Xstack.utils.pi import (
    read_pi,shift_pi,
    get_bkgscal,get_expo,get_rega,get_areascal_backscal_corrscal,
    calc_pi_error,calc_bkgpi_error,
    write_pi,write_bkgpi
)
from Xstack.utils.rsp import (
    read_rsp,shift_rsp,read_rsp_from_arf_rmf,
    get_prob,compute_rspwt,rescale_rspmat,
    project_rspmat,extract_arf_rmf_from_rspmat,
    get_tlmin_from_header,
    write_arf,write_rmf
)
from Xstack.utils.fene import write_fene
from Xstack.utils.random import calc_bootstrap_weights
from Xstack.utils.logger import get_logger,get_ram_gb
from Xstack.config import VERSION,LASTUPDATE


class XstackRunner:
    """
    Main module for X-ray spectral shifting & stacking.

    Parameters
    ----------
    pifile_lst : list or numpy.ndarray
        The input PI spectrum file list.
    arffile_lst : list or numpy.ndarray
        The input ARF file list.
    rmffile_lst : list or numpy.ndarray
        The input RMF file list.
    z_lst : list or numpy.ndarray
        The redshift list.
    bkgpifile_lst : list or numpy.ndarray, optional
        The input background PI spectrum list. Defaults to ``None``.
    nh_lst : list or numpy.ndarray, optional
        The Galactic absorption column density list in units of 
        1 cm^{-2}. Defaults to ``None``.
    srcid_lst : list or numpy.ndarray, optional
        The source ID list. Defaults to ``None``.
    rspwt_method : str, optional
        Method for calculating ARFSCAL. Defaults to ``SHP``. Available 
        methods are:

        - ``SHP``: assuming all sources have same spectral shape, 
          recommended
        - ``FLX``: assuming all sources have same spectral shape and 
          flux (:math:`\mathrm{erg\ cm^{-2}\ s^{-1}}` for point sources;
          :math:`\mathrm{erg\ cm^{-2}\ s^{-1}\ deg^{-2}}` for extended 
          sources).
        - ``LMN``: assuming all sources have same spectral shape and 
          luminosity (:math:`\mathrm{erg}\ \mathrm{s}^{-1}` for point 
          sources while :math:`\mathrm{erg}\ \mathrm{s}^{-1}\ \mathrm{deg}^{-2}`
          for extended sources)
	shp_normalization : str, optional
		Absolute normalization for an SHP-weighted response. ``LEGACY`` keeps
		the historical SHP scale, while ``FLX`` and ``LMN`` preserve the SHP
		response shape and adopt the corresponding physical scale. Ignored
		outside standard-mode SHP stacking. Defaults to ``LEGACY``.

    rspproj_gamma : float, optional
        The prior photon index value for projecting RSP matrix onto 
        the output energy channel. This is used in the ``SHP`` method, 
        to calculate the weight of each response. Defaults to ``2.0`` 
        (typical for AGN).
    int_rng : tuple of (float,float), optional
        The energy (keV) range for computing flux under ``SHP`` mode. 
        Defaults to ``(1.0, 2.3)``.
    sample_rmf : str, optional
        Name of sample RMF. Defaults to ``None``.
    sample_arf : str, optional
        Name of sample ARF. Defaults to ``None``.
    nh_file : str, optional
        Galactic absorption profile (absorption factor vs. energy) 
        at 1e20 cm^{-2}. If specified, galactic absorption correction 
        will be applied on the ARF before rest-frame shifting.

        - Should be in .txt format. 
        - Should also contain the following columns in the first 
          extension: ``nhene_ce``, ``nhene_wd``, ``factor``.
        - ``factor`` should indicate the absorption factor when ``nh=1e20``.
        - An easy way to obtain the ``nh_file``: iplot ``tbabs*powerlaw`` 
          with ``Nh=1e20`` and ``PhoIndex=0.0``, ``Norm=1`` in Xspec.

    Nbkggrp : int, optional
        Number of groups with similar background-to-source scaling 
        ratio. Defaults to ``10``.
    ene_trc : float, optional
        Truncate energy below which manually set ARF and PI counts to 
        zero. For eROSITA, ``ene_trc`` is typically set as 0.2 keV. 
        Defaults to ``None``.
    extended : bool, optional
        Whether or not are the sources to be stacked extended sources. 
        The calculation of response weights would be affected. 
        Defaults to ``False``, i.e., they are point sources.
    nthreads : int, optional
        Number of CPUs used in shifting RSP.
    bootstrap : bool, optional
        Whether or not to do bootstrap. Defaults to ``False``.
    num_bootstrap : int, optional
        Number of bootstrap realizations when ``bootstrap`` mode is activated.
        Defaults to ``10``.
    bootstrap_portion : float, optional
        Fraction of sources to be sampled in each bootstrap realization.
        Defaults to ``1``.
    prefix : str, optional
        Prefix for output stacked PI, BKGPI, ARF, and RMF files. 
        Defaults to ``./results/stacked_``.
    do_cache : bool, optional
        Whether or not to store and read the intermediate rest-frame files 
        for each individual source. If true, source-wise rest-frame files 
        will be saved under the same path as ``pifile``. This will save a lot 
        of running time, at the cost of additional disk space (and burden on
        I/O). Defaults to ``False``.
    run_cmd : str, optional
        Command string recorded into FITS ``HISTORY`` cards for provenance.
        Defaults to ``None``.
    same_target : bool, optional
        Stack multiple exposures of the same target in observed frame.
        In this mode, rest-frame shifting, Galactic NH correction, and
        source-to-background scaling are disabled. Source/background PI are
        summed directly, and full response is weighted using ``FLX`` mode.
        Defaults to ``False``.
        
    Examples
    --------
    .. code-block:: python

        data = XstackRunner(
            pifile_lst = your_pifile_lst,
            arffile_lst = your_arffile_lst,
            rmffile_lst = your_rmffile_lst,
            z_lst = your_z_lst,
            bkgpifile_lst = your_bkgpifile_lst,
            prefix = './results/stacked_',
        )
        data.run()  
        # this will produce the stacked PI, bkgPI, ARF, RMF in one go

    """
    def __init__(
            self,pifile_lst,arffile_lst,rmffile_lst,z_lst,
            bkgpifile_lst=None,nh_lst=None,srcid_lst=None,
            rspwt_method="SHP",shp_normalization="LEGACY",
            rspproj_gamma=2.0,int_rng=(1.0,2.3),
            sample_rmf=None,sample_arf=None,nh_file=None,
            Nbkggrp=10,ene_trc=None,extended=False,nthreads=1,
            bootstrap=False,num_bootstrap=10,bootstrap_portion=1.0,
            prefix="./results/stacked_",
            run_cmd=None,
            same_target=False,
            do_cache=False,
        ):
        """
        Initialize Xstack.
        """
        #--- create output directory and define logger
        self.outdir = os.path.dirname(prefix)
        if self.outdir != "":
            os.makedirs(self.outdir,exist_ok=True)
        self.logger_fname = f"{prefix}runXstack.log"
        self.main_logger = get_logger(self.logger_fname)

        #--- basic setup
        self.pifile_lst = pifile_lst
        self.arffile_lst = arffile_lst
        self.rmffile_lst = rmffile_lst
        self.z_lst = z_lst
        self.bkgpifile_lst = bkgpifile_lst
        if nh_lst is not None:
            self.nh_lst = nh_lst
        else:
            self.nh_lst = np.zeros(len(pifile_lst))
        if srcid_lst is not None:
            self.srcid_lst = srcid_lst
        else:
            self.srcid_lst = np.arange(len(pifile_lst))
        self.rspwt_method = str(rspwt_method).upper()
        self.shp_normalization = str(shp_normalization).upper()
        self.rspproj_gamma = rspproj_gamma
        self.int_rng = int_rng
        if sample_rmf is None:
            self.sample_rmf = rmffile_lst[0]
        else:
            self.sample_rmf = sample_rmf
        if sample_arf is None:
            self.sample_arf = arffile_lst[0]
        else:
            self.sample_arf = sample_arf
        self.nh_file = nh_file
        if Nbkggrp > len(pifile_lst):
            self.main_logger.warning("Warning! `Nbkggrp` must be smaller than the number of spectra loaded. `Nbkggrp` is now set to 1.")
            self.Nbkggrp = 1
        else:
            self.Nbkggrp = Nbkggrp
        self.ene_trc = ene_trc
        self.extended = extended
        self.nthreads = nthreads
        self.Nsrc = len(pifile_lst)
        self.run_cmd = run_cmd
        self.same_target = same_target
        self.do_cache = do_cache

        self.use_shp_normalization = (
            not self.same_target and self.rspwt_method == "SHP"
        )
        if self.use_shp_normalization and self.shp_normalization not in ("LEGACY","FLX","LMN"):
            raise ValueError(
                "shp_normalization must be `LEGACY`, `FLX`, or `LMN`."
            )
        self.do_shp_physical_normalization = (
            self.use_shp_normalization
            and self.shp_normalization in ("FLX","LMN")
        )

        #--- read ARF energy edges and RMF energy edges
        ##--- NOTE: this assumes RMF energies are identical across the sample (i.e., from the same instrument) !!!
        self.main_logger.info("Please ensure all spectra share the same energy grids!")
        with fits.open(self.sample_rmf) as hdu:
            mat = hdu["MATRIX"].data
            ebo = hdu["EBOUNDS"].data
        self.ENE_LO = ebo["E_MIN"]
        self.ENE_HI = ebo["E_MAX"]
        self.ENE_CE = (self.ENE_LO + self.ENE_HI) / 2
        self.ENE_WD = self.ENE_HI - self.ENE_LO
        self.IENE_LO = mat["ENERG_LO"]
        self.IENE_HI = mat["ENERG_HI"]
        self.IENE_CE = (self.IENE_LO + self.IENE_HI) / 2
        self.IENE_WD = self.IENE_HI - self.IENE_LO
        self.F_CHAN_0 = get_tlmin_from_header(rmf_fname=self.sample_rmf)
        self.PROB = get_prob(mat=mat,ebo=ebo,f_chan_0=self.F_CHAN_0)
        self.int_flg = (self.ENE_CE>self.int_rng[0]) & (self.ENE_CE<self.int_rng[-1])
        # TODO: all energy edges merge into a single dict?

        #--- read PI for channel
        with fits.open(self.pifile_lst[0]) as hdu:
            data = hdu["SPECTRUM"].data
        self.CHANNEL = data["CHANNEL"]

        #--- bootstrap setting
        self.bootstrap = bootstrap
        if self.bootstrap:  # if you prefer to do bootstrap
            self.num_bootstrap = num_bootstrap
            self.bootstrap_portion = bootstrap_portion
            rng = np.random.default_rng(seed=self.num_bootstrap)
            self.bwt_lst_rlz = [
                calc_bootstrap_weights(Nsrc=self.Nsrc,bootstrap_portion=self.bootstrap_portion,rng=rng)
                for _ in range(self.num_bootstrap)
            ]   # realizations of bootstrap weight list, (num_bootstrap, Nsrc) 
        else:   # if you prefer not to do bootstrap, just direct sum
            self.num_bootstrap = 1  # set num_bootstrap to 1
            self.bwt_lst_rlz = [np.ones(self.Nsrc,dtype=np.int64)]  # and bootstrap weight list to 1s
        
        #--- source id list
        self.srcid_lst_rlz = [np.repeat(self.srcid_lst,self.bwt_lst_rlz[k]) for k in range(self.num_bootstrap)]

        #--- create empty arrays to store results
        ##--- NOTE: `lst` means list for sources (Nsrc), `rlz` means realization for bootstrap
        self.bkgscal_lst_rlz = [[] for _ in range(self.num_bootstrap)]      # realizations of bkgscal list, (num_bootstrap, Nsrc)
        self.rspwt_lst_rlz = [[] for _ in range(self.num_bootstrap)]        # realizations of response weight list, (same)
        self.expo_lst_rlz = [[] for _ in range(self.num_bootstrap)]         # realizations of exposure list, (same)
        self.rega_lst_rlz = [[] for _ in range(self.num_bootstrap)]         # realizations of region geometric area list, (same)
        self.arffene_lst_rlz = [[] for _ in range(self.num_bootstrap)]      # realizations of arf first energy list, (same)
        self.fene_lst_rlz = [[] for _ in range(self.num_bootstrap)]         # realizations of pi first energy list, (same)
        self.pi_totcts_lst_rlz = [[] for _ in range(self.num_bootstrap)]    # realizations of per-source total spectral counts (same)
        self.bkgpi_totcts_lst_rlz = [[] for _ in range(self.num_bootstrap)] # realizations of per-source total scaled bkg counts (same)
        self.bkgpi_sft_lst_rlz = [[] for _ in range(self.num_bootstrap)]    # for bkg uncertainty estimation, (num_bootstrap, Nsrc, Nchan)
        ##--- below are for accumulating
        self.pi_stk_rlz = [np.zeros_like(self.ENE_CE,dtype=np.float64) for _ in range(self.num_bootstrap)]      # realizations of stacked pi spectrum (num_bootstrap, Nchan)
        self.bkgpi_stk_rlz = [np.zeros_like(self.ENE_CE,dtype=np.float64) for _ in range(self.num_bootstrap)]   # realizations of stacked bkgpi spectrum (same)
        self.rspmat_stk_rlz = [np.zeros_like(self.PROB,dtype=np.float64) for _ in range(self.num_bootstrap)]    # realizations of stacked full response (num_bootstrap, Niene, Nene)
        # ** np.float64 is very important for LMN mode where rspmat value is very small **
        if self.do_shp_physical_normalization:
            self.norm_rspmat_stk_rlz = [np.zeros_like(self.PROB,dtype=np.float64) for _ in range(self.num_bootstrap)]
        else:
            self.norm_rspmat_stk_rlz = None
        ##--- below will be overwritten later, so set to None
        self.pierr_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.bkgpierr_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.specresp_stk_rlz = [None for _ in range(self.num_bootstrap)]   # realizations of stacked ARF effective area curve, (num_bootstrap, Niene)
        self.prob_stk_rlz = [None for _ in range(self.num_bootstrap)]       # realizations of stacked RMF probability matrix, (num_bootstrap, Niene, Nene)
        self.rspnorm_rlz = [None for _ in range(self.num_bootstrap)]        # realizations of stacked response norm (num_bootstrap,)
        self.shp_renorm_rlz = [1.0 for _ in range(self.num_bootstrap)]      # additional physical SHP normalization
        self.expo_stk_rlz = [None for _ in range(self.num_bootstrap)]       # realizations of stacked exposure (num_bootstrap,)
        self.rega_stk_rlz = [None for _ in range(self.num_bootstrap)]       # realizations of stacked region area (num_bootstrap,)

        #--- output name
        if self.bootstrap:
            self.o_pi_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_pi.fits" for idx in range(self.num_bootstrap)]
            self.o_bkgpi_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_bkgpi.fits" for idx in range(self.num_bootstrap)]
            self.o_arf_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_arf.fits" for idx in range(self.num_bootstrap)]
            self.o_rmf_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_rmf.fits" for idx in range(self.num_bootstrap)]
            self.o_fene_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_fene.fits" for idx in range(self.num_bootstrap)]
        else:
            self.o_pi_fname_rlz = [f"{prefix}pi.fits"]
            self.o_bkgpi_fname_rlz = [f"{prefix}bkgpi.fits"]
            self.o_arf_fname_rlz = [f"{prefix}arf.fits"]
            self.o_rmf_fname_rlz = [f"{prefix}rmf.fits"]
            self.o_fene_fname_rlz = [f"{prefix}fene.fits"]
        
       

    def run(self):
        """
        Run the main procedure of X-ray spectral shifting and stacking.
        Do ``run_standard_mode()`` if ``same_target==False``, and do 
        ``run_same_target_mode()`` if ``same_target==True``.

        Returns
        -------
        pi_stk_rlz : numpy.ndarray
            Stacked PI spectra from all realizations, with shape ``(num_bootstrap, Nchan)``.
            Note that if ``bootstrap==False``, the shape is simply ``(1, Nchan)``.
        pierr_stk_rlz : numpy.ndarray
            Stacked PI err spectra from all realizations, with shape ``(num_bootstrap, Nchan)``.
            Note that if ``bootstrap==False``, the shape is simply ``(1, Nchan)``.
        bkgpi_stk_rlz : numpy.ndarray
            Stacked bkg PI spectra from all realizations, with shape ``(num_bootstrap, Nchan)``.
            Note that if ``bootstrap==False``, the shape is simply ``(1, Nchan)``.
        bkgpierr_stk_rlz : numpy.ndarray
            Stacked bkg PI err spectra from all realizations, with shape ``(num_bootstrap, Nchan)``.
            Note that if ``bootstrap==False``, the shape is simply ``(1, Nchan)``.
        specresp_stk_rlz : numpy.ndarray
            Stacked ARFs from all realizations, with shape ``(num_bootstrap, Niene)``.
            Note that if ``bootstrap==False``, the shape is simply ``(1, Niene)``.
        prob_stk_rlz : numpy.ndarray
            Stacked RMF matrices from all realizations, with shape ``(num_bootstrap, Niene, Nene)``.
            Note that if ``bootstrap==False``, the shape is simply ``(1, Niene, Nene)``.
        """
        self.main_logger.info("#######################################################")
        self.main_logger.info("################ Welcome to Xstack! ###################")
        self.main_logger.info("#######################################################")
        self.main_logger.info(f"Version: {VERSION}")
        self.main_logger.info(f"Last updated: {LASTUPDATE}")
        self.main_logger.info("******************* Input Summary *********************")
        self.main_logger.info(f"Number of sources: {len(self.pifile_lst)}")
        self.main_logger.info(f"Redshift range: {np.min(self.z_lst):.3f} -- {np.max(self.z_lst):.3f}")
        self.main_logger.info(f"NH range: {np.min(self.nh_lst)} -- {np.max(self.nh_lst)}")
        self.main_logger.info(f"NH file: {self.nh_file if self.nh_file is not None else 'None'}")
        self.main_logger.info(f"RSP weighting method: {self.rspwt_method}")
        if self.rspwt_method == "SHP":
            self.main_logger.info(f"SHP absolute normalization: {self.shp_normalization}")
            self.main_logger.info(f"RSP projection gamma: {self.rspproj_gamma}")
            self.main_logger.info(f"Flux calculation range: {self.int_rng[0]} -- {self.int_rng[1]} keV")
        elif self.shp_normalization != "LEGACY":
            self.main_logger.info("`shp_normalization` is ignored because SHP weighting is not active.")
        self.main_logger.info(f"ARF Truncation energy: {self.ene_trc} keV")
        self.main_logger.info(f"Source type: {'extended sources' if self.extended else 'point sources'}")
        self.main_logger.info(f"Number of CPUs used for shifting RMF: {self.nthreads}")
        self.main_logger.info(f"Number of background groups: {self.Nbkggrp}")
        self.main_logger.info(f"Same-target mode: {'TRUE' if self.same_target else 'FALSE'}")
        if self.same_target and self.shp_normalization != "LEGACY":
            self.main_logger.info("`shp_normalization` is ignored in same-target mode.")
        self.main_logger.info(f"Bootstrap: {'TRUE' if self.bootstrap else 'FALSE'}")
        if self.bootstrap:
            self.main_logger.info(f"Number of realizations: {self.num_bootstrap}")
            self.main_logger.info(f"Fraction of sources to participate bootstrap: {self.bootstrap_portion}")
        self.main_logger.info(f"Do_cache: {'TRUE' if self.do_cache else 'FALSE'}")
        if self.do_cache:
            self.main_logger.info(f"Do_cache: You have chosen to save and load individual rest-frame files. These files are saved under individual source directories. Please ensure you have write permissions.")
        self.main_logger.info(f"Output directory: {self.outdir}")
        self.main_logger.info(f"Output PI spectrum {'base' if self.bootstrap else ''}name: {self.o_pi_fname_rlz[0]}")
        self.main_logger.info(f"Output bkg PI spectrum {'base' if self.bootstrap else ''}name: {self.o_bkgpi_fname_rlz[0]}")
        self.main_logger.info(f"Output ARF {'base' if self.bootstrap else ''}name: {self.o_arf_fname_rlz[0]}")
        self.main_logger.info(f"Output RMF {'base' if self.bootstrap else ''}name: {self.o_rmf_fname_rlz[0]}")
        self.main_logger.info(f"Output FENE {'base' if self.bootstrap else ''}name: {self.o_fene_fname_rlz[0]}")
        self.main_logger.info("*******************************************************")

        if self.same_target:
            return self.run_same_target_mode()
        
        else:
            return self.run_standard_mode()
        

    #====================================================
    ### standard mode: rest-frame shifting + stacking ###
    #====================================================
    def run_standard_mode(self):
        """
        STANDARD MODE:

        In this mode, we will do rest-frame shifting for each source, and 
        then do stacking. Background spectra are scaled to corresponding 
        source region size. Complete treatment of full response. 
        This is the default mode, and is recommended when you are stacking 
        different sources at different redshifts.
        """
        self.main_logger.info("")
        self.main_logger.info("**************** STANDARD MODE ACTIVE *****************")
        self.main_logger.info("Will do rest-frame shifting for each source, and then do stacking.")
        self.main_logger.info("Background spectra are scaled to corresponding source region size. Complete treatment of full response.")
        self.main_logger.info("This is the recommended mode when you are stacking different sources at different redshifts.")
        #--- rest-frame shifting
        ##--- NOTE: we shift all sources regardless of bootstrap to save run time
        self.main_logger.info("")
        self.main_logger.info("******************* Shifting ... **********************")
        t0 = time.time()
        results = Parallel(
            n_jobs=self.nthreads,
            backend="loky",     ## use backend="loky" to avoid memory leakage
            # verbose=1,
            # return_as="generator",
            # pre_dispatch=self.nthreads,
        )(
            delayed(self._shift_all_to_restframe)(i)
            for i in tqdm(range(self.Nsrc))
        )
        peak_rss_sft = get_ram_gb() # peak RAM usage for shifting
        self.main_logger.info(f"Peak RAM usage during shifting: {peak_rss_sft:.1f} GB")
        self.main_logger.info(f"Total time used for shifting: {time.time()-t0} s")
        
        #--- stacking
        self.main_logger.info("")
        self.main_logger.info("******************* Stacking ... **********************")
        peak_rss_stk = 0.0  # peak RAM usage for stacking
        t0_all = time.time()
        ##--- for each realization, we randomly draw sample from ** shifted pi & rsp **
        for k in range(self.num_bootstrap):
            t0 = time.time()
            self.main_logger.info("")
            self.main_logger.info(f"=== Realization {k:0{len(str(self.num_bootstrap))}d} ===")
            for i,result in enumerate(tqdm(results,total=self.Nsrc,desc="stacking")):
                self._accumulate_result(k,i,result)
                ##--- record ram usage
                rss_stk = get_ram_gb()
                peak_rss_stk = max(peak_rss_stk,rss_stk)
            self._stack_realization_lists_to_arrays(k)
            self.main_logger.info(f"Peak RAM usage during stacking (realization {k:0{len(str(self.num_bootstrap))}d}): {peak_rss_stk:.1f} GB")
            self.main_logger.info(f"Total time used for stacking (realization {k:0{len(str(self.num_bootstrap))}d}): {time.time()-t0} s")
        self.main_logger.info("----")
        self.main_logger.info(f"Total time used for all stacking: {time.time()-t0_all} s")

        return self._finalize_standard_mode()


    def _accumulate_result(self,k,i,result):
        """
        Accumulate a single shifted source into the stacking accumulators of
        realization ``k``. This is an internal function shared by
        ``run_standard_mode()`` and ``StreamingXstackRunner``.

        Parameters
        ----------
        k : int
            Realization (bootstrap) index.
        i : int
            Source index.
        result : tuple
            Return value of ``_shift_all_to_restframe()``.
        """
        pi_sft,bkgpi_sft,bkgscal,rspmat_sft,rspwt,norm_rspwt,arffene,fene,expo,rega,msg = result
        # NOTE: bwt_src: how many times the i-th source appears in the k-th bootstrap realization (bootstrap weight)
        bwt_src = self.bwt_lst_rlz[k][i]
        ##--- stacking pi & rsp
        self.pi_stk_rlz[k] += pi_sft * bwt_src
        self.bkgpi_stk_rlz[k] += bkgpi_sft * bkgscal * bwt_src
        self.rspmat_stk_rlz[k] += rspmat_sft * rspwt * bwt_src
        if self.do_shp_physical_normalization:
            self.norm_rspmat_stk_rlz[k] += rspmat_sft * norm_rspwt * bwt_src
        ##--- saving meta-data for later renormalization
        self.bkgscal_lst_rlz[k].append(bkgscal)                         # (num_bootstrap, Nsrc)
        self.rspwt_lst_rlz[k].append(rspwt)                             # (same)
        self.expo_lst_rlz[k].append(expo)                               # (same)
        self.rega_lst_rlz[k].append(rega)                               # (same)
        self.arffene_lst_rlz[k].append(arffene)                         # (same)
        self.fene_lst_rlz[k].append(fene)                               # (same)
        self.pi_totcts_lst_rlz[k].append(np.sum(pi_sft))                # (same)
        self.bkgpi_totcts_lst_rlz[k].append(np.sum(bkgpi_sft*bkgscal))  # (same)
        self.bkgpi_sft_lst_rlz[k].append(bkgpi_sft)                     # (num_bootstrap, Nsrc, Nchan)
        ##--- print warning if exists
        if msg is not None:
            self.main_logger.warning(msg)


    def _stack_realization_lists_to_arrays(self,k):
        """
        Convert the per-source meta-data lists of realization ``k`` to
        numpy arrays. Call after all sources of the realization are
        accumulated.
        """
        # Match a file list with each source repeated according to its draw
        # count. PI and full matrices already include these counts.
        for rows in (
            self.bkgscal_lst_rlz, self.bkgpi_sft_lst_rlz, self.rspwt_lst_rlz,
            self.expo_lst_rlz, self.rega_lst_rlz, self.arffene_lst_rlz,
            self.fene_lst_rlz, self.pi_totcts_lst_rlz, self.bkgpi_totcts_lst_rlz,
        ):
            rows[k] = np.asarray(rows[k])
            if self.bootstrap:
                rows[k] = np.repeat(rows[k], self.bwt_lst_rlz[k], axis=0)


    def _finalize_standard_mode(self):
        """
        Post-stacking phase shared by ``run_standard_mode()`` and
        ``StreamingXstackRunner``: PI error calculation, response
        renormalization, ARF & RMF extraction, file writing, and summary
        logging. Assumes the accumulators are fully populated.

        Returns
        -------
        tuple
            ``(pi_stk_rlz, pierr_stk_rlz, bkgpi_stk_rlz, bkgpierr_stk_rlz,
            specresp_stk_rlz, prob_stk_rlz)``
        """
        #--- PI error calculation
        self.main_logger.info("")
        self.main_logger.info("************** PI error calculation ... ***************")
        t0 = time.time()
        for k in range(self.num_bootstrap):
            ##--- for src pi
            self.pi_stk_rlz[k],self.pierr_stk_rlz[k] = calc_pi_error(pi_stk=self.pi_stk_rlz[k]) # update pi_stk to integer, and calculate pierr_stk
            ##--- for bkg pi
            self.bkgpi_stk_rlz[k],self.bkgpierr_stk_rlz[k] = calc_bkgpi_error(
                bkgpi_lst=self.bkgpi_sft_lst_rlz[k], bkgscal_lst=self.bkgscal_lst_rlz[k],
                Nbkggrp=self.Nbkggrp if self.Nbkggrp <= len(self.bkgscal_lst_rlz[k]) else 1,
            )
        self.main_logger.info(f"Total time used for PI error calculation: {time.time()-t0} s.")

        #--- response renormalization and RMF&ARF extraction
        self.main_logger.info("")
        self.main_logger.info("************** Extracting ARF & RMF ... ***************")
        t0 = time.time()
        for k in range(self.num_bootstrap):
            ##--- renormalization
            self.rspmat_stk_rlz[k],self.rspnorm_rlz[k],self.rspwt_lst_rlz[k],self.expo_stk_rlz[k],self.rega_stk_rlz[k],self.shp_renorm_rlz[k] = rescale_rspmat(
                rspmat=self.rspmat_stk_rlz[k],rspwt_lst=self.rspwt_lst_rlz[k],
                expo_lst=self.expo_lst_rlz[k],rega_lst=self.rega_lst_rlz[k],
                rspwt_method=self.rspwt_method,extended=self.extended,
                shp_normalization=self.shp_normalization,
                norm_rspmat=self.norm_rspmat_stk_rlz[k] if self.do_shp_physical_normalization else None,
                ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,
                iene_lo=self.IENE_LO,iene_hi=self.IENE_HI,
                flg=self.int_flg,gamma=self.rspproj_gamma,
            )
            if self.do_shp_physical_normalization:
                self.main_logger.info(
                    f"SHP {self.shp_normalization} normalization factor "
                    f"(realization {k}): {self.shp_renorm_rlz[k]:.16e}"
                )
                self.norm_rspmat_stk_rlz[k] = None
            ##--- extract ARF & RMF from the stacked full response
            self.specresp_stk_rlz[k],self.prob_stk_rlz[k] = extract_arf_rmf_from_rspmat(self.rspmat_stk_rlz[k])
        self.main_logger.info(f"Total time used for ARF & RMF extraction: {time.time()-t0} s.")

        #--- finally, write fits files
        self.main_logger.info("")
        self.main_logger.info("****************** Saving files ... *******************")
        for k in range(self.num_bootstrap):
            write_pi(
                chan=self.CHANNEL,pi=self.pi_stk_rlz[k],pierr=self.pierr_stk_rlz[k],pi_fname=self.o_pi_fname_rlz[k],
                expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],bkgpi_fname=self.o_bkgpi_fname_rlz[k],rmf_fname=self.o_rmf_fname_rlz[k],arf_fname=self.o_arf_fname_rlz[k],spec_type="STACKED",z=None,
                run_cmd=self.run_cmd,
            )
            write_bkgpi(
                chan=self.CHANNEL,bkgpi=self.bkgpi_stk_rlz[k],bkgpierr=self.bkgpierr_stk_rlz[k],bkgpi_fname=self.o_bkgpi_fname_rlz[k],
                expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],spec_type="STACKED",z=None,
                run_cmd=self.run_cmd,
            )
            write_arf(
                arfene_lo=self.IENE_LO,arfene_hi=self.IENE_HI,specresp=self.specresp_stk_rlz[k],arf_fname=self.o_arf_fname_rlz[k],
                detchans=len(self.CHANNEL),expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],rspwt_method=self.rspwt_method,rspnorm=self.rspnorm_rlz[k],
                shp_normalization=self.shp_normalization,shp_renorm=self.shp_renorm_rlz[k],
                norm_elo=self.int_rng[0],norm_ehi=self.int_rng[1],norm_gamma=self.rspproj_gamma,
                srcid_lst=self.srcid_lst_rlz[k],rspwt_lst=self.rspwt_lst_rlz[k],pi_totcts_lst=self.pi_totcts_lst_rlz[k],bkgpi_totcts_lst=self.bkgpi_totcts_lst_rlz[k],flg=self.int_flg,spec_type="STACKED",z=None,
                run_cmd=self.run_cmd,
            )
            write_rmf(
                chan=self.CHANNEL,ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,iene_lo=self.IENE_LO,iene_hi=self.IENE_HI,prob=self.prob_stk_rlz[k],
                rmf_fname=self.o_rmf_fname_rlz[k],expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],rspwt_method=self.rspwt_method,
                srcid_lst=self.srcid_lst_rlz[k],rspwt_lst=self.rspwt_lst_rlz[k],arf_fname=self.o_arf_fname_rlz[k],spec_type="STACKED",z=None,
                run_cmd=self.run_cmd,
            )
            write_fene(
                srcid_lst=self.srcid_lst_rlz[k],arffene_lst=self.arffene_lst_rlz[k],fene_lst=self.fene_lst_rlz[k],
                fene_fname=self.o_fene_fname_rlz[k],run_cmd=self.run_cmd,
            )
            
        #--- generate summary log
        self.main_logger.info("")
        self.main_logger.info(f"#######################################################")
        self.main_logger.info(f"########## Stacking {self.Nsrc} spectra completed! ###########")
        self.main_logger.info(f"#######################################################")
        if self.bootstrap:
            self.main_logger.info(f"Stacked PI spectrum saved to: {self.o_pi_fname_rlz[0]} --- {self.o_pi_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked BKGPI spectrum saved to: {self.o_bkgpi_fname_rlz[0]} --- {self.o_bkgpi_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked ARF saved to: {self.o_arf_fname_rlz[0]} --- {self.o_arf_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked RMF saved to: {self.o_rmf_fname_rlz[0]} --- {self.o_rmf_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked FENE saved to: {self.o_fene_fname_rlz[0]} --- {self.o_fene_fname_rlz[-1]}")
        else:
            self.main_logger.info(f"Stacked PI spectrum saved to: {self.o_pi_fname_rlz[0]}")
            self.main_logger.info(f"Stacked BKGPI spectrum saved to: {self.o_bkgpi_fname_rlz[0]}")
            self.main_logger.info(f"Stacked ARF saved to: {self.o_arf_fname_rlz[0]}")
            self.main_logger.info(f"Stacked RMF saved to: {self.o_rmf_fname_rlz[0]}")
            self.main_logger.info(f"Stacked FENE saved to: {self.o_fene_fname_rlz[0]}")
        self.main_logger.info("")
        self.main_logger.info(f"# NOTE: the output stacked spectra have {{BACK,AREA,CORR}}SCAL=1, even though the inputs have different ratios. This is because these information have already gone into the background spectrum by scaling it.")
        self.main_logger.info("")
        self.main_logger.info("****** Response weighting factor for each source ******")
        self.main_logger.info(f"Your sources are {'extended sources' if self.extended else 'point sources'}.")
        if self.rspwt_method == "SHP":
            if self.shp_normalization == "LEGACY":
                self.main_logger.info("`SHP/LEGACY` mode: assuming all sources have similar spectral shape, with weights calculated as COUNTS/ARF (normalized). The y-axis does not carry a physical flux or luminosity meaning.")
            elif self.shp_normalization == "FLX":
                self.main_logger.info("`SHP/FLX` mode: the response shape is determined by SHP weights and its absolute scale is anchored to FLX. The cflux result is interpreted as rest-frame flux in erg/cm^2/s.")
            elif self.shp_normalization == "LMN":
                self.main_logger.info("`SHP/LMN` mode: the response shape is determined by SHP weights and its absolute scale is anchored to LMN. Multiply the cflux result and its uncertainties by 1e60 to obtain rest-frame luminosity in erg/s.")
        elif self.rspwt_method == "FLX":
            self.main_logger.info(f"`FLX` mode: assuming all sources have similar spectral shape + flux [{'erg/cm^2/s/deg^2' if self.extended else 'erg/cm^2/s'}], and weights calculated as {'EXPOSURE*REGAREA' if self.extended else 'EXPOSURE'}. Spectral shape may be biased if fluxes vary significantly among the sample. The y-axis of stacked spectrum gives the average flux.")
        elif self.rspwt_method == "LMN":
            self.main_logger.info(f"`LMN` mode: assuming all sources have similar spectral shape + luminosity [{'erg/s/deg^2' if self.extended else 'erg/s'}], and weights calculated as {'EXPOSURE*REGAREA/DISTANCE**2' if self.extended else 'EXPOSURE/DISTANCE**2'}. Spectral shape may be biased if luminosities vary significantly among the sample. The y-axis of stacked spectrum gives the average luminosity, divided by 1e60.")
        self.main_logger.info(f"Below is your response weighting factor list under `{self.rspwt_method}` mode (showing 1st realization only):")
        self.main_logger.info(self.rspwt_lst_rlz[0])
        if self.bootstrap:
            self.main_logger.info(f"Full list can be seen in the `WEIGHT` extension of the output ARF file: {self.o_arf_fname_rlz[0]} --- {self.o_arf_fname_rlz[-1]}")
        else:
            self.main_logger.info(f"Full list can be seen in the `WEIGHT` extension of the output ARF file: {self.o_arf_fname_rlz[0]}")
        self.main_logger.info("*******************************************************")

        print(f"Finished. Please check {self.logger_fname} for detailed log.")
        
        return self.pi_stk_rlz,self.pierr_stk_rlz,self.bkgpi_stk_rlz,self.bkgpierr_stk_rlz,self.specresp_stk_rlz,self.prob_stk_rlz
    

    def _shift_all_to_restframe(self,i):
        """
        Shift single spectrum & response to rest-frame.
        This is an internal function for ``run_standard_mode()``.

        Paramters
        ---------
        i : int
            Source index.

        Returns
        -------
        pi_sft : numpy.ndarray
            Rest-frame PI spectrum.
        bkgpi_sft : numpy.ndarray
            Rest-frame bkg PI spectrum.
        bkgscal : float
            Background-to-source scaling ratio.
        rspmat_sft : numpy.ndarray
            Rest-frame full response matrix.
        rspwt : float
            Response scaling weight. Note, a further renormalization 
            will be needed after stacking.
        norm_rspwt : float or None
            FLX/LMN response weight used only to construct the auxiliary
            normalization response for physically normalized SHP.
        arffene : float
            First contributing energy from ARF.
        fene : float
            First contributing energy from rest-frame PI (i.e., which 
            energy starts to contribute at least 1 photon).
        expo : float
            Exposure.
        rega : float
            Region area.
        msg: str
            Error message.
        """
        pifile = self.pifile_lst[i]
        if self.bkgpifile_lst is not None:
            bkgpifile = self.bkgpifile_lst[i]
        else:
            bkgpifile = None
        arffile = self.arffile_lst[i]
        rmffile = self.rmffile_lst[i]
        z = self.z_lst[i]
        nh = self.nh_lst[i]
        expo = get_expo(pifile)
        rega = get_rega(pifile)

        #--- rest-frame filename (for do_cache)
        pifile_rf    = f"{pifile}.rf"
        bkgpifile_rf = f"{bkgpifile}.rf" if bkgpifile else None
        rspfile_rf   = f"{pifile}.rf.rsp"

        #--- shifting pi to rest-frame
        pi_chan,pi_sft,z_pi_cached,flg_pi = self._load_or_shift_pi(
            infile=pifile,
            outfile=pifile_rf,
            z=z,
            do_cache=self.do_cache,
            shift_pi_kwargs=dict(
                ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,ene_ce=self.ENE_CE,ene_wd=self.ENE_WD,
                rmf_fname=self.sample_rmf,ene_trc=self.ene_trc,
            ),
            write_pi_kwargs=dict(
                expo=expo,rega=rega,
                bkgpi_fname=bkgpifile_rf,rmf_fname=rspfile_rf,arf_fname=None,
                spec_type="RESTFRAM",
            ),
        )

        #--- shifting bkgpi to rest-frame
        if self.bkgpifile_lst is not None and bkgpifile is not None:
            bkgpi_chan,bkgpi_sft,z_bkg_cached,flg_bkg = self._load_or_shift_pi(
                infile=bkgpifile,
                outfile=bkgpifile_rf,
                z=z,
                do_cache=self.do_cache,
                shift_pi_kwargs=dict(
                    ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,ene_ce=self.ENE_CE,ene_wd=self.ENE_WD,
                    rmf_fname=self.sample_rmf,ene_trc=self.ene_trc,
                ),
                write_pi_kwargs=dict(
                    expo=expo,rega=rega,
                    bkgpi_fname=None,rmf_fname=rspfile_rf,arf_fname=None,
                    spec_type="RESTFRAM",
                ),
            )
            bkgscal = get_bkgscal(pifile,bkgpifile)
        else:
            bkgpi_sft = np.zeros_like(pi_sft,dtype=np.float32)
            bkgscal = 1.0
            z_bkg_cached,flg_bkg = None,False

        #--- shifting full response (arf*rmf) to rest-frame
        rspmat_sft,z_rsp_cached,flg_rsp = self._load_or_shift_rsp(
            outfile=rspfile_rf,
            z=z,
            do_cache=self.do_cache,
            shift_rsp_kwargs=dict(
                arf_fname=arffile,rmf_fname=rmffile,z=z,
                nh_file=self.nh_file,nh=nh,ene_trc=self.ene_trc,
            ),
            write_rsp_kwargs=dict(
                chan=pi_chan,
                ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,
                iene_lo=self.IENE_LO,iene_hi=self.IENE_HI,
                expo=expo,rega=rega,
                rspwt_method=None,srcid_lst=None,rspwt_lst=None,arf_fname=None,
                spec_type="RESTFRAM",
            ),
        )

        #--- computing response weighting factor
        rsp1d_sft = project_rspmat(
            rspmat=rspmat_sft,ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,arfene_lo=self.IENE_LO,arfene_hi=self.IENE_HI,
            proj_axis="CHANNEL",gamma=self.rspproj_gamma,
        )
        rspwt = compute_rspwt(
            specresp=rsp1d_sft,pi=pi_sft,z=z,bkgpi=bkgpi_sft,bkgscal=bkgscal,expo=expo,ene_wd=self.ENE_WD,flg=self.int_flg,
            rspwt_method=self.rspwt_method,extended=self.extended,rega=rega,
        )
        norm_rspwt = None
        if self.do_shp_physical_normalization:
            norm_rspwt = compute_rspwt(
                specresp=rsp1d_sft,pi=pi_sft,z=z,bkgpi=bkgpi_sft,bkgscal=bkgscal,expo=expo,ene_wd=self.ENE_WD,flg=self.int_flg,
                rspwt_method=self.shp_normalization,extended=self.extended,rega=rega,
            )
        
        #--- looking for effective first energy for later visualization
        arf_sft = project_rspmat(
            rspmat=rspmat_sft,ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,arfene_lo=self.IENE_LO,arfene_hi=self.IENE_HI,
            proj_axis="MODEL",
        )
        arf_nonzero_mask = (arf_sft!=0)
        arffene = self.IENE_CE[arf_nonzero_mask][0]
        pi_nonzero_mask = (pi_sft!=0)
        fene = self.ENE_CE[pi_nonzero_mask][0] if pi_nonzero_mask.any() else -1

        #--- generate warning message (if any)
        msg = None
        if self.do_cache and (flg_pi or flg_bkg or flg_rsp):
            ##--- compute fractional mismatch using available cached z values
            diffs = []
            if z_pi_cached is not None:
                diffs.append(abs(z_pi_cached - z))
            if z_bkg_cached is not None:
                diffs.append(abs(z_bkg_cached - z))
            if z_rsp_cached is not None:
                diffs.append(abs(z_rsp_cached - z))
            if diffs:
                max_err = max(diffs) / (z if z != 0 else 1.0)
                msg = f"{pifile_rf}: conflicting redshift ({max_err*100:.3f}%)"
            else:
                msg = f"{pifile_rf}: conflicting redshift (cache mismatch)"

        return pi_sft,bkgpi_sft,bkgscal,rspmat_sft,rspwt,norm_rspwt,arffene,fene,expo,rega,msg


    def _load_or_shift_pi(
        self,
        infile,outfile,z,do_cache,
        shift_pi_kwargs,write_pi_kwargs,
    ):
        """
        Internal function for ``_shift_all_to_restframe()``. Either load rest-frame PI from
        existing ``.rf`` file (when ``do_cache`` is activated), or re-do the rest-frame 
        shifting.

        Parameters
        ----------
        infile : str
            Input PI file name.
        outfile : str
            Rest-frame PI file name.
        z : float
            Redshift.
        do_cache: bool
            Whether or not to store and read the intermediate rest-frame files 
            for each individual source. If true, source-wise rest-frame files 
            will be saved under the same path as ``pifile``. This will save a lot 
            of running time, at the cost of additional disk space (and burden on
            I/O).
        shift_pi_kwargs : dict
            Parameter dictionary for ``shift_pi``.
        write_pi_kwargs : dict
            Parameter dictionary for ``write_pi``.

        Returns
        -------
        chan : numpy.ndarray
            Rest-frame channel.
        pi_sft : numpy.ndarray
            Photon counts in each rest-frame channel.
        z_cached : float
            Redshift.
        mismatch_flag : bool
            True if there is a mismatch in redshift between the rest-frame 
            file and input value. 
        """
        if do_cache and os.path.exists(outfile):
            chan,pi_sft,z_cached = read_pi(pi_fname=outfile)
            flg = not np.isclose(z_cached,z,rtol=1e-4,atol=0.0)
            return chan,pi_sft,z_cached,flg

        chan,pi_sft,_,_ = shift_pi(pi_fname=infile,z=z,**shift_pi_kwargs)
        if do_cache:
            write_pi(chan=chan,pi=pi_sft,pierr=None,pi_fname=outfile,z=z,run_cmd=self.run_cmd,**write_pi_kwargs)

        return chan,pi_sft,None,False


    def _load_or_shift_rsp(
        self,
        outfile,z,do_cache,
        shift_rsp_kwargs,write_rsp_kwargs,
    ):
        """
        Internal function for ``_shift_all_to_restframe()``. Either load rest-frame RSP from
        existing ``.rf.rsp`` file (when ``do_cache`` is activated), or re-do the rest-frame 
        shifting.

        Parameters
        ----------
        outfile : str
            Rest-frame rsp file name.
        z : float
            Redshift.
        do_cache: bool
            Whether or not to store and read the intermediate rest-frame files 
            for each individual source. If true, source-wise rest-frame files 
            will be saved under the same path as ``pifile``. This will save a lot 
            of running time, at the cost of additional disk space (and burden on
            I/O). 
        shift_rsp_kwargs : dict
            Parameter dictionary for ``shift_rsp``.
        write_rsp_kwargs : dict
            Parameter dictionary for ``write_rsp``.

        Returns
        -------
        rspmat_sft : numpy.ndarray
		    Rest-frame 2D RSP matrix.
        z_cached : float
            Redshift.
        mismatch_flag : bool
            True if there is a mismatch in redshift between the rest-frame 
            file and input value. 
        """
        if do_cache and os.path.exists(outfile):
            rspmat_sft, z_cached = read_rsp(rsp_fname=outfile)
            flg = not np.isclose(z_cached,z,rtol=1e-4,atol=0.0)
            return rspmat_sft,z_cached,flg

        rspmat_sft = shift_rsp(**shift_rsp_kwargs)
        if do_cache:
            write_rmf(rmf_fname=outfile,prob=rspmat_sft,z=z,run_cmd=self.run_cmd,**write_rsp_kwargs)

        return rspmat_sft,None,False


    #============================================================================
    ### same-target mode: stack in observed frame without rest-frame shifting ###
    #============================================================================
    def run_same_target_mode(self):
        """
        SAME-TARGET MODE: 

        Stack multiple exposures of the same target in observed frame. 
        In this mode, rest-frame shifting, Galactic NH correction, and
        source-to-background scaling are disabled. Source/background PI are
        summed directly, and full response is weighted using ``FLX`` mode.
        """
        self.main_logger.info("")
        self.main_logger.info("************** SAME-TARGET MODE ACTIVE ***************")
        self.main_logger.info("No rest-frame shifting, no Galactic NH correction, and no source-to-background scaling.")
        self.main_logger.info("Source/background PI are summed directly; full response weighted in FLX mode.")
        if self.rspwt_method != "FLX":
            self.main_logger.warning(f"`rspwt_method={self.rspwt_method}` is ignored in same-target mode. Using `FLX`.")
        if self.do_cache:
            self.main_logger.warning("`do_cache` is ignored in same-target mode (no rest-frame intermediates are generated).")

        results = []
        src_areascal_lst = []
        src_backscal_lst = []
        src_corrscal_lst = []
        bkg_areascal_lst = []
        bkg_backscal_lst = []
        bkg_corrscal_lst = []

        self.main_logger.info("")
        self.main_logger.info("************* Reading observed exposures *************")
        t0 = time.time()
        for i in tqdm(range(self.Nsrc),desc="reading"):
            pifile = self.pifile_lst[i]
            arffile = self.arffile_lst[i]
            rmffile = self.rmffile_lst[i]
            expo = get_expo(pifile)
            rega = get_rega(pifile)

            pi_chan,pi_obs,_ = read_pi(pi_fname=pifile)
            assert np.array_equal(pi_chan,self.CHANNEL), f"PI channel grid mismatch in {pifile}"

            if self.bkgpifile_lst is not None and self.bkgpifile_lst[i] is not None:
                bkgpifile = self.bkgpifile_lst[i]
                bkg_chan,bkgpi_obs,_ = read_pi(pi_fname=bkgpifile)
                assert np.array_equal(bkg_chan,self.CHANNEL), f"BKG PI channel grid mismatch in {bkgpifile}"
                bkg_areascal,bkg_backscal,bkg_corrscal = get_areascal_backscal_corrscal(bkgpifile)
                if bkg_areascal<0 or bkg_backscal<0 or bkg_corrscal<0:
                    self.main_logger.warning(f"WARNING!! Invalid scaling factor(s) found in {bkgpifile}. Setting all bkg scaling factors to 1.0.")
                    bkg_areascal,bkg_backscal,bkg_corrscal = 1.0,1.0,1.0
            else:
                bkgpi_obs = np.zeros_like(pi_obs,dtype=pi_obs.dtype)
                bkg_areascal,bkg_backscal,bkg_corrscal = 1.0,1.0,1.0

            src_areascal,src_backscal,src_corrscal = get_areascal_backscal_corrscal(pifile)
            if src_areascal<0 or src_backscal<0 or src_corrscal<0:
                self.main_logger.warning(f"WARNING!! Invalid scaling factor(s) found in {pifile}. Setting all source scaling factors to 1.0.")
                src_areascal,src_backscal,src_corrscal = 1.0,1.0,1.0
            rspmat_obs = read_rsp_from_arf_rmf(arf_fname=arffile,rmf_fname=rmffile)

            rsp1d_obs = project_rspmat(
                rspmat=rspmat_obs,ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,arfene_lo=self.IENE_LO,arfene_hi=self.IENE_HI,
                proj_axis="CHANNEL",gamma=self.rspproj_gamma,
            )
            rspwt = compute_rspwt(
                specresp=rsp1d_obs,pi=pi_obs,z=0.0,bkgpi=bkgpi_obs,bkgscal=1.0,expo=expo,ene_wd=self.ENE_WD,flg=self.int_flg,
                rspwt_method="FLX",extended=self.extended,rega=rega,
            )

            arf_obs = project_rspmat(
                rspmat=rspmat_obs,ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,arfene_lo=self.IENE_LO,arfene_hi=self.IENE_HI,
                proj_axis="MODEL",
            )
            arf_nonzero_mask = (arf_obs!=0)
            arffene = self.IENE_CE[arf_nonzero_mask][0] if arf_nonzero_mask.any() else -1
            pi_nonzero_mask = (pi_obs!=0)
            fene = self.ENE_CE[pi_nonzero_mask][0] if pi_nonzero_mask.any() else -1

            results.append((pi_obs,bkgpi_obs,rspmat_obs,rspwt,arffene,fene,expo,rega))
            src_areascal_lst.append(src_areascal)
            src_backscal_lst.append(src_backscal)
            src_corrscal_lst.append(src_corrscal)
            bkg_areascal_lst.append(bkg_areascal)
            bkg_backscal_lst.append(bkg_backscal)
            bkg_corrscal_lst.append(bkg_corrscal)
        self.main_logger.info(f"Total time used for reading observed exposures: {time.time()-t0} s")

        self.main_logger.info("")
        self.main_logger.info("******************* Stacking ... **********************")
        t0_all = time.time()
        for k in range(self.num_bootstrap):
            t0 = time.time()
            self.main_logger.info("")
            self.main_logger.info(f"=== Realization {k:0{len(str(self.num_bootstrap))}d} ===")
            for i,(pi_obs,bkgpi_obs,rspmat_obs,rspwt,arffene,fene,expo,rega) in enumerate(tqdm(results,total=self.Nsrc,desc="stacking")):
                bwt_src = self.bwt_lst_rlz[k][i]
                self.pi_stk_rlz[k] += pi_obs * bwt_src
                self.bkgpi_stk_rlz[k] += bkgpi_obs * bwt_src
                self.rspmat_stk_rlz[k] += rspmat_obs * rspwt * bwt_src

                self.bkgscal_lst_rlz[k].append(1.0)
                self.rspwt_lst_rlz[k].append(rspwt)
                self.expo_lst_rlz[k].append(expo)
                self.rega_lst_rlz[k].append(rega)
                self.arffene_lst_rlz[k].append(arffene)
                self.fene_lst_rlz[k].append(fene)
                self.pi_totcts_lst_rlz[k].append(np.sum(pi_obs))
                self.bkgpi_totcts_lst_rlz[k].append(np.sum(bkgpi_obs))
                self.bkgpi_sft_lst_rlz[k].append(bkgpi_obs)

            self._stack_realization_lists_to_arrays(k)
            self.main_logger.info(f"Total time used for stacking (realization {k:0{len(str(self.num_bootstrap))}d}): {time.time()-t0} s")
        self.main_logger.info("----")
        self.main_logger.info(f"Total time used for all stacking: {time.time()-t0_all} s")

        self.main_logger.info("")
        self.main_logger.info("************** PI error calculation ... ***************")
        t0 = time.time()
        for k in range(self.num_bootstrap):
            self.pi_stk_rlz[k],self.pierr_stk_rlz[k] = calc_pi_error(pi_stk=self.pi_stk_rlz[k])
            self.bkgpi_stk_rlz[k],self.bkgpierr_stk_rlz[k] = calc_pi_error(pi_stk=self.bkgpi_stk_rlz[k])
        self.main_logger.info(f"Total time used for PI error calculation: {time.time()-t0} s.")

        self.main_logger.info("")
        self.main_logger.info("************** Extracting ARF & RMF ... ***************")
        t0 = time.time()
        for k in range(self.num_bootstrap):
            self.rspmat_stk_rlz[k],self.rspnorm_rlz[k],self.rspwt_lst_rlz[k],self.expo_stk_rlz[k],self.rega_stk_rlz[k],_ = rescale_rspmat(
                rspmat=self.rspmat_stk_rlz[k],rspwt_lst=self.rspwt_lst_rlz[k],
                expo_lst=self.expo_lst_rlz[k],rega_lst=self.rega_lst_rlz[k],
                rspwt_method="FLX",extended=self.extended,
            )
            self.specresp_stk_rlz[k],self.prob_stk_rlz[k] = extract_arf_rmf_from_rspmat(self.rspmat_stk_rlz[k])
        self.main_logger.info(f"Total time used for ARF & RMF extraction: {time.time()-t0} s.")

        self._warn_scaled_variance("SRC AREASCAL",src_areascal_lst)
        self._warn_scaled_variance("SRC BACKSCAL",src_backscal_lst)
        self._warn_scaled_variance("SRC CORRSCAL",src_corrscal_lst)
        self._warn_scaled_variance("BKG AREASCAL",bkg_areascal_lst)
        self._warn_scaled_variance("BKG BACKSCAL",bkg_backscal_lst)
        self._warn_scaled_variance("BKG CORRSCAL",bkg_corrscal_lst)

        self.main_logger.info("")
        self.main_logger.info("****************** Saving files ... *******************")
        for k in range(self.num_bootstrap):
            src_areascal_mean = float(np.mean(np.repeat(src_areascal_lst, self.bwt_lst_rlz[k])))
            src_backscal_mean = float(np.mean(np.repeat(src_backscal_lst, self.bwt_lst_rlz[k])))
            src_corrscal_mean = float(np.mean(np.repeat(src_corrscal_lst, self.bwt_lst_rlz[k])))
            bkg_areascal_mean = float(np.mean(np.repeat(bkg_areascal_lst, self.bwt_lst_rlz[k])))
            bkg_backscal_mean = float(np.mean(np.repeat(bkg_backscal_lst, self.bwt_lst_rlz[k])))
            bkg_corrscal_mean = float(np.mean(np.repeat(bkg_corrscal_lst, self.bwt_lst_rlz[k])))
            write_pi(
                chan=self.CHANNEL,pi=self.pi_stk_rlz[k],pierr=self.pierr_stk_rlz[k],pi_fname=self.o_pi_fname_rlz[k],
                expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],bkgpi_fname=self.o_bkgpi_fname_rlz[k],rmf_fname=self.o_rmf_fname_rlz[k],arf_fname=self.o_arf_fname_rlz[k],spec_type="STACKED",z=None,
                areascal=src_areascal_mean,backscal=src_backscal_mean,corrscal=src_corrscal_mean,
                run_cmd=self.run_cmd,
            )
            write_bkgpi(
                chan=self.CHANNEL,bkgpi=self.bkgpi_stk_rlz[k],bkgpierr=self.bkgpierr_stk_rlz[k],bkgpi_fname=self.o_bkgpi_fname_rlz[k],
                expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],spec_type="STACKED",z=None,
                areascal=bkg_areascal_mean,backscal=bkg_backscal_mean,corrscal=bkg_corrscal_mean,
                run_cmd=self.run_cmd,
            )
            write_arf(
                arfene_lo=self.IENE_LO,arfene_hi=self.IENE_HI,specresp=self.specresp_stk_rlz[k],arf_fname=self.o_arf_fname_rlz[k],
                detchans=len(self.CHANNEL),expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],rspwt_method="FLX",rspnorm=self.rspnorm_rlz[k],
                srcid_lst=self.srcid_lst_rlz[k],rspwt_lst=self.rspwt_lst_rlz[k],pi_totcts_lst=self.pi_totcts_lst_rlz[k],bkgpi_totcts_lst=self.bkgpi_totcts_lst_rlz[k],flg=self.int_flg,spec_type="STACKED",z=None,
                run_cmd=self.run_cmd,
            )
            write_rmf(
                chan=self.CHANNEL,ene_lo=self.ENE_LO,ene_hi=self.ENE_HI,iene_lo=self.IENE_LO,iene_hi=self.IENE_HI,prob=self.prob_stk_rlz[k],
                rmf_fname=self.o_rmf_fname_rlz[k],expo=self.expo_stk_rlz[k],rega=self.rega_stk_rlz[k],rspwt_method="FLX",
                srcid_lst=self.srcid_lst_rlz[k],rspwt_lst=self.rspwt_lst_rlz[k],arf_fname=self.o_arf_fname_rlz[k],spec_type="STACKED",z=None,
                run_cmd=self.run_cmd,
            )
            write_fene(
                srcid_lst=self.srcid_lst_rlz[k],arffene_lst=self.arffene_lst_rlz[k],fene_lst=self.fene_lst_rlz[k],
                fene_fname=self.o_fene_fname_rlz[k],run_cmd=self.run_cmd,
            )

        self.main_logger.info("")
        self.main_logger.info(f"#######################################################")
        self.main_logger.info(f"### Same-target stacking ({self.Nsrc} exposures) completed! ###")
        self.main_logger.info(f"#######################################################")
        if self.bootstrap:
            self.main_logger.info(f"Stacked PI spectrum saved to: {self.o_pi_fname_rlz[0]} --- {self.o_pi_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked BKGPI spectrum saved to: {self.o_bkgpi_fname_rlz[0]} --- {self.o_bkgpi_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked ARF saved to: {self.o_arf_fname_rlz[0]} --- {self.o_arf_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked RMF saved to: {self.o_rmf_fname_rlz[0]} --- {self.o_rmf_fname_rlz[-1]}")
            self.main_logger.info(f"Stacked FENE saved to: {self.o_fene_fname_rlz[0]} --- {self.o_fene_fname_rlz[-1]}")
        else:
            self.main_logger.info(f"Stacked PI spectrum saved to: {self.o_pi_fname_rlz[0]}")
            self.main_logger.info(f"Stacked BKGPI spectrum saved to: {self.o_bkgpi_fname_rlz[0]}")
            self.main_logger.info(f"Stacked ARF saved to: {self.o_arf_fname_rlz[0]}")
            self.main_logger.info(f"Stacked RMF saved to: {self.o_rmf_fname_rlz[0]}")
            self.main_logger.info(f"Stacked FENE saved to: {self.o_fene_fname_rlz[0]}")
        self.main_logger.info("*******************************************************")

        print(f"Finished. Please check {self.logger_fname} for detailed log.")
        return self.pi_stk_rlz,self.pierr_stk_rlz,self.bkgpi_stk_rlz,self.bkgpierr_stk_rlz,self.specresp_stk_rlz,self.prob_stk_rlz
    

    def _warn_scaled_variance(self,name,values,threshold=0.1):
        """
        Log warning if variance of (values/mean(values)) is large.

        Parameters
        ----------
        name : str
            Quantity name for logging.
        values : numpy.ndarray or list
            Values to check.
        threshold : float, optional
            Warning threshold of scaled variance. Defaults to ``0.1``.
        """
        values = np.asarray(values,dtype=float)
        mean = np.mean(values)
        if not np.isfinite(mean) or np.isclose(mean,0.0):
            self.main_logger.warning(f"{name}: mean is zero/non-finite; cannot evaluate scaled variance robustly.")
            return
        scaled_var = np.var(values/mean)
        self.main_logger.info(f"{name}: mean={mean:.6g}, var(x/mean)={scaled_var:.6g}")
        if scaled_var > threshold:
            self.main_logger.warning(
                f"{name}: large scaled variance detected (var(x/mean)={scaled_var:.6g} > {threshold:.3g})."
            )


#============================================================================
### streaming mode: stack sources incrementally, one (tile of) source(s) ###
### at a time, without keeping all shifted inputs in memory              ###
#============================================================================
def _sha256_of_file(fname):
    """Hex digest of a file's content (for identifying the common RMF)."""
    import hashlib
    h = hashlib.sha256()
    with open(fname, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StreamingXstackRunner(XstackRunner):
    """
    Streaming variant of ``XstackRunner`` for the STANDARD mode.

    Instead of passing all input files upfront (which requires all
    rest-frame-shifted spectra and responses to be held in memory at
    once), sources are fed to the stacker incrementally via
    ``add_source_files()``. Each source is shifted to the rest frame and
    immediately accumulated into the stacked PI, background PI and full
    response arrays; only the accumulators (and small per-source
    meta-data) are kept in memory. After the last source,
    ``finalize()`` performs the error calculation, response
    renormalization, ARF/RMF extraction and file writing.

    This is designed for streaming pipelines that extract and stack
    survey spectra sky-tile by sky-tile (e.g., via the external eROSITA
    driver package ``erosita-stream``), where at no point
    should all inputs be on disk or in memory simultaneously.

    Parameters
    ----------
    sample_rmf : str
        Path of the common RMF shared by all sources (e.g., the single
        eROSITA RMF). It defines the energy grids of the stack, and is
        also the default ``rmffile`` used by ``add_source_files()``.
    sample_arf : str, optional
        Sample ARF (currently only used for provenance/logging).
    total_sources : int, optional
        Total number of sources that will be added. Required for
        ``bootstrap=True`` (the bootstrap weight realizations are drawn
        upfront, exactly as in ``XstackRunner``). Ignored otherwise.
    rspwt_method, shp_normalization, rspproj_gamma, int_rng, nh_file,
    Nbkggrp, ene_trc, extended, bootstrap, num_bootstrap,
    bootstrap_portion, prefix, do_cache, run_cmd
        Same meaning as in ``XstackRunner`` (standard mode).
    state_file : str, optional
        Path of a FITS file holding the disk-stored streaming state. When
        set, ``checkpoint()`` atomically writes the full stacking state
        (accumulators, per-source meta-data, input bookkeeping) there;
        call it regularly (e.g., after every sky tile) so that an
        interrupted run can resume. Defaults to ``None`` (no checkpointing).
    resume : bool, optional
        If True and ``state_file`` exists, restore the stacking state and
        continue accumulating where the previous run stopped (sources are
        deduplicated via ``has_source()``). The stored energy grids and
        stacking configuration must match, otherwise ``RuntimeError`` is
        raised. Defaults to ``False``.

    Examples
    --------
    .. code-block:: python

        runner = StreamingXstackRunner(
            sample_rmf="erosita_merged_rmf.fits",
            prefix="./results/stacked_",
            ene_trc=0.2,
        )
        for pifile,arffile,z,nh in stream_of_sources:
            runner.add_source_files(
                pifile=pifile,arffile=arffile,z=z,nh=nh,
            )
        runner.finalize()
    """
    def __init__(
            self,sample_rmf,sample_arf=None,total_sources=None,
            rspwt_method="SHP",shp_normalization="LEGACY",
            rspproj_gamma=2.0,int_rng=(1.0,2.3),
            nh_file=None,Nbkggrp=10,ene_trc=None,extended=False,
            bootstrap=False,num_bootstrap=10,bootstrap_portion=1.0,
            prefix="./results/stacked_",
            run_cmd=None,
            do_cache=False,
            state_file=None,resume=False,
        ):
        #--- create output directory and define logger
        self.outdir = os.path.dirname(prefix)
        if self.outdir != "":
            os.makedirs(self.outdir,exist_ok=True)
        self.logger_fname = f"{prefix}runXstack.log"
        self.main_logger = get_logger(self.logger_fname)

        #--- basic setup
        self.sample_rmf = sample_rmf
        self.sample_arf = sample_arf if sample_arf is not None else sample_rmf
        self.rspwt_method = str(rspwt_method).upper()
        self.shp_normalization = str(shp_normalization).upper()
        self.rspproj_gamma = rspproj_gamma
        self.int_rng = int_rng
        self.nh_file = nh_file
        self.Nbkggrp = max(int(Nbkggrp),1)
        self.ene_trc = ene_trc
        self.extended = extended
        self.run_cmd = run_cmd
        self.do_cache = do_cache
        self.same_target = False
        self.state_file = state_file
        self.resume = resume
        self._pifile_set = set()

        self.use_shp_normalization = self.rspwt_method == "SHP"
        if self.use_shp_normalization and self.shp_normalization not in ("LEGACY","FLX","LMN"):
            raise ValueError(
                "shp_normalization must be `LEGACY`, `FLX`, or `LMN`."
            )
        self.do_shp_physical_normalization = (
            self.use_shp_normalization
            and self.shp_normalization in ("FLX","LMN")
        )

        #--- read ARF energy edges and RMF energy edges from the common RMF
        self.main_logger.info("Please ensure all spectra share the same energy grids!")
        with fits.open(self.sample_rmf) as hdu:
            mat = hdu["MATRIX"].data
            ebo = hdu["EBOUNDS"].data
        self.ENE_LO = ebo["E_MIN"]
        self.ENE_HI = ebo["E_MAX"]
        self.ENE_CE = (self.ENE_LO + self.ENE_HI) / 2
        self.ENE_WD = self.ENE_HI - self.ENE_LO
        self.IENE_LO = mat["ENERG_LO"]
        self.IENE_HI = mat["ENERG_HI"]
        self.IENE_CE = (self.IENE_LO + self.IENE_HI) / 2
        self.IENE_WD = self.IENE_HI - self.IENE_LO
        self.F_CHAN_0 = get_tlmin_from_header(rmf_fname=self.sample_rmf)
        self.PROB = get_prob(mat=mat,ebo=ebo,f_chan_0=self.F_CHAN_0)
        self.int_flg = (self.ENE_CE>self.int_rng[0]) & (self.ENE_CE<self.int_rng[-1])

        #--- per-source input lists, filled incrementally by add_source_files()
        self.pifile_lst = []
        self.arffile_lst = []
        self.rmffile_lst = []
        self.z_lst = []
        self.bkgpifile_lst = []
        self.nh_lst = []
        self.srcid_lst = []
        #--- channel grid of the stacked spectrum, set by the first added PI
        self.CHANNEL = None

        #--- bootstrap setting
        self.bootstrap = bootstrap
        self.num_bootstrap = num_bootstrap
        self.bootstrap_portion = bootstrap_portion
        self.total_sources = total_sources
        if self.bootstrap:
            if total_sources is None:
                raise ValueError(
                    "StreamingXstackRunner requires `total_sources` when `bootstrap=True` "
                    "(the bootstrap weight realizations must be drawn before streaming)."
                )
            if not isinstance(total_sources, (int, np.integer)) or total_sources <= 0:
                raise ValueError("total_sources must be a positive integer.")
            rng = np.random.default_rng(seed=self.num_bootstrap)
            self.bwt_lst_rlz = [
                calc_bootstrap_weights(Nsrc=total_sources,bootstrap_portion=self.bootstrap_portion,rng=rng)
                for _ in range(self.num_bootstrap)
            ]   # realizations of bootstrap weight list, (num_bootstrap, total_sources)
        else:
            self.num_bootstrap = 1  # set num_bootstrap to 1
            # weights are all 1; the array grows (stays all-ones) with every added source
            self.bwt_lst_rlz = [np.zeros(0,dtype=np.int64)]

        #--- create empty arrays to store results
        self.bkgscal_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.rspwt_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.expo_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.rega_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.arffene_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.fene_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.pi_totcts_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.bkgpi_totcts_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.bkgpi_sft_lst_rlz = [[] for _ in range(self.num_bootstrap)]
        self.pi_stk_rlz = [np.zeros_like(self.ENE_CE,dtype=np.float64) for _ in range(self.num_bootstrap)]
        self.bkgpi_stk_rlz = [np.zeros_like(self.ENE_CE,dtype=np.float64) for _ in range(self.num_bootstrap)]
        self.rspmat_stk_rlz = [np.zeros_like(self.PROB,dtype=np.float64) for _ in range(self.num_bootstrap)]
        if self.do_shp_physical_normalization:
            self.norm_rspmat_stk_rlz = [np.zeros_like(self.PROB,dtype=np.float64) for _ in range(self.num_bootstrap)]
        else:
            self.norm_rspmat_stk_rlz = None
        self.pierr_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.bkgpierr_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.specresp_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.prob_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.rspnorm_rlz = [None for _ in range(self.num_bootstrap)]
        self.shp_renorm_rlz = [1.0 for _ in range(self.num_bootstrap)]
        self.expo_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.rega_stk_rlz = [None for _ in range(self.num_bootstrap)]
        self.srcid_lst_rlz = [None for _ in range(self.num_bootstrap)]

        #--- output name
        if self.bootstrap:
            self.o_pi_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_pi.fits" for idx in range(self.num_bootstrap)]
            self.o_bkgpi_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_bkgpi.fits" for idx in range(self.num_bootstrap)]
            self.o_arf_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_arf.fits" for idx in range(self.num_bootstrap)]
            self.o_rmf_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_rmf.fits" for idx in range(self.num_bootstrap)]
            self.o_fene_fname_rlz = [f"{prefix}{idx:0{len(str(self.num_bootstrap))}d}_fene.fits" for idx in range(self.num_bootstrap)]
        else:
            self.o_pi_fname_rlz = [f"{prefix}pi.fits"]
            self.o_bkgpi_fname_rlz = [f"{prefix}bkgpi.fits"]
            self.o_arf_fname_rlz = [f"{prefix}arf.fits"]
            self.o_rmf_fname_rlz = [f"{prefix}rmf.fits"]
            self.o_fene_fname_rlz = [f"{prefix}fene.fits"]

        self.Nsrc = 0

        self.main_logger.info("#######################################################")
        self.main_logger.info("############ Welcome to Xstack (streaming)! ###########")
        self.main_logger.info("#######################################################")
        self.main_logger.info(f"Version: {VERSION}")
        self.main_logger.info(f"Last updated: {LASTUPDATE}")
        self.main_logger.info("*************** Streaming input setup *****************")
        self.main_logger.info(f"Common (sample) RMF: {self.sample_rmf}")
        self.main_logger.info(f"RSP weighting method: {self.rspwt_method}")
        if self.rspwt_method == "SHP":
            self.main_logger.info(f"SHP absolute normalization: {self.shp_normalization}")
            self.main_logger.info(f"RSP projection gamma: {self.rspproj_gamma}")
            self.main_logger.info(f"Flux calculation range: {self.int_rng[0]} -- {self.int_rng[1]} keV")
        self.main_logger.info(f"ARF Truncation energy: {self.ene_trc} keV")
        self.main_logger.info(f"Source type: {'extended sources' if self.extended else 'point sources'}")
        self.main_logger.info(f"Number of background groups: {self.Nbkggrp}")
        self.main_logger.info(f"Bootstrap: {'TRUE' if self.bootstrap else 'FALSE'}")
        if self.bootstrap:
            self.main_logger.info(f"Number of realizations: {self.num_bootstrap}")
            self.main_logger.info(f"Expected total number of sources: {total_sources}")
        self.main_logger.info(f"Do_cache: {'TRUE' if self.do_cache else 'FALSE'}")
        self.main_logger.info(f"Output directory: {self.outdir}")
        self.main_logger.info(f"State file: {self.state_file if self.state_file is not None else 'None'}")
        self.main_logger.info("*******************************************************")

        #--- resume a disk-stored stacking state written by checkpoint()
        if self.resume:
            if self.state_file is None:
                raise ValueError("`resume=True` requires `state_file`.")
            if not os.path.exists(self.state_file):
                self.main_logger.info(f"No state file {self.state_file} found; starting from an empty stack.")
            else:
                self._load_state(self.state_file)


    #================================================================
    ### disk-stored streaming state (checkpoint & resume)          ###
    #================================================================
    def has_source(self,pifile):
        """
        Whether a source with this PI file path has already been
        accumulated into the stack (either in this session or restored
        from a checkpointed state).

        Parameters
        ----------
        pifile : str
            Path of the source PI spectrum.

        Returns
        -------
        bool
        """
        return os.path.abspath(pifile) in self._pifile_set


    def checkpoint(self):
        """
        Write the full streaming state (accumulators, per-source meta-data
        and input bookkeeping) to ``state_file``, so an interrupted run can
        be resumed without re-shifting and re-accumulating already-stacked
        sources. The file is written atomically (``<state_file>.tmp`` +
        rename). This is a no-op if no ``state_file`` is configured.
        """
        if self.state_file is None:
            return
        tmp_fname = f"{self.state_file}.tmp"
        hdu_lst = fits.HDUList([fits.PrimaryHDU()])

        #--- stacking configuration, for validation on resume
        head = hdu_lst[0].header
        head["XSTACKV"] = (VERSION, "Xstack version that wrote this state")
        head["RSPWTM"] = (self.rspwt_method, "response weighting method")
        head["SHPNORM"] = (self.shp_normalization, "SHP absolute normalization")
        head["GAMMA"] = (self.rspproj_gamma, "RSP projection gamma")
        head["INTLO"] = (self.int_rng[0], "flux energy range low [keV]")
        head["INTHI"] = (self.int_rng[1], "flux energy range high [keV]")
        head["ENETRC"] = (-1.0 if self.ene_trc is None else self.ene_trc, "ARF truncation energy [keV]; -1 = none")
        head["EXTENDED"] = (self.extended, "extended sources?")
        head["NBKGGRP"] = (self.Nbkggrp, "number of background groups")
        if self.bootstrap:
            head["NTOTAL"] = self.total_sources
        head["NUMBOOT"] = (self.num_bootstrap, "number of bootstrap realizations")
        head["BOOTPORT"] = (self.bootstrap_portion, "bootstrap portion")
        head["BOOTSTRAP"] = (self.bootstrap, "bootstrap mode?")
        head["NHFILE"] = (self.nh_file if self.nh_file is not None else "None", "Galactic absorption profile file")
        head["SAMPLERMF"] = (os.path.basename(self.sample_rmf), "common (sample) RMF")
        head["RMFSHA"] = (_sha256_of_file(self.sample_rmf), "sha256 of the common RMF file")
        head["NACC"] = (self.num_bootstrap, "number of ACC/STK/RSPMAT extensions")

        def strcol(name, values, width=1024):
            arr = np.array(["" if v is None else str(v) for v in values], dtype=f"U{width}")
            return fits.Column(name=name, format=f"{width}A", array=arr)

        #--- per-source input bookkeeping (order = stacking order)
        cols = [
            strcol("PIFILE", self.pifile_lst),
            strcol("ARFFILE", self.arffile_lst),
            strcol("RMFFILE", self.rmffile_lst),
            strcol("BKGPFILE", self.bkgpifile_lst),
            fits.Column(name="Z", format="D", array=np.asarray(self.z_lst, dtype=float)),
            fits.Column(name="NH", format="D", array=np.asarray(self.nh_lst, dtype=float)),
            fits.Column(name="SRCID", format="K", array=np.asarray(self.srcid_lst)),
        ]
        hdu_lst.append(fits.BinTableHDU.from_columns(cols, name="META"))

        #--- energy grids and channel column, for validation on resume
        grid = np.vstack([
            self.ENE_LO, self.ENE_HI, self.IENE_LO, self.IENE_HI,
            np.asarray(self.CHANNEL, dtype=float)[np.newaxis,:],
        ])
        hdu_lst.append(fits.ImageHDU(grid, name="GRID"))

        Nchan = len(self.ENE_LO)
        for k in range(self.num_bootstrap):
            #--- stacked accumulators (pi, bkgpi) and per-source meta-data
            stk = np.vstack([
                np.asarray(self.pi_stk_rlz[k], dtype=float),
                np.asarray(self.bkgpi_stk_rlz[k], dtype=float),
            ])
            hdu_lst.append(fits.ImageHDU(stk, name=f"STK{k}"))
            bkgpi_sft = (
                np.array(self.bkgpi_sft_lst_rlz[k], dtype=np.float32)
                if len(self.bkgpi_sft_lst_rlz[k]) else np.zeros((0, Nchan), dtype=np.float32)
            )
            cols = [
                fits.Column(name="BKGPISFT", format=f"{Nchan}E", array=bkgpi_sft),
                fits.Column(name="BKGSCAL", format="D", array=np.asarray(self.bkgscal_lst_rlz[k], dtype=float)),
                fits.Column(name="RSPWT", format="D", array=np.asarray(self.rspwt_lst_rlz[k], dtype=float)),
                fits.Column(name="EXPO", format="D", array=np.asarray(self.expo_lst_rlz[k], dtype=float)),
                fits.Column(name="REGA", format="D", array=np.asarray(self.rega_lst_rlz[k], dtype=float)),
                fits.Column(name="ARFFENE", format="D", array=np.asarray(self.arffene_lst_rlz[k], dtype=float)),
                fits.Column(name="FENE", format="D", array=np.asarray(self.fene_lst_rlz[k], dtype=float)),
                fits.Column(name="PITOTCTS", format="D", array=np.asarray(self.pi_totcts_lst_rlz[k], dtype=float)),
                fits.Column(name="BKGPITOT", format="D", array=np.asarray(self.bkgpi_totcts_lst_rlz[k], dtype=float)),
            ]
            hdu_lst.append(fits.BinTableHDU.from_columns(cols, name=f"ACC{k}"))
            #--- stacked full response (and auxiliary SHP normalization response)
            hdu_lst.append(fits.ImageHDU(np.asarray(self.rspmat_stk_rlz[k], dtype=np.float64), name=f"RSPMAT{k}"))
            if self.do_shp_physical_normalization:
                hdu_lst.append(fits.ImageHDU(np.asarray(self.norm_rspmat_stk_rlz[k], dtype=np.float64), name=f"NORMRSPMAT{k}"))

        hdu_lst.writeto(tmp_fname, overwrite=True)
        os.replace(tmp_fname, self.state_file)
        self.main_logger.info(f"Streaming state checkpointed to {self.state_file} ({self.Nsrc} source(s) accumulated).")


    def _load_state(self,fname):
        """
        Restore accumulators, per-source meta-data and input bookkeeping
        from a state file written by ``checkpoint()``. The energy grids and
        the stacking configuration must match the current runner.
        """
        with fits.open(fname, memmap=True) as hdu_lst:
            head = hdu_lst[0].header
            #--- validate the stacking configuration
            checks = [
                ("RSPWTM", self.rspwt_method, "response weighting method"),
                ("SHPNORM", self.shp_normalization, "SHP normalization"),
                ("GAMMA", self.rspproj_gamma, "RSP projection gamma"),
                ("INTLO", self.int_rng[0], "flux energy range low"),
                ("INTHI", self.int_rng[1], "flux energy range high"),
                ("ENETRC", -1.0 if self.ene_trc is None else self.ene_trc, "ARF truncation energy"),
                ("EXTENDED", self.extended, "extended-source flag"),
                ("NUMBOOT", self.num_bootstrap, "number of bootstrap realizations"),
                ("BOOTPORT", self.bootstrap_portion, "bootstrap portion"),
                ("BOOTSTRAP", self.bootstrap, "bootstrap flag"),
            ]
            if self.bootstrap:
                if "NTOTAL" not in head:
                    raise RuntimeError("Cannot verify total_sources in this older bootstrap checkpoint.")
                checks.append(("NTOTAL", self.total_sources, "total_sources"))
            checks.append(("NBKGGRP", self.Nbkggrp, "background group count"))
            for key, value, name in checks:
                stored = head[key]
                if isinstance(value, float):
                    match = np.isclose(float(stored), float(value), rtol=1e-12, atol=0)
                else:
                    match = stored == value
                if not match:
                    raise RuntimeError(
                        f"State file {fname} was written with a different {name} "
                        f"(stored: {stored!r}, current: {value!r}). "
                        f"Delete it or pass --fresh to start a new stack."
                    )

            #--- validate the energy grids and the RMF identity
            grid = hdu_lst["GRID"].data
            stored_grids = [
                np.asarray(grid[0]), np.asarray(grid[1]),
                np.asarray(grid[2]), np.asarray(grid[3]),
            ]
            current_grids = [self.ENE_LO, self.ENE_HI, self.IENE_LO, self.IENE_HI]
            for stored_arr, current_arr, gname in zip(stored_grids, current_grids, ("ENE_LO","ENE_HI","IENE_LO","IENE_HI")):
                if len(stored_arr) != len(current_arr) or not np.allclose(stored_arr, current_arr, rtol=1e-6, atol=0):
                    raise RuntimeError(
                        f"State file {fname} energy grid ({gname}) does not match the "
                        f"current sample RMF {self.sample_rmf}. Delete it or pass --fresh."
                    )
            if "RMFSHA" in head and head["RMFSHA"] != _sha256_of_file(self.sample_rmf):
                raise RuntimeError(
                    f"State file {fname} was written with a different common RMF "
                    f"(sha256 mismatch against {self.sample_rmf}). "
                    f"Delete it or pass --fresh to start a new stack."
                )

            #--- restore per-source bookkeeping
            meta = hdu_lst["META"].data
            def readstr(arr):
                return [None if v.strip() == "" else str(v).strip() for v in arr]
            self.pifile_lst = readstr(meta["PIFILE"])
            self.arffile_lst = readstr(meta["ARFFILE"])
            self.rmffile_lst = readstr(meta["RMFFILE"])
            self.bkgpifile_lst = readstr(meta["BKGPFILE"])
            self.z_lst = [float(v) for v in meta["Z"]]
            self.nh_lst = [float(v) for v in meta["NH"]]
            self.srcid_lst = [int(v) for v in meta["SRCID"]]
            self.CHANNEL = np.asarray(grid[4])
            self.Nsrc = len(self.pifile_lst)
            self._pifile_set = {os.path.abspath(p) for p in self.pifile_lst}

            #--- restore accumulators and per-realization meta-data
            for k in range(self.num_bootstrap):
                stk = np.asarray(hdu_lst[f"STK{k}"].data, dtype=np.float64)
                self.pi_stk_rlz[k] = stk[0].copy()
                self.bkgpi_stk_rlz[k] = stk[1].copy()
                acc = hdu_lst[f"ACC{k}"].data
                self.bkgpi_sft_lst_rlz[k] = [np.asarray(row, dtype=np.float32) for row in acc["BKGPISFT"]]
                self.bkgscal_lst_rlz[k] = list(np.asarray(acc["BKGSCAL"], dtype=float))
                self.rspwt_lst_rlz[k] = list(np.asarray(acc["RSPWT"], dtype=float))
                self.expo_lst_rlz[k] = list(np.asarray(acc["EXPO"], dtype=float))
                self.rega_lst_rlz[k] = list(np.asarray(acc["REGA"], dtype=float))
                self.arffene_lst_rlz[k] = list(np.asarray(acc["ARFFENE"], dtype=float))
                self.fene_lst_rlz[k] = list(np.asarray(acc["FENE"], dtype=float))
                self.pi_totcts_lst_rlz[k] = list(np.asarray(acc["PITOTCTS"], dtype=float))
                self.bkgpi_totcts_lst_rlz[k] = list(np.asarray(acc["BKGPITOT"], dtype=float))
                self.rspmat_stk_rlz[k] = np.asarray(hdu_lst[f"RSPMAT{k}"].data, dtype=np.float64)
                if self.do_shp_physical_normalization:
                    self.norm_rspmat_stk_rlz[k] = np.asarray(hdu_lst[f"NORMRSPMAT{k}"].data, dtype=np.float64)

            #--- sanity: bootstrap weights must cover all restored sources
            if self.bootstrap:
                for k in range(self.num_bootstrap):
                    if len(self.bwt_lst_rlz[k]) < self.Nsrc:
                        raise RuntimeError(
                            f"State file {fname} holds {self.Nsrc} sources, but the bootstrap "
                            f"weights only cover {len(self.bwt_lst_rlz[k])} (total_sources too small?)."
                        )

        self.main_logger.info(f"Resumed stacking state from {fname}: {self.Nsrc} source(s) already accumulated.")

    def add_source_files(
            self,pifile,arffile,z,
            bkgpifile=None,nh=0.0,srcid=None,rmffile=None,
        ):
        """
        Shift a single source to the rest frame and accumulate it into the
        stacked PI, background PI and full response arrays (all bootstrap
        realizations).

        Parameters
        ----------
        pifile : str
            Path of the source PI spectrum.
        arffile : str
            Path of the source ARF.
        z : float
            Redshift of the source.
        bkgpifile : str, optional
            Path of the background PI spectrum. Defaults to ``None`` (no
            background).
        nh : float, optional
            Galactic absorption column density in units of 1 cm^-2.
            Defaults to ``0.0``.
        srcid : str or int, optional
            Source identifier (recorded in the output ARF/RMF ``WEIGHT``
            extension). Defaults to the 0-based insertion order.
        rmffile : str, optional
            RMF of this source. Defaults to ``None``, i.e., use the common
            ``sample_rmf`` (typical for eROSITA, where all sources share
            one RMF).

        Returns
        -------
        result : tuple
            The rest-frame shifted quantities of this source (the return
            value of ``_shift_all_to_restframe()``), mainly useful for
            debugging.
        """
        i = len(self.pifile_lst)
        if self.bootstrap and i >= self.total_sources:
            raise ValueError("Adding another source would exceed total_sources.")
        self.pifile_lst.append(pifile)
        self.arffile_lst.append(arffile)
        self.rmffile_lst.append(rmffile if rmffile is not None else self.sample_rmf)
        self.z_lst.append(z)
        self.bkgpifile_lst.append(bkgpifile)
        self.nh_lst.append(nh)
        self.srcid_lst.append(srcid if srcid is not None else i)
        previous_channel = self.CHANNEL
        try:
            #--- initialize the stacked channel grid from the first added PI
            if self.CHANNEL is None:
                chan,_,_ = read_pi(pi_fname=pifile)
                if len(chan) != len(self.ENE_CE):
                    raise ValueError(
                        f"PI channel grid ({len(chan)}) does not match the sample RMF "
                        f"EBOUNDS grid ({len(self.ENE_CE)}): {pifile}"
                    )
                self.CHANNEL = chan

            result = self._shift_all_to_restframe(i)
        except Exception:
            # A failed read/shift must leave the same bootstrap slot available.
            self.CHANNEL = previous_channel
            for items in (self.pifile_lst, self.arffile_lst, self.rmffile_lst,
                          self.z_lst, self.bkgpifile_lst, self.nh_lst, self.srcid_lst):
                items.pop()
            raise
        self._pifile_set.add(os.path.abspath(pifile))
        for k in range(self.num_bootstrap):
            if not self.bootstrap:
                # non-bootstrap mode: weights are all 1, grow the array
                self.bwt_lst_rlz[k] = np.ones(i+1,dtype=np.int64)
            self._accumulate_result(k,i,result)
        self.Nsrc = i + 1

        return result


    def finalize(self):
        """
        Finish the streaming stack: convert the per-source meta-data to
        arrays, calculate PI/bkg uncertainties, renormalize the stacked
        response, extract stacked ARF & RMF, and write all output files.

        Returns
        -------
        tuple
            Same return values as ``XstackRunner.run()``.
        """
        if self.Nsrc == 0:
            raise RuntimeError("No sources were added; nothing to stack.")

        if self.bootstrap and self.Nsrc != self.total_sources:
            raise ValueError(f"Expected total_sources={self.total_sources}, received {self.Nsrc}.")

        if self.Nbkggrp > self.Nsrc:
            self.main_logger.warning(
                f"Warning! `Nbkggrp` ({self.Nbkggrp}) is larger than the number "
                f"of stacked sources ({self.Nsrc}). `Nbkggrp` is now set to 1."
            )
            self.Nbkggrp = 1

        self.main_logger.info("")
        self.main_logger.info("***************** Finalizing stack ********************")
        self.main_logger.info(f"Number of sources: {self.Nsrc}")
        self.main_logger.info(f"Redshift range: {np.min(self.z_lst):.3f} -- {np.max(self.z_lst):.3f}")
        self.main_logger.info(f"NH range: {np.min(self.nh_lst)} -- {np.max(self.nh_lst)}")
        self.main_logger.info(f"NH file: {self.nh_file if self.nh_file is not None else 'None'}")
        self.main_logger.info("*******************************************************")

        for k in range(self.num_bootstrap):
            self.srcid_lst_rlz[k] = np.repeat(np.asarray(self.srcid_lst),self.bwt_lst_rlz[k])
            self._stack_realization_lists_to_arrays(k)

        return self._finalize_standard_mode()
